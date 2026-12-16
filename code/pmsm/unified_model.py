# -*- coding: utf-8 -*-
"""
Unified PI-TF model class (for cross-motor transfer)
================================================================
Unifies the PMSM version (14-parameter three-node) and the SRM version (16-parameter four-node)
into the same model architecture, implementing a transferable "shared layers + specific layers" design:

  Shared layers (pretrained on PMSM and directly transferable to SRM):
    enc_input_linear      Encoder input projection Linear(13 -> hidden)   [10 features + 3 initial temps = 13, consistent for both motors]
    enc_pos_encoder       Encoder positional encoding (no parameters)
    transformer_encoder   Transformer encoder
    dec_pos_encoder       Decoder positional encoding (no parameters)
    transformer_decoder   Transformer decoder
    temperature_head      Temperature head Linear(hidden -> 32 -> 3)       [both motors output the three temperatures winding/stator/rotor]

  Specific layers (initialized separately for each motor, not transferred):
    physics_head          Physics head Linear(hidden -> 32 -> n_phys)  [PMSM n_phys=14, SRM n_phys=16]
    dec_input_linear      Decoder input projection Linear(n_phys+10(+3) -> hidden)
    phys_min / phys_max   Physical parameter lower/upper bounds (register_buffer)

Design decisions:
  · Unified hidden dimensions follow the SRM version: hidden=64, phys_head_dim=32, temp_head_dim=32, dec_ffn=256
  · Decoder input includes a direct T_init connection (SRM version V2 structure)
  · Remove log_vars (Kendall uncertainty weighting is a negative contribution; transfer experiments uniformly use fixed equal weights)
"""
import math
import torch
import torch.nn as nn


class UnifiedPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (no parameters, not involved in transfer)."""
    def __init__(self, d_model, max_len=30000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class UnifiedPI_TF(nn.Module):
    """Unified physics-informed Transformer: shared layers are fixed, while the physics head / decoder input projection vary with n_phys."""

    # Prefixes of shared layers; only these are loaded during transfer
    SHARED_PREFIXES = (
        'enc_input_linear', 'enc_pos_encoder', 'transformer_encoder',
        'dec_pos_encoder', 'transformer_decoder', 'temperature_head',
    )

    def __init__(self, n_phys, phys_min, phys_max,
                 hidden_dim=64, phys_head_dim=32, temp_head_dim=32,
                 n_heads=2, n_layers=1, dec_ffn=256, dropout=0.005,
                 env_dim=10, t_init_dim=3, dec_use_t_init=True):
        super().__init__()
        self.n_phys = n_phys
        self.env_dim = env_dim
        self.t_init_dim = t_init_dim
        self.dec_use_t_init = dec_use_t_init

        # ---------- Shared layers ----------
        # Encoder input = env_dim operating features + t_init_dim initial temperatures
        self.enc_input_linear = nn.Linear(env_dim + t_init_dim, hidden_dim)
        self.enc_pos_encoder = UnifiedPositionalEncoding(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=dec_ffn,
            batch_first=True, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.dec_pos_encoder = UnifiedPositionalEncoding(hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=dec_ffn,
            batch_first=True, dropout=dropout)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)

        # Temperature head: outputs the normalized temperature of each node (node count = t_init_dim, PMSM=4 / SRM=3)
        self.temperature_head = nn.Sequential(
            nn.Linear(hidden_dim, temp_head_dim), nn.Mish(),
            nn.Linear(temp_head_dim, t_init_dim))

        # ---------- Specific layers ----------
        # Physics head: hidden -> phys_head_dim -> n_phys
        self.physics_head = nn.Sequential(
            nn.Linear(hidden_dim, phys_head_dim), nn.Mish(),
            nn.Linear(phys_head_dim, n_phys))

        # Decoder input = n_phys physical parameters + env_dim environment + (optional) t_init_dim initial temperatures
        dec_in_dim = n_phys + env_dim + (t_init_dim if dec_use_t_init else 0)
        self.dec_input_linear = nn.Linear(dec_in_dim, hidden_dim)

        # Physical parameter bounds (mapped to [min, max] after sigmoid)
        self.register_buffer('phys_min', torch.tensor(phys_min, dtype=torch.float32))
        self.register_buffer('phys_max', torch.tensor(phys_max, dtype=torch.float32))

    def forward(self, enc_x, env_x, T_init):
        seq_len = enc_x.size(1)
        T_init_expanded = T_init.expand(-1, seq_len, -1)

        # Encoder: operating features + initial temperatures
        enc_x_cat = torch.cat([enc_x, T_init_expanded], dim=-1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(enc_x.device)
        x_emb = self.enc_input_linear(enc_x_cat)
        x_emb = self.enc_pos_encoder(x_emb)
        z = self.transformer_encoder(x_emb, mask=causal_mask)

        # Physics head: chunk mean -> one set of physical parameters -> broadcast over time
        z_mean = z.mean(dim=1, keepdim=True)
        raw = self.physics_head(z_mean)
        bounded = torch.sigmoid(raw) * (self.phys_max - self.phys_min) + self.phys_min
        phys_params = bounded.expand(-1, seq_len, -1)

        # Decoder: physical parameters + environment + (optional) initial temperatures
        if self.dec_use_t_init:
            dec_input = torch.cat([phys_params, env_x, T_init_expanded], dim=-1)
        else:
            dec_input = torch.cat([phys_params, env_x], dim=-1)
        dec_emb = self.dec_input_linear(dec_input)
        dec_emb = self.dec_pos_encoder(dec_emb)
        dec_output = self.transformer_decoder(tgt=dec_emb, memory=z, tgt_mask=causal_mask)
        temp_preds = self.temperature_head(dec_output)
        return temp_preds, phys_params

    # ---------- Transfer interface ----------
    def shared_state_dict(self):
        """Return only the shared-layer weights (used to save the parts to transfer after pretraining)."""
        return {k: v for k, v in self.state_dict().items()
                if any(k.startswith(p) for p in self.SHARED_PREFIXES)}

    def load_shared_weights(self, shared, strict=False):
        """Load only the shared-layer weights (used during transfer); specific layers keep their current initialization."""
        sd = self.state_dict()
        for k, v in shared.items():
            if k in sd and sd[k].shape == v.shape:
                sd[k] = v
            elif strict:
                raise KeyError(f'shared weight {k} not found or shape mismatch')
        self.load_state_dict(sd)

    def n_specific_params(self):
        """Number of specific-layer parameters (physics head + decoder input projection); these must be relearned during transfer."""
        n = 0
        for name, p in self.named_parameters():
            if any(name.startswith(p) for p in ('physics_head', 'dec_input_linear')):
                n += p.numel()
        return n

    def n_shared_params(self):
        """Number of shared-layer parameters."""
        n = 0
        for name, p in self.named_parameters():
            if any(name.startswith(p) for p in self.SHARED_PREFIXES):
                n += p.numel()
        return n
