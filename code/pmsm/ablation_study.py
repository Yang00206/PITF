# -*- coding: utf-8 -*-
"""
Reviewer response: ablation study script (Ablation Study)
=============================================
In response to the reviewer comment "missing key ablation experiments", this script implements 6 ablation variants:

  1. transformer_only           —— purely data-driven, no physics head, no physics loss, no physics injection into decoder
  2. transformer_conventional   —— adds a "conventional residual" physics loss (original ODE form, not divided by heat capacity C: C·dT−(P+ΣGΔT)·dt),
                                   but does not inject physics parameters into the decoder
  3. transformer_reconstructed  —— adds an "algebraic reconstruction residual" physics loss (ODE divided by heat capacity C: dT−(P+ΣGΔT)/C·dt,
                                   i.e. the physics_loss_function actually used in the paper)
  4. pitf_no_uncertainty        —— PI-TF (ours, decoupled): physics head + reconstruction residual + injection, no Kendall during training
  5. pitf_no_physics_head       —— PI-TF, but physics parameters use fixed nominal values (no longer learned), also no Kendall during training
  6. pitf_full                  —— [SI comparison only] legacy model with coupled Kendall weighting during training,
                                   used to show that "coupled weighting hurts accuracy, hence post-hoc conformal is adopted"; not included in main ablation Fig.3a.

Note: uncertainty has been changed to post-hoc conformal (DPIU, Fig.4), so there is no longer an uncertainty-weighting design axis during training.
    The main physics ablation (Fig.3a) uniformly uses the no-Kendall setting: variants 1–5; variant 6 is used only for the SI coupled vs decoupled comparison.

In addition to the usual loss curves, the "gradient L2 norm vs Epoch curve" is additionally recorded and plotted.

Data notes: reads dataset/measures_v2.csv, leaves out the highest-temperature profile as Test_Temperature via leave-extreme-out;
          the remaining pool is split alternately by i%10 into train/val/base_test. Evaluation covers three generalization subsets (consistent with the main script):
          CompleteUnseen(=base_test+temperature), SpeedTorque (unseen speed-torque grid combinations),
          Temperature (unseen temperature range).

Usage (run each variant once; results accumulate into ablation_summary.csv after completion):
    cd upload/code/pmsm
    python ablation_study.py --variant transformer_only           --epochs 1200 --seed 2026
    python ablation_study.py --variant transformer_conventional   --epochs 1200 --seed 2026
    python ablation_study.py --variant transformer_reconstructed  --epochs 1200 --seed 2026
    python ablation_study.py --variant pitf_no_uncertainty        --epochs 1200 --seed 2026
    python ablation_study.py --variant pitf_no_physics_head       --epochs 1200 --seed 2026
    python ablation_study.py --variant pitf_full                  --epochs 1200 --seed 2026

Variant switch descriptions:
    physics_source : 'none'    no physics head
                     'learned' physics head network learns physics parameters
                     'fixed'   fixed nominal physics parameters (midpoint of constrained interval)
    physics_loss   : 'none'          no physics loss
                     'conventional' conventional residual (original ODE not divided by C, physics_loss_conventional)
                     'reconstructed' algebraic reconstruction residual (ODE divided by C, base.physics_loss_function)
    physics_inject : whether to concatenate physics parameters into the decoder input
    uncertainty    : whether to use Kendall uncertainty weighting (log_vars)
"""

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # cuBLAS determinism (must precede CUDA initialization)
import sys
import time
import math
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use('Agg')  # non-interactive backend to avoid plt.show() blocking (script is command-line driven)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Reuse constants and low-level components of the main script (without running its main())
import main_lightweight_newtest as base

# =========================================================================
# Results directory
# =========================================================================
ABLATION_RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_ablation')
ABLATION_RAW_DIR = os.path.join(ABLATION_RESULTS_DIR, 'raw_data')
os.makedirs(ABLATION_RESULTS_DIR, exist_ok=True)
os.makedirs(ABLATION_RAW_DIR, exist_ok=True)

# =========================================================================
# Fixed nominal physics parameters (for the 'without physics head' variant)
# Use the midpoint of the physics head output constraint interval [min, max] as the "nominal value".
# If closer adherence to the physical prior is desired, these can be replaced directly by manual nominal values.
# =========================================================================
_NOMINAL = [(mn + mx) / 2.0 for mn, mx in zip(
    [0.01, 0.005, 0.005, 0.001, 0.001, 0.0, 0.25, 0.50, 0.50, 0.01, 0.01, 0.005, 0.005],
    [1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 0.80, 2.50, 1.50, 5.00, 5.00, 2.00, 2.00],
)]
NOMINAL_PHYS = torch.tensor(_NOMINAL, dtype=torch.float32)  # (13,)

# =========================================================================
# Physics parameter model version configuration: 13 parameters (current main script) vs 14 parameters (NewLPTN, including k_gap_amb dynamic rotor-ambient conductance)
# Note: the main result 0.785 comes from the 14-parameter NewLPTN model; for the ablation to be consistent with the main result, 14 parameters must be used.
# =========================================================================
def phys_cfg(phys_n):
    """Return the model/loss hyperparameter configuration for the given number of physics parameters."""
    if phys_n == 14:
        return dict(
            n_phys=14,
            phys_head_dim=24, temp_head_dim=24, dec_ffn=128, data_ic=0.05,
            min_bounds=[0.01, 0.005, 0.005, 0.001, 0.001, 0.0, 0.25, 0.50, 0.50, 0.01, 0.01, 0.005, 0.005, 0.0],
            max_bounds=[1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 0.80, 2.50, 1.50, 5.00, 5.00, 2.00, 2.00, 5.0],
        )
    return dict(
        n_phys=13,
        phys_head_dim=base.PHYS_HEAD_DIM, temp_head_dim=base.TEMP_HEAD_DIM, dec_ffn=256, data_ic=base.DATA_IC,
        min_bounds=[0.01, 0.005, 0.005, 0.001, 0.001, 0.0, 0.25, 0.50, 0.50, 0.01, 0.01, 0.005, 0.005],
        max_bounds=[1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 0.80, 2.50, 1.50, 5.00, 5.00, 2.00, 2.00],
    )


def nominal_phys(phys_n):
    cfg = phys_cfg(phys_n)
    return torch.tensor([(mn + mx) / 2.0 for mn, mx in zip(cfg['min_bounds'], cfg['max_bounds'])],
                        dtype=torch.float32)

# =========================================================================
# Switch combinations of the six ablation variants
# =========================================================================
VARIANT_CONFIGS = {
    'transformer_only':          dict(source='none',    loss='none',          inject=False, uncertainty=False,
                                      label='Transformer only'),
    'transformer_conventional':  dict(source='learned', loss='conventional',  inject=False, uncertainty=False,
                                      label='Transformer + conventional residual (unscaled ODE)'),
    'transformer_reconstructed': dict(source='learned', loss='reconstructed', inject=False, uncertainty=False,
                                      label='Transformer + reconstructed residual (divide-by-C)'),
    'pitf_no_uncertainty':       dict(source='learned', loss='reconstructed', inject=True,  uncertainty=False,
                                      label='PI-TF (ours, decoupled)'),
    'pitf_no_physics_head':      dict(source='fixed',   loss='reconstructed', inject=True,  uncertainty=False,
                                      label='PI-TF with fixed physical parameters'),
    'pitf_fixed_identified':     dict(source='fixed',   loss='reconstructed', inject=True,  uncertainty=False,
                                      label='PI-TF with identified physical parameters (oracle fixed)',
                                      identified_nominal=True),
    'pitf_full':                 dict(source='learned', loss='reconstructed', inject=True,  uncertainty=True,
                                      label='PI-TF with coupled Kendall weighting (SI baseline)'),
}

# =========================================================================
# Ablation model: same architecture as Stateful_Transformer_PGLT, but physics head/physics injection can be toggled
# =========================================================================
class AblationTransformer(nn.Module):
    def __init__(self, enc_in_dim, env_in_dim, hidden_dim, output_dim, phys_head_dim, temp_head_dim,
                 physics_source='learned', physics_inject=False, n_phys=13, dec_ffn=256,
                 min_bounds=None, max_bounds=None, custom_nominal=None):
        super().__init__()
        self.physics_source = physics_source
        self.physics_inject = physics_inject
        self.n_phys = n_phys

        if min_bounds is None:
            min_bounds = [0.01, 0.005, 0.005, 0.001, 0.001, 0.0, 0.25, 0.50, 0.50, 0.01, 0.01, 0.005, 0.005]
        if max_bounds is None:
            max_bounds = [1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 0.80, 2.50, 1.50, 5.00, 5.00, 2.00, 2.00]

        self.enc_input_linear = nn.Linear(enc_in_dim, hidden_dim)
        self.enc_pos_encoder = base.PositionalEncoding(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=base.N_HEADS,
                                                   dim_feedforward=256, batch_first=True, dropout=base.DROPOUT)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=base.NUM_LAYERS)

        # Physics head: created only when source='learned'
        if physics_source == 'learned':
            self.physics_head = nn.Sequential(nn.Linear(hidden_dim, phys_head_dim), nn.Mish(),
                                              nn.Linear(phys_head_dim, n_phys))
            self.register_buffer('phys_min', torch.tensor(min_bounds))
            self.register_buffer('phys_max', torch.tensor(max_bounds))

        # Decoder input dimension: injected physics parameters (n_phys) or environment inputs only (env_in_dim)
        dec_in_dim = (n_phys if physics_inject else 0) + env_in_dim
        self.dec_input_linear = nn.Linear(dec_in_dim, hidden_dim)
        self.dec_pos_encoder = base.PositionalEncoding(hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=base.N_HEADS,
                                                   dim_feedforward=dec_ffn, batch_first=True, dropout=base.DROPOUT)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=base.NUM_LAYERS)
        self.temperature_head = nn.Sequential(nn.Linear(hidden_dim, temp_head_dim), nn.Mish(),
                                              nn.Linear(temp_head_dim, output_dim))

        # Fixed nominal physics parameters (for the 'fixed' branch)
        if custom_nominal is not None:
            self.register_buffer('nominal_phys', torch.tensor(list(custom_nominal), dtype=torch.float32))
        else:
            self.register_buffer('nominal_phys', nominal_phys(n_phys))

        # Uncertainty weights (always created; participate in loss only when uncertainty=True)
        # Indices 0~2: data MSE of the three nodes; index 3: physics residual term
        self.log_vars = nn.Parameter(torch.zeros(4))

    def forward(self, enc_x, env_x, T_init):
        B, seq_len, _ = enc_x.shape
        T_init_expanded = T_init.expand(-1, seq_len, -1)
        enc_x_cat = torch.cat([enc_x, T_init_expanded], dim=-1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(enc_x.device)

        x_emb = self.enc_input_linear(enc_x_cat)
        x_emb = self.enc_pos_encoder(x_emb)
        z = self.transformer_encoder(x_emb, mask=causal_mask)

        if self.physics_source == 'learned':
            z_mean = z.mean(dim=1, keepdim=True)
            raw = self.physics_head(z_mean)
            bounded = torch.sigmoid(raw) * (self.phys_max - self.phys_min) + self.phys_min
            phys_params = bounded.expand(-1, seq_len, -1)
        elif self.physics_source == 'fixed':
            phys_params = self.nominal_phys.to(enc_x.device).view(1, 1, -1).expand(B, seq_len, -1)
        else:
            phys_params = None

        if self.physics_inject:
            dec_input = torch.cat([phys_params, env_x], dim=-1)
        else:
            dec_input = env_x

        dec_emb = self.dec_input_linear(dec_input)
        dec_emb = self.dec_pos_encoder(dec_emb)
        dec_output = self.transformer_decoder(tgt=dec_emb, memory=z, tgt_mask=causal_mask)
        temp_preds = self.temperature_head(dec_output)
        return temp_preds, phys_params


# =========================================================================
# [Deprecated] Forward-reconstruction physics loss: forward-integrate LPTN with learned physics parameters to reconstruct temperature curves
# (semi-implicit Euler: heat generation terms explicitly use current temperature, conduction terms implicitly, yielding a linear system)
# Note: this forward-integration form is numerically unstable (can diverge) and is no longer connected to any ablation variant;
#       the "reconstructed" variant now uses base.physics_loss_function (algebraic reconstruction residual divided by C).
# =========================================================================
def reconstruct_temperature(phys_vec, enc_inputs, env_inputs, T_init,
                            gmax_in, gmin_in, gmax_tgt, gmin_tgt):
    # phys_vec : (B, 13) per-unit physics parameters
    # enc_inputs: (B, seq, 10) normalized encoder inputs
    # env_inputs: (B, seq, 10) normalized environment inputs
    # T_init    : (B, 1, 3) normalized initial temperatures
    # Returns   : (B, seq, 3) reconstructed temperatures in real units (°C)
    B, seq, _ = enc_inputs.shape
    dt = base.PHYSICAL_DT
    dev = enc_inputs.device

    def rv_in(norm, col):
        return (norm * 0.5 + 0.5) * (gmax_in[col] - gmin_in[col]) + gmin_in[col]

    def rv_tgt(norm, col):
        return (norm * 0.5 + 0.5) * (gmax_tgt[col] - gmin_tgt[col]) + gmin_tgt[col]

    # Numerical stability: use float32 throughout the reconstruction process
    i_s = rv_in(enc_inputs[..., 2], "is").float()
    n_abs = torch.abs(rv_in(enc_inputs[..., 3], "speed").float()) + 1e-5
    T_cool = rv_in(env_inputs[..., 4], "water_outlet").float()
    T_amb = rv_in(env_inputs[..., 5], "ambient").float()
    n_k = n_abs / base.N_RATED
    i_k = i_s / base.I_RATED

    p = phys_vec.float()
    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = (p[:, i] for i in range(6))
    Cw, Cs, Cr = p[:, 6] * base.BASE_C, p[:, 7] * base.BASE_C, p[:, 8] * base.BASE_C
    Gsw = p[:, 9] * base.BASE_G
    Gcs = p[:, 10] * base.BASE_G
    Gsr_base = p[:, 11] * base.BASE_G
    Gram = p[:, 12] * base.BASE_G

    Tw = rv_tgt(T_init[:, 0, 0], "active_wind")
    Ts = rv_tgt(T_init[:, 0, 1], "stator")
    Tr = rv_tgt(T_init[:, 0, 2], "rotor")
    T_list = [torch.stack([Tw, Ts, Tr], dim=1)]

    for k in range(seq - 1):
        n_k_0 = n_k[:, k]; n_k_1 = n_k[:, k + 1]
        i_k_0 = i_k[:, k]; i_k_1 = i_k[:, k + 1]

        Pw_k = base.P_W_BASE * (i_k_0 ** 2) * (1.0 + base.ALPHA_CU * (Tw - 20.0)) * (1.0 + k_skin * (n_k_0 ** 2))
        Pw_k1 = base.P_W_BASE * (i_k_1 ** 2) * (1.0 + base.ALPHA_CU * (Tw - 20.0)) * (1.0 + k_skin * (n_k_1 ** 2))
        Ps_k = (k_h * n_k_0 * (i_k_0 ** 1.6) + k_c * (n_k_0 ** 2) * (i_k_0 ** 2)) * base.BASE_K
        Ps_k1 = (k_h * n_k_1 * (i_k_1 ** 1.6) + k_c * (n_k_1 ** 2) * (i_k_1 ** 2)) * base.BASE_K
        Pr_k = (k_r_eddy * (n_k_0 ** 2) * (i_k_0 ** 2) + k_r_wind * (n_k_0 ** 3)) * base.BASE_K
        Pr_k1 = (k_r_eddy * (n_k_1 ** 2) * (i_k_1 ** 2) + k_r_wind * (n_k_1 ** 3)) * base.BASE_K
        Gsr_k = Gsr_base * (1.0 + k_gap * (n_k_0 ** 0.8))
        Gsr_k1 = Gsr_base * (1.0 + k_gap * (n_k_1 ** 0.8))

        pw_avg = 0.5 * (Pw_k1 + Pw_k)
        ps_avg = 0.5 * (Ps_k1 + Ps_k)
        pr_avg = 0.5 * (Pr_k1 + Pr_k)
        t_cool_avg = 0.5 * (T_cool[:, k + 1] + T_cool[:, k])
        t_amb_avg = 0.5 * (T_amb[:, k + 1] + T_amb[:, k])
        Gsr_avg = 0.5 * (Gsr_k1 + Gsr_k)

        M_left = torch.zeros(B, 3, 3, device=dev)
        M_left[:, 0, 0] = 2 * Cw + dt * Gsw
        M_left[:, 0, 1] = -dt * Gsw
        M_left[:, 1, 0] = -dt * Gsw
        M_left[:, 1, 1] = 2 * Cs + dt * (Gcs + Gsw + Gsr_avg)
        M_left[:, 1, 2] = -dt * Gsr_avg
        M_left[:, 2, 1] = -dt * Gsr_avg
        M_left[:, 2, 2] = 2 * Cr + dt * (Gsr_avg + Gram)

        M_right = torch.zeros(B, 3, 3, device=dev)
        M_right[:, 0, 0] = 2 * Cw - dt * Gsw
        M_right[:, 0, 1] = dt * Gsw
        M_right[:, 1, 0] = dt * Gsw
        M_right[:, 1, 1] = 2 * Cs - dt * (Gcs + Gsw + Gsr_avg)
        M_right[:, 1, 2] = dt * Gsr_avg
        M_right[:, 2, 1] = dt * Gsr_avg
        M_right[:, 2, 2] = 2 * Cr - dt * (Gsr_avg + Gram)

        Bvec = torch.stack([2 * dt * pw_avg,
                            2 * dt * ps_avg + 2 * dt * Gcs * t_cool_avg,
                            2 * dt * pr_avg + 2 * dt * Gram * t_amb_avg], dim=1)

        T_k = torch.stack([Tw, Ts, Tr], dim=1)
        rhs = torch.bmm(M_right, T_k.unsqueeze(-1)).squeeze(-1) + Bvec
        T_next = torch.linalg.solve(M_left, rhs)
        Tw, Ts, Tr = T_next[:, 0], T_next[:, 1], T_next[:, 2]
        T_list.append(T_next)

    return torch.stack(T_list, dim=1)  # (B, seq, 3)


# =========================================================================
# "Conventional" physics residual: original ODE form (not divided by C) —— C·dT − (P + ΣG·ΔT)·dt
# Same structure as base.physics_loss_function; the only difference is that it is no longer divided by heat capacity C.
# The residual dimension becomes energy (J), normalized to dimensionless by characteristic energy NORM_TEMPERATURE·BASE_C,
# so as to keep the same order of magnitude as the "divided by C" version (dimension °C, divided by NORM_TEMPERATURE).
# =========================================================================
def physics_loss_conventional(phys_params, enc_inputs, env_inputs, temp_preds,
                              global_max_inputs, global_min_inputs,
                              global_max_target, global_min_target):
    delta_t = base.PHYSICAL_DT

    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = phys_params[..., 0:6].unbind(dim=-1)
    Cw_nn, Cs_nn, Cr_nn = phys_params[..., 6:9].unbind(dim=-1)
    Gsw_nn, Gcs_nn, Gsr_base_nn, Gram_nn = phys_params[..., 9:13].unbind(dim=-1)

    Cw, Cs, Cr = Cw_nn * base.BASE_C, Cs_nn * base.BASE_C, Cr_nn * base.BASE_C
    Gsw, Gcs, Gsr_base, Gram = Gsw_nn * base.BASE_G, Gcs_nn * base.BASE_G, Gsr_base_nn * base.BASE_G, Gram_nn * base.BASE_G

    def reverse_min_max(norm_val, col_name, is_target=False):
        max_v = global_max_target[col_name] if is_target else global_max_inputs[col_name]
        min_v = global_min_target[col_name] if is_target else global_min_inputs[col_name]
        return (norm_val * 0.5 + 0.5) * (max_v - min_v) + min_v

    i_s = reverse_min_max(enc_inputs[..., 2], "is")
    n_abs = torch.abs(reverse_min_max(enc_inputs[..., 3], "speed")) + 1e-5
    n_k = n_abs / base.N_RATED
    i_k = i_s / base.I_RATED

    T_cool = reverse_min_max(env_inputs[..., 4], "water_outlet")
    T_amb = reverse_min_max(env_inputs[..., 5], "ambient")
    T_w = reverse_min_max(temp_preds[..., 0], "active_wind", is_target=True)
    T_s = reverse_min_max(temp_preds[..., 1], "stator", is_target=True)
    T_r = reverse_min_max(temp_preds[..., 2], "rotor", is_target=True)

    P_w = base.P_W_BASE * (i_k ** 2) * (1.0 + base.ALPHA_CU * (T_w - 20.0)) * (1.0 + k_skin * (n_k ** 2))
    P_s = (k_h * n_k * (i_k ** 1.6) + k_c * (n_k ** 2) * (i_k ** 2)) * base.BASE_K
    P_r = (k_r_eddy * (n_k ** 2) * (i_k ** 2) + k_r_wind * (n_k ** 3)) * base.BASE_K
    Gsr_dynamic = Gsr_base * (1.0 + k_gap * (n_k ** 0.8))

    dTw = (T_w[:, 1:] - T_w[:, :-1])
    dTs = (T_s[:, 1:] - T_s[:, :-1])
    dTr = (T_r[:, 1:] - T_r[:, :-1])

    P_w_avg = 0.5 * (P_w[:, 1:] + P_w[:, :-1])
    P_s_avg = 0.5 * (P_s[:, 1:] + P_s[:, :-1])
    P_r_avg = 0.5 * (P_r[:, 1:] + P_r[:, :-1])

    T_w_avg = 0.5 * (T_w[:, 1:] + T_w[:, :-1])
    T_s_avg = 0.5 * (T_s[:, 1:] + T_s[:, :-1])
    T_r_avg = 0.5 * (T_r[:, 1:] + T_r[:, :-1])

    T_cool_avg = 0.5 * (T_cool[:, 1:] + T_cool[:, :-1])
    T_amb_avg = 0.5 * (T_amb[:, 1:] + T_amb[:, :-1])
    Gsr_avg = 0.5 * (Gsr_dynamic[:, 1:] + Gsr_dynamic[:, :-1])

    # Original form (not divided by C): C·dT − (P + ΣG·ΔT)·dt
    Res_w = Cw[:, 1:] * dTw - (P_w_avg + Gsw[:, 1:] * (T_s_avg - T_w_avg)) * delta_t
    Res_s = Cs[:, 1:] * dTs - (
            P_s_avg + Gcs[:, 1:] * (T_cool_avg - T_s_avg) + Gsw[:, 1:] * (T_w_avg - T_s_avg)
            + Gsr_avg * (T_r_avg - T_s_avg)) * delta_t
    Res_r = Cr[:, 1:] * dTr - (P_r_avg + Gsr_avg * (T_s_avg - T_r_avg) + Gram[:, 1:] * (T_amb_avg - T_r_avg)) * delta_t

    norm_energy = base.NORM_TEMPERATURE * base.BASE_C
    loss_res_w = torch.mean((Res_w / norm_energy) ** 2)
    loss_res_s = torch.mean((Res_s / norm_energy) ** 2)
    loss_res_r = torch.mean((Res_r / norm_energy) ** 2)
    loss_residual = loss_res_w + loss_res_s + loss_res_r

    dp_dt = (phys_params[:, 1:, :] - phys_params[:, :-1, :]) / delta_t
    loss_phy_smooth_1st = torch.mean(torch.abs(dp_dt)) / 13.0
    d2p_dt2 = (phys_params[:, 2:, :] - 2 * phys_params[:, 1:-1, :] + phys_params[:, :-2, :]) / (delta_t ** 2)
    loss_phy_smooth_2nd = torch.mean(torch.abs(d2p_dt2)) / 13.0
    loss_phy_smooth = loss_phy_smooth_1st + loss_phy_smooth_2nd

    return loss_residual, loss_phy_smooth


# =========================================================================
# 14-parameter NewLPTN physics loss (including k_gap_amb dynamic rotor-ambient conductance)
# reconstructed is verbatim identical to physics_loss_function in main_lightweight_NewLPTN.py,
# ensuring pitf_full(14) can reproduce the main result 0.79.
# =========================================================================
def newlptn_physics_loss_reconstructed(phys_params, enc_inputs, env_inputs, temp_preds,
                                       global_max_inputs, global_min_inputs,
                                       global_max_target, global_min_target):
    delta_t = base.PHYSICAL_DT

    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = phys_params[..., 0:6].unbind(dim=-1)
    Cw_nn, Cs_nn, Cr_nn = phys_params[..., 6:9].unbind(dim=-1)
    Gsw_nn, Gcs_nn, Gsr_base_nn, Gram_base_nn, k_gap_amb = phys_params[..., 9:14].unbind(dim=-1)

    Cw, Cs, Cr = Cw_nn * base.BASE_C, Cs_nn * base.BASE_C, Cr_nn * base.BASE_C
    Gsw, Gcs, Gsr_base, Gram_base = (Gsw_nn * base.BASE_G, Gcs_nn * base.BASE_G,
                                     Gsr_base_nn * base.BASE_G, Gram_base_nn * base.BASE_G)

    def reverse_min_max(norm_val, col_name, is_target=False):
        max_v = global_max_target[col_name] if is_target else global_max_inputs[col_name]
        min_v = global_min_target[col_name] if is_target else global_min_inputs[col_name]
        return (norm_val * 0.5 + 0.5) * (max_v - min_v) + min_v

    i_s = reverse_min_max(enc_inputs[..., 2], "is")
    n_abs = torch.abs(reverse_min_max(enc_inputs[..., 3], "speed")) + 1e-5
    n_k = n_abs / base.N_RATED
    i_k = i_s / base.I_RATED

    T_cool = reverse_min_max(env_inputs[..., 4], "water_outlet")
    T_amb = reverse_min_max(env_inputs[..., 5], "ambient")
    T_w = reverse_min_max(temp_preds[..., 0], "active_wind", is_target=True)
    T_s = reverse_min_max(temp_preds[..., 1], "stator", is_target=True)
    T_r = reverse_min_max(temp_preds[..., 2], "rotor", is_target=True)

    P_w = base.P_W_BASE * (i_k ** 2) * (1.0 + base.ALPHA_CU * (T_w - 20.0)) * (1.0 + k_skin * (n_k ** 2))
    P_s = (k_h * n_k * (i_k ** 1.6) + k_c * (n_k ** 2) * (i_k ** 2)) * base.BASE_K
    P_r = (k_r_eddy * (n_k ** 2) * (i_k ** 2) + k_r_wind * (n_k ** 3)) * base.BASE_K
    Gsr_dynamic = Gsr_base * (1.0 + k_gap * (n_k ** 0.8))
    Gram_dynamic = Gram_base * (1.0 + k_gap_amb * (n_k ** 0.8))

    dTw = (T_w[:, 1:] - T_w[:, :-1])
    dTs = (T_s[:, 1:] - T_s[:, :-1])
    dTr = (T_r[:, 1:] - T_r[:, :-1])

    P_w_avg = 0.5 * (P_w[:, 1:] + P_w[:, :-1])
    P_s_avg = 0.5 * (P_s[:, 1:] + P_s[:, :-1])
    P_r_avg = 0.5 * (P_r[:, 1:] + P_r[:, :-1])

    T_w_avg = 0.5 * (T_w[:, 1:] + T_w[:, :-1])
    T_s_avg = 0.5 * (T_s[:, 1:] + T_s[:, :-1])
    T_r_avg = 0.5 * (T_r[:, 1:] + T_r[:, :-1])

    T_cool_avg = 0.5 * (T_cool[:, 1:] + T_cool[:, :-1])
    T_amb_avg = 0.5 * (T_amb[:, 1:] + T_amb[:, :-1])
    Gsr_avg = 0.5 * (Gsr_dynamic[:, 1:] + Gsr_dynamic[:, :-1])
    Gram_avg = 0.5 * (Gram_dynamic[:, 1:] + Gram_dynamic[:, :-1])

    Res_w = dTw - (P_w_avg + Gsw[:, 1:] * (T_s_avg - T_w_avg)) / (Cw[:, 1:] + 1e-7) * delta_t
    Res_s = dTs - (P_s_avg + Gcs[:, 1:] * (T_cool_avg - T_s_avg) + Gsw[:, 1:] * (T_w_avg - T_s_avg)
                   + Gsr_avg * (T_r_avg - T_s_avg)) / (Cs[:, 1:] + 1e-7) * delta_t
    Res_r = dTr - (P_r_avg + Gsr_avg * (T_s_avg - T_r_avg) + Gram_avg * (T_amb_avg - T_r_avg)) / (Cr[:, 1:] + 1e-7) * delta_t

    loss_res_w = torch.mean((Res_w / base.NORM_TEMPERATURE) ** 2)
    loss_res_s = torch.mean((Res_s / base.NORM_TEMPERATURE) ** 2)
    loss_res_r = torch.mean((Res_r / base.NORM_TEMPERATURE) ** 2)
    loss_residual = loss_res_w + loss_res_s + loss_res_r

    dp_dt = (phys_params[:, 1:, :] - phys_params[:, :-1, :]) / delta_t
    loss_phy_smooth_1st = torch.mean(torch.abs(dp_dt)) / 13.0
    d2p_dt2 = (phys_params[:, 2:, :] - 2 * phys_params[:, 1:-1, :] + phys_params[:, :-2, :]) / (delta_t ** 2)
    loss_phy_smooth_2nd = torch.mean(torch.abs(d2p_dt2)) / 13.0
    loss_phy_smooth = loss_phy_smooth_1st + loss_phy_smooth_2nd

    return loss_residual, loss_phy_smooth


def newlptn_physics_loss_conventional(phys_params, enc_inputs, env_inputs, temp_preds,
                                      global_max_inputs, global_min_inputs,
                                      global_max_target, global_min_target):
    """Conventional residual (not divided by C): C·dT − (P + ΣG·ΔT)·dt, 14-parameter version."""
    delta_t = base.PHYSICAL_DT

    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = phys_params[..., 0:6].unbind(dim=-1)
    Cw_nn, Cs_nn, Cr_nn = phys_params[..., 6:9].unbind(dim=-1)
    Gsw_nn, Gcs_nn, Gsr_base_nn, Gram_base_nn, k_gap_amb = phys_params[..., 9:14].unbind(dim=-1)

    Cw, Cs, Cr = Cw_nn * base.BASE_C, Cs_nn * base.BASE_C, Cr_nn * base.BASE_C
    Gsw, Gcs, Gsr_base, Gram_base = (Gsw_nn * base.BASE_G, Gcs_nn * base.BASE_G,
                                     Gsr_base_nn * base.BASE_G, Gram_base_nn * base.BASE_G)

    def reverse_min_max(norm_val, col_name, is_target=False):
        max_v = global_max_target[col_name] if is_target else global_max_inputs[col_name]
        min_v = global_min_target[col_name] if is_target else global_min_inputs[col_name]
        return (norm_val * 0.5 + 0.5) * (max_v - min_v) + min_v

    i_s = reverse_min_max(enc_inputs[..., 2], "is")
    n_abs = torch.abs(reverse_min_max(enc_inputs[..., 3], "speed")) + 1e-5
    n_k = n_abs / base.N_RATED
    i_k = i_s / base.I_RATED

    T_cool = reverse_min_max(env_inputs[..., 4], "water_outlet")
    T_amb = reverse_min_max(env_inputs[..., 5], "ambient")
    T_w = reverse_min_max(temp_preds[..., 0], "active_wind", is_target=True)
    T_s = reverse_min_max(temp_preds[..., 1], "stator", is_target=True)
    T_r = reverse_min_max(temp_preds[..., 2], "rotor", is_target=True)

    P_w = base.P_W_BASE * (i_k ** 2) * (1.0 + base.ALPHA_CU * (T_w - 20.0)) * (1.0 + k_skin * (n_k ** 2))
    P_s = (k_h * n_k * (i_k ** 1.6) + k_c * (n_k ** 2) * (i_k ** 2)) * base.BASE_K
    P_r = (k_r_eddy * (n_k ** 2) * (i_k ** 2) + k_r_wind * (n_k ** 3)) * base.BASE_K
    Gsr_dynamic = Gsr_base * (1.0 + k_gap * (n_k ** 0.8))
    Gram_dynamic = Gram_base * (1.0 + k_gap_amb * (n_k ** 0.8))

    dTw = (T_w[:, 1:] - T_w[:, :-1])
    dTs = (T_s[:, 1:] - T_s[:, :-1])
    dTr = (T_r[:, 1:] - T_r[:, :-1])

    P_w_avg = 0.5 * (P_w[:, 1:] + P_w[:, :-1])
    P_s_avg = 0.5 * (P_s[:, 1:] + P_s[:, :-1])
    P_r_avg = 0.5 * (P_r[:, 1:] + P_r[:, :-1])

    T_w_avg = 0.5 * (T_w[:, 1:] + T_w[:, :-1])
    T_s_avg = 0.5 * (T_s[:, 1:] + T_s[:, :-1])
    T_r_avg = 0.5 * (T_r[:, 1:] + T_r[:, :-1])

    T_cool_avg = 0.5 * (T_cool[:, 1:] + T_cool[:, :-1])
    T_amb_avg = 0.5 * (T_amb[:, 1:] + T_amb[:, :-1])
    Gsr_avg = 0.5 * (Gsr_dynamic[:, 1:] + Gsr_dynamic[:, :-1])
    Gram_avg = 0.5 * (Gram_dynamic[:, 1:] + Gram_dynamic[:, :-1])

    Res_w = Cw[:, 1:] * dTw - (P_w_avg + Gsw[:, 1:] * (T_s_avg - T_w_avg)) * delta_t
    Res_s = Cs[:, 1:] * dTs - (P_s_avg + Gcs[:, 1:] * (T_cool_avg - T_s_avg) + Gsw[:, 1:] * (T_w_avg - T_s_avg)
                               + Gsr_avg * (T_r_avg - T_s_avg)) * delta_t
    Res_r = Cr[:, 1:] * dTr - (P_r_avg + Gsr_avg * (T_s_avg - T_r_avg) + Gram_avg * (T_amb_avg - T_r_avg)) * delta_t

    norm_energy = base.NORM_TEMPERATURE * base.BASE_C
    loss_res_w = torch.mean((Res_w / norm_energy) ** 2)
    loss_res_s = torch.mean((Res_s / norm_energy) ** 2)
    loss_res_r = torch.mean((Res_r / norm_energy) ** 2)
    loss_residual = loss_res_w + loss_res_s + loss_res_r

    dp_dt = (phys_params[:, 1:, :] - phys_params[:, :-1, :]) / delta_t
    loss_phy_smooth_1st = torch.mean(torch.abs(dp_dt)) / 13.0
    d2p_dt2 = (phys_params[:, 2:, :] - 2 * phys_params[:, 1:-1, :] + phys_params[:, :-2, :]) / (delta_t ** 2)
    loss_phy_smooth_2nd = torch.mean(torch.abs(d2p_dt2)) / 13.0
    loss_phy_smooth = loss_phy_smooth_1st + loss_phy_smooth_2nd

    return loss_residual, loss_phy_smooth


# =========================================================================
# Data preparation: reading, downsampling, feature engineering, splitting by profile, normalization, chunk packing
# =========================================================================
def prepare_data(split_mode='generalization'):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print("📂 Reading Paderborn measures_v2 dataset...")
    df = pd.read_csv(os.path.join(BASE_DIR, "dataset", "measures_v2.csv"))
    df = df.iloc[::base.DOWNSAMPLE_RATE, :].reset_index(drop=True)

    df["is"] = (df["i_d"] ** 2 + df["i_q"] ** 2) ** 0.5
    df["Ud"] = df["u_d"]
    df["Uq"] = df["u_q"]
    df["speed"] = df["motor_speed"]
    df["water_outlet"] = df["coolant"]
    df["active_wind"] = df["stator_winding"]
    df["stator"] = (df["stator_tooth"] + df["stator_yoke"]) / 2.0
    df["rotor"] = df["pm"]
    df["id"] = df["profile_id"]

    rolling_win = max(1, int(base.SMOOTHING_SECONDS / base.PHYSICAL_DT))
    df["is_mean_10s"] = df["is"].rolling(window=rolling_win, min_periods=1).mean()
    df["is_std_10s"] = df["is"].rolling(window=rolling_win, min_periods=1).std().fillna(0)
    df["speed_mean_10s"] = df["speed"].rolling(window=rolling_win, min_periods=1).mean()
    df["speed_std_10s"] = df["speed"].rolling(window=rolling_win, min_periods=1).std().fillna(0)

    # Split mode: 'original' = sequential 7:1:2 of the original paper (main result); 'generalization' = three-way generalization holdout (added for reviewer response).
    if split_mode == 'original':
        # Sequential split of the original script main_lightweight.py: TEST=first 20%, VAL=next 10%, train=last 70%.
        unique_ids = df['id'].unique()
        num_ids = len(unique_ids)
        num_test = max(1, int(num_ids * 0.2))
        num_val = max(1, int(num_ids * 0.1))
        TEST_PROFILES = list(unique_ids[:num_test])
        VAL_PROFILES = list(unique_ids[num_test:num_test + num_val])
        train_profiles = list(unique_ids[num_test + num_val:])
        TEST_SPLITS = {'Original': list(TEST_PROFILES)}
    else:
        # Leave-extreme-out temperature split: the highest-temperature profile is held out entirely as Test_Temperature,
        # the remaining pool is split alternately by i%10 into train/val/base_test (consistent with main_lightweight_newtest.py).
        summary = base.compute_profile_summary(df)
        summ = summary.set_index('profile_id')
        summary_sorted = summary.sort_values('temp_max', kind='stable').reset_index(drop=True)
        n_all = len(summary_sorted)
        n_temp = int(round(base.TEMP_HOLDOUT_FRAC * n_all))
        test_temperature = summary_sorted.tail(n_temp)['profile_id'].tolist()
        pool = summary_sorted.head(n_all - n_temp).reset_index(drop=True)
        train_profiles, VAL_PROFILES, base_test = [], [], []
        for i in range(len(pool)):
            pid = pool.loc[i, 'profile_id']
            r = i % 10
            if r == 0:
                VAL_PROFILES.append(pid)
            elif r in (1, 2):
                base_test.append(pid)
            else:
                train_profiles.append(pid)

        # (a) Unseen speed-torque combinations: profiles in the base holdout pool that fall in 2D grid cells not covered by the training set
        speed_edges = np.linspace(summary['speed_mean'].min(), summary['speed_mean'].max(), base.N_SPEED_BINS + 1)
        torque_edges = np.linspace(summary['torque_mean'].min(), summary['torque_mean'].max(), base.N_TORQUE_BINS + 1)

        def _cell(pid):
            s = int(np.digitize(summ.loc[pid, 'speed_mean'], speed_edges[1:-1]))
            t = int(np.digitize(summ.loc[pid, 'torque_mean'], torque_edges[1:-1]))
            return (s, t)

        train_cells = {_cell(pid) for pid in train_profiles}
        test_speedtorque = [pid for pid in base_test if _cell(pid) not in train_cells]

        # (c) Fully unseen operating conditions: base holdout pool + high-temperature holdout subset
        test_complete = list(base_test) + list(test_temperature)

        # Three generalization subsets (consistent with main_lightweight_newtest.py)
        TEST_SPLITS = {
            'CompleteUnseen': list(test_complete),
            'SpeedTorque': list(test_speedtorque),
            'Temperature': list(test_temperature),
        }
        TEST_PROFILES = list(test_complete)  # legacy interface compatibility: default full set = CompleteUnseen

    enc_inputs_cols = ["Ud", "Uq", "is", "speed", "water_outlet", "ambient",
                       "is_mean_10s", "is_std_10s", "speed_mean_10s", "speed_std_10s"]
    env_inputs_cols = enc_inputs_cols
    target_cols = ["active_wind", "stator", "rotor"]

    all_input_cols = list(set(enc_inputs_cols + env_inputs_cols))
    global_min_inputs = df[all_input_cols].min().to_dict()
    global_max_inputs = df[all_input_cols].max().to_dict()
    global_min_target = df[target_cols].min().to_dict()
    global_max_target = df[target_cols].max().to_dict()

    df_norm = df.copy()
    for col in all_input_cols:
        r = global_max_inputs[col] - global_min_inputs[col]
        df_norm[col] = ((df[col] - global_min_inputs[col]) / (r if r != 0 else 1e-5) - 0.5) * 2
    for col in target_cols:
        r = global_max_target[col] - global_min_target[col]
        df_norm[col] = ((df[col] - global_min_target[col]) / (r if r != 0 else 1e-5) - 0.5) * 2

    CHUNK_LEN = base.CHUNK_LEN
    train_profiles_data = []
    for curr_id in train_profiles:
        df_id = df_norm[df_norm['id'] == curr_id]
        enc_full = torch.tensor(df_id[enc_inputs_cols].values, dtype=torch.float32)
        env_full = torch.tensor(df_id[env_inputs_cols].values, dtype=torch.float32)
        tgt_full = torch.tensor(df_id[target_cols].values, dtype=torch.float32)
        n_chunks = len(df_id) // CHUNK_LEN
        id_chunks = []
        for i in range(n_chunks):
            s = i * CHUNK_LEN
            e = s + CHUNK_LEN
            id_chunks.append({'enc': enc_full[s:e], 'env': env_full[s:e], 'tgt': tgt_full[s:e]})
        if id_chunks:
            train_profiles_data.append(id_chunks)

    print(f"  Split result [{split_mode}]: train={len(train_profiles)} | val={len(VAL_PROFILES)} | "
          f"TEST_SPLITS={ {k: len(v) for k, v in TEST_SPLITS.items()} }")
    return (df_norm, train_profiles_data, train_profiles, VAL_PROFILES, TEST_PROFILES, TEST_SPLITS,
            enc_inputs_cols, env_inputs_cols, target_cols,
            global_min_inputs, global_max_inputs, global_min_target, global_max_target)


# =========================================================================
# Train one variant, return all history curves (including gradient norm)
# =========================================================================
def train_variant(cfg, model, train_profiles_data, VAL_PROFILES, df_norm,
                  enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt, epochs,
                  phys_n=13, data_ic=None):
    DEVICE = base.DEVICE
    CHUNK_LEN = base.CHUNK_LEN
    if data_ic is None:
        data_ic = base.DATA_IC
    # 14-parameter NewLPTN uses its own physics loss (including k_gap_amb dynamic Gram); 13-parameter uses base's loss
    if phys_n == 14:
        phy_loss_reconstructed = newlptn_physics_loss_reconstructed
        phy_loss_conventional = newlptn_physics_loss_conventional
    else:
        phy_loss_reconstructed = base.physics_loss_function
        phy_loss_conventional = physics_loss_conventional
    optimizer = torch.optim.Adam(model.parameters(), lr=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=base.ETA_MIN)
    scaler = torch.cuda.amp.GradScaler()

    ranges = torch.tensor([gmax_tgt[c] - gmin_tgt[c] for c in tgt_cols], dtype=torch.float32, device=DEVICE)
    mins = torch.tensor([gmin_tgt[c] for c in tgt_cols], dtype=torch.float32, device=DEVICE)
    scales = ranges / 2.0

    hist = dict(train=[], val=[], data=[], phy=[], grad=[], phys_params=[])
    start_time = time.time()
    phys_params = None

    for epoch in range(epochs):
        model.train()
        ep_train = ep_data = ep_phy = 0.0
        ep_grad = 0.0
        batch_counter = 0

        current_T_inits = [pc[0]['tgt'][0:1, :].to(DEVICE) for pc in train_profiles_data]
        max_chunks = max([len(pc) for pc in train_profiles_data])

        for c_idx in range(max_chunks):
            batch_enc, batch_env, batch_tgt, batch_Tinit, valid_idx = [], [], [], [], []
            for prof_idx, pc in enumerate(train_profiles_data):
                if c_idx < len(pc):
                    batch_enc.append(pc[c_idx]['enc'])
                    batch_env.append(pc[c_idx]['env'])
                    batch_tgt.append(pc[c_idx]['tgt'])
                    batch_Tinit.append(current_T_inits[prof_idx])
                    valid_idx.append(prof_idx)
            if len(batch_enc) == 0:
                break

            enc_inputs = torch.stack(batch_enc).to(DEVICE)
            env_inputs = torch.stack(batch_env).to(DEVICE)
            targets = torch.stack(batch_tgt).to(DEVICE)
            T_init = torch.stack(batch_Tinit).to(DEVICE)

            with torch.cuda.amp.autocast():
                temp_preds, phys_params = model(enc_inputs, env_inputs, T_init)

                with torch.no_grad():
                    for j, prof_idx in enumerate(valid_idx):
                        current_T_inits[prof_idx] = temp_preds[j, -1:, :].detach()

                # ---- Data loss (MSE + smoothness + IC), dimension °C ----
                err_real = (temp_preds - targets) * scales
                mse_w = torch.mean(err_real[..., 0] ** 2)
                mse_s = torch.mean(err_real[..., 1] ** 2)
                mse_r = torch.mean(err_real[..., 2] ** 2)

                if cfg['uncertainty']:
                    lv = model.log_vars
                    loss_data_mse = (mse_w * torch.exp(-lv[0]) + lv[0]
                                     + mse_s * torch.exp(-lv[1]) + lv[1]
                                     + mse_r * torch.exp(-lv[2]) + lv[2])
                else:
                    loss_data_mse = mse_w + mse_s + mse_r

                loss_ic = torch.mean(((temp_preds[:, 0:1, :] - T_init) * scales) ** 2)
                temp_delta_real = temp_preds * scales
                dT = (temp_delta_real[:, 1:, :] - temp_delta_real[:, :-1, :]) / base.PHYSICAL_DT
                loss_smooth_1st = torch.mean(torch.abs(dT)) / 3.0
                d2T = (temp_delta_real[:, 2:, :] - 2 * temp_delta_real[:, 1:-1, :]
                       + temp_delta_real[:, :-2, :]) / (base.PHYSICAL_DT ** 2)
                loss_smooth_2nd = torch.mean(torch.abs(d2T)) / 3.0
                loss_data_final = loss_data_mse + base.GAMMA_DATA_SMOOTH * (loss_smooth_1st + loss_smooth_2nd) \
                    + data_ic * loss_ic

                # ---- Physics loss ----
                if cfg['loss'] == 'none':
                    loss_phy_raw = None
                    loss_total = loss_data_final
                elif cfg['loss'] == 'conventional':
                    # Conventional residual: original ODE form (not divided by C) —— C·dT − (P + ΣG·ΔT)·dt
                    loss_res, loss_phy_smooth = phy_loss_conventional(
                        phys_params, enc_inputs, env_inputs, temp_preds, gmax_in, gmin_in, gmax_tgt, gmin_tgt)
                    loss_phy_raw = loss_res + base.BETA_PHY_SMOOTH * loss_phy_smooth
                    if cfg['uncertainty']:
                        loss_phy = loss_phy_raw * torch.exp(-model.log_vars[3]) + model.log_vars[3]
                    else:
                        loss_phy = loss_phy_raw
                    loss_total = loss_data_final + loss_phy
                elif cfg['loss'] == 'reconstructed':
                    # Algebraic reconstruction residual: divided-by-C form —— dT − (P + ΣG·ΔT)/C·dt (physics loss actually used in the paper)
                    loss_res, loss_phy_smooth = phy_loss_reconstructed(
                        phys_params, enc_inputs, env_inputs, temp_preds, gmax_in, gmin_in, gmax_tgt, gmin_tgt)
                    loss_phy_raw = loss_res + base.BETA_PHY_SMOOTH * loss_phy_smooth
                    if cfg['uncertainty']:
                        loss_phy = loss_phy_raw * torch.exp(-model.log_vars[3]) + model.log_vars[3]
                    else:
                        loss_phy = loss_phy_raw
                    loss_total = loss_data_final + loss_phy
                else:
                    raise ValueError(f"Unknown physics loss type: {cfg['loss']}")

            optimizer.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            # ---- Gradient L2 norm (before clipping) ----
            grad_norm_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm_sq += (p.grad.detach() ** 2).sum().item()
            grad_norm = math.sqrt(grad_norm_sq)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            ep_train += loss_total.item()
            ep_data += loss_data_final.item()
            if loss_phy_raw is not None:
                ep_phy += loss_phy_raw.item()
            ep_grad += grad_norm
            batch_counter += 1

        scheduler.step()
        hist['train'].append(ep_train / max(1, batch_counter))
        hist['data'].append(ep_data / max(1, batch_counter))
        hist['phy'].append(ep_phy / max(1, batch_counter))
        hist['grad'].append(ep_grad / max(1, batch_counter))

        if phys_params is not None:
            hist['phys_params'].append(phys_params.mean(dim=(0, 1)).detach().cpu().numpy())

        # ---- Validation set (chunked evaluation) ----
        model.eval()
        ep_val = 0.0
        val_cnt = 0
        with torch.no_grad():
            for curr_id in VAL_PROFILES:
                df_id = df_norm[df_norm['id'] == curr_id]
                enc_full = torch.tensor(df_id[enc_cols].values, dtype=torch.float32).to(DEVICE)
                env_full = torch.tensor(df_id[env_cols].values, dtype=torch.float32).to(DEVICE)
                tgt_full = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32).to(DEVICE)
                n_chunks = len(df_id) // CHUNK_LEN
                if n_chunks == 0:
                    continue
                last_T = None
                for i in range(n_chunks):
                    s = i * CHUNK_LEN
                    e = s + CHUNK_LEN
                    T_init = tgt_full[s:s + 1, :].unsqueeze(0) if i == 0 else last_T
                    v_pred, _ = model(enc_full[s:e].unsqueeze(0), env_full[s:e].unsqueeze(0), T_init)
                    last_T = v_pred[:, -1:, :].detach()
                    ep_val += nn.MSELoss()(v_pred, tgt_full[s:e].unsqueeze(0)).item()
                    val_cnt += 1
        hist['val'].append(ep_val / max(1, val_cnt))

        if (epoch + 1) % 10 == 0:
            el = time.time() - start_time
            print(f"  Epoch {epoch + 1:4d}/{epochs} | total {hist['train'][-1]:.4f} "
                  f"(data {hist['data'][-1]:.4f}, phy {hist['phy'][-1]:.4f}) | "
                  f"val {hist['val'][-1]:.4f} | grad {hist['grad'][-1]:.4f} | {el:.0f}s")

    return hist


# =========================================================================
# Streaming relay evaluation (causal growing window, consistent with the main script's evaluate_and_plot_relay inference protocol)
# Also outputs temperature curves from pure-physics LPTN forward integration (three-line comparison: true/predicted/LPTN)
# =========================================================================
def _relay_lptn_integration(learned_phys, enc_full, env_full, tgt_full, total_steps,
                            gmin_in, gmax_in, gmin_tgt, gmax_tgt, n_phys=13):
    # Pure-physics LPTN semi-implicit Euler forward integration (numpy version), identical to the main script, returning real units (°C)
    def rev_norm(val, col, is_target=False):
        mx = gmax_tgt[col] if is_target else gmax_in[col]
        mn = gmin_tgt[col] if is_target else gmin_in[col]
        return (val * 0.5 + 0.5) * (mx - mn) + mn

    phys = learned_phys
    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = phys[0:6]
    Cw, Cs, Cr = phys[6:9] * base.BASE_C
    Gsw, Gcs, Gsr_base = phys[9:12] * base.BASE_G
    Gram = phys[12] * base.BASE_G
    k_gap_amb = phys[13] if n_phys == 14 else None

    lptn_T = np.zeros((total_steps, 3))
    lptn_T[0] = np.array([rev_norm(tgt_full[0, 0].item(), "active_wind", True),
                          rev_norm(tgt_full[0, 1].item(), "stator", True),
                          rev_norm(tgt_full[0, 2].item(), "rotor", True)])
    enc_np = enc_full.cpu().numpy()
    env_np = env_full.cpu().numpy()
    dt = base.PHYSICAL_DT

    for k in range(total_steps - 1):
        Tw_k, Ts_k, Tr_k = lptn_T[k]
        n_abs_0 = np.abs(rev_norm(enc_np[k, 3], "speed")) + 1e-5
        n_abs_1 = np.abs(rev_norm(enc_np[k + 1, 3], "speed")) + 1e-5
        i_s_0 = rev_norm(enc_np[k, 2], "is")
        i_s_1 = rev_norm(enc_np[k + 1, 2], "is")
        n_k_0, n_k_1 = n_abs_0 / base.N_RATED, n_abs_1 / base.N_RATED
        i_k_0, i_k_1 = i_s_0 / base.I_RATED, i_s_1 / base.I_RATED

        Pw_k = base.P_W_BASE * (i_k_0 ** 2) * (1.0 + base.ALPHA_CU * (Tw_k - 20.0)) * (1.0 + k_skin * (n_k_0 ** 2))
        Pw_k1 = base.P_W_BASE * (i_k_1 ** 2) * (1.0 + base.ALPHA_CU * (Tw_k - 20.0)) * (1.0 + k_skin * (n_k_1 ** 2))
        Ps_k = (k_h * n_k_0 * (i_k_0 ** 1.6) + k_c * (n_k_0 ** 2) * (i_k_0 ** 2)) * base.BASE_K
        Ps_k1 = (k_h * n_k_1 * (i_k_1 ** 1.6) + k_c * (n_k_1 ** 2) * (i_k_1 ** 2)) * base.BASE_K
        Pr_k = (k_r_eddy * (n_k_0 ** 2) * (i_k_0 ** 2) + k_r_wind * (n_k_0 ** 3)) * base.BASE_K
        Pr_k1 = (k_r_eddy * (n_k_1 ** 2) * (i_k_1 ** 2) + k_r_wind * (n_k_1 ** 3)) * base.BASE_K
        Gsr_k = Gsr_base * (1.0 + k_gap * (n_k_0 ** 0.8))
        Gsr_k1 = Gsr_base * (1.0 + k_gap * (n_k_1 ** 0.8))
        if n_phys == 14:
            Gram_k = Gram * (1.0 + k_gap_amb * (n_k_0 ** 0.8))
            Gram_k1 = Gram * (1.0 + k_gap_amb * (n_k_1 ** 0.8))
            Gram_avg = 0.5 * (Gram_k1 + Gram_k)
        else:
            Gram_avg = Gram

        pw_avg = 0.5 * (Pw_k1 + Pw_k)
        ps_avg = 0.5 * (Ps_k1 + Ps_k)
        pr_avg = 0.5 * (Pr_k1 + Pr_k)
        t_cool_avg = 0.5 * (rev_norm(env_np[k + 1, 4], "water_outlet") + rev_norm(env_np[k, 4], "water_outlet"))
        t_amb_avg = 0.5 * (rev_norm(env_np[k + 1, 5], "ambient") + rev_norm(env_np[k, 5], "ambient"))
        Gsr_avg = 0.5 * (Gsr_k1 + Gsr_k)

        M_left = np.zeros((3, 3))
        M_left[0, 0] = 2 * Cw + dt * Gsw
        M_left[0, 1] = -dt * Gsw
        M_left[1, 0] = -dt * Gsw
        M_left[1, 1] = 2 * Cs + dt * (Gcs + Gsw + Gsr_avg)
        M_left[1, 2] = -dt * Gsr_avg
        M_left[2, 1] = -dt * Gsr_avg
        M_left[2, 2] = 2 * Cr + dt * (Gsr_avg + Gram_avg)

        M_right = np.zeros((3, 3))
        M_right[0, 0] = 2 * Cw - dt * Gsw
        M_right[0, 1] = dt * Gsw
        M_right[1, 0] = dt * Gsw
        M_right[1, 1] = 2 * Cs - dt * (Gcs + Gsw + Gsr_avg)
        M_right[1, 2] = dt * Gsr_avg
        M_right[2, 1] = dt * Gsr_avg
        M_right[2, 2] = 2 * Cr - dt * (Gsr_avg + Gram_avg)

        B = np.zeros(3)
        B[0] = 2 * dt * pw_avg
        B[1] = 2 * dt * ps_avg + 2 * dt * Gcs * t_cool_avg
        B[2] = 2 * dt * pr_avg + 2 * dt * Gram_avg * t_amb_avg

        lptn_T[k + 1] = np.linalg.solve(M_left, np.dot(M_right, lptn_T[k]) + B)
    return lptn_T


def evaluate_relay(model, df_norm, id_list, enc_cols, env_cols, tgt_cols,
                   gmin_in, gmax_in, gmin_tgt, gmax_tgt, learned_phys=None, n_phys=13):
    # Returns (true_norm, pred_norm, lptn_real, id_lengths)
    #   true_norm/pred_norm: normalized [-1,1]; lptn_real: real units (°C) or None (when no physics parameters)
    DEVICE = base.DEVICE
    CHUNK_LEN = base.CHUNK_LEN
    model.eval()
    all_true_n, all_pred_n, all_lptn = [], [], []
    id_lengths = []
    with torch.no_grad():
        for curr_id in id_list:
            df_id = df_norm[df_norm['id'] == curr_id]
            total_steps = len(df_id)
            if total_steps < CHUNK_LEN:
                continue
            enc_full = torch.tensor(df_id[enc_cols].values, dtype=torch.float32).to(DEVICE)
            env_full = torch.tensor(df_id[env_cols].values, dtype=torch.float32).to(DEVICE)
            tgt_full = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32).to(DEVICE)

            id_preds = torch.zeros_like(tgt_full)
            id_preds[0, :] = tgt_full[0, :]
            for t in range(total_steps):
                if t < CHUNK_LEN:
                    s, e, init_idx = 0, t + 1, 0
                else:
                    s = t - CHUNK_LEN + 1
                    e = t + 1
                    init_idx = s - 1
                enc_w = enc_full[s:e].unsqueeze(0)
                env_w = env_full[s:e].unsqueeze(0)
                T_init = id_preds[init_idx:init_idx + 1].unsqueeze(0)
                temp_preds, _ = model(enc_w, env_w, T_init)
                if t > 0:
                    id_preds[t] = temp_preds[0, -1, :]

            all_true_n.append(tgt_full.cpu().numpy())
            all_pred_n.append(id_preds.cpu().numpy())
            if learned_phys is not None:
                all_lptn.append(_relay_lptn_integration(learned_phys, enc_full, env_full, tgt_full,
                                                        total_steps, gmin_in, gmax_in, gmin_tgt, gmax_tgt, n_phys))
            id_lengths.append(total_steps)

    if not all_true_n:
        return None, None, None, []
    true_norm = np.concatenate(all_true_n, axis=0)
    pred_norm = np.concatenate(all_pred_n, axis=0)
    lptn_real = np.concatenate(all_lptn, axis=0) if all_lptn else None
    return true_norm, pred_norm, lptn_real, id_lengths


def save_and_plot_temperature(true_norm, pred_norm, lptn_real, id_lengths, tgt_cols,
                              gmin_tgt, gmax_tgt, variant, label, outdir, tag='Temperature'):
    # Export temperature estimation CSV (true/predicted/LPTN) and plot three-line comparison
    nodes = ['Winding', 'Stator', 'Rotor']

    def denorm(arr):
        out = np.zeros_like(arr)
        for j, col in enumerate(tgt_cols):
            r = gmax_tgt[col] - gmin_tgt[col]
            mn = gmin_tgt[col]
            out[:, j] = (arr[:, j] * 0.5 + 0.5) * r + mn
        return out

    true_real = denorm(true_norm)
    pred_real = denorm(pred_norm)

    # Filename: the Temperature split keeps the original name {variant}_Temperature_Estimation (to avoid the doubled name Temperature_Temperature)
    stem = f'{variant}_Temperature_Estimation' if tag == 'Temperature' else f'{variant}_{tag}_Temperature_Estimation'

    data = {'Sample_Index': np.arange(len(true_real))}
    for j, n in enumerate(nodes):
        data[f'{n}_True'] = true_real[:, j]
        data[f'{n}_PITF'] = pred_real[:, j]
        if lptn_real is not None:
            data[f'{n}_LPTN'] = lptn_real[:, j]
    pd.DataFrame(data).to_csv(os.path.join(ABLATION_RAW_DIR, f'{stem}.csv'), index=False)

    fig, axs = plt.subplots(3, 1, figsize=(18, 10), sharex=True)
    cum = np.cumsum([0] + id_lengths)
    for j in range(3):
        ax = axs[j]
        ax.plot(true_real[:, j], label='Measured', color='black', linewidth=1.2, alpha=0.9)
        ax.plot(pred_real[:, j], label='PI-TF Estimated', color='royalblue', linestyle='--', linewidth=1.2)
        if lptn_real is not None:
            ax.plot(lptn_real[:, j], label='LPTN Estimated', color='firebrick', linewidth=1.2, alpha=0.8)
        for b in cum[1:-1]:
            ax.axvline(x=b, color='navy', linestyle=':', linewidth=1.5, alpha=0.6)
        ax.margins(x=0)
        ax.set_title(f'{nodes[j]} Temperature ({label}, {tag})', fontweight='bold')
        ax.set_ylabel('Temperature (°C)')
        ax.grid(True, linestyle='-.', alpha=0.7)
        if j == 0:
            ax.legend(loc='upper left', ncol=3 if lptn_real is not None else 2)
    axs[-1].set_xlabel('Sample index')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'{stem}.svg'), format='svg', bbox_inches='tight')
    plt.close('all')


def compute_metrics(true_norm, pred_norm, tgt_cols, gmin_tgt, gmax_tgt):
    true_real = np.zeros_like(true_norm)
    pred_real = np.zeros_like(pred_norm)
    for j, col in enumerate(tgt_cols):
        r = gmax_tgt[col] - gmin_tgt[col]
        mn = gmin_tgt[col]
        true_real[:, j] = (true_norm[:, j] * 0.5 + 0.5) * r + mn
        pred_real[:, j] = (pred_norm[:, j] * 0.5 + 0.5) * r + mn

    err = true_real - pred_real
    flat_err = err.ravel()
    flat_true = true_real.ravel()
    mae = float(np.mean(np.abs(flat_err)))
    rmse = float(np.sqrt(np.mean(flat_err ** 2)))
    rng = float(np.max(flat_true) - np.min(flat_true))
    rng = rng if rng != 0 else 1e-5
    nrmse = rmse / rng * 100.0
    nmae = mae / rng * 100.0
    ss_res = float(np.sum(flat_err ** 2))
    ss_tot = float(np.sum((flat_true - np.mean(flat_true)) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-9)
    return dict(MAE=mae, RMSE=rmse, NRMSE=nrmse, NMAE=nmae, R2=r2)


def per_node_metrics(true_norm, pred_norm, tgt_cols, gmin_tgt, gmax_tgt):
    """Per-node MAE/RMSE/R2 (real units °C), node names Winding/Stator/Rotor."""
    names = ['Winding', 'Stator', 'Rotor']
    rows = []
    for j, col in enumerate(tgt_cols):
        r = gmax_tgt[col] - gmin_tgt[col]; mn = gmin_tgt[col]
        a = (true_norm[:, j] * 0.5 + 0.5) * r + mn
        p = (pred_norm[:, j] * 0.5 + 0.5) * r + mn
        err = p - a
        mae = float(np.mean(np.abs(err))); rmse = float(np.sqrt(np.mean(err ** 2)))
        r2 = float(1 - np.sum(err ** 2) / (np.sum((a - a.mean()) ** 2) + 1e-9))
        rows.append(dict(Node=names[j], MAE=mae, RMSE=rmse, R2=r2))
    return rows


# =========================================================================
# Plotting
# =========================================================================
def plot_loss_curves(hist, variant, label, outdir):
    epochs = np.arange(1, len(hist['train']) + 1)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    axs[0].plot(epochs, hist['train'], label='Total loss', color='blue', linewidth=1.5)
    axs[0].plot(epochs, hist['val'], label='Val loss', color='orange', linewidth=1.5)
    axs[0].set_xlabel('Epochs'); axs[0].set_ylabel('Loss'); axs[0].legend(); axs[0].grid(True, linestyle='--')
    axs[0].set_title(f'{label} — Total/Val Loss')
    axs[1].plot(epochs, hist['data'], label='Data loss', color='green', linewidth=1.5)
    axs[1].set_xlabel('Epochs'); axs[1].set_ylabel('Loss'); axs[1].legend(); axs[1].grid(True, linestyle='--')
    axs[1].set_title('Data loss')
    axs[2].plot(epochs, hist['phy'], label='Physics loss', color='red', linewidth=1.5)
    axs[2].set_xlabel('Epochs'); axs[2].set_ylabel('Loss'); axs[2].legend(); axs[2].grid(True, linestyle='--')
    axs[2].set_title('Physics loss')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'{variant}_Loss_Curves.svg'), format='svg', bbox_inches='tight')
    plt.close('all')


def plot_gradient_norm(hist, variant, label, outdir):
    epochs = np.arange(1, len(hist['grad']) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, hist['grad'], color='purple', linewidth=1.5, label='Gradient L2 norm (pre-clip)')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Gradient L2 Norm')
    ax.set_title(f'{label} — Gradient Norm vs Epoch')
    ax.grid(True, linestyle='--')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'{variant}_Gradient_Norm.svg'), format='svg', bbox_inches='tight')
    plt.close('all')


def plot_physics_params(hist, variant, label, outdir):
    if len(hist['phys_params']) == 0:
        return
    arr = np.array(hist['phys_params'])
    epochs = np.arange(1, len(arr) + 1)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    labels_k = ['k_skin', 'k_h', 'k_c', 'k_r_eddy', 'k_r_wind', 'k_gap']
    for i in range(6):
        axs[0].plot(epochs, arr[:, i], label=labels_k[i], linewidth=1.5)
    axs[0].set_title('Loss & Dyn Coefficients (k)'); axs[0].set_xlabel('Epochs'); axs[0].legend(); axs[0].grid(True, linestyle='--')
    labels_c = ['Cw', 'Cs', 'Cr']
    for i in range(6, 9):
        axs[1].plot(epochs, arr[:, i] * base.BASE_C, label=labels_c[i - 6], linewidth=1.5)
    axs[1].set_title('Heat Capacities (J/K)'); axs[1].set_xlabel('Epochs'); axs[1].legend(); axs[1].grid(True, linestyle='--')
    labels_g = ['Gsw', 'Gcs', 'Gsr_base', 'Gram']
    for i in range(9, 13):
        axs[2].plot(epochs, arr[:, i] * base.BASE_G, label=labels_g[i - 9], linewidth=1.5)
    axs[2].set_title('Conductances (W/K)'); axs[2].set_xlabel('Epochs'); axs[2].legend(); axs[2].grid(True, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'{variant}_Physics_Params.svg'), format='svg', bbox_inches='tight')
    plt.close('all')


# =========================================================================
# Main entry
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description='Reviewer-response ablation experiments')
    parser.add_argument('--variant', required=True, choices=list(VARIANT_CONFIGS.keys()),
                        help='Select the ablation variant to run')
    parser.add_argument('--epochs', type=int, default=1200, help='Number of training epochs (default 1200)')
    parser.add_argument('--seed', type=int, default=2026, help='Random seed (default 2026)')
    parser.add_argument('--split', choices=['original', 'generalization'], default='generalization',
                        help='Data split: original=sequential 7:1:2 of original paper (main result), generalization=three-way generalization holdout (reviewer supplement)')
    parser.add_argument('--phys-n', type=int, choices=[13, 14], default=13,
                        help='Number of physics parameters: 13=current code, 14=NewLPTN (model used for main result 0.785)')
    args = parser.parse_args()

    cfg = VARIANT_CONFIGS[args.variant]
    label = cfg['label']
    pcfg = phys_cfg(args.phys_n)
    base.seed_everything(seed=args.seed)
    # Determinism: force use_deterministic_algorithms so two runs with the same seed are bitwise identical
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("\n" + "=" * 80)
    print(f" Ablation variant: [{args.variant}] {label}")
    print(f" Switches: physics_head={cfg['source']} | physics_loss={cfg['loss']} | inject={cfg['inject']} | uncertainty={cfg['uncertainty']}")
    print(f" EPOCHS={args.epochs} | seed={args.seed} | split={args.split} | phys_n={args.phys_n}")
    print("=" * 80 + "\n")

    # Data
    (df_norm, train_profiles_data, train_profiles, VAL_PROFILES, TEST_PROFILES, TEST_SPLITS,
     enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt) = prepare_data(split_mode=args.split)

    # Model
    custom_nominal = None
    if cfg.get('identified_nominal'):
        # Use the 13 parameters identified by DPIU (per-unit, PHYS_NAMES order) as fixed values (oracle fixed)
        _order = ['k_skin', 'k_h', 'k_c', 'k_r_eddy', 'k_r_wind', 'k_gap',
                  'Cw', 'Cs', 'Cr', 'Gsw', 'Gcs', 'Gsr_base', 'Gram']
        _ip = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       'results_physics_pmsm', 'pmsm_learned_physics.csv'))
        custom_nominal = _ip.set_index('name').loc[_order, 'norm_mean'].values.astype('float32')
        print(f' [identified-nominal] Fixed parameters taken from pmsm_learned_physics: {np.round(custom_nominal,3)}')
    model = AblationTransformer(
        enc_in_dim=13, env_in_dim=10, hidden_dim=base.HIDDEN_DIM, output_dim=3,
        phys_head_dim=pcfg['phys_head_dim'], temp_head_dim=pcfg['temp_head_dim'],
        physics_source=cfg['source'], physics_inject=cfg['inject'],
        n_phys=args.phys_n, dec_ffn=pcfg['dec_ffn'],
        min_bounds=pcfg['min_bounds'], max_bounds=pcfg['max_bounds'],
        custom_nominal=custom_nominal).to(base.DEVICE)
    n_param = sum(p.numel() for p in model.parameters())
    print(f" Model parameter count: {n_param}\n")

    # Training
    hist = train_variant(cfg, model, train_profiles_data, VAL_PROFILES, df_norm,
                         enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt, args.epochs,
                         phys_n=args.phys_n, data_ic=pcfg['data_ic'])

    # Evaluation: causal growing-window streaming relay on each of the three generalization subsets (consistent with the main script's evaluate_and_plot_relay)
    learned_phys = hist['phys_params'][-1] if len(hist['phys_params']) > 0 else None
    split_metrics = {}
    pernode_rows = []
    for split_name, split_profiles in TEST_SPLITS.items():
        true_n, pred_n, lptn_real, id_lengths = evaluate_relay(
            model, df_norm, split_profiles, enc_cols, env_cols, tgt_cols,
            gmin_in, gmax_in, gmin_tgt, gmax_tgt, learned_phys, n_phys=args.phys_n)
        if true_n is not None:
            split_metrics[split_name] = compute_metrics(true_n, pred_n, tgt_cols, gmin_tgt, gmax_tgt)
            for r_ in per_node_metrics(true_n, pred_n, tgt_cols, gmin_tgt, gmax_tgt):
                r_.update(dict(Variant=args.variant, Split=split_name, Seed=args.seed))
                pernode_rows.append(r_)
            save_and_plot_temperature(true_n, pred_n, lptn_real, id_lengths, tgt_cols,
                                      gmin_tgt, gmax_tgt, args.variant, label, ABLATION_RESULTS_DIR,
                                      tag=split_name)
        else:
            split_metrics[split_name] = None

    # Save CSV
    epochs_arr = np.arange(1, args.epochs + 1)
    pd.DataFrame({
        'Epoch': epochs_arr,
        'Train_Total_Loss': hist['train'],
        'Validation_MSE': hist['val'],
        'Data_Loss': hist['data'],
        'Physics_Loss': hist['phy'],
        'Gradient_L2_Norm': hist['grad'],
    }).to_csv(os.path.join(ABLATION_RAW_DIR, f'{args.variant}_Loss_Grad.csv'), index=False)

    if len(hist['phys_params']) > 0:
        parr = np.array(hist['phys_params'])
        pcols = ['k_skin', 'k_h', 'k_c', 'k_r_eddy', 'k_r_wind', 'k_gap',
                 'Cw', 'Cs', 'Cr', 'Gsw', 'Gcs', 'Gsr_base', 'Gram']
        if args.phys_n == 14:
            pcols.append('k_gap_amb')
        pd.DataFrame(parr, columns=pcols
                     ).to_csv(os.path.join(ABLATION_RAW_DIR, f'{args.variant}_Physics_Params.csv'), index=False)

    # Append summary metrics to shared CSV: one row per (variant × split × seed)
    summary_path = os.path.join(ABLATION_RESULTS_DIR, 'ablation_summary.csv')
    rows = []
    for split_name in TEST_SPLITS:
        row = {'Variant': args.variant, 'Label': label, 'Split': split_name,
               'Physics_Head': cfg['source'], 'Physics_Loss': cfg['loss'],
               'Inject': cfg['inject'], 'Uncertainty': cfg['uncertainty'],
               'Seed': args.seed, 'Epochs': args.epochs}
        m = split_metrics[split_name]
        if m is not None:
            row.update(m)
        rows.append(row)
    new_df = pd.DataFrame(rows)
    if os.path.exists(summary_path):
        old_df = pd.read_csv(summary_path)
        if 'Seed' not in old_df.columns:
            old_df['Seed'] = 2026  # legacy version has no Seed column; all are seed-2026 results
        if 'Split' in old_df.columns:
            written_splits = list(TEST_SPLITS.keys())
            old_df = old_df[~((old_df['Variant'] == args.variant)
                              & (old_df['Split'].isin(written_splits))
                              & (old_df['Seed'] == args.seed))]
        else:
            old_df = pd.DataFrame()  # legacy version has no Split column; discard and regenerate
        new_df = pd.concat([old_df, new_df], ignore_index=True)
    new_df.to_csv(summary_path, index=False)

    # ---- Accumulate per-node metrics into per_node_summary.csv (Variant, Split, Seed, Node, MAE, RMSE, R2) ----
    if pernode_rows:
        pn_path = os.path.join(ABLATION_RESULTS_DIR, 'per_node_summary.csv')
        newpn = pd.DataFrame(pernode_rows)[['Variant', 'Split', 'Seed', 'Node', 'MAE', 'RMSE', 'R2']]
        if os.path.exists(pn_path):
            oldpn = pd.read_csv(pn_path)
            written = list(split_metrics.keys())
            oldpn = oldpn[~((oldpn['Variant'] == args.variant)
                            & (oldpn['Split'].isin(written))
                            & (oldpn['Seed'] == args.seed))]
            newpn = pd.concat([oldpn, newpn], ignore_index=True)
        newpn.to_csv(pn_path, index=False)

    # Plotting (loss/gradient/physics parameter curves are independent of split; plot only once)
    plot_loss_curves(hist, args.variant, label, ABLATION_RESULTS_DIR)
    plot_gradient_norm(hist, args.variant, label, ABLATION_RESULTS_DIR)
    plot_physics_params(hist, args.variant, label, ABLATION_RESULTS_DIR)

    print("\n" + "=" * 80)
    print(f" Variant [{args.variant}] finished")
    for split_name in TEST_SPLITS:
        m = split_metrics[split_name]
        if m is not None:
            print(f" [{split_name:14s}] MAE={m['MAE']:.3f}℃ | RMSE={m['RMSE']:.3f}℃ | "
                  f"NRMSE={m['NRMSE']:.2f}% | R²={m['R2']:.4f}")
    print(f" Results saved in: {ABLATION_RESULTS_DIR}")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()
