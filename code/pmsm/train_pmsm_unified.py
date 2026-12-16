# -*- coding: utf-8 -*-
"""Train the PMSM unified source model for cross-motor transfer (PMSM -> SRM).

The three-node PMSM LPTN (14 physical parameters, including the dynamic
rotor-to-ambient conductance) is embedded in UnifiedPI_TF (n_phys=14,
three temperature outputs). The trained shared layers (encoder, decoder,
temperature head) are saved to transfer_results/pmsm_unified.pt and loaded
by train_srm_unified.py (--load-shared) for the SRM transfer experiments.
"""
import os
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ablation_study as abl
from unified_model import UnifiedPI_TF

base = abl.base
DEVICE = base.DEVICE
OUT = os.path.join(HERE, 'transfer_results')
os.makedirs(OUT, exist_ok=True)


def train_pmsm_unified(seed=2026, epochs=1200, split='original'):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    base.seed_everything(seed=seed)

    (df_norm, train_profiles_data, train_profiles, VAL_PROFILES, TEST_PROFILES, TEST_SPLITS,
     enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt) = abl.prepare_data(split)
    pcfg = abl.phys_cfg(14)
    tgt_cols = ['active_wind', 'stator', 'rotor']

    model = UnifiedPI_TF(n_phys=14, phys_min=pcfg['min_bounds'], phys_max=pcfg['max_bounds'],
                         t_init_dim=3).to(DEVICE)
    print(f'Unified PI-TF: n_phys=14 | shared={model.n_shared_params()} '
          f'| specific={model.n_specific_params()}', flush=True)

    cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']
    t0 = time.time()
    hist = abl.train_variant(cfg, model, train_profiles_data, VAL_PROFILES, df_norm,
                             enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt,
                             epochs, phys_n=14, data_ic=pcfg['data_ic'])
    print(f'Training finished in {time.time() - t0:.0f} s', flush=True)

    learned_phys = hist['phys_params'][-1] if len(hist['phys_params']) > 0 else None
    metrics = {}
    for split_name, split_profiles in TEST_SPLITS.items():
        true_n, pred_n, lptn_real, id_lengths = abl.evaluate_relay(
            model, df_norm, split_profiles, enc_cols, env_cols, tgt_cols,
            gmin_in, gmax_in, gmin_tgt, gmax_tgt, learned_phys, n_phys=14)
        if true_n is None:
            continue
        metrics[split_name] = abl.compute_metrics(true_n, pred_n, tgt_cols, gmin_tgt, gmax_tgt)
        print(f'[{split_name}] ' + '  '.join(f'{k}={v:.4f}' for k, v in metrics[split_name].items()),
              flush=True)

    ckpt = {
        'seed': seed,
        'epochs': epochs,
        'n_phys': 14,
        'model_state': model.state_dict(),
        'shared_state': model.shared_state_dict(),
        'phys_min': pcfg['min_bounds'],
        'phys_max': pcfg['max_bounds'],
        'metrics': metrics,
    }
    path = os.path.join(OUT, 'pmsm_unified.pt')
    torch.save(ckpt, path)
    print('saved', path)


if __name__ == '__main__':
    train_pmsm_unified(seed=2026, epochs=1200)
