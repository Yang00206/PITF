# -*- coding: utf-8 -*-
"""Reverse cross-motor transfer pilot: SRM -> PMSM.
Steps: build UnifiedPI_TF(n_phys=14) for the 3-node PMSM 14-param LPTN,
load the shared layers (encoder / decoder / temperature head) from an
SRM-trained UnifiedPI_TF(n_phys=16) checkpoint, keep the specific layers
(physics_head, dec_input_linear) freshly initialized, fine-tune on PMSM
and evaluate on the Original test split with the same relay protocol.
"""
import os, sys, argparse, json, time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'srm'))
import ablation_study as abl
from unified_model import UnifiedPI_TF

base = abl.base
DEVICE = base.DEVICE
OUT = os.path.join(HERE, 'reverse_transfer_results')
os.makedirs(OUT, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--epochs', type=int, default=1200)
    ap.add_argument('--split', default='original')
    ap.add_argument('--srm-ckpt', type=str,
                    default=os.path.join(HERE, '..', 'srm', 'transfer_results',
                                         'srm_unified_fromscratch_s2026.pt'))
    ap.add_argument('--tag', type=str, default='reverse_SRM2PMSM')
    args = ap.parse_args()

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    base.seed_everything(seed=args.seed)

    (df_norm, train_profiles_data, train_profiles, VAL_PROFILES, TEST_PROFILES, TEST_SPLITS,
     enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt) = abl.prepare_data(args.split)
    pcfg = abl.phys_cfg(14)
    tgt_cols = ['active_wind', 'stator', 'rotor']

    model = UnifiedPI_TF(n_phys=14, phys_min=pcfg['min_bounds'], phys_max=pcfg['max_bounds'],
                         t_init_dim=3).to(DEVICE)
    srm_ck = torch.load(args.srm_ckpt, map_location=DEVICE, weights_only=False)
    src_shared = srm_ck['shared_state']
    model.load_shared_weights(src_shared)
    # verify: shared keys loaded, specific keys still random (not from SRM)
    print(f"[reverse] source: {args.srm_ckpt} (n_phys={srm_ck.get('n_phys')})")
    print(f"[reverse] shared={model.n_shared_params()}  specific={model.n_specific_params()}")
    print(f"[reverse] loaded shared keys: {len(src_shared)}")

    cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']
    t0 = time.time()
    hist = abl.train_variant(cfg, model, train_profiles_data, VAL_PROFILES, df_norm,
                             enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt,
                             args.epochs, phys_n=14, data_ic=pcfg['data_ic'])
    print(f"[reverse] training done in {time.time()-t0:.0f}s")

    learned_phys = hist['phys_params'][-1] if len(hist['phys_params']) > 0 else None
    g_rows, n_rows = [], []
    for split_name, split_profiles in TEST_SPLITS.items():
        true_n, pred_n, lptn_real, id_lengths = abl.evaluate_relay(
            model, df_norm, split_profiles, enc_cols, env_cols, tgt_cols,
            gmin_in, gmax_in, gmin_tgt, gmax_tgt, learned_phys, n_phys=14)
        if true_n is None:
            print(f"[reverse] {split_name}: no data"); continue
        m = abl.compute_metrics(true_n, pred_n, tgt_cols, gmin_tgt, gmax_tgt)
        g_rows.append(dict(direction='SRM->PMSM', seed=args.seed, split=split_name, **m))
        for r in abl.per_node_metrics(true_n, pred_n, tgt_cols, gmin_tgt, gmax_tgt):
            r.update(dict(direction='SRM->PMSM', seed=args.seed, split=split_name))
            n_rows.append(r)
        print(f"[reverse] {split_name}: " + '  '.join(f"{k}={v:.4f}" for k, v in m.items()))

    pd.DataFrame(g_rows).to_csv(os.path.join(OUT, f'reverse_global_{args.tag}_s{args.seed}.csv'), index=False)
    pd.DataFrame(n_rows).to_csv(os.path.join(OUT, f'reverse_pernode_{args.tag}_s{args.seed}.csv'), index=False)
    torch.save(dict(seed=args.seed, epochs=args.epochs, n_phys=14,
                    shared_state=model.shared_state_dict(), model_state=model.state_dict(),
                    metrics=g_rows, source=args.srm_ckpt),
               os.path.join(OUT, f'reverse_{args.tag}_s{args.seed}.pt'))
    print('saved to', OUT)


if __name__ == '__main__':
    main()
