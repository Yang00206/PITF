# -*- coding: utf-8 -*-
"""Per-node split-conformal coverage for PI-TF, averaged over training seeds.
Protocol: calibrate per-node quantile on the parity-even test half (ci),
evaluate coverage on the full test set; report mean +/- std across seeds.
"""
import os, sys, argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ablation_study as abl
import dpiu_uncertainty as du

base = du.base
DEVICE = base.DEVICE
OUT_DIR = du.OUT_DIR
NODES = ['Winding', 'Stator', 'Rotor']


def split_by_parity(lens):
    cum = np.cumsum([0] + list(lens)); cal, ev = [], []
    for i in range(len(lens)):
        (cal if i % 2 == 0 else ev).append((cum[i], cum[i + 1]))
    cat = lambda seg: np.concatenate([np.arange(a, b) for a, b in seg]) if seg else np.array([], int)
    return cat(cal), cat(ev)


def get_model(seed, epochs, split='original', phys_n=13, force=False):
    torch.use_deterministic_algorithms(True)
    base.seed_everything(seed=seed)
    (df_norm, train_data, train_profiles, VAL_PROFILES, TEST_PROFILES, TEST_SPLITS,
     enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt) = abl.prepare_data(split)
    pcfg = abl.phys_cfg(phys_n)
    tgt_cols = ['active_wind', 'stator', 'rotor']
    cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']
    model = abl.AblationTransformer(
        enc_in_dim=13, env_in_dim=10, hidden_dim=base.HIDDEN_DIM, output_dim=3,
        phys_head_dim=pcfg['phys_head_dim'], temp_head_dim=pcfg['temp_head_dim'],
        physics_source=cfg['source'], physics_inject=cfg['inject'],
        n_phys=phys_n, dec_ffn=pcfg['dec_ffn'],
        min_bounds=pcfg['min_bounds'], max_bounds=pcfg['max_bounds']).to(DEVICE)
    ckpt = os.path.join(OUT_DIR, f'dpiu_accuracy_{split}_s{seed}.pt')
    if os.path.exists(ckpt) and not force:
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        print(f'[seed {seed}] loaded checkpoint', flush=True)
    else:
        print(f'[seed {seed}] training {epochs} epochs ...', flush=True)
        abl.train_variant(cfg, model, train_data, VAL_PROFILES, df_norm,
                          enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt,
                          epochs, phys_n=phys_n, data_ic=pcfg['data_ic'])
        torch.save(model.state_dict(), ckpt)
        print(f'[seed {seed}] saved checkpoint', flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    d = du.relay_gather(model, df_norm, list(TEST_PROFILES), enc_cols, env_cols, tgt_cols,
                        gmin_in, gmax_in, gmin_tgt, gmax_tgt)
    d['ids'] = list(TEST_PROFILES)
    return d


def coverage(d):
    err = np.abs(d['y'] - d['mu']); norm = d['res'] + 0.1
    ci, ei = split_by_parity(d['lens'])
    out = {}
    for lvl in (0.90, 0.95):
        for j in range(3):
            q = float(np.quantile(err[ci, j] / norm[ci, j], lvl))
            cov_full = float(np.mean(err[:, j] <= q * norm[:, j]) * 100)
            out[(lvl, j)] = (cov_full, float(np.mean(2 * q * norm[:, j])), q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027, 2028])
    ap.add_argument('--epochs', type=int, default=1200)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    rows = []
    for s in args.seeds:
        d = get_model(s, args.epochs, force=args.force)
        out = coverage(d)
        for lvl in (0.90, 0.95):
            for j in range(3):
                cov, w, q = out[(lvl, j)]
                rows.append(dict(seed=s, level=int(lvl * 100), node=NODES[j],
                                 coverage=cov, width=w, q=q))
        print(f'[seed {s}] ' + ' | '.join(
            f'{int(l*100)}%-{NODES[j]}={out[(l,j)][0]:.1f}%' for l in (0.90, 0.95) for j in range(3)), flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, 'figure_data'), exist_ok=True)
    csv = os.path.join(HERE, 'figure_data', 'coverage_3seed.csv')
    df.to_csv(csv, index=False)
    print('\n=== mean +/- std across seeds ===', flush=True)
    g = df.groupby(['level', 'node']).coverage.agg(['mean', 'std']).reset_index()
    for _, r in g.iterrows():
        print(f"  {int(r.level)}%  {r.node:8s}  {r['mean']:.1f} +/- {r['std']:.1f}%")
    print('saved', csv)


if __name__ == '__main__':
    main()
