# -*- coding: utf-8 -*-
"""3-seed coverage with a stratified random calibration split (per profile 60/40),
instead of the parity split. Same checkpoints, no retraining.
Reports held-out eval-half coverage and full-test coverage per node.
"""
import os, sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np, pandas as pd
import coverage_3seed as c3
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, 'figure_data')
os.makedirs(FIG_DIR, exist_ok=True)

NODES = ['Winding', 'Stator', 'Rotor']
SEEDS = [2026, 2027, 2028]
FRAC = 0.6
SPLIT_SEED = 0


def stratified_split(lens, frac=FRAC, seed=SPLIT_SEED):
    rng = np.random.RandomState(seed)
    cum = np.cumsum([0] + list(lens)); cal, ev = [], []
    for i in range(len(lens)):
        a, b = cum[i], cum[i + 1]
        idx = np.arange(a, b); rng.shuffle(idx)
        ncal = int(round(frac * len(idx)))
        cal.append(idx[:ncal]); ev.append(idx[ncal:])
    return np.concatenate(cal), np.concatenate(ev)


rows = []
for s in SEEDS:
    d = c3.get_model(s, 1200)
    y, mu, res, lens = d['y'], d['mu'], d['res'], d['lens']
    err = np.abs(y - mu); norm = res + 0.1
    ci, ei = stratified_split(lens)
    for lvl in (0.90, 0.95):
        for j, n in enumerate(NODES):
            sco = err[:, j] / norm[:, j]
            q = float(np.quantile(sco[ci], lvl))
            cov_ei = float(np.mean(err[ei, j] <= q * norm[ei, j]) * 100)
            cov_full = float(np.mean(err[:, j] <= q * norm[:, j]) * 100)
            w_ei = float(np.mean(2 * q * norm[ei, j]))
            rows.append(dict(seed=s, level=int(lvl * 100), node=n,
                             cov_eval=cov_ei, cov_full=cov_full, width_eval=w_ei, q=q))
    print(f'[seed {s}] ' + ' | '.join(
        f"{r['level']}%-{r['node']}={r['cov_eval']:.1f}%" for r in rows[-6:]), flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(FIG_DIR, 'coverage_3seed_randomsplit.csv'), index=False)
print('\n===== random-split per-seed (eval half) =====')
print(df.pivot_table(index=['level', 'node'], columns='seed', values='cov_eval').round(1).to_string())
print('\n===== 3-seed mean +/- std (eval half) =====')
g = df.groupby(['level', 'node']).cov_eval.agg(['mean', 'std']).reset_index()
for _, r in g.iterrows():
    print(f"  {int(r.level)}%  {r.node:8s}  {r['mean']:.1f} +/- {r['std']:.1f}")
print('\n===== 3-seed mean +/- std (full test, for comparison) =====')
gf = df.groupby(['level', 'node']).cov_full.agg(['mean', 'std']).reset_index()
for _, r in gf.iterrows():
    print(f"  {int(r.level)}%  {r.node:8s}  {r['mean']:.1f} +/- {r['std']:.1f}")
print('\n===== 3-seed mean interval width, eval half (degC) =====')
gw = df.groupby(['level', 'node']).width_eval.mean().reset_index()
for _, r in gw.iterrows():
    print(f"  {int(r.level)}%  {r.node:8s}  {r.width_eval:.2f}")
print('\nsaved figure_data/coverage_3seed_randomsplit.csv')
