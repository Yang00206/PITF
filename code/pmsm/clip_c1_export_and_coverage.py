# -*- coding: utf-8 -*-
"""c=1.0 residual saturation:
 (1) 3-seed stratified-random-split coverage with norm = min(|Res|,1.0)+0.1
 (2) re-export seed2026 interval CSVs (full + NaN-padded nowarmup) with same norm
"""
import os, sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import coverage_3seed as c3
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, 'figure_data')
os.makedirs(FIG_DIR, exist_ok=True)

C = 1.0; FRAC = 0.6; SPLIT_SEED = 0; WARM = 160
NODES = ['Winding', 'Stator', 'Rotor']
SEEDS = [2026, 2027, 2028]


def strat(lens):
    rng = np.random.RandomState(SPLIT_SEED); cum = np.cumsum([0] + list(lens))
    ci, ei = [], []
    for i in range(len(lens)):
        a, b = cum[i], cum[i+1]
        idx = np.arange(a, b); rng.shuffle(idx)
        n = int(round(FRAC * len(idx))); ci.append(idx[:n]); ei.append(idx[n:])
    return np.concatenate(ci), np.concatenate(ei)


rows = []
for s in SEEDS:
    d = c3.get_model(s, 1200)
    y, mu, res, lens = d['y'], d['mu'], d['res'], d['lens']
    err = np.abs(y - mu)
    norm = np.minimum(res, C) + 0.1
    ci, ei = strat(lens)
    for lvl in (0.90, 0.95):
        for j, n in enumerate(NODES):
            sco = err[:, j] / norm[:, j]
            q = float(np.quantile(sco[ci], lvl))
            cov_ei = float(np.mean(err[ei, j] <= q * norm[ei, j]) * 100)
            cov_full = float(np.mean(err[:, j] <= q * norm[:, j]) * 100)
            rows.append(dict(seed=s, level=int(lvl*100), node=n, cov_eval=cov_ei,
                             cov_full=cov_full, width_eval=float(np.mean(2*q*norm[ei, j])), q=q))
    print(f"[seed {s}] " + ' | '.join(
        f"{r['level']}%-{r['node']}={r['cov_eval']:.1f}%" for r in rows[-6:]), flush=True)

    if s == 2026:
        # profile order from the test profiles used for relay gathering
        order = list(d['ids'])
        assert sum(lens) == len(y)
        profile_ids = np.repeat(np.array(order), np.array(lens))
        sip = np.concatenate([np.arange(L) for L in lens])
        out = pd.DataFrame({'profile_id': profile_ids,
                            'sample_global': np.arange(len(y)),
                            'sample_in_profile': sip})
        for j, n in enumerate(NODES):
            out[f'{n}_Measured'] = y[:, j]; out[f'{n}_mu'] = mu[:, j]
            for lvl, tag in [(0.90, '90'), (0.95, '95')]:
                q = float(np.quantile(err[ci, j] / norm[ci, j], lvl))
                half = q * norm[:, j]
                out[f'{n}_Lower{tag}'] = mu[:, j] - half
                out[f'{n}_Upper{tag}'] = mu[:, j] + half
        out.to_csv(os.path.join(FIG_DIR, 'origin_point_interval_ALL_randomsplit_c1.csv'), index=False)
        nw = out.copy()
        mask = nw['sample_in_profile'] < WARM
        vc = [c for c in nw.columns if c not in ('profile_id', 'sample_global', 'sample_in_profile')]
        nw.loc[mask, vc] = np.nan
        nw.to_csv(os.path.join(FIG_DIR, 'origin_point_interval_ALL_randomsplit_c1_nowarmup.csv'), index=False)
        print(f'  exported c1 CSV: full={len(out)} nowarmup(NaN-filled)={len(nw)} nan_rows={int(mask.sum())}', flush=True)
        # quick width check on the 22000-23000 segment
        seg = (out.sample_global >= 22000) & (out.sample_global <= 23000)
        w = (out['Rotor_Upper90'] - out['Rotor_Lower90'])[seg]
        print(f'  rotor w90 in 22000-23000: mean={w.mean():.2f} max={w.max():.2f}', flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(FIG_DIR, 'coverage_3seed_randomsplit_c1.csv'), index=False)
print('\n=== 3-seed mean +/- std (eval half, c=1.0) ===')
g = df.groupby(['level', 'node']).cov_eval.agg(['mean', 'std']).reset_index()
for _, r in g.iterrows():
    print(f"  {int(r.level)}%  {r.node:8s}  {r['mean']:.1f} +/- {r['std']:.1f}")
print('\n=== 3-seed mean interval width (eval half, degC, c=1.0) ===')
for _, r in df.groupby(['level', 'node']).width_eval.mean().reset_index().iterrows():
    print(f"  {int(r.level)}%  {r.node:8s}  {r.width_eval:.2f}")
print('\nsaved coverage_3seed_randomsplit_c1.csv')
