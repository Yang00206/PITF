# -*- coding: utf-8 -*-
"""Diagnose 3-seed coverage: model quality (MAE) vs exchangeability (ci vs ei score shift)."""
import os, sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np, pandas as pd
import coverage_3seed as c3

NODES = ['Winding', 'Stator', 'Rotor']
SEEDS = [2026, 2027, 2028]
rows, prof_rows = [], []
try:
    from scipy.stats import ks_2samp
    HAVE_KS = True
except Exception:
    HAVE_KS = False

for s in SEEDS:
    d = c3.get_model(s, 1200)
    y, mu, res, lens = d['y'], d['mu'], d['res'], d['lens']
    err = np.abs(y - mu); norm = res + 0.1
    ci, ei = c3.split_by_parity(lens)
    # accuracy
    for j, n in enumerate(NODES):
        rows.append(dict(seed=s, level='MAE', node=n,
                         mae=float(err[:, j].mean()),
                         rmse=float(np.sqrt(np.mean((y[:, j]-mu[:, j])**2)))))
    # coverage halves
    for lvl in (0.90, 0.95):
        for j, n in enumerate(NODES):
            sco = err[:, j] / norm[:, j]
            q = float(np.quantile(sco[ci], lvl))
            cov_ci = float(np.mean(err[ci, j] <= q*norm[ci, j])*100)
            cov_ei = float(np.mean(err[ei, j] <= q*norm[ei, j])*100)
            cov_full = float(np.mean(err[:, j] <= q*norm[:, j])*100)
            need_ei = float(np.quantile(sco[ei], lvl))
            ks = float(ks_2samp(sco[ci], sco[ei]).statistic) if HAVE_KS else np.nan
            rows.append(dict(seed=s, level=int(lvl*100), node=n, mae=np.nan, rmse=np.nan,
                             q=q, cov_ci=cov_ci, cov_ei=cov_ei, cov_full=cov_full,
                             need_q_ei=need_ei, ratio=need_ei/q if q else np.nan,
                             med_s_ci=float(np.median(sco[ci])), med_s_ei=float(np.median(sco[ei])),
                             mean_res_ci=float(res[ci, j].mean()), mean_res_ei=float(res[ei, j].mean()),
                             ks=ks))
    # per-profile winding MAE and 90% coverage
    cum = np.cumsum([0]+list(lens))
    for i in range(len(lens)):
        a, b = cum[i], cum[i+1]
        j = 0
        sco = err[:, j] / norm[:, j]
        q = float(np.quantile(sco[ci], 0.90))
        prof_rows.append(dict(seed=s, profile=i, half=('ci' if i % 2 == 0 else 'ei'),
                              mae_w=float(err[a:b, j].mean()),
                              cov90_w=float(np.mean(err[a:b, j] <= q*norm[a:b, j])*100),
                              mean_res_w=float(res[a:b, j].mean())))

df = pd.DataFrame(rows); dp = pd.DataFrame(prof_rows)
df.to_csv('figure_data/coverage_diagnostic.csv', index=False)
dp.to_csv('figure_data/coverage_diagnostic_profiles.csv', index=False)

print('\n===== per-seed accuracy (full test) =====')
acc = df[df.level == 'MAE']
print(acc.pivot_table(index='node', columns='seed', values='mae').round(3).to_string())
print('\nRMSE:')
print(acc.pivot_table(index='node', columns='seed', values='rmse').round(3).to_string())

for lvl in (90, 95):
    print(f'\n===== {lvl}% : ci vs ei coverage =====')
    t = df[df.level == lvl]
    for _, r in t.iterrows():
        print(f"  s{r.seed} {r.node:8s} q={r.q:5.3f} cov_ci={r.cov_ci:5.1f} cov_ei={r.cov_ei:5.1f} "
              f"full={r.cov_full:5.1f} | need_q_ei={r.need_q_ei:5.3f} ratio={r.ratio:4.2f} "
              f"KS={r.ks:4.2f} | res ci/ei={r.mean_res_ci:4.2f}/{r.mean_res_ei:4.2f}")

print('\n===== per-profile winding MAE (full test) =====')
print(dp.pivot_table(index='profile', columns='seed', values='mae_w').round(2).to_string())
print('\n===== per-profile winding 90% coverage =====')
print(dp.pivot_table(index='profile', columns='seed', values='cov90_w').round(0).to_string())
print('\nsaved figure_data/coverage_diagnostic.csv / _profiles.csv')
