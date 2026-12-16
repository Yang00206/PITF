# -*- coding: utf-8 -*-
"""Re-export origin_point_interval_ALL with stratified-random-split conformal
calibration (seed 2026), matching the 3-seed coverage protocol."""
import os, sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ablation_study as abl
import dpiu_uncertainty as du

base = du.base; DEVICE = base.DEVICE; OUT_DIR = du.OUT_DIR
SEED, SPLIT, PHYS_N, FRAC, SPLIT_SEED, WARM = 2026, 'original', 13, 0.6, 0, 160

torch.use_deterministic_algorithms(True)
base.seed_everything(SEED)
(df_norm, train_data, train_profiles, VAL_PROFILES, TEST_PROFILES, TEST_SPLITS,
 enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt) = abl.prepare_data(SPLIT)
pcfg = abl.phys_cfg(PHYS_N); tgt_cols = ['active_wind', 'stator', 'rotor']
cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']
model = abl.AblationTransformer(
    enc_in_dim=13, env_in_dim=10, hidden_dim=base.HIDDEN_DIM, output_dim=3,
    phys_head_dim=pcfg['phys_head_dim'], temp_head_dim=pcfg['temp_head_dim'],
    physics_source=cfg['source'], physics_inject=cfg['inject'], n_phys=PHYS_N,
    dec_ffn=pcfg['dec_ffn'], min_bounds=pcfg['min_bounds'], max_bounds=pcfg['max_bounds']).to(DEVICE)
ckpt = os.path.join(OUT_DIR, f'dpiu_accuracy_{SPLIT}_s{SEED}.pt')
model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
for p in model.parameters(): p.requires_grad_(False)
ids = list(TEST_PROFILES)
d = du.relay_gather(model, df_norm, ids, enc_cols, env_cols, tgt_cols,
                    gmin_in, gmax_in, gmin_tgt, gmax_tgt)
y, mu, res, lens = d['y'], d['mu'], d['res'], d['lens']
N = len(y); assert sum(lens) == N
err = np.abs(y - mu); norm = res + 0.1

# stratified random calibration split (per profile 60/40)
rng = np.random.RandomState(SPLIT_SEED); cum = np.cumsum([0] + list(lens)); ci = []
for i in range(len(lens)):
    a, b = cum[i], cum[i+1]
    idx = np.arange(a, b); rng.shuffle(idx)
    ci.append(idx[:int(round(FRAC * len(idx)))])
ci = np.concatenate(ci)
q = {(lvl, j): float(np.quantile(err[ci, j] / norm[ci, j], lvl))
     for lvl in (0.90, 0.95) for j in range(3)}

profile_ids = np.repeat(np.array(ids), np.array(lens))
sip = np.concatenate([np.arange(L) for L in lens])
out = pd.DataFrame({'profile_id': profile_ids, 'sample_global': np.arange(N),
                    'sample_in_profile': sip})
NODES = ['Winding', 'Stator', 'Rotor']
for j, n in enumerate(NODES):
    out[f'{n}_Measured'] = y[:, j]
    out[f'{n}_mu'] = mu[:, j]
    for lvl, tag in [(0.90, '90'), (0.95, '95')]:
        half = q[(lvl, j)] * norm[:, j]
        out[f'{n}_Lower{tag}'] = mu[:, j] - half
        out[f'{n}_Upper{tag}'] = mu[:, j] + half

fp = 'figure_data/origin_point_interval_ALL_randomsplit.csv'
fw = 'figure_data/origin_point_interval_ALL_randomsplit_nowarmup.csv'
out.to_csv(fp, index=False)
out[out.sample_in_profile >= WARM].to_csv(fw, index=False)

print('q:', {f'{int(l*100)}%-{NODES[j]}': round(q[(l, j)], 3) for l in (0.90, 0.95) for j in range(3)})
for tag, df in [('full', out), ('nowarmup', out[out.sample_in_profile >= WARM])]:
    print(f'\n[{tag}] n={len(df)}')
    for lvl, t in [(0.90, '90'), (0.95, '95')]:
        covs = []
        for j, n in enumerate(NODES):
            c = np.mean((df[f'{n}_Measured'] >= df[f'{n}_Lower{t}']) &
                        (df[f'{n}_Measured'] <= df[f'{n}_Upper{t}'])) * 100
            w = np.mean(df[f'{n}_Upper{t}'] - df[f'{n}_Lower{t}'])
            covs.append(f'{n}={c:.1f}% (w={w:.2f})')
        print(f'  {t}%: ' + ' | '.join(covs))
print('\nsaved', fp, '\n      ', fw)
