# -*- coding: utf-8 -*-
"""
Physical-parameter identifiability (multiple seeds): under deterministic settings, train PI-TF once for each of seeds 2026/2027/2028,
extract the 13 parameters learned by each seed, and compare "across-seed" dispersion (CV) vs "across-condition" dispersion.
Small across-seed CV => different trainings converge to the same parameter set => identifiable/reproducible.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
import numpy as np
import torch
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
import ablation_study as abl
import plot_physics_pmsm as pp
base = abl.base; DEVICE = base.DEVICE

SEEDS = [2026, 2027, 2028]
NAMES = ['k_skin', 'k_h', 'k_c', 'k_r_eddy', 'k_r_wind', 'k_gap',
         'Cw', 'Cs', 'Cr', 'Gsw', 'Gcs', 'Gsr_base', 'Gram']
GROUP = ['k'] * 6 + ['C'] * 3 + ['G'] * 4

(df_norm, tr, trat, VAL, TEST_PROFILES, SPL, enc_cols, env_cols, tgt_cols,
 gmin_in, gmax_in, gmin_tgt, gmax_tgt) = abl.prepare_data('original')
cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']; pcfg = abl.phys_cfg(13)


def train_and_extract(seed):
    """Deterministically train once, returning (per-condition parameter mean) and the parameter matrix of all conditions for cross-condition std."""
    base.seed_everything(seed)
    torch.use_deterministic_algorithms(True)
    model = pp.build_model(13)
    print(f'\n[seed {seed}] training...')
    abl.train_variant(cfg, model, tr, VAL, df_norm, enc_cols, env_cols, tgt_cols,
                      gmin_in, gmax_in, gmin_tgt, gmax_tgt, 1200, phys_n=13, data_ic=pcfg['data_ic'])
    model.eval()
    cond = np.stack([pp.profile_data_and_params(model, df_norm, cid, enc_cols, env_cols, tgt_cols)[4].mean(0)
                     for cid in TEST_PROFILES])   # (ncond,13)
    return cond.mean(0), cond


per_seed, per_cond_by_seed = [], []
for s in SEEDS:
    m, conds = train_and_extract(s)
    per_seed.append(m); per_cond_by_seed.append(conds)
P = np.stack(per_seed)                      # (nseed,13) cross-condition mean of each seed


def to_phys(v):
    o = v.copy(); o[6:9] = v[6:9] * base.BASE_C; o[9:13] = v[9:13] * base.BASE_G; return o


Pp = np.array([to_phys(p) for p in P])      # (nseed,13) in physical units
mean_across_seeds = Pp.mean(0)
std_across_seeds = Pp.std(0, ddof=1)
cv_seeds = std_across_seeds / np.abs(mean_across_seeds)
# Cross-condition std (using the condition matrix of seed 2026)
cond0 = np.array([to_phys(c) for c in per_cond_by_seed[0]])
cv_cond = cond0.std(0, ddof=1) / np.abs(cond0.mean(0))

df = pd.DataFrame({'group': GROUP, 'parameter': NAMES})
for i, s in enumerate(SEEDS):
    df[f'seed{s}'] = Pp[i]
df['mean_across_seeds'] = mean_across_seeds
df['std_across_seeds'] = std_across_seeds
df['CV_across_seeds'] = cv_seeds
df['CV_across_conditions'] = cv_cond
os.makedirs(os.path.join(HERE, 'figure_data'), exist_ok=True)
df.to_csv(os.path.join(HERE, 'figure_data', 'params_identifiability.csv'), index=False)

pd.set_option('display.float_format', lambda x: f'{x:.4g}')
print('\n===== Across-seed vs across-condition dispersion =====')
print(df[['parameter', 'mean_across_seeds', 'std_across_seeds', 'CV_across_seeds', 'CV_across_conditions']].to_string(index=False))
print('\nSaved: figure_data/params_identifiability.csv')
