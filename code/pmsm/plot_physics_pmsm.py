# -*- coding: utf-8 -*-
"""
Interpretable physical parameters (PMSM version, replacing the original SRM version)
  Option A: bar charts of the 13 learned physical parameters grouped by physical meaning (mean±std across test conditions)
            · Heat capacities Cw/Cs/Cr (J/K)       = params[6:9] × BASE_C(10000)
            · Conductances Gsw/Gcs/Gsr0/Gram(W/K)  = params[9:13] × BASE_G(30)
            · Loss coefficients (dimensionless, condition-dependent)
  Option B: substitute the model's own per-timestep learned parameters (per-chunk) into the LPTN for pure-physics forward integration,
            plotting "pure physics vs measured". Parameters vary with conditions, so each condition must use its own parameters and cannot be averaged across conditions.
Three nodes: winding↔stator(Gsw), stator↔coolant(Gcs), stator↔rotor(Gsr dynamic), rotor↔ambient(Gram).
Usage:
  python plot_physics_pmsm.py --split original --seed 2026
"""
import os
import sys
import argparse
import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ablation_study as abl
base = abl.base
DEVICE = base.DEVICE
OUT = os.path.join(HERE, 'results_physics_pmsm')
os.makedirs(OUT, exist_ok=True)

PHYS_NAMES_13 = ['k_skin', 'k_h', 'k_c', 'k_r_eddy', 'k_r_wind', 'k_gap',
                 'Cw', 'Cs', 'Cr', 'Gsw', 'Gcs', 'Gsr_base', 'Gram']


def build_model(phys_n):
    cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']
    pcfg = abl.phys_cfg(phys_n)
    return abl.AblationTransformer(
        enc_in_dim=13, env_in_dim=10, hidden_dim=base.HIDDEN_DIM, output_dim=3,
        phys_head_dim=pcfg['phys_head_dim'], temp_head_dim=pcfg['temp_head_dim'],
        physics_source=cfg['source'], physics_inject=cfg['inject'],
        n_phys=phys_n, dec_ffn=pcfg['dec_ffn'],
        min_bounds=pcfg['min_bounds'], max_bounds=pcfg['max_bounds']).to(DEVICE)


@torch.no_grad()
def profile_data_and_params(model, df_norm, cid, enc_cols, env_cols, tgt_cols):
    """Return the profile's (enc,env,tgt,N) and per-timestep parameter sequence ps(N,13) (constant within a chunk, broadcast per chunk)."""
    model.eval()
    df_id = df_norm[df_norm['id'] == cid]
    N = len(df_id)
    enc = torch.tensor(df_id[enc_cols].values, dtype=torch.float32).to(DEVICE)
    env = torch.tensor(df_id[env_cols].values, dtype=torch.float32).to(DEVICE)
    tgt = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32).to(DEVICE)
    ps = np.zeros((N, 13))
    C = base.CHUNK_LEN
    for i in range((N + C - 1) // C):
        s, e = i * C, min((i + 1) * C, N)
        _, ph = model(enc[s:e].unsqueeze(0), env[s:e].unsqueeze(0), tgt[s:s + 1].unsqueeze(0))
        ps[s:e] = ph[0, 0].cpu().numpy()
    return enc, env, tgt, N, ps, ps  # return ps for Option A; chunk means are computed below


def denorm(norm, gmin_tgt, gmax_tgt, tgt_cols):
    out = np.zeros_like(norm, dtype=np.float64)
    for j, c in enumerate(tgt_cols):
        out[:, j] = (norm[:, j] * 0.5 + 0.5) * (gmax_tgt[c] - gmin_tgt[c]) + gmin_tgt[c]
    return out


def make_step_terms(p, k, e_np, T, gmin_in, gmax_in):
    rev = lambda v, col, it=False: (v * 0.5 + 0.5) * (
        (gmax_tgt_g[col] if it else gmax_in[col]) - (gmin_tgt_g[col] if it else gmin_in[col])) + (
        gmin_tgt_g[col] if it else gmin_in[col])
    ks = p[0:6]
    Cw, Cs, Cr = p[6:9] * base.BASE_C
    Gsw, Gcs, Gsr, Gram = p[9:13] * base.BASE_G
    n0 = abs(rev(e_np[k, 3], 'speed')) / base.N_RATED
    n1 = abs(rev(e_np[k + 1, 3], 'speed')) / base.N_RATED
    i0 = rev(e_np[k, 2], 'is') / base.I_RATED
    i1 = rev(e_np[k + 1, 2], 'is') / base.I_RATED
    Tw = T[k, 0]
    Pw0 = base.P_W_BASE * i0 ** 2 * (1 + base.ALPHA_CU * (Tw - 20)) * (1 + ks[0] * n0 ** 2)
    Pw1 = base.P_W_BASE * i1 ** 2 * (1 + base.ALPHA_CU * (Tw - 20)) * (1 + ks[0] * n1 ** 2)
    Ps0 = (ks[1] * n0 * i0 ** 1.6 + ks[2] * n0 ** 2 * i0 ** 2) * base.BASE_K
    Ps1 = (ks[1] * n1 * i1 ** 1.6 + ks[2] * n1 ** 2 * i1 ** 2) * base.BASE_K
    Pr0 = (ks[3] * n0 ** 2 * i0 ** 2 + ks[4] * n0 ** 3) * base.BASE_K
    Pr1 = (ks[3] * n1 ** 2 * i1 ** 2 + ks[4] * n1 ** 3) * base.BASE_K
    Gsr0 = Gsr * (1 + ks[5] * n0 ** 0.8)
    Gsr1 = Gsr * (1 + ks[5] * n1 ** 0.8)
    return Cw, Cs, Cr, Gsw, Gcs, Gram, 0.5 * (Pw0 + Pw1), 0.5 * (Ps0 + Ps1), 0.5 * (Pr0 + Pr1), 0.5 * (Gsr0 + Gsr1)


def replay_perstep(ps, enc, env, tgt, N, gmin_in, gmax_in, gmin_tgt, gmax_tgt, tgt_cols):
    global gmax_tgt_g, gmin_tgt_g
    gmax_tgt_g, gmin_tgt_g = gmax_tgt, gmin_tgt
    rev = lambda v, col, it=False: (v * 0.5 + 0.5) * (
        (gmax_tgt[col] if it else gmax_in[col]) - (gmin_tgt[col] if it else gmin_in[col])) + (
        gmin_tgt[col] if it else gmin_in[col])
    e_np = enc.cpu().numpy(); v_np = env.cpu().numpy(); dt = base.PHYSICAL_DT
    T = np.zeros((N, 3))
    T[0] = [rev(tgt[0, j].item(), tgt_cols[j], True) for j in range(3)]
    for k in range(N - 1):
        Cw, Cs, Cr, Gsw, Gcs, Gram, pw, ps_, pr, Gsr = make_step_terms(ps[k], k, e_np, T, gmin_in, gmax_in)
        tc = 0.5 * (rev(v_np[k + 1, 4], 'water_outlet') + rev(v_np[k, 4], 'water_outlet'))
        ta = 0.5 * (rev(v_np[k + 1, 5], 'ambient') + rev(v_np[k, 5], 'ambient'))
        M = np.array([[2 * Cw + dt * Gsw, -dt * Gsw, 0],
                      [-dt * Gsw, 2 * Cs + dt * (Gcs + Gsw + Gsr), -dt * Gsr],
                      [0, -dt * Gsr, 2 * Cr + dt * (Gsr + Gram)]])
        R = np.array([[2 * Cw - dt * Gsw, dt * Gsw, 0],
                      [dt * Gsw, 2 * Cs - dt * (Gcs + Gsw + Gsr), dt * Gsr],
                      [0, dt * Gsr, 2 * Cr - dt * (Gsr + Gram)]])
        B = np.array([2 * dt * pw, 2 * dt * ps_ + 2 * dt * Gcs * tc, 2 * dt * pr + 2 * dt * Gram * ta])
        T[k + 1] = np.linalg.solve(M, R @ T[k] + B)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='original', choices=['original', 'generalization'])
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--phys-n', type=int, default=13)
    args = ap.parse_args()

    (df_norm, tr, trat, VAL, TEST_PROFILES, SPL, enc_cols, env_cols, tgt_cols, gmin_in, gmax_in,
     gmin_tgt, gmax_tgt) = abl.prepare_data(args.split)
    tgt_cols = ['active_wind', 'stator', 'rotor']

    ckpt = os.path.join(HERE, 'results_dpiu', f'dpiu_accuracy_{args.split}_s{args.seed}.pt')
    model = build_model(args.phys_n)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    print(f'[model loaded] {ckpt}')

    # ---- Per-condition parameters (for stability statistics in A) + per-timestep parameters (for replay in B) ----
    prof_mean, prof_ps, prof_data = [], {}, {}
    for cid in TEST_PROFILES:
        enc, env, tgt, N, ps, _ = profile_data_and_params(model, df_norm, cid, enc_cols, env_cols, tgt_cols)
        if N < base.CHUNK_LEN:
            continue
        prof_mean.append(ps.mean(0)); prof_ps[cid] = ps; prof_data[cid] = (enc, env, tgt, N)

    Pmat = np.stack(prof_mean)
    mean_p, std_p = Pmat.mean(0), Pmat.std(0)
    C_mean, C_std = mean_p[6:9] * base.BASE_C, std_p[6:9] * base.BASE_C
    G_mean, G_std = mean_p[9:13] * base.BASE_G, std_p[9:13] * base.BASE_G
    k_mean, k_std = mean_p[0:6], std_p[0:6]

    print(f'\n=== PMSM physical parameters (mean±std over {len(Pmat)} test conditions) ===')
    print('  Heat capacity J/K : ' + '  '.join(f'{n}={m:.0f}±{s:.0f}' for n, m, s in zip(['Cw', 'Cs', 'Cr'], C_mean, C_std)))
    print('  Conductance W/K : ' + '  '.join(f'{n}={m:.2f}±{s:.2f}' for n, m, s in zip(['Gsw', 'Gcs', 'Gsr0', 'Gram'], G_mean, G_std)))
    print('  Loss coefficients : ' + '  '.join(f'{n}={m:.3f}±{s:.3f}' for n, m, s in zip(PHYS_NAMES_13[:6], k_mean, k_std)))
    print('  Relative dispersion std/mean: ' + '  '.join(f'{n}={std_p[i]/max(mean_p[i],1e-9):.2f}' for i, n in enumerate(PHYS_NAMES_13)))

    # ================= Option A =================
    BLUE, LIGHT = '#0072b2', '#5b8db8'
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.7))

    def barpanel(ax, names, vals, errs, title, ylab, colors):
        bars = ax.bar(names, vals, yerr=errs, color=colors, edgecolor='none', width=0.62,
                      capsize=4, error_kw=dict(lw=1.1, ecolor='#444'))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.03, f'{v:.2f}' if v < 20 else f'{v:.0f}',
                    ha='center', va='bottom', fontsize=9)
        ax.set_ylabel(ylab, fontsize=11); ax.set_title(title, fontweight='bold', fontsize=12)
        ax.grid(True, axis='y', ls='-.', alpha=0.5)

    barpanel(axs[0], ['$C_w$', '$C_s$', '$C_r$'], C_mean, C_std, '(a) Heat capacities', 'J/K', [BLUE, LIGHT, LIGHT])
    barpanel(axs[1], ['$G_{sw}$', '$G_{cs}$', '$G_{sr0}$', '$G_{ram}$'], G_mean, G_std, '(b) Conductances', 'W/K', [BLUE, BLUE, LIGHT, LIGHT])
    barpanel(axs[2], ['$k_{skin}$', '$k_h$', '$k_c$', '$k_{r,e}$', '$k_{r,w}$', '$k_{gap}$'], k_mean, k_std,
             '(c) Loss coefficients', 'dimensionless', [LIGHT] * 5 + [BLUE])
    fig.suptitle('Learned physics parameters of the PMSM PI-TF (mean±std over test conditions)',
                 fontweight='bold', fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(OUT, 'pmsm_physics_params_bars.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)

    # ================= Option B: pure-physics replay with per-step parameters =================
    nodes = ['Winding', 'Stator', 'Rotor']
    all_err = [[] for _ in range(3)]
    curves = {}
    for cid in prof_ps:
        enc, env, tgt, N = prof_data[cid]
        T = replay_perstep(prof_ps[cid], enc, env, tgt, N, gmin_in, gmax_in, gmin_tgt, gmax_tgt, tgt_cols)
        meas = denorm(tgt.cpu().numpy(), gmin_tgt, gmax_tgt, tgt_cols)
        for j in range(3):
            all_err[j].append(np.abs(T[:, j] - meas[:, j]))
        curves[cid] = (T, meas)

    print('\n=== Pure-physics LPTN replay MAE (per-step parameters, pooled over all test conditions) ===')
    pooled = {}
    for j, n in enumerate(nodes):
        pooled[n] = float(np.mean(np.concatenate(all_err[j])))
        print(f'  {n:8s}: {pooled[n]:.2f} ℃')

    cand = [c for c in curves if 1000 <= len(curves[c][0]) <= 2400]
    cid = cand[0] if cand else list(curves.keys())[0]
    T, meas = curves[cid]
    n = min(1600, len(T)); t = np.arange(n)
    fig, axs = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    for j in range(3):
        ax = axs[j]
        ax.plot(t, meas[:n, j], color='black', lw=1.5, label='Measured')
        ax.plot(t, T[:n, j], color=BLUE, lw=1.2, label='Pure-physics LPTN replay')
        ax.set_ylabel(f'{nodes[j]} (°C)', fontsize=12)
        ax.set_title(f'{nodes[j]} — pure-physics replay (ID{int(cid)}, per-step learned params), '
                     f'MAE={np.mean(np.abs(T[:n, j]-meas[:n, j])):.2f}°C', fontweight='bold', fontsize=12)
        ax.grid(True, ls='-.', alpha=0.5)
        if j == 0:
            ax.legend(fontsize=10, frameon=False, loc='lower right')
    axs[-1].set_xlabel('Sample index', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'pmsm_lptn_replay_curves.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)

    pd.DataFrame({'name': PHYS_NAMES_13, 'norm_mean': mean_p, 'norm_std': std_p}).to_csv(
        os.path.join(OUT, 'pmsm_learned_physics.csv'), index=False)
    pd.DataFrame({'node': nodes, 'replay_MAE_C': [pooled[n] for n in nodes]}).to_csv(
        os.path.join(OUT, 'pmsm_replay_mae.csv'), index=False)
    print(f'\nFigures and parameters saved: {OUT}')


if __name__ == '__main__':
    main()
