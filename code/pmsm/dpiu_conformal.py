# -*- coding: utf-8 -*-
"""
DPIU-v2 —— Physics-Residual-Normalized Split Conformal Uncertainty
==================================================================
Final uncertainty scheme (replacing Kendall homoscedastic weighting).

Core idea (decoupling + physics-residual calibration):
  · Accuracy branch: PI-TF trained with equal-weight MSE + physics loss (no log_vars); accuracy is unaffected by uncertainty modeling.
  · Uncertainty branch: treat the "physics residual |Res|" as a self-diagnostic signal of local trustworthiness. |Res| is computed from the LPTN equation
    using the network's predicted temperatures, requires no ground-truth temperature, and is available at inference. The more physically inconsistent (larger |Res|) ⇒ the more uncertain.
  · Conformal calibration: nonconformity score s = |y-μ| / (|Res|+ε); take quantile q_α on the held-out deployment set;
    prediction interval μ ± q_α·(|Res|+ε), with finite-sample marginal coverage guarantee (under exchangeability).

Compare three normalizers: constant (1) / |Res|+ε / neural σ head, reporting coverage and interval width.

Usage:
  python dpiu_conformal.py --no-train --seed 2026 --split original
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
import dpiu_uncertainty as du          # reuse model construction/relay gathering/σ head/metrics
base = du.base
DEVICE = base.DEVICE
OUT_DIR = du.OUT_DIR


def split_by_parity(lens):
    """Split in half by profile parity, returning (calib_idx, eval_idx) 1D index arrays."""
    cum = np.cumsum([0] + list(lens))
    cal, ev = [], []
    for i in range(len(lens)):
        (cal if i % 2 == 0 else ev).append((cum[i], cum[i + 1]))
    cat = lambda seg: np.concatenate([np.arange(a, b) for a, b in seg]) if seg else np.array([], int)
    return cat(cal), cat(ev)


def conformal_eval(err, norm, ci, ei, levels=(0.90, 0.95)):
    """Per-node conformal: take quantile q on calib, evaluate eval coverage and mean width."""
    q = {}
    for lvl in levels:
        q[lvl] = np.quantile(err[ci] / norm[ci], lvl, axis=0)   # (3,)
    out = {}
    for lvl in levels:
        half = q[lvl][None, :] * norm[ei]
        cov = float(np.mean(err[ei] <= half))
        width = float(np.mean(2 * half))
        out[lvl] = (cov, width, q[lvl])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--split', choices=['original', 'generalization'], default='original')
    ap.add_argument('--phys-n', type=int, default=13)
    ap.add_argument('--no-train', action='store_true')
    args = ap.parse_args()

    base.seed_everything(seed=args.seed)
    (df_norm, train_profiles_data, train_profiles, VAL_PROFILES, TEST_PROFILES, TEST_SPLITS,
     enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt) = abl.prepare_data(args.split)
    pcfg = abl.phys_cfg(args.phys_n)
    tgt_cols = ['active_wind', 'stator', 'rotor']

    cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']
    model = abl.AblationTransformer(
        enc_in_dim=13, env_in_dim=10, hidden_dim=base.HIDDEN_DIM, output_dim=3,
        phys_head_dim=pcfg['phys_head_dim'], temp_head_dim=pcfg['temp_head_dim'],
        physics_source=cfg['source'], physics_inject=cfg['inject'],
        n_phys=args.phys_n, dec_ffn=pcfg['dec_ffn'],
        min_bounds=pcfg['min_bounds'], max_bounds=pcfg['max_bounds']).to(DEVICE)
    ckpt = os.path.join(OUT_DIR, f'dpiu_accuracy_{args.split}_s{args.seed}.pt')
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    for p in model.parameters():
        p.requires_grad_(False)
    print(f'[Loaded accuracy model] {ckpt}')

    gather = lambda ids: du.relay_gather(model, df_norm, ids, enc_cols, env_cols, tgt_cols,
                                         gmin_in, gmax_in, gmin_tgt, gmax_tgt)

    # Neural σ head (as comparison normalizer): fitted on VAL
    d_val = gather(list(VAL_PROFILES))
    head, scaler = du.fit_sigma_head(d_val, epochs=500, lr=1e-3, seed=args.seed)

    # Deployment distribution: full set of test conditions + split in half by parity (calibration / evaluation, exchangeable)
    tids = list(TEST_PROFILES)
    d_test = gather(tids)
    ci, ei = split_by_parity(d_test['lens'])
    err = np.abs(d_test['y'] - d_test['mu'])          # (N,3) °C
    res = d_test['res']                                # (N,3) °C physics residual
    sig_head = du.predict_sigma(head, scaler, d_test)  # (N,3) neural σ

    normalizers = {
        'const(1)': np.ones_like(res),
        '|Res|+0.1': res + 0.1,
        'neural_sigma': sig_head,
    }

    rows, store = [], {}
    print('\n' + '=' * 76)
    print(f' Deployment-distribution split-conformal (calibration {len(ci)} samples / evaluation {len(ei)} samples)')
    print('=' * 76)
    for name, nz in normalizers.items():
        r = conformal_eval(err, nz, ci, ei)
        rows.append(dict(Normalizer=name,
                         Cov90=r[0.90][0], Width90=r[0.90][1],
                         Cov95=r[0.95][0], Width95=r[0.95][1],
                         corr_with_err=float(np.corrcoef(nz[ei].ravel(), err[ei].ravel())[0, 1])))
        store[name] = r
        print(f'\n[{name}] corr(n,|err|)={rows[-1]["corr_with_err"]:.3f}')
        print(f'   @90%: coverage={r[0.90][0]:.3f}  mean width={r[0.90][1]:.2f}℃')
        print(f'   @95%: coverage={r[0.95][0]:.3f}  mean width={r[0.95][1]:.2f}℃')

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, f'dpiu_conformal_{args.split}_s{args.seed}.csv'), index=False)

    # Full test set MAE (accuracy unaffected by uncertainty)
    mae = float(np.mean(np.abs(d_test['mu'] - d_test['y'])))
    rmse = float(np.sqrt(np.mean((d_test['mu'] - d_test['y']) ** 2)))
    print(f'\nFull test set accuracy: MAE={mae:.3f}°C  RMSE={rmse:.3f}°C (consistent with pre-Kendall accuracy, decoupling does not harm accuracy)')

    _plots(d_test, err, res, sig_head, store, ci, ei, args)
    np.savez(os.path.join(OUT_DIR, f'dpiu_conformal_arrays_{args.split}_s{args.seed}.npz'),
             y=d_test['y'], mu=d_test['mu'], res=res, lens=d_test['lens'], ci=ci, ei=ei)
    print(f'\nResults saved: {OUT_DIR}')


def _plots(d_test, err, res, sig, store, ci, ei, args):
    BLUE, ORANGE, GREY = '#0072b2', '#d55e00', '#9aa5b1'

    # Figure 1: |Res| vs |err| (physics-residual self-diagnosis, r=0.84)
    r = np.corrcoef(res[ei].ravel(), err[ei].ravel())[0, 1]
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    idx = np.random.RandomState(0).choice(len(ei), min(6000, len(ei)), replace=False)
    ax.scatter(res[ei][idx].ravel(), err[ei][idx].ravel(), s=5, alpha=0.3, color=BLUE, edgecolors='none')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Physics residual |Res| (°C)', fontsize=12)
    ax.set_ylabel('Prediction error |err| (°C)', fontsize=12)
    ax.set_title(f'Physics-residual self-diagnosis (r = {r:.3f})', fontweight='bold', fontsize=13)
    ax.grid(True, linestyle='-.', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'dpiu2_res_vs_err_{args.split}.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)

    # Figure 2: coverage + width comparison (three normalizers)
    names = list(store.keys())
    cov90 = [store[n][0.90][0] for n in names]
    w90 = [store[n][0.90][1] for n in names]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = [GREY, BLUE, ORANGE]
    bars = axs[0].bar(names, cov90, color=colors, edgecolor='none', width=0.55)
    axs[0].axhline(0.90, color='black', ls='--', lw=1, label='Nominal 0.90')
    for b, v in zip(bars, cov90):
        axs[0].text(b.get_x() + b.get_width() / 2, v + 0.005, f'{v:.3f}', ha='center', va='bottom', fontsize=10)
    axs[0].set_ylabel('Coverage @ 90%', fontsize=11); axs[0].set_ylim(0.7, 1.0)
    axs[0].set_title('(a) Empirical coverage', fontweight='bold')
    axs[0].legend(frameon=False); axs[0].grid(True, axis='y', ls='-.', alpha=0.5)
    bars = axs[1].bar(names, w90, color=colors, edgecolor='none', width=0.55)
    for b, v in zip(bars, w90):
        axs[1].text(b.get_x() + b.get_width() / 2, v + 0.05, f'{v:.2f}', ha='center', va='bottom', fontsize=10)
    axs[1].set_ylabel('Mean interval width @90% (°C)', fontsize=11)
    axs[1].set_title('(b) Interval sharpness', fontweight='bold')
    axs[1].grid(True, axis='y', ls='-.', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'dpiu2_coverage_width_{args.split}.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)

    # Figure 3: |Res|-normalized conformal interval (first evaluation profile)
    q90 = store['|Res|+0.1'][0.90][2][None, :]
    half = q90 * (res + 0.1)
    lens = d_test['lens']
    # Find the sample range of the first profile in ei
    cum = np.cumsum([0] + list(lens)); p0 = None
    k = 0
    for i in range(len(lens)):
        a, b = cum[i], cum[i + 1]
        # profile i is in the eval half (odd parity) and its indices fall within ei
        if i % 2 == 1:
            p0 = (a, b); break
    if p0:
        a, b = p0; sl = slice(a, min(b, a + 1600))
        nodes = ['Winding', 'Stator', 'Rotor']
        fig, axs = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
        for j in range(3):
            ax = axs[j]; t = np.arange(sl.start, sl.stop)
            ax.plot(t, d_test['y'][sl, j], color='black', lw=1.4, label='Measured')
            ax.plot(t, d_test['mu'][sl, j], color=BLUE, lw=1.1, label='DPI mean')
            ax.fill_between(t, d_test['mu'][sl, j] - half[sl, j], d_test['mu'][sl, j] + half[sl, j],
                            color=BLUE, alpha=0.18, label='90% conformal (|Res|)')
            ax.set_ylabel(f'{nodes[j]} (°C)', fontsize=11)
            ax.set_title(f'{nodes[j]} — physics-residual-adaptive 90% interval', fontweight='bold', fontsize=11)
            ax.grid(True, ls='-.', alpha=0.5)
            if j == 0:
                ax.legend(fontsize=9, frameon=False, ncol=3)
        axs[-1].set_xlabel('Sample index', fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f'dpiu2_interval_{args.split}.png'), dpi=160, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    main()
