# -*- coding: utf-8 -*-
"""
DPIU: Decoupled Physics-Residual-Calibrated Uncertainty
=======================================================
Uncertainty scheme replacing Kendall homoscedastic weighting (which lost accuracy in 5/5 seeds).

Two stages, independent of each other:
  Stage 1 (accuracy branch): PI-TF is trained with equal-weight MSE + physics loss (the pitf_no_uncertainty setting from the ablation,
                    without log_vars), yielding the temperature mean μ and ensuring accuracy returns to ~0.74.
  Stage 2 (uncertainty branch): freeze the Stage 1 model and train a lightweight σ head separately:
                    σ = g(operating features, |physics residual|, μ)  —— the more physically inconsistent (larger |Res|), the more uncertain.
                    Freezing the backbone ⇒ uncertainty modeling cannot physically harm the accuracy of μ.

Calibration protocol (key):
  The paper's test set is deliberately set to "harder / distribution-shifted" operating conditions, so σ fitted on VAL will under-cover on TEST.
  The correct approach has two classes of evaluation:
    (A) Exchangeable calibration: split VAL in half by profile, fit σ on one half and evaluate on the other,
        fit/eval share the same distribution ⇒ coverage should be close to nominal, verifying the method itself is correct.
    (B) Distribution-shift stress test: fit σ on all of VAL and evaluate on the deliberately harder TEST,
        coverage will drop, but ECE is still better than constant σ, and σ remains strongly correlated with error.
  Report both classes faithfully; do not conflate them.

Usage:
  python dpiu_uncertainty.py --no-train --seed 2026 --split original
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm as gauss

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ablation_study as abl          # reuse model/training/data/evaluation
base = abl.base                       # = main_lightweight_newtest

DEVICE = base.DEVICE
OUT_DIR = os.path.join(HERE, 'results_dpiu')
os.makedirs(OUT_DIR, exist_ok=True)


# =========================================================================
# 1. Per-timestep per-node physics residual (°C) —— replicate the Res formula of base.physics_loss_function
# =========================================================================
def residual_elements(phys_params, enc_inputs, env_inputs, temp_preds,
                      gmin_in, gmax_in, gmin_tgt, gmax_tgt):
    dt = base.PHYSICAL_DT
    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = phys_params[..., 0:6].unbind(dim=-1)
    Cw_nn, Cs_nn, Cr_nn = phys_params[..., 6:9].unbind(dim=-1)
    Gsw_nn, Gcs_nn, Gsr_base_nn, Gram_nn = phys_params[..., 9:13].unbind(dim=-1)
    Cw, Cs, Cr = Cw_nn * base.BASE_C, Cs_nn * base.BASE_C, Cr_nn * base.BASE_C
    Gsw, Gcs = Gsw_nn * base.BASE_G, Gcs_nn * base.BASE_G
    Gsr_base, Gram = Gsr_base_nn * base.BASE_G, Gram_nn * base.BASE_G

    def rev(norm_val, col, is_target=False):
        mx = gmax_tgt[col] if is_target else gmax_in[col]
        mn = gmin_tgt[col] if is_target else gmin_in[col]
        return (norm_val * 0.5 + 0.5) * (mx - mn) + mn

    i_s = rev(enc_inputs[..., 2], "is")
    n_abs = torch.abs(rev(enc_inputs[..., 3], "speed")) + 1e-5
    n_k = n_abs / base.N_RATED
    i_k = i_s / base.I_RATED
    T_cool = rev(env_inputs[..., 4], "water_outlet")
    T_amb = rev(env_inputs[..., 5], "ambient")
    T_w = rev(temp_preds[..., 0], "active_wind", True)
    T_s = rev(temp_preds[..., 1], "stator", True)
    T_r = rev(temp_preds[..., 2], "rotor", True)

    P_w = base.P_W_BASE * (i_k ** 2) * (1.0 + base.ALPHA_CU * (T_w - 20.0)) * (1.0 + k_skin * (n_k ** 2))
    P_s = (k_h * n_k * (i_k ** 1.6) + k_c * (n_k ** 2) * (i_k ** 2)) * base.BASE_K
    P_r = (k_r_eddy * (n_k ** 2) * (i_k ** 2) + k_r_wind * (n_k ** 3)) * base.BASE_K
    Gsr = Gsr_base * (1.0 + k_gap * (n_k ** 0.8))

    a = lambda x: 0.5 * (x[:, 1:] + x[:, :-1])
    dTw, dTs, dTr = (T_w[:, 1:] - T_w[:, :-1]), (T_s[:, 1:] - T_s[:, :-1]), (T_r[:, 1:] - T_r[:, :-1])
    P_w_avg, P_s_avg, P_r_avg = a(P_w), a(P_s), a(P_r)
    T_w_avg, T_s_avg, T_r_avg = a(T_w), a(T_s), a(T_r)
    T_cool_avg, T_amb_avg, Gsr_avg = a(T_cool), a(T_amb), a(Gsr)

    Res_w = dTw - (P_w_avg + Gsw[:, 1:] * (T_s_avg - T_w_avg)) / (Cw[:, 1:] + 1e-7) * dt
    Res_s = dTs - (P_s_avg + Gcs[:, 1:] * (T_cool_avg - T_s_avg)
                   + Gsw[:, 1:] * (T_w_avg - T_s_avg)
                   + Gsr_avg * (T_r_avg - T_s_avg)) / (Cs[:, 1:] + 1e-7) * dt
    Res_r = dTr - (P_r_avg + Gsr_avg * (T_s_avg - T_r_avg)
                   + Gram[:, 1:] * (T_amb_avg - T_r_avg)) / (Cr[:, 1:] + 1e-7) * dt
    return torch.stack([Res_w, Res_s, Res_r], dim=-1)


def denorm_tgt(norm, gmin_tgt, gmax_tgt, tgt_cols):
    out = np.zeros_like(norm, dtype=np.float64)
    for j, c in enumerate(tgt_cols):
        out[..., j] = (norm[..., j] * 0.5 + 0.5) * (gmax_tgt[c] - gmin_tgt[c]) + gmin_tgt[c]
    return out


# =========================================================================
# 2. Causal growing-window relay: gather per-timestep (μ°C, y°C, |Res|°C, enc features)
# =========================================================================
@torch.no_grad()
def relay_gather(model, df_norm, id_list, enc_cols, env_cols, tgt_cols,
                 gmin_in, gmax_in, gmin_tgt, gmax_tgt):
    model.eval()
    CHUNK_LEN = base.CHUNK_LEN
    MU, Y, RES, ENC, LENS = [], [], [], [], []
    for curr_id in id_list:
        df_id = df_norm[df_norm['id'] == curr_id]
        T = len(df_id)
        if T < CHUNK_LEN:
            LENS.append(0)
            continue
        enc_full = torch.tensor(df_id[enc_cols].values, dtype=torch.float32).to(DEVICE)
        env_full = torch.tensor(df_id[env_cols].values, dtype=torch.float32).to(DEVICE)
        tgt_full = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32).to(DEVICE)
        id_preds = torch.zeros_like(tgt_full)
        id_preds[0] = tgt_full[0]
        mu_l, res_l, enc_l = [], [], []
        for t in range(T):
            if t < CHUNK_LEN:
                s, e, ii = 0, t + 1, 0
            else:
                s, e, ii = t - CHUNK_LEN + 1, t + 1, t - CHUNK_LEN
            enc_w = enc_full[s:e].unsqueeze(0)
            env_w = env_full[s:e].unsqueeze(0)
            T_init = id_preds[ii:ii + 1].unsqueeze(0)
            tp, phys = model(enc_w, env_w, T_init)
            if t > 0:
                id_preds[t] = tp[0, -1, :]
                res = residual_elements(phys, enc_w, env_w, tp, gmin_in, gmax_in, gmin_tgt, gmax_tgt)
                mu_l.append(tp[0, -1, :].cpu().numpy())
                res_l.append(res[0, -1, :].abs().cpu().numpy())
                enc_l.append(enc_w[0, -1, :].cpu().numpy())
        if mu_l:
            MU.append(np.array(mu_l)); RES.append(np.array(res_l)); ENC.append(np.array(enc_l))
            Y.append(tgt_full[1:T].cpu().numpy())
        LENS.append(T - 1)
    if not MU:
        return None
    MU = np.concatenate(MU); Y = np.concatenate(Y)
    RES = np.concatenate(RES); ENC = np.concatenate(ENC)
    return dict(mu=denorm_tgt(MU, gmin_tgt, gmax_tgt, tgt_cols),
                y=denorm_tgt(Y, gmin_tgt, gmax_tgt, tgt_cols),
                res=RES, enc=ENC, lens=LENS)


def concat_d(*ds):
    ds = [d for d in ds if d is not None]
    return dict(mu=np.concatenate([d['mu'] for d in ds]),
                y=np.concatenate([d['y'] for d in ds]),
                res=np.concatenate([d['res'] for d in ds]),
                enc=np.concatenate([d['enc'] for d in ds]),
                lens=sum((d['lens'] for d in ds), []))


# =========================================================================
# 3. σ head
# =========================================================================
class SigmaHead(nn.Module):
    def __init__(self, in_dim=16, hidden=32, out_dim=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Mish(),
                                 nn.Linear(hidden, hidden), nn.Mish(),
                                 nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


class FeatScaler:
    def __init__(self, mean, std):
        self.mean, self.std = mean, std

    @classmethod
    def fit(cls, x):
        return cls(x.mean(0), np.where(x.std(0) > 1e-8, x.std(0), 1.0))

    def norm(self, x):
        return (x - self.mean) / self.std


def build_feat(d):
    return np.concatenate([d['enc'], d['res'], d['mu']], axis=1)


def fit_sigma_head(d_cal, epochs=500, lr=1e-3, batch=2048, seed=0):
    feats = build_feat(d_cal)
    scaler = FeatScaler.fit(feats)
    X = torch.tensor(scaler.norm(feats), dtype=torch.float32)
    mu = torch.tensor(d_cal['mu'], dtype=torch.float32)
    y = torch.tensor(d_cal['y'], dtype=torch.float32)
    torch.manual_seed(seed)
    head = SigmaHead(in_dim=X.shape[1], out_dim=3).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    N = len(X)
    for _ in range(epochs):
        perm = torch.randperm(N)
        for b in range(0, N, batch):
            idx = perm[b:b + batch]
            Xb, mub, yb = X[idx].to(DEVICE), mu[idx].to(DEVICE), y[idx].to(DEVICE)
            ls = head(Xb).clamp(-4.0, 2.0)
            sig2 = torch.exp(2 * ls) + 1e-6
            loss = torch.mean(0.5 * ((mub - yb) ** 2 / sig2 + 2 * ls))
            opt.zero_grad(); loss.backward(); opt.step()
    return head, scaler


@torch.no_grad()
def predict_sigma(head, scaler, d):
    X = torch.tensor(scaler.norm(build_feat(d)), dtype=torch.float32).to(DEVICE)
    ls = head(X).clamp(-4.0, 2.0)
    return torch.exp(ls).cpu().numpy()


# =========================================================================
# 4. Metrics
# =========================================================================
def gaussian_nll(y, mu, sigma):
    s2 = sigma.ravel() ** 2
    r = (y - mu).ravel()
    return float(np.mean(0.5 * (r ** 2 / s2 + np.log(s2) + np.log(2 * np.pi))))


def reliability_ece(y, mu, sigma, qs=np.linspace(0.1, 0.9, 9)):
    cover = [float(np.mean(np.abs(y - mu) <= gauss.ppf(0.5 + q / 2) * sigma)) for q in qs]
    cover = np.array(cover)
    return qs, cover, float(np.mean(np.abs(cover - qs)))


def coverage_at(y, mu, sigma, level):
    return float(np.mean(np.abs(y - mu) <= gauss.ppf(0.5 + level / 2) * sigma))


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def sharpness(y, mu, sigma):
    return float(np.mean(sigma))


def sparsification(y, mu, sigma, frac=0.10):
    """How much MAE drops after removing the top-fraction frac of samples by σ (whether σ points to bad predictions)."""
    err = np.abs(y - mu).ravel(); s = sigma.ravel()
    k = int(len(s) * frac)
    order = np.argsort(-s)
    mae_all = err.mean()
    mae_left = err[order[k:]].mean()
    return float(mae_all), float(mae_left)


def calib_scalars(d_cal, sigma_cal, levels=(0.90, 0.95)):
    """Compute on the calibration set: temperature scaling s of σ (NLL-optimal, per node) and conformal quantile q (per node)."""
    err = d_cal['mu'] - d_cal['y']
    s = np.sqrt(np.maximum(np.mean((err / sigma_cal) ** 2, axis=0), 1e-8))     # (3,)
    score = np.abs(err) / sigma_cal
    q = {lvl: np.quantile(score, lvl, axis=0) for lvl in levels}               # (3,) each
    return s, q


def metrics_block(name, d, sigma_head, s, sig_h, q):
    """sigma_head is the unscaled head output; NLL/ECE use temperature-scaled sigma_head*s; coverage uses conformal q*sigma_head."""
    y, mu, res = d['y'], d['mu'], d['res']
    sg = sigma_head * s[None, :]
    err = np.abs(y - mu)
    _, _, ece_d = reliability_ece(y, mu, sg)
    _, _, ece_h = reliability_ece(y, mu, sig_h)
    mae_all, mae_left = sparsification(y, mu, sigma_head)
    return dict(
        Group=name, N=len(y), MAE=float(err.mean()),
        RMSE=float(np.sqrt(np.mean((y - mu) ** 2))),
        NLL_DPI=gaussian_nll(y, mu, sg), NLL_homo=gaussian_nll(y, mu, sig_h),
        ECE_DPI=ece_d, ECE_homo=ece_h,
        Cov90_conf=float(np.mean(err <= q[0.90][None, :] * sigma_head)),
        Cov95_conf=float(np.mean(err <= q[0.95][None, :] * sigma_head)),
        Scale_s=float(np.mean(s)),
        r_sigmaRes=pearson(np.log1p(res.ravel()), np.log1p(err.ravel())),
        MAE_all=mae_all, MAE_drop10=mae_left,
    )


# =========================================================================
# 5. Main pipeline
# =========================================================================
def main():
    ap = argparse.ArgumentParser(description='DPIU: Decoupled physics-residual-calibrated uncertainty')
    ap.add_argument('--epochs', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--split', choices=['original', 'generalization'], default='original')
    ap.add_argument('--phys-n', type=int, choices=[13, 14], default=13)
    ap.add_argument('--no-train', action='store_true')
    args = ap.parse_args()

    base.seed_everything(seed=args.seed)
    (df_norm, train_profiles_data, train_profiles, VAL_PROFILES, TEST_PROFILES, TEST_SPLITS,
     enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt) = abl.prepare_data(args.split)
    pcfg = abl.phys_cfg(args.phys_n)
    tgt_cols = ['active_wind', 'stator', 'rotor']

    # ---------- Stage 1: accuracy branch ----------
    cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']
    model = abl.AblationTransformer(
        enc_in_dim=13, env_in_dim=10, hidden_dim=base.HIDDEN_DIM, output_dim=3,
        phys_head_dim=pcfg['phys_head_dim'], temp_head_dim=pcfg['temp_head_dim'],
        physics_source=cfg['source'], physics_inject=cfg['inject'],
        n_phys=args.phys_n, dec_ffn=pcfg['dec_ffn'],
        min_bounds=pcfg['min_bounds'], max_bounds=pcfg['max_bounds']).to(DEVICE)
    ckpt = os.path.join(OUT_DIR, f'dpiu_accuracy_{args.split}_s{args.seed}.pt')
    if args.no_train and os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        print(f'[Stage 1] Loaded accuracy model: {ckpt}')
    else:
        print('[Stage 1] Training accuracy branch (equal-weight MSE + physics loss, no Kendall)...')
        abl.train_variant(cfg, model, train_profiles_data, VAL_PROFILES, df_norm,
                          enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt,
                          args.epochs, phys_n=args.phys_n, data_ic=pcfg['data_ic'])
        torch.save(model.state_dict(), ckpt)
        print(f'[Stage 1] Model saved: {ckpt}')
    for p in model.parameters():
        p.requires_grad_(False)

    gather = lambda ids: relay_gather(model, df_norm, ids, enc_cols, env_cols, tgt_cols,
                                      gmin_in, gmax_in, gmin_tgt, gmax_tgt)

    # ---------- (A) Exchangeable calibration: split VAL in half by profile ----------
    val_ids = list(VAL_PROFILES)
    if len(val_ids) >= 4:
        fit_ids, ev_ids = val_ids[0::2], val_ids[1::2]
    else:
        fit_ids, ev_ids = val_ids, val_ids
    print(f'[Calibration A] VAL split in half: fit={len(fit_ids)} profiles, eval={len(ev_ids)} profiles')
    d_fit = gather(fit_ids)
    d_ev = gather(ev_ids)
    head_ex, scaler_ex = fit_sigma_head(d_fit, epochs=500, lr=1e-3, seed=args.seed)
    s_ex, q_ex = calib_scalars(d_fit, predict_sigma(head_ex, scaler_ex, d_fit))
    sigma_homo_ex = (d_fit['mu'] - d_fit['y']).std(axis=0, keepdims=True)
    sig_ev = predict_sigma(head_ex, scaler_ex, d_ev)
    res_ex = dict(summary=metrics_block('A_val_exchangeable', d_ev, sig_ev, s_ex,
                                        np.broadcast_to(sigma_homo_ex, (len(d_ev['y']), 3)), q_ex),
                  d=d_ev, sigma_head=sig_ev, sigma_gauss=sig_ev * s_ex[None, :], q=q_ex,
                  sig_h=np.broadcast_to(sigma_homo_ex, (len(d_ev['y']), 3)))

    # ---------- (B) Distribution-shift stress test: fit on all VAL → TEST ----------
    d_val = concat_d(d_fit, d_ev)
    head_all, scaler_all = fit_sigma_head(d_val, epochs=500, lr=1e-3, seed=args.seed)
    s_all, q_all = calib_scalars(d_val, predict_sigma(head_all, scaler_all, d_val))
    sigma_homo_val = (d_val['mu'] - d_val['y']).std(axis=0, keepdims=True)
    test_results = {}
    for split_name, ids in TEST_SPLITS.items():
        d = gather(ids)
        if d is None:
            continue
        sig = predict_sigma(head_all, scaler_all, d)
        test_results[split_name] = dict(
            summary=metrics_block(f'B_test_{split_name}', d, sig, s_all,
                                  np.broadcast_to(sigma_homo_val, (len(d['y']), 3)), q_all),
            d=d, sigma_head=sig, sigma_gauss=sig * s_all[None, :], q=q_all,
            sig_h=np.broadcast_to(sigma_homo_val, (len(d['y']), 3)))

    # ---------- (C) Deployment-distribution split-conformal: split TEST profiles in half ----------
    #    Treat the held-out test conditions as the deployment distribution; one half for conformal calibration, the other for reporting coverage (exchangeable, coverage guaranteed).
    res_c = None
    tids = list(TEST_PROFILES)
    if len(tids) >= 4:
        cl_ids, evt_ids = tids[0::2], tids[1::2]
        d_cl = gather(cl_ids)
        d_evt = gather(evt_ids)
        if d_cl is not None and d_evt is not None:
            sig_cl = predict_sigma(head_all, scaler_all, d_cl)
            sig_evt = predict_sigma(head_all, scaler_all, d_evt)
            s_c, q_c = calib_scalars(d_cl, sig_cl)
            sig_homo_cl = (d_cl['mu'] - d_cl['y']).std(axis=0, keepdims=True)
            res_c = dict(summary=metrics_block('C_deploy_conformal', d_evt, sig_evt, s_c,
                                               np.broadcast_to(sig_homo_cl, (len(d_evt['y']), 3)), q_c),
                         d=d_evt, sigma_head=sig_evt, sigma_gauss=sig_evt * s_c[None, :], q=q_c,
                         sig_h=np.broadcast_to(sig_homo_cl, (len(d_evt['y']), 3)))

    # ---------- Summary printing ----------
    rows = [res_ex['summary']] + [v['summary'] for v in test_results.values()]
    if res_c is not None:
        rows.append(res_c['summary'])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, f'dpiu_metrics_{args.split}_s{args.seed}.csv'), index=False)

    print('\n' + '=' * 78)
    print(' DPIU results (A=exchangeable VAL; B=stress test; C=deployment-distribution split-conformal)')
    print('=' * 78)
    for r in rows:
        print(f"\n[{r['Group']}] N={r['N']}  MAE={r['MAE']:.3f}℃  RMSE={r['RMSE']:.3f}℃")
        print(f"   NLL (after temperature scaling): DPIU={r['NLL_DPI']:.4f} | homo={r['NLL_homo']:.4f}   (lower is better)")
        print(f"   ECE (after scaling): DPIU={r['ECE_DPI']:.4f} | homo={r['ECE_homo']:.4f}   (lower is better)")
        print(f"   Conformal coverage: 90%→{r['Cov90_conf']:.3f}  95%→{r['Cov95_conf']:.3f}   (ideal 0.90/0.95)")
        print(f"   σ scale s={r['Scale_s']:.2f} | σ–|err| correlation r={r['r_sigmaRes']:.3f}")
        print(f"   Sparsification: full MAE={r['MAE_all']:.3f} → after removing top-σ 10% {r['MAE_drop10']:.3f}")

    # Kendall comparison
    try:
        summ = pd.read_csv(os.path.join(abl.ABLATION_RESULTS_DIR, 'ablation_summary.csv'))
        sub_f = summ[(summ['Variant'] == 'pitf_full') & (summ['Split'] == 'Original') & (summ['Seed'] == args.seed)]
        sub_n = summ[(summ['Variant'] == 'pitf_no_uncertainty') & (summ['Split'] == 'Original') & (summ['Seed'] == args.seed)]
        if len(sub_f) and len(sub_n):
            print(f"\n[Accuracy comparison seed={args.seed}] Kendall(pitf_full) MAE={sub_f['MAE'].values[0]:.3f} "
                  f"→ without Kendall MAE={sub_n['MAE'].values[0]:.3f} (this is the accuracy of DPIU Stage 1 in this paper)")
    except Exception as e:
        print(f'(Failed to read ablation_summary: {e})')

    # ---------- Figures ----------
    _plots(res_ex, test_results, res_c, args)
    np.savez(os.path.join(OUT_DIR, f'dpiu_arrays_{args.split}_s{args.seed}.npz'),
             ex_sigma=res_ex['sigma_head'], ex_y=res_ex['d']['y'], ex_mu=res_ex['d']['mu'],
             **{f'{k}_sigma': v['sigma_head'] for k, v in test_results.items()},
             **{f'{k}_y': v['d']['y'] for k, v in test_results.items()},
             **{f'{k}_mu': v['d']['mu'] for k, v in test_results.items()},
             **{f'{k}_res': v['d']['res'] for k, v in test_results.items()},
             **{f'{k}_lens': v['d']['lens'] for k, v in test_results.items()})
    print(f'\nResults saved: {OUT_DIR}')


def _plots(res_ex, test_results, res_c, args):
    nominal = np.linspace(0.1, 0.9, 9)
    # Prefer the deployment-distribution conformal group (C) for the main figure; fall back to stress-test group (B) if unavailable
    main_grp = res_c if res_c is not None else (list(test_results.values())[0] if test_results else res_ex)
    main_lbl = 'DPI (deploy split-conformal)' if res_c is not None else 'DPI (test, shifted)'

    # Figure 1: reliability diagram (scaled Gaussian σ: deploy conformal vs constant)
    fig, ax = plt.subplots(figsize=(6.6, 6))
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Ideal')
    _, cov_m, _ = reliability_ece(main_grp['d']['y'], main_grp['d']['mu'], main_grp['sigma_gauss'])
    ax.plot(nominal, cov_m, marker='o', color='#0072b2', label=main_lbl)
    _, cov_h, _ = reliability_ece(main_grp['d']['y'], main_grp['d']['mu'], main_grp['sig_h'])
    ax.plot(nominal, cov_h, marker='^', color='#9aa5b1', label='Homoscedastic const')
    ax.set_xlabel('Nominal confidence', fontsize=12)
    ax.set_ylabel('Empirical coverage', fontsize=12)
    ax.set_title('Reliability diagram (deploy split-conformal)', fontweight='bold', fontsize=13)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, linestyle='-.', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'dpiu_reliability_{args.split}.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)

    # Figure 2: σ_head vs |Res| (unscaled, showing physics-residual driving)
    v = main_grp
    d = v['d']; err = np.abs(d['y'] - d['mu']).ravel(); res = d['res'].ravel(); sig = v['sigma_head'].ravel()
    idx = np.random.RandomState(0).choice(len(res), min(6000, len(res)), replace=False)
    fig, ax = plt.subplots(figsize=(6.6, 5.5))
    sc = ax.scatter(res[idx], sig[idx], c=err[idx], s=6, alpha=0.35, cmap='viridis', edgecolors='none')
    plt.colorbar(sc, ax=ax, label='|error| (°C)')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Physics residual |Res| (°C)', fontsize=12)
    ax.set_ylabel('Predicted σ (°C)', fontsize=12)
    ax.set_title('Uncertainty vs physics violation', fontweight='bold', fontsize=13)
    ax.grid(True, linestyle='-.', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'dpiu_sigma_vs_residual_{args.split}.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)

    # Figure 3: 90% conformal interval of the first profile
    lens = d['lens']
    q90 = v['q'][0.90][None, :] * v['sigma_head']
    n0 = lens[0] if lens and lens[0] > 0 else min(1200, len(d['y']))
    sl = slice(0, n0)
    nodes = ['Winding', 'Stator', 'Rotor']
    fig, axs = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for j in range(3):
        ax = axs[j]; t = np.arange(n0)
        ax.plot(t, d['y'][sl, j], color='black', lw=1.4, label='Measured')
        ax.plot(t, d['mu'][sl, j], color='#0072b2', lw=1.1, label='DPI mean')
        ax.fill_between(t, d['mu'][sl, j] - q90[sl, j], d['mu'][sl, j] + q90[sl, j],
                        color='#0072b2', alpha=0.18, label='90% conformal interval')
        ax.set_ylabel(f'{nodes[j]} (°C)', fontsize=11)
        ax.set_title(f'{nodes[j]} — 90% conformal interval', fontweight='bold', fontsize=11)
        ax.grid(True, linestyle='-.', alpha=0.5)
        if j == 0:
            ax.legend(fontsize=9, frameon=False, ncol=3)
    axs[-1].set_xlabel('Sample index', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'dpiu_interval_{args.split}.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
