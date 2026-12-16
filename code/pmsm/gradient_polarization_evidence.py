# -*- coding: utf-8 -*-
"""
Reviewer response: quantitative evidence for gradient polarization (divide-by-C algebraic reformulation vs conventional ODE residual)
=====================================================================
Three classes of evidence are output (computed at the nominal physical parameter point on a real-data condition):
  1) Gradient norms: gradient of the physics residual loss w.r.t. the 14 physical parameters |∂L/∂θ_j|
  2) Loss-landscape condition number: singular-value spectrum and condition number κ=σmax/σmin of the residual Jacobian J=∂r/∂θ
     (J^T J is the Gauss-Newton approximation of the Hessian, κ(J^T J)=κ(J)^2)
  3) Gradient angle: cosine angle between the physics-loss gradient vectors of the two formulations

Results are saved to results_ablation/grad_polarization/:
  grad_polarization_table.csv   numeric table
  grad_polarization_evidence.png/svg  figure (gradient norm comparison + singular value spectrum comparison)

Usage:  python gradient_polarization_evidence.py
"""
import os
import sys
import numpy as np
import torch
import torch.autograd.functional as AF
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_study as abl

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, 'results_ablation', 'grad_polarization')
os.makedirs(OUT_DIR, exist_ok=True)

PN = ['k_skin', 'k_h', 'k_c', 'k_r_eddy', 'k_r_wind', 'k_gap',
      'Cw', 'Cs', 'Cr', 'Gsw', 'Gcs', 'Gsr_base', 'Gram', 'k_gap_amb']


def residual_vector(phys_params, enc, env, tgt, gmax_in, gmin_in, gmax_tgt, gmin_tgt, mode):
    """Return the normalized residual vector [Res_w; Res_s; Res_r] (1D), strictly consistent with the training loss."""
    delta_t = abl.base.PHYSICAL_DT
    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = phys_params[..., 0:6].unbind(-1)
    Cw_nn, Cs_nn, Cr_nn = phys_params[..., 6:9].unbind(-1)
    Gsw_nn, Gcs_nn, Gsr_base_nn, Gram_base_nn, k_gap_amb = phys_params[..., 9:14].unbind(-1)

    Cw, Cs, Cr = Cw_nn * abl.base.BASE_C, Cs_nn * abl.base.BASE_C, Cr_nn * abl.base.BASE_C
    Gsw, Gcs = Gsw_nn * abl.base.BASE_G, Gcs_nn * abl.base.BASE_G
    Gsr_base, Gram_base = Gsr_base_nn * abl.base.BASE_G, Gram_base_nn * abl.base.BASE_G

    def rmm(v, c, is_tgt=False):
        mx = gmax_tgt[c] if is_tgt else gmax_in[c]
        mn = gmin_tgt[c] if is_tgt else gmin_in[c]
        return (v * 0.5 + 0.5) * (mx - mn) + mn

    i_s = rmm(enc[..., 2], 'is')
    n_abs = torch.abs(rmm(enc[..., 3], 'speed')) + 1e-5
    n_k = n_abs / abl.base.N_RATED
    i_k = i_s / abl.base.I_RATED

    T_cool = rmm(env[..., 4], 'water_outlet')
    T_amb = rmm(env[..., 5], 'ambient')
    T_w = rmm(tgt[..., 0], 'active_wind', True)
    T_s = rmm(tgt[..., 1], 'stator', True)
    T_r = rmm(tgt[..., 2], 'rotor', True)

    P_w = abl.base.P_W_BASE * (i_k ** 2) * (1.0 + abl.base.ALPHA_CU * (T_w - 20.0)) * (1.0 + k_skin * (n_k ** 2))
    P_s = (k_h * n_k * (i_k ** 1.6) + k_c * (n_k ** 2) * (i_k ** 2)) * abl.base.BASE_K
    P_r = (k_r_eddy * (n_k ** 2) * (i_k ** 2) + k_r_wind * (n_k ** 3)) * abl.base.BASE_K
    Gsr_dyn = Gsr_base * (1.0 + k_gap * (n_k ** 0.8))
    Gram_dyn = Gram_base * (1.0 + k_gap_amb * (n_k ** 0.8))

    dTw = T_w[:, 1:] - T_w[:, :-1]
    dTs = T_s[:, 1:] - T_s[:, :-1]
    dTr = T_r[:, 1:] - T_r[:, :-1]

    P_w_avg = 0.5 * (P_w[:, 1:] + P_w[:, :-1])
    P_s_avg = 0.5 * (P_s[:, 1:] + P_s[:, :-1])
    P_r_avg = 0.5 * (P_r[:, 1:] + P_r[:, :-1])
    T_w_avg = 0.5 * (T_w[:, 1:] + T_w[:, :-1])
    T_s_avg = 0.5 * (T_s[:, 1:] + T_s[:, :-1])
    T_r_avg = 0.5 * (T_r[:, 1:] + T_r[:, :-1])
    T_cool_avg = 0.5 * (T_cool[:, 1:] + T_cool[:, :-1])
    T_amb_avg = 0.5 * (T_amb[:, 1:] + T_amb[:, :-1])
    Gsr_avg = 0.5 * (Gsr_dyn[:, 1:] + Gsr_dyn[:, :-1])
    Gram_avg = 0.5 * (Gram_dyn[:, 1:] + Gram_dyn[:, :-1])

    if mode == 'conventional':
        norm = abl.base.NORM_TEMPERATURE * abl.base.BASE_C
        Res_w = Cw[:, 1:] * dTw - (P_w_avg + Gsw[:, 1:] * (T_s_avg - T_w_avg)) * delta_t
        Res_s = Cs[:, 1:] * dTs - (P_s_avg + Gcs[:, 1:] * (T_cool_avg - T_s_avg)
                                   + Gsw[:, 1:] * (T_w_avg - T_s_avg)
                                   + Gsr_avg * (T_r_avg - T_s_avg)) * delta_t
        Res_r = Cr[:, 1:] * dTr - (P_r_avg + Gsr_avg * (T_s_avg - T_r_avg)
                                   + Gram_avg * (T_amb_avg - T_r_avg)) * delta_t
    else:  # reconstructed (divide-by-C)
        norm = abl.base.NORM_TEMPERATURE
        Res_w = dTw - (P_w_avg + Gsw[:, 1:] * (T_s_avg - T_w_avg)) / (Cw[:, 1:] + 1e-7) * delta_t
        Res_s = dTs - (P_s_avg + Gcs[:, 1:] * (T_cool_avg - T_s_avg) + Gsw[:, 1:] * (T_w_avg - T_s_avg)
                       + Gsr_avg * (T_r_avg - T_s_avg)) / (Cs[:, 1:] + 1e-7) * delta_t
        Res_r = dTr - (P_r_avg + Gsr_avg * (T_s_avg - T_r_avg) + Gram_avg * (T_amb_avg - T_r_avg)) / (Cr[:, 1:] + 1e-7) * delta_t

    Res_w, Res_s, Res_r = Res_w / norm, Res_s / norm, Res_r / norm
    return torch.cat([Res_w.reshape(-1), Res_s.reshape(-1), Res_r.reshape(-1)])


def main():
    torch.manual_seed(0)
    # Load real data (original split) and take a short segment of one test profile as a representative condition
    (df_norm, _, _, _, TEST_PROFILES, _, enc_cols, env_cols, tgt_cols,
     gmin_in, gmax_in, gmin_tgt, gmax_tgt) = abl.prepare_data(split_mode='original')

    pid = TEST_PROFILES[0]
    sub = df_norm[df_norm['id'] == pid]
    B, T = 2, 100
    n_avail = min(len(sub), B * T)
    B = max(1, n_avail // T)
    T = min(T, n_avail)
    enc = torch.tensor(sub[enc_cols].values[:B * T], dtype=torch.float32).view(B, T, -1)
    env = torch.tensor(sub[env_cols].values[:B * T], dtype=torch.float32).view(B, T, -1)
    tgt = torch.tensor(sub[tgt_cols].values[:B * T], dtype=torch.float32).view(B, T, -1)
    print(f'Representative condition: profile={pid}, B={B}, T={T}, residual dimension N={3*B*(T-1)}')

    theta = abl.nominal_phys(14).clone()
    theta.requires_grad_(True)
    phys = theta.view(1, 1, 14).expand(B, T, 14)

    # ---------- Evidence 1: gradient norms (gradients via the actual loss functions) ----------
    loss_recon, _ = abl.newlptn_physics_loss_reconstructed(
        phys, enc, env, tgt, gmax_in, gmin_in, gmax_tgt, gmin_tgt)
    g_recon = torch.autograd.grad(loss_recon, theta)[0].detach()
    theta.grad = None

    loss_conv, _ = abl.newlptn_physics_loss_conventional(
        phys, enc, env, tgt, gmax_in, gmin_in, gmax_tgt, gmin_tgt)
    g_conv = torch.autograd.grad(loss_conv, theta)[0].detach()
    theta.grad = None

    # ---------- Evidence 2: Jacobian + condition number ----------
    def _r_recon(th):
        return residual_vector(th.view(1, 1, 14).expand(B, T, 14),
                               enc, env, tgt, gmax_in, gmin_in, gmax_tgt, gmin_tgt, 'reconstructed')

    def _r_conv(th):
        return residual_vector(th.view(1, 1, 14).expand(B, T, 14),
                               enc, env, tgt, gmax_in, gmin_in, gmax_tgt, gmin_tgt, 'conventional')

    theta0 = theta.detach()
    J_recon = AF.jacobian(_r_recon, theta0)
    J_conv = AF.jacobian(_r_conv, theta0)
    s_recon = torch.linalg.svdvals(J_recon)
    s_conv = torch.linalg.svdvals(J_conv)
    cond_recon = (s_recon[0] / s_recon[-1]).item()
    cond_conv = (s_conv[0] / s_conv[-1]).item()

    # ---------- Evidence 3: gradient angle ----------
    cos_angle = float(torch.dot(g_recon, g_conv) / (g_recon.norm() * g_conv.norm()))
    angle_deg = float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))

    def polar_ratio(g):
        a = g.abs()
        return (a.max() / a.min()).item()

    # ---------- Output numeric table ----------
    rows = []
    for j, name in enumerate(PN):
        rows.append({'param': name,
                     'grad_conv': float(g_conv[j]),
                     'grad_recon': float(g_recon[j]),
                     '|grad_conv|': float(g_conv[j].abs()),
                     '|grad_recon|': float(g_recon[j].abs())})
    import pandas as pd
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {'param': 'POLARIZATION(max/min)', '|grad_conv|': polar_ratio(g_conv),
                       '|grad_recon|': polar_ratio(g_recon)}
    df.loc[len(df)] = {'param': 'CONDITION_NUMBER(kappa=sigma_max/sigma_min)',
                       '|grad_conv|': cond_conv, '|grad_recon|': cond_recon}
    df.loc[len(df)] = {'param': 'GRADIENT_ANGLE(deg)', '|grad_conv|': angle_deg}
    out_csv = os.path.join(OUT_DIR, 'grad_polarization_table.csv')
    df.to_csv(out_csv, index=False)

    print('\n========== Quantitative evidence for gradient polarization ==========')
    print(f'{"param":12s} {"|grad|_conv":>14s} {"|grad|_recon":>14s} {"ratio(conv/recon)":>16s}')
    for j, name in enumerate(PN):
        r = (g_conv[j].abs() / g_recon[j].abs()).item()
        print(f'{name:12s} {g_conv[j].abs().item():14.4e} {g_recon[j].abs().item():14.4e} {r:16.2f}')
    print(f'{"polar ratio(max/min)":12s} {polar_ratio(g_conv):14.4e} {polar_ratio(g_recon):14.4e}')
    print(f'{"cond number kappa":12s} {cond_conv:14.4e} {cond_recon:14.4e}')
    print(f'{"gradient angle(deg)":12s} {angle_deg:14.2f}')
    print(f'\nTable saved: {out_csv}')

    # ---------- Figure ----------
    x = np.arange(len(PN))
    w = 0.38
    fig, axs = plt.subplots(2, 1, figsize=(12, 9))

    ax = axs[0]
    ax.bar(x - w / 2, g_conv.abs().numpy(), w, label='Conventional (unscaled ODE)', color='#e69f00')
    ax.bar(x + w / 2, g_recon.abs().numpy(), w, label='Reconstructed (divide-by-C)', color='#0072b2')
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(PN, rotation=45, ha='right')
    ax.set_ylabel(r'$|\partial L_{phy}/\partial \theta_j|$  (log)')
    ax.set_title('Gradient magnitude per physics parameter (gradient norm evidence)')
    ax.legend()
    ax.grid(True, linestyle='-.', alpha=0.6, which='both')

    ax = axs[1]
    ax.semilogy(np.arange(1, 15), s_conv.numpy(), 'o-', color='#e69f00', label='Conventional')
    ax.semilogy(np.arange(1, 15), s_recon.numpy(), 's-', color='#0072b2', label='Reconstructed')
    ax.set_xlabel('Singular value index')
    ax.set_ylabel(r'$\sigma_i(J)$  (log)')
    ax.set_title(f'Jacobian singular value spectrum  ($\\kappa_{{conv}}$={cond_conv:.2e}, '
                 f'$\\kappa_{{recon}}$={cond_recon:.2e})')
    ax.legend()
    ax.grid(True, linestyle='-.', alpha=0.6, which='both')

    plt.tight_layout()
    for ext in ('png', 'svg'):
        plt.savefig(os.path.join(OUT_DIR, f'grad_polarization_evidence.{ext}'),
                    dpi=150, bbox_inches='tight')
    print(f'Figure saved: {os.path.join(OUT_DIR, "grad_polarization_evidence.png/svg")}')


if __name__ == '__main__':
    main()
