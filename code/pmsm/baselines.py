# -*- coding: utf-8 -*-
"""
Reviewer Response §2.2: Baselines Under Identical Conditions
=========================================================================
Purpose: Under [exactly the same] data, profile-level splits, normalization, and evaluation protocol
      as PI-TF, rerun 9 categories of comparison baselines, uniformly output MAE / RMSE / Max / P95 / R² and parameter count / inference time,
      and run multiple random seeds for each method, reporting mean±std.

Implemented baselines (--method values):
  1. lptn_pso         Pure LPTN (three-node w/s/r) + PSO global parameter identification -- following Cao[3] (reduced to three nodes)
  2. thermalnn        Thermal neural network TNN (Kirchgässner: LPTN parameters learned with gradients) -- following [20]
  3. mlp              Static multilayer perceptron (pointwise regression, no temperature feedback)
  4. lstm             LSTM sequence model (causal window + T_init recursive relay)
  5. gru              GRU sequence model (same as above)
  6. transformer      Pure Transformer (PI-TF without physics head / physics injection / uncertainty)
  7. lptn_residual    LPTN output + MLP residual compensation
  8. lptn_lstm        LPTN-informed LSTM (Liu[24]: LPTN's own output temperature + operating state, residual connection, no measured temperature input)
  9. gbdt_orig        GBDT (Jing[22] original: includes stator temperature input, estimates rotor only)
 10. gbdt_sensorless  GBDT (fair sensorless version with stator temperature inputs removed)
 11. gbdt_winding     GBDT per node: estimate winding temperature (input = electrical quantities + tooth/yoke, not winding itself)
 12. gbdt_stator      GBDT per node: estimate stator temperature (input = electrical quantities + winding, not tooth/yoke itself)
 13. pitf             Full PI-TF (reproduces the full model in main_lightweight_newtest.py, with physics loss + uncertainty)

Key conventions (strictly aligned with the main script main_lightweight_newtest.py):
  * Data: dataset/measures_v2.csv, downsampling DOWNSAMPLE_RATE=10, physical step 5s, window CHUNK_LEN=160.
  * Splits: leave-extreme-out high-temperature holdout + temperature-stratified interleaving + speed-torque grid (three generalization subsets).
  * Normalization: min-max to [-1,1].
  * Three-node temperature targets: active_wind / stator / rotor.
  * Evaluation: sequence models use [causal growing-window relay]; pointwise models regress directly; LPTN/TNN use [forward integration].

Usage (in the repair directory):
    python baselines.py --method mlp     --seeds 5
    python baselines.py --method lstm    --seeds 5
    python baselines.py --method gbdt_orig --seeds 5
    ... After running, results are accumulated automatically into baselines_results_long.csv / baselines_meta.csv

Note: GBDT defaults to 50000 estimators (faithful to the original paper); a single fit is slow (tens of minutes per seed).
      Use --gbdt-estimators to reduce it, or --epochs to reduce the number of training epochs for neural baselines.
"""

import os
import sys
import time
import math
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
        sys.stderr.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
    except (ValueError, OSError):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Reuse constants, physics functions, and components from the main script (without running its main())
import main_lightweight_newtest as base

# =========================================================================
# Results directory
# =========================================================================
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_baselines')
RAW_DIR = os.path.join(RESULTS_DIR, 'raw_data')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

# =========================================================================
# Global constants
# =========================================================================
STANDARD_FEATS = ["Ud", "Uq", "is", "speed", "water_outlet", "ambient",
                  "is_mean_10s", "is_std_10s", "speed_mean_10s", "speed_std_10s"]
TGT_COLS = ["active_wind", "stator", "rotor"]
NODES = ['Winding', 'Stator', 'Rotor']
NODE_LETTER = {'Winding': 'W', 'Stator': 'S', 'Rotor': 'R'}

# Search bounds for the 13 LPTN parameters (consistent with the physics-head constraint intervals)
PHYS_MIN = np.array([0.01, 0.005, 0.005, 0.001, 0.001, 0.0, 0.25, 0.50, 0.50, 0.01, 0.01, 0.005, 0.005])
PHYS_MAX = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 0.80, 2.50, 1.50, 5.00, 5.00, 2.00, 2.00])

# LPTN 13-parameter naming and physical unit restoration (k dimensionless; C×BASE_C -> J/K; G×BASE_G -> W/K)
LPTN_PARAM_NAMES = ['k_skin', 'k_h', 'k_c', 'k_r_eddy', 'k_r_wind', 'k_gap',
                    'Cw_JK', 'Cs_JK', 'Cr_JK', 'Gsw_WK', 'Gcs_WK', 'Gsr_base_WK', 'Gram_WK']


def phys_to_named(phys):
    """13-dim per-unit LPTN parameters -> dict of named physical quantities (C×BASE_C, G×BASE_G, k dimensionless)."""
    phys = np.asarray(phys, dtype=np.float64)
    C = phys[6:9] * base.BASE_C
    G = phys[9:13] * base.BASE_G
    return {
        'k_skin': phys[0], 'k_h': phys[1], 'k_c': phys[2],
        'k_r_eddy': phys[3], 'k_r_wind': phys[4], 'k_gap': phys[5],
        'Cw_JK': C[0], 'Cs_JK': C[1], 'Cr_JK': C[2],
        'Gsw_WK': G[0], 'Gcs_WK': G[1], 'Gsr_base_WK': G[2], 'Gram_WK': G[3],
    }

# GBDT features (original includes stator temperature / sensorless version)
GBDT_ORIG_FEATS_RAW = ["u_d", "u_q", "i_d", "i_q", "torque", "motor_speed",
                       "stator_tooth", "stator_yoke", "stator_winding"]
GBDT_SENSORLESS_FEATS_RAW = ["u_d", "u_q", "i_d", "i_q", "torque", "motor_speed"]
GBDT_TARGET_RAW = "pm"

# GBDT per-node config: when predicting a node, its own temperature is not used as input (to avoid circularity); only the remaining easily measured stator temperatures + electrical quantities are used.
# target_col is strictly consistent with PI-TF's TGT_COLS (active_wind / stator / rotor); node_idx corresponds to (W,S,R).
GBDT_NODE_CONFIG = {
    'rotor':   {'feats': GBDT_ORIG_FEATS_RAW,   # electrical quantities + tooth/yoke/winding (original)
                'target_col': GBDT_TARGET_RAW,  # "pm" == df["rotor"]
                'node_idx': 2},
    'winding': {'feats': ["u_d", "u_q", "i_d", "i_q", "torque", "motor_speed",
                          "stator_tooth", "stator_yoke"],
                'target_col': 'active_wind',    # == stator_winding
                'node_idx': 0},
    'stator':  {'feats': ["u_d", "u_q", "i_d", "i_q", "torque", "motor_speed",
                          "stator_winding"],
                'target_col': 'stator',         # == (tooth+yoke)/2
                'node_idx': 1},
}


# =========================================================================
# Common metrics (per node + global)
# =========================================================================
def compute_metrics(true_real, pred_real):
    """true_real/pred_real: (N,3) in real units ℃. Returns a flat dict.
    NRMSE/NMAE = RMSE/MAE ÷ true value range × 100 (%, consistent with the main script)."""
    err = true_real - pred_real
    out = {}
    for j, n in enumerate(NODES):
        e = err[:, j]
        a = np.abs(e)
        L = NODE_LETTER[n]
        mae = float(np.mean(a))
        rmse = float(np.sqrt(np.mean(e ** 2)))
        rng = float(np.max(true_real[:, j]) - np.min(true_real[:, j]))
        rng = rng if rng != 0 else 1e-5
        ss_res = float(np.sum(e ** 2))
        ss_tot = float(np.sum((true_real[:, j] - true_real[:, j].mean()) ** 2))
        out[f'{L}_MAE'] = mae
        out[f'{L}_RMSE'] = rmse
        out[f'{L}_NMAE'] = mae / rng * 100.0
        out[f'{L}_NRMSE'] = rmse / rng * 100.0
        out[f'{L}_Max'] = float(np.max(a))
        out[f'{L}_P95'] = float(np.percentile(a, 95))
        out[f'{L}_R2'] = 1.0 - ss_res / (ss_tot + 1e-9)
    ef = err.ravel()
    af = np.abs(ef)
    tf = true_real.ravel()
    gmae = float(np.mean(af))
    grmse = float(np.sqrt(np.mean(ef ** 2)))
    grng = float(np.max(tf) - np.min(tf))
    grng = grng if grng != 0 else 1e-5
    ss_res = float(np.sum(ef ** 2))
    ss_tot = float(np.sum((tf - tf.mean()) ** 2))
    out['G_MAE'] = gmae
    out['G_RMSE'] = grmse
    out['G_NMAE'] = gmae / grng * 100.0
    out['G_NRMSE'] = grmse / grng * 100.0
    out['G_Max'] = float(np.max(af))
    out['G_P95'] = float(np.percentile(af, 95))
    out['G_R2'] = 1.0 - ss_res / (ss_tot + 1e-9)
    return out


def denorm(arr_norm, gmin_tgt, gmax_tgt, tgt_cols=TGT_COLS):
    out = np.zeros_like(arr_norm)
    for j, c in enumerate(tgt_cols):
        r = gmax_tgt[c] - gmin_tgt[c]
        out[:, j] = (arr_norm[:, j] * 0.5 + 0.5) * r + gmin_tgt[c]
    return out


def norm_real(arr_real, gmin_tgt, gmax_tgt, tgt_cols=TGT_COLS):
    out = np.zeros_like(arr_real)
    for j, c in enumerate(tgt_cols):
        r = gmax_tgt[c] - gmin_tgt[c]
        out[:, j] = ((arr_real[:, j] - gmin_tgt[c]) / (r if r != 0 else 1e-5) - 0.5) * 2
    return out


# =========================================================================
# Data loading and profile-level splitting (strictly consistent with the main script)
# =========================================================================
def load_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(BASE_DIR, "dataset", "measures_v2.csv"))
    df = df.iloc[::base.DOWNSAMPLE_RATE, :].reset_index(drop=True)

    df["is"] = (df["i_d"] ** 2 + df["i_q"] ** 2) ** 0.5
    df["Ud"] = df["u_d"]
    df["Uq"] = df["u_q"]
    df["speed"] = df["motor_speed"]
    df["water_outlet"] = df["coolant"]
    df["active_wind"] = df["stator_winding"]
    df["stator"] = (df["stator_tooth"] + df["stator_yoke"]) / 2.0
    df["rotor"] = df["pm"]
    df["id"] = df["profile_id"]

    rolling_win = max(1, int(base.SMOOTHING_SECONDS / base.PHYSICAL_DT))
    df["is_mean_10s"] = df["is"].rolling(window=rolling_win, min_periods=1).mean()
    df["is_std_10s"] = df["is"].rolling(window=rolling_win, min_periods=1).std().fillna(0)
    df["speed_mean_10s"] = df["speed"].rolling(window=rolling_win, min_periods=1).mean()
    df["speed_std_10s"] = df["speed"].rolling(window=rolling_win, min_periods=1).std().fillna(0)

    # ---- Profile-level splitting (consistent with main_lightweight_newtest.py) ----
    summary = base.compute_profile_summary(df)
    summ = summary.set_index('profile_id')
    summary_sorted = summary.sort_values('temp_max', kind='stable').reset_index(drop=True)
    n_all = len(summary_sorted)
    n_temp = int(round(base.TEMP_HOLDOUT_FRAC * n_all))
    test_temperature = summary_sorted.tail(n_temp)['profile_id'].tolist()
    pool = summary_sorted.head(n_all - n_temp).reset_index(drop=True)
    train_profiles, VAL_PROFILES, base_test = [], [], []
    for i in range(len(pool)):
        pid = pool.loc[i, 'profile_id']
        r = i % 10
        if r == 0:
            VAL_PROFILES.append(pid)
        elif r in (1, 2):
            base_test.append(pid)
        else:
            train_profiles.append(pid)

    speed_edges = np.linspace(summary['speed_mean'].min(), summary['speed_mean'].max(), base.N_SPEED_BINS + 1)
    torque_edges = np.linspace(summary['torque_mean'].min(), summary['torque_mean'].max(), base.N_TORQUE_BINS + 1)

    def _cell(pid):
        s = int(np.digitize(summ.loc[pid, 'speed_mean'], speed_edges[1:-1]))
        t = int(np.digitize(summ.loc[pid, 'torque_mean'], torque_edges[1:-1]))
        return (s, t)

    train_cells = {_cell(pid) for pid in train_profiles}
    test_speedtorque = [pid for pid in base_test if _cell(pid) not in train_cells]
    test_complete = list(base_test) + list(test_temperature)

    # ---- Normalization ----
    all_input_cols = list(STANDARD_FEATS)
    global_min_inputs = df[all_input_cols].min().to_dict()
    global_max_inputs = df[all_input_cols].max().to_dict()
    global_min_target = df[TGT_COLS].min().to_dict()
    global_max_target = df[TGT_COLS].max().to_dict()

    df_norm = df.copy()
    for col in all_input_cols:
        r = global_max_inputs[col] - global_min_inputs[col]
        df_norm[col] = ((df[col] - global_min_inputs[col]) / (r if r != 0 else 1e-5) - 0.5) * 2
    for col in TGT_COLS:
        r = global_max_target[col] - global_min_target[col]
        df_norm[col] = ((df[col] - global_min_target[col]) / (r if r != 0 else 1e-5) - 0.5) * 2

    return dict(
        df=df, df_norm=df_norm,
        train_profiles=train_profiles, val_profiles=VAL_PROFILES,
        test_complete=test_complete, test_speedtorque=test_speedtorque, test_temperature=test_temperature,
        gmin_in=global_min_inputs, gmax_in=global_max_inputs,
        gmin_tgt=global_min_target, gmax_tgt=global_max_target,
    )


SUBSETS = [("CompleteUnseen", "test_complete"), ("SpeedTorque", "test_speedtorque"), ("Temperature", "test_temperature")]


# =========================================================================
# Data packing: training chunk sequences (for chunk training of sequence models)
# =========================================================================
def build_chunks(profiles, df_norm, feat_cols, tgt_cols, device):
    CHUNK_LEN = base.CHUNK_LEN
    out = []
    for pid in profiles:
        df_id = df_norm[df_norm['id'] == pid]
        x = torch.tensor(df_id[feat_cols].values, dtype=torch.float32, device=device)
        t = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32, device=device)
        n = len(df_id) // CHUNK_LEN
        id_chunks = []
        for i in range(n):
            s, e = i * CHUNK_LEN, i * CHUNK_LEN + CHUNK_LEN
            id_chunks.append({'x': x[s:e], 'tgt': t[s:e]})
        if id_chunks:
            out.append(id_chunks)
    return out


# =========================================================================
# LPTN forward integration (numpy, batched particle version) -- semi-implicit Euler, consistent with the main script
# =========================================================================
def lptn_integrate_batched_np(phys_batch, feat_np, T_init_real, gmin_in, gmax_in, gmin_tgt, gmax_tgt):
    """phys_batch:(P,13) per-unit parameters; feat_np:(N,10) normalized features; T_init_real:(3,) initial temperature in real ℃.
    Returns (P,N,3) in real ℃."""
    P = phys_batch.shape[0]
    N = feat_np.shape[0]

    def rv_in(val, col):
        return (val * 0.5 + 0.5) * (gmax_in[col] - gmin_in[col]) + gmin_in[col]

    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = [phys_batch[:, i] for i in range(6)]
    Cw = phys_batch[:, 6] * base.BASE_C
    Cs = phys_batch[:, 7] * base.BASE_C
    Cr = phys_batch[:, 8] * base.BASE_C
    Gsw = phys_batch[:, 9] * base.BASE_G
    Gcs = phys_batch[:, 10] * base.BASE_G
    Gsr_base = phys_batch[:, 11] * base.BASE_G
    Gram = phys_batch[:, 12] * base.BASE_G

    i_s = rv_in(feat_np[:, 2], "is")
    n_abs = np.abs(rv_in(feat_np[:, 3], "speed")) + 1e-5
    n_k = n_abs / base.N_RATED
    i_k = i_s / base.I_RATED
    T_cool = rv_in(feat_np[:, 4], "water_outlet")
    T_amb = rv_in(feat_np[:, 5], "ambient")
    dt = base.PHYSICAL_DT

    T = np.tile(np.asarray(T_init_real, dtype=np.float64)[None, :], (P, 1))
    T_all = np.zeros((P, N, 3), dtype=np.float64)
    T_all[:, 0, :] = T

    for k in range(N - 1):
        Tw, Ts, Tr = T[:, 0], T[:, 1], T[:, 2]
        n0, n1 = n_k[k], n_k[k + 1]
        i0, i1 = i_k[k], i_k[k + 1]
        Pw0 = base.P_W_BASE * (i0 ** 2) * (1.0 + base.ALPHA_CU * (Tw - 20.0)) * (1.0 + k_skin * (n0 ** 2))
        Pw1 = base.P_W_BASE * (i1 ** 2) * (1.0 + base.ALPHA_CU * (Tw - 20.0)) * (1.0 + k_skin * (n1 ** 2))
        Ps0 = (k_h * n0 * (i0 ** 1.6) + k_c * (n0 ** 2) * (i0 ** 2)) * base.BASE_K
        Ps1 = (k_h * n1 * (i1 ** 1.6) + k_c * (n1 ** 2) * (i1 ** 2)) * base.BASE_K
        Pr0 = (k_r_eddy * (n0 ** 2) * (i0 ** 2) + k_r_wind * (n0 ** 3)) * base.BASE_K
        Pr1 = (k_r_eddy * (n1 ** 2) * (i1 ** 2) + k_r_wind * (n1 ** 3)) * base.BASE_K
        Gsr0 = Gsr_base * (1.0 + k_gap * (n0 ** 0.8))
        Gsr1 = Gsr_base * (1.0 + k_gap * (n1 ** 0.8))

        pw = 0.5 * (Pw1 + Pw0)
        ps = 0.5 * (Ps1 + Ps0)
        pr = 0.5 * (Pr1 + Pr0)
        tc = 0.5 * (T_cool[k + 1] + T_cool[k])
        ta = 0.5 * (T_amb[k + 1] + T_amb[k])
        gsr = 0.5 * (Gsr1 + Gsr0)

        M_left = np.zeros((P, 3, 3))
        M_right = np.zeros((P, 3, 3))
        M_left[:, 0, 0] = 2 * Cw + dt * Gsw
        M_left[:, 0, 1] = -dt * Gsw
        M_left[:, 1, 0] = -dt * Gsw
        M_left[:, 1, 1] = 2 * Cs + dt * (Gcs + Gsw + gsr)
        M_left[:, 1, 2] = -dt * gsr
        M_left[:, 2, 1] = -dt * gsr
        M_left[:, 2, 2] = 2 * Cr + dt * (gsr + Gram)

        M_right[:, 0, 0] = 2 * Cw - dt * Gsw
        M_right[:, 0, 1] = dt * Gsw
        M_right[:, 1, 0] = dt * Gsw
        M_right[:, 1, 1] = 2 * Cs - dt * (Gcs + Gsw + gsr)
        M_right[:, 1, 2] = dt * gsr
        M_right[:, 2, 1] = dt * gsr
        M_right[:, 2, 2] = 2 * Cr - dt * (gsr + Gram)

        B = np.stack([2 * dt * pw,
                      2 * dt * ps + 2 * dt * Gcs * tc,
                      2 * dt * pr + 2 * dt * Gram * ta], axis=1)  # (P,3)

        rhs = np.einsum('pij,pj->pi', M_right, T) + B  # (P,3)
        T = np.linalg.solve(M_left, rhs[..., None])[..., 0]
        T_all[:, k + 1, :] = T
    return T_all


def lptn_integrate_np(phys, feat_np, T_init_real, gmin_in, gmax_in, gmin_tgt, gmax_tgt):
    return lptn_integrate_batched_np(phys[None, :], feat_np, T_init_real, gmin_in, gmax_in, gmin_tgt, gmax_tgt)[0]


# =========================================================================
# Forward reconstruction (torch differentiable version, reused by TNN gradient identification) -- consistent with ablation reconstruct_temperature
# =========================================================================
def reconstruct_temperature_torch(phys_vec, feat, T_init_norm, gmin_in, gmax_in, gmin_tgt, gmax_tgt):
    """phys_vec:(B,13); feat:(B,seq,10) normalized; T_init_norm:(B,1,3) normalized. Returns (B,seq,3) in real ℃."""
    B, seq, _ = feat.shape
    dt = base.PHYSICAL_DT
    dev = feat.device

    def rv_in(norm, col):
        return (norm * 0.5 + 0.5) * (gmax_in[col] - gmin_in[col]) + gmin_in[col]

    def rv_tgt(norm, col):
        return (norm * 0.5 + 0.5) * (gmax_tgt[col] - gmin_tgt[col]) + gmin_tgt[col]

    i_s = rv_in(feat[..., 2], "is").float()
    n_abs = torch.abs(rv_in(feat[..., 3], "speed").float()) + 1e-5
    T_cool = rv_in(feat[..., 4], "water_outlet").float()
    T_amb = rv_in(feat[..., 5], "ambient").float()
    n_k = n_abs / base.N_RATED
    i_k = i_s / base.I_RATED

    p = phys_vec.float()
    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = (p[:, i] for i in range(6))
    Cw = p[:, 6] * base.BASE_C
    Cs = p[:, 7] * base.BASE_C
    Cr = p[:, 8] * base.BASE_C
    Gsw = p[:, 9] * base.BASE_G
    Gcs = p[:, 10] * base.BASE_G
    Gsr_base = p[:, 11] * base.BASE_G
    Gram = p[:, 12] * base.BASE_G

    Tw = rv_tgt(T_init_norm[:, 0, 0], "active_wind")
    Ts = rv_tgt(T_init_norm[:, 0, 1], "stator")
    Tr = rv_tgt(T_init_norm[:, 0, 2], "rotor")
    T_list = [torch.stack([Tw, Ts, Tr], dim=1)]

    for k in range(seq - 1):
        n0, n1 = n_k[:, k], n_k[:, k + 1]
        i0, i1 = i_k[:, k], i_k[:, k + 1]
        Pw0 = base.P_W_BASE * (i0 ** 2) * (1.0 + base.ALPHA_CU * (Tw - 20.0)) * (1.0 + k_skin * (n0 ** 2))
        Pw1 = base.P_W_BASE * (i1 ** 2) * (1.0 + base.ALPHA_CU * (Tw - 20.0)) * (1.0 + k_skin * (n1 ** 2))
        Ps0 = (k_h * n0 * (i0 ** 1.6) + k_c * (n0 ** 2) * (i0 ** 2)) * base.BASE_K
        Ps1 = (k_h * n1 * (i1 ** 1.6) + k_c * (n1 ** 2) * (i1 ** 2)) * base.BASE_K
        Pr0 = (k_r_eddy * (n0 ** 2) * (i0 ** 2) + k_r_wind * (n0 ** 3)) * base.BASE_K
        Pr1 = (k_r_eddy * (n1 ** 2) * (i1 ** 2) + k_r_wind * (n1 ** 3)) * base.BASE_K
        Gsr0 = Gsr_base * (1.0 + k_gap * (n0 ** 0.8))
        Gsr1 = Gsr_base * (1.0 + k_gap * (n1 ** 0.8))
        pw = 0.5 * (Pw1 + Pw0)
        ps = 0.5 * (Ps1 + Ps0)
        pr = 0.5 * (Pr1 + Pr0)
        tc = 0.5 * (T_cool[:, k + 1] + T_cool[:, k])
        ta = 0.5 * (T_amb[:, k + 1] + T_amb[:, k])
        gsr = 0.5 * (Gsr1 + Gsr0)

        M_left = torch.zeros(B, 3, 3, device=dev)
        M_left[:, 0, 0] = 2 * Cw + dt * Gsw
        M_left[:, 0, 1] = -dt * Gsw
        M_left[:, 1, 0] = -dt * Gsw
        M_left[:, 1, 1] = 2 * Cs + dt * (Gcs + Gsw + gsr)
        M_left[:, 1, 2] = -dt * gsr
        M_left[:, 2, 1] = -dt * gsr
        M_left[:, 2, 2] = 2 * Cr + dt * (gsr + Gram)

        M_right = torch.zeros(B, 3, 3, device=dev)
        M_right[:, 0, 0] = 2 * Cw - dt * Gsw
        M_right[:, 0, 1] = dt * Gsw
        M_right[:, 1, 0] = dt * Gsw
        M_right[:, 1, 1] = 2 * Cs - dt * (Gcs + Gsw + gsr)
        M_right[:, 1, 2] = dt * gsr
        M_right[:, 2, 1] = dt * gsr
        M_right[:, 2, 2] = 2 * Cr - dt * (gsr + Gram)

        Bvec = torch.stack([2 * dt * pw,
                            2 * dt * ps + 2 * dt * Gcs * tc,
                            2 * dt * pr + 2 * dt * Gram * ta], dim=1)
        T_k = torch.stack([Tw, Ts, Tr], dim=1)
        rhs = torch.bmm(M_right, T_k.unsqueeze(-1)).squeeze(-1) + Bvec
        T_next = torch.linalg.solve(M_left, rhs)
        Tw, Ts, Tr = T_next[:, 0], T_next[:, 1], T_next[:, 2]
        T_list.append(T_next)
    return torch.stack(T_list, dim=1)


# =========================================================================
# Model classes (unified forward(enc_x, env_x, T_init) -> (temp, phys_or_None))
# =========================================================================
class PlainTransformer(nn.Module):
    """PI-TF with physics head / physics injection / uncertainty removed = pure Transformer."""
    def __init__(self, hidden=64, out=3):
        super().__init__()
        self.enc_input_linear = nn.Linear(13, hidden)   # env(10)+T_init(3)
        self.enc_pos = base.PositionalEncoding(hidden)
        enc_layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=base.N_HEADS,
                                               dim_feedforward=256, batch_first=True, dropout=base.DROPOUT)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=base.NUM_LAYERS)
        self.dec_input_linear = nn.Linear(10, hidden)   # env only
        self.dec_pos = base.PositionalEncoding(hidden)
        dec_layer = nn.TransformerDecoderLayer(d_model=hidden, nhead=base.N_HEADS,
                                               dim_feedforward=256, batch_first=True, dropout=base.DROPOUT)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=base.NUM_LAYERS)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.Mish(), nn.Linear(32, out))

    def forward(self, enc_x, env_x, T_init):
        seq = env_x.size(1)
        x = torch.cat([env_x, T_init.expand(-1, seq, -1)], dim=-1)  # (B,seq,13)
        mask = nn.Transformer.generate_square_subsequent_mask(seq).to(env_x.device)
        z = self.encoder(self.enc_pos(self.enc_input_linear(x)), mask=mask)
        d = self.decoder(self.dec_pos(self.dec_input_linear(env_x)), memory=z, tgt_mask=mask)
        return self.head(d), None


class RNNNet(nn.Module):
    """LSTM/GRU sequence model. When feat_dim=10, input is [env+T_init]; when feat_dim=13, env contains the three lptn columns,
    input is [env10+lptn3+T_init3], outputs the residual, final = lptn + residual."""
    def __init__(self, rnn_type='lstm', feat_dim=10, hidden=64, out=3, residual=False):
        super().__init__()
        self.residual = residual
        self.rnn_type = rnn_type
        in_dim = feat_dim + 3
        if rnn_type == 'lstm':
            self.rnn = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True)
        else:
            self.rnn = nn.GRU(in_dim, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.Mish(), nn.Linear(32, out))

    def forward(self, enc_x, env_x, T_init):
        seq = env_x.size(1)
        lptn = env_x[..., 10:13] if self.residual else None
        x = torch.cat([env_x, T_init.expand(-1, seq, -1)], dim=-1)  # feat_dim+3
        h, _ = self.rnn(x)
        y = self.head(h)
        if self.residual:
            return lptn + y, None
        return y, None


class MLPNet(nn.Module):
    """Static pointwise MLP. feat_dim -> 3."""
    def __init__(self, feat_dim=10, hidden=64, out=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim, hidden), nn.Mish(),
                                 nn.Linear(hidden, hidden), nn.Mish(), nn.Linear(hidden, out))

    def forward(self, x):
        return self.net(x)


# =========================================================================
# Trainer: chunk training for sequence models (data-only or + physics)
# =========================================================================
def train_chunked(model, train_profiles_data, val_profiles, df_norm, feat_cols, tgt_cols,
                  gmin_in, gmax_in, gmin_tgt, gmax_tgt, epochs, use_physics=False, uncertainty=False):
    DEVICE = base.DEVICE
    CHUNK_LEN = base.CHUNK_LEN
    opt = torch.optim.Adam(model.parameters(), lr=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=base.ETA_MIN)
    scaler = torch.cuda.amp.GradScaler()

    ranges = torch.tensor([gmax_tgt[c] - gmin_tgt[c] for c in tgt_cols], dtype=torch.float32, device=DEVICE)
    scales = ranges / 2.0

    hist = dict(train=[], val=[], data=[], phy=[])
    for epoch in range(epochs):
        model.train()
        ep_tr = ep_da = ep_ph = 0.0
        cnt = 0
        current_T_inits = [pc[0]['tgt'][0:1, :].to(DEVICE) for pc in train_profiles_data]
        max_chunks = max(len(pc) for pc in train_profiles_data)

        for c_idx in range(max_chunks):
            bx, bt, bT, valid = [], [], [], []
            for prof_idx, pc in enumerate(train_profiles_data):
                if c_idx < len(pc):
                    bx.append(pc[c_idx]['x'])
                    bt.append(pc[c_idx]['tgt'])
                    bT.append(current_T_inits[prof_idx])
                    valid.append(prof_idx)
            if not bx:
                break
            x = torch.stack(bx).to(DEVICE)
            targets = torch.stack(bt).to(DEVICE)
            T_init = torch.stack(bT).to(DEVICE)

            with torch.cuda.amp.autocast():
                temp_preds, phys = model(x, x, T_init)
                with torch.no_grad():
                    for j, prof_idx in enumerate(valid):
                        current_T_inits[prof_idx] = temp_preds[j, -1:, :].detach()

                err_real = (temp_preds - targets) * scales
                mse = torch.mean(err_real ** 2)
                if uncertainty and hasattr(model, 'log_vars'):
                    lv = model.log_vars
                    mse_w = torch.mean(err_real[..., 0] ** 2)
                    mse_s = torch.mean(err_real[..., 1] ** 2)
                    mse_r = torch.mean(err_real[..., 2] ** 2)
                    loss_data_mse = (mse_w * torch.exp(-lv[0]) + lv[0]
                                     + mse_s * torch.exp(-lv[1]) + lv[1]
                                     + mse_r * torch.exp(-lv[2]) + lv[2])
                else:
                    loss_data_mse = mse

                loss_ic = torch.mean(((temp_preds[:, 0:1, :] - T_init) * scales) ** 2)
                dT = (temp_preds * scales)
                loss_smooth_1st = torch.mean(torch.abs((dT[:, 1:, :] - dT[:, :-1, :]) / base.PHYSICAL_DT)) / 3.0
                d2 = (dT[:, 2:, :] - 2 * dT[:, 1:-1, :] + dT[:, :-2, :]) / (base.PHYSICAL_DT ** 2)
                loss_smooth_2nd = torch.mean(torch.abs(d2)) / 3.0
                loss_data = loss_data_mse + base.GAMMA_DATA_SMOOTH * (loss_smooth_1st + loss_smooth_2nd) + base.DATA_IC * loss_ic

                if use_physics and phys is not None:
                    loss_res, loss_sm = base.physics_loss_function(
                        phys, x, x, temp_preds, gmax_in, gmin_in, gmax_tgt, gmin_tgt)
                    loss_phy_raw = loss_res + base.BETA_PHY_SMOOTH * loss_sm
                    if uncertainty and hasattr(model, 'log_vars'):
                        loss_phy = loss_phy_raw * torch.exp(-model.log_vars[3]) + model.log_vars[3]
                    else:
                        loss_phy = loss_phy_raw
                    loss_total = loss_data + loss_phy
                else:
                    loss_phy_raw = None
                    loss_total = loss_data

            opt.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()

            ep_tr += loss_total.item()
            ep_da += loss_data.item()
            if loss_phy_raw is not None:
                ep_ph += loss_phy_raw.item()
            cnt += 1

        sched.step()
        hist['train'].append(ep_tr / max(1, cnt))
        hist['data'].append(ep_da / max(1, cnt))
        hist['phy'].append(ep_ph / max(1, cnt))

        # Validation
        model.eval()
        ev = 0.0
        vc = 0
        with torch.no_grad():
            for pid in val_profiles:
                df_id = df_norm[df_norm['id'] == pid]
                xf = torch.tensor(df_id[feat_cols].values, dtype=torch.float32).to(DEVICE)
                tf = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32).to(DEVICE)
                n = len(df_id) // CHUNK_LEN
                if n == 0:
                    continue
                last = None
                for i in range(n):
                    s, e = i * CHUNK_LEN, i * CHUNK_LEN + CHUNK_LEN
                    Ti = tf[s:s + 1, :].unsqueeze(0) if i == 0 else last
                    vp, _ = model(xf[s:e].unsqueeze(0), xf[s:e].unsqueeze(0), Ti)
                    last = vp[:, -1:, :].detach()
                    ev += nn.MSELoss()(vp, tf[s:e].unsqueeze(0)).item()
                    vc += 1
        hist['val'].append(ev / max(1, vc))

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"    epoch {epoch + 1:4d}/{epochs} | train {hist['train'][-1]:.4f} "
                  f"(data {hist['data'][-1]:.4f}, phy {hist['phy'][-1]:.4f}) | val {hist['val'][-1]:.4f}")
    return hist


def evaluate_relay(model, df_norm, id_list, feat_cols, tgt_cols):
    """Causal growing-window relay evaluation, returns true_norm/pred_norm (N,3) and id_lengths."""
    DEVICE = base.DEVICE
    CHUNK_LEN = base.CHUNK_LEN
    model.eval()
    all_t, all_p, id_lengths = [], [], []
    with torch.no_grad():
        for pid in id_list:
            df_id = df_norm[df_norm['id'] == pid]
            total = len(df_id)
            if total < CHUNK_LEN:
                continue
            xf = torch.tensor(df_id[feat_cols].values, dtype=torch.float32).to(DEVICE)
            tf = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32).to(DEVICE)
            preds = torch.zeros_like(tf)
            preds[0, :] = tf[0, :]
            for t in range(total):
                if t < CHUNK_LEN:
                    s, e = 0, t + 1
                    ii = 0
                else:
                    s = t - CHUNK_LEN + 1
                    e = t + 1
                    ii = s - 1
                Ti = preds[ii:ii + 1].unsqueeze(0)
                tp, _ = model(xf[s:e].unsqueeze(0), xf[s:e].unsqueeze(0), Ti)
                if t > 0:
                    preds[t] = tp[0, -1, :]
            all_t.append(tf.cpu().numpy())
            all_p.append(preds.cpu().numpy())
            id_lengths.append(total)
    if not all_t:
        return None, None, []
    return np.concatenate(all_t, axis=0), np.concatenate(all_p, axis=0), id_lengths


def evaluate_pointwise_norm(model, df_norm, id_list, feat_cols, tgt_cols):
    """Pointwise model evaluation (in normalized domain), returns true_norm/pred_norm."""
    DEVICE = base.DEVICE
    model.eval()
    Xs, Ts = [], []
    with torch.no_grad():
        for pid in id_list:
            df_id = df_norm[df_norm['id'] == pid]
            Xs.append(torch.tensor(df_id[feat_cols].values, dtype=torch.float32).to(DEVICE))
            Ts.append(torch.tensor(df_id[tgt_cols].values, dtype=torch.float32).to(DEVICE))
    X = torch.cat(Xs, 0)
    T = torch.cat(Ts, 0)
    with torch.no_grad():
        P = model(X)
    return T.cpu().numpy(), P.cpu().numpy()


# =========================================================================
# Pointwise trainer (MLP / LPTN+MLP residual)
# =========================================================================
def train_pointwise(model, X, y, epochs, bs=2048):
    N = X.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(N)
        total = 0.0
        cnt = 0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            xb, yb = X[idx], y[idx]
            opt.zero_grad()
            loss = nn.MSELoss()(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item()
            cnt += 1
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"    epoch {epoch + 1:4d}/{epochs} | mse {total / max(1, cnt):.6f}")
    return model


# =========================================================================
# Parameter identification: TNN gradient identification / pure LPTN PSO identification
# =========================================================================
def identify_lptn_grad(ident_profiles, df_norm, gmin_in, gmax_in, gmin_tgt, gmax_tgt, iters, ident_steps, seed):
    """Thermal neural network TNN: the 13 LPTN parameters are learned with Adam gradients (forward-reconstruction MSE). Returns (13,) per-unit parameters."""
    base.seed_everything(seed)
    DEVICE = base.DEVICE
    feat_cols = STANDARD_FEATS

    # Each profile is truncated to ident_steps; lengths may differ -> pad uniformly to n_max, masking padded regions.
    profs = []
    for pid in ident_profiles:
        df_id = df_norm[df_norm['id'] == pid]
        n = min(len(df_id), ident_steps)
        x = df_id[feat_cols].values[:n].astype(np.float32)
        tgt = df_id[TGT_COLS].values[:n].astype(np.float32)
        profs.append((x, tgt, n))
    n_max = max(n for _, _, n in profs)

    Xs, Ts, Tis, masks = [], [], [], []
    for x, tgt, n in profs:
        # mode='edge' replicates the last value; causal LPTN forward is unaffected by tail padding, padded region is masked by mask
        xp = np.pad(x, ((0, n_max - n), (0, 0)), mode='edge')
        tp = np.pad(tgt, ((0, n_max - n), (0, 0)), mode='edge')
        m = np.zeros((n_max,), dtype=np.float32)
        m[:n] = 1.0
        Xs.append(xp); Ts.append(tp); Tis.append(tp[0:1]); masks.append(m)
    X = torch.tensor(np.stack(Xs, 0), dtype=torch.float32, device=DEVICE)   # (B, n_max, 10)
    Tgt = torch.tensor(np.stack(Ts, 0), dtype=torch.float32, device=DEVICE)  # (B, n_max, 3) normalized
    Ti = torch.tensor(np.stack(Tis, 0), dtype=torch.float32, device=DEVICE)  # (B, 1, 3) normalized
    mask = torch.tensor(np.stack(masks, 0), dtype=torch.float32, device=DEVICE)  # (B, n_max)

    # Denormalize ground truth to ℃
    ranges = torch.tensor([gmax_tgt[c] - gmin_tgt[c] for c in TGT_COLS], dtype=torch.float32, device=DEVICE)
    mins = torch.tensor([gmin_tgt[c] for c in TGT_COLS], dtype=torch.float32, device=DEVICE)
    Tgt_real = Tgt * (ranges / 2.0) + (ranges / 2.0 + mins)

    pmin = torch.tensor(PHYS_MIN, dtype=torch.float32, device=DEVICE)
    pmax = torch.tensor(PHYS_MAX, dtype=torch.float32, device=DEVICE)
    raw = nn.Parameter(torch.zeros(13, device=DEVICE))  # sigmoid(0)=0.5 -> midpoint

    opt = torch.optim.Adam([raw], lr=1e-2)
    for it in range(iters):
        phys = torch.sigmoid(raw) * (pmax - pmin) + pmin
        B = X.shape[0]
        Trec = reconstruct_temperature_torch(phys.expand(B, -1), X, Ti, gmin_in, gmax_in, gmin_tgt, gmax_tgt)
        se = (Trec - Tgt_real) ** 2                       # (B, n_max, 3)
        loss = (se * mask.unsqueeze(-1)).sum() / (mask.sum() * 3.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % 50 == 0 or it == 0:
            print(f"    TNN ident iter {it + 1:4d}/{iters} | mse {loss.item():.4f}")
    with torch.no_grad():
        phys = torch.sigmoid(raw) * (pmax - pmin) + pmin
    return phys.detach().cpu().numpy()


def identify_lptn_pso(ident_profiles, df_norm, gmin_in, gmax_in, gmin_tgt, gmax_tgt,
                      ident_steps, seed, n_particles=30, n_iter=80):
    """Pure LPTN: PSO global identification (following Cao[3]'s identification idea, reduced to three nodes). Returns (13,) per-unit parameters."""
    rng = np.random.default_rng(seed)
    feat_cols = STANDARD_FEATS

    # Build identification data (list: feat_np[N,10], tgt_real[N,3], T_init_real[3])
    ident_data = []
    for pid in ident_profiles:
        df_id = df_norm[df_norm['id'] == pid]
        n = min(len(df_id), ident_steps)
        feat_np = df_id[feat_cols].values[:n].astype(np.float64)
        tgt_norm = df_id[TGT_COLS].values[:n].astype(np.float64)
        tgt_real = denorm(tgt_norm, gmin_tgt, gmax_tgt)
        T_init_real = tgt_real[0]
        ident_data.append((feat_np, tgt_real, T_init_real))

    def batched_loss(phys_batch):
        # phys_batch:(P,13) -> (P,) mean MSE of each particle on the identification set
        P = phys_batch.shape[0]
        losses = np.zeros(P)
        for feat_np, tgt_real, Ti in ident_data:
            T_all = lptn_integrate_batched_np(phys_batch, feat_np, Ti, gmin_in, gmax_in, gmin_tgt, gmax_tgt)
            losses += np.mean((T_all - tgt_real[None, :, :]) ** 2, axis=(1, 2))
        return losses / len(ident_data)

    pos = rng.uniform(PHYS_MIN, PHYS_MAX, size=(n_particles, 13))
    vel = rng.uniform(-0.1, 0.1, size=(n_particles, 13)) * (PHYS_MAX - PHYS_MIN)
    pbest = pos.copy()
    pbest_f = batched_loss(pos)
    g = int(np.argmin(pbest_f))
    gbest = pbest[g].copy()
    gbest_f = pbest_f[g]
    w, c1, c2 = 0.7, 1.5, 1.5
    for it in range(n_iter):
        r1 = rng.random((n_particles, 13))
        r2 = rng.random((n_particles, 13))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        pos = np.clip(pos + vel, PHYS_MIN, PHYS_MAX)
        f = batched_loss(pos)
        better = f < pbest_f
        pbest[better] = pos[better]
        pbest_f[better] = f[better]
        if f.min() < gbest_f:
            gbest = pos[int(np.argmin(f))].copy()
            gbest_f = f.min()
        if (it + 1) % 10 == 0 or it == 0:
            print(f"    PSO iter {it + 1:3d}/{n_iter} | best mse {gbest_f:.4f}")
    return gbest


def add_lptn_columns(df_norm, phys, gmin_in, gmax_in, gmin_tgt, gmax_tgt):
    """Run open-loop LPTN forward integration on each profile of df_norm, appending three normalized columns lptn_w/s/r. Returns the new df_norm."""
    df = df_norm.copy()
    lw = np.zeros(len(df))
    ls = np.zeros(len(df))
    lr = np.zeros(len(df))
    for pid, g in df.groupby('id'):
        feat_np = g[STANDARD_FEATS].values.astype(np.float64)
        tgt_norm = g[TGT_COLS].values.astype(np.float64)
        tgt_real = denorm(tgt_norm, gmin_tgt, gmax_tgt)
        T = lptn_integrate_np(phys, feat_np, tgt_real[0], gmin_in, gmax_in, gmin_tgt, gmax_tgt)
        T_norm = norm_real(T, gmin_tgt, gmax_tgt)
        idx = g.index
        lw[idx] = T_norm[:, 0]
        ls[idx] = T_norm[:, 1]
        lr[idx] = T_norm[:, 2]
    df['lptn_w'] = lw
    df['lptn_s'] = ls
    df['lptn_r'] = lr
    return df


# =========================================================================
# Per-method entry points: return {seed: {subset: (true_real, pred_real), meta...}}
# =========================================================================
def run_lptn_pso(D, ident_profiles, seed, ident_steps, epochs):
    t0 = time.time()
    phys = identify_lptn_pso(ident_profiles, D['df_norm'], D['gmin_in'], D['gmax_in'],
                             D['gmin_tgt'], D['gmax_tgt'], ident_steps, seed, n_iter=epochs)
    train_t = time.time() - t0
    results = {}
    t1 = time.time()
    for name, key in SUBSETS:
        ids = D[key]
        tt, pp = [], []
        for pid in ids:
            g = D['df_norm'][D['df_norm']['id'] == pid]
            feat_np = g[STANDARD_FEATS].values.astype(np.float64)
            tgt_real = denorm(g[TGT_COLS].values.astype(np.float64), D['gmin_tgt'], D['gmax_tgt'])
            T = lptn_integrate_np(phys, feat_np, tgt_real[0], D['gmin_in'], D['gmax_in'], D['gmin_tgt'], D['gmax_tgt'])
            tt.append(tgt_real)
            pp.append(T)
        results[name] = (np.concatenate(tt, 0), np.concatenate(pp, 0))
    infer_t = time.time() - t1
    return results, dict(params=13, train_time=train_t, infer_time=infer_t)


def run_thermalnn(D, ident_profiles, seed, ident_steps, epochs):
    t0 = time.time()
    phys = identify_lptn_grad(ident_profiles, D['df_norm'], D['gmin_in'], D['gmax_in'],
                              D['gmin_tgt'], D['gmax_tgt'], epochs, ident_steps, seed)
    train_t = time.time() - t0
    results = {}
    t1 = time.time()
    for name, key in SUBSETS:
        tt, pp = [], []
        for pid in D[key]:
            g = D['df_norm'][D['df_norm']['id'] == pid]
            feat_np = g[STANDARD_FEATS].values.astype(np.float64)
            tgt_real = denorm(g[TGT_COLS].values.astype(np.float64), D['gmin_tgt'], D['gmax_tgt'])
            T = lptn_integrate_np(phys, feat_np, tgt_real[0], D['gmin_in'], D['gmax_in'], D['gmin_tgt'], D['gmax_tgt'])
            tt.append(tgt_real)
            pp.append(T)
        results[name] = (np.concatenate(tt, 0), np.concatenate(pp, 0))
    infer_t = time.time() - t1
    return results, dict(params=13, train_time=train_t, infer_time=infer_t)


def run_mlp(D, seed, epochs):
    base.seed_everything(seed)
    DEVICE = base.DEVICE
    feat_cols = STANDARD_FEATS
    train_ids = D['train_profiles']
    Xtr = torch.cat([torch.tensor(D['df_norm'][D['df_norm']['id'] == p][feat_cols].values, dtype=torch.float32)
                     for p in train_ids], 0).to(DEVICE)
    ytr = torch.cat([torch.tensor(D['df_norm'][D['df_norm']['id'] == p][TGT_COLS].values, dtype=torch.float32)
                     for p in train_ids], 0).to(DEVICE)
    model = MLPNet(feat_dim=len(feat_cols)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    train_pointwise(model, Xtr, ytr, epochs)
    train_t = time.time() - t0
    results = {}
    t1 = time.time()
    for name, key in SUBSETS:
        tn, pn = evaluate_pointwise_norm(model, D['df_norm'], D[key], feat_cols, TGT_COLS)
        results[name] = (denorm(tn, D['gmin_tgt'], D['gmax_tgt']), denorm(pn, D['gmin_tgt'], D['gmax_tgt']))
    infer_t = time.time() - t1
    return results, dict(params=n_params, train_time=train_t, infer_time=infer_t)


def run_rnn(D, seed, epochs, rnn_type='lstm'):
    base.seed_everything(seed)
    DEVICE = base.DEVICE
    feat_cols = STANDARD_FEATS
    train_data = build_chunks(D['train_profiles'], D['df_norm'], feat_cols, TGT_COLS, DEVICE)
    model = RNNNet(rnn_type=rnn_type, feat_dim=len(feat_cols), residual=False).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    train_chunked(model, train_data, D['val_profiles'], D['df_norm'], feat_cols, TGT_COLS,
                  D['gmin_in'], D['gmax_in'], D['gmin_tgt'], D['gmax_tgt'], epochs)
    train_t = time.time() - t0
    results = {}
    t1 = time.time()
    for name, key in SUBSETS:
        tn, pn, _ = evaluate_relay(model, D['df_norm'], D[key], feat_cols, TGT_COLS)
        results[name] = (denorm(tn, D['gmin_tgt'], D['gmax_tgt']), denorm(pn, D['gmin_tgt'], D['gmax_tgt']))
    infer_t = time.time() - t1
    return results, dict(params=n_params, train_time=train_t, infer_time=infer_t)


def run_transformer(D, seed, epochs):
    base.seed_everything(seed)
    DEVICE = base.DEVICE
    feat_cols = STANDARD_FEATS
    train_data = build_chunks(D['train_profiles'], D['df_norm'], feat_cols, TGT_COLS, DEVICE)
    model = PlainTransformer().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    train_chunked(model, train_data, D['val_profiles'], D['df_norm'], feat_cols, TGT_COLS,
                  D['gmin_in'], D['gmax_in'], D['gmin_tgt'], D['gmax_tgt'], epochs)
    train_t = time.time() - t0
    results = {}
    t1 = time.time()
    for name, key in SUBSETS:
        tn, pn, _ = evaluate_relay(model, D['df_norm'], D[key], feat_cols, TGT_COLS)
        results[name] = (denorm(tn, D['gmin_tgt'], D['gmax_tgt']), denorm(pn, D['gmin_tgt'], D['gmax_tgt']))
    infer_t = time.time() - t1
    return results, dict(params=n_params, train_time=train_t, infer_time=infer_t)


def run_pitf(D, seed, epochs):
    base.seed_everything(seed)
    DEVICE = base.DEVICE
    feat_cols = STANDARD_FEATS
    train_data = build_chunks(D['train_profiles'], D['df_norm'], feat_cols, TGT_COLS, DEVICE)
    model = base.Stateful_Transformer_PGLT(enc_in_dim=13, env_in_dim=10, hidden_dim=base.HIDDEN_DIM,
                                           output_dim=3, phys_head_dim=base.PHYS_HEAD_DIM,
                                           temp_head_dim=base.TEMP_HEAD_DIM).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    train_chunked(model, train_data, D['val_profiles'], D['df_norm'], feat_cols, TGT_COLS,
                  D['gmin_in'], D['gmax_in'], D['gmin_tgt'], D['gmax_tgt'], epochs,
                  use_physics=True, uncertainty=True)
    train_t = time.time() - t0
    results = {}
    t1 = time.time()
    for name, key in SUBSETS:
        tn, pn, _ = evaluate_relay(model, D['df_norm'], D[key], feat_cols, TGT_COLS)
        results[name] = (denorm(tn, D['gmin_tgt'], D['gmax_tgt']), denorm(pn, D['gmin_tgt'], D['gmax_tgt']))
    infer_t = time.time() - t1
    return results, dict(params=n_params, train_time=train_t, infer_time=infer_t)


def run_lptn_residual(D, ident_profiles, seed, epochs, ident_steps):
    base.seed_everything(seed)
    DEVICE = base.DEVICE
    t0 = time.time()
    phys = identify_lptn_grad(ident_profiles, D['df_norm'], D['gmin_in'], D['gmax_in'],
                              D['gmin_tgt'], D['gmax_tgt'], epochs, ident_steps, seed)
    df_lptn = add_lptn_columns(D['df_norm'], phys, D['gmin_in'], D['gmax_in'], D['gmin_tgt'], D['gmax_tgt'])
    feat_cols = STANDARD_FEATS + ['lptn_w', 'lptn_s', 'lptn_r']
    # Residual target: true_norm - lptn_norm
    df_train = df_lptn[df_lptn['id'].isin(D['train_profiles'])]
    X = torch.tensor(df_train[feat_cols].values, dtype=torch.float32).to(DEVICE)
    y = torch.tensor(df_train[TGT_COLS].values, dtype=torch.float32).to(DEVICE) - torch.tensor(
        df_train[['lptn_w', 'lptn_s', 'lptn_r']].values, dtype=torch.float32).to(DEVICE)
    model = MLPNet(feat_dim=len(feat_cols)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    train_pointwise(model, X, y, epochs)
    train_t = time.time() - t0

    results = {}
    t1 = time.time()
    with torch.no_grad():
        for name, key in SUBSETS:
            ids = D[key]
            tn_list, pn_list = [], []
            for pid in ids:
                g = df_lptn[df_lptn['id'] == pid]
                xg = torch.tensor(g[feat_cols].values, dtype=torch.float32).to(DEVICE)
                lg = torch.tensor(g[['lptn_w', 'lptn_s', 'lptn_r']].values, dtype=torch.float32).to(DEVICE)
                pred_norm = lg + model(xg)  # lptn + residual
                pn_list.append(pred_norm.cpu().numpy())
                tn_list.append(g[TGT_COLS].values.astype(np.float64))
            tn = np.concatenate(tn_list, 0)
            pn = np.concatenate(pn_list, 0)
            results[name] = (denorm(tn, D['gmin_tgt'], D['gmax_tgt']), denorm(pn, D['gmin_tgt'], D['gmax_tgt']))
    infer_t = time.time() - t1
    return results, dict(params=n_params, train_time=train_t, infer_time=infer_t)


def run_lptn_lstm(D, ident_profiles, seed, epochs, ident_steps):
    base.seed_everything(seed)
    DEVICE = base.DEVICE
    t0 = time.time()
    phys = identify_lptn_grad(ident_profiles, D['df_norm'], D['gmin_in'], D['gmax_in'],
                              D['gmin_tgt'], D['gmax_tgt'], epochs, ident_steps, seed)
    df_lptn = add_lptn_columns(D['df_norm'], phys, D['gmin_in'], D['gmax_in'], D['gmin_tgt'], D['gmax_tgt'])
    # Liu[24]: LSTM input = operating state + LPTN's own output temperature (residual connection); no measured temperature is fed in
    feat_cols = STANDARD_FEATS + ['lptn_w', 'lptn_s', 'lptn_r']
    train_data = build_chunks(D['train_profiles'], df_lptn, feat_cols, TGT_COLS, DEVICE)
    model = RNNNet(rnn_type='lstm', feat_dim=len(feat_cols), residual=True).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    train_chunked(model, train_data, D['val_profiles'], df_lptn, feat_cols, TGT_COLS,
                  D['gmin_in'], D['gmax_in'], D['gmin_tgt'], D['gmax_tgt'], epochs)
    train_t = time.time() - t0

    results = {}
    t1 = time.time()
    for name, key in SUBSETS:
        tn, pn, _ = evaluate_relay(model, df_lptn, D[key], feat_cols, TGT_COLS)
        results[name] = (denorm(tn, D['gmin_tgt'], D['gmax_tgt']), denorm(pn, D['gmin_tgt'], D['gmax_tgt']))
    infer_t = time.time() - t1
    return results, dict(params=n_params, train_time=train_t, infer_time=infer_t, phys=phys)


def run_gbdt(D, seed, estimators, use_filter, sensorless=False, node='rotor', verbose=1):
    from sklearn.ensemble import GradientBoostingRegressor
    df = D['df']
    cfg = GBDT_NODE_CONFIG[node]
    feat_cols = GBDT_SENSORLESS_FEATS_RAW if sensorless else cfg['feats']
    target_col = cfg['target_col']
    node_idx = cfg['node_idx']
    train_ids = D['train_profiles']

    Xtr = df[df['id'].isin(train_ids)][feat_cols].values
    ytr = df[df['id'].isin(train_ids)][target_col].values

    model = GradientBoostingRegressor(loss='squared_error', n_estimators=estimators,
                                      learning_rate=0.09, max_depth=3, subsample=1.0,
                                      random_state=seed, verbose=verbose)
    t0 = time.time()
    print(f"    GBDT[{node}] fitting ({estimators} estimators, {len(feat_cols)} feats) ...", flush=True)
    model.fit(Xtr, ytr)
    train_t = time.time() - t0
    n_params = estimators  # number of estimators used as scale metric

    beta = math.exp(-0.01 * base.PHYSICAL_DT) if use_filter else 0.0

    results = {}
    t1 = time.time()
    for name, key in SUBSETS:
        ids = D[key]
        tt, pp = [], []
        for pid in ids:
            g = df[df['id'] == pid]
            Xte = g[feat_cols].values
            pred = model.predict(Xte)
            if use_filter:
                f = pred.copy()
                for k in range(1, len(f)):
                    f[k] = beta * f[k - 1] + (1 - beta) * pred[k]
                pred = f
            tt.append(g[[target_col]].values)
            pp.append(pred.reshape(-1, 1))
        true_r = np.concatenate(tt, 0)
        pred_r = np.concatenate(pp, 0)
        # Only the current node has predictions; other nodes are filled with NaN (ignored in summary)
        full_true = np.full((len(true_r), 3), np.nan)
        full_pred = np.full((len(pred_r), 3), np.nan)
        full_true[:, node_idx] = true_r[:, 0]
        full_pred[:, node_idx] = pred_r[:, 0]
        results[name] = (full_true, full_pred)
    infer_t = time.time() - t1
    return results, dict(params=n_params, train_time=train_t, infer_time=infer_t)


# =========================================================================
# Summary: metric computation + CSV accumulation + console table
# =========================================================================
def compute_metrics_masked(true_real, pred_real):
    """Compute metrics per node for matrices containing NaN (e.g. GBDT rotor only); skip all-NaN nodes."""
    out = {}
    for j, n in enumerate(NODES):
        e = true_real[:, j] - pred_real[:, j]
        valid = ~np.isnan(e)
        if valid.sum() == 0:
            continue
        e = e[valid]
        a = np.abs(e)
        tv = true_real[:, j][valid]
        L = NODE_LETTER[n]
        mae = float(np.mean(a))
        rmse = float(np.sqrt(np.mean(e ** 2)))
        rng = float(np.max(tv) - np.min(tv))
        rng = rng if rng != 0 else 1e-5
        ss_res = float(np.sum(e ** 2))
        ss_tot = float(np.sum((tv - np.mean(tv)) ** 2))
        out[f'{L}_MAE'] = mae
        out[f'{L}_RMSE'] = rmse
        out[f'{L}_NMAE'] = mae / rng * 100.0
        out[f'{L}_NRMSE'] = rmse / rng * 100.0
        out[f'{L}_Max'] = float(np.max(a))
        out[f'{L}_P95'] = float(np.percentile(a, 95))
        out[f'{L}_R2'] = 1.0 - ss_res / (ss_tot + 1e-9)
    ef = (true_real - pred_real).ravel()
    valid = ~np.isnan(ef)
    ef = ef[valid]
    af = np.abs(ef)
    tf = true_real.ravel()
    tfv = tf[valid]
    gmae = float(np.mean(af))
    grmse = float(np.sqrt(np.mean(ef ** 2)))
    grng = float(np.max(tfv) - np.min(tfv))
    grng = grng if grng != 0 else 1e-5
    ss_res = float(np.sum(ef ** 2))
    ss_tot = float(np.sum((tfv - np.mean(tfv)) ** 2))
    out['G_MAE'] = gmae
    out['G_RMSE'] = grmse
    out['G_NMAE'] = gmae / grng * 100.0
    out['G_NRMSE'] = grmse / grng * 100.0
    out['G_Max'] = float(np.max(af))
    out['G_P95'] = float(np.percentile(af, 95))
    out['G_R2'] = 1.0 - ss_res / (ss_tot + 1e-9)
    return out


def _acquire_lock(name='results', timeout=1800):
    """Cross-process write lock: when multiple methods run in parallel, serialize CSV read-modify-write to avoid overwriting each other."""
    import time as _time
    lock_path = os.path.join(RESULTS_DIR, f'.{name}.lock')
    deadline = _time.time() + timeout
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock_path
        except FileExistsError:
            if _time.time() > deadline:
                raise TimeoutError(f'Failed to acquire write lock: {lock_path}')
            _time.sleep(2)


def _release_lock(lock_path):
    try:
        os.remove(lock_path)
    except OSError:
        pass


def save_lptn_params(method, seed_records):
    """Write LPTN physical parameters identified per seed into lptn_params.csv (including winding/rotor node parameters)."""
    rows = []
    for rec in seed_records:
        if 'phys' not in rec['meta']:
            continue
        row = dict(method=method, seed=rec['seed'])
        row.update(phys_to_named(rec['meta']['phys']))
        rows.append(row)
    if not rows:
        return
    path = os.path.join(RESULTS_DIR, 'lptn_params.csv')
    lock = _acquire_lock(name='lptn_params')
    try:
        new_df = pd.DataFrame(rows)
        if os.path.exists(path):
            old = pd.read_csv(path)
            old = old[old['method'] != method]
            new_df = pd.concat([old, new_df], ignore_index=True)
        new_df = new_df[['method', 'seed'] + LPTN_PARAM_NAMES]
        new_df.to_csv(path, index=False)
    finally:
        _release_lock(lock)


def save_summary(method, seed_records):
    long_path = os.path.join(RESULTS_DIR, 'baselines_results_long.csv')
    meta_path = os.path.join(RESULTS_DIR, 'baselines_meta.csv')

    long_rows = []
    meta_rows = []
    for rec in seed_records:
        seed = rec['seed']
        meta_rows.append(dict(method=method, seed=seed, params=rec['meta']['params'],
                              train_time_s=rec['meta']['train_time'], infer_time_s=rec['meta']['infer_time']))
        for subset, (true_real, pred_real) in rec['subsets'].items():
            m = compute_metrics_masked(true_real, pred_real)
            for node in ['W', 'S', 'R', 'G']:
                if f'{node}_MAE' in m:
                    long_rows.append(dict(method=method, seed=seed, subset=subset, node=node,
                                          MAE=m[f'{node}_MAE'], RMSE=m[f'{node}_RMSE'],
                                          NMAE=m[f'{node}_NMAE'], NRMSE=m[f'{node}_NRMSE'],
                                          Max=m[f'{node}_Max'], P95=m[f'{node}_P95'], R2=m[f'{node}_R2']))

    lock = _acquire_lock()
    try:
        if os.path.exists(long_path):
            old = pd.read_csv(long_path)
            old = old[old['method'] != method]
            pd.concat([old, pd.DataFrame(long_rows)], ignore_index=True).to_csv(long_path, index=False)
        else:
            pd.DataFrame(long_rows).to_csv(long_path, index=False)

        if os.path.exists(meta_path):
            old = pd.read_csv(meta_path)
            old = old[old['method'] != method]
            pd.concat([old, pd.DataFrame(meta_rows)], ignore_index=True).to_csv(meta_path, index=False)
        else:
            pd.DataFrame(meta_rows).to_csv(meta_path, index=False)
    finally:
        _release_lock(lock)

    save_lptn_params(method, seed_records)


# =========================================================================
# Main entry point
# =========================================================================
METHOD_KEYS = ['lptn_pso', 'thermalnn', 'mlp', 'lstm', 'gru', 'transformer',
               'lptn_residual', 'lptn_lstm', 'gbdt_orig', 'gbdt_sensorless',
               'gbdt_winding', 'gbdt_stator', 'pitf']


def dispatch(method, D, seed, epochs, ident_profiles, ident_steps, gbdt_estimators, use_filter, gbdt_verbose=1):
    """Explicitly dispatch by method, avoiding inconsistencies in parameter order/count of the run_* functions."""
    if method == 'lptn_pso':
        return run_lptn_pso(D, ident_profiles, seed, ident_steps, epochs)
    if method == 'thermalnn':
        return run_thermalnn(D, ident_profiles, seed, ident_steps, epochs)
    if method == 'mlp':
        return run_mlp(D, seed, epochs)
    if method in ('lstm', 'gru'):
        return run_rnn(D, seed, epochs, rnn_type=method)
    if method == 'transformer':
        return run_transformer(D, seed, epochs)
    if method == 'pitf':
        return run_pitf(D, seed, epochs)
    if method == 'lptn_residual':
        return run_lptn_residual(D, ident_profiles, seed, epochs, ident_steps)
    if method == 'lptn_lstm':
        return run_lptn_lstm(D, ident_profiles, seed, epochs, ident_steps)
    if method == 'gbdt_orig':
        return run_gbdt(D, seed, gbdt_estimators, use_filter, sensorless=False, node='rotor', verbose=gbdt_verbose)
    if method == 'gbdt_sensorless':
        return run_gbdt(D, seed, gbdt_estimators, use_filter, sensorless=True, node='rotor', verbose=gbdt_verbose)
    if method == 'gbdt_winding':
        return run_gbdt(D, seed, gbdt_estimators, use_filter, sensorless=False, node='winding', verbose=gbdt_verbose)
    if method == 'gbdt_stator':
        return run_gbdt(D, seed, gbdt_estimators, use_filter, sensorless=False, node='stator', verbose=gbdt_verbose)
    raise ValueError(f'unknown method {method}')

DEFAULT_EPOCHS = {
    'lptn_pso': 80, 'thermalnn': 300, 'mlp': 300, 'lstm': 1200, 'gru': 1200,
    'transformer': 1200, 'lptn_residual': 300, 'lptn_lstm': 1200, 'pitf': 1200,
    'gbdt_orig': 0, 'gbdt_sensorless': 0, 'gbdt_winding': 0, 'gbdt_stator': 0,
}


def main():
    parser = argparse.ArgumentParser(description='Rerun baselines under identical conditions')
    parser.add_argument('--method', required=True, choices=METHOD_KEYS)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--seed-start', type=int, default=2026)
    parser.add_argument('--epochs', type=int, default=None, help='Number of training/identification iterations (default depends on method)')
    parser.add_argument('--ident-profiles', type=int, default=12, help='Number of profiles used for LPTN identification')
    parser.add_argument('--ident-steps', type=int, default=800, help='Truncation steps for each identification profile')
    parser.add_argument('--gbdt-estimators', type=int, default=50000)
    parser.add_argument('--gbdt-verbose', type=int, default=1,
                        help='GBDT progress printing: 0=off, 1=periodic (recommended), >=2=every tree')
    parser.add_argument('--no-filter', action='store_true', help='Disable low-pass filtering of GBDT output')
    args = parser.parse_args()

    epochs = args.epochs if args.epochs is not None else DEFAULT_EPOCHS[args.method]
    print("=" * 90)
    print(f" Baselines under identical conditions: [{args.method}]  seeds={args.seeds}  epochs/iter={epochs}")
    print("=" * 90)

    D = load_data()
    print(f" Data: train={len(D['train_profiles'])} val={len(D['val_profiles'])} "
          f"complete_unseen={len(D['test_complete'])} speedtorque={len(D['test_speedtorque'])} "
          f"temperature={len(D['test_temperature'])}")

    ident_profiles = D['train_profiles'][:args.ident_profiles]

    seed_records = []
    for k in range(args.seeds):
        seed = args.seed_start + k
        print(f"\n----- seed {seed} -----")
        subsets, meta = dispatch(args.method, D, seed, epochs, ident_profiles,
                                 args.ident_steps, args.gbdt_estimators, not args.no_filter,
                                 args.gbdt_verbose)
        seed_records.append(dict(seed=seed, subsets=subsets, meta=meta))

        # Print this seed's CompleteUnseen metrics
        tr, pr = subsets['CompleteUnseen']
        m = compute_metrics_masked(tr, pr)
        print(f"  [CompleteUnseen] MAE={m.get('G_MAE', float('nan')):.3f}℃ "
              f"RMSE={m.get('G_RMSE', float('nan')):.3f}℃ "
              f"NMAE={m.get('G_NMAE', float('nan')):.2f}% NRMSE={m.get('G_NRMSE', float('nan')):.2f}% "
              f"Rotor RMSE={m.get('R_RMSE', float('nan')):.3f}℃ | params={meta['params']} "
              f"train={meta['train_time']:.0f}s infer={meta['infer_time']:.1f}s")

    save_summary(args.method, seed_records)

    # Console summary (mean±std across seeds)
    print("\n" + "=" * 100)
    print(f" Method [{args.method}] multi-seed summary (mean±std)")
    print("=" * 100)
    for subset, _ in SUBSETS:
        print(f"\n[{subset}]")
        print(f"  {'Node':<7}{'MAE(℃)':>11}{'RMSE(℃)':>11}{'NMAE(%)':>10}{'NRMSE(%)':>10}{'Max':>10}{'P95':>10}{'R2':>10}")
        for node in ['W', 'S', 'R', 'G']:
            vals = []
            for rec in seed_records:
                tr, pr = rec['subsets'][subset]
                m = compute_metrics_masked(tr, pr)
                if f'{node}_MAE' in m:
                    vals.append((m[f'{node}_MAE'], m[f'{node}_RMSE'], m[f'{node}_NMAE'],
                                 m[f'{node}_NRMSE'], m[f'{node}_Max'], m[f'{node}_P95'], m[f'{node}_R2']))
            if not vals:
                continue
            arr = np.array(vals)
            mu, sd = arr.mean(0), arr.std(0)
            label = {'W': 'Winding', 'S': 'Stator', 'R': 'Rotor', 'G': 'Global'}[node]
            print(f"  {label:<7}{mu[0]:>8.3f}±{sd[0]:.2f}{mu[1]:>8.3f}±{sd[1]:.2f}"
                  f"{mu[2]:>8.2f}±{sd[2]:.2f}{mu[3]:>8.2f}±{sd[3]:.2f}"
                  f"{mu[4]:>8.2f}±{sd[4]:.2f}{mu[5]:>8.2f}±{sd[5]:.2f}{mu[6]:>8.4f}±{sd[6]:.3f}")
    print("\nResults written to:", RESULTS_DIR)


if __name__ == '__main__':
    main()
