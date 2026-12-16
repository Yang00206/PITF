# -*- coding: utf-8 -*-
"""
PMSM four-node unified model pretraining (source domain for cross-motor transfer)
================================================================
Upgrades the PMSM LPTN from three nodes (14 parameters) to four nodes (16 parameters): stator is split into tooth + yoke,
aligned with the SRM four-node model. Physical topology is series: winding -> tooth -> yoke -> coolant, with tooth<->rotor air gap.

Order of the 16 parameters:
  k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap,       # 6 loss/convection coefficients
  Cw, Ct, Cy, Cr,                                     # 4 heat capacities
  G_wt, G_ty, G_yc, G_tr_base, G_ra_base,             # 5 thermal conductances
  k_gap_amb                                          # 1 dynamic rotor-ambient conductance coefficient

Usage: python train_pmsm_unified.py
"""
import os
import sys
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import main_lightweight_newtest as base
from unified_model import UnifiedPI_TF

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'transfer_results')
os.makedirs(OUT, exist_ok=True)

# Bounds of the 16 parameters (sigmoid maps to [min, max])
PHYS_MIN = [0.01, 0.005, 0.005, 0.001, 0.001, 0.0, 0.25, 0.30, 0.30, 0.50, 0.01, 0.01, 0.01, 0.005, 0.005, 0.0]
PHYS_MAX = [1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 0.80, 2.50, 2.50, 1.50, 5.00, 5.00, 5.00, 2.00, 2.00, 5.0]

# Target node order (4 temperature outputs)
TARGET_COLS = ["active_wind", "stator_tooth", "stator_yoke", "rotor"]
N_TEMP = 4


def newlptn_physics_loss_4node(phys_params, enc_inputs, env_inputs, temp_preds,
                               gmax_in, gmin_in, gmax_tgt, gmin_tgt):
    """Four-node (16-parameter) divide-by-C physical residual. temp_preds=(B,L,4) normalized temperatures."""
    delta_t = base.PHYSICAL_DT

    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = phys_params[..., 0:6].unbind(-1)
    Cw_nn, Ct_nn, Cy_nn, Cr_nn = phys_params[..., 6:10].unbind(-1)
    G_wt_nn, G_ty_nn, G_yc_nn, G_tr_base_nn, G_ra_base_nn, k_gap_amb = phys_params[..., 10:16].unbind(-1)

    Cw, Ct, Cy, Cr = Cw_nn * base.BASE_C, Ct_nn * base.BASE_C, Cy_nn * base.BASE_C, Cr_nn * base.BASE_C
    G_wt, G_ty, G_yc = G_wt_nn * base.BASE_G, G_ty_nn * base.BASE_G, G_yc_nn * base.BASE_G
    G_tr_base, G_ra_base = G_tr_base_nn * base.BASE_G, G_ra_base_nn * base.BASE_G

    def rmm(norm_val, col_name, is_target=False):
        mx = gmax_tgt[col_name] if is_target else gmax_in[col_name]
        mn = gmin_tgt[col_name] if is_target else gmin_in[col_name]
        return (norm_val * 0.5 + 0.5) * (mx - mn) + mn

    i_s = rmm(enc_inputs[..., 2], "is")
    n_abs = torch.abs(rmm(enc_inputs[..., 3], "speed")) + 1e-5
    n_k = n_abs / base.N_RATED
    i_k = i_s / base.I_RATED

    T_cool = rmm(env_inputs[..., 4], "water_outlet")
    T_amb = rmm(env_inputs[..., 5], "ambient")
    T_w = rmm(temp_preds[..., 0], "active_wind", is_target=True)
    T_t = rmm(temp_preds[..., 1], "stator_tooth", is_target=True)
    T_y = rmm(temp_preds[..., 2], "stator_yoke", is_target=True)
    T_r = rmm(temp_preds[..., 3], "rotor", is_target=True)

    # Losses: copper loss (winding), stator iron loss (tooth), rotor loss (rotor)
    P_w = base.P_W_BASE * (i_k ** 2) * (1.0 + base.ALPHA_CU * (T_w - 20.0)) * (1.0 + k_skin * (n_k ** 2))
    P_s = (k_h * n_k * (i_k ** 1.6) + k_c * (n_k ** 2) * (i_k ** 2)) * base.BASE_K
    P_r = (k_r_eddy * (n_k ** 2) * (i_k ** 2) + k_r_wind * (n_k ** 3)) * base.BASE_K
    G_tr_dynamic = G_tr_base * (1.0 + k_gap * (n_k ** 0.8))
    G_ra_dynamic = G_ra_base * (1.0 + k_gap_amb * (n_k ** 0.8))

    dTw = T_w[:, 1:] - T_w[:, :-1]
    dTt = T_t[:, 1:] - T_t[:, :-1]
    dTy = T_y[:, 1:] - T_y[:, :-1]
    dTr = T_r[:, 1:] - T_r[:, :-1]

    P_w_avg = 0.5 * (P_w[:, 1:] + P_w[:, :-1])
    P_s_avg = 0.5 * (P_s[:, 1:] + P_s[:, :-1])
    P_r_avg = 0.5 * (P_r[:, 1:] + P_r[:, :-1])
    T_w_avg = 0.5 * (T_w[:, 1:] + T_w[:, :-1])
    T_t_avg = 0.5 * (T_t[:, 1:] + T_t[:, :-1])
    T_y_avg = 0.5 * (T_y[:, 1:] + T_y[:, :-1])
    T_r_avg = 0.5 * (T_r[:, 1:] + T_r[:, :-1])
    T_cool_avg = 0.5 * (T_cool[:, 1:] + T_cool[:, :-1])
    T_amb_avg = 0.5 * (T_amb[:, 1:] + T_amb[:, :-1])
    G_tr_avg = 0.5 * (G_tr_dynamic[:, 1:] + G_tr_dynamic[:, :-1])
    G_ra_avg = 0.5 * (G_ra_dynamic[:, 1:] + G_ra_dynamic[:, :-1])

    # Four-node divide-by-C residuals (series topology)
    Res_w = dTw - (P_w_avg + G_wt[:, 1:] * (T_t_avg - T_w_avg)) / (Cw[:, 1:] + 1e-7) * delta_t
    Res_t = dTt - (P_s_avg + G_wt[:, 1:] * (T_w_avg - T_t_avg) + G_ty[:, 1:] * (T_y_avg - T_t_avg)
                   + G_tr_avg * (T_r_avg - T_t_avg)) / (Ct[:, 1:] + 1e-7) * delta_t
    Res_y = dTy - (G_ty[:, 1:] * (T_t_avg - T_y_avg) + G_yc[:, 1:] * (T_cool_avg - T_y_avg)) / (Cy[:, 1:] + 1e-7) * delta_t
    Res_r = dTr - (P_r_avg + G_tr_avg * (T_t_avg - T_r_avg) + G_ra_avg * (T_amb_avg - T_r_avg)) / (Cr[:, 1:] + 1e-7) * delta_t

    loss_res = (torch.mean((Res_w / base.NORM_TEMPERATURE) ** 2)
                + torch.mean((Res_t / base.NORM_TEMPERATURE) ** 2)
                + torch.mean((Res_y / base.NORM_TEMPERATURE) ** 2)
                + torch.mean((Res_r / base.NORM_TEMPERATURE) ** 2))

    dp_dt = (phys_params[:, 1:, :] - phys_params[:, :-1, :]) / delta_t
    smooth_1st = torch.mean(torch.abs(dp_dt)) / 16.0
    d2p_dt2 = (phys_params[:, 2:, :] - 2 * phys_params[:, 1:-1, :] + phys_params[:, :-2, :]) / (delta_t ** 2)
    smooth_2nd = torch.mean(torch.abs(d2p_dt2)) / 16.0
    return loss_res, smooth_1st + smooth_2nd


def prepare_data_4node():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(BASE_DIR, "dataset", "measures_v2.csv"))
    df = df.iloc[::base.DOWNSAMPLE_RATE, :].reset_index(drop=True)

    df["is"] = (df["i_d"] ** 2 + df["i_q"] ** 2) ** 0.5
    df["Ud"] = df["u_d"]; df["Uq"] = df["u_q"]
    df["speed"] = df["motor_speed"]; df["water_outlet"] = df["coolant"]
    df["active_wind"] = df["stator_winding"]
    df["stator_tooth"] = df["stator_tooth"]
    df["stator_yoke"] = df["stator_yoke"]
    df["rotor"] = df["pm"]; df["id"] = df["profile_id"]

    rolling_win = max(1, int(base.SMOOTHING_SECONDS / base.PHYSICAL_DT))
    df["is_mean_10s"] = df["is"].rolling(window=rolling_win, min_periods=1).mean()
    df["is_std_10s"] = df["is"].rolling(window=rolling_win, min_periods=1).std().fillna(0)
    df["speed_mean_10s"] = df["speed"].rolling(window=rolling_win, min_periods=1).mean()
    df["speed_std_10s"] = df["speed"].rolling(window=rolling_win, min_periods=1).std().fillna(0)

    # Original-order split 7:1:2
    unique_ids = df["id"].unique()
    num_ids = len(unique_ids)
    num_test = max(1, int(num_ids * 0.2))
    num_val = max(1, int(num_ids * 0.1))
    TEST_PROFILES = list(unique_ids[:num_test])
    VAL_PROFILES = list(unique_ids[num_test:num_test + num_val])
    train_profiles = list(unique_ids[num_test + num_val:])

    enc_cols = ["Ud", "Uq", "is", "speed", "water_outlet", "ambient",
                "is_mean_10s", "is_std_10s", "speed_mean_10s", "speed_std_10s"]
    env_cols = enc_cols
    tgt_cols = TARGET_COLS

    all_input_cols = list(set(enc_cols + env_cols))
    gmin_in = df[all_input_cols].min().to_dict(); gmax_in = df[all_input_cols].max().to_dict()
    gmin_tgt = df[tgt_cols].min().to_dict(); gmax_tgt = df[tgt_cols].max().to_dict()

    df_norm = df.copy()
    for col in all_input_cols:
        r = gmax_in[col] - gmin_in[col]
        df_norm[col] = ((df[col] - gmin_in[col]) / (r if r != 0 else 1e-5) - 0.5) * 2
    for col in tgt_cols:
        r = gmax_tgt[col] - gmin_tgt[col]
        df_norm[col] = ((df[col] - gmin_tgt[col]) / (r if r != 0 else 1e-5) - 0.5) * 2

    CHUNK_LEN = base.CHUNK_LEN
    train_profiles_data = []
    for curr_id in train_profiles:
        df_id = df_norm[df_norm["id"] == curr_id]
        enc_full = torch.tensor(df_id[enc_cols].values, dtype=torch.float32)
        env_full = torch.tensor(df_id[env_cols].values, dtype=torch.float32)
        tgt_full = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32)
        n_chunks = len(df_id) // CHUNK_LEN
        id_chunks = []
        for i in range(n_chunks):
            s, e = i * CHUNK_LEN, (i + 1) * CHUNK_LEN
            id_chunks.append({"enc": enc_full[s:e], "env": env_full[s:e], "tgt": tgt_full[s:e]})
        if id_chunks:
            train_profiles_data.append(id_chunks)

    return (df_norm, train_profiles_data, VAL_PROFILES, TEST_PROFILES,
            enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt)


def main():
    seed = 2026
    epochs = 1200
    base.seed_everything(seed)

    (df_norm, train_profiles_data, VAL_PROFILES, TEST_PROFILES,
     enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt) = prepare_data_4node()

    model = UnifiedPI_TF(n_phys=16, phys_min=PHYS_MIN, phys_max=PHYS_MAX, t_init_dim=N_TEMP).to(base.DEVICE)
    print(f'\nUnified model: n_phys=16, n_temp=4 | shared params={model.n_shared_params()} | specific params={model.n_specific_params()}')

    optimizer = torch.optim.Adam(model.parameters(), lr=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=base.ETA_MIN)
    scaler = torch.cuda.amp.GradScaler()

    DEVICE = base.DEVICE
    ranges = torch.tensor([gmax_tgt[c] - gmin_tgt[c] for c in tgt_cols], dtype=torch.float32, device=DEVICE)
    scales = ranges / 2.0

    hist = {"train": [], "val": [], "data": [], "phy": [], "phys_params": []}
    start = time.time()
    phys_params = None

    for epoch in range(epochs):
        model.train()
        ep_train = ep_data = ep_phy = 0.0
        batch_counter = 0
        current_T_inits = [pc[0]["tgt"][0:1, :].to(DEVICE) for pc in train_profiles_data]
        max_chunks = max(len(pc) for pc in train_profiles_data)

        for c_idx in range(max_chunks):
            b_enc, b_env, b_tgt, b_init, valid = [], [], [], [], []
            for prof_idx, pc in enumerate(train_profiles_data):
                if c_idx < len(pc):
                    b_enc.append(pc[c_idx]["enc"]); b_env.append(pc[c_idx]["env"])
                    b_tgt.append(pc[c_idx]["tgt"]); b_init.append(current_T_inits[prof_idx])
                    valid.append(prof_idx)
            if not b_enc:
                break

            enc = torch.stack(b_enc).to(DEVICE); env = torch.stack(b_env).to(DEVICE)
            tgt = torch.stack(b_tgt).to(DEVICE); tinit = torch.stack(b_init).to(DEVICE)

            with torch.cuda.amp.autocast():
                temp_preds, phys_params = model(enc, env, tinit)
            with torch.no_grad():
                for row, prof_idx in enumerate(valid):
                    current_T_inits[prof_idx] = temp_preds[row, -1:].detach()

            # Data loss: 4-node MSE + smoothness + IC
            err_real = (temp_preds - tgt) * scales
            loss_mse = torch.mean(err_real ** 2)
            loss_ic = torch.mean(((temp_preds[:, 0:1, :] - tinit) * scales) ** 2)
            temp_delta = temp_preds * scales
            dT = (temp_delta[:, 1:, :] - temp_delta[:, :-1, :]) / base.PHYSICAL_DT
            d2T = (temp_delta[:, 2:, :] - 2 * temp_delta[:, 1:-1, :] + temp_delta[:, :-2, :]) / (base.PHYSICAL_DT ** 2)
            loss_smooth = torch.mean(torch.abs(dT)) / 4.0 + torch.mean(torch.abs(d2T)) / 4.0
            loss_data = loss_mse + base.GAMMA_DATA_SMOOTH * loss_smooth + base.DATA_IC * loss_ic

            # Physics loss: four nodes
            loss_res, loss_smooth_phy = newlptn_physics_loss_4node(
                phys_params, enc, env, temp_preds, gmax_in, gmin_in, gmax_tgt, gmin_tgt)
            loss_phy = loss_res + base.BETA_PHY_SMOOTH * loss_smooth_phy
            total = loss_data + loss_phy

            optimizer.zero_grad()
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            ep_train += total.item(); ep_data += loss_data.item(); ep_phy += loss_phy.item()
            batch_counter += 1

        scheduler.step()
        hist["train"].append(ep_train / max(1, batch_counter))
        hist["data"].append(ep_data / max(1, batch_counter))
        hist["phy"].append(ep_phy / max(1, batch_counter))
        if phys_params is not None:
            hist["phys_params"].append(phys_params.mean(dim=(0, 1)).detach().cpu().numpy())

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:4d}/{epochs} | total {hist['train'][-1]:.4f} "
                  f"(data {hist['data'][-1]:.4f}, phy {hist['phy'][-1]:.4f}) | {time.time()-start:.0f}s")

    # Evaluation
    print("\n" + "=" * 60)
    print("PMSM four-node unified model test evaluation (Original split)")
    print("=" * 60)
    model.eval()
    all_err = []
    with torch.no_grad():
        for curr_id in TEST_PROFILES:
            df_id = df_norm[df_norm["id"] == curr_id]
            if len(df_id) < base.CHUNK_LEN:
                continue
            enc_full = torch.tensor(df_id[enc_cols].values, dtype=torch.float32).to(DEVICE)
            env_full = torch.tensor(df_id[env_cols].values, dtype=torch.float32).to(DEVICE)
            tgt_full = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32).to(DEVICE)
            total_steps = len(df_id)
            pred = torch.zeros_like(tgt_full)
            pred[0] = tgt_full[0]
            for t in range(total_steps):
                if t < base.CHUNK_LEN:
                    s, e, init_idx = 0, t + 1, 0
                else:
                    s = t - base.CHUNK_LEN + 1
                    e = t + 1
                    init_idx = s - 1
                T_init = pred[init_idx:init_idx + 1].unsqueeze(0)
                out, _ = model(enc_full[s:e].unsqueeze(0), env_full[s:e].unsqueeze(0), T_init)
                if t > 0:
                    pred[t] = out[0, -1]
            err = (pred - tgt_full).cpu().numpy() * scales.cpu().numpy()
            all_err.append(err)
    err = np.concatenate(all_err, axis=0)
    names = ["Winding", "Tooth", "Yoke", "Rotor"]
    for j, n in enumerate(names):
        e = err[:, j]
        mae = np.mean(np.abs(e)); rmse = np.sqrt(np.mean(e ** 2))
        print(f"[{n:8s}] MAE={mae:.3f} C | RMSE={rmse:.3f} C")
    e_all = err.ravel()
    mae_all = np.mean(np.abs(e_all)); rmse_all = np.sqrt(np.mean(e_all ** 2))
    print(f"[Global ] MAE={mae_all:.3f} C | RMSE={rmse_all:.3f} C")

    # Save
    ckpt = {
        "seed": seed, "epochs": epochs, "n_phys": 16, "n_temp": N_TEMP,
        "model_state": model.state_dict(), "shared_state": model.shared_state_dict(),
        "phys_min": PHYS_MIN, "phys_max": PHYS_MAX, "tgt_cols": tgt_cols,
        "global_mae": mae_all,
    }
    path = os.path.join(OUT, "pmsm_unified_4node.pt")
    torch.save(ckpt, path)
    print(f"\nCheckpoint saved: {path}")


if __name__ == "__main__":
    main()
