import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import math
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import warnings
import random

# =========================================================================
# Fix: Windows GBK terminals cannot output emoji, causing UnicodeEncodeError crashes
# Force stdout/stderr stream encoding to UTF-8 (use '?' instead of throwing when unencodable)
# =========================================================================
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# =========================================================================
# Global ultra-HD plotting, font, font-size, and tick control panel (customized for academic papers)
# =========================================================================
plt.rcParams['figure.dpi'] = 100  # Increase clarity of preview popup windows
plt.rcParams['savefig.dpi'] = 600  # Increase pixel density of saved images

# [1. Force global font to Times New Roman]
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.family'] = 'serif'

# [2. Global font-size and tick adjustment area (all chart font sizes can be modified uniformly here)]
TITLE_FONT_SIZE = 14  # Chart main title font size
LABEL_FONT_SIZE = 14  # X/Y axis label font size
TICK_FONT_SIZE = 14  # Axis tick number font size
LEGEND_FONT_SIZE = 14  # Legend font size

plt.rcParams['axes.titlesize'] = TITLE_FONT_SIZE
plt.rcParams['axes.labelsize'] = LABEL_FONT_SIZE
plt.rcParams['xtick.labelsize'] = TICK_FONT_SIZE
plt.rcParams['ytick.labelsize'] = TICK_FONT_SIZE
plt.rcParams['legend.fontsize'] = LEGEND_FONT_SIZE

# Automatically create a folder to store ultra-HD SVG images (located in the script directory to avoid relative path ambiguity)
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_repair')
RAW_DATA_DIR = os.path.join(RESULTS_DIR, 'raw_data_repair')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(RAW_DATA_DIR, exist_ok=True)


# New: global random seed fixing function (eliminate all randomness)
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"🔒 Global random seed has been firmly locked to: {seed} (ensuring absolute experimental reproducibility)")


warnings.filterwarnings("ignore")

# =========================================================================
# 0. Control Panel: Global Hyperparameter Configuration (Hyperparameter Configurations)
# =========================================================================

# ---------------- [Compute Device Configuration] ----------------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'🚗 Current compute device in use: {DEVICE}')

# ---------------- [Data & Time Scale Configuration (Core one-click modification area)] ----------------
# [Downsampling rate] Raw data is 2 Hz (i.e., 0.5 s/step). Setting to 10 means downsampling by 10x.
DOWNSAMPLE_RATE = 10

# [Physical time step (auto-derived)] Real time interval (Δt) used for differentiation and integration in the physics equations.
# 0.5 s * 10 = 5.0 s. The network knows that 5 seconds elapse between every two points.
PHYSICAL_DT = 0.5 * DOWNSAMPLE_RATE

# [Physical memory horizon] How far back do we want the Transformer to look each time? (recommended 1000~2000 s)
# Set as absolute time, not steps. This way, regardless of downsampling, the physical horizon span stays consistent!
MEMORY_WINDOW_SECONDS = 800

# [Dynamic chunk length (auto-derived)] Number of steps needed to satisfy the above memory horizon.
# E.g., horizon 2000 s / step 5 s = CHUNK_LEN automatically becomes 400 steps.
CHUNK_LEN = int(MEMORY_WINDOW_SECONDS / PHYSICAL_DT)

# [Feature smoothing window length] Over how many seconds in the past to average/variance current/speed (recommended 10 s)
SMOOTHING_SECONDS = 10
# ---------------------------------------------------------------------

# ---------------- [Network Architecture Hyperparameters] ----------------
# [Model brain capacity] Dimension of Transformer internal feature mapping. 64 is a lightweight and accurate value, preventing the model from being too large and overfitting on small datasets.
HIDDEN_DIM = 64
# [Physics head neurons] Determines complexity of physics inversion network. Keep small (32) to prevent the network from arbitrarily fabricating violently oscillating physical parameters.
PHYS_HEAD_DIM = 13
# [Temperature head neurons] Determines complexity of temperature inference regression network.
TEMP_HEAD_DIM = 32
# [Multi-head attention] Allows model to attend to different features simultaneously (e.g., head 1 watches current peaks, head 2 watches long-term speed).
N_HEADS = 2
# [Network depth] Number of encoder/decoder layers. Set to 1 to keep the model extremely lightweight, as we rely heavily on LPTN physics equations and need no very deep black-box network.
NUM_LAYERS = 1
# [Dropout rate] Extremely small 0.5% dropout. Since physical time-series data is continuous, too much dropout would break temporal continuity.
DROPOUT = 0.005
# Hidden layer expansion dimension
EN_EXPAND_DIM = 128  # m default 2048
DE_EXPAND_DIM = 128

# ---------------- [Training Hyperparameters] ----------------
# [Evolution lifetime] Total number of training epochs
EPOCHS = 1200
# Number of epochs trained without considering the physics model
EPOCHS_NO_PHY = 0
# [Initial step size] Initial learning rate of Adam optimizer; 3e-4 is the most classic "safe starting point" for Transformer training.
LEARNING_RATE = 3e-4
# [Weight decay] L2 regularization penalty. Like an invisible spring pulling on network weights, preventing them from becoming huge to force-fit an outlier.
WEIGHT_DECAY = 1e-4
# [Floor step size] Minimum learning rate of cosine annealing scheduler. In the last dozens of epochs, fine-tune at a millionth step size for "nano-scale" precision polishing of physical constants.
ETA_MIN = 1e-6

# ---------------- [Loss Component Weight Configuration] ----------------
# [Physics smoothness penalty] Weight limiting violent temporal jumps in model-output physical parameters. (Suspended and set to 0 for now due to constant-mean strategy)
BETA_PHY_SMOOTH = 0
# [Temperature smoothness penalty] Extremely important! Penalizes first and second derivatives of predicted temperature. Forces network output "thermodynamically smooth" temperature curves, preventing gradient explosion from differentiation.
GAMMA_DATA_SMOOTH = 0.01
# Initial condition term penalty
DATA_IC = 0.01

# ---------------- [Generalization Test Configuration (Reviewer Response Edition)] ----------------
SPLIT_VAL_RATIO = 0.1     # Validation set ratio (stratified interleaved holdout by full profile from remaining pool)
SPLIT_TEST_RATIO = 0.2    # Base holdout pool ratio (from remaining pool, for complete unseen conditions + unseen speed-torque)
TEMP_HOLDOUT_FRAC = 0.15  # High-temperature holdout ratio: after sorting by temp_max, hold out the top 15% profiles entirely as "unseen temperature range" test
N_SPEED_BINS = 10         # Unseen speed-torque criterion: speed grid bin count
N_TORQUE_BINS = 10        # Unseen speed-torque criterion: torque grid bin count

# =========================================================================
# [Core Engine]: Updated physical baseline for Paderborn dataset 52kW motor (per-unit system)
# =========================================================================
# [Updated based on uploaded parameters table]
I_RATED = 283.0  # [Nameplate] Maximum current rating (A)
N_RATED = 6000.0  # [Setting] Common maximum speed magnitude in Paderborn dataset (RPM), used as per-unit denominator baseline
T_RATED = 250.0  # [Nameplate] Maximum torque rating (N.m)
P_RATED = 52000.0  # [Nameplate] Maximum power rating 52 kW
RS_20 = 13e-3  # [Nameplate] Stator resistance 13 mΩ = 0.013 Ω
ALPHA_CU = 0.00393  # [Absolute physical constant] Copper resistance temperature coefficient (1/℃)

# [Precomputed] Base DC copper loss at rated current (avoid repeated computation in loop, saving compute)
P_W_BASE = 3.0 * (I_RATED ** 2) * RS_20  # ≈ 3123 W

# [Heat capacity scaling baseline] Force real heat capacities on the order of tens of thousands J/K down near 1.0, catering to neural networks' mathematical preference for the 0~1 range.
BASE_C = 10000.0
# [Thermal conductance scaling baseline] Force real thermal conductances on the order of tens of W/K down near 1.0.
BASE_G = 30.0
# [Heat generation scaling baseline] Tied to motor maximum power! All heat-generation coefficients k output by the network instantly have physical meaning of "percentage of total motor power".
BASE_K = P_RATED
# Temperature baseline
NORM_TEMPERATURE = 1


# =========================================================================
# Operating condition statistics: summarize speed/torque/temperature features by full experiment profile
# Usage: (1) explicitly list the set each profile belongs to; (2) support criteria for three generalization tests
# =========================================================================
def compute_profile_summary(df, id_col='id', speed_col='motor_speed', torque_col='torque', temp_col='active_wind'):
    if torque_col not in df.columns:
        df = df.copy()
        df[torque_col] = 0.0
    rows = []
    for pid, g in df.groupby(id_col):
        rows.append({
            'profile_id': pid,
            'n_samples': int(len(g)),
            'speed_mean': float(g[speed_col].mean()),
            'speed_max': float(g[speed_col].max()),
            'torque_mean': float(g[torque_col].mean()),
            'torque_max': float(g[torque_col].max()),
            'temp_mean': float(g[temp_col].mean()),
            'temp_max': float(g[temp_col].max()),
            'temp_min': float(g[temp_col].min()),
            'temp_range': float(g[temp_col].max() - g[temp_col].min()),
        })
    return pd.DataFrame(rows)


# =========================================================================
# 1. Main Console: Main Execution Flow (Main Execution)
# =========================================================================
def main():
    seed_everything(seed=2026)

    # 1. Read Paderborn dataset
    print("📂 Reading Paderborn measures_v2 dataset...")
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(BASE_DIR, "dataset", "measures_v2.csv")
    df = pd.read_csv(file_path)

    # 2. Perform downsampling (by DOWNSAMPLE_RATE multiple).
    df = df.iloc[::DOWNSAMPLE_RATE, :].reset_index(drop=True)

    # 3. Column mapping and feature engineering
    df["is"] = (df["i_d"] ** 2 + df["i_q"] ** 2) ** 0.5
    df["Ud"] = df["u_d"]
    df["Uq"] = df["u_q"]
    df['speed'] = df['motor_speed']
    df['water_outlet'] = df['coolant']
    df['active_wind'] = df['stator_winding']
    df['stator'] = (df['stator_tooth'] + df['stator_yoke']) / 2.0  # Average of stator tooth and stator yoke
    df['rotor'] = df['pm']
    df['id'] = df['profile_id']

    # 4. Dynamically compute smoothed features (eliminate hardcoded window=2)
    rolling_win = max(1, int(SMOOTHING_SECONDS / PHYSICAL_DT))
    df['is_mean_10s'] = df['is'].rolling(window=rolling_win, min_periods=1).mean()
    df['is_std_10s'] = df['is'].rolling(window=rolling_win, min_periods=1).std().fillna(0)
    df['speed_mean_10s'] = df['speed'].rolling(window=rolling_win, min_periods=1).mean()
    df['speed_std_10s'] = df['speed'].rolling(window=rolling_win, min_periods=1).std().fillna(0)

    # 4. Split data by full experiment profile -- reviewer response edition
    #    (1) First split by profile, then construct windows inside each (chunking/sliding), see packing logic below
    #    (2) Use "extreme holdout" design: first hold out highest-temperature profiles entirely as "unseen temperature range" test,
    #        then stratified interleaved split (train/val/base_test) on remaining pool by temperature, ensuring training set max temperature
    #        is strictly lower than the held-out high-temperature subset, forming a true "extrapolation" generalization test.
    summary = compute_profile_summary(df)

    summ = summary.set_index('profile_id')
    summary_sorted = summary.sort_values('temp_max', kind='stable').reset_index(drop=True)
    n_all = len(summary_sorted)

    # (b) Unseen temperature range: after sorting by temp_max, hold out the top TEMP_HOLDOUT_FRAC proportion of profiles entirely
    n_temp = int(round(TEMP_HOLDOUT_FRAC * n_all))
    test_temperature = summary_sorted.tail(n_temp)['profile_id'].tolist()

    # Remaining pool: then stratified interleaved split by temperature into train / val / base_test
    pool = summary_sorted.head(n_all - n_temp).reset_index(drop=True)
    train_profiles, VAL_PROFILES, base_test = [], [], []
    for i in range(len(pool)):
        pid = pool.loc[i, 'profile_id']
        r = i % 10
        if r == 0:
            VAL_PROFILES.append(pid)          # ~10% validation
        elif r in (1, 2):
            base_test.append(pid)             # ~20% base holdout (complete unseen conditions)
        else:
            train_profiles.append(pid)        # ~70% training

    # (a) Unseen speed-torque combinations: profiles in base holdout pool falling into 2D grid cells not covered by training set
    speed_edges = np.linspace(summary['speed_mean'].min(), summary['speed_mean'].max(), N_SPEED_BINS + 1)
    torque_edges = np.linspace(summary['torque_mean'].min(), summary['torque_mean'].max(), N_TORQUE_BINS + 1)

    def _cell(pid):
        s = int(np.digitize(summ.loc[pid, 'speed_mean'], speed_edges[1:-1]))
        t = int(np.digitize(summ.loc[pid, 'torque_mean'], torque_edges[1:-1]))
        return (s, t)

    train_cells = {_cell(pid) for pid in train_profiles}
    test_speedtorque = [pid for pid in base_test if _cell(pid) not in train_cells]

    # (c) Complete unseen experiment conditions: base holdout pool + high-temperature holdout subset
    test_complete = list(base_test) + list(test_temperature)
    TEST_PROFILES = list(test_complete)

    # ---- (3) Output the set each profile belongs to + condition statistics + generalization flags ----
    def _split_of(pid):
        if pid in train_profiles:
            return 'train'
        if pid in VAL_PROFILES:
            return 'val'
        return 'test'
    assign_df = summary.copy()
    assign_df['split'] = assign_df['profile_id'].map(_split_of)
    assign_df['test_speedtorque'] = assign_df['profile_id'].isin(test_speedtorque)
    assign_df['test_temperature'] = assign_df['profile_id'].isin(test_temperature)
    assign_df.to_csv(os.path.join(RAW_DATA_DIR, 'Profile_Split_Assignment.csv'), index=False)

    print("\n" + "=" * 80)
    print(" Profile Split Assignment List -- Reviewer Response")
    print("=" * 80)
    print(f" TRAIN    ({len(train_profiles)}): {sorted(train_profiles)}")
    print(f" VALID    ({len(VAL_PROFILES)}): {sorted(VAL_PROFILES)}")
    print(f" TEST     ({len(TEST_PROFILES)}): {sorted(TEST_PROFILES)}")
    print(f"   |- Unseen speed-torque combinations ({len(test_speedtorque)}): {sorted(test_speedtorque)}")
    print(f"   |- Unseen temperature range        ({len(test_temperature)}): {sorted(test_temperature)}")
    print(f"   |- Complete unseen conditions      ({len(test_complete)}): {sorted(test_complete)}")
    print(f" Training set temp_max upper bound: {summ.loc[train_profiles, 'temp_max'].max():.1f} ℃ "
          f"(high-temperature holdout lower bound: {summ.loc[test_temperature, 'temp_max'].min():.1f} ℃)")
    print("=" * 80 + "\n")

    enc_inputs_cols = ["Ud", "Uq", "is", "speed", "water_outlet", "ambient",
                       "is_mean_10s", "is_std_10s", "speed_mean_10s", "speed_std_10s"]
    env_inputs_cols = enc_inputs_cols
    target_cols = ["active_wind", "stator", "rotor"]

    all_input_cols = list(set(enc_inputs_cols + env_inputs_cols))
    global_min_inputs = df[all_input_cols].min().to_dict()
    global_max_inputs = df[all_input_cols].max().to_dict()
    global_min_target = df[target_cols].min().to_dict()
    global_max_target = df[target_cols].max().to_dict()

    df_norm = df.copy()
    for col in all_input_cols:
        range_val = global_max_inputs[col] - global_min_inputs[col]
        df_norm[col] = ((df[col] - global_min_inputs[col]) / (range_val if range_val != 0 else 1e-5) - 0.5) * 2
    for col in target_cols:
        range_val = global_max_target[col] - global_min_target[col]
        df_norm[col] = ((df[col] - global_min_target[col]) / (range_val if range_val != 0 else 1e-5) - 0.5) * 2

    # Pack training data
    train_profiles_data = []
    for curr_id in train_profiles:
        df_id = df_norm[df_norm['id'] == curr_id]
        enc_full = torch.tensor(df_id[enc_inputs_cols].values, dtype=torch.float32).to(DEVICE)
        env_full = torch.tensor(df_id[env_inputs_cols].values, dtype=torch.float32).to(DEVICE)
        tgt_full = torch.tensor(df_id[target_cols].values, dtype=torch.float32).to(DEVICE)

        n_chunks = len(df_id) // CHUNK_LEN
        id_chunks = []
        for i in range(n_chunks):
            start_idx = i * CHUNK_LEN
            end_idx = start_idx + CHUNK_LEN
            id_chunks.append({
                'enc': enc_full[start_idx:end_idx],
                'env': env_full[start_idx:end_idx],
                'tgt': tgt_full[start_idx:end_idx]
            })
        if id_chunks:
            train_profiles_data.append(id_chunks)
    # ==========================================================
    # Print precise data statistics report (distinguishing raw volume vs actually used volume)
    # ==========================================================
    # 1. Training set statistics
    train_raw_rows = len(df_norm[df_norm['id'].isin(train_profiles)])
    # Training stage forces chunking; tail data that cannot form a full chunk is discarded
    train_effective_rows = sum(
        [(len(df_norm[df_norm['id'] == pid]) // CHUNK_LEN) * CHUNK_LEN for pid in train_profiles])
    train_total_chunks = train_effective_rows // CHUNK_LEN

    # 2. Validation set statistics
    val_raw_rows = len(df_norm[df_norm['id'].isin(VAL_PROFILES)])
    # Validation stage (inside training loop) also uses forced chunk evaluation
    val_effective_rows = sum([(len(df_norm[df_norm['id'] == pid]) // CHUNK_LEN) * CHUNK_LEN for pid in VAL_PROFILES])

    # 3. Test set statistics
    test_raw_rows = len(df_norm[df_norm['id'].isin(TEST_PROFILES)])
    # Test stage (calls evaluate_and_plot_relay streaming evaluation): as long as total length >= CHUNK_LEN, all steps are retained for incremental/sliding evaluation
    test_effective_rows = sum([len(df_norm[df_norm['id'] == pid]) for pid in TEST_PROFILES if
                               len(df_norm[df_norm['id'] == pid]) >= CHUNK_LEN])

    print("\n" + "═" * 70)
    print(" 📊 Dataset Size and [Actually Used in Computation] Statistics Report (Paderborn LEA)")
    print("═" * 70)
    print(f"🚀 [Training Set Train] (contains {len(train_profiles)} Profiles)")
    print(f"   - Total data after downsampling: {train_raw_rows} steps")
    print(
        f"   - 🎯 Actually used in training:  {train_effective_rows} steps ({train_raw_rows - train_effective_rows} tail remainder steps discarded due to chunking)")
    print(f"   - Final effective chunk count:  {train_total_chunks} chunks (CHUNK_LEN = {CHUNK_LEN} per chunk)")

    print(f"\n🛡️ [Validation Set] (contains {len(VAL_PROFILES)} Profiles)")
    print(f"   - Total data after downsampling: {val_raw_rows} steps")
    print(f"   - 🎯 Actually used in validation:  {val_effective_rows} steps (chunked evaluation during training)")

    print(f"\n🔬 [Test Set Test] (contains {len(TEST_PROFILES)} Profiles)")
    print(f"   - Total data after downsampling: {test_raw_rows} steps")
    print(f"   - 🎯 Actually stream-evaluated:  {test_effective_rows} steps (causal incremental window, full sequence retained)")
    print("═" * 70 + "\n")

    model = Stateful_Transformer_PGLT(enc_in_dim=13, env_in_dim=10, hidden_dim=HIDDEN_DIM, output_dim=3,
                                      phys_head_dim=PHYS_HEAD_DIM, temp_head_dim=TEMP_HEAD_DIM).to(DEVICE)

    # =========================================================
    # Ultra-minimal single-track optimizer configuration (completely abandon adversarial and multi-gradient)
    # =========================================================
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=ETA_MIN)
    scaler = torch.cuda.amp.GradScaler()

    hist_train_loss, hist_val_loss = [], []
    hist_data_loss, hist_phy_loss, hist_phys_params = [], [], []

    print(f"\n============= 🚀 Launch Global Dynamic Weight Averaging (Global DWA) PINN =============")
    start_time = time.time()

    for epoch in range(EPOCHS):
        epoch_start_time = time.time()

        model.train()
        ep_train_loss, ep_data_loss, ep_phy_loss = 0, 0, 0
        batch_counter = 0

        current_T_inits = [prof_chunks[0]['tgt'][0:1, :] for prof_chunks in train_profiles_data]
        max_chunks_steps = max([len(prof_chunks) for prof_chunks in train_profiles_data])

        for c_idx in range(max_chunks_steps):
            batch_enc, batch_env, batch_tgt, batch_T_init, valid_prof_indices = [], [], [], [], []

            for prof_idx, prof_chunks in enumerate(train_profiles_data):
                if c_idx < len(prof_chunks):
                    batch_enc.append(prof_chunks[c_idx]['enc'])
                    batch_env.append(prof_chunks[c_idx]['env'])
                    batch_tgt.append(prof_chunks[c_idx]['tgt'])
                    batch_T_init.append(current_T_inits[prof_idx])
                    valid_prof_indices.append(prof_idx)

            if len(batch_enc) == 0: break

            enc_inputs = torch.stack(batch_enc)
            env_inputs = torch.stack(batch_env)
            targets = torch.stack(batch_tgt)
            T_init = torch.stack(batch_T_init)

            with torch.cuda.amp.autocast():
                temp_preds, phys_params = model(enc_inputs, env_inputs, T_init)

                with torch.no_grad():
                    for idx_in_batch, prof_idx in enumerate(valid_prof_indices):
                        current_T_inits[prof_idx] = temp_preds[idx_in_batch, -1:, :].detach()

                # =========================================================
                # 1. Build global denormalization scale tensors (Scale Tensor)
                # =========================================================
                range_w = global_max_target["active_wind"] - global_min_target["active_wind"]
                range_s = global_max_target["stator"] - global_min_target["stator"]
                range_r = global_max_target["rotor"] - global_min_target["rotor"]
                scales = torch.tensor([range_w, range_s, range_r], dtype=torch.float32, device=DEVICE) / 2.0

                # =========================================================
                # 2. Data Loss computation (MSE + smoothness + IC) -> real °C dimensions
                # =========================================================
                err_real = (temp_preds - targets) * scales
                mse_w = torch.mean(err_real[..., 0] ** 2)
                mse_s = torch.mean(err_real[..., 1] ** 2)
                mse_r = torch.mean(err_real[..., 2] ** 2)

                log_var_w, log_var_s, log_var_r = model.log_vars[0], model.log_vars[1], model.log_vars[2]
                loss_w_adaptive = mse_w * torch.exp(-log_var_w) + log_var_w
                loss_s_adaptive = mse_s * torch.exp(-log_var_s) + log_var_s
                loss_r_adaptive = mse_r * torch.exp(-log_var_r) + log_var_r
                loss_data_mse = loss_w_adaptive + loss_s_adaptive + loss_r_adaptive

                max_err_w = torch.max(torch.abs(err_real[..., 0]))

                err_ic_real = (temp_preds[:, 0:1, :] - T_init) * scales
                loss_ic = torch.mean(err_ic_real ** 2)

                temp_preds_real_delta = temp_preds * scales
                delta_t = PHYSICAL_DT
                dT_pred_dt_real = (temp_preds_real_delta[:, 1:, :] - temp_preds_real_delta[:, :-1, :]) / delta_t
                loss_data_smooth_1st = torch.mean(torch.abs(dT_pred_dt_real)) / 3.0
                d2T_pred_dt2_real = (temp_preds_real_delta[:, 2:, :] - 2 * temp_preds_real_delta[:, 1:-1, :] +
                                     temp_preds_real_delta[:, :-2, :]) / (delta_t ** 2)
                loss_data_smooth_2nd = torch.mean(torch.abs(d2T_pred_dt2_real)) / 3.0

                loss_data_final = loss_data_mse + 0 * max_err_w + GAMMA_DATA_SMOOTH * (
                        loss_data_smooth_1st + loss_data_smooth_2nd) + DATA_IC * loss_ic

                # =========================================================
                # 3. Physics Loss computation (restored to pure global residual mean)
                # =========================================================
                raw_loss_res, raw_loss_phy_smooth = physics_loss_function(
                    phys_params, enc_inputs, env_inputs, temp_preds,
                    global_max_inputs, global_min_inputs, global_max_target, global_min_target
                )
                loss_phy_total_raw = raw_loss_res + BETA_PHY_SMOOTH * raw_loss_phy_smooth

                # =========================================================
                # 4. Unified Bayesian uncertainty weighting (completely replaces Global DWA)
                # =========================================================
                if epoch < EPOCHS_NO_PHY:
                    # Warmup period: physics head not yet involved, only data counts
                    loss_total = loss_data_final
                else:
                    # Extract learnable variance parameter s_phy for physics term
                    log_var_phy = model.log_vars[3]

                    # Apply Kendall's uncertainty formula to physics residual: L * e^(-s) + s
                    loss_phy_adaptive = loss_phy_total_raw * torch.exp(-log_var_phy) + log_var_phy

                    # Ultimate simplicity: directly add adaptive data loss and adaptive physics loss!
                    # The network automatically performs multi-objective game between data and physics during backpropagation
                    loss_total = loss_data_final + loss_phy_adaptive

            # =========================================================
            # Minimal backpropagation (peak speed)
            # =========================================================
            optimizer.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            ep_train_loss += loss_total.item()
            ep_data_loss += loss_data_final.item()
            ep_phy_loss += (loss_phy_total_raw.item() if epoch >= EPOCHS_NO_PHY else 0)
            batch_counter += 1

        scheduler.step()

        # Core modification 1 continued: compute per-epoch elapsed time
        epoch_time_elapsed = time.time() - epoch_start_time

        hist_train_loss.append(ep_train_loss / max(1, batch_counter))
        hist_data_loss.append(ep_data_loss / max(1, batch_counter))
        hist_phy_loss.append(ep_phy_loss / max(1, batch_counter))

        with torch.no_grad():
            current_phys_mean = phys_params.mean(dim=(0, 1)).cpu().numpy()
            hist_phys_params.append(current_phys_mean)

        # --- Validation set ---
        model.eval()
        ep_val_loss = 0
        val_chunk_count = 0
        with torch.no_grad():
            for curr_id in VAL_PROFILES:
                df_id = df_norm[df_norm['id'] == curr_id]
                enc_full = torch.tensor(df_id[enc_inputs_cols].values, dtype=torch.float32).to(DEVICE)
                env_full = torch.tensor(df_id[env_inputs_cols].values, dtype=torch.float32).to(DEVICE)
                tgt_full = torch.tensor(df_id[target_cols].values, dtype=torch.float32).to(DEVICE)

                n_chunks = len(df_id) // CHUNK_LEN
                if n_chunks == 0: continue
                last_pred_T = None

                for i in range(n_chunks):
                    start_idx = i * CHUNK_LEN
                    end_idx = start_idx + CHUNK_LEN
                    enc_chunk = enc_full[start_idx:end_idx].unsqueeze(0)
                    env_chunk = env_full[start_idx:end_idx].unsqueeze(0)
                    tgt_chunk = tgt_full[start_idx:end_idx].unsqueeze(0)

                    if i == 0:
                        T_init = tgt_chunk[:, 0:1, :]
                    else:
                        T_init = last_pred_T

                    v_preds, _ = model(enc_chunk, env_chunk, T_init)
                    last_pred_T = v_preds[:, -1:, :].detach()
                    v_loss = nn.MSELoss()(v_preds, tgt_chunk)
                    ep_val_loss += v_loss.item()
                    val_chunk_count += 1

        avg_val_loss = ep_val_loss / max(1, val_chunk_count)
        hist_val_loss.append(avg_val_loss)

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                current_phys_mean = phys_params.mean(dim=(0, 1))
                kh_percent = current_phys_mean[1].item() * 100.0
                # Extract the 4 effective weights e^(-s) automatically learned by the network
                weights = torch.exp(-model.log_vars).cpu().numpy()
                w_w, w_s, w_r, w_phy = weights[0], weights[1], weights[2], weights[3]

            print(
                f"Epoch {epoch + 1:03d} | Total Loss: {hist_train_loss[-1]:.4f} (Data: {hist_data_loss[-1]:.4f}, Phy: {hist_phy_loss[-1]:.4f}) | Val MSE: {avg_val_loss:.4f} | Hysteresis: {kh_percent:.2f}% | Time: {epoch_time_elapsed:.1f}s")
            print(
                f"Epoch {epoch + 1:03d} | ⚖️ AI auto-game weights -> [Data terms] Winding:{w_w:.3f}, Stator:{w_s:.3f}, Rotor:{w_r:.3f} || [Physics term] LPTN residual:{w_phy:.3f}")

    # =========================================================
    # Training finished; compute and print total global elapsed time
    # =========================================================
    end_time = time.time()
    total_training_time = end_time - start_time

    # Format time as hours:minutes:seconds
    hours = int(total_training_time // 3600)
    minutes = int((total_training_time % 3600) // 60)
    seconds = total_training_time % 60

    print("\n" + "🏁" * 25)
    print(f"🎉 Full training pipeline completed successfully!")
    print(f"⏱️ Total elapsed time: {hours} hours {minutes} minutes {seconds:.2f} seconds")
    print("🏁" * 25 + "\n")

    # =========================================================
    # New: export core training curves to CSV files
    # =========================================================
    print("\n========== 💾 Exporting training loss and physical parameter convergence data to CSV ==========")
    loss_df = pd.DataFrame({
            'Epoch': range(1, EPOCHS + 1),
            'Train_Total_Loss': hist_train_loss,
            'Validation_MSE': hist_val_loss,
            'Data_Loss': hist_data_loss,
            'Physics_Loss': hist_phy_loss
        })
    loss_df.to_csv(os.path.join(RAW_DATA_DIR, '1_Loss_Curves_Data.csv'), index=False)

    phys_array = np.array(hist_phys_params)
    phys_df = pd.DataFrame({
            'Epoch': range(1, len(phys_array) + 1),
            'k_skin': phys_array[:, 0],
            'k_h': phys_array[:, 1],
            'k_c': phys_array[:, 2],
            'k_r_eddy': phys_array[:, 3],
            'k_r_wind': phys_array[:, 4],
            'k_gap': phys_array[:, 5],
            'Cw_JK': phys_array[:, 6] * BASE_C,
            'Cs_JK': phys_array[:, 7] * BASE_C,
            'Cr_JK': phys_array[:, 8] * BASE_C,
            'Gsw_WK': phys_array[:, 9] * BASE_G,
            'Gcs_WK': phys_array[:, 10] * BASE_G,
            'Gsr_base_WK': phys_array[:, 11] * BASE_G,
            'Gram_WK': phys_array[:, 12] * BASE_G
        })
    phys_df.to_csv(os.path.join(RAW_DATA_DIR, '2_Physics_Params_Data.csv'), index=False)

    # === Training finished, plotting and evaluation ===
    plot_loss_curves(hist_train_loss, hist_val_loss, hist_data_loss, hist_phy_loss)
    plot_physics_params_convergence(hist_phys_params)

    # New: extract the network's "full-lifecycle physical genes" at final state
    final_learned_phys = hist_phys_params[-1]

    # Restore real physical dimensions
    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = final_learned_phys[0:6]
    Cw, Cs, Cr = final_learned_phys[6:9] * BASE_C
    Gsw, Gcs, Gsr_base, Gram = final_learned_phys[9:13] * BASE_G

    print("\n" + "═" * 90)
    print(" Physics white-box purification: full analysis report of finally identified physical parameters")
    print("═" * 90)

    print(" ⚡ [Nonlinear Heat Generation and Fluid Dynamic Coefficients (dimensionless/ratios)]")
    print("-" * 90)
    print(f" [0] k_skin   = {k_skin:8.4f}  | Physical meaning: winding skin/proximity effect coefficient (penalty multiplier for AC copper loss increasing with high-frequency speed)")
    print(f" [1] k_h      = {k_h:8.4f}  | Physical meaning: stator hysteresis loss coefficient (proportion of rated power, proportional to speed^1 and current^1.6)")
    print(f" [2] k_c      = {k_c:8.4f}  | Physical meaning: stator eddy current loss coefficient (proportion of rated power, proportional to speed^2 and current^2)")
    print(f" [3] k_r_eddy = {k_r_eddy:8.4f}  | Physical meaning: rotor eddy current loss coefficient (heat generation ratio caused by high-frequency magnetic field penetrating rotor magnets)")
    print(f" [4] k_r_wind = {k_r_wind:8.4f}  | Physical meaning: rotor windage loss coefficient (heat generation ratio from overcoming air-gap air resistance at high speed)")
    print(f" [5] k_gap    = {k_gap:8.4f}  | Physical meaning: air-gap fluid dynamic coefficient (multiplier for enhanced heat dissipation as rotor rotation drives air-gap airflow)")

    print("\n Node Equivalent Thermal Capacitance -> determines thermal lag inertia of temperature rise/fall")
    print("-" * 90)
    print(f" [6] Cw       = {Cw:8.1f} J/K | Physical meaning: thermal inertia of stator winding (pure copper wire)")
    print(f" [7] Cs       = {Cs:8.1f} J/K | Physical meaning: thermal inertia of stator core (silicon steel laminations + housing) (usually largest mass, highest value)")
    print(f" [8] Cr       = {Cr:8.1f} J/K | Physical meaning: thermal inertia of rotor assembly (core + permanent magnets + shaft)")

    print("\n 🌉 [Branch Conduction/Convection Thermal Conductance] -> determines steady-state temperature difference and heat transfer speed")
    print("-" * 90)
    print(f" [9] Gsw      = {Gsw:8.1f} W/K | Physical meaning: conduction thermal conductance from winding -> stator core (reflects thermal conductivity of slot insulation paper and potting compound)")
    print(
        f" [10] Gcs     = {Gcs:8.1f} W/K | Physical meaning: convection thermal conductance from stator core -> coolant (reflects heat dissipation capability of water jacket design and coolant flow rate)")
    print(f" [11] Gsr_base= {Gsr_base:8.1f} W/K | Physical meaning: air-gap base thermal conductance from stator -> rotor (static air conduction capability at zero speed)")
    print(
        f" [12] Gram    = {Gram:8.1f} W/K | Physical meaning: radiation and convection thermal conductance from rotor -> ambient air (reflects heat exchange in end cavity inside housing)")
    print("═" * 90 + "\n")

    # New: plot test-set-specific dual-Y-axis operating condition curves (speed & torque)
    plot_test_conditions(df, TEST_PROFILES, "Test Set")

    # =========================================================
    # Reviewer response: three generalization tests (same model, three test subsets)
    #    (a) Complete unseen experiment conditions  (b) Unseen speed-torque combinations  (c) Unseen temperature range
    # =========================================================
    gen_test_sets = [
        ("Test_CompleteUnseen", test_complete),
        ("Test_SpeedTorque", test_speedtorque),
        ("Test_Temperature", test_temperature),
    ]
    for g_name, g_ids in gen_test_sets:
        if len(g_ids) == 0:
            print(f"⚠️ Generalization test subset [{g_name}] is empty, skipping evaluation.")
            continue
        evaluate_and_plot_relay(model, df_norm, g_ids, g_name, enc_inputs_cols, env_inputs_cols, target_cols,
                                global_max_target, global_min_target, global_max_inputs, global_min_inputs,
                                learned_phys=final_learned_phys)


# ========================================================================
# 2. Toolbox: Low-level function and class definitions (Classes & Functions)
# =========================================================================
class Stateful_Transformer_PGLT(nn.Module):
    def __init__(self, enc_in_dim, env_in_dim, hidden_dim, output_dim, phys_head_dim, temp_head_dim):
        super(Stateful_Transformer_PGLT, self).__init__()
        self.enc_input_linear = nn.Linear(enc_in_dim, hidden_dim)
        self.enc_pos_encoder = PositionalEncoding(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=N_HEADS, dim_feedforward=256,
                                                   batch_first=True, dropout=DROPOUT)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYERS)
        self.physics_head = nn.Sequential(nn.Linear(hidden_dim, phys_head_dim), nn.Mish(), nn.Linear(phys_head_dim, 13))

        # Indices 0~5 (loss k): k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap
        # Indices 6~8 (heat capacity C): Cw , Cs , Cr
        # Indices 9~12 (thermal conductance G): Gsw, Gcs, Gsr, Gram
        min_bounds = [0.01, 0.005, 0.005, 0.001, 0.001, 0.0, 0.25, 0.50, 0.50, 0.01, 0.01, 0.005, 0.005]
        max_bounds = [1, 1, 1, 1, 1, 10.0, 0.80, 2.50, 1.50, 5.00, 5.00, 2.00, 2.00]
        self.register_buffer('phys_min', torch.tensor(min_bounds))
        self.register_buffer('phys_max', torch.tensor(max_bounds))

        self.dec_input_linear = nn.Linear(13 + env_in_dim, hidden_dim)
        self.dec_pos_encoder = PositionalEncoding(hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=N_HEADS, dim_feedforward=256,
                                                   batch_first=True, dropout=DROPOUT)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=NUM_LAYERS)
        self.temperature_head = nn.Sequential(nn.Linear(hidden_dim, temp_head_dim), nn.Mish(),
                                              nn.Linear(temp_head_dim, output_dim))

        # Log-variance of multi-task uncertainty weights
        # Index 0: winding data MSE, 1: stator data MSE, 2: rotor data MSE, 3: global physics residual
        self.log_vars = nn.Parameter(torch.zeros(4))

    def forward(self, enc_x, env_x, T_init):
        seq_len = enc_x.size(1)
        T_init_expanded = T_init.expand(-1, seq_len, -1)
        enc_x_cat = torch.cat([enc_x, T_init_expanded], dim=-1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(enc_x.device)

        x_emb = self.enc_input_linear(enc_x_cat)
        x_emb = self.enc_pos_encoder(x_emb)
        z = self.transformer_encoder(x_emb, mask=causal_mask)

        z_mean = z.mean(dim=1, keepdim=True)
        raw_phys_params_single = self.physics_head(z_mean)
        bounded_phys_single = torch.sigmoid(raw_phys_params_single) * (self.phys_max - self.phys_min) + self.phys_min
        phys_params = bounded_phys_single.expand(-1, seq_len, -1)

        dec_input = torch.cat([phys_params, env_x], dim=-1)
        dec_emb = self.dec_input_linear(dec_input)
        dec_emb = self.dec_pos_encoder(dec_emb)

        dec_output = self.transformer_decoder(tgt=dec_emb, memory=z, tgt_mask=causal_mask)
        temp_preds = self.temperature_head(dec_output)
        return temp_preds, phys_params


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=30000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :].to(x.device)


def physics_loss_function(phys_params, enc_inputs, env_inputs, temp_preds, global_max_inputs, global_min_inputs,
                          global_max_target, global_min_target):
    # Automatically connect to global physical time step
    delta_t = PHYSICAL_DT

    k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = phys_params[..., 0:6].unbind(dim=-1)
    Cw_nn, Cs_nn, Cr_nn = phys_params[..., 6:9].unbind(dim=-1)
    Gsw_nn, Gcs_nn, Gsr_base_nn, Gram_nn = phys_params[..., 9:13].unbind(dim=-1)

    Cw, Cs, Cr = Cw_nn * BASE_C, Cs_nn * BASE_C, Cr_nn * BASE_C
    Gsw, Gcs, Gsr_base, Gram = Gsw_nn * BASE_G, Gcs_nn * BASE_G, Gsr_base_nn * BASE_G, Gram_nn * BASE_G

    def reverse_min_max(norm_val, col_name, is_target=False):
        max_v = global_max_target[col_name] if is_target else global_max_inputs[col_name]
        min_v = global_min_target[col_name] if is_target else global_min_inputs[col_name]
        return (norm_val * 0.5 + 0.5) * (max_v - min_v) + min_v

    i_s = reverse_min_max(enc_inputs[..., 2], "is")
    n_abs = torch.abs(reverse_min_max(enc_inputs[..., 3], "speed")) + 1e-5

    n_k = n_abs / N_RATED
    i_k = i_s / I_RATED

    T_cool = reverse_min_max(env_inputs[..., 4], "water_outlet")
    T_amb = reverse_min_max(env_inputs[..., 5], "ambient")
    T_w = reverse_min_max(temp_preds[..., 0], "active_wind", is_target=True)
    T_s = reverse_min_max(temp_preds[..., 1], "stator", is_target=True)
    T_r = reverse_min_max(temp_preds[..., 2], "rotor", is_target=True)

    P_w = P_W_BASE * (i_k ** 2) * (1.0 + ALPHA_CU * (T_w - 20.0)) * (1.0 + k_skin * (n_k ** 2))
    P_s = (k_h * n_k * (i_k ** 1.6) + k_c * (n_k ** 2) * (i_k ** 2)) * BASE_K
    P_r = (k_r_eddy * (n_k ** 2) * (i_k ** 2) + k_r_wind * (n_k ** 3)) * BASE_K
    Gsr_dynamic = Gsr_base * (1.0 + k_gap * (n_k ** 0.8))

    dTw = (T_w[:, 1:] - T_w[:, :-1])
    dTs = (T_s[:, 1:] - T_s[:, :-1])
    dTr = (T_r[:, 1:] - T_r[:, :-1])

    P_w_avg = 0.5 * (P_w[:, 1:] + P_w[:, :-1])
    P_s_avg = 0.5 * (P_s[:, 1:] + P_s[:, :-1])
    P_r_avg = 0.5 * (P_r[:, 1:] + P_r[:, :-1])

    T_w_avg = 0.5 * (T_w[:, 1:] + T_w[:, :-1])
    T_s_avg = 0.5 * (T_s[:, 1:] + T_s[:, :-1])
    T_r_avg = 0.5 * (T_r[:, 1:] + T_r[:, :-1])

    T_cool_avg = 0.5 * (T_cool[:, 1:] + T_cool[:, :-1])
    T_amb_avg = 0.5 * (T_amb[:, 1:] + T_amb[:, :-1])
    Gsr_avg = 0.5 * (Gsr_dynamic[:, 1:] + Gsr_dynamic[:, :-1])

    Res_w = dTw - (P_w_avg + Gsw[:, 1:] * (T_s_avg - T_w_avg)) / (Cw[:, 1:] + 1e-7) * delta_t
    Res_s = dTs - (
            P_s_avg + Gcs[:, 1:] * (T_cool_avg - T_s_avg) + Gsw[:, 1:] * (T_w_avg - T_s_avg) + Gsr_avg * (
            T_r_avg - T_s_avg)) / (Cs[:, 1:] + 1e-7) * delta_t
    Res_r = dTr - (P_r_avg + Gsr_avg * (T_s_avg - T_r_avg) + Gram[:, 1:] * (T_amb_avg - T_r_avg)) / (
            Cr[:, 1:] + 1e-7) * delta_t

    # =========================================================
    # Global physics mean squared error calculation
    # =========================================================
    loss_res_w = torch.mean((Res_w / NORM_TEMPERATURE) ** 2)
    loss_res_s = torch.mean((Res_s / NORM_TEMPERATURE) ** 2)
    loss_res_r = torch.mean((Res_r / NORM_TEMPERATURE) ** 2)

    loss_residual = loss_res_w + loss_res_s + loss_res_r

    dp_dt = (phys_params[:, 1:, :] - phys_params[:, :-1, :]) / delta_t
    loss_phy_smooth_1st = torch.mean(torch.abs(dp_dt)) / 13.0
    d2p_dt2 = (phys_params[:, 2:, :] - 2 * phys_params[:, 1:-1, :] + phys_params[:, :-2, :]) / (delta_t ** 2)
    loss_phy_smooth_2nd = torch.mean(torch.abs(d2p_dt2)) / 13.0
    loss_phy_smooth = loss_phy_smooth_1st + loss_phy_smooth_2nd

    return loss_residual, loss_phy_smooth


# New function: plot test set operating conditions (speed and torque shown with dual Y axes in same figure)
def plot_test_conditions(df, id_list, dataset_name):
    print(f"\n========== 📈 Generating {dataset_name} operating conditions (speed & torque) curves ==========")
    if len(id_list) == 0: return

    speed_list, torque_list, id_lengths = [], [], []

    for curr_id in id_list:
        df_id = df[df['id'] == curr_id]
        # Filter out segments that are too short to align with sliding evaluation
        if len(df_id) < CHUNK_LEN: continue

        speed_list.append(df_id['motor_speed'].values)

        # Compatibility check: ensure torque column exists in dataset
        if 'torque' in df_id.columns:
            torque_list.append(df_id['torque'].values)
        else:
            torque_list.append(np.zeros_like(df_id['motor_speed'].values))

        id_lengths.append(len(df_id))

    total_speed = np.concatenate(speed_list)
    total_torque = np.concatenate(torque_list)

    # New: save raw condition data
    cond_df = pd.DataFrame({
            'Sample_Index': range(len(total_speed)),
            'Speed_RPM': total_speed,
            'Torque_Nm': total_torque
        })
    cond_df.to_csv(os.path.join(RAW_DATA_DIR, f'3_{dataset_name}_Conditions_Data.csv'), index=False)

    fig, ax1 = plt.subplots(figsize=(18, 5))
    cumulative_lengths = np.cumsum([0] + id_lengths)

    # Plot speed (left blue Y axis)
    color_speed = 'tab:blue'
    ax1.set_xlabel(f'Sample index', fontweight='bold')
    ax1.set_ylabel('Speed (RPM)', color=color_speed, fontweight='bold')
    line1 = ax1.plot(total_speed, color=color_speed, label='Speed (RPM)', linewidth=1.5)
    ax1.tick_params(axis='y', labelcolor=color_speed)
    ax1.grid(True, linestyle='-.', alpha=0.7)

    # Plot torque (right red Y axis)
    ax2 = ax1.twinx()
    color_torque = 'tab:red'
    ax2.set_ylabel('Torque (N·m)', color=color_torque, fontweight='bold')
    line2 = ax2.plot(total_torque, color=color_torque, label='Torque (N·m)', linewidth=1.5, alpha=0.8)
    ax2.tick_params(axis='y', labelcolor=color_torque)

    # Merge legends of both axes for unified display
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left')

    # Iterate over condition boundaries and draw vertical separator lines
    for boundary in cumulative_lengths[1:-1]:
        ax1.axvline(x=boundary, color='navy', linestyle=':', linewidth=1.5, alpha=0.6)
    # New line: force removal of margins at both ends of condition curves
    ax1.margins(x=0)
    # plt.title(f'[{dataset_name}] Operating Conditions (Speed & Torque)', fontweight='bold')
    fig.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'4_{dataset_name}_Conditions.svg'), format='svg', bbox_inches='tight')
    plt.show()
    plt.close('all')


def plot_physics_params_convergence(hist_phys_params):
    print("\n========== 📈 Generating LPTN physical parameter convergence trajectory report ==========")
    hist_array = np.array(hist_phys_params)
    epochs = range(1, len(hist_array) + 1)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    # Remove hardcoded font sizes; controlled by global variables
    fig.suptitle('Convergence Trajectories of LPTN Physical Parameters', fontweight='bold', y=1.05)

    labels_k = ['k_skin (Skin Effect)', 'k_h (Hysteresis)', 'k_c (Eddy Current)', 'k_r_eddy (Rotor Eddy)',
                'k_r_wind (Rotor Windage)', 'k_gap (Air-gap Dyn)']
    for i in range(6): axs[0].plot(epochs, hist_array[:, i], label=labels_k[i], linewidth=1.5)
    axs[0].set_title('Non-linear Loss & Dyn Coefficients (k)')
    axs[0].set_xlabel('Epochs')
    axs[0].set_ylabel('Per-Unit Value (0~1)')
    axs[0].grid(True, linestyle='--', alpha=0.7)
    axs[0].legend(loc='upper right')
    axs[0].margins(x=0)  # New: remove margins

    labels_c = ['Cw (Winding)', 'Cs (Stator)', 'Cr (Rotor)']
    for i in range(6, 9): axs[1].plot(epochs, hist_array[:, i] * BASE_C, label=labels_c[i - 6], linewidth=1.5)
    axs[1].set_title('Node Heat Capacities (C)')
    axs[1].set_xlabel('Epochs')
    axs[1].set_ylabel('Heat Capacity [J/K]')
    axs[1].grid(True, linestyle='--', alpha=0.7)
    axs[1].legend(loc='upper right')
    axs[1].margins(x=0)  # New: remove margins

    labels_g = ['Gsw (Winding-Stator)', 'Gcs (Stator-Coolant)', 'Gsr_base (Stator-Rotor)', 'Gram (Rotor-Ambient)']
    for i in range(9, 13): axs[2].plot(epochs, hist_array[:, i] * BASE_G, label=labels_g[i - 9], linewidth=1.5)
    axs[2].set_title('Branch Thermal Conductances (G)')
    axs[2].set_xlabel('Epochs')
    axs[2].set_ylabel('Thermal Conductance [W/K]')
    axs[2].grid(True, linestyle='--', alpha=0.7)
    axs[2].legend(loc='upper right')
    axs[2].margins(x=0)  # New: remove margins
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '1_Physics_Params_Convergence.svg'), format='svg', bbox_inches='tight')
    plt.show()
    plt.close('all')


def plot_loss_curves(hist_train_loss, hist_val_loss, hist_data_loss, hist_phy_loss):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    axs[0].plot(hist_train_loss, label='Total loss', color='blue', linewidth=1.5)
    # axs[0].set_title('1. Total Loss', fontweight='bold')
    axs[0].set_xlabel('Epochs')
    axs[0].set_ylabel('Loss Value')
    axs[0].legend()
    axs[0].grid(True, linestyle='--')
    # axs[0].margins(x=0)  # New: remove margins for subplot 1

    axs[1].plot(hist_data_loss, label='Data loss', color='green', linewidth=1.5)
    # axs[1].set_title('2. Data Driven Loss', fontweight='bold')
    axs[1].set_xlabel('Epochs')
    axs[1].legend()
    axs[1].grid(True, linestyle='--')
    # axs[1].margins(x=0)  # New: remove margins for subplot 2

    axs[2].plot(hist_phy_loss, label='Physics loss', color='red', linewidth=1.5)
    # axs[2].set_title('3. Physics Informed Loss', fontweight='bold')
    axs[2].set_xlabel('Epochs')
    axs[2].legend()
    axs[2].grid(True, linestyle='--')
    # axs[2].margins(x=0)  # New: remove margins for subplot 3
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '2_Loss_Curves.svg'), format='svg', bbox_inches='tight')
    plt.show()
    plt.close('all')

def evaluate_and_plot_relay(model, df_norm, id_list, dataset_name, enc_cols, env_cols, tgt_cols, global_max_target,
                            global_min_target, global_max_inputs, global_min_inputs, learned_phys):
    print(f"\n========== 📊 Starting to generate {dataset_name} [Real-time Sliding Window] State Observation Report ==========")
    model.eval()
    if len(id_list) == 0: return

    all_dataset_actuals, all_dataset_preds, all_dataset_lptn = [], [], []
    id_lengths = []

    def rev_norm(val, col_name, is_target=False):
        max_v = global_max_target[col_name] if is_target else global_max_inputs[col_name]
        min_v = global_min_target[col_name] if is_target else global_min_inputs[col_name]
        return (val * 0.5 + 0.5) * (max_v - min_v) + min_v

    with torch.no_grad():
        for curr_id in id_list:
            df_id = df_norm[df_norm['id'] == curr_id]
            total_steps = len(df_id)
            if total_steps < CHUNK_LEN: continue

            enc_full = torch.tensor(df_id[enc_cols].values, dtype=torch.float32).to(DEVICE)
            env_full = torch.tensor(df_id[env_cols].values, dtype=torch.float32).to(DEVICE)
            tgt_full = torch.tensor(df_id[tgt_cols].values, dtype=torch.float32).to(DEVICE)

            # ==========================================================
            # Neural network real-time sliding observation (causal incremental window version)
            # ==========================================================
            id_preds = torch.zeros_like(tgt_full)
            id_preds[0, :] = tgt_full[0, :]

            for t in range(total_steps):
                if t < CHUNK_LEN:
                    start_idx = 0
                    end_idx = t + 1
                    init_idx = 0
                else:
                    start_idx = t - CHUNK_LEN + 1
                    end_idx = t + 1
                    init_idx = start_idx - 1

                enc_window = enc_full[start_idx:end_idx].unsqueeze(0)
                env_window = env_full[start_idx:end_idx].unsqueeze(0)
                T_init = id_preds[init_idx:init_idx + 1].unsqueeze(0)

                temp_preds, _ = model(enc_window, env_window, T_init)

                if t > 0:
                    id_preds[t] = temp_preds[0, -1, :]

            id_preds_np = id_preds.cpu().numpy()
            id_actuals_np = tgt_full.cpu().numpy()

            # ==========================================================
            # 2. LPTN pure-physics white-box step iteration
            # ==========================================
            phys = learned_phys
            k_skin, k_h, k_c, k_r_eddy, k_r_wind, k_gap = phys[0:6]
            Cw, Cs, Cr = phys[6:9] * BASE_C
            Gsw, Gcs, Gsr_base, Gram = phys[9:13] * BASE_G

            lptn_T = np.zeros((total_steps, 3))
            lptn_T[0] = np.array([rev_norm(tgt_full[0, 0].item(), "active_wind", True),
                                  rev_norm(tgt_full[0, 1].item(), "stator", True),
                                  rev_norm(tgt_full[0, 2].item(), "rotor", True)])

            enc_np = enc_full.cpu().numpy()
            env_np = env_full.cpu().numpy()
            delta_t = PHYSICAL_DT

            for k in range(total_steps - 1):
                Tw_k, Ts_k, Tr_k = lptn_T[k]
                n_abs_0, n_abs_1 = np.abs(rev_norm(enc_np[k, 3], "speed")) + 1e-5, np.abs(
                    rev_norm(enc_np[k + 1, 3], "speed")) + 1e-5
                i_s_0, i_s_1 = rev_norm(enc_np[k, 2], "is"), rev_norm(enc_np[k + 1, 2], "is")
                n_k_0, n_k_1 = n_abs_0 / N_RATED, n_abs_1 / N_RATED
                i_k_0, i_k_1 = i_s_0 / I_RATED, i_s_1 / I_RATED

                Pw_k = P_W_BASE * (i_k_0 ** 2) * (1.0 + ALPHA_CU * (Tw_k - 20.0)) * (1.0 + k_skin * (n_k_0 ** 2))
                Pw_k1 = P_W_BASE * (i_k_1 ** 2) * (1.0 + ALPHA_CU * (Tw_k - 20.0)) * (1.0 + k_skin * (n_k_1 ** 2))
                Ps_k = (k_h * n_k_0 * (i_k_0 ** 1.6) + k_c * (n_k_0 ** 2) * (i_k_0 ** 2)) * BASE_K
                Ps_k1 = (k_h * n_k_1 * (i_k_1 ** 1.6) + k_c * (n_k_1 ** 2) * (i_k_1 ** 2)) * BASE_K
                Pr_k = (k_r_eddy * (n_k_0 ** 2) * (i_k_0 ** 2) + k_r_wind * (n_k_0 ** 3)) * BASE_K
                Pr_k1 = (k_r_eddy * (n_k_1 ** 2) * (i_k_1 ** 2) + k_r_wind * (n_k_1 ** 3)) * BASE_K
                Gsr_k = Gsr_base * (1.0 + k_gap * (n_k_0 ** 0.8))
                Gsr_k1 = Gsr_base * (1.0 + k_gap * (n_k_1 ** 0.8))

                pw_avg, ps_avg, pr_avg = 0.5 * (Pw_k1 + Pw_k), 0.5 * (Ps_k1 + Ps_k), 0.5 * (Pr_k1 + Pr_k)
                t_cool_avg = 0.5 * (rev_norm(env_np[k + 1, 4], "water_outlet") + rev_norm(env_np[k, 4], "water_outlet"))
                t_amb_avg = 0.5 * (rev_norm(env_np[k + 1, 5], "ambient") + rev_norm(env_np[k, 5], "ambient"))
                Gsr_avg = 0.5 * (Gsr_k1 + Gsr_k)

                M_left = np.zeros((3, 3))
                M_left[0, 0] = 2 * Cw + delta_t * Gsw
                M_left[0, 1] = -delta_t * Gsw
                M_left[1, 0] = -delta_t * Gsw
                M_left[1, 1] = 2 * Cs + delta_t * (Gcs + Gsw + Gsr_avg)
                M_left[1, 2] = -delta_t * Gsr_avg
                M_left[2, 1] = -delta_t * Gsr_avg
                M_left[2, 2] = 2 * Cr + delta_t * (Gsr_avg + Gram)

                M_right = np.zeros((3, 3))
                M_right[0, 0] = 2 * Cw - delta_t * Gsw
                M_right[0, 1] = delta_t * Gsw
                M_right[1, 0] = delta_t * Gsw
                M_right[1, 1] = 2 * Cs - delta_t * (Gcs + Gsw + Gsr_avg)
                M_right[1, 2] = delta_t * Gsr_avg
                M_right[2, 1] = delta_t * Gsr_avg
                M_right[2, 2] = 2 * Cr - delta_t * (Gsr_avg + Gram)

                B = np.zeros(3)
                B[0] = 2 * delta_t * pw_avg
                B[1] = 2 * delta_t * ps_avg + 2 * delta_t * Gcs * t_cool_avg
                B[2] = 2 * delta_t * pr_avg + 2 * delta_t * Gram * t_amb_avg

                T_k_plus_1 = np.linalg.solve(M_left, np.dot(M_right, lptn_T[k]) + B)
                lptn_T[k + 1] = T_k_plus_1

            all_dataset_actuals.append(id_actuals_np)
            all_dataset_preds.append(id_preds_np)
            all_dataset_lptn.append(lptn_T)
            id_lengths.append(total_steps)

    # ==========================================================
    # 3. Global error calculation and plotting
    # ==========================================================
    total_actuals = np.concatenate(all_dataset_actuals, axis=0)
    total_preds = np.concatenate(all_dataset_preds, axis=0)
    total_lptn = np.concatenate(all_dataset_lptn, axis=0)

    total_preds_real = np.zeros_like(total_preds)
    total_targets_real = np.zeros_like(total_actuals)
    for j, col_name in enumerate(tgt_cols):
        max_v, min_v = global_max_target[col_name], global_min_target[col_name]
        total_preds_real[:, j] = (total_preds[:, j] * 0.5 + 0.5) * (max_v - min_v) + min_v
        total_targets_real[:, j] = (total_actuals[:, j] * 0.5 + 0.5) * (max_v - min_v) + min_v

# =========================================================
    # New: export measured temperature, network-estimated temperature, and physics-estimated temperature
    # =========================================================
    print(f"\n========== 💾 Exporting {dataset_name} continuous temperature observation results to CSV ==========")
    relay_df = pd.DataFrame({
        'Sample_Index': range(len(total_targets_real)),
        'Winding_True': total_targets_real[:, 0],
        'Winding_PITF': total_preds_real[:, 0],
        'Winding_LPTN': total_lptn[:, 0],
        'Stator_True': total_targets_real[:, 1],
        'Stator_PITF': total_preds_real[:, 1],
        'Stator_LPTN': total_lptn[:, 1],
        'Rotor_True': total_targets_real[:, 2],
        'Rotor_PITF': total_preds_real[:, 2],
        'Rotor_LPTN': total_lptn[:, 2]
    })
    relay_df.to_csv(os.path.join(RAW_DATA_DIR, f'4_{dataset_name}_Temperature_Relay_Data.csv'), index=False)

    fig, axs = plt.subplots(3, 1, figsize=(18, 10), sharex=True)
    plot_titles = ['Winding', 'Stator', 'Rotor']
    cumulative_lengths = np.cumsum([0] + id_lengths)

    for j in range(3):
        ax = axs[j]
        ax.plot(total_targets_real[:, j], label='Measured', color='black', linewidth=1.2, alpha=0.9)
        ax.plot(total_preds_real[:, j], label='PI-TF Estimated', color='royalblue', linestyle='--', linewidth=1.2)
        ax.plot(total_lptn[:, j], label='LPTN Estimated', color='firebrick', linestyle='-', linewidth=1.2,
                alpha=0.8)

        error = total_targets_real[:, j] - total_preds_real[:, j]
        ax.fill_between(range(len(error)), error, color='orange', alpha=0.3, label='Error')

        for boundary in cumulative_lengths[1:-1]:
            ax.axvline(x=boundary, color='navy', linestyle=':', linewidth=1.5, alpha=0.6)
        # New line: force removal of margins at both ends of X axis
        ax.margins(x=0)
        # Remove hardcoded font sizes; controlled by global variables
        ax.set_title(f'{plot_titles[j]} Temperature', fontweight='bold')
        ax.set_ylabel('Temperature (°C)')
        ax.grid(True, linestyle='-.', alpha=0.7)
        if j == 0:
            ax.legend(loc='upper left', ncol=4)

    axs[-1].set_xlabel(f'Sample index')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'3_{dataset_name}_Relay_Evaluation.svg'), format='svg', bbox_inches='tight')
    plt.show()
    plt.close('all')
    # ==========================================================
    # 4. Global error metrics and relative evaluation metrics calculation (PI-TF vs LPTN)
    # ==========================================================
    # --- Baseline statistics calculation (for NRMSE, NMAE, and R²) ---
    # [Per-node baseline] range (Max - Min) and mean
    range_actuals = np.max(total_targets_real, axis=0) - np.min(total_targets_real, axis=0)
    range_actuals[range_actuals == 0] = 1e-5
    mean_actuals = np.mean(total_targets_real, axis=0)

    # [Global overall baseline] flatten entire target matrix to compute macro range and mean
    total_range_actuals = np.max(total_targets_real) - np.min(total_targets_real)
    total_range_actuals = total_range_actuals if total_range_actuals != 0 else 1e-5
    total_mean_actuals = np.mean(total_targets_real)

    # --- 1. Compute PI-TF (neural network) metrics ---
    err_nn = total_targets_real - total_preds_real
    abs_err_nn = np.abs(err_nn)

    # [Per-node absolute metrics]
    rmse_nn = np.sqrt(np.mean(err_nn ** 2, axis=0))
    mae_nn = np.mean(abs_err_nn, axis=0)
    max_error_nn = np.max(abs_err_nn, axis=0)

    # [Per-node relative metrics: NRMSE, NMAE, R²]
    nrmse_nn = (rmse_nn / range_actuals) * 100
    nmae_nn = (mae_nn / range_actuals) * 100
    ss_res_nn = np.sum(err_nn ** 2, axis=0)
    ss_tot_node = np.sum((total_targets_real - mean_actuals) ** 2, axis=0)
    r2_nn = 1.0 - (ss_res_nn / (ss_tot_node + 1e-9))

    # [Global overall metrics: covering all nodes and time steps]
    total_rmse_nn = np.sqrt(np.mean(err_nn ** 2))
    total_mae_nn = np.mean(abs_err_nn)
    total_max_error_nn = np.max(abs_err_nn)
    total_nrmse_nn = (total_rmse_nn / total_range_actuals) * 100
    total_nmae_nn = (total_mae_nn / total_range_actuals) * 100
    total_ss_res_nn = np.sum(err_nn ** 2)
    total_ss_tot = np.sum((total_targets_real - total_mean_actuals) ** 2)
    total_r2_nn = 1.0 - (total_ss_res_nn / (total_ss_tot + 1e-9))

    # --- 2. Compute pure-physics LPTN model metrics ---
    err_lptn = total_targets_real - total_lptn
    abs_err_lptn = np.abs(err_lptn)

    # [Per-node absolute metrics]
    rmse_lptn = np.sqrt(np.mean(err_lptn ** 2, axis=0))
    mae_lptn = np.mean(abs_err_lptn, axis=0)
    max_error_lptn = np.max(abs_err_lptn, axis=0)

    # [Per-node relative metrics: NRMSE, NMAE, R²]
    nrmse_lptn = (rmse_lptn / range_actuals) * 100
    nmae_lptn = (mae_lptn / range_actuals) * 100
    ss_res_lptn = np.sum(err_lptn ** 2, axis=0)
    r2_lptn = 1.0 - (ss_res_lptn / (ss_tot_node + 1e-9))

    # [Global overall metrics: covering all nodes and time steps]
    total_rmse_lptn = np.sqrt(np.mean(err_lptn ** 2))
    total_mae_lptn = np.mean(abs_err_lptn)
    total_max_error_lptn = np.max(abs_err_lptn)
    total_nrmse_lptn = (total_rmse_lptn / total_range_actuals) * 100
    total_nmae_lptn = (total_mae_lptn / total_range_actuals) * 100
    total_ss_res_lptn = np.sum(err_lptn ** 2)
    total_r2_lptn = 1.0 - (total_ss_res_lptn / (total_ss_tot + 1e-9))

    # ==========================================================
    # 5. Print top-level comparison scorecard (all metrics covered)
    # ==========================================================
    print(f"\n🏁 {dataset_name} Sliding Window Observation Scorecard (Streaming Evaluation) 🏁")

    print("=" * 135)
    print("🔥 [PI-TF Deep Fusion Model Estimation Results]")
    print("-" * 135)
    print(
        f"[Stator Winding] MAE: {mae_nn[0]:6.3f} ℃ | RMSE: {rmse_nn[0]:6.3f} ℃ | Max Err: {max_error_nn[0]:6.3f} ℃ || NRMSE: {nrmse_nn[0]:5.2f}% | NMAE: {nmae_nn[0]:5.2f}% | R²: {r2_nn[0]:6.4f}")
    print(
        f"[Stator Core] MAE: {mae_nn[1]:6.3f} ℃ | RMSE: {rmse_nn[1]:6.3f} ℃ | Max Err: {max_error_nn[1]:6.3f} ℃ || NRMSE: {nrmse_nn[1]:5.2f}% | NMAE: {nmae_nn[1]:5.2f}% | R²: {r2_nn[1]:6.4f}")
    print(
        f"[Rotor Permanent Magnet] MAE: {mae_nn[2]:6.3f} ℃ | RMSE: {rmse_nn[2]:6.3f} ℃ | Max Err: {max_error_nn[2]:6.3f} ℃ || NRMSE: {nrmse_nn[2]:5.2f}% | NMAE: {nmae_nn[2]:5.2f}% | R²: {r2_nn[2]:6.4f}")
    print("-" * 135)
    print(
        f"🌍 [Global Total] MAE: {total_mae_nn:6.3f} ℃ | RMSE: {total_rmse_nn:6.3f} ℃ | Max Err: {total_max_error_nn:6.3f} ℃ || NRMSE: {total_nrmse_nn:5.2f}% | NMAE: {total_nmae_nn:5.2f}% | R²: {total_r2_nn:6.4f}")

    print("\n" + "=" * 135)
    print("⚙️ [LPTN Pure Physics White-box Estimation Results]")
    print("-" * 135)
    print(
        f"[Stator Winding] MAE: {mae_lptn[0]:6.3f} ℃ | RMSE: {rmse_lptn[0]:6.3f} ℃ | Max Err: {max_error_lptn[0]:6.3f} ℃ || NRMSE: {nrmse_lptn[0]:5.2f}% | NMAE: {nmae_lptn[0]:5.2f}% | R²: {r2_lptn[0]:6.4f}")
    print(
        f"[Stator Core] MAE: {mae_lptn[1]:6.3f} ℃ | RMSE: {rmse_lptn[1]:6.3f} ℃ | Max Err: {max_error_lptn[1]:6.3f} ℃ || NRMSE: {nrmse_lptn[1]:5.2f}% | NMAE: {nmae_lptn[1]:5.2f}% | R²: {r2_lptn[1]:6.4f}")
    print(
        f"[Rotor Permanent Magnet] MAE: {mae_lptn[2]:6.3f} ℃ | RMSE: {rmse_lptn[2]:6.3f} ℃ | Max Err: {max_error_lptn[2]:6.3f} ℃ || NRMSE: {nrmse_lptn[2]:5.2f}% | NMAE: {nmae_lptn[2]:5.2f}% | R²: {r2_lptn[2]:6.4f}")
    print("-" * 135)
    print(
        f"🌍 [Global Total] MAE: {total_mae_lptn:6.3f} ℃ | RMSE: {total_rmse_lptn:6.3f} ℃ | Max Err: {total_max_error_lptn:6.3f} ℃ || NRMSE: {total_nrmse_lptn:5.2f}% | NMAE: {total_nmae_lptn:5.2f}% | R²: {total_r2_lptn:6.4f}")
    print("=" * 135 + "\n")


if __name__ == "__main__":
    main()
