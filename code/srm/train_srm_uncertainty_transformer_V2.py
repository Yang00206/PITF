#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Three-phase 12/8-pole SRM: temperature-estimation training program adapted from the original main_lightweight.py.

[The only model-structure change in this version: the decoder directly receives the initial temperature]
This file is modified from train_srm_uncertainty_transformer_V1(8).py uploaded in this round.
The original encoder still takes [10 operating features, 3 T_init], 13 dimensions in total.
The original decoder took [16 physical parameters, 10 operating features], 26 dimensions; a path using the initial temperature via encoder memory already existed.
In this version the decoder input is changed to [16 physical parameters, 10 operating features, 3 T_init], 29 dimensions in total.
The three added columns are the same T_init already passed to forward in this call; measured labels are not read again.
Training/validation: the first chunk of each ID uses the measured temperature at its first point; subsequent chunks continue from the last prediction of their own previous chunk; reset independently every epoch.
Testing: while the window has not shifted right, the same measured initial temperature of this ID is reused; after shifting right, the existing prediction at the point before the new window is used.
Thus "direct initial-temperature input" does not mean reading the current true temperature at every instant, nor does it introduce extra measured information.
The four-node equations, 16 physical outputs, losses and weights, all hyperparameters, and window/batching/sliding-window rules are retained.
With HIDDEN_DIM=64, only 3*64=192 projection weights are added; the decoder hidden dimension, number of layers, and temperature head are unchanged.
Results are saved separately under results_pi_tf_direct_init for separate comparison with the original PI-TF; old results are not overwritten.
Decoder weights change from (H,26) to (H,29), so training must start from scratch; checkpoints from this version still support full recovery.
The self-test adds checks of both ends' input columns and dimensions and gradients of the three new initial-temperature columns; the original energy-balance and housing-parameter checks are retained.

[Recommended reading order, top to bottom]
1. Control panel: directories, train/validation/test IDs, sampling period, network and motor physical bases.
2. main: program entry; decides whether to check data, run the self-test, resume training, or train normally.
3. run_training: complete "prepare data -> multi-ID training -> optional validation -> sliding-window test -> save" flow.
4. Helper functions and classes: look up details by function name when needed.
5. Only the if __name__ == '__main__' at the end of the file actually calls main.
Note: main is placed early as a function definition; Python executes the final entry only after reading the helper functions below,
so main can call functions defined later in the text. Do not manually call main() in the middle of the file.

[Actual sequence of normal training]
1. Read the six MAT file types for each manually specified ID, assemble by sample index, and generate relative time 0, 0.5, 1.0, ... seconds.
2. Compute each ID's own 10 operating features and 3 target temperatures, keeping measured housing and ambient inputs.
3. Fit Min-Max ranges from training IDs only, mapping inputs and targets to [-1,1].
4. Split each ID into non-overlapping chunks of CHUNK_LEN (points computed from current window seconds / sampling period); discard the tail; complete chunk counts may differ across IDs.
5. Create the shared Transformer, 16-parameter physics head, 3-output temperature head, and 4 uncertainty parameters.
6. Each epoch takes each ID's first measured temperature separately as the initial value of its first chunk.
7. Advance by chunk round; all IDs that still have a current chunk are batched together and updated once.
8. Use the last predicted temperature of each ID's current chunk to continue that ID's next chunk, without feeding back later measured targets.
9. After all chunks in an epoch, step the learning rate; if val_ids is non-empty, run full-chunk validation, then save according to settings.
10. After all epochs, run the original growing/sliding-window test, fixed-parameter LPTN replay, metrics, and plots per ID.
11. After testing, print metrics per ID and for all valid test IDs merged in the console, and continue saving CSV.

[ID configuration and test-metric output in this version]
Train, validation, and test sets may be manually filled with identical IDs; this program does not check for overlap among the three sets.
Duplicates within the same list are still checked; when reading data, each ID is read only once and used per stage according to each list.
The console and test_metrics.csv use the same metric results; no second set of scores is recomputed.
Print MAE, RMSE, MaxAE, NRMSE, NMAE, R2 for both PI-TF and fixed-parameter LPTN replay paths.
Each path includes winding, stator, rotor nodes and the combined metrics after flattening the three nodes.

[Reusing electrical channels is allowed during debugging]
Torque still reads Y(1) of the peak_rms_Torque file; peak and RMS currents are specified separately in the control panel.
Peak and RMS current may use the same Y channel, and both may also use Y(1) together with torque.
For example, when PEAK_CURRENT_CHANNEL=RMS_CURRENT_CHANNEL=1, all three inputs read Y(1).
This version keeps the actual control-panel assignments: peak 2, RMS 3; modify manually to reuse channels.
Reusing a channel only changes the read mapping: the inputs still keep three columns: torque, peak current, RMS current.
Channel existence, finite values, sample counts within an ID, and current non-negativity checks are retained.

[Several easily confused concepts]
ID: one complete independent operating condition; different IDs need not have the same length or condition, and they do not pass temperature state to each other.
Epoch: one complete pass over all complete chunks of all training IDs; the next epoch re-reads each ID's true initial temperature.
Chunk: a non-overlapping continuous data segment of length CHUNK_LEN during training; point count and nominal duration follow the control panel.
Batch: all IDs that still have the chunk in the same chunk round; B IDs are updated together and B may decrease across rounds.
updates: number of batches in this epoch, equal to the complete chunk count of the longest training ID, not the number of IDs.
T_init: the 3-node initial temperature vector used by the current input window/chunk, normalized and repeated along the time dimension.
raw: true physical units; norm: normalized values. Physical residuals and data errors are converted back to real units for computation.

[Retained original training/testing methods]
Original network whole-chunk mean pooling, one parameter vector per chunk with broadcasting, original attention settings, Adam/cosine schedule,
CUDA AMP, gradient clipping, original adjacent-average physical residuals, and original smoothness/initial-condition losses are all retained.
Training/validation use non-overlapping full chunks and discard the tail; testing grows/shifts the window per sample point and keeps the full length of valid IDs.
Before the test window is full, the ID's first measured temperature is used; after shifting right, the existing prediction at "the point before the new window" is taken,
not the last-point prediction of the previous window. See the comment in original_test_window for a concrete index example.

[Data and four-node model of this experiment]
peak_rms_Torque: Y(1) torque; peak/RMS read per control-panel configuration; channels may coincide during debugging.
winding: mean of all actually available Y channels; stator/staor: prefer Y(2), use Y(1) if only one channel.
rotor: mean of all actually available Y channels; ho_am: Y(2) housing, Y(1) ambient.
Channels with the same index correspond to the same sample; point counts within an ID must match; X timestamps are not used for matching or sorting.
The temperature head predicts only winding/stator/rotor; the fourth state, housing, is measured and still contributes the fourth thermal-balance residual.
The 16 physical parameters are equivalent parameters coupled by the network; fixing them for LPTN replay does not equal an independently calibrated baseline.
log_vars are task-level homoscedastic parameters. Total loss includes +s terms and may be negative; raw MSE/physical squared residuals are non-negative.

[Added in this version: actual data-volume statistics and check fixes]
Before training, based on the chunks actually generated, print per ID the raw point count, valid points per epoch, discarded points, and complete chunk count.
Each epoch log adds train_samples; at the end of training, print the epochs actually completed and cumulative sample visits for this run.
After testing, based on returned results, print actual scored points, new network-predicted points, known initial-temperature points, and skipped points.
A sample is one row at one sampling instant; it is not inflated by feature count, temperature-node count, or repeated sliding-window reads.
Also save training_data_usage.csv, test_data_usage.csv, and data_usage_summary.json; original result outputs are retained.
Resuming training first restores normalization ranges before building training tensors, avoiding different ranges for tensors and later denormalization.
Checkpoints additionally save the training batch log; positional encoding moves with the model to the device, avoiding repeated CPU copies every forward pass.
This version keeps the actual parameters in this file's control panel; whether the two models share window, width, and current mapping must be checked item by item.

[Running]
This version adds total training-phase timing: includes epoch training, validation, and checkpoint saving, excluding final testing and plotting.
It also prints separate durations for training compute, validation, testing, and plotting; on resume, "this run" counts only the portion started now.
Data actually used for training/validation/testing is printed together after testing ends and saved to all_data_usage.csv.
Validation is still used only for per-epoch normalized MSE monitoring; no backpropagation, no automatic best-model selection, and no early stopping.
The three subplots of the large error figure have equal width and height; y-axis major tick steps for winding/stator/rotor are 2/1/0.5 degrees C respectively.
Paper figures in this version: Chinese prefers SimSun, Western text/numbers prefer Times New Roman, font size 10 pt.
The horizontal axis of sample curves is uniformly "Sample index"; the training convergence curve's horizontal axis is "Epoch", keeping the actual meaning.
All four original figure types are retained, plus test_temperature_error and test_temperature_comparison.
The two new large figures each contain winding, stator, and rotor subplots, 16 cm wide and 18 cm tall, suitable for an A4 paper.
Error definition follows the original figure: measured temperature minus model-predicted temperature, error curve solid; comparison figure measured dashed, predicted solid.
Python 3.10+; dependencies: pip install numpy pandas scipy matplotlib torch
Reading MATLAB v7.3 also needs: pip install hdf5storage (install in the same Python environment actually running this code).
Training: python train_srm_uncertainty_transformer_V1_direct_init.py
Check only: python train_srm_uncertainty_transformer_V1_direct_init.py --check-data
Inspect channels: python train_srm_uncertainty_transformer_V1_direct_init.py --inspect --inspect-id 4
Self-test: python train_srm_uncertainty_transformer_V1_direct_init.py --self-test
Resume: python train_srm_uncertainty_transformer_V1_direct_init.py --resume results_pi_tf_direct_init/<run_dir>/last.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.io import loadmat
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

# ======================================================================
# 0. Control panel: follows the original file's variable style; mostly edit here
# ======================================================================
# Parameter A: paths, checkpoint version, and manual ID sets
SCRIPT_DIR = Path(__file__).resolve().parent  # Folder containing this script; does not use the terminal's current working directory.
DATASET_DIR = SCRIPT_DIR / "dataset"  # Directory containing the six MAT file types; defaults to dataset next to this script.
RESULTS_DIR = SCRIPT_DIR / "results_pi_tf_direct_init"  # Records the direct-initial-temperature experiment separately; all original output functions are retained.
MODEL_VERSION = "srm_original_protocol_four_node_v4_direct_decoder_init"  # Decoder changed from 26 to 29 dimensions; refuses to directly restore the old structure.
TRAIN_PROFILES = [1,2,3,4,5,6,8,9,10,13,15,16,18,19,20,21,25,26,27]  # Currently 19 training conditions; each ID may have a different length; no random split.
TEST_PROFILES = [11,12,17,22,24]  # 22 and 12 fit best; the same IDs may also be used in other sets.
VAL_PROFILES = [7,14,23]                       # Fill manually when a validation set is used; identical IDs with train/test lists are allowed.
# Roles of the three sets are determined by the lists above; no cross-set overlap check is performed.
# Min-Max is still fit only from TRAIN_PROFILES; an ID also in the test list is used separately in training and testing stages.

# Parameter B: fixed sampling period, physical memory, and Y-channel mapping; this code has no downsampling step
PHYSICAL_DT = 0.5                      # Original record is 2 Hz; no downsampling factor is set.
MEMORY_WINDOW_SECONDS = 100            # Keeps the original code's physical memory setting.
CHUNK_LEN = int(MEMORY_WINDOW_SECONDS / PHYSICAL_DT)  # Currently 100/0.5=200 points; training uses non-overlapping chunks.
SMOOTHING_SECONDS = 15               # Original rolling-window idea; at 0.5 s gives a 20-point window.
PEAK_CURRENT_CHANNEL = 2               # Peak current currently reads Y(3), MATLAB is 1-based; may equal the other two.
RMS_CURRENT_CHANNEL = 3                # RMS current currently also reads Y(3); may equal peak and torque channels.
# Torque is still fixed to Y(1); to debug with all three quantities on one channel, change both items above to 1.
# Three independent feature columns are retained; when a channel is reused, the raw values in those columns are identical, without deduplication or column merging.

# Parameter C: original Transformer structure; 13-dim input, 16-parameter physics head, 3-dim temperature output
HIDDEN_DIM = 64 # Transformer hidden feature count H; should be divisible by N_HEADS.
PHYS_HEAD_DIM = 32                     # Restores the original physics head hidden width; output count is determined separately by 16.
TEMP_HEAD_DIM = 32 # Temperature head hidden width, not the number of temperatures to estimate; output is still 3-dim.
N_HEADS =2 # Number of heads per attention module; unrelated to motor phase count or temperature node count.
NUM_LAYERS = 1  # Number of layers stacked in the encoder and decoder respectively.
DROPOUT = 0.0005  # Training dropout ratio; off in eval mode to avoid randomly dropping features at test time.
# Parameter D: original optimizer/learning-rate/loss hyperparameters; log_vars is learned automatically by the network
EPOCHS = 700  # Rounds over the full training data; each round contains several updates.
EPOCHS_NO_PHY = 0                     # Same as 99 in the original code; can set data-only warmup rounds.
LEARNING_RATE = 3e-4  # Adam initial learning rate, decreased over epochs by cosine schedule.
WEIGHT_DECAY = 1e-4  # Adam weight decay, distinct from physical loss weights.
ETA_MIN = 1e-6  # Minimum value of the cosine learning-rate schedule.
BETA_PHY_SMOOTH = 0                 # Parameters are constant per chunk, so within-chunk parameter differences are usually 0.
GAMMA_DATA_SMOOTH = 0.01  # Fixed coefficient of temperature first/second-order smoothness terms, not the uncertainty weight of data MSE.
DATA_IC = 0.01 # Fixed penalty coefficient of the chunk-start temperature condition; not a forced overwrite of predictions.
USE_AMP = True                         # Only enabled on CUDA; CPU runs normally in float32.
SEED = 2026  # Seed for parameter initialization, dropout, and other random processes.
SAVE_EVERY = 20                        # Additionally save checkpoints; does not change the original optimization update flow.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") if torch else "cpu"

# Parameter E: SRM physical bases and material coefficients; these values are not identification results from this training round
I_PEAK_BASE =65                   # Iron-loss expressions use per-unit peak current.
I_RMS_BASE = 40                    # Copper-loss expressions use per-unit RMS current.
N_RATED = 1600.0  # Speed physical base r/min; per-unit may exceed 1 above this base, not clipped.
T_RATED = 4.0  # Torque calculation base N m; determines P_RATED via the formula below.
P_RATED = 2 * math.pi * N_RATED * T_RATED / 60  # About 837.758 W, calculation scale.
RS_20 = 0.23                           # 20 degrees C per-phase resistance, Ohm.
ALPHA_CU = 0.00393  # Copper resistance temperature coefficient, 1/degrees C, reference 20 degrees C.
BASE_C = 500.0                        # J/K, calculation base only, not measured heat capacity.
BASE_G = 2.0                          # W/K, calculation base only, not measured thermal conductance.
BASE_K = P_RATED  # Power scaling base for iron-loss/windage coefficients; not directly all motor heating.
NORM_TEMPERATURE = 1.0  # Temperature scaling for physical residuals; currently 1 keeps Celsius values.

# Parameter F: array column-order convention; all later slicing depends on this order
FEATURE_NAMES = ("speed", "torque", "i_peak", "i_rms", "housing", "ambient",
                 "rms_mean", "rms_std", "speed_mean", "speed_std")
TARGET_NAMES = ("winding", "stator", "rotor")  # Order of the 3 temperature-head output columns; changing it requires updating all labels/physics formulas.
PHYSICS_NODE_NAMES = (*TARGET_NAMES, "housing")  # Order of the 4 physics-constraint columns; the last housing comes from measurements.
PHYS_NAMES = ("k_skin", "k_s_h", "k_s_e", "k_r_h", "k_r_e", "k_r_wind", "k_gap",
              "Cw", "Cs", "Cr", "Ch", "Gsw", "Gsh", "Gsr0", "Gra", "Gah")
PHYS_PARAM_DIM = len(PHYS_NAMES)  # Physics head output count=16; separate from current PHYS_HEAD_DIM hidden width 32.
# These are adjustable per-unit parameter bounds adapted to a low-power prototype, not identified true values.
# Per-unit constraints for 16 parameters; order must match PHYS_NAMES:
# 0..6 are loss/air-gap coefficients; 7..10 are 4 heat capacities; 11..15 are 5 base conductances.
# Actual heat capacity = per-unit output * BASE_C; actual base conductance = per-unit output * BASE_G.
# Thus BASE_C=500 does not mean heat capacity is fixed at 500; the bounds are an adjustable search range.
PHYS_MIN = [0, 0, 0, 0, 0, 0, 0, .05, .05, .05, .05, .002, .002, .002, .002, .002]
PHYS_MAX = [5, 1, 1, 1, 1, .5, 10, 20, 20, 20, 20, 20, 20, 20, 20, 20]


# List of variable names needed to save/restore configuration; records settings only, not used in network computation.
SETTING_KEYS = ('TRAIN_PROFILES', 'TEST_PROFILES', 'VAL_PROFILES', 'PHYSICAL_DT',
    'MEMORY_WINDOW_SECONDS', 'CHUNK_LEN', 'SMOOTHING_SECONDS', 'HIDDEN_DIM', 'PHYS_HEAD_DIM',
    'TEMP_HEAD_DIM', 'N_HEADS', 'NUM_LAYERS', 'DROPOUT', 'EPOCHS', 'EPOCHS_NO_PHY',
    'LEARNING_RATE', 'WEIGHT_DECAY', 'ETA_MIN', 'BETA_PHY_SMOOTH', 'GAMMA_DATA_SMOOTH',
    'DATA_IC', 'USE_AMP', 'SEED', 'I_PEAK_BASE', 'I_RMS_BASE', 'N_RATED', 'T_RATED',
    'RS_20', 'ALPHA_CU', 'BASE_C', 'BASE_G', 'BASE_K',
    'PEAK_CURRENT_CHANNEL', 'RMS_CURRENT_CHANNEL')


# ============================================================================
# 1. main entry: placed right after parameter definitions; normal training calls run_training next
# ============================================================================
def main():
    """Program entry: process run options first, then decide which flow to execute.
    
    Running normally without arguments: calls run_training right after this function.
    --inspect only inspects the specified ID channels; --check-data checks all selected IDs without updating the model.
    --self-test uses synthetic arrays to check equations and indexing; --resume loads a checkpoint saved by this program.
    epochs/device/dataset etc. specified on the command line override the corresponding control-panel settings above.
    This function is defined first after the parameter section, but actual execution happens at the file end, when other functions are defined.
    """
    # Entry 1: global means modifying the configuration variables above; no new same-named local settings are created here.
    global EPOCHS, MEMORY_WINDOW_SECONDS, CHUNK_LEN, DEVICE, DATASET_DIR
    # Entry 2: command-line options; when run directly from an editor, these optional arguments use defaults.
    parser = argparse.ArgumentParser(description='SRM four-node adaptation of the original main_lightweight training/testing protocol')
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--inspect-id', type=int)
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--memory-seconds', type=float)
    parser.add_argument('--device')
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--no-plots', action='store_true')
    # Entry 3: parse the current launch command; e.g. --check-data only checks and does not start training.
    args = parser.parse_args()
    # Entry 4: resuming first reuses original experiment settings, then allows explicit command-line overrides.
    # Note: --resume restores the TRAIN/VAL/TEST lists saved in the checkpoint; see the final unified statistics for the actual split in effect.
    if args.resume:
        require_torch()
        saved = load_checkpoint(args.resume)
        for key in SETTING_KEYS:
            # Compatible with old checkpoints that did not save current channels; missing items keep control-panel settings.
            if key in saved['settings']:
                globals()[key] = saved['settings'][key]
    if args.epochs is not None:
        EPOCHS = args.epochs
    if args.memory_seconds is not None:
        MEMORY_WINDOW_SECONDS = args.memory_seconds
    # Entry 5: window point count is always derived from seconds/step; the point count follows the current window/step.
    CHUNK_LEN = int(MEMORY_WINDOW_SECONDS/PHYSICAL_DT)
    if args.device:
        require_torch()
        DEVICE = torch.device(args.device)
    if args.dataset:
        DATASET_DIR = resolve_local(args.dataset)
    # Entry 6: the four run modes are mutually exclusive; normal training enters the final else.
    if args.self_test:
        self_test()
    elif args.inspect:
        inspect_dataset(Path(DATASET_DIR), [args.inspect_id or TRAIN_PROFILES[0]])
    elif args.check_data:
        read_all_profiles()
        print('Selected-ID data check passed; no downsampling or automatic grouping.')
    else:
        # Entry 7: by default calls the full training flow below; other detail functions are in the latter half of the file.
        run_training(no_plots=args.no_plots, resume=args.resume)


# ============================================================================
# 2. Full training main flow: read stages 1 to 13 in order from here
# ============================================================================
def run_training(no_plots=False, resume=None):
    """Full training and final testing main flow; this is the most important function for understanding this file.
    
    Setting no_plots=True skips plotting; resume is the checkpoint path for this version, None means train from scratch.
    Returns the result directory out for this run; does not return a so-called best tested model.
    Order: read data -> build features/normalization -> pack full chunks per ID -> build model -> optional resume ->
    multi-epoch training -> optional validation/periodic saving -> per-point testing of final model -> replay/metrics/file output.
    
    Training has only two advancement loops: the epoch loop and the c_idx chunk-round loop; it does not finish one ID before another.
    prof_idx is the position in the training list; used_ids[prof_idx] is the actual ID number.
    Each c_idx stacks all valid IDs into one batch at once; no 4-ID micro-batches, padding, or overlapping chunks.
    current_T_inits[prof_idx] stores each ID's initial value independently; never passes ID4's final temperature to ID5.
    Total training timing covers all epochs of training, validation, and saving; final testing/plotting are timed separately.
    Validation records error and actual sample count; this program has no patience, best-model replacement, or early exit from the epoch loop.
    """
    program_started = time.perf_counter()  # Total program-flow timing, includes data preparation and final plotting.
    # Stage 1: confirm dependencies and fix random seed; no ID has been trained yet.
    require_torch()
    seed_everything(SEED)
    # Stage 2: read the six MAT types per manual ID list, getting an independent Profile per ID, with time generated from sample index.
    profiles = read_all_profiles()
    # Stage 3: compute 10-dim features per ID; all records are still CPU arrays in raw physical units.
    features = {pid: make_features(p) for pid, p in profiles.items()}
    # Keep [-1,1]; extremes are read only from the training list; a test ID identical to training also participates in fit as a training record.
    # Stage 4: only training IDs are passed to fit; IDs only in the test list do not affect extremes even if already loaded in memory.
    # On resume, select the checkpoint ranges before packing training chunks; do not build tensors with new ranges then switch.
    saved = load_checkpoint(resume) if resume else None
    if saved is None:
        input_scaler = MinMax.fit([features[i] for i in TRAIN_PROFILES])
        target_scaler = MinMax.fit([profiles[i].target for i in TRAIN_PROFILES])
    else:
        input_scaler = MinMax.restore(saved['input_scaler'])
        target_scaler = MinMax.restore(saved['target_scaler'])

    # As in the original code, take complete non-overlapping chunks by each ID's actual length, and move full training tensors to the device.
    # Stage 5: generate the original training full chunks. Each top-level item is an ID; its inner list is that ID's chunks.
    # An ID shorter than CHUNK_LEN (points computed from current window seconds / sampling period) has no complete chunk and is not added to the training list; the terminal shows actual valid points.
    train_profiles_data = []
    used_ids = []
    for pid in TRAIN_PROFILES:
        # For each ID, x is (N,10), y is (N,3), normalized and placed on DEVICE. N may differ across IDs.
        x = torch.tensor(input_scaler.norm(features[pid]), dtype=torch.float32, device=DEVICE)
        y = torch.tensor(target_scaler.norm(profiles[pid].target), dtype=torch.float32, device=DEVICE)
        # Take full chunks by [start,end); each chunk has the same L, so later torch.stack works directly without padding.
        chunks = [dict(enc=x[a:b], env=x[a:b], tgt=y[a:b]) for a, b in full_chunk_ranges(len(x))]
        if chunks:
            train_profiles_data.append(chunks)
            # used_ids maps training-list positions back to real IDs; after filtering short IDs the two must not be mixed.
            used_ids.append(pid)
        print(f'Train ID{pid}: raw {len(x)} points, valid {len(chunks)*CHUNK_LEN} points, '
              f'tail discarded {len(x)-len(chunks)*CHUNK_LEN} points, {len(chunks)} complete chunks total.')
    # Statistics use actually packed chunks; short IDs and tails are not counted as training-loss samples; original per-ID logs are retained.
    training_usage_rows = training_data_usage(profiles, used_ids, train_profiles_data)
    training_usage_summary = print_training_data_usage(training_usage_rows)
    # Cumulative visits record only this launch; the epoch loop below adds actual batch B*L.
    session_training_sample_visits, session_completed_epochs = 0, 0
    # Count only validation actually executed; when testing a completed checkpoint directly with no validation this run, stays not_run/0.
    validation_usage_rows = [dict(profile=f'ID{pid}', raw_samples=len(profiles[pid].time),
        validation_samples=0, unused_samples=len(profiles[pid].time), complete_chunks=0,
        temperature_values=0, status='not_run') for pid in VAL_PROFILES]
    session_validation_passes, session_validation_sample_visits = 0, 0
    session_training_compute_seconds, session_validation_seconds = 0.0, 0.0
    if not train_profiles_data:
        raise ValueError('No training ID reaches CHUNK_LEN; check data length or reduce MEMORY_WINDOW_SECONDS.')

    # Stage 6: only one shared model; not one Transformer trained per ID.
    model = Stateful_Transformer_PGLT(len(FEATURE_NAMES)+3, len(FEATURE_NAMES), HIDDEN_DIM,
                                     3, PHYS_HEAD_DIM, TEMP_HEAD_DIM).to(DEVICE)
    # Adam updates the model, two output heads, and log_vars; scheduler advances only once per epoch.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=ETA_MIN)
    # AMP enabled only on GPU; GradScaler prevents tiny half-precision gradients; thermal loss is explicitly computed in float32.
    amp_enabled = bool(USE_AMP and DEVICE.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    # Stage 7: prepare logs. history is per-epoch loss; physics_history is the original last-batch parameter mean.
    history, physics_history, batch_trace, start_epoch = [], [], [], 0
    # If resuming: continue model/optimizer/scheduler/AMP and random states; do not randomly reinitialize weights.
    if resume:
        for key in SETTING_KEYS:
            if key not in saved['settings']:
                warnings.warn(f'Old checkpoint did not record {key}; using current control-panel value on resume.')
                continue
            # Resume keeps the original configuration-consistency requirement; does not change the learning-rate period in this data-volume modification.
            if globals()[key] != saved['settings'][key]:
                raise ValueError(f'Resume configuration mismatch: {key}')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['amp_scaler'])
        input_scaler, target_scaler = MinMax.restore(saved['input_scaler']), MinMax.restore(saved['target_scaler'])
        history, physics_history, start_epoch = saved['history'], saved['physics_history'], saved['epoch']
        # New checkpoints retain previous batch logs; compatible when old checkpoints lack this field.
        batch_trace = saved.get('batch_trace', [])
        random.setstate(saved['rng_python'])
        np.random.set_state(saved['rng_numpy'])
        torch.set_rng_state(saved['rng_torch'])
        if torch.cuda.is_available() and saved['rng_cuda'] is not None:
            torch.cuda.set_rng_state_all(saved['rng_cuda'])
    # Stage 8: create a unique run subdirectory; write configuration/ranges/source manifest first for tracking this experiment.
    out = Path(RESULTS_DIR)/datetime.now().strftime('srm_direct_init_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    json_write(out/'config.json', {**{k: globals()[k] for k in SETTING_KEYS},
        'model_version': MODEL_VERSION, 'physical_parameters': PHYS_NAMES,
        # Save direct-connection structure info to verify actual differences between original PI-TF and this experiment.
        'encoder_input_dim': len(FEATURE_NAMES)+len(TARGET_NAMES),
        'decoder_input_dim': PHYS_PARAM_DIM+len(FEATURE_NAMES)+len(TARGET_NAMES),
        'encoder_initial_temperature_direct': True, 'decoder_initial_temperature_direct': True,
        'decoder_feature_order': [*PHYS_NAMES, *FEATURE_NAMES, *[f'init_{n}' for n in TARGET_NAMES]],
        'normalization': 'train_only_minus1_to_plus1', 'train_protocol': 'all_active_ids_full_nonoverlap_chunks',
        'test_protocol': 'original_growing_then_sliding_window', 'device': str(DEVICE)})
    json_write(out/'normalization.json', dict(input=input_scaler.json(), target=target_scaler.json()))
    json_write(out/'data_manifest.json', [p.manifest for p in profiles.values()])
    save_data_usage(out, training_usage_rows, training_usage_summary)
    print(f'Device={DEVICE}, CHUNK_LEN={CHUNK_LEN}, memory setting={MEMORY_WINDOW_SECONDS:g}s, '
          f'train/val/test IDs={len(TRAIN_PROFILES)}/{len(VAL_PROFILES)}/{len(TEST_PROFILES)}')

    # Stage 9: outer epoch loop; each round restarts from each ID's true initial temperature, avoiding carrying over the previous round's final temperature.
    # GPU ops are asynchronous; synchronize the device at timing boundaries to avoid attributing unfinished GPU work to the wrong stage.
    synchronize_training_device()
    training_phase_started = time.perf_counter()
    for epoch in range(start_epoch, EPOCHS):
        synchronize_training_device()
        started = time.perf_counter()
        model.train()
        # Start of outer epoch: each ID reads its true initial temperature only here; afterwards uses its own chunk-end predictions.
        # current_T_inits[prof_idx] has shape (1,3) and belongs only to that ID. The first chunk takes the true temperature at point 1 of that ID.
        current_T_inits = [chunks[0]['tgt'][:1] for chunks in train_profiles_data]
        # The longest ID determines the updates upper bound for this round; e.g. complete chunk counts 2/4/3 means 4 updates per epoch.
        max_chunks_steps = max(map(len, train_profiles_data))
        # Accumulate total/data/raw-physics losses; their display conventions are not the same.
        totals = np.zeros(3)
        batch_counter = 0
        epoch_training_samples = 0  # Counts real B*L per batch; not estimated from configured ID count.
        # Stage 9.1: current chunk round c_idx=0,1,...; order inside each ID always moves forward.
        for c_idx in range(max_chunks_steps):
            # Original loop: all IDs that still have chunk c_idx in the current round enter the same batch at once.
            # Short IDs exit automatically after they finish; no micro-batching, random shuffling, padding, or overlapping points.
            batch_enc, batch_env, batch_tgt, batch_initial, valid_prof_indices = [], [], [], [], []
            # Scan all training IDs; only IDs that still have chunk c_idx enter this batch.
            for prof_idx, chunks in enumerate(train_profiles_data):
                if c_idx < len(chunks):
                    batch_enc.append(chunks[c_idx]['enc'])
                    batch_env.append(chunks[c_idx]['env'])
                    batch_tgt.append(chunks[c_idx]['tgt'])
                    # Initial temperature is read from this ID's state list; the current chunk's true first temperature is not read to overwrite later initial values.
                    batch_initial.append(current_T_inits[prof_idx])
                    valid_prof_indices.append(prof_idx)
            # Stage 9.2: stack all valid IDs at once; tensor shape (B,L,10); B may decrease across rounds.
            enc_inputs, env_inputs = torch.stack(batch_enc), torch.stack(batch_env)
            # targets=(B,L,3), T_init=(B,1,3). targets are only for losses, not passed to model forward.
            targets, T_init = torch.stack(batch_tgt), torch.stack(batch_initial)
            # Stage 9.3: one forward pass of the shared network yields temperatures (B,L,3) and parameters (B,L,16) for all valid IDs.
            with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                temp_preds, phys_params = model(enc_inputs, env_inputs, T_init)
            # As in the original code, take this forward pass's final temperature as the next chunk's initial value before the backward update, detaching to cut the cross-chunk graph.
            # Stage 9.4: per original rule, save this prediction's final point as the next chunk's initial value before this optimization step.
            with torch.no_grad():
                for row, prof_idx in enumerate(valid_prof_indices):
                    # Taking [row,-1:] keeps shape (1,3); detach passes values only, without passing next-chunk gradients back to the previous chunk.
                    current_T_inits[prof_idx] = temp_preds[row, -1:].detach()
            # Stage 9.5: data term includes three-node uncertainty MSE, smoothness, and IC; data can become negative due to +s.
            loss_data = data_loss_function(temp_preds, targets, T_init, model, target_scaler)
            # Four thermal equations constrain together; the fourth housing temperature is measured; raw_phy itself is non-negative.
            raw_phy, smooth_phy = physics_loss_function(phys_params, enc_inputs, env_inputs, temp_preds,
                                                        input_scaler, target_scaler)
            loss_phy = raw_phy + BETA_PHY_SMOOTH*smooth_phy
            # Default warmup epochs is 0, so the physics term is enabled from the first round; if warmup is set, only the data term is optimized for the first rounds.
            if epoch < EPOCHS_NO_PHY:
                total = loss_data
            else:
                # The physics term in total is exp(-s_phy)*loss_phy+s_phy, so total is not equal to printed data+physics.
                total = loss_data + loss_phy*torch.exp(-model.log_vars[3]) + model.log_vars[3]
            if not torch.isfinite(total):
                raise FloatingPointError(f'Epoch {epoch+1} chunk {c_idx}: non-finite loss; check units and parameter ranges.')
            # Original optimization order: zero gradients, backward, unscale, clip gradients, step, update AMP scaler.
            # Stage 9.6: one update for this batch. First clear the previous batch's gradients, then backpropagate the current total objective.
            optimizer.zero_grad()
            scaler.scale(total).backward()
            # AMP-scaled gradients must be unscaled before clipping, otherwise the 1.0 clipping threshold loses its original meaning.
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            # Stage 9.7: save scalar logs; item() is for logging and does not replace the total tensor that just participated in backpropagation.
            totals += [total.item(), loss_data.item(), loss_phy.item() if epoch >= EPOCHS_NO_PHY else 0]
            # updates count increments by 1 here: per chunk round/batch, not once per ID.
            batch_counter += 1
            batch_samples = int(targets.shape[0]*targets.shape[1])
            epoch_training_samples += batch_samples
            session_training_sample_visits += batch_samples
            batch_trace.append(dict(epoch=epoch+1, chunk_index=c_idx,
                batch_size=len(valid_prof_indices), samples=batch_samples, ids=','.join(str(used_ids[i]) for i in valid_prof_indices)))
        # Stage 9.8: adjust the learning rate for the next epoch only after all chunks finish, keeping the original frequency.
        scheduler.step()
        synchronize_training_device()
        epoch_training_seconds = time.perf_counter()-started
        session_training_compute_seconds += epoch_training_seconds
        # As in the original code: equally average batches per epoch; not changed to sample-count weighting.
        average = totals/max(1, batch_counter)
        # Uses the original last training batch's parameter mean, not a re-aggregated physical identification over all samples of all IDs.
        physics_history.append(phys_params.detach().mean((0, 1)).cpu().numpy())
        row = dict(epoch=epoch+1, loss=average[0], data_loss=average[1], physics_loss=average[2],
                   seconds=epoch_training_seconds, updates=batch_counter,
                   train_samples=epoch_training_samples, train_temperature_values=epoch_training_samples*len(TARGET_NAMES))
        # Stage 9.9: skip directly if no validation set; otherwise validate by full chunks, outputting normalized MSE rather than Celsius MSE.
        epoch_validation_samples, epoch_validation_seconds = 0, 0.0
        if VAL_PROFILES:
            # Evaluation performs no backpropagation; still computed by original validation rules, only additionally returning sample count actually evaluated.
            validation_started = time.perf_counter()
            row['val_MSE_normalized'], row['val_chunks'], validation_usage_rows = validate_original(
                model, profiles, features, input_scaler, target_scaler, return_usage=True)
            synchronize_training_device()
            epoch_validation_seconds = time.perf_counter()-validation_started
            session_validation_seconds += epoch_validation_seconds
            epoch_validation_samples = sum(r['validation_samples'] for r in validation_usage_rows)
            session_validation_passes += 1
            session_validation_sample_visits += epoch_validation_samples
        row['val_samples'] = epoch_validation_samples
        row['validation_seconds'] = epoch_validation_seconds
        history.append(row)
        session_completed_epochs += 1
        # Here physics is the pre-weighting loss, data includes uncertainty terms, and loss is the total objective used for optimization.
        if epoch == start_epoch or (epoch+1)%10 == 0 or epoch+1 == EPOCHS:
            # Validation error used to be written only to CSV; now also printed here to confirm validation actually completed evaluation.
            validation_text = (f", val_MSE={row['val_MSE_normalized']:.6g}, val_samples={epoch_validation_samples}"
                               if VAL_PROFILES else ', no validation set configured')
            print(f'Epoch {epoch+1}/{EPOCHS}: loss={average[0]:.5g}, data={average[1]:.5g}, '
                  f'physics={average[2]:.5g}, updates={batch_counter}, train_samples={epoch_training_samples}'
                  f'{validation_text}, train={epoch_training_seconds:.1f}s, val={epoch_validation_seconds:.1f}s')
        # Stage 9.10: periodic and final-epoch saving; test error is not used to pick a so-called best model.
        if (epoch+1)%SAVE_EVERY == 0 or epoch+1 == EPOCHS:
            saved = dict(model_version=MODEL_VERSION, epoch=epoch+1, settings={k: globals()[k] for k in SETTING_KEYS},
                model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                amp_scaler=scaler.state_dict(), input_scaler=input_scaler.json(), target_scaler=target_scaler.json(),
                history=history, physics_history=physics_history, batch_trace=batch_trace,
                rng_python=random.getstate(), rng_numpy=np.random.get_state(), rng_torch=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
            # Write a temporary file then replace last.pt, reducing the chance of corrupting an existing checkpoint if writing is interrupted.
            temporary = out/'last.tmp'
            torch.save(saved, temporary)
            temporary.replace(out/'last.pt')
            csv_write(out/'training_history.csv', history)
            csv_write(out/'training_batches.csv', batch_trace)

    synchronize_training_device()
    training_phase_seconds = time.perf_counter()-training_phase_started
    # This total time includes training, validation, checkpoint saving, etc., before final testing/plotting.
    timing_info = dict(training_phase_seconds=training_phase_seconds,
        training_compute_seconds=session_training_compute_seconds, validation_seconds=session_validation_seconds,
        session_completed_epochs=session_completed_epochs,
        recorded_epoch_training_seconds=float(sum(float(h.get('seconds', 0.0)) for h in history)),
        resumed_from=str(resume) if resume else None,
        training_phase_definition='epoch_training_plus_validation_and_checkpoint_saving_excludes_final_test_and_plots')
    json_write(out/'training_timing.json', timing_info)
    print(f'\nTotal time for this training run (training+validation+checkpoint saving, excluding final testing and plotting): {format_elapsed(training_phase_seconds)}')
    print(f'Of which training compute: {format_elapsed(session_training_compute_seconds)}; '
          f'validation: {format_elapsed(session_validation_seconds)}.')
    print(f"\nTraining epochs actually completed this run={session_completed_epochs}; "
          f"valid training samples per complete epoch={training_usage_summary['training_samples_per_epoch']} points; "
          f"cumulative training sample visits this run={session_training_sample_visits} points (includes repeated visits across epochs).")

    # Original test entry: the physics-head mean of the last training batch serves as fixed LPTN replay parameters.
    # Stage 10: test only after training ends; fix the last batch mean for LPTN replay per original rules.
    learned_phys = np.asarray(physics_history[-1])
    # Normal neural-network testing calls the original per-point growing/sliding window; training full chunks are not substituted for testing.
    synchronize_training_device()
    testing_started = time.perf_counter()
    results = evaluate_and_plot_relay(model, profiles, TEST_PROFILES, features, input_scaler, target_scaler, learned_phys)
    # Statistics follow actual results returned by testing; scored count including initial temperature and newly generated network predictions are recorded separately.
    test_usage_rows = test_data_usage(profiles, TEST_PROFILES, results)
    test_usage_summary = print_test_data_usage(test_usage_rows)
    # Display all three sets in one table; validation valid count comes from actual validation loop, not passed off as raw length.
    unified_usage_rows = print_data_usage_overview(training_usage_rows, validation_usage_rows,
        test_usage_rows, session_completed_epochs, session_validation_passes)
    save_data_usage(out, training_usage_rows, training_usage_summary, test_usage_rows, test_usage_summary,
                    session_completed_epochs, session_training_sample_visits,
                    validation_rows=validation_usage_rows, unified_rows=unified_usage_rows,
                    session_validation_passes=session_validation_passes,
                    session_validation_sample_visits=session_validation_sample_visits)
    metric_rows = []
    # Stage 11: compute metrics for both paths per ID and export curve data; no weight updates.
    for pid, record in results.items():
        for name, predicted in (('PI-TF', record['predicted']), ('LPTN_network_parameter_replay', record['lptn'][:, :3])):
            metric_rows.extend(original_metrics(record['actual'], predicted, name, f'ID{pid}'))
        matrix = np.column_stack((profiles[pid].time, profiles[pid].raw, record['actual'], record['predicted'], record['lptn']))
        columns = ['time_s', *FEATURE_NAMES[:6], *[f'{s}_measured_C' for s in TARGET_NAMES],
                   *[f'{s}_predicted_C' for s in TARGET_NAMES], *[f'{s}_LPTN_replay_C' for s in PHYSICS_NODE_NAMES]]
        np.savetxt(out/f'ID{pid}_predictions.csv', matrix, delimiter=',', header=','.join(columns), comments='')
    # Cross-ID metrics recompute after concatenating valid test IDs, not a direct average of per-ID R2.
    if results:
        actual = np.concatenate([r['actual'] for r in results.values()])
        for name, field in (('PI-TF', 'predicted'), ('LPTN_network_parameter_replay', 'lptn')):
            predicted = np.concatenate([r[field][:, :3] for r in results.values()])
            metric_rows.extend(original_metrics(actual, predicted, name, 'ALL'))
    else:
        warnings.warn('No test ID reaches CHUNK_LEN; all skipped per original rules; check window and data length.')
    # Stage 12: write metrics, physics parameter history, and replay parameters, noting that parameters come from the network.
    csv_write(out/'test_metrics.csv', metric_rows)
    # Stage 12.1: testing is done; print the same metrics just written to CSV to avoid differing output conventions.
    # Print before plotting; even with --no-plots skipping images, test errors can be viewed in the console.
    # If metric_rows is empty, clearly states no valid test results; does not print fictitious zero errors.
    print_test_metrics(metric_rows)
    csv_write(out/'physics_parameters_history.csv', [dict(epoch=i+1, **dict(zip(PHYS_NAMES, physical_units(p, get_config()).tolist())))
                                                      for i, p in enumerate(physics_history)])
    json_write(out/'LPTN_replay_parameters.json', dict(source='last_training_batch_mean_as_original',
        interpretation='network_coupled_effective_parameters_not_independently_calibrated',
        names=PHYS_NAMES, scaled=learned_phys.tolist(), physical=physical_units(learned_phys, get_config()).tolist()))
    synchronize_training_device()
    timing_info['testing_and_result_export_seconds'] = time.perf_counter()-testing_started
    # Stage 13: plot results; plotting does not participate in network training.
    plotting_started = time.perf_counter()
    if not no_plots:
        plot_all(out, history, physics_history, results, profiles)
    timing_info['plotting_seconds'] = time.perf_counter()-plotting_started if not no_plots else 0.0
    timing_info['program_total_seconds'] = time.perf_counter()-program_started
    json_write(out/'training_timing.json', timing_info)
    print(f"Testing and result export time: {format_elapsed(timing_info['testing_and_result_export_seconds'])}; "
          f"plotting time: {format_elapsed(timing_info['plotting_seconds'])}.")
    print(f"Total program time this run (including data preparation, training, validation, testing, and plotting): {format_elapsed(timing_info['program_total_seconds'])}")
    print(f'Done: {out}')
    return out


# ============================================================================
# 3. Data-reading helpers: control-panel packing, MAT structure, single channel, and single-ID assembly
# ============================================================================
def get_config():
    """Pack the control panel's current values for functions reading MAT files and restoring physical parameters.
    
    SimpleNamespace only provides attribute access like cfg.xxx; does not create another model or training strategy.
    Physical per-unit bases come from the control panel; neural-network Min-Max ranges come from the training set; the two are distinct.
    """
    return SimpleNamespace(peak_current_channel=PEAK_CURRENT_CHANNEL,
        rms_current_channel=RMS_CURRENT_CHANNEL, torque_channel=1,
        expected_dt_s=PHYSICAL_DT, speed_base_rpm=N_RATED,
        peak_current_base_a=I_PEAK_BASE, rms_current_base_a=I_RMS_BASE,
        heat_capacity_base=BASE_C, conductance_base=BASE_G,
        power_base_w=BASE_K, copper_loss_base_w=3*RS_20*I_RMS_BASE**2,
        phase_count=3, rs20_ohm=RS_20, copper_alpha=ALPHA_CU)


def require_torch():
    """Training/inference need PyTorch; data checks alone need not create a network. Gives a hint when the dependency is missing.
    """
    if torch is None:
        raise RuntimeError("Training requires PyTorch; run pip install torch first; --inspect/--check-data do not need PyTorch.")


def resolve_local(path):
    """Resolve relative directories relative to this script's folder; absolute directories are kept as is.
    
    Thus when launched from PyCharm or another terminal working directory, this script still defaults to the sibling dataset.
    This function only handles paths; does not change data or model.
    """
    path = Path(path)
    return path if path.is_absolute() else SCRIPT_DIR / path


def field(value, key, default=None):
    """Field reader compatible with regular MAT and v7.3 structures; returns one field by name.
    
    scipy may return mat_struct; hdf5storage may return dicts/structured arrays.
    Here they are unified into field(obj,'Y'), field(channel,'Data') access.
    Case-insensitive; returns default when a field is missing; does not sort or alter samples here.
    """
    while isinstance(value, np.ndarray) and value.size == 1 and value.dtype == object:
        value = value.item()
    if isinstance(value, dict):
        for name, item in value.items():
            if name.lower() == key.lower():
                return item
    if isinstance(value, (np.void, np.ndarray)) and value.dtype.names:
        for name in value.dtype.names:
            if name.lower() == key.lower():
                return value[name]
    for name in getattr(value, "_fieldnames", ()):
        if name.lower() == key.lower():
            return getattr(value, name)
    return default


def struct_list(value):
    """Turn a scalar struct/struct array into a list, expanding in MATLAB column-major order.
    
    List index 0 is Y(1), index 1 is Y(2); MATLAB channel numbers are 1 greater than Python indices.
    """
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray):
        return list(value.ravel(order="F"))
    return [value]


def load_export(path):
    """Read a single MAT file and return (X list, Y list); read_profile selects channels later.
    
    Decide regular MAT vs v7.3 from the file header; the latter calls hdf5storage.
    Top-level variable prefers the struct with the same name as the file; otherwise requires exactly one candidate containing Y.
    Relative time is read only from Y.Data; X may be absent and its timestamps are not used for matching.
    Uniqueness of candidates is still required here, avoiding arbitrarily reading the wrong one among multiple export records in the same MAT.
    """
    with path.open("rb") as handle:
        header = handle.read(128)
    if b"MATLAB 7.3" in header or header.startswith(b"\x89HDF"):
        try:
            import hdf5storage
        except ImportError as exc:
            raise RuntimeError(f"{path.name} is v7.3 format; please install hdf5storage.") from exc
        loaded = hdf5storage.loadmat(str(path))
    else:
        loaded = loadmat(str(path), struct_as_record=False, squeeze_me=True)
    candidates = {name: value for name, value in loaded.items()
                  if not name.startswith("__") and field(value, "Y") is not None}
    exact = [name for name in candidates if name.lower() == path.stem.lower()]
    if exact:
        chosen = exact[0]
    elif len(candidates) == 1:
        chosen = next(iter(candidates))
    else:
        raise ValueError(f"{path.name}: candidate structures containing Y are not unique or missing: {list(candidates)}")
    root = candidates[chosen]
    return struct_list(field(root, "X", [])), struct_list(field(root, "Y"))


def find_file(folder, pid, suffix, aliases=()):
    """Find one file type for an ID, compatible with ID4/ID04 and file names differing in case.
    
    suffix is a suffix such as speed/winding; stator prefers stator and tries staor if absent.
    Duplicate files for the same suffix raise an error rather than reading one arbitrarily; other IDs are not automatically added to training.
    """
    for candidate in (suffix,) + tuple(aliases):
        pattern = re.compile(rf"^ID0*{pid}_{re.escape(candidate)}\.mat$", re.I)
        found = sorted(p for p in folder.iterdir() if p.is_file() and pattern.fullmatch(p.name))
        if len(found) > 1:
            raise ValueError(f"ID{pid}_{candidate} has duplicate files: {found}")
        if found:
            return found[0]
    raise FileNotFoundError(f"ID{pid}_{suffix}.mat not found (directory: {folder})")


def channel_label(channel):
    """Collect a Y channel's name, description, path, and unit for inspection output and fallback identification.
    """
    texts = []
    for key in ("Name", "Path", "Description", "Label", "SignalName", "Unit"):
        item = field(channel, key)
        if item is not None:
            texts.append(str(np.asarray(item).squeeze()))
    return " | ".join(texts)


def read_channel(xs, ys, channel, filename):
    """Read one Y.Data by MATLAB 1-based index and return (relative_time,y).
    
    y is a 1-D float64 real vector preserving original storage order, with at least two valid samples.
    relative_time=arange(N)*PHYSICAL_DT, i.e. 0, 0.5, 1.0, ... seconds by default.
    xs is kept only to preserve the call interface; original X time and Y.XIndex are not checked.
    NaN/Inf signals, non-vectors, etc. still raise errors; no automatic zero filling, interpolation, or sample deletion.
    """
    if channel < 1 or channel > len(ys):
        raise ValueError(f"{filename}: Y({channel}) does not exist; {len(ys)} channels in total.")
    item = ys[channel - 1]
    a = np.asarray(field(item, "Data"))
    if not np.issubdtype(a.dtype, np.number) or not np.isrealobj(a):
        raise ValueError(f"{filename}: Y({channel}).Data must be a real vector.")
    if a.size < 2 or sum(size > 1 for size in a.shape) > 1:
        raise ValueError(f"{filename}: Y({channel}).Data must be a 1-D vector with at least two samples.")
    y = a.astype(np.float64).reshape(-1)
    if not np.isfinite(y).all():
        raise ValueError(f"{filename}: Y({channel}) contains NaN/Inf; please check; training does not silently fill or delete points.")
    relative_time = np.arange(len(y), dtype=np.float64)*PHYSICAL_DT
    return relative_time, y


def current_channels(ys, cfg, filename):
    """Return MATLAB channel numbers for peak/RMS current per current control-panel configuration.
    
    Torque is fixed to Y(1); during debugging, any two or all three electrical quantities may come from the same Y channel.
    Current uploaded configuration is peak=3, rms=3, returning (3,3); three distinct channel numbers are no longer required.
    If configured as peak=1, rms=1, all three quantities read Y(1) and are still stored as three feature columns.
    Only when configuration is explicitly None does it attempt identification from Y metadata; non-unique identification raises an error.
    Automatic identification also allows selecting the torque channel, but candidates for each current type must still be individually unique.
    Still checks that the channel number is a valid integer within existing Y channels; does not automatically replace nonexistent channels.
    80 A/50 A are calculation bases for physical equations, not channel numbers here, nor clipping limits.
    """
    def identify(configured, kind):
        if configured is not None:
            if isinstance(configured, bool) or int(configured) != configured or not 1 <= configured <= len(ys):
                raise ValueError(f"{filename}: configured {kind} channel is out of range or not an integer.")
            return int(configured)
        pattern = "peak|\u5cf0\u503c" if kind == "peak" else "rms|\u6709\u6548\u503c|\u5747\u65b9\u6839"
        # Identify each current type independently; does not exclude channels already used for torque or the other current.
        candidates = [i for i, ch in enumerate(ys, 1)
                      if re.search(pattern, channel_label(ch), re.I)]
        if len(candidates) != 1:
            detail = "\n".join(f"Y({i}): {channel_label(ch)}" for i, ch in enumerate(ys, 1))
            raise ValueError(f"{filename}: cannot uniquely identify {kind} current channel.\n{detail}\n"
                             f"Please set {kind}_current_channel or the corresponding command-line option (MATLAB 1-based index).")
        return candidates[0]
    peak, rms = identify(cfg.peak_current_channel, "peak"), identify(cfg.rms_current_channel, "rms")
    # Both independent configuration results are kept directly; identical channel numbers are an allowed debug setting and no longer trigger cross-checks.
    return peak, rms


@dataclass
class Profile:
    """Store the raw operating condition of one complete ID; the first dimension N of all arrays is this ID's own sample count.
    
    time=(N,): relative time at fixed 0.5 s intervals, first point at 0 s.
    raw=(N,6): speed r/min, torque N m, peak A, RMS A, housing degrees C, ambient degrees C.
    target=(N,3): winding/stator/rotor absolute temperatures in degrees C.
    manifest records source files, Y channels, and aggregation; it is not a network input.
    N may differ across IDs; physical quantities within an ID must pair by the same sample index.
    """
    pid: int
    time: np.ndarray
    raw: np.ndarray  # speed, torque, i_peak, i_rms, housing, ambient; physical units.
    target: np.ndarray  # winding, stator, rotor; degrees C.
    manifest: dict


def read_profile(folder, pid, cfg):
    """Assemble the six MAT file types of one ID into a Profile; only handles data input, no training.
    
    First determine N from speed's Y(1), then select Y channels per file, requiring each selected Data to also have N points.
    Winding and rotor average the channels actually present in the file, supporting both two-channel winding and other actual channel counts.
    Stator uses Y(2) when multiple channels exist, Y(1) when only one; ho_am reads Y(2) housing / Y(1) ambient.
    Order of the first 6 raw columns and 3 target columns must stay fixed; later networks and physics formulas depend on this convention.
    Point-count mismatch within an ID reports the specific file and channel; does not fake synchronization by truncating/filling.
    Initial four-node temperatures are also recorded in manifest; the initial values actually passed to the temperature head in training are only the first three nodes.
    """
    # Read the six file types for the same ID; do not splice records from different IDs or suffixes.
    files = {suffix: find_file(folder, pid, suffix, ("staor",) if suffix == "stator" else ())
             for suffix in ("speed", "peak_rms_Torque", "winding", "stator", "rotor", "ho_am")}
    exports = {suffix: load_export(path) for suffix, path in files.items()}
    xs, ys = exports["speed"]
    # Use only speed's sample count N; reference is generated from 0.5 s steps, not read from original X time.
    reference, speed = read_channel(xs, ys, 1, files["speed"].name)
    manifest = {"id": pid, "samples": len(reference), "sources": {},
                "alignment": "sample_index", "sample_interval_s": PHYSICAL_DT,
                "raw_timestamps_used": False}
    # Inner helper: extract data by specified Y channels, check point count within the ID, and record sources.
    def take(suffix, channels):
        xs, ys = exports[suffix]
        values = []
        manifest["sources"].setdefault(suffix, {"file": files[suffix].name, "channels": []})
        for index in channels:
            _, y = read_channel(xs, ys, index, files[suffix].name)
            if len(y) != len(reference):
                raise ValueError(f"ID{pid}: {files[suffix].name}/Y({index}) has {len(y)} points, "
                                 f"speed has {len(reference)} points; position-based assembly within an ID requires equal point counts, "
                                 "please check this record. The code does not automatically truncate or fill values.")
            values.append(y)
            manifest["sources"][suffix]["channels"].append({"index": index, "samples": len(y), "label": channel_label(ys[index-1])})
        return np.column_stack(values)
    manifest["sources"]["speed"] = {"file": files["speed"].name, "channels": [{"index": 1}]}
    _, current_ys = exports["peak_rms_Torque"]
    peak_ch, rms_ch = current_channels(current_ys, cfg, files["peak_rms_Torque"].name)
    # electrical column order is fixed as torque/peak/RMS; peak and RMS must not be swapped later.
    # The following channel list is not deduplicated; e.g. [1,1,1] still reads and stores three columns, keeping network input dimension unchanged.
    electrical = take("peak_rms_Torque", [cfg.torque_channel, peak_ch, rms_ch])
    if np.any(electrical[:, 1:] < 0):
        raise ValueError(f"ID{pid}: current peak/RMS should be non-negative magnitudes; verify channels and calibration.")
    nw, nr = len(exports["winding"][1]), len(exports["rotor"][1])
    if nw < 1 or nr < 1:
        raise ValueError(f"ID{pid}: winding and rotor files should each contain at least one Y temperature channel.")
    # If 2 channels actually exist, average 2; three channels are not forced, and missing temperature values are not fabricated.
    winding = take("winding", range(1, nw + 1)).mean(axis=1)
    stator = take("stator", [2 if len(exports["stator"][1]) >= 2 else 1])[:, 0]
    rotor = take("rotor", range(1, nr + 1)).mean(axis=1)
    # Here [2,1] are MATLAB channel numbers: housing first, then ambient, must match raw column order.
    boundary = take("ho_am", [2, 1])  # Y(2) housing, Y(1) ambient.
    # Supervised target has only 3 columns; housing stays in raw column 4 and is later used to assemble the fourth physical state.
    target = np.column_stack((winding, stator, rotor))
    raw = np.column_stack((speed, electrical, boundary))
    dt = np.diff(reference)
    manifest.update(dt_min_s=float(dt.min()), dt_max_s=float(dt.max()),
                    initial_temperature_c=target[0].tolist(),
                    initial_four_node_temperature_c=np.r_[target[0], raw[0, 4]].tolist(),
                    peak_channel=peak_ch, rms_channel=rms_ch,
                    winding_channels=nw, rotor_channels=nr)
    print(f"ID{pid}: {len(reference)} points, relative time interval={PHYSICAL_DT:g}s, "
          f"winding {nw} ch/rotor {nr} ch, "
          f"torque/peak/RMS=Y({cfg.torque_channel})/Y({peak_ch})/Y({rms_ch})")
    return Profile(pid, reference, raw, target, manifest)


def inspect_dataset(folder, ids):
    """Only display each file/channel/point count/value range for specified IDs to help diagnose data format.
    
    Printed time is relative time generated from sample index; it does not mean original MAT timestamps were read.
    Defaults to checking the first training ID; command-line --inspect-id can select another ID without training the model.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {folder}")
    for pid in ids:
        print(f"\n--- ID{pid} ---")
        for suffix in ("speed", "peak_rms_Torque", "winding", "stator", "rotor", "ho_am"):
            path = find_file(folder, pid, suffix, ("staor",) if suffix == "stator" else ())
            xs, ys = load_export(path)
            print(f"{path.name}: X={len(xs)}, Y={len(ys)}")
            for i, item in enumerate(ys, 1):
                t, y = read_channel(xs, ys, i, path.name)
                print(f"  Y({i}): {channel_label(item) or '[no name metadata]'}; "
                      f"N={len(y)}, t=[{t[0]:.6g},{t[-1]:.6g}], "
                      f"range=[{y.min():.6g},{y.max():.6g}]")


# ============================================================================
# 4. Parameter units, operating features, normalization, and original chunk/sliding-window indices
# ============================================================================
def physical_units(physical, cfg):
    """Convert the 16 physics-head per-unit outputs into the rpm/A/degrees C conventions used in the report.
    
    C multiplied by BASE_C, five base conductances by BASE_G; the air-gap coefficient is also divided by N_RATED^0.8.
    Hysteresis coefficient multiplied by BASE_K/(N_RATED*I_PEAK_BASE^1.6); eddy-current coefficient divided by the corresponding squared base.
    k_skin is still multiplied by normalized speed squared, so it remains dimensionless and must not be multiplied directly by raw rpm squared.
    This only restores units; it does not prove outputs are independently identified true thermal parameters.
    """
    scales = np.array([1, cfg.power_base_w/(cfg.speed_base_rpm*cfg.peak_current_base_a**1.6),
                       cfg.power_base_w/(cfg.speed_base_rpm**2*cfg.peak_current_base_a**2),
                       cfg.power_base_w/(cfg.speed_base_rpm*cfg.peak_current_base_a**1.6),
                       cfg.power_base_w/(cfg.speed_base_rpm**2*cfg.peak_current_base_a**2),
                       cfg.power_base_w/cfg.speed_base_rpm**3,
                       cfg.conductance_base/cfg.speed_base_rpm**0.8,
                       *([cfg.heat_capacity_base]*4), *([cfg.conductance_base]*5)])
    return np.asarray(physical) * scales


def make_features(profile):
    """Construct a separate (N,10) input per ID; order matches FEATURE_NAMES exactly.
    
    First 6 columns are Profile.raw; last 4 are RMS current mean/std, speed mean/std.
    Default is a historical rolling window of 10 s / 0.5 s = 20 points, including the current point, without looking at future points.
    Rolling restarts for each ID, avoiding the end of the previous ID mixing into the start of the next ID.
    Rolling only adds statistical features; raw current/speed and temperature labels are not replaced or downsampled.
    """
    window = max(1, int(SMOOTHING_SECONDS / PHYSICAL_DT))
    columns = [profile.raw]
    for index in (3, 0):
        series = pd.Series(profile.raw[:, index])
        mean = series.rolling(window=window, min_periods=1).mean().to_numpy()
        std = series.rolling(window=window, min_periods=1).std().fillna(0).to_numpy()
        columns.append(np.column_stack((mean, std)))
    return np.column_stack(columns)


@dataclass
class MinMax:
    """Store per-column minimum lo and range span for [-1,1] normalization and inverse transform.
    
    Input uses a 10-dim range, target uses a 3-dim range; fitted separately.
    Fit uses training IDs only; validation/test reuse it directly; data outside training range may exceed [-1,1].
    Constant columns set span to 1 to avoid division by 0. The temperature head's last layer is linear, so predictions are not forced into [-1,1].
    """
    lo: np.ndarray
    span: np.ndarray

    @classmethod
    def fit(cls, arrays):
        """Aggregate per-column extremes of passed arrays; run_training passes training IDs only, and arrays need not be equal length.
        """
        lo = np.minimum.reduce([a.min(0) for a in arrays])
        hi = np.maximum.reduce([a.max(0) for a in arrays])
        # Use range 1 for constant columns to prevent division by 0; varying columns use real max-min.
        return cls(lo, np.where(hi-lo > 1e-8, hi-lo, 1.0))

    def norm(self, values):
        """real -> norm: 2*(real-lo)/span-1; does not modify input arrays or clip.
        """
        return 2*(values-self.lo)/self.span - 1

    def inverse(self, values):
        """norm -> real: (norm+1)*span/2+lo, supporting NumPy and PyTorch.
        
        The PyTorch path places lo/span on the same device, keeping gradients flowing from physics/data losses back to the temperature head.
        It does not use detach().numpy() for training residuals, which would cut off physics gradients.
        """
        if torch is not None and isinstance(values, torch.Tensor):
            lo = torch.as_tensor(self.lo, device=values.device, dtype=values.dtype)
            span = torch.as_tensor(self.span, device=values.device, dtype=values.dtype)
            return (values+1)*.5*span + lo
        return (np.asarray(values)+1)*.5*self.span + self.lo

    def scales(self, device):
        # Original code: err_real=(pred-target)*(max-min)/2.
        """Return span/2 so normalized prediction differences become Celsius errors, matching the original code formula.
        """
        return torch.tensor(self.span/2, dtype=torch.float32, device=device)

    def json(self):
        """Convert NumPy ranges into lists that can be written to JSON and checkpoints.
        """
        return dict(lo=self.lo.tolist(), span=self.span.tolist())

    @classmethod
    def restore(cls, value):
        """Restore the same normalization range from saved values; resume training must not refit on the test set.
        """
        return cls(np.array(value['lo']), np.array(value['span']))



def training_data_usage(profiles, used_ids, train_profiles_data):
    """Count already constructed training chunks; tail segments merely loaded into memory are not counted as training samples.

    One sample is one full row at one sampling instant, not 10 feature values nor 3 temperature values.
    This function directly counts tgt rows of each actual chunk, so short-ID exits and tail discards are reflected in the statistics.
    Each complete epoch visits these samples once; repeated epochs are repeated visits and do not increase independent data volume.
    Normalization follows the original flow using all raw samples of training IDs, including tails not entering the loss.
    Therefore normalization_samples is recorded separately, avoiding mistaking "used to fit ranges" for "used in training loss".
    Returns a list of dicts, one row per training ID; does not modify chunks, labels, batching order, or optimization.
    """
    if len(used_ids) != len(train_profiles_data):
        raise ValueError('Internal error: valid training ID count and training chunk list count differ.')
    by_id = dict(zip(used_ids, train_profiles_data))
    rows = []
    for pid in TRAIN_PROFILES:
        raw_count = len(profiles[pid].time)
        chunks = by_id.get(pid, [])
        # Each chunk's tgt=(L,3); count L rows, and do not count each of the 3 nodes as an independent time sample.
        used_count = sum(len(chunk['tgt']) for chunk in chunks)
        rows.append(dict(profile=f'ID{pid}', raw_samples=raw_count,
            training_samples_per_epoch=used_count, unused_samples=raw_count-used_count,
            complete_chunks=len(chunks),
            temperature_values_per_epoch=used_count*len(TARGET_NAMES),
            normalization_samples=raw_count, active=bool(chunks)))
    return rows


def print_training_data_usage(rows):
    """Print actually packed data volume before training and return totals for saving to this run's result directory.

    This is the number of samples available for loss computation per complete epoch; whether training ran is shown by later epoch logs.
    Total complete chunks sums each ID's chunks; updates takes the maximum chunk count across IDs; do not confuse the two.
    """
    total = dict(configured_ids=len(rows), active_ids=sum(r['active'] for r in rows),
        raw_samples=sum(r['raw_samples'] for r in rows),
        training_samples_per_epoch=sum(r['training_samples_per_epoch'] for r in rows),
        unused_samples=sum(r['unused_samples'] for r in rows),
        complete_chunks=sum(r['complete_chunks'] for r in rows),
        batch_rounds_per_epoch=max((r['complete_chunks'] for r in rows), default=0),
        temperature_values_per_epoch=sum(r['temperature_values_per_epoch'] for r in rows),
        normalization_samples=sum(r['normalization_samples'] for r in rows))
    print('\nValid training data volume (counted from actually packed complete chunks, per complete epoch)')
    print(f"{'ID':<10} {'raw_points':>10} {'train_points':>12} {'unused_points':>14} {'full_chunks':>10}")
    for row in rows:
        print(f"{row['profile']:<10} {row['raw_samples']:>10d} "
              f"{row['training_samples_per_epoch']:>12d} {row['unused_samples']:>14d} "
              f"{row['complete_chunks']:>10d}")
    print(f"Total: raw {total['raw_samples']} points; actually trained {total['training_samples_per_epoch']} points per complete epoch; "
          f"tail/short-ID points not entering training: {total['unused_samples']}.")
    print(f"Active training IDs={total['active_ids']}/{total['configured_ids']}; "
          f"total complete chunks across IDs={total['complete_chunks']}; batch rounds per epoch={total['batch_rounds_per_epoch']}.")
    print(f"Three-node supervised temperature values={total['temperature_values_per_epoch']} per complete epoch; "
          f"current training list has {total['normalization_samples']} raw points available for fitting ranges from scratch; resume reuses checkpoint ranges.")
    return total


def test_data_usage(profiles, ids, results):
    """After testing, count based on actual returned results; configured ID count or training chunk count is not substituted for test volume.

    Original protocol skips IDs shorter than CHUNK_LEN; other IDs are tested at full length, including tails that training may have discarded.
    Each ID's first true temperature is a known initial value: it participates in original scoring but is not a newly generated network temperature prediction.
    Therefore tested_samples (scored time points) and network_predicted_samples (excluding initial temperature) are recorded separately.
    The sliding window repeatedly accesses the same historical sample without double-counting it as new test data; the three nodes are not counted as separate points either.
    PI-TF and LPTN replay share the same set of test time points; data volumes of the two result paths are not added together.
    """
    rows = []
    for pid in ids:
        raw_count = len(profiles[pid].time)
        record = results.get(pid)
        if record is None:
            count, initial = 0, 0
            status = 'skipped_short_id' if raw_count < CHUNK_LEN else 'not_completed'
        else:
            count = len(record['actual'])
            if len(record['predicted']) != count:
                raise ValueError(f'ID{pid}: test prediction and measured row counts differ; cannot compute statistics.')
            initial = 1 if count else 0
            status = 'completed'
        rows.append(dict(profile=f'ID{pid}', raw_samples=raw_count,
            tested_samples=count, known_initial_samples=initial,
            network_predicted_samples=count-initial,
            scored_temperature_values=count*len(TARGET_NAMES),
            unused_samples=raw_count-count, status=status))
    return rows


def print_test_data_usage(rows):
    """Print per-ID and total test volume; scoring convention stays unchanged, still including each ID's known initial temperature.

    When there are no valid test results, clearly shows 0 points and skipped IDs, not passing raw point count off as actual test point count.
    Returns a summary dict for JSON saving; CSV keeps exact integers per ID, no need to estimate data volume from figures.
    """
    total = dict(configured_ids=len(rows), completed_ids=sum(r['status']=='completed' for r in rows),
        raw_samples=sum(r['raw_samples'] for r in rows),
        tested_samples=sum(r['tested_samples'] for r in rows),
        known_initial_samples=sum(r['known_initial_samples'] for r in rows),
        network_predicted_samples=sum(r['network_predicted_samples'] for r in rows),
        scored_temperature_values=sum(r['scored_temperature_values'] for r in rows),
        unused_samples=sum(r['unused_samples'] for r in rows))
    labels = {'completed': 'completed', 'skipped_short_id': 'shorter than window, skipped', 'not_completed': 'no test result returned'}
    print('\nActual test data volume (based on results returned by the test function)')
    print(f"{'ID':<10} {'raw_points':>10} {'test_points':>12} {'net_new_points':>14} {'init_points':>12}  status")
    for row in rows:
        print(f"{row['profile']:<10} {row['raw_samples']:>10d} {row['tested_samples']:>12d} "
              f"{row['network_predicted_samples']:>14d} {row['known_initial_samples']:>12d}  "
              f"{labels.get(row['status'], row['status'])}")
    print(f"Total: actually tested and scored {total['tested_samples']} points; of which new network predictions "
          f"{total['network_predicted_samples']} points, known initial temperature {total['known_initial_samples']} points.")
    print(f"Completed test IDs={total['completed_ids']}/{total['configured_ids']}; "
          f"points not participating in testing: {total['unused_samples']}; three-node scored temperature values={total['scored_temperature_values']}.")
    print('Historical points reread by the sliding window are not counted repeatedly; each stage is counted separately, and the same ID is not loaded twice in this stage.')
    return total


def synchronize_training_device():
    """Wait for computation only on CUDA devices, used for accurate timing of training/validation/testing stages.

    CPU path performs no synchronization; does not change model, gradients, optimizer, or validation results.
    Synchronization is placed only at stage boundaries, not called at every sample point, avoiding extra synchronization in per-point sliding-window testing.
    """
    if torch is not None and getattr(DEVICE, 'type', None) == 'cuda':
        torch.cuda.synchronize(DEVICE)


def format_elapsed(seconds):
    """Display seconds as hours, minutes, and seconds while keeping fractional seconds, for recording paper experiment runtimes."""
    seconds = max(0.0, float(seconds))
    whole = int(seconds)
    hours, rest = divmod(whole, 3600)
    minutes, remaining = divmod(rest, 60)
    return f'{hours:02d}h{minutes:02d}m{remaining:02d}s ({seconds:.2f}s)'


def print_data_usage_overview(training_rows, validation_rows, test_rows, completed_epochs, validation_passes):
    """Print actually used training, validation, and test data consistently, avoiding double-counting three-node values or repeated epochs.

    Training counts valid time samples of epochs completed this run; cumulative visits are still output by the original logs.
    Validation uses rows returned by the most recent actual validation loop, discarding tails, not estimated from raw ID length.
    Testing follows original scoring, including each valid ID's first known initial temperature; new network-predicted points remain in the detailed test statistics.
    Set overlap is allowed; the three sets are counted separately; this function does not check or automatically alter the user's ID split.
    """
    summary = []
    groups = (('train', training_rows, 'training_samples_per_epoch'),
              ('validation', validation_rows, 'validation_samples'),
              ('test', test_rows, 'tested_samples'))
    for label, rows, used_key in groups:
        # When resuming a completed checkpoint directly for testing, no new training occurred this run; available chunks must not be claimed as trained this run.
        is_executed = label != 'train' or completed_epochs > 0
        active = [r for r in rows if is_executed and r[used_key] > 0]
        used = sum(r[used_key] for r in active)
        raw = sum(r['raw_samples'] for r in rows)
        chunks = sum(r['complete_chunks'] for r in active) if label != 'test' else None
        summary.append(dict(split=label, configured_id_count=len(rows), used_id_count=len(active),
            raw_samples=raw, used_samples=used, unused_samples=raw-used, complete_chunks=chunks,
            configured_ids=','.join(r['profile'] for r in rows),
            used_ids=','.join(r['profile'] for r in active)))
    print('\n========== Unified statistics of data actually used in train, validation, and test sets ==========')
    print(f"{'split':<8} {'cfg_ids':>10} {'used_ids':>10} {'raw_samples':>12} {'used_samples':>14} {'unused_pts':>12}")
    for row in summary:
        print(f"{row['split']:<8} {row['configured_id_count']:>10d} {row['used_id_count']:>10d} "
              f"{row['raw_samples']:>12d} {row['used_samples']:>14d} {row['unused_samples']:>12d}")
    for row in summary:
        print(f"{row['split']} configured IDs: {row['configured_ids'] or 'none'}; actually active IDs: {row['used_ids'] or 'none'}.")
    print('One sample is one row at one sampling instant; training counts per completed epoch, validation per most recent completed evaluation.')
    print(f'Training epochs completed this run={completed_epochs}, validation executions={validation_passes}; repeated visits are saved separately in training logs.')
    print('Valid test samples include known initial temperatures; repeated sliding-window reads of the same historical point are not double-counted; no deduplication across sets.')
    if not validation_rows:
        print('No validation set is configured; actual validation sample count is 0.')
    elif validation_passes == 0:
        print('Validation was not executed this run; validation valid sample count in the table is 0.')
    return summary


def save_data_usage(out, training_rows, training_summary, test_rows=None, test_summary=None,
                    session_epochs=0, session_sample_visits=0, validation_rows=None,
                    unified_rows=None, session_validation_passes=0, session_validation_sample_visits=0):
    """Save data-volume statistics beyond the console, keeping an auditable record of actual data usage in this experiment.

    Training statistics are saved once first, and test tables and JSON are completed after testing; existing result files are still generated by the original flow.
    session_sample_visits includes repeated visits to the same samples across epochs in this launch and must not be treated as independent sample volume.
    On resume it counts only the newly run portion; valid samples of earlier epochs are still in the original training history.
    This version adds validation details and a unified three-set table, keeping original training/test CSV and JSON fields.
    All new parameters have defaults; earlier calls passing only training and test statistics still work.
    """
    csv_write(out/'training_data_usage.csv', training_rows)
    if test_rows is not None:
        csv_write(out/'test_data_usage.csv', test_rows)
    if validation_rows is not None:
        csv_write(out/'validation_data_usage.csv', validation_rows)
    if unified_rows is not None:
        csv_write(out/'all_data_usage.csv', unified_rows)
    validation_summary = None if validation_rows is None else dict(
        configured_ids=len(validation_rows), active_ids=sum(r['validation_samples'] > 0 for r in validation_rows),
        raw_samples=sum(r['raw_samples'] for r in validation_rows),
        validation_samples=sum(r['validation_samples'] for r in validation_rows),
        unused_samples=sum(r['unused_samples'] for r in validation_rows),
        complete_chunks=sum(r['complete_chunks'] for r in validation_rows))
    json_write(out/'data_usage_summary.json', dict(training=training_summary, validation=validation_summary,
        testing=test_summary, all_data_usage=unified_rows,
        session_completed_epochs=session_epochs, session_training_sample_visits=session_sample_visits,
        session_validation_passes=session_validation_passes,
        session_validation_sample_visits=session_validation_sample_visits,
        sample_definition='one_timestamp_row_not_feature_or_temperature_value',
        test_metrics_include_known_initial_point=True,
        sliding_window_revisits_count_as_new_samples=False))


def full_chunk_ranges(n):
    """Full-chunk intervals [start,end) for training/validation, with end excluded.
    
    For example CHUNK_LEN=4, N=10: returns (0,4), (4,8), i.e. points 1-4 and 5-8.
    The last two points are discarded per original code, non-overlapping and not padded; computed per ID, chunk counts may differ.
    """
    return [(i*CHUNK_LEN, (i+1)*CHUNK_LEN) for i in range(n//CHUNK_LEN)]


def original_test_window(t):
    """Original test-window index, returning (start,end,init_idx); all three indices are 0-based.
    
    t<CHUNK_LEN: input [0,t+1), init_idx=0, always using the ID's first measured temperature as initial value.
    t>=CHUNK_LEN: input [t-CHUNK_LEN+1,t+1), taking the existing prediction at the point before the window.
    For example with a 4-point window, predicting point 5 (t=4) uses points 2-5 as input and still uses point 1 as initial value;
    predicting point 6 uses points 3-6 as input, and the initial value is the existing prediction at point 2, not the prediction at point 5.
    This preserves the user's original code convention and is not equivalent to always taking the previous window's last prediction.
    """
    if t < CHUNK_LEN:
        return 0, t+1, 0
    start = t-CHUNK_LEN+1
    return start, t+1, start-1


def seed_everything(seed):
    """Set Python/NumPy/PyTorch random seeds and cuDNN options to help reproduce the same experiment.
    
    This does not guarantee bitwise identity across different GPUs, PyTorch versions, or devices.
    This file does not randomly split IDs nor shuffle time series within an ID.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# 5. Original Transformer and positional encoding definitions
# ============================================================================
class Stateful_Transformer_PGLT(nn.Module if nn is not None else object):
    """Follows the original encoder-physics head-decoder-temperature head structure; all IDs share network weights.
    
    B is the current active ID count, L is the sequence point count, H is determined by hidden_dim, keeping the control panel's 64.
    The encoder input is 10 operating features + 3 initial temperatures, 13 dimensions, same as the original PI-TF.
    The physics head first outputs (B,1,16), broadcast to (B,L,16); this version's decoder takes 16+10+3=29 dimensions.
    The three initial-temperature columns use the same T_init as the encoder; only an explicit path is added, not changing the source or continuation rules of initial temperature.
    The temperature head outputs (B,L,3) normalized temperatures; measured housing is separately concatenated into the four-node physical residual.
    The parameter head gives operating-condition-dependent equivalent parameters; IDs are not directly mixed in time-attention layers.
    """
    def __init__(self, enc_in_dim, env_in_dim, hidden_dim, output_dim, phys_head_dim, temp_head_dim):
        """Create the layers and physical parameter constraints; see forward for the actual data flow.
        
        phys_head_dim is the internal hidden width, currently 32; PHYS_PARAM_DIM=16 is the output count.
        register_buffer stores physical bounds so they follow device/checkpoints, without treating bounds as learnable weights.
        The four log_vars correspond to the three temperature data errors and the overall four-node physics error.
        """
        super(Stateful_Transformer_PGLT, self).__init__()
        # Encoder input is 13-dim=10 features+3 initial temperatures; hidden dim H is set by control panel or constructor args.
        self.enc_input_linear = nn.Linear(enc_in_dim, hidden_dim)
        self.enc_pos_encoder = PositionalEncoding(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=N_HEADS, dim_feedforward=256,
                                                   batch_first=True, dropout=DROPOUT)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYERS)
        # Physics head MLP: H -> phys_head_dim (currently 32) -> PHYS_PARAM_DIM(16), with Mish between.
        self.physics_head = nn.Sequential(nn.Linear(hidden_dim, phys_head_dim), nn.Mish(), nn.Linear(phys_head_dim, PHYS_PARAM_DIM))

        # Only adapts the physical parameter dimension: 7 loss/air-gap coefficients, 4 heat capacities, 5 base conductances, 16 items total.
        # The rest of this class's forward steps follow the original file; no prefix pooling and no added memory_mask.
        min_bounds = PHYS_MIN
        max_bounds = PHYS_MAX
        self.register_buffer('phys_min', torch.tensor(min_bounds))
        self.register_buffer('phys_max', torch.tensor(max_bounds))

        # Added direct decoder initial-temperature input: 29-dim=16 physical parameters+10 operating features+3-dim T_init.
        # output_dim=3 is also the initial-temperature vector dimension; only three input projection columns are added, without changing Transformer hidden width.
        # The encoder's initial-temperature input, encoded memory, and physical parameter paths are all retained.
        self.dec_input_linear = nn.Linear(PHYS_PARAM_DIM + env_in_dim + output_dim, hidden_dim)
        self.dec_pos_encoder = PositionalEncoding(hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=N_HEADS, dim_feedforward=256,
                                                   batch_first=True, dropout=DROPOUT)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=NUM_LAYERS)
        # Temperature head MLP: H -> 32 -> 3, outputting normalized Tw/Ts/Tr; does not re-predict measured Th.
        self.temperature_head = nn.Sequential(nn.Linear(hidden_dim, temp_head_dim), nn.Mish(),
                                              nn.Linear(temp_head_dim, output_dim))

        # Log-variance of multi-task uncertainty weights
        # Index 0: winding data MSE, 1: stator data MSE, 2: rotor data MSE, 3: global physical residual
        self.log_vars = nn.Parameter(torch.zeros(4))

    def forward(self, enc_x, env_x, T_init):
        # Follows original forward: whole-chunk mean -> one physical parameter vector -> time broadcast -> decoder.
        # Only addition: decoder query also directly concatenates the expanded T_init; all other computation order unchanged.
        # Does not use the previous version's prefix mean; does not modify original memory_mask settings.
        # enc_x(B,L,10), T_init(B,1,3); outputs temperatures (B,L,3) and physical parameters (B,L,16).
        """Input a batch of sequences and initial temperatures; return (three temperature predictions, 16-parameter sequence).
        
        enc_x/env_x=(B,L,10), T_init=(B,1,3); all three temperatures are normalized.
        First repeat initial temperature along L and concatenate with operating features; encoder yields (B,L,H).
        Average over time for the whole chunk, compressing only L, not B, so each ID has its own parameter vector.
        Concatenate parameters, operating condition, and the same T_init for the decoder, then output three temperatures at each position.
        The initial-temperature columns repeat along time; no current/future true temperature sequence is read in.
        For example, training chunk 2's T_init is still the previous chunk's final prediction; after the test window fills, existing results are still selected by original init_idx.
        Original attention settings retained: encoder/decoder self-attention uses mask; cross-attention has no added memory_mask.
        Because of whole-chunk pooling and cross-attention, one cannot claim every point in a training chunk strictly ignores later inputs.
        Testing inputs only the window up to the current time each step and takes the last point, still following the original inference protocol.
        """
        seq_len = enc_x.size(1)
        # Expand (B,1,3) to (B,L,3): the same chunk-start temperature is attached to every input position in the chunk.
        T_init_expanded = T_init.expand(-1, seq_len, -1)
        enc_x_cat = torch.cat([enc_x, T_init_expanded], dim=-1)
        # Original mask is used only for the specified self-attention; other structures strictly preserve original forward.
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(enc_x.device)

        x_emb = self.enc_input_linear(enc_x_cat)
        x_emb = self.enc_pos_encoder(x_emb)
        z = self.transformer_encoder(x_emb, mask=causal_mask)

        # Original constant-parameter-per-chunk strategy: one vector per ID per chunk, not averaged across different IDs.
        # Average along time dim=1: (B,L,H)->(B,1,H), not mixing different IDs in the average.
        z_mean = z.mean(dim=1, keepdim=True)
        raw_phys_params_single = self.physics_head(z_mean)
        # sigmoid first maps to (0,1), then linearly to each physical parameter's [lower,upper] bounds.
        bounded_phys_single = torch.sigmoid(raw_phys_params_single) * (self.phys_max - self.phys_min) + self.phys_min
        # Time positions within the same chunk share parameters; parameters may still differ across IDs/chunks.
        phys_params = bounded_phys_single.expand(-1, seq_len, -1)

        # The direct path uses the already expanded T_init forward argument; targets or datasets are not accessed here.
        # Column order is fixed as [16 physical parameters,10 operating condition,3 initial temperatures], matching dec_input_linear's 29-dim input.
        # Every position in the same chunk receives the same initial-temperature vector, not the true temperature label at that instant.
        dec_input = torch.cat([phys_params, env_x, T_init_expanded], dim=-1)
        dec_emb = self.dec_input_linear(dec_input)
        dec_emb = self.dec_pos_encoder(dec_emb)

        # Decoder attends to encoded memory z, keeping original tgt_mask setting and adding no memory_mask.
        dec_output = self.transformer_decoder(tgt=dec_emb, memory=z, tgt_mask=causal_mask)
        temp_preds = self.temperature_head(dec_output)
        return temp_preds, phys_params


class PositionalEncoding(nn.Module if nn is not None else object):
    """Add sinusoidal positional encoding to samples 0, 1, 2, ... within a chunk/window.
    
    max_len=30000 is the maximum allowed number of positions; not the training window count, nor does it add samples.
    Encoding uses within-chunk index, while the true thermal equation step always comes from PHYSICAL_DT=0.5 s.
    """
    def __init__(self, d_model, max_len=30000):
        """Precompute sin for even dimensions and cos for odd dimensions; fixed positional features, not learnable thermal parameters.
        """
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Fixed positional encoding moves with model.to; persistent=False keeps weight keys compatible with old checkpoints.
        self.register_buffer('pe', pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        """x=(B,L,H); add the first L positional encodings without changing tensor shape or sample order.
        """
        return x + self.pe[:, :x.size(1), :].to(x.device)


# ============================================================================
# 6. Four-node thermal network and joint loss definitions
# ============================================================================
def heat_terms(temp, raw, physical):
    """Compute SRM three-node heat sources, four heat capacities, five base conductances, and dynamic air-gap conductance.
    
    Last dims: temp Tw/Ts/Tr/Th, raw six operating/boundary quantities, physical 16 parameters.
    n=abs(speed)/2000, ip=Ipeak/80, ir=Irms/50.
    Pw=3*Rs20*Irms_real^2*copper-temperature correction*skin correction; at 50 A the two factors cancel each other.
    Ps includes stator hysteresis/eddy current; Pr includes rotor hysteresis/eddy current/windage; housing has no independent heat source.
    Outputs in order: (...,3) power W, (...,4) heat capacity J/K, (...,5) base conductance W/K, (...) dynamic Gsr.
    The same formula supports NumPy replay and PyTorch training, avoiding inconsistency between two physics implementations.
    """
    stack = lambda values: torch.stack(values, -1) if torch is not None and isinstance(temp, torch.Tensor) else np.stack(values, -1)
    p = [physical[..., j] for j in range(PHYS_PARAM_DIM)]
    n = abs(raw[..., 0])/N_RATED
    ip, ir = raw[..., 2]/I_PEAK_BASE, raw[..., 3]/I_RMS_BASE
    # Three-phase copper loss: 3 phases; Rs20=0.23; copper-temperature correction depends on absolute Tw in degrees C.
    pw = 3*RS_20*I_RMS_BASE**2*ir**2*(1+ALPHA_CU*(temp[..., 0]-20))*(1+p[0]*n**2)
    # Stator iron loss uses Ipeak/80: speed^1 * current^1.6 term and speed^2 * current^2 term.
    ps = BASE_K*(p[1]*n*ip**1.6 + p[2]*n**2*ip**2)
    # Rotor also has a speed-cubed windage term besides hysteresis/eddy current, distinguishing it from the old permanent-magnet background model.
    pr = BASE_K*(p[3]*n*ip**1.6 + p[4]*n**2*ip**2 + p[5]*n**3)
    # PHYS_NAMES indices 7:11 are Cw/Cs/Cr/Ch; multiply by 500 to restore J/K.
    capacitance = physical[..., 7:11]*BASE_C
    conductance = physical[..., 11:16]*BASE_G  # Gsw/Gsh/Gsr0/Gra/Gah.
    # Dynamic air-gap conductance is Gsr0 + BASE_G*k_gap*n^0.8, additive form.
    gsr = conductance[..., 2] + BASE_G*p[6]*n**.8
    return stack((pw, ps, pr)), capacitance, conductance, gsr


def heat_rhs(temp, raw, physical):
    """Right-hand side dT/dt of the four-node continuous thermal equations; returns temperature rise rate in K/s.
    
    Winding heats from copper loss and exchanges heat with stator; stator exchanges heat with winding, rotor, and housing.
    Rotor exchanges heat with stator and ambient; housing receives heat from stator and dissipates to ambient.
    Internal branches are + and - on adjacent nodes so heat flows cancel; remaining terms are heat sources/ambient exchange.
    The normal temperature head predicts temperatures directly; neural-network outputs are not generated by stepwise integration through this function.
    """
    power, cap, g, gsr = heat_terms(temp, raw, physical)
    tw, ts, tr, th = (temp[..., j] for j in range(4))
    ta = raw[..., 5]
    gsw, gsh, _, gra, gah = (g[..., j] for j in range(5))
    flows = (power[..., 0]+gsw*(ts-tw),
             power[..., 1]+gsw*(tw-ts)+gsr*(tr-ts)+gsh*(th-ts),
             power[..., 2]+gsr*(ts-tr)+gra*(ta-tr),
             gsh*(ts-th)+gah*(ta-th))
    balance = torch.stack(flows, -1) if torch is not None and isinstance(temp, torch.Tensor) else np.stack(flows, -1)
    return balance/cap


def physics_residuals(physical, raw, full_temperature):
    """Four-node adjacent-average temperature residual, returning (B,L-1,4).
    
    For each interval compute: temperature difference - PHYSICAL_DT*interval-average net heat flow/heat capacity.
    Retains original P average, T average, dynamic Gsr average; static G/C take the right endpoint of the interval; parameters are constant within a chunk anyway.
    Tw/Ts/Tr come from network predictions, Th from measurement; thus the fourth residual constrains Ch and Gah.
    Time dimension changes from L to L-1 because two adjacent samples form one thermal evolution interval, not downsampling.
    1e-7 is numerical protection for the denominator, not another heat capacity or learnable parameter.
    """
    power, cap, g, gsr = heat_terms(full_temperature, raw, physical)
    # Each interval uses the average of adjacent endpoint temperatures, keeping the original residual discretization rather than left-endpoint Euler.
    t_avg = .5*(full_temperature[:, 1:]+full_temperature[:, :-1])
    p_avg = .5*(power[:, 1:]+power[:, :-1])
    gs_avg = .5*(gsr[:, 1:]+gsr[:, :-1])
    ta_avg = .5*(raw[:, 1:, 5]+raw[:, :-1, 5])
    tw, ts, tr, th = (t_avg[..., j] for j in range(4))
    gsw, gsh, _, gra, gah = (g[:, 1:, j] for j in range(5))
    # Net heat flows for winding, stator, rotor, housing in order; the fourth term includes Gsh and Gah.
    flows = (p_avg[..., 0]+gsw*(ts-tw),
             p_avg[..., 1]+gsw*(tw-ts)+gs_avg*(tr-ts)+gsh*(th-ts),
             p_avg[..., 2]+gs_avg*(ts-tr)+gra*(ta_avg-tr),
             gsh*(ts-th)+gah*(ta_avg-th))
    balance = torch.stack(flows, -1) if torch is not None and isinstance(full_temperature, torch.Tensor) else np.stack(flows, -1)
    return full_temperature[:, 1:]-full_temperature[:, :-1]-PHYSICAL_DT*balance/(cap[:, 1:]+1e-7)


def physics_loss_function(phys_params, enc_inputs, env_inputs, temp_preds, input_scaler, target_scaler):
    """Restore normalized inputs/temperatures to physical values and compute the sum of mean squared four-node residuals.
    
    Returns (loss_res,loss_smooth): the former is the four-node physical error, the latter the parameter smoothness error.
    Default BETA_PHY_SMOOTH=0, so the latter does not affect total loss; whole-chunk broadcast parameters also make within-chunk differences 0.
    The four-node residual shares one log_var_phy; its weight is added in run_training, not here.
    This function keeps the PyTorch computation graph and computes in float32; physical constraints can backpropagate to update physics head and temperature head.
    """
    physical = phys_params.float()
    raw = input_scaler.inverse(env_inputs.float())[..., :6]
    predicted = target_scaler.inverse(temp_preds.float())
    # full=(B,L,4)=[predicted Tw,predicted Ts,predicted Tr,measured Th], not a 4-dim temperature head output.
    full = torch.cat((predicted, raw[..., 4:5]), -1)
    residual = physics_residuals(physical, raw, full)
    # First average over batch and time, then sum the four nodes; an extension consistent with the original three-node sum convention.
    loss_res = (residual/NORM_TEMPERATURE).square().mean((0, 1)).sum()
    first = (physical[:, 1:]-physical[:, :-1])/PHYSICAL_DT
    second = (physical[:, 2:]-2*physical[:, 1:-1]+physical[:, :-2])/PHYSICAL_DT**2
    loss_smooth = first.abs().mean()/PHYS_PARAM_DIM + second.abs().mean()/PHYS_PARAM_DIM
    return loss_res, loss_smooth


def data_loss_function(predictions, targets, initial, model, target_scaler):
    """Original data term: three-node uncertainty MSE + temperature smoothness term + initial-condition term.
    
    Data error=(normalized prediction-normalized target)*target range/2; squared gives degrees C squared.
    The three MSEs are each multiplied by exp(-s_j) and add s_j; s_j is log(variance) and may be negative.
    Example: MSE=0.1, s=log(0.1), the term equals 1+log(0.1), about -1.303.
    Thus data/total may be negative; do not judge training anomalies from the sign alone; raw squared errors are always non-negative.
    The smoothness term keeps the original mean-then-/3, constraining first/second-order temperature changes respectively, not directly smoothing measured labels.
    IC constrains the first row of the temperature head to be close to T_init: true initial temperature for the first chunk, inherited prediction for later chunks.
    Does not force-overwrite the first row of the training temperature head; otherwise its initial-condition loss would lose its original meaning.
    """
    # Target normalization range/2 restores Celsius units of prediction differences; range comes only from the training set.
    scales = target_scaler.scales(predictions.device)
    error = (predictions.float()-targets)*scales
    mse = error.square().mean((0, 1))
    # The +s term here allows negative losses; exp(-s) remains always positive, and MSE remains non-negative.
    adaptive = (mse*torch.exp(-model.log_vars[:3])+model.log_vars[:3]).sum()
    # Later chunks do not reread measured initial temperature: initial has already been chosen by the training loop as true initial temperature or previous-chunk prediction.
    ic = ((predictions[:, :1].float()-initial)*scales).square().mean()
    delta = predictions.float()*scales
    first = (delta[:, 1:]-delta[:, :-1])/PHYSICAL_DT
    second = (delta[:, 2:]-2*delta[:, 1:-1]+delta[:, :-2])/PHYSICAL_DT**2
    smooth = first.abs().mean()/3 + second.abs().mean()/3
    return adaptive + GAMMA_DATA_SMOOTH*smooth + DATA_IC*ic


# ============================================================================
# 7. Original full-chunk validation, per-point sliding-window testing, fixed-parameter LPTN replay, and metrics
# ============================================================================
def validate_original(model, profiles, features, input_scaler, target_scaler, return_usage=False):
    """When validation IDs exist, freeze weights at the end of each epoch and compute full-chunk normalized MSE per ID.
    
    Each ID's first chunk initial value is the true initial temperature; later chunks use the previous chunk's final predicted point; tails discarded per original rules.
    model.eval() disables dropout, no_grad() disables gradients, and optimizer.step() is not executed.
    Returns (mean normalized MSE, valid chunk count), averaged equally per chunk as in the original validation.
    Validation does not use the per-point sliding-window test function, nor reinitialize chunks with later real targets.
    return_usage=True additionally returns per-ID actual evaluated sample records; default remains compatible with the original two-value return.
    Validation is for monitoring only; no best model is saved here, no learning-rate adjustment, and no early-stop decision.
    """
    # Validation only scores; the next epoch calls model.train() again at the start of the training loop.
    model.eval()
    total, count = 0.0, 0
    usage_rows = []
    with torch.no_grad():
        for pid in VAL_PROFILES:
            x = torch.tensor(input_scaler.norm(features[pid]), dtype=torch.float32, device=DEVICE)
            y = torch.tensor(target_scaler.norm(profiles[pid].target), dtype=torch.float32, device=DEVICE)
            last = None
            id_samples, id_chunks = 0, 0
            for start, end in full_chunk_ranges(len(y)):
                # last is None only for this ID's first chunk; afterwards uses previous chunk's final prediction, not the current chunk's true initial temperature.
                initial = y[start:start+1].unsqueeze(0) if last is None else last
                prediction, _ = model(x[start:end].unsqueeze(0), x[start:end].unsqueeze(0), initial)
                last = prediction[:, -1:].detach()
                # Records normalized MSE, different from MAE/RMSE computed after restoring Celsius during testing.
                total += nn.functional.mse_loss(prediction, y[start:end].unsqueeze(0)).item()
                count += 1
                # Only completed chunk evaluations count as actual validation samples; tails shorter than a full chunk are excluded.
                id_samples += end-start
                id_chunks += 1
            usage_rows.append(dict(profile=f'ID{pid}', raw_samples=len(y), validation_samples=id_samples,
                unused_samples=len(y)-id_samples, complete_chunks=id_chunks,
                temperature_values=id_samples*len(TARGET_NAMES),
                status='evaluated' if id_chunks else 'no_full_chunk'))
    if count == 0:
        # When no chunk can be evaluated, "no validation" must not be recorded as zero error; does not change normal validation computation.
        warnings.warn('All validation IDs have no complete chunk; this epoch has no valid validation samples; validation MSE recorded as NaN.')
        result = (float('nan'), 0)
    else:
        result = (total/count, count)
    return (*result, usage_rows) if return_usage else result


def lptn_replay(profile, learned_physical):
    """Fix the last training batch's physics-head mean and replay four-node temperatures in the original matrix-stepping form.
    
    Output (N,4); row 1 reads all four temperatures from measurements, afterwards all including housing advance by LPTN equations.
    The neural network takes measured housing each step; replay computes housing from equations; their observation conditions should be described separately.
    2*C±dt*conductance matrix constructs the original trapezoidal stepping; adjacent heat sources use current Tw for copper-resistance correction as originally.
    This comparison curve follows the original file's approach, but parameters come from the network and do not equal an independently identified LPTN baseline.
    """
    n = len(profile.time)
    temperature = np.empty((n, 4), dtype=np.float64)
    # All four state initial temperatures come from the ID's first point; afterwards this LPTN path advances housing temperature itself.
    temperature[0] = np.r_[profile.target[0], profile.raw[0, 4]]
    p = np.asarray(learned_physical, dtype=np.float64)
    for k in range(n-1):
        left, right = profile.raw[k], profile.raw[k+1]
        p0, cap, g, gs0 = heat_terms(temperature[k], left, p)
        p1, _, _, gs1 = heat_terms(temperature[k], right, p)
        gsw, gsh, _, gra, gah = g
        gsr = .5*(gs0+gs1)
        # Conductance matrix diagonal is the sum of conductances leaving a node; off-diagonal is negative conductance of connecting branches.
        loss_matrix = np.array([[gsw, -gsw, 0, 0],
            [-gsw, gsw+gsr+gsh, -gsr, -gsh],
            [0, -gsr, gsr+gra, 0], [0, -gsh, 0, gsh+gah]])
        forcing = np.r_[.5*(p0+p1), 0.0]
        ambient = .5*(left[5]+right[5])
        forcing[2] += gra*ambient
        forcing[3] += gah*ambient
        # Original trapezoidal matrix stepping: (2C+dt*G)T_next=(2C-dt*G)T_now+2dt*mean heat source.
        a = 2*np.diag(cap)+PHYSICAL_DT*loss_matrix
        b = (2*np.diag(cap)-PHYSICAL_DT*loss_matrix)@temperature[k]+2*PHYSICAL_DT*forcing
        temperature[k+1] = np.linalg.solve(a, b)
    if not np.isfinite(temperature).all():
        raise FloatingPointError(f'ID{profile.pid}: non-finite values in LPTN replay.')
    return temperature


def evaluate_and_plot_relay(model, profiles, ids, features, input_scaler, target_scaler, learned_phys):
    """After training, run original growing/sliding-window prediction per ID without updating network weights.
    
    IDs shorter than CHUNK_LEN are skipped per original rules; other IDs are fully tested from point 1 to the last point, including tails.
    Point 1 directly keeps the true initial temperature; each forward predicts the entire existing window but writes only the last row to results.
    While the window is not full, initial temperature always comes from the ID's first point; once full, uses the point before the window specified by original_test_window.
    Measured Tw/Ts/Tr at point k are only for scoring and are not fed back as later initial temperatures; Th/Ta are allowed measured inputs.
    Switching IDs rebuilds prediction arrays and initial temperature, not inheriting the previous ID's state; returns a per-ID result dict.
    """
    # Testing fixes weights and disables dropout; the no_grad below records no backward graph.
    model.eval()
    result = {}
    with torch.no_grad():
        for pid in ids:
            profile = profiles[pid]
            total_steps = len(profile.time)
            if total_steps < CHUNK_LEN:
                print(f'ID{pid}: {total_steps} points fewer than CHUNK_LEN={CHUNK_LEN}; skipped per original test rules.')
                continue
            x = torch.tensor(input_scaler.norm(features[pid]), dtype=torch.float32, device=DEVICE)
            target = torch.tensor(target_scaler.norm(profile.target), dtype=torch.float32, device=DEVICE)
            id_predictions = torch.zeros_like(target)
            # Write the measured target into the prediction sequence only at the ID's first point; metrics include this known point per original code.
            id_predictions[0] = target[0]  # As in original code, metrics include this known initial point.
            # Forward runs once per sample point, not once per complete training chunk.
            for t in range(total_steps):
                start, end, init_idx = original_test_window(t)
                enc_window = x[start:end].unsqueeze(0)
                # Take the initial temperature at the point before the window from the already generated prediction array; future measured targets are never used.
                initial = id_predictions[init_idx:init_idx+1].unsqueeze(0)
                prediction, _ = model(enc_window, enc_window, initial)
                # Each round writes only the last row; new outputs for past positions from the current window do not overwrite historical predictions.
                if t > 0:
                    id_predictions[t] = prediction[0, -1]
            predicted = target_scaler.inverse(id_predictions.cpu().numpy())
            if not np.isfinite(predicted).all():
                raise FloatingPointError(f'ID{pid}: non-finite values in neural-network testing.')
            result[pid] = dict(predicted=predicted, actual=profile.target,
                               lptn=lptn_replay(profile, learned_phys))
            print(f'ID{pid}: {total_steps} steps of original growing/sliding-window testing completed.')
    return result


def original_metrics(actual, predicted, model_name, profile_name):
    """Compute MAE/RMSE/MaxAE/NRMSE/NMAE/R2 per node and after flattening three nodes, using original formulas.
    
    Includes known initial-temperature test points; NRMSE/NMAE are normalized by the evaluated group's measured temperature range then multiplied by 100%.
    Zero range uses 1e-5 protection, R2 denominator adds 1e-9, both following original convention.
    ALL_nodes_flattened flattens all three nodes together, not a simple average of three-node R2.
    """
    rows = []
    # First three compute one node each; the fourth flattens all three nodes, restoring the original global metric form.
    for j, name in enumerate((*TARGET_NAMES, 'ALL_nodes_flattened')):
        a, p = (actual[:, j], predicted[:, j]) if j < 3 else (actual.ravel(), predicted.ravel())
        error = p-a
        extent = float(a.max()-a.min())
        extent = extent if extent != 0 else 1e-5
        rmse, mae = float(np.sqrt(np.mean(error**2))), float(np.mean(abs(error)))
        rows.append(dict(model=model_name, profile=profile_name, node=name, samples=len(a),
            MAE_C=mae, RMSE_C=rmse, MaxAE_C=float(abs(error).max()),
            NRMSE_pct=100*rmse/extent, NMAE_pct=100*mae/extent,
            R2=float(1-np.sum(error**2)/(np.sum((a-a.mean())**2)+1e-9))))
    return rows


def print_test_metrics(metric_rows):
    """Print test metrics grouped by evaluation scope and model path without modifying any metric values.

    Input metric_rows is the list of dicts generated by original_metrics and written to test_metrics.csv.
    Each test ID prints two groups, PI-TF and LPTN replay; each group includes three nodes and flattened three-node metrics.
    profile='ALL' means concatenating samples of all valid test IDs before scoring, not averaging per-ID metrics.
    node='ALL_nodes_flattened' means scoring after flattening the three temperature nodes; samples is the flattened element count.
    MAE/RMSE/MaxAE are in degrees C; NRMSE/NMAE are already multiplied by 100 and are not multiplied again when printing.
    Only console decimal places change; CSV keeps original numeric precision; known initial-temperature points are still scored by original formulas.
    """
    print('\nTest evaluation metrics (same computed results as test_metrics.csv)')
    if not metric_rows:
        # E.g. all test IDs skipped for insufficient length: keep original skipping rules, only explain why there is no table this run.
        print('No test evaluation metrics to print: this run has no valid test results.')
        return

    # Node columns use original field names for easy CSV comparison; meanings are explained here, not repeated for each group.
    print('winding=winding, stator=stator, rotor=rotor, ALL_nodes_flattened=all three nodes merged.')
    print('MAE/RMSE/MaxAE units are degrees C; NRMSE/NMAE units are %; R2 is the coefficient of determination.')
    print('ALL is computed after concatenating all valid test IDs; samples is the number of temperature values scored in this row.')
    model_labels = {
        'PI-TF': 'PI-TF (physics-informed Transformer)',
        'LPTN_network_parameter_replay': 'LPTN_network_parameter_replay (fixed network-parameter LPTN replay)',
    }
    # dict preserves metric insertion order, so printing still follows configured test ID order, with ALL last.
    # Grouping is display-only; does not alter the original list, recompute metrics, or affect prediction or training state.
    grouped = {}
    for row in metric_rows:
        grouped.setdefault((row['profile'], row['model']), []).append(row)

    header = (f"{'node':<21} {'samples':>9} {'MAE':>12} {'RMSE':>12} "
              f"{'MaxAE':>12} {'NRMSE':>12} {'NMAE':>12} {'R2':>12}")
    for (profile_name, model_name), rows in grouped.items():
        scope = 'ALL (all valid test IDs merged)' if profile_name == 'ALL' else profile_name
        print(f'\n{scope} | {model_labels.get(model_name, model_name)}')
        print(header)
        for row in rows:
            print(f"{row['node']:<21} {row['samples']:>9d} "
                  f"{row['MAE_C']:>12.4f} {row['RMSE_C']:>12.4f} "
                  f"{row['MaxAE_C']:>12.4f} {row['NRMSE_pct']:>12.4f} "
                  f"{row['NMAE_pct']:>12.4f} {row['R2']:>12.6f}")
    print('\nTest evaluation metrics printing complete.')


# ============================================================================
# 8. Result writing and paper figures
# ============================================================================
def json_write(path, value):
    """Write metadata such as configuration/ranges/data sources as UTF-8 JSON for inspecting this experiment's settings.
    """
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def csv_write(path, rows):
    """Save records with headers using UTF-8 BOM for easy Excel opening; empty records write no file.
    """
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        # New logs add sample-count columns; after resuming old checkpoints old rows lack new fields, so take the ordered union of keys.
        # Missing fields in old rows are left blank, avoiding "contains undeclared fields" errors when writing CSV after resuming.
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_all(out, history, physics_history, results, profiles):
    """Plot from saved training history/test results; no training or re-prediction here.
    
    Saves loss, parameter convergence, cross-ID measured/PI-TF/LPTN/error comparison, and speed/torque operating-condition plots.
    SVG for paper editing, PNG at 600 dpi; width 16 cm, font size 10 pt.
    Chinese labels prefer SimSun, Western/numbers prefer Times New Roman; if fonts are missing, warns and uses available substitutes.
    All four original figure types are retained, plus separate temperature-error and measured/predicted temperature comparison figures, each with three temperature nodes.
    Sample x-axis uses 1, 2, 3, ... N and "Sample index", avoiding mistaking a 0-based index for total sample count.
    Loss and physics parameter convergence x-axis still represents epochs, labeled "Epoch", not mislabeled as sample count.
    Error definition matches the original combined figure: measured temperature minus model-predicted temperature; positive means the model predicts low.
    Plotting parameters only affect display; do not participate in gradient computation or model selection.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    from matplotlib.ticker import MultipleLocator, FormatStrFormatter
    from io import BytesIO

    # Paper Chinese, numbers, and Western text use different preferred fonts; the font list falls back per character glyph availability.
    # Times New Roman draws Western text/numbers preferentially; Chinese characters are provided by SimSun in the list.
    # Does not download fonts from the internet; if SimSun and Times New Roman are properly installed on Windows, they are preferred.
    available = {f.name for f in fontManager.ttflist}
    western_font = 'Times New Roman' if 'Times New Roman' in available else 'DejaVu Serif'
    chinese_candidates = ('SimSun', '\u5b8b\u4f53', 'NSimSun', 'Songti SC', 'STSong',
        'Noto Serif CJK SC', 'Source Han Serif SC', 'Noto Sans CJK SC',
        'Source Han Sans SC', 'Microsoft YaHei', 'WenQuanYi Micro Hei',
        'Droid Sans Fallback', 'Droid Sans Fallback Regular', 'Arial Unicode MS')
    chinese_font = next((name for name in chinese_candidates if name in available), None)
    if western_font != 'Times New Roman' or chinese_font not in ('SimSun', '\u5b8b\u4f53'):
        warnings.warn('Not all of SimSun/Times New Roman were detected; current Chinese font is '
                      f'{chinese_font or "no available Chinese font found"}, Western font is {western_font}. '
                      'For final paper figures, confirm SimSun and Times New Roman are installed on this machine.')
    # svg.fonttype='none' keeps editable text; the computer inserting figures into the paper needs the corresponding fonts.
    # All figures still output 600 dpi PNG and SVG; text size is uniformly 10 pt.
    families = [western_font] + ([chinese_font] if chinese_font else [])
    plt.rcParams.update({'font.family': families, 'font.size': 10,
        'axes.labelsize': 10, 'axes.titlesize': 10, 'xtick.labelsize': 10,
        'ytick.labelsize': 10, 'legend.fontsize': 10, 'axes.unicode_minus': False,
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'savefig.dpi': 600})

    # The label mappings below are display-only; TARGET_NAMES/PHYS_NAMES and CSV fields keep original names and order.
    node_labels = {'winding': 'Winding', 'stator': 'Stator', 'rotor': 'Rotor'}
    parameter_labels = {
        'k_skin': 'Skin-effect coefficient', 'k_s_h': 'Stator hysteresis coeff.', 'k_s_e': 'Stator eddy-current coeff.',
        'k_r_h': 'Rotor hysteresis coeff.', 'k_r_e': 'Rotor eddy-current coeff.', 'k_r_wind': 'Windage-loss coefficient',
        'k_gap': 'Air-gap correction coefficient', 'Cw': 'Winding heat capacity', 'Cs': 'Stator heat capacity',
        'Cr': 'Rotor heat capacity', 'Ch': 'Housing heat capacity', 'Gsw': 'Winding-stator conductance',
        'Gsh': 'Stator-housing conductance', 'Gsr0': 'Stator-rotor base conductance',
        'Gra': 'Rotor-ambient conductance', 'Gah': 'Housing-ambient conductance'}

    def save(fig, name):
        """Keep original file names and dual-format output; new figures use new file names and do not overwrite original figure categories."""
        # Chinese y-axis titles and twin-axis numbers need margins to avoid clipped text at paper figure edges.
        fig.tight_layout(pad=1.2, h_pad=1.1)
        fig.savefig(out/(name+'.svg'))
        # Encode PNG in memory first, then write to file, avoiding readers seeing an incompletely encoded PNG.
        with BytesIO() as encoded_png:
            fig.savefig(encoded_png, format='png', dpi=600)
            (out/(name+'.png')).write_bytes(encoded_png.getvalue())
        plt.close(fig)

    # Original figure 1: loss curves, three subplots sharing the x-axis.
    fig, axes = plt.subplots(
        3, 1, sharex=True, figsize=(16/2.54, 14/2.54)
    )

    for ax, key, label in zip(
        axes,
        ('loss', 'data_loss', 'physics_loss'),
        ('Total loss', 'Data loss', 'Physics loss')
    ):
        ax.plot(
            [h['epoch'] for h in history],
            [h[key] for h in history],
            lw=.8
        )
        ax.set_ylabel(label)
        ax.grid(True, alpha=.25)

    # First two subplots hide only x-axis numbers, keeping tick positions and grid.
    for ax in axes[:-1]:
        ax.tick_params(axis='x', which='both', labelbottom=False)

    # Only the last subplot shows x-axis numbers and label.
    axes[-1].set_xlabel('Epoch')
    axes[-1].tick_params(axis='x', which='both', labelbottom=True)

    save(fig, 'loss_curves')

    # Original figure 2: parameter convergence. Only displays change here; unit-restoring formulas for heat capacity/conductance are unchanged.
    # physics_history records each epoch's last-batch parameters per original code, not an independent experimental calibration curve.
    data = np.asarray(physics_history)
    fig, axes = plt.subplots(3, 1, figsize=(16/2.54, 18/2.54))
    for ax, indices, scale, ylabel in zip(axes, (range(7), range(7, 11), range(11, 16)),
                                         (1, BASE_C, BASE_G), ('Per-unit coeff.', 'Heat capacity/(J/K)', 'Conductance/(W/K)')):
        for i in indices:
            ax.plot(range(1, len(data)+1), data[:, i]*scale,
                    label=parameter_labels.get(PHYS_NAMES[i], PHYS_NAMES[i]), lw=.7)
        ax.set(xlabel='Epoch', ylabel=ylabel)
        # First 7 items have many labels, fixed at 3 columns; conductance names are longer so use 2 columns, keeping 10 pt text readable.
        ax.legend(ncol=3 if len(indices) == 7 else 2, frameon=False)
        ax.grid(alpha=.25)
    save(fig, 'physics_parameters_convergence')
    if not results:
        # Follow original handling when there are no valid test results; do not generate temperature figures without measured basis.
        return

    ordered = list(results)
    # Cross-ID concatenation here is display-only; training/test initial values were never chained across IDs.
    actual = np.concatenate([results[i]['actual'] for i in ordered])
    estimated = np.concatenate([results[i]['predicted'] for i in ordered])
    lptn = np.concatenate([results[i]['lptn'][:, :3] for i in ordered])
    boundaries = np.cumsum([len(results[i]['actual']) for i in ordered])
    # One row is one sampling instant: display cumulative sample index starting from 1; prediction and measured arrays themselves are unchanged.
    samples = np.arange(1, len(actual)+1)
    errors = actual-estimated  # Keep original combined figure error direction: measured minus predicted, not absolute error.

    def sample_axis(ax):
        """Uniform sample x-axis and ID boundaries; thin dotted lines are only condition boundaries, not predicted temperature curves."""
        for boundary in boundaries[:-1]:
            # The previous ID's last sample is boundary; the next ID starts at boundary+1; the divider is placed between them.
            ax.axvline(boundary+.5, ls=':', color='0.45', alpha=.65, lw=.6)
        ax.margins(x=0)
        ax.grid(alpha=.25)

    # Original figure 3: keep measured, neural-network prediction, LPTN replay, and error fill displays.
    # Uses line styles consistent with the new comparison figure: measured dashed, model prediction solid.
    fig, axes = plt.subplots(3, 1, figsize=(16/2.54, 18/2.54), sharex=True)
    for j, ax in enumerate(axes):
        ax.plot(samples, actual[:, j], '--', color='black', lw=.8, label='Measured temperature')
        ax.plot(samples, estimated[:, j], '-', color='royalblue', lw=.8, label='Model-predicted temperature')
        ax.plot(samples, lptn[:, j], '-', color='firebrick', lw=.7, label='Thermal-network replay temperature')
        ax.fill_between(samples, errors[:, j], color='orange', alpha=.3, label='Measured minus predicted error')
        ax.set(title=node_labels[TARGET_NAMES[j]]+' temperature', ylabel='Temperature / deg C')
        sample_axis(ax)
    axes[0].legend(ncol=2, frameon=False)
    axes[-1].set_xlabel('Sample index')
    save(fig, 'test_relay_evaluation')

    # Original figure 4: keep speed/torque twin-axis condition curves; x-axis uses the same cumulative sample index as temperature figures.
    raw = np.concatenate([profiles[i].raw for i in ordered])
    fig, left = plt.subplots(figsize=(16/2.54, 6.6/2.54))
    right = left.twinx()
    a = left.plot(samples, raw[:, 0], color='tab:blue', lw=.7, label='Speed')
    b = right.plot(samples, raw[:, 1], color='tab:red', lw=.7, label='Torque')
    left.set(xlabel='Sample index', ylabel='Speed / (r/min)')
    right.set_ylabel('Torque / (N·m)')
    sample_axis(left)
    left.legend(a+b, [line.get_label() for line in a+b], frameon=False, ncol=2)
    save(fig, 'test_operating_conditions')

    # New large figure 1: shows only three-node temperature error, not sharing y-axis with absolute temperature, for easier paper reading.
    # Error curves are all solid; zero-error reference and ID-boundary dotted lines are auxiliary only.
    # The three plot areas have the same width and height, each with its own y-axis; different tick steps do not change subplot size.
    fig, axes = plt.subplots(3, 1, figsize=(16/2.54, 18/2.54), sharex=True,
                             gridspec_kw={'height_ratios': (1, 1, 1)})
    error_tick_steps = {'winding': 2.0, 'stator': 1.0, 'rotor': .5}
    for j, ax in enumerate(axes):
        ax.plot(samples, errors[:, j], '-', color='royalblue', lw=.8, label='Measured - predicted temperature')
        ax.axhline(0, color='0.4', ls=':', lw=.6)
        ax.set(title=node_labels[TARGET_NAMES[j]]+' temperature error', ylabel='Error / deg C')
        # Fixed major ticks: winding 2 C, stator 1 C, rotor 0.5 C, instead of letting Matplotlib change the step automatically.
        # Y-axis range expands automatically to an integer multiple of the tick step based on this node's real error, keeping all errors and the zero line.
        step = error_tick_steps[TARGET_NAMES[j]]
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f' if step < 1 else '%.0f'))
        limit = max(step, math.ceil(float(np.max(np.abs(errors[:, j])))/step)*step)
        ax.set_ylim(-limit, limit)
        ax.set_aspect('auto')  # Do not force equal aspect by data units; ensures the three plot areas have the same size.
        sample_axis(ax)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel('Sample index')
    save(fig, 'test_temperature_error')

    # New large figure 2: compare only measured and model prediction; LPTN replay remains in the original combined figure.
    # Measured temperature is black dashed, model prediction blue solid; one subplot per node.
    fig, axes = plt.subplots(3, 1, figsize=(16/2.54, 18/2.54), sharex=True)
    for j, ax in enumerate(axes):
        ax.plot(samples, actual[:, j], '--', color='black', lw=.9, label='Measured temperature')
        ax.plot(samples, estimated[:, j], '-', color='royalblue', lw=.8, label='Model-predicted temperature')
        ax.set(title=node_labels[TARGET_NAMES[j]]+' temperature comparison', ylabel='Temperature / deg C')
        sample_axis(ax)
    axes[0].legend(frameon=False, ncol=2)
    axes[-1].set_xlabel('Sample index')
    save(fig, 'test_temperature_comparison')


# ============================================================================
# 9. Checkpoints, all-ID data check, and synthetic self-test
# ============================================================================
def load_checkpoint(path):
    """Read a checkpoint saved by this program for this version, including model, optimizer, and random states.
    
    weights_only=False restores the complete object; the version tag distinguishes previous protocol models.
    This version adds three decoder initial-temperature input columns; dec_input_linear.weight changes from (H,26) to (H,29).
    Old-structure model and optimizer states cannot be restored directly; last.pt generated by this version can be fully restored by the original flow.
    """
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('model_version') != MODEL_VERSION:
        raise ValueError('Please use a checkpoint from this direct-initial-temperature version; the original 26-dim decoder cannot be restored directly into this 29-dim structure; retrain.')
    return saved


def read_all_profiles():
    """Check duplicates within each ID list, directories, and basic settings, then read all selected IDs.
    
    Does not assign IDs automatically; roles of TRAIN/VAL/TEST are determined by control-panel lists.
    Does not check overlap among train/validation/test; the same ID may appear in lists of different stages.
    Within each ID, data pair by sample index with fixed 0.5 s relative time; original MAT timestamp errors are not checked.
    Normalization fit receives only the training list: IDs only in the test list do not participate in fit; overlapping IDs are used as training IDs.
    """
    # Sets are used only to check duplicates within each list, not overlap among the three lists.
    groups = [set(v) for v in (TRAIN_PROFILES, VAL_PROFILES, TEST_PROFILES)]
    if not TRAIN_PROFILES or not TEST_PROFILES:
        raise ValueError('Train/test IDs cannot be empty.')
    if any(len(a) != len(b) for a, b in zip((TRAIN_PROFILES, VAL_PROFILES, TEST_PROFILES), groups)):
        raise ValueError('Duplicate values in ID sets.')
    if CHUNK_LEN < 3 or EPOCHS < 1 or SAVE_EVERY < 1:
        raise ValueError('CHUNK_LEN must be at least 3; EPOCHS/SAVE_EVERY at least 1.')
    if not np.isfinite(PHYSICAL_DT) or PHYSICAL_DT <= 0:
        raise ValueError('PHYSICAL_DT must be a finite positive number; fixed at 0.5 s in this experiment.')
    if not Path(DATASET_DIR).is_dir():
        raise FileNotFoundError(f'Data directory does not exist: {DATASET_DIR}')
    # Overlapping IDs are read only once to avoid duplicate file I/O; training, validation, and testing still run per their own lists.
    ids = list(dict.fromkeys(TRAIN_PROFILES+VAL_PROFILES+TEST_PROFILES))
    profiles = {i: read_profile(Path(DATASET_DIR), i, get_config()) for i in ids}
    return profiles


def self_test():
    """Synthetic-array self-test: original energy balance/indexing/Ch and Gah gradients, plus direct initial-temperature dimensions and gradients.
    
    Does not read experimental data or run full training; passing the self-test does not prove measured estimation accuracy.
    """
    require_torch()
    temperature = np.array([[60., 50., 40., 30.]])
    raw = np.array([[0., 0., 0., 0., 30., 25.]])
    physical = .5*(np.asarray(PHYS_MIN)+np.asarray(PHYS_MAX))[None, :]
    rate = heat_rhs(temperature, raw, physical)
    _, cap, g, _ = heat_terms(temperature, raw, physical)
    expected = g[:, 3]*(25-40)+g[:, 4]*(25-30)
    np.testing.assert_allclose((rate*cap).sum(-1), expected)
    assert full_chunk_ranges(CHUNK_LEN*2+3) == [(0, CHUNK_LEN), (CHUNK_LEN, CHUNK_LEN*2)]
    assert original_test_window(CHUNK_LEN) == (1, CHUNK_LEN+1, 0)
    # Fix measured housing trajectory to confirm Ch/Gah directly participate in the fourth residual, not only connected to the decoder.
    p = torch.tensor(np.tile(physical, (1, 3, 1)), dtype=torch.float32, requires_grad=True)
    t = torch.tensor([[[50., 45., 38., 30.], [50., 45., 38., 30.03], [50., 45., 38., 30.05]]])
    u = torch.zeros(1, 3, 6)
    u[..., 4], u[..., 5] = t[..., 3], 25.
    physics_residuals(p, u, t)[..., 3].square().mean().backward()
    for name in ('Ch', 'Gah'):
        assert p.grad[..., PHYS_NAMES.index(name)].abs().sum() > 0
    # Added small-network check: checks only the new direct path, without removing the original physical self-test above.
    # Uses CPU, 16-dim hidden width, and a short sequence to control cost; no dataset read needed.
    model = Stateful_Transformer_PGLT(13, 10, 16, 3, PHYS_HEAD_DIM, TEMP_HEAD_DIM).eval()
    assert model.enc_input_linear.in_features == 13
    assert model.dec_input_linear.in_features == 29
    enc_x = torch.randn(2, 5, 10)
    env_x = enc_x.clone()
    initial = torch.tensor([[[.1, .2, .3]], [[-.4, .15, .25]]])
    encoder_seen, decoder_seen = [], []
    # Forward pre-hooks only copy inputs for checks; append returns None and does not modify tensors actually fed to the network.
    enc_hook = model.enc_input_linear.register_forward_pre_hook(
        lambda module, args: encoder_seen.append(args[0].detach().clone()))
    dec_hook = model.dec_input_linear.register_forward_pre_hook(
        lambda module, args: decoder_seen.append(args[0].detach().clone()))
    try:
        prediction, params = model(enc_x, env_x, initial)
    finally:
        enc_hook.remove()
        dec_hook.remove()
    expanded = initial.expand(-1, enc_x.size(1), -1)
    torch.testing.assert_close(encoder_seen[0][..., -3:], expanded)
    torch.testing.assert_close(decoder_seen[0][..., -3:], expanded)
    torch.testing.assert_close(decoder_seen[0][..., :PHYS_PARAM_DIM], params.detach())
    torch.testing.assert_close(decoder_seen[0][..., PHYS_PARAM_DIM:-3], env_x)
    assert prediction.shape == (2, 5, 3) and params.shape == (2, 5, PHYS_PARAM_DIM)
    assert torch.isfinite(prediction).all() and torch.isfinite(params).all()
    # Verify the three new weight columns indeed participate in temperature backpropagation, not just logging initial temperature.
    prediction.square().mean().backward()
    direct_gradient = model.dec_input_linear.weight.grad[:, -3:]
    assert torch.isfinite(direct_gradient).all() and direct_gradient.abs().sum() > 0
    print('Self-test passed: encoder 13-dim/decoder 29-dim direct initial-temperature input, input column order, and new weight gradients; '
          'original four-node energy conservation, chunk/sliding-window indices, and Ch/Gah direct gradient checks all retained.')


# ============================================================================
# 10. Real launch point: main above is called only after all function/class definitions are complete
# ============================================================================
if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, FloatingPointError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
