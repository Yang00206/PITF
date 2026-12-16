# -*- coding: utf-8 -*-
"""
SRM unified model training (target domain for cross-motor transfer)
================================================================
Trains UnifiedPI_TF(n_phys=16) on the SRM dataset, reusing the data pipeline / physics loss /
evaluation functions of the SRM script, but:
  · removes Kendall uncertainty weighting (log_vars) and uses fixed equal weights instead;
  · supports --load-shared to load the PMSM-pretrained shared-layer weights (core of the transfer experiment).

Usage:
  # SRM training from scratch (baseline)
  python train_srm_unified.py
  # Transfer: load PMSM shared-layer weights
  python train_srm_unified.py --load-shared ../pmsm/transfer_results/pmsm_unified.pt
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # cuBLAS determinism
import sys
import argparse
import time
import numpy as np
import torch
import torch.nn as nn

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_srm_uncertainty_transformer_V2 as srm          # reuse data pipeline / physics loss / evaluation
from unified_model import UnifiedPI_TF

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'transfer_results')
os.makedirs(OUT, exist_ok=True)

NODES = ['winding', 'stator', 'rotor']


def data_loss_equal(predictions, targets, initial, target_scaler):
    """Fixed equal-weight data loss (removes Kendall log_vars): direct sum of three-node MSE + smoothness + IC."""
    scales = target_scaler.scales(predictions.device)
    error = (predictions.float() - targets) * scales
    mse = error.square().mean((0, 1)).sum()
    ic = ((predictions[:, :1].float() - initial) * scales).square().mean()
    delta = predictions.float() * scales
    first = (delta[:, 1:] - delta[:, :-1]) / srm.PHYSICAL_DT
    second = (delta[:, 2:] - 2 * delta[:, 1:-1] + delta[:, :-2]) / srm.PHYSICAL_DT ** 2
    smooth = first.abs().mean() / 3 + second.abs().mean() / 3
    return mse + srm.GAMMA_DATA_SMOOTH * smooth + srm.DATA_IC * ic


def compute_metrics(actual, predicted):
    """actual/predicted are (N,3); returns a dict of per-node + global metrics."""
    out = {}
    for j, name in enumerate(NODES):
        err = predicted[:, j] - actual[:, j]
        out[name] = dict(
            MAE=float(np.mean(np.abs(err))),
            RMSE=float(np.sqrt(np.mean(err ** 2))),
            R2=float(1 - np.sum(err ** 2) / (np.sum((actual[:, j] - actual[:, j].mean()) ** 2) + 1e-9)))
    err_all = predicted.ravel() - actual.ravel()
    out['global'] = dict(
        MAE=float(np.mean(np.abs(err_all))),
        RMSE=float(np.sqrt(np.mean(err_all ** 2))),
        R2=float(1 - np.sum(err_all ** 2) / (np.sum((actual.ravel() - actual.ravel().mean()) ** 2) + 1e-9)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--load-shared', type=str, default=None, help='Path to the PMSM unified model checkpoint')
    ap.add_argument('--epochs', type=int, default=700)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--tag', type=str, default='from_scratch')
    ap.add_argument('--train-frac', type=float, default=1.0, help='Fraction of SRM training profiles used (data-efficiency experiment)')
    args = ap.parse_args()

    # ---- Data pipeline (reuses SRM script) ----
    srm.seed_everything(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    profiles = srm.read_all_profiles()
    features = {pid: srm.make_features(p) for pid, p in profiles.items()}
    # Data efficiency: take the first k sorted training profiles by fraction; scalers are fitted on this subset only
    import math
    _all_train = sorted(srm.TRAIN_PROFILES)
    _k = max(1, math.ceil(args.train_frac * len(_all_train)))
    train_ids = _all_train[:_k]
    print(f'[data-efficiency] train_frac={args.train_frac} -> {len(train_ids)}/{len(_all_train)} profiles: {train_ids}')
    input_scaler = srm.MinMax.fit([features[i] for i in train_ids])
    target_scaler = srm.MinMax.fit([profiles[i].target for i in train_ids])

    train_profiles_data = []
    used_ids = []
    for pid in train_ids:
        x = torch.tensor(input_scaler.norm(features[pid]), dtype=torch.float32, device=DEVICE)
        y = torch.tensor(target_scaler.norm(profiles[pid].target), dtype=torch.float32, device=DEVICE)
        chunks = [dict(enc=x[a:b], env=x[a:b], tgt=y[a:b]) for a, b in srm.full_chunk_ranges(len(x))]
        if chunks:
            train_profiles_data.append(chunks)
            used_ids.append(pid)

    # ---- Unified model ----
    model = UnifiedPI_TF(n_phys=16, phys_min=srm.PHYS_MIN, phys_max=srm.PHYS_MAX).to(DEVICE)
    print(f'\nUnified model: n_phys=16 | shared params={model.n_shared_params()} | specific params={model.n_specific_params()}')

    # ---- Transfer: load PMSM shared-layer weights ----
    if args.load_shared:
        ckpt = torch.load(args.load_shared, map_location=DEVICE)
        model.load_shared_weights(ckpt['shared_state'])
        print(f'Loaded PMSM shared-layer weights: {args.load_shared}')
        print(f'  source-domain n_phys={ckpt.get("n_phys")}, source-domain MAE={ckpt.get("metrics", {}).get("Original", {}).get("MAE", "?")}')

    optimizer = torch.optim.Adam(model.parameters(), lr=srm.LEARNING_RATE, weight_decay=srm.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=srm.ETA_MIN)
    scaler = torch.cuda.amp.GradScaler(enabled=(srm.USE_AMP and DEVICE.type == 'cuda'))

    # ---- Training loop (fixed equal weights, no log_vars) ----
    physics_history = []
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        current_T_inits = [chunks[0]['tgt'][:1] for chunks in train_profiles_data]
        max_chunks = max(map(len, train_profiles_data))
        totals = np.zeros(3)
        batch_counter = 0
        phys_params = None

        for c_idx in range(max_chunks):
            batch_enc, batch_env, batch_tgt, batch_init, valid_idx = [], [], [], [], []
            for prof_idx, chunks in enumerate(train_profiles_data):
                if c_idx < len(chunks):
                    batch_enc.append(chunks[c_idx]['enc'])
                    batch_env.append(chunks[c_idx]['env'])
                    batch_tgt.append(chunks[c_idx]['tgt'])
                    batch_init.append(current_T_inits[prof_idx])
                    valid_idx.append(prof_idx)
            if not batch_enc:
                break

            enc = torch.stack(batch_enc); env = torch.stack(batch_env)
            tgt = torch.stack(batch_tgt); tinit = torch.stack(batch_init)

            with torch.autocast(device_type=DEVICE.type, enabled=(srm.USE_AMP and DEVICE.type == 'cuda')):
                temp_preds, phys_params = model(enc, env, tinit)
            with torch.no_grad():
                for row, prof_idx in enumerate(valid_idx):
                    current_T_inits[prof_idx] = temp_preds[row, -1:].detach()

            loss_data = data_loss_equal(temp_preds, tgt, tinit, target_scaler)
            raw_phy, smooth_phy = srm.physics_loss_function(
                phys_params, enc, env, temp_preds, input_scaler, target_scaler)
            loss_phy = raw_phy + srm.BETA_PHY_SMOOTH * smooth_phy
            total = loss_data + loss_phy  # fixed equal weights

            optimizer.zero_grad()
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            totals += [total.item(), loss_data.item(), loss_phy.item()]
            batch_counter += 1

        scheduler.step()
        if phys_params is not None:
            physics_history.append(phys_params.mean(dim=(0, 1)).detach().cpu().numpy())

        if (epoch + 1) % 20 == 0:
            el = time.time() - t0
            print(f'Epoch {epoch+1:4d}/{args.epochs} | total {totals[0]/max(1,batch_counter):.5g} '
                  f'(data {totals[1]/max(1,batch_counter):.5g}, phy {totals[2]/max(1,batch_counter):.5g}) | {el:.0f}s')

    # ---- Evaluation ----
    learned_phys = physics_history[-1] if physics_history else None
    print('\n' + '=' * 60)
    print(f'SRM unified model test evaluation ({args.tag})')
    print('=' * 60)
    all_actual, all_pred = [], []
    for pid in srm.TEST_PROFILES:
        res = srm.evaluate_and_plot_relay(model, profiles, [pid], features,
                                          input_scaler, target_scaler, learned_phys)
        if pid in res:
            all_actual.append(res[pid]['actual'])
            all_pred.append(res[pid]['predicted'])
    if all_actual:
        m = compute_metrics(np.concatenate(all_actual), np.concatenate(all_pred))
        for name in NODES + ['global']:
            print(f'[{name:8s}] MAE={m[name]["MAE"]:.3f}℃ | RMSE={m[name]["RMSE"]:.3f}℃ | R²={m[name]["R2"]:.4f}')
        # ---- Data-efficiency summary (fraction × method × seed) ----
        method = 'transfer' if args.load_shared else 'from_scratch'
        _p = os.path.join(OUT, 'data_efficiency.csv')
        _new = not os.path.exists(_p)
        import csv as _csv
        with open(_p, 'a', newline='', encoding='utf-8-sig') as _f:
            _w = _csv.writer(_f)
            if _new:
                _w.writerow(['train_frac', 'n_train', 'method', 'seed', 'MAE_global',
                             'MAE_W', 'MAE_S', 'MAE_R', 'RMSE_global', 'R2_global'])
            _w.writerow([args.train_frac, len(used_ids), method, args.seed,
                         m['global']['MAE'], m['winding']['MAE'], m['stator']['MAE'], m['rotor']['MAE'],
                         m['global']['RMSE'], m['global']['R2']])

    # ---- Save ----
    ckpt = {
        'tag': args.tag,
        'epochs': args.epochs,
        'n_phys': 16,
        'load_shared_from': args.load_shared,
        'model_state': model.state_dict(),
        'shared_state': model.shared_state_dict(),
        'phys_min': srm.PHYS_MIN,
        'phys_max': srm.PHYS_MAX,
        'metrics': m if all_actual else None,
    }
    path = os.path.join(OUT, f'srm_unified_{args.tag}.pt')
    torch.save(ckpt, path)
    print(f'\nCheckpoint saved: {path}')


if __name__ == '__main__':
    main()
