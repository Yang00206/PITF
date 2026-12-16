# -*- coding: utf-8 -*-
"""Pure-physics LPTN replay from the learned parameters of the trained PI-TF,
for all seeds and for the Original / CompleteUnseen (generalization) split.
Reproduces the 'LPTN' row of the paper's comparison table.
"""
import os, sys, argparse, time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ablation_study as abl
base = abl.base
DEVICE = base.DEVICE
OUT = os.path.join(HERE, 'results_lptn_replay')
os.makedirs(OUT, exist_ok=True)
NODES = ['Winding', 'Stator', 'Rotor']


def build_model():
    cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']
    pcfg = abl.phys_cfg(13)
    return abl.AblationTransformer(
        enc_in_dim=13, env_in_dim=10, hidden_dim=base.HIDDEN_DIM, output_dim=3,
        phys_head_dim=pcfg['phys_head_dim'], temp_head_dim=pcfg['temp_head_dim'],
        physics_source=cfg['source'], physics_inject=cfg['inject'],
        n_phys=13, dec_ffn=pcfg['dec_ffn'],
        min_bounds=pcfg['min_bounds'], max_bounds=pcfg['max_bounds']).to(DEVICE)


def reproduce_learned_phys(model, train_profiles_data):
    """Replicate hist['phys_params'][-1] of ablation_study.train_variant:
    mean of the physics head output over the last training batch (last chunk
    index) of the training loop, computed without gradient."""
    model.eval()
    with torch.no_grad():
        current_T_inits = [pc[0]['tgt'][0:1, :].to(DEVICE) for pc in train_profiles_data]
        max_chunks = max(len(pc) for pc in train_profiles_data)
        last = None
        for c_idx in range(max_chunks):
            batch_enc, batch_env, batch_Tinit, valid = [], [], [], []
            for pi, pc in enumerate(train_profiles_data):
                if c_idx < len(pc):
                    batch_enc.append(pc[c_idx]['enc']); batch_env.append(pc[c_idx]['env'])
                    batch_Tinit.append(current_T_inits[pi]); valid.append(pi)
            if not batch_enc:
                break
            enc = torch.stack(batch_enc).to(DEVICE)
            env = torch.stack(batch_env).to(DEVICE)
            T_init = torch.stack(batch_Tinit).to(DEVICE)
            temp_preds, phys_params = model(enc, env, T_init)
            for j, pi in enumerate(valid):
                current_T_inits[pi] = temp_preds[j, -1:, :].detach()
            last = phys_params.mean(dim=(0, 1)).detach().cpu().numpy()
    return last


def denorm(arr, gmin_tgt, gmax_tgt, tgt_cols):
    out = np.zeros_like(arr)
    for j, c in enumerate(tgt_cols):
        r = gmax_tgt[c] - gmin_tgt[c]
        out[:, j] = (arr[:, j] * 0.5 + 0.5) * r + gmin_tgt[c]
    return out


def metrics(true_real, pred_real):
    e = pred_real - true_real
    mae = np.mean(np.abs(e), axis=0)
    rmse = np.sqrt(np.mean(e ** 2, axis=0))
    rng = true_real.max(axis=0) - true_real.min(axis=0)
    r2 = 1 - np.sum(e ** 2, axis=0) / np.sum((true_real - true_real.mean(axis=0)) ** 2, axis=0)
    rows = []
    for j, n in enumerate(NODES):
        rows.append(dict(Node=n, MAE=mae[j], RMSE=rmse[j], NMAE=mae[j] / rng[j] * 100,
                         NRMSE=rmse[j] / rng[j] * 100, R2=r2[j]))
    ef = e.ravel(); tf = true_real.ravel()
    rg = tf.max() - tf.min()
    rows.append(dict(Node='Global', MAE=np.mean(np.abs(ef)), RMSE=np.sqrt(np.mean(ef ** 2)),
                     NMAE=np.mean(np.abs(ef)) / rg * 100,
                     NRMSE=np.sqrt(np.mean(ef ** 2)) / rg * 100,
                     R2=1 - np.sum(ef ** 2) / np.sum((tf - tf.mean()) ** 2)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['original', 'generalization'], default='original')
    ap.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027, 2028])
    ap.add_argument('--epochs', type=int, default=1200)
    ap.add_argument('--retrain', action='store_true')
    args = ap.parse_args()

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    all_rows = []
    for seed in args.seeds:
        base.seed_everything(seed=seed)
        (df_norm, train_profiles_data, train_profiles, VAL_PROFILES, TEST_PROFILES, TEST_SPLITS,
         enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt) = abl.prepare_data(args.split)

        ckpt = os.path.join(OUT, f'accuracy_{args.split}_s{seed}.pt')
        model = build_model()
        src_ckpt = os.path.join(HERE, 'results_dpiu', f'dpiu_accuracy_original_s{seed}.pt')
        if args.split == 'original' and os.path.exists(src_ckpt) and not args.retrain:
            model.load_state_dict(torch.load(src_ckpt, map_location=DEVICE))
            print(f'[seed {seed}] loaded {src_ckpt}', flush=True)
        elif os.path.exists(ckpt) and not args.retrain:
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
            print(f'[seed {seed}] loaded {ckpt}', flush=True)
        else:
            print(f'[seed {seed}] training {args.epochs} epochs on split={args.split} ...', flush=True)
            cfg = abl.VARIANT_CONFIGS['pitf_no_uncertainty']
            pcfg = abl.phys_cfg(13)
            abl.train_variant(cfg, model, train_profiles_data, VAL_PROFILES, df_norm,
                              enc_cols, env_cols, tgt_cols, gmin_in, gmax_in, gmin_tgt, gmax_tgt,
                              args.epochs, phys_n=13, data_ic=pcfg['data_ic'])
            torch.save(model.state_dict(), ckpt)
            print(f'[seed {seed}] saved {ckpt}', flush=True)
        for p in model.parameters():
            p.requires_grad_(False)

        learned_phys = reproduce_learned_phys(model, train_profiles_data)
        for split_name, split_profiles in TEST_SPLITS.items():
            if args.split == 'generalization' and split_name != 'CompleteUnseen':
                continue   # only CompleteUnseen is reported in the table
            true_n, pred_n, lptn_real, idl = abl.evaluate_relay(
                model, df_norm, split_profiles, enc_cols, env_cols, tgt_cols,
                gmin_in, gmax_in, gmin_tgt, gmax_tgt, learned_phys, n_phys=13)
            if true_n is None:
                continue
            true_r = denorm(true_n, gmin_tgt, gmax_tgt, tgt_cols)
            pred_r = denorm(pred_n, gmin_tgt, gmax_tgt, tgt_cols)
            for model_name, pred in [('PI-TF', pred_r), ('LPTN', lptn_real)]:
                m = metrics(true_r, pred)
                m['Model'] = model_name
                m['Split'] = split_name
                m['Seed'] = seed
                all_rows.append(m)
                if model_name == 'PI-TF':
                    print(f'[seed {seed}] {split_name} PI-TF: ' + ' '.join(
                        f"{r.Node}=MAE {r.MAE:.2f}/RMSE {r.RMSE:.2f}" for r in m.itertuples()), flush=True)
                else:
                    print(f'[seed {seed}] {split_name} LPTN : ' + ' '.join(
                        f"{r.Node}=MAE {r.MAE:.2f}/RMSE {r.RMSE:.2f}" for r in m.itertuples()), flush=True)

    df = pd.concat(all_rows, ignore_index=True)
    df.to_csv(os.path.join(OUT, f'lptn_replay_{args.split}.csv'), index=False)
    print('\n=== summary (mean over seeds) ===')
    print(df.groupby(['Split', 'Model', 'Node'])[['MAE', 'RMSE', 'NMAE', 'NRMSE', 'R2']].mean().round(4).to_string())
    print('saved', os.path.join(OUT, f'lptn_replay_{args.split}.csv'))


if __name__ == '__main__':
    main()
