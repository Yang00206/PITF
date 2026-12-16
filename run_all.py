#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convenience runner for the PI-TF reproduction pipeline.

Usage:
    python run_all.py --stage all
    python run_all.py --stage pmsm_main
    python run_all.py --stage ablation --seeds 2026 2027 2028
Available stages: pmsm_main, ablation, uncertainty, identifiability, efficiency, transfer, all

Each stage calls the corresponding script in code/pmsm or code/srm with the
arguments reported in README.md. Training is deterministic for fixed seeds.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PMSM = os.path.join(ROOT, 'code', 'pmsm')
SRM = os.path.join(ROOT, 'code', 'srm')


def run(cmd, cwd):
    print('\n>>> ' + ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all',
                    choices=['all', 'pmsm_main', 'ablation', 'uncertainty',
                             'identifiability', 'efficiency', 'transfer'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027, 2028])
    ap.add_argument('--epochs', type=int, default=1200)
    ap.add_argument('--srm-epochs', type=int, default=700)
    args = ap.parse_args()
    py = sys.executable

    stages = (['pmsm_main', 'ablation', 'uncertainty', 'identifiability',
               'efficiency', 'transfer'] if args.stage == 'all' else [args.stage])

    for st in stages:
        if st == 'pmsm_main':
            run([py, 'main_lightweight_newtest.py'], PMSM)

        elif st == 'ablation':
            variants = ['transformer_only', 'transformer_conventional',
                        'transformer_reconstructed', 'pitf_no_uncertainty']
            for v in variants:
                for s in args.seeds:
                    run([py, 'ablation_study.py', '--variant', v, '--seed', str(s),
                         '--split', 'original', '--epochs', str(args.epochs), '--phys-n', '13'], PMSM)

        elif st == 'uncertainty':
            for s in args.seeds:
                run([py, 'dpiu_uncertainty.py', '--seed', str(s), '--epochs', str(args.epochs),
                     '--split', 'original', '--phys-n', '13'], PMSM)
            run([py, 'clip_c1_export_and_coverage.py'], PMSM)

        elif st == 'identifiability':
            run([py, 'params_identifiability.py'], PMSM)
            run([py, 'plot_identifiability_3seed_bars.py'], PMSM)

        elif st == 'efficiency':
            run([py, 'efficiency_table.py', '--latency'], PMSM)

        elif st == 'transfer':
            run([py, 'train_pmsm_unified.py'], PMSM)
            shared = os.path.join(PMSM, 'transfer_results', 'pmsm_unified.pt')
            for s in args.seeds:
                run([py, 'train_srm_unified.py', '--seed', str(s), '--epochs', str(args.srm_epochs),
                     '--tag', f'from_scratch_s{s}'], SRM)
                run([py, 'train_srm_unified.py', '--seed', str(s), '--epochs', str(args.srm_epochs),
                     '--tag', f'transfer_s{s}', '--load-shared', shared], SRM)


if __name__ == '__main__':
    main()
