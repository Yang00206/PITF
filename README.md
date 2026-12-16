# PI-TF: An Uncertainty-Aware Physics-Informed Transformer Framework for PMSM Temperature Estimation

<!-- After creating the Zenodo release, add the DOI badge here:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

This repository contains the code and the switched reluctance motor (SRM) operating-condition
data used in the paper. All scripts are self-contained and can be run with `python` after
installing the requirements. The code is released under the MIT License (see `LICENSE`).

## Folder layout

```
PITF/
├── README.md
├── LICENSE                           # MIT License
├── CITATION.cff                      # citation metadata (GitHub "Cite this repository")
├── .zenodo.json                      # Zenodo archival metadata
├── requirements.txt
├── run_all.py                        # optional stage runner (python run_all.py --stage all)
├── code/
│   ├── pmsm/                         # PMSM experiments (main results, uncertainty, ablation, etc.)
│   │   ├── dataset/                  # place the public PMSM dataset here (see below)
│   │   ├── main_lightweight_newtest.py
│   │   ├── ablation_study.py
│   │   ├── baselines.py
│   │   ├── dpiu_uncertainty.py
│   │   ├── dpiu_conformal.py
│   │   ├── coverage_3seed.py
│   │   ├── coverage_3seed_randomsplit.py
│   │   ├── clip_c1_export_and_coverage.py
│   │   ├── export_interval_randomsplit.py
│   │   ├── params_identifiability.py
│   │   ├── plot_physics_pmsm.py
│   │   ├── plot_identifiability_3seed_bars.py
│   │   ├── gradient_polarization_evidence.py
│   │   ├── efficiency_table.py
│   │   ├── train_pmsm_unified.py          # 3-node, 14-param PMSM unified source model (paper transfer)
│   │   ├── train_pmsm_unified_4node.py    # optional 4-node, 16-param variant
│   │   ├── reverse_transfer_pilot.py
│   │   └── unified_model.py
│   └── srm/                          # SRM (switched reluctance motor) experiments
│       ├── dataset/                  # SRM operating-condition data (included, 27 IDs, .mat)
│       ├── srm_measures_table.csv    # concatenated SRM measurements table
│       ├── train_srm_unified.py
│       ├── train_srm_uncertainty_transformer_V2.py
│       └── unified_model.py
└── results_reference/                # reference result tables from the paper (CSV)
```

## 1. Environment

```bash
pip install -r requirements.txt
```

Python >= 3.9 with PyTorch. A CUDA GPU is recommended for training (CPU also works, slower).
The SRM `.mat` files are MATLAB v7.3 (HDF5) and are read with `h5py`/`hdf5storage`.

## 2. Data

### PMSM dataset (public, LEA / Paderborn University)
Download the "Electric Motor Temperature" dataset from
<https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature> and place
`measures_v2.csv` at:

```
code/pmsm/dataset/measures_v2.csv
```

### SRM dataset (included)
The SRM operating-condition data are provided in `code/srm/dataset/` as MATLAB `.mat` files
(one set per operating profile ID, 27 IDs in total, sampling period 0.5 s). A concatenated CSV
export is also provided as `code/srm/srm_measures_table.csv`.

## 3. Reproducing the paper's results

All commands below are run from the folder containing the script. Training is deterministic
(`torch.use_deterministic_algorithms(True)` with fixed seeds 2026/2027/2028), so the results
are reproducible.

### 3.1 PMSM main results and Table 2 / Fig. 2
```bash
cd code/pmsm
python main_lightweight_newtest.py
```
Outputs: `results_repair/` (loss curves, learned physics parameters, relay evaluation CSVs/SVGs).

### 3.2 Component ablation (Fig. 3a–c; Transformer row of Table 2)
Four ablation variants, three seeds each:
```bash
cd code/pmsm
for v in transformer_only transformer_conventional transformer_reconstructed pitf_no_uncertainty; do
  for s in 2026 2027 2028; do
    python ablation_study.py --variant $v --seed $s --split original --epochs 1200 --phys-n 13
  done
done
```
`pitf_no_uncertainty` is the complete PI-TF; `transformer_only` is the plain Transformer baseline.
Outputs: `results_ablation/` (`ablation_summary.csv`, `per_node_summary.csv`, curves).

### 3.3 Uncertainty quantification and coverage (Fig. 2c)
Train the accuracy-branch checkpoints for the three seeds, then run the stratified
random-split conformal calibration with residual saturation `c = 1.0`:
```bash
cd code/pmsm
python dpiu_uncertainty.py --seed 2026 --epochs 1200 --split original --phys-n 13
python dpiu_uncertainty.py --seed 2027 --epochs 1200 --split original --phys-n 13
python dpiu_uncertainty.py --seed 2028 --epochs 1200 --split original --phys-n 13
python clip_c1_export_and_coverage.py
```
Outputs:
- `figure_data/coverage_3seed_randomsplit_c1.csv` (per-seed / mean±std coverage and width)
- `figure_data/origin_point_interval_ALL_randomsplit_c1.csv` (full test-set μ and 90%/95% intervals)
- `figure_data/origin_point_interval_ALL_randomsplit_c1_nowarmup.csv` (warm-up samples set to NaN)

Optional (conformal normalizer comparison):
```bash
python dpiu_conformal.py --seed 2026 --split original --no-train
```

### 3.4 Physics-parameter identifiability (Fig. 2b)
```bash
cd code/pmsm
python params_identifiability.py          # trains seeds 2026-2028, writes figure_data/params_identifiability.csv
python plot_identifiability_3seed_bars.py # draws the three-panel bar figure
```

### 3.5 Computational efficiency (Table 1)
```bash
cd code/pmsm
python efficiency_table.py --latency
```
Outputs: `figure_data/efficiency_params_flops.csv`, `figure_data/efficiency_final.csv`.

### 3.6 Thermal and neural baselines (Table 2 and Table 1)
`baselines.py` re-implements the baseline methods under the identical data split and
normalization protocol:
```bash
cd code/pmsm
python baselines.py --method lptn_pso      --seeds 5   # model-based LPTN
python baselines.py --method gbdt_orig     --seeds 1   # data-driven (GBDT)
python baselines.py --method lptn_lstm     --seeds 5   # hybrid (LPTN-informed LSTM)
python baselines.py --method lstm          --seeds 5   # neural baseline
python baselines.py --method gru           --seeds 5
python baselines.py --method mlp           --seeds 5
python baselines.py --method transformer   --seeds 5
```
Outputs: `results_baselines/baselines_results_long.csv`, `baselines_meta.csv`.

### 3.7 Cross-motor transfer, PMSM → SRM (Fig. 3d)
Step 1: train the PMSM unified source model (writes `code/pmsm/transfer_results/pmsm_unified.pt`):
```bash
cd code/pmsm
python train_pmsm_unified.py
```
Step 2: train the SRM model from scratch and fine-tune with the PMSM shared weights:
```bash
cd code/srm
python train_srm_unified.py --seed 2026 --epochs 700 --tag from_scratch
python train_srm_unified.py --seed 2026 --epochs 700 --tag transfer \
    --load-shared ../pmsm/transfer_results/pmsm_unified.pt
```
Data-efficiency experiments use `--train-frac 0.25`, `0.5`, `1.0` (the 0.10 setting is excluded
because the model does not converge with two profiles). Results are appended to
`code/srm/transfer_results/data_efficiency.csv`.

## 4. Determinism / seeds
All training scripts fix the random seed (default 2026) and enforce deterministic algorithms
(`torch.use_deterministic_algorithms(True)`, cuBLAS workspace configuration). The three seeds
reported in the paper are 2026, 2027 and 2028.

## 5. Notes
- Reference result tables (averaged over seeds as reported in the paper) are provided in
  `results_reference/` for comparison.
- The SRM data and results are specific to the switched reluctance motor platform described in
  the paper; the PMSM data are the public LEA benchmark dataset (see the link above).
- Output directories created by the scripts (for example `results_repair/`,
  `results_ablation/`, `results_dpiu/`, `figure_data/`, `transfer_results/`) and model
  checkpoints (`*.pt`) are not tracked in version control; they are regenerated by the
  commands above.

## 6. Licence and citation
This code is distributed under the MIT License (see `LICENSE`). Citation metadata for this
repository and the associated article is given in `CITATION.cff`. Archived releases are
deposited on Zenodo, which assigns a DOI for the exact version used in the paper.

## 7. Data availability
- PMSM data: public "Electric Motor Temperature" dataset from LEA, Paderborn University
  (<https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature>); not redistributed here.
- SRM data: 27 operating-profile IDs (170 `.mat` files) and the concatenated measurement table
  `code/srm/srm_measures_table.csv` are included in this repository.
