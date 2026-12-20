# round-jet-mlops

MLOps pipeline for reconstructing mean velocity components (`U`, `V`) and root-mean-square fluctuations (`RMSU`, `RMSV`) profiles of a free round jet from Laser Doppler Anemometry (LDA) measurements. The project combines a data-driven `MultiTaskMLP` with PyTorch Lightning, Hydra, MLflow Tracking, DVC and scientific visualization.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.15.0](https://img.shields.io/badge/PyTorch-2.15.0-EE4C2C?logo=pytorch&logoColor=white)
![Lightning 2.6.6](https://img.shields.io/badge/Lightning-2.6.6-792EE5?logo=lightning&logoColor=white)
![Hydra 1.3](https://img.shields.io/badge/Hydra-1.3-1B8FCE)
![MLflow 3.x](https://img.shields.io/badge/MLflow-3.x-0194E2?logo=mlflow&logoColor=white)
![DVC 3.x](https://img.shields.io/badge/DVC-3.x-13ADC7?logo=dvc&logoColor=white)
![uv 0.12](https://img.shields.io/badge/uv-0.12-DE5FE9)

## Contents

[Visual Overview](#visual-overview) · [Quick Start](#quick-start) · [Problem Statement](#problem-statement) · [Experimental Dataset](#experimental-dataset) · [Model Architecture](#model-architecture) · [Loss Function](#loss-function) · [MLOps Pipeline](#mlops-pipeline) · [Project Structure](#project-structure) · [Installation](#installation) · [Dataset Versioning (DVC)](#dataset-versioning-dvc) · [Training](#training) · [Hyperparameter Sweeps (Hydra Multirun)](#hyperparameter-sweeps-hydra-multirun) · [Experiment Tracking (MLflow)](#experiment-tracking-mlflow) · [Inference](#inference) · [Evaluation](#evaluation) · [Visualization](#visualization) · [Experimental Results](#experimental-results) · [Development and Testing](#development-and-testing) · [Limitations](#limitations)

## Visual Overview

![Predicted flow fields at Re = 5500](reports/figures/fields_Re5500.png)

*Model-predicted fields of `U`, `V`, `RMSU` and `RMSV` for `Re = 5500` from the selected Softplus / RMS weight 0.5 run (`best.ckpt`, best step 10100). The masked area lies outside the measured region interpolated from the training sections.*

<details>
<summary>Training history and additional result figures</summary>

![Training history](reports/figures/training_history.png)

![Predicted flow fields at Re = 11000](reports/figures/fields_Re11000.png)

![Validation mean-velocity profiles at Re = 11000](reports/figures/validation_mean_Re11000.png)

![Validation RMS profiles at Re = 11000](reports/figures/validation_rms_Re11000.png)

</details>

## Quick Start

Choose one environment extra (`gpu` in this example; use `cpu` and `training.accelerator=cpu` on CPU-only machines) and keep it for the commands below.

```bash
uv sync --locked --extra gpu
```

```bash
uv run --no-sync dvc pull data/processed/1jet/profile_statistics.csv.dvc
```

```bash
uv run --extra gpu python -m round_jet_mlops.train training.accelerator=gpu training.devices=1
```

```bash
uv run --no-sync mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000
```

`dvc pull` requires access to the configured dataset remote. The MLflow UI is then available at `http://127.0.0.1:5000`.

## Problem Statement

The goal is to reconstruct four flow statistics of a free round jet at two Reynolds numbers:

- mean axial velocity `U`;
- mean transverse velocity `V`;
- RMS axial velocity fluctuation `RMSU`;
- RMS transverse velocity fluctuation `RMSV`.

The model takes point coordinates `(x/D, h/D, Re/Re_ref)` and predicts the four physical quantities in m/s at arbitrary points within the input domain. Both mean and RMS components are learned jointly, while validation is performed on completely held-out measurement sections (`h = 10` and `h = 100` mm). The model is a purely data-driven neural network; no physical governing equations or physics-informed constraints are used.

## Experimental Dataset

The experimental dataset is stored at `data/processed/1jet/profile_statistics.csv` and is versioned with DVC.

| Property | Value |
|---|---|
| Measurements | LDA cross-section profiles |
| Reynolds numbers | 5500, 11000 |
| Sections `h`, mm | 2, 10, 20, 50, 100, 150, 200, 240 |
| Total points | 1111 |
| Training points | 900 |
| Validation points | 211 |
| Training sections | 2, 20, 50, 150, 200, 240 mm |
| Validation sections | 10, 100 mm |
| Required columns | `Re`, `h_mm`, `x_D`, `U`, `V`, `RMSU`, `RMSV` |

The loaded CSV also contains provenance and auxiliary columns (`assymU`, `assymV`, `neravU`, `neravV`, `TKE`, `anisotropy`, `source_book`, `source_sheet`, `source_row`); the model uses only the seven required columns listed above.

Input coordinates and targets are made dimensionless with fixed characteristic scales restored from each checkpoint:

- `X = x_D`;
- `Z = h_mm / diameter_mm` with `diameter_mm = 9.5`;
- `R = Re / re_ref` with `re_ref = 5500`;
- velocity targets are divided by `velocity_scale = 10.0` m/s during training and multiplied back by `10.0` for inference and metrics.

The dataset is not published in this repository. `dvc pull` requires access to the configured DVC storage remote; only the `.dvc` metadata file and data checksum are tracked in Git. The SHA-256 of the dataset is recorded in MLflow parameters for each run.

## Model Architecture

`MultiTaskJetMLP` is implemented in `src/round_jet_mlops/model.py` and configured in `configs/model/multitask.yaml`.

| Component | Configuration |
|---|---|
| Input | 3 features: `(x/D, h/D, Re/Re_ref)` |
| Input block | `3 → 16 → 64`, activation from config |
| Residual block | `64 → 64 → 64`, `y = F(x) + x` |
| Mean head | `64 → 32 → 2`, identity output activation |
| RMS head | `64 → 32 → 2`, Softplus output activation |
| Default activation | `tanh` |
| Supported activations | `tanh`, `relu`, `silu`, `gelu`, `softplus` |
| Precision | `float64` |
| Trainable parameters (default config) | 13,764 |

The mean head predicts `(u, v)` without sign restrictions. The RMS head predicts `(rms_u, rms_v)` and enforces non-negativity with Softplus. The two heads share the input and residual backbone. The architecture and normalization parameters are stored inside each Lightning checkpoint and restored at inference time.

## Loss Function

For each Reynolds number `r` and each task group `g ∈ {mean, rms}`, the dimensionless per-component MSE is normalized by the training-set target variance and summed over the two components:

$$
\mathcal{L}_{g} = \frac{1}{|\mathcal{R}|}\sum_{r \in \mathcal{R}}\sum_{j=1}^{2}
\frac{\frac{1}{N_r}\sum_{i=1}^{N_r}\left(\hat{y}^{(r)}_{g,ij} - y^{(r)}_{g,ij}\right)^2}{s^{(r)}_{g,j}}
$$

where the variance is computed only on the training split with divisor `N_r`:

$$
s^{(r)}_{g,j} = \frac{1}{N_r}\sum_{i=1}^{N_r}\left(y^{(r)}_{g,ij} - \bar{y}^{(r)}_{g,j}\right)^2
$$

The total multi-task objective is:

$$
\mathcal{L}_{\mathrm{total}} = w_{\mathrm{mean}}\mathcal{L}_{\mathrm{mean}} + w_{\mathrm{rms}}\mathcal{L}_{\mathrm{rms}}
$$

Default weights are `w_mean = 1.0`, `w_rms = 1.0`. Only the `mean` and `rms` tasks are implemented; every Reynolds number contributes equally, and one optimizer step uses the full training batch of 900 points. Variance scales are computed exclusively from the training split and are stored in the checkpoint. Weighted total loss values are not directly comparable between runs with different RMS weights; validation MAE, RMSE and R² are used for cross-configuration comparison.

## MLOps Pipeline

```mermaid
flowchart TB
    DATA["LDA dataset"] --> DVC["DVC dataset"]
    DATA --> DM["DataModule<br/>split, scales"]
    DM --> TRAIN["Lightning training"]
    TRAIN --> CKPT["Checkpoints<br/>history"]
    TRAIN -.-> MLF["MLflow Tracking"]
    CKPT --> EVAL["Auto evaluation"]
    EVAL --> METRICS["Metrics CSV"]
    EVAL -.-> MLF
    CKPT --> VIZ["Auto visualization"]
    VIZ --> FIGS["Figures"]
    FIGS -.-> MLF
    CKPT --> PRED["Inference CLI"]
    METRICS -.-> MLF
```

## Project Structure

```text
round-jet-mlops/
├── configs/
│   ├── config.yaml
│   ├── data/round_jet.yaml
│   ├── loss/normalized.yaml
│   ├── model/multitask.yaml
│   ├── training/default.yaml
│   ├── tracking/mlflow.yaml
│   ├── evaluation/default.yaml
│   ├── visualization/default.yaml
│   ├── predict.yaml
│   ├── evaluate.yaml
│   └── visualize.yaml
├── data/
│   └── processed/1jet/
│       ├── profile_statistics.csv
│       └── profile_statistics.csv.dvc
├── reports/figures/
│   ├── training_history.png
│   ├── fields_Re5500.png
│   ├── fields_Re11000.png
│   ├── validation_mean_Re11000.png
│   └── validation_rms_Re11000.png
├── src/round_jet_mlops/
│   ├── data.py
│   ├── model.py
│   ├── losses.py
│   ├── callbacks.py
│   ├── tracking.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── visualize.py
│   └── plotting/
│       ├── style.py
│       ├── history.py
│       ├── profiles.py
│       └── fields.py
├── tests/
├── .dvc/
├── .dvcignore
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

Generated training outputs under `outputs/` and local MLflow storage under `mlruns/` are excluded from Git.

## Installation

Requirements: Python 3.12 (pinned in `.python-version`) and `uv`. The `cpu` and `gpu` extras are mutually exclusive because they install different PyTorch builds; the same `uv.lock` covers both variants. Choose one extra and use it consistently for subsequent `uv run --extra ...` commands; do not sync both extras in the same environment.

CPU installation:

```bash
uv sync --locked --extra cpu
```

GPU installation (NVIDIA, `torch 2.15.0+cu134`, CUDA 13.4 build; requires a compatible NVIDIA driver):

```bash
uv sync --locked --extra gpu
```

Verify the CPU environment:

```bash
uv run --extra cpu python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Verify the GPU environment:

```bash
uv run --extra gpu python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))"
```

Development tools (`pytest`, `ruff`, `pre-commit`) are installed from the `dev` dependency group by `uv sync`.

## Dataset Versioning (DVC)

DVC tracks `data/processed/1jet/profile_statistics.csv` through the metadata file `data/processed/1jet/profile_statistics.csv.dvc`. The CSV itself is ignored by Git; the `.dvc` file is tracked. The local remote `local-storage` is configured as the default remote in `.dvc/config.local`, which is not committed to Git.

The experimental dataset is not published. To restore it on another machine, configure access to the storage remote and run:

```bash
uv run --no-sync dvc remote add --local -d local-storage path/to/dvc-storage
```

```bash
uv run --no-sync dvc pull data/processed/1jet/profile_statistics.csv.dvc
```

Useful checks:

```bash
uv run --no-sync dvc status
```

```bash
uv run --no-sync dvc status -c
```

```bash
uv run --no-sync dvc remote list
```

```bash
uv run --no-sync dvc push
```

The local DVC cache and `.dvc/config.local` are ignored by Git; only DVC metadata and configuration intended for version control are tracked.

## Training

Training uses PyTorch Lightning with automatic optimization, full-batch training over all Reynolds numbers, `float64` precision, Adam, seed 42, 20000 optimizer steps by default, validation evaluation at step 0, every 100 steps and at the final step, best/last checkpoints, tqdm progress reporting, automatic evaluation and visualization. All parameters are controlled through Hydra.

Default GPU training:

```bash
uv run --extra gpu python -m round_jet_mlops.train training.accelerator=gpu training.devices=1
```

Selected configuration example (Softplus, RMS weight 0.5):

```bash
uv run --extra gpu python -m round_jet_mlops.train training.accelerator=gpu training.devices=1 model.activation=softplus loss.weights.rms=0.5 training.seed=42 tracking.run_name=softplus_rms0.5_seed42
```

Short CPU training example without MLflow and visualization:

```bash
uv run --extra cpu python -m round_jet_mlops.train training.n_steps=500 training.log_every=50 training.accelerator=cpu tracking.enabled=false evaluation.enabled=false visualization.enabled=false
```

Useful overrides:

```bash
uv run --extra gpu python -m round_jet_mlops.train training.n_steps=1000 training.log_every=50 training.accelerator=gpu training.devices=1 evaluation.enabled=false visualization.enabled=false
```

Each run creates a timestamped directory under `outputs/` containing `config.yaml`, `training_history.csv`, `model_architecture.txt`, `best.ckpt`, `last.ckpt` and, when enabled, `evaluation/` and `figures/`.

## Hyperparameter Sweeps (Hydra Multirun)

Hydra multirun launches one job per configuration combination; each job uses a separate run directory. When `tracking.run_name` is `null`, the MLflow run name is generated from the configuration, for example `tanh_rms1_seed42` or `softplus_rms0.5_seed42`.

```bash
uv run --extra gpu python -m round_jet_mlops.train -m model.activation=tanh,softplus,relu loss.weights.rms=0.5,1.0 training.n_steps=20000 training.accelerator=gpu training.devices=1
```

## Experiment Tracking (MLflow)

MLflow Tracking is configured in `configs/tracking/mlflow.yaml` and uses a local SQLite database at `mlruns/mlflow.db` with artifacts under `mlruns/mlartifacts/`. No separate MLflow server is required for training. Each training run creates exactly one MLflow run; successful runs finish with status `FINISHED`, failed runs with `FAILED`.

Open the local UI:

```bash
uv run --no-sync mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000
```

The UI is available at `http://127.0.0.1:5000`.

Logged information includes:

- parameters: architecture, activation, layer dimensions, trainable parameter count, optimizer, learning rate, seed, number of steps, RMS/mean loss weights, Reynolds numbers, train/validation sections, point counts, normalization and variance scales, dtype, device, Python/PyTorch/Lightning versions, Git commit/branch/dirty flag, dataset SHA-256;
- per-step metrics: `train_total`, `train_mean`, `train_rms`, `val_total`, `val_mean`, `val_rms`, `learning_rate`, `time_s`;
- summary metrics: `best_step`, `best_val_total`, `final_train_total`, `final_val_total`, `training_time_s`;
- automatic evaluation metrics: `train_*` and `val_*` MAE, RMSE and R² for `U`, `V`, `RMSU`, `RMSV`;
- artifacts: resolved `config.yaml`, `training_history.csv`, `model_architecture.txt`, `best.ckpt`, `last.ckpt`, `metrics.csv`, `metrics_summary.csv`, and figures under `figures/{history,profiles,validation,fields,custom}`.

Raw input data, true-value prediction CSVs and the local MLflow database are not uploaded to Git or tracked as MLflow artifacts. Tracking can be disabled with `tracking.enabled=false`.

## Inference

`predict.py` loads `MultiTaskLitModule` from a Lightning checkpoint in `eval()` mode with `float64` and `torch.inference_mode()`. Architecture and normalization parameters are restored from the checkpoint. A checkpoint can be selected with `best` (default), `last`, or an explicit path.

Predict the full experimental dataset:

```bash
uv run --extra gpu python -m round_jet_mlops.predict inference.run_dir=outputs/your_run_directory inference.checkpoint=best inference.mode=dataset inference.device=gpu
```

Predict a custom CSV containing `Re`, `h_mm`, `x_D` (experimental targets are not required):

```bash
uv run --extra gpu python -m round_jet_mlops.predict inference.run_dir=outputs/your_run_directory inference.checkpoint=best inference.mode=csv inference.device=gpu inference.csv_path=path/to/points.csv inference.output_dir=outputs/inference_csv
```

Predict on a generated grid at `Re = 5500`, `h = 75` mm:

```bash
uv run --extra gpu python -m round_jet_mlops.predict inference.run_dir=outputs/your_run_directory inference.checkpoint=best inference.mode=grid inference.device=gpu inference.grid.re=5500 "inference.grid.h_mm=[75]" inference.grid.x_D_min=-1.0 inference.grid.x_D_max=1.0 inference.grid.n_points=200
```

Use `inference.checkpoint=last` or `inference.checkpoint_path=path/to/checkpoint.ckpt` to choose another checkpoint. Prediction CSVs contain `Re`, `h_mm`, `x_D`, `U_pred`, `V_pred`, `RMSU_pred`, `RMSV_pred` in m/s. Dataset mode additionally includes `U_true`, `V_true`, `RMSU_true`, `RMSV_true` and `split` (`train`/`validation`). The CLI warns about unknown Reynolds numbers and coordinates outside the training range.

## Evaluation

Evaluation computes MAE, RMSE, R² and point counts for every component, grouped by `split`, `Re`, `h_mm` and `component`, plus aggregated metrics per `split` and `component`. Zero target variance produces `R² = NaN`.

Evaluate best and last checkpoints:

```bash
uv run --extra gpu python -m round_jet_mlops.evaluate inference.run_dir=outputs/your_run_directory inference.checkpoint=both inference.device=gpu
```

Results are saved under `evaluation/best/` and `evaluation/last/` (`predictions.csv`, `metrics.csv`, `metrics_summary.csv`); when both checkpoints are evaluated, `evaluation/checkpoint_comparison.csv` contains metric differences. After training, evaluation of the best checkpoint runs automatically when `evaluation.enabled=true` and logs aggregated validation/training metrics and metric CSVs to the existing MLflow run. Disable it with `evaluation.enabled=false`.

## Visualization

`visualize.py` builds scientific Matplotlib figures from an existing run without retraining. It generates:

- `figures/history/training_history.png`;
- 8 profile figures in `figures/profiles/` (`2×4` grids for each `Re` and component `U`, `V`, `RMSU`, `RMSV`);
- 4 validation figures in `figures/validation/` (`2×2` grids with MAE and RMSE);
- 2 field maps in `figures/fields/` (`2×2` predicted fields masked outside the measured region);
- 1 custom-section figure in `figures/custom/` (default `Re=5500`, `h=75` mm).

Standalone visualization:

```bash
uv run --extra gpu python -m round_jet_mlops.visualize inference.run_dir=outputs/your_run_directory visualization.checkpoint=best inference.device=gpu
```

Visualize only selected categories and save PDF as well as PNG:

```bash
uv run --extra gpu python -m round_jet_mlops.visualize inference.run_dir=outputs/your_run_directory visualization.checkpoint=last inference.device=gpu visualization.plot_profiles=false visualization.plot_validation=false visualization.plot_fields=false visualization.plot_custom_profile=false visualization.formats=[png,pdf]
```

Field grid and custom section parameters are controlled through Hydra (`visualization.fields.n_h`, `visualization.fields.n_x`, `visualization.fields.batch_size`, `visualization.custom_profile.re`, `visualization.custom_profile.h_mm`, `visualization.custom_profile.n_points`). Figures generated after training are uploaded to the existing MLflow run with their directory structure preserved when `visualization.log_artifacts=true`. Disable automatic visualization with `visualization.enabled=false`.

## Experimental Results

Nine completed 20000-step experiments were run with `seed = 42`, `mean weight = 1.0`, the same dataset split (900 training / 211 validation points) and identical dataset SHA-256. All results below use the `best.ckpt` selected by minimum validation total loss and are reported on the validation split only.

| Activation | RMS weight | Best step | MAE U, m/s | MAE V, m/s | MAE RMSU, m/s | MAE RMSV, m/s |
|---|---:|---:|---:|---:|---:|---:|
| Tanh | 0.5 | 9400 | 0.6256 | 0.0752 | 0.1127 | 0.0907 |
| Tanh | 1.0 | 4200 | 0.6128 | 0.0911 | 0.1576 | 0.1325 |
| Tanh | 2.0 | 17700 | 0.7482 | 0.0821 | 0.1021 | 0.1035 |
| Softplus | 0.5 | 10100 | **0.4928** | **0.0645** | 0.1030 | **0.0840** |
| Softplus | 1.0 | 9000 | 0.5583 | 0.0682 | **0.0920** | 0.1070 |
| Softplus | 2.0 | 6800 | 0.6293 | 0.0762 | 0.0953 | 0.0992 |
| GELU | 1.0 | 3700 | 0.6656 | 0.0888 | 0.1273 | 0.1092 |
| SiLU | 1.0 | 6700 | 0.6226 | 0.0968 | 0.1347 | 0.1352 |
| ReLU | 1.0 | 1400 | 1.0052 | 0.1150 | 0.2323 | 0.1583 |

Across the nine configurations, Softplus with RMS weight 0.5 achieves the lowest validation MAE for `U`, `V` and `RMSV`. Relative to Tanh with RMS weight 1.0, its validation MAE is lower by approximately 19.6% for `U`, 29.2% for `V`, 34.6% for `RMSU` and 36.6% for `RMSV`. Softplus with RMS weight 1.0 gives the lowest validation MAE for `RMSU` (`0.0920` m/s). These conclusions are limited to the single seed and the current validation split.

The selected configuration is **Softplus, RMS weight = 0.5, seed = 42**, best step **10100**.

| Component | Validation MAE, m/s | Validation RMSE, m/s | Validation R² |
|---|---:|---:|---:|
| U | 0.4928 | 0.7653 | 0.9807 |
| V | 0.0645 | 0.0948 | 0.9349 |
| RMSU | 0.1030 | 0.1600 | 0.9466 |
| RMSV | 0.0840 | 0.1374 | 0.9193 |

These results were obtained with a single random seed and on the section-wise validation split; they do not represent multi-seed statistical uncertainty. Absolute weighted loss values should not be compared across configurations with different RMS weights because the weighting changes the loss scale.

## Development and Testing

Use the same extra as in the installation step (GPU is shown below), then run the test suite, linters and pre-commit hooks:

```bash
uv sync --locked --extra gpu
```

```bash
uv run --extra gpu pytest -q
```

```bash
uv run --extra gpu ruff check
```

```bash
uv run --extra gpu ruff format --check
```

```bash
uv run --extra gpu pre-commit run --all-files
```

The test suite covers dataset loading and splitting, normalization and variance scales, model outputs and state-dict compatibility, loss values and gradients, Lightning training and checkpointing, MLflow logging, inference modes, metric calculations, visualization and CLI/UX behavior. Pre-commit runs Ruff checks/formatting, whitespace and end-of-file checks, YAML/TOML validation, and large-file checks.

## Limitations

- The dataset covers only `Re = 5500` and `Re = 11000` and the measured sections listed above. Interpolation inside the `5500–11000` Reynolds range is possible, but predictions outside this range are extrapolations; quality at unseen Reynolds numbers has not been experimentally validated. Predictions outside the measured coordinate range only emit a warning.
- All reported experiments use a single seed (`42`); multi-seed uncertainty and independent repeated experiments were not evaluated.
- Validation uses held-out spatial sections (`h = 10` and `100` mm), not a separate measurement campaign.
- Training histories show a widening train/validation gap; use `best.ckpt` selected by validation loss rather than `last.ckpt`.
- R² is undefined (`NaN`) when the target variance in a validation group is zero.
- The experimental dataset is not published; `dvc pull` requires access to the configured DVC remote (`local-storage`).
- MLflow uses a local SQLite store and local artifacts, which are not committed to Git.
