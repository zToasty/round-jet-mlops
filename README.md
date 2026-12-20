# round-jet-mlops
MLOps pipeline for reconstructing mean velocity components (U, V) and root-mean-square fluctuations (RMSU, RMSV) profiles of a free round jet from LDA (Laser Doppler Anemometry) measurements using MultiTaskMLP, PyTorch Lightning and MLflow.

## Setup

Requires `uv` and Python 3.12 (pinned in `.python-version`). A single `uv.lock` covers
both accelerator variants; `cpu` and `gpu` are mutually exclusive extras, so pick one per
sync and the same `.venv` can be switched between them.

Torch builds are pinned to `2.15.0` and resolved from the official PyTorch indexes
(`download.pytorch.org/whl/{cpu,cu134}`, both `explicit = true`); every other package
comes from PyPI.

### CPU

```bash
uv sync --extra cpu
uv run --extra cpu python -c "import torch; print(torch.__version__, torch.version.cuda)"
# 2.15.0+cpu None
```

### GPU (NVIDIA, CUDA 13.4 build)

The GPU build is `torch 2.15.0+cu134` and needs an NVIDIA driver with CUDA 13.4 support
or newer (Windows x64 only).

```bash
uv sync --extra gpu
uv run --extra gpu python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))"
# 2.15.0+cu134 13.4
# NVIDIA GeForce RTX 4070 Ti SUPER
```

### Running

Run any command inside the synced environment with the same extra that was synced:

```bash
uv run --extra gpu python path/to/script.py   # or: .venv\Scripts\python.exe path/to/script.py
```

Training entry points, Hydra configs and MLflow wiring are added together with the model
code. In CI, use `uv sync --locked --extra cpu|gpu` to enforce the committed lockfile.
