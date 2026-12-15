# `rai` — Reconstruct AI Python package

## Setup (Windows, Python 3.11)
```powershell
py -3.11 -m venv ai/.venv
ai/.venv/Scripts/python -m pip install -e "ai[dev]"
# GPU reconstruction (CUDA 12.4 wheels work with NVIDIA driver 560.x)
ai/.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
ai/.venv/Scripts/python -m pip install -e "ai[recon]"
# VGGT without its pinned deps (it pins numpy 1.26 / torch 2.3); commit used in T002:
ai/.venv/Scripts/python -m pip install --no-deps "git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce"
```
COLMAP: unzip the official `colmap-x64-windows-cuda.zip` **3.12.6** release under
`RAI_DATA_ROOT/tools/` and set `RAI_COLMAP_BIN` (see `.env.example`).

## Data
```powershell
python -m rai.data download gso --n 20
python -m rai.data convert gso          # GLB (Y-up) + 36 views + masks + depth
python -m rai.data validate
python -m rai.data credits
```

## Reconstruction benchmark
```powershell
python -m rai.bench recon --methods colmap,vggt --views 36,12,8 --objects all --report docs/experiments/<date>-recon-gso-baseline.md
```
Runs are cached in `RAI_DATA_ROOT/runs/<method>/<object>/<views>/result.json`; rerunning resumes.

## Tests
```powershell
cd ai; .venv/Scripts/python -m pytest      # no network/GPU
.venv/Scripts/python -m pytest -m network  # live source checks
```
