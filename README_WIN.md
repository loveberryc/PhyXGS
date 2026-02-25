# Windows 11 Reproducibility Guide (PhyXGS)

This repository is a Windows-oriented reproduction of **Physics-Informed Deformable Gaussian Splatting (PIDG)** training/inference, verified on **Windows 11**.

> Entry point notebook: `reproduce_new.ipynb`

## 0. What should NOT be committed

These directories/files are **outputs / local datasets / build artifacts** and must stay out of Git:

- `outputs/`
- `data/`
- `**/__pycache__/`, `*.pyc`
- `**/build/`, `**/dist/`, `**/*.egg-info/`
- `**/*.log`
- Model weights like `*.pt`, `*.pth` (download separately)

This repo ships a `.gitignore` that already covers the above.

## 1. System requirements

- Windows 11
- NVIDIA GPU + CUDA capable driver
- **Visual Studio Build Tools 2022** (MSVC v143)
- **CUDA Toolkit** (recommended: CUDA 12.x)
- Miniconda / Anaconda

### 1.1 Install Visual Studio Build Tools

Install **Desktop development with C++**.

This project expects `vcvars64.bat` at:

- `C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat`

If your BuildTools is installed elsewhere, either:

- install to `C:\BuildTools`, or
- adjust the path in `hashencoder/backend.py`.

### 1.2 Install CUDA Toolkit

Recommended path:

- `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4`

If installed elsewhere, set `CUDA_HOME` accordingly.

## 2. Create a clean conda env

```powershell
conda create -n pidg python=3.10 -y
conda activate pidg
```

## 3. Install PyTorch (CUDA)

Install a CUDA-enabled PyTorch build. Example (CUDA 12.1 build):

```powershell
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0
```

Sanity check:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Must print `True`.

## 4. Install Python dependencies

```powershell
pip install -r requirements_win.txt
```

## 5. Build / install CUDA extensions

### 5.1 flow-based-diff-gaussian-rasterization (vendor)

Clone upstream into `submodules/` and apply the provided Windows patch:

```powershell
git clone https://github.com/graphdeco-inria/diff-gaussian-rasterization.git submodules/flow-based-diff-gaussian-rasterization
cd submodules/flow-based-diff-gaussian-rasterization
git apply ../../patches/flow_based_diff_gaussian_rasterization_windows.patch
```

Then install:

```powershell
pip install -v --no-build-isolation --no-deps ./submodules/flow-based-diff-gaussian-rasterization
```

### 5.2 simple-knn

```powershell
pip install -v --no-build-isolation --no-deps ./submodules/simple-knn
```

### 5.3 hashencoder

The hashencoder extension is built automatically on first import. If you want to pre-build:

```powershell
python -c "import hashencoder"
```

If compilation fails, verify:

- `cl.exe` is available (Build Tools installed)
- `nvcc.exe` is on PATH (CUDA Toolkit installed)

## 6. Prepare dataset + auxiliary supervision

This repository **does not** ship datasets or large weights.

### 6.1 HyperNeRF vrig/chicken-single

Download and preprocess the dataset into:

- `data/HyperNeRF/vrig/chicken-single`

Expected to contain:

- `dataset.json`
- `rgb/2x/...`
- `flow/2x/...` (Middlebury `.flo`)
- `flow_occ/2x/...` (occlusion masks)
- `depth_distill/2x/...`
- `resized_mask/2x/...` (dynamic masks)

We provide helper scripts under `tools/`.

### 6.2 SAM2 weights (for dynamic mask)

This repo does **not** vendor SAM2. Clone it locally into:

```powershell
git clone https://github.com/facebookresearch/sam2.git third_party/sam2
```

Then download `sam2.1_hiera_large.pt` from the official SAM2 release and place it at:

- `./sam2.1_hiera_large.pt`

(Do not commit this file to Git.)

## 7. Run the reproduction notebook

Open Jupyter:

```powershell
jupyter notebook
```

Then run:

- `reproduce_new.ipynb`

Notes:

- The notebook sets `PIDG_IMPL=updated` for compatibility with the updated VelocityNet code.
- Render outputs will be written to:
  - `./outputs/...`

## 8. Common errors

### 8.1 `ImportError: DLL load failed` for CUDA extensions

Usually caused by one of:

- CPU-only PyTorch installed
- MSVC toolchain not installed / not initialized
- CUDA Toolkit missing or version mismatch

Fix checklist:

- `python -c "import torch; print(torch.cuda.is_available())"` must be `True`
- Build Tools installed (MSVC v143)
- `nvcc --version` works

### 8.2 NVCC complains about compiler version

This repo adds `-allow-unsupported-compiler` for Windows NVCC in:

- `submodules/simple-knn/setup.py`
- `submodules/flow-based-diff-gaussian-rasterization/setup.py`
- `hashencoder/backend.py`

If you still see the error, your CUDA Toolkit is too old/new for your MSVC. Upgrade/downgrade CUDA or install the recommended Build Tools.

## 9. License / third-party

This repository includes third-party code under:

- `submodules/flow-based-diff-gaussian-rasterization/` (see its `LICENSE.md`)

SAM2 is used optionally for dynamic masks and is not distributed in this repository.

You must keep these license files when redistributing.
