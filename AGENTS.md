# AGENTS.md

## Cursor Cloud specific instructions

### Project Overview

Zero-DCE (Zero-Reference Deep Curve Estimation) is a CVPR 2020 deep learning research project for low-light image enhancement. It is a standalone Python/PyTorch project — no web servers, databases, or microservices.

All source code lives under `Zero-DCE_code/`. See `README.md` for general usage.

### Running Inference (Test)

```bash
cd Zero-DCE_code
python lowlight_test.py
```

This processes images in `data/test_data/` subfolders and writes enhanced images to `data/result/`.

**Important:** The original code hardcodes `.cuda()` calls (e.g. in `lowlight_test.py`, `lowlight_train.py`, `Myloss.py`). Cloud agent VMs typically have no GPU. To run on CPU, use `map_location='cpu'` when loading weights and remove/replace `.cuda()` calls. The model itself (`model.py`) is device-agnostic.

### Running Training

Training requires downloading external data (see README). The training script is `lowlight_train.py`. It also uses `.cuda()` calls throughout.

### Key Gotchas

- **No `requirements.txt`:** Dependencies must be installed manually — `torch`, `torchvision`, `opencv-python-headless`, `numpy`, `Pillow`.
- **No GPU in Cloud VMs:** All `.cuda()` calls will fail. Use `map_location='cpu'` for `torch.load()` and avoid instantiating `Myloss.L_spa` or `Myloss.L_exp` directly (they create CUDA tensors in `__init__`). The inference script (`lowlight_test.py`) needs patching for CPU.
- **No automated tests:** There is no test suite. Verification is done by running inference and checking output images.
- **Pre-trained weights included:** `Zero-DCE_code/snapshots/Epoch99.pth` is committed to the repo.
- **`Image.ANTIALIAS`** in `dataloader.py` is deprecated in newer Pillow versions (use `Image.LANCZOS`). It still works but may emit warnings.
