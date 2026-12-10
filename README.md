# Coarse-to-Fine 3D MRI Reconstruction via Resolution-Agnostic Neural Operators

[![Project Website](https://img.shields.io/badge/Project-Website-2563eb.svg?style=flat-square&logo=googlechrome&logoColor=white)](https://pwang.pw/kirno)
[![arXiv](https://img.shields.io/badge/arXiv-2611.14979-b31b1b.svg?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2611.14979)

> **Coarse-to-Fine 3D MRI Reconstruction via Resolution-Agnostic Neural Operators** \
> Jiayun Wang, Ram Daftari, Weijie Gan, Valentin Duruisseaux, Ruibo Wang, Armeet Singh Jatyani, Boris Bonev, Anima Anandkumar \
> *NeurIPS 2026*

![teaser](docs/teaser.png)

> _**(a–c)** 2D CNNs stack slices and lose inter-slice consistency; 3D CNN kernels are tied to the training grid; KIR-NO is discretization-agnostic: trained on memory-friendly coarse volumes, deployed at higher resolutions without retraining._ \
> _**(d) Resolution robustness:** PSNR at quarter/half/full resolution on SKM-TEA (quarter-trained)._ \
> _**(e) Convergence** (SKM-TEA, half resolution, 4×): epochs to reach each PSNR threshold._ \
> _**(f) Qualitative:** a knee slice with error maps._

## Requirements

- Linux, Python 3.10, an NVIDIA GPU with CUDA 13 drivers. 
- All experiments have been run on an NVIDIA B200.
- Training KIR-NO on SKM-TEA quarter-res (128×128×80) should be possible on an RTX 4090. 
- Even inference on all resolutions can fit using tiling and coil-streaming.
- All Python packages are pinned in `requirements.txt`.

## 1. Install

Create and activate a Python 3.10 environment with any one of

```bash
conda create -n kirno python=3.10 && conda activate kirno      # conda
python3.10 -m venv .venv && source .venv/bin/activate          # venv
uv venv --seed --python 3.10 && source .venv/bin/activate      # uv (--seed adds pip)
```

then run

```bash
make install
```

This installs the pinned packages, then installs `neuraloperator`.

Run `make help` to list every target.

## 2. Data

KIR-NO uses [SKM-TEA](https://github.com/StanfordMIMI/skm-tea) (qDESS knee MRI). Sign in and download it from the [Stanford AIMI dataset page](https://stanfordaimi.azurewebsites.net/datasets/4aaeafb9-c6e6-4e3c-9188-3aaaf0e0a9e7) (about 900 GB compressed), then extract it. `SKMTEA_ROOT` below is the folder that contains `files_recon_calib-24/` and `annotations/`.

Build the data with one command:

```bash
make data-skmtea SKMTEA_ROOT=/path/to/skm-tea KIRNO_DATA_ROOT=/path/to/lmdb
```

This writes `data/splits/{train,val,test}.csv` from SKM-TEA's official split (86 / 33 / 36 scans), then converts each split to LMDB at quarter (128×128×80) and half (256×256×160) resolution with 4× Gaussian undersampling. The full-resolution test data is read directly from the raw files.

## 3. Configuration

Training settings are in `configs/skmtea_qr.yaml` and `configs/skmtea_hr.yaml` (model size, radius cutoff, epochs, learning rate). Fields marked `???` (data paths, W&B project and run name) are filled in by the Makefile; other settings can be overridden in Hydra syntax through `ARGS`, e.g. `ARGS="trainer.max_epochs=50"`.

Weights & Biases logs offline by default; use `WANDB_MODE=online` to sync.

## 4. Train

```bash
make train-skmtea-qr KIRNO_DATA_ROOT=/path/to/lmdb   # trains at 128x128x80
make train-skmtea-hr KIRNO_DATA_ROOT=/path/to/lmdb   # trains at 256x256x160
```

Training runs on one GPU. Checkpoints go to `checkpoints/skmtea_qr/` (or `skmtea_hr/`), keeping the three best by validation MSE plus `last.ckpt`. To resume, set `RESUME_CKPT=checkpoints/skmtea_qr/last.ckpt`. To run two trainings on the same machine, give each its own port, e.g. `MASTER_PORT=29501`.

## 5. Test

```bash
make test-skmtea-qr CKPT=checkpoints/skmtea_qr/<epoch>.ckpt KIRNO_DATA_ROOT=/path/to/lmdb SKMTEA_ROOT=/path/to/skm-tea
make test-skmtea-hr CKPT=checkpoints/skmtea_hr/<epoch>.ckpt KIRNO_DATA_ROOT=/path/to/lmdb SKMTEA_ROOT=/path/to/skm-tea
```

Each model is tested on all three grids. The k-space operator keeps the support it was trained with, and the image cascades are rebuilt on each test grid. Per-volume PSNR, SSIM and NMSE are written to `results/skmtea_{qr,hr}/rank-0.json`, followed by the mean ± std table.

To split the test set across GPUs, run one job per shard with the same output folder, then merge:

```bash
make test-skmtea-qr ... ARGS="--shard-rank 0 --shard-size 4"   # likewise ranks 1, 2, 3
python utils/eval.py --aggregate results/skmtea_qr --label skmtea_qr
```

## Citation

```bibtex
@inproceedings{wang2026kirno,
  author    = {Jiayun Wang and Ram Daftari and Weijie Gan and Valentin Duruisseaux and Ruibo Wang and Armeet Singh Jatyani and Boris Bonev and Anima Anandkumar},
  title     = {Coarse-to-Fine 3D MRI Reconstruction via Resolution-Agnostic Neural Operators},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2611.14979},
  archivePrefix = {arXiv}
}
```
