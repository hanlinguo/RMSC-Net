# RMSC-Net

Official code for the paper:

> **RMSC-Net: Reliable Multi-Stage Feature Coordination for Two-View Correspondence Pruning**
> Hanlin Guo, Pengfei Xie, Wenyu Yin, Jiaqi Chen, Disai Yang, and Da-Han Wang
> *IEEE Transactions on Circuits and Systems for Video Technology* (TCSVT), 2026 (Accepted).

## Overview

RMSC-Net is a PyTorch implementation for two-view correspondence learning (outlier removal /
correspondence pruning) and relative pose estimation. The code is organized as follows:

```
core/
  main.py             entry point (train / test)
  config.py           all command-line options and default paths
  RMSCNet.py          network definition
  data.py             dataset loading and collation
  train.py            training loop
  test.py             evaluation
  evaluation.py       pose estimation / evaluation metrics
  loss.py, logger.py, utils.py, transformations.py, pose.py, warmupMultiStepLR.py
data/                 put datasets here (not included, see below)
runs/                 training logs and checkpoints (created at run time)
weights/              test checkpoint directory (model_best.pth)
results/              evaluation outputs (created at run time)
```

## Requirements

Python 3.8+ and the packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Note: `causal-conv1d` and `mamba-ssm` are required and need a CUDA-enabled environment.

## Data

The datasets are not included in this repository. Place the following HDF5 files under `data/`:

```
data/bcl-yfcc-sift-2000-train.hdf5
data/bcl-yfcc-sift-2000-val.hdf5
data/bcl-yfcc-sift-2000-uktest.hdf5
```

Paths can also be overridden with `--data_tr`, `--data_va` and `--data_te`.

## Training

```bash
cd core
python main.py --run_mode train --gpu_id 0
```

Checkpoints and logs are written under `runs/yfcc` (overridable with `--log_base`).

## Testing

Place the trained checkpoint at `weights/yfcc/model_best.pth` (overridable with `--model_path`), then:

```bash
cd core
python main.py --run_mode test --gpu_id 0
```

To use RANSAC for pose estimation during testing, add `--use_ransac true`.

## Citation

```bibtex
@article{guo2026rmscnet,
  title   = {RMSC-Net: Reliable Multi-Stage Feature Coordination for Two-View Correspondence Pruning},
  author  = {Guo, Hanlin and Xie, Pengfei and Yin, Wenyu and Chen, Jiaqi and Yang, Disai and Wang, Da-Han},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026},
  note    = {Accepted}
}
```

## Contact

For questions, please contact the corresponding author: Hanlin Guo (hanlin_guo@xmut.edu.cn).
