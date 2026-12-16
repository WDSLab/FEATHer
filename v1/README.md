# FEATHer

FEATHer is an ultra-lightweight model for long-horizon (H = 96 to 720) multivariate forecasting under parameter
budgets of a few thousand weights or fewer. This repository holds the model as submitted to IEEE TPAMI and the code
that trains it and nine compared models under one procedure, with settings chosen on the validation split.

> Paper: *FEATHer: Fourier-Efficient Adaptive Temporal Hierarchy Forecaster for Time-Series Forecasting*,
> preprint [arXiv:2601.11350](https://arxiv.org/abs/2601.11350) (revision in preparation).
>
> Author: Jaehoon Lee ([@ijaehun](https://github.com/ijaehun)) · questions via GitHub Issues

<p align="center">
  <img src="assets/overallframework.jpeg" alt="FEATHer overall framework" width="100%"/>
</p>
<p align="center">Overall framework of FEATHer.</p>

## Model

```
RevIN -> input projection (D -> D)
      -> bands: point (conv k=1) | high (conv k=3) | mid (conv k=5) | low (AvgPool(4) + interp)
      -> shared Dense Temporal Kernel on each band (D -> S, depthwise conv of length K, S -> D)
      -> FFT gate (rFFT magnitude, channel mean, Conv1d, pooling, softmax) -> weighted sum
      -> Sparse Period Kernel (sliding aggregation, period-wise shared linear map) -> RevIN^-1
```

`num_bands` selects 2 (point, low), 3 (point, mid, low) or 4 bands. Code: `baselines/FEATHer/`.

## Repository

```
assets/                 figure of this README
run.py                  single entry point: plans and runs only the missing runs on GPUs (--check shows the plan)
baselines/FEATHer/      the model
baselines/<Name>/       wrappers of the compared models (official code cloned by setup_baselines.sh)
configs/<Name>.yaml     their official settings per dataset
scripts/train.py        training worker of all models
utils/                  data loading of the submitted results, GPU job queue
tools/results/          merging of result shards
tools/paper/            parameters, FLOPs and inference time of every model (complexity.py)
deployment/qemu/        C ports and the RAM budget check on an emulated Cortex-M3 (its README)
results/                written by the runs (baselines.csv)
```

Commands below run in this folder.

## Installation

Python 3.9 with PyTorch 2.5.1 and 2.8.0 was used.

```bash
# 1. PyTorch for your CUDA version: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
# 2. Compared models (official code) at the commits used, into baselines/<Name>/<Name>-main/
bash setup_baselines.sh
```

## Data

Datasets are read from `data/` in this folder, or from `../data/` when it does not exist (the layout of
[WDSLab/FEATHer](https://github.com/WDSLab/FEATHer)).

| Group | Datasets | Source |
|---|---|---|
| Long-term forecasting benchmarks (5) | ETTh1, ETTh2, Weather, Traffic (862 channels), Electricity | ETT, Weather and Traffic downloaded by `darts` on first use; Electricity from `electricity.csv` (LSTNet `electricity.txt.gz` values, hourly from 2012-01-01) |
| Sensor and energy data (3) | AirQuality (7 channels, hourly), SML (18 channels, 15-min), Solar (137 channels, 10-min) | `<name>/data.csv`: UCI Air Quality, UCI SML2010 without its day-of-week and three all-zero enthalpy columns, LSTNet Solar-Energy (`solar_AL.txt.gz`) with a 10-minute date column from 2006-01-01 |

ETTh1 and ETTh2 are split 12 / 4 / 4 months, the others 70 / 10 / 20 % in time order (`utils/data_loader.py`); each channel is standardised with the statistics of its training split. AirQuality's missing values (-200) are filled by linear interpolation, and its validation and test errors use
the measured values only (`<name>/observed.csv`).

## Experiments

Input length 96, horizons 96 / 192 / 336 / 720 (SML 24 / 48 / 96 / 192), batch 32, Adam (MDMLP-EIA: AdamW, as in its code), 50 epochs, no early
stopping. The validation and the test splits are evaluated after every epoch; the reported numbers are the test MSE,
MAE and COR of the epoch with the lowest validation MSE. Each compared model uses its official setting and
learning-rate schedule for the dataset where one exists, else its ETTh1 setting (MDMLP-EIA, with no official rows: its
defaults); on every dataset its learning rate is chosen from {0.1, 1, 10} x that setting's value. FEATHer's setting is chosen from 108 candidates (period 6 / 12 / 24 /
48, kernel 6 / 8 / 10, d_state 5 / 10 / 15, bands 2 / 3 / 4; a period must divide the horizon), then its learning rate
from {0.1, 1, 10} x 5e-3 with that setting. A learning rate chosen at x10 (x0.1) gets one more run at x100 (x0.01),
for every model. Choices use the lowest validation MSE of one run; the chosen setting is then run five times.

```bash
python run.py --models search --out results/search.csv          # settings
python run.py --feather_lr results/search.csv --out results/search.csv
python run.py --chosen results/search.csv --out results/final.csv
python run.py --check                                                                           # what is missing
```

`--data` restricts a command to some datasets and `--ngpu`, `--gpu`, `--jobs_per_gpu` spread it over GPUs. Runs
resume: a run with a result row in the output file is skipped.

## License

MIT (`LICENSE`). The compared models under `baselines/<Name>/<Name>-main/` keep their own licenses.
