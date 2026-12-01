# FEATHer

FEATHer is an ultra-lightweight model for long-horizon (H = 96 to 720) multivariate forecasting under parameter
budgets of a few thousand weights or fewer. This repository holds the model as submitted to IEEE TPAMI and the code
that runs the three compared models added in the revision (TimeMixer, MDMLP-EIA, DiPE-Linear) under the procedure of
the submitted results.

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
scripts/train.py        training worker of the added models
utils/                  data loading of the submitted results, GPU job queue
tools/results/          merging of result shards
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
| Long-term forecasting benchmarks (5) | ETTh1, ETTh2, Weather, Traffic (first 162 channels), Electricity | ETT, Weather and Traffic downloaded by `darts` on first use; Electricity from `electricity.csv` |
| Sensor and energy data (3) | AirQuality (7 channels, hourly), SML (17 channels, 15-min), Solar (137 channels, hourly) | `<name>/data.csv`: UCI Air Quality, UCI SML2010 without its three enthalpy columns, NREL solar power of 2020 |

ETTh1 and ETTh2 are split 12 / 4 / 4 months, Weather months 0-4 / 8-9 / 11-13 (train / validation / test, `utils/data_loader.py`), the others
70 / 10 / 20 % in time order; each channel is standardised with the statistics of its training split. Solar here is an
hourly NREL series, not the 10-minute Solar-Energy set of LSTNet.

## Experiments

Procedure of the submitted results, used for the added models: input length 96, horizons 96 / 192 / 336 / 720
(SML 24 / 48 / 96 / 192), batch 32, Adam, 50 epochs, MSE loss, no early stopping. The test split is evaluated after
every epoch and the lowest test MSE and the lowest test MAE over the epochs are reported. Three runs (seeds 2025 to
2027) per dataset and horizon. Each model uses its official setting for the dataset where one exists, otherwise its
ETTh1 setting, and its official learning-rate schedule.

```bash
python run.py --check                               # what is missing
python run.py --ngpu 3 --jobs_per_gpu 2
python tools/results/merge_incoming.py              # results/_incoming/ -> results/baselines.csv
```

Runs resume: a run with a result row is skipped.

## License

MIT (`LICENSE`). The compared models under `baselines/<Name>/<Name>-main/` keep their own licenses.
