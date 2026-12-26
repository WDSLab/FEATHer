# FEATHer

FEATHer is a lightweight model for long-horizon multivariate time series forecasting under tight memory budgets.
The first model is kept in `v1/`; later versions (v2, ...) develop it further. Each version has its own folder,
paper, and instructions.

| Version | Folder | Paper | Scope |
|---|---|---|---|
| v1 | [`v1/`](v1/) | Preprint: *FEATHer: Fourier-Efficient Adaptive Temporal Hierarchy Forecaster for Time-Series Forecasting*, [arXiv:2601.11350](https://arxiv.org/abs/2601.11350) | The first FEATHer model, evaluated on standard benchmarks and sensor and energy data |
| v2 | [`v2/`](v2/) | *FEATHer v2: Lightweight long-horizon forecasting on microcontrollers for manufacturing systems* (under review) | Forecasting on a microcontroller: six industrial datasets, size-budgeted comparison with lightweight models, C ports measured on STM32 boards |

Author: Jaehoon Lee ([@ijaehun](https://github.com/ijaehun)) · questions via GitHub Issues

## Version history

Both versions split the input into frequency bands, weight the bands with a gate computed from the input spectrum,
and forecast with a SparseTSF-style head. v2 changes the following parts of v1.

| Part | v1 | v2 |
|---|---|---|
| Input projection | Linear layer over channels | removed |
| Bands | 2 to 4 (POINT filter of size 1, optional HIGH band) | 1 to 3 (POINT filter of tuned size, default 3, no HIGH band) |
| Temporal mixing | a shared temporal kernel applied to each band | removed; a residual MLP after the band sum |
| Gate | amplitude spectrum -> channel mean -> Conv -> average -> softmax | energy share of equal-width frequency slices (log) -> Linear -> softmax, starting from equal weights |
| Channels | separate filter weights for each channel | the same weights for every channel |
| Evaluation | standard benchmarks, sensor and energy data | industrial datasets and benchmarks, size budgets, measurements on microcontrollers |

<p align="center">
  <img src="v1/assets/overallframework.jpeg" alt="FEATHer (v1) overall framework" width="100%"/>
</p>
<p align="center">Overall framework of FEATHer (v1).</p>

<p align="center">
  <img src="v2/assets/overallframework.svg" alt="FEATHer v2 overall framework" width="100%"/>
</p>
<p align="center">Overall framework of FEATHer v2.</p>

## Repository

```
data/    datasets shared by all versions (not tracked by git)
v1/      FEATHer (the first model): model, compared models, training
v2/      FEATHer v2: model, compared models, training, C ports, and board tools
LICENSE
```

## Data

All versions read datasets from `data/` at the repository top (not tracked by git). Datasets are listed in the order
the versions added them; prepare only those of the version you run. The README of each version describes how.

| Datasets | Added in | Used by | How to get |
|---|---|---|---|
| ETTh1, ETTh2, Weather | v1 | v1, v2 | downloaded by `darts` on first use |
| Traffic | v1 | v1 | downloaded by `darts` on first use |
| AirQuality, SML, Solar, Electricity | v1 | v1 | files in `data/` (see [`v1/README.md`](v1/README.md)) |
| ETTm1, ETTm2 | v2 | v2 | downloaded by `darts` on first use |
| Steel, WindSCADA, BlastFurnace, MetroPT3, N2O, EWELD | v2 | v2 | files in `data/<name>/` (see [`v2/README.md`](v2/README.md)) |

## Quick start

```bash
git clone https://github.com/WDSLab/FEATHer.git
cd FEATHer/v2          # the version you run
# PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
bash setup_baselines.sh
```

Then place the datasets that this version uses (table above) in `data/` and follow the README of the version.

## License

MIT (`LICENSE`). Within each version, the compared models cloned under `<version>/baselines/<Name>/<Name>-main/` keep
their own licenses, and adapted third-party files carry their own license notes (for example
`v2/deployment/board/src/LICENSE_pocketfft.md`).

## Citation

Citation entries will be added when the papers are published.
