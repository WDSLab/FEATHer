# FEATHer

FEATHer is a family of lightweight models for long-horizon multivariate time series forecasting under tight memory
budgets. Each version has its own folder, paper, and instructions.

| Version | Folder | Paper | Scope |
|---|---|---|---|
| v1 | `v1/` (to be added) | Preprint: [arXiv:2601.11350](https://arxiv.org/abs/2601.11350) | The first FEATHer model |
| v2 | [`v2/`](v2/) | *FEATHer: Lightweight long-horizon forecasting on microcontrollers for manufacturing systems* (in preparation) | Forecasting on a microcontroller: six industrial datasets, size-budgeted comparison with lightweight models, C ports measured on STM32 boards |

Author: Jaehoon Lee ([@ijaehun](https://github.com/ijaehun)) · questions via GitHub Issues

<p align="center">
  <img src="v2/assets/overallframework.svg" alt="FEATHer v2 overall framework" width="100%"/>
</p>
<p align="center">Overall framework of FEATHer v2.</p>

## Repository

```
data/    datasets shared by all versions (not tracked by git)
v1/      FEATHer v1 (to be added)
v2/      FEATHer v2: model, compared models, training, C ports, and board tools
LICENSE
```

## Quick start

```bash
git clone https://github.com/WDSLab/FEATHer.git
cd FEATHer/v2
# PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
bash setup_baselines.sh
```

Then place the datasets that v2 uses in `data/` and follow [`v2/README.md`](v2/README.md).

## Data

All versions read datasets from `data/` at the repository top (not tracked by git). The versions use different
datasets; the README of each version describes how to prepare them.

| Version | Folders in `data/` | Downloaded on first use |
|---|---|---|
| v1 | to be added | to be added |
| v2 | `Steel/`, `WindSCADA/`, `BlastFurnace/`, `MetroPT3/`, `N2O/`, `EWELD/` | ETTh1, ETTh2, ETTm1, ETTm2, Weather (by `darts`) |

## License

MIT (`LICENSE`). Within each version, the compared models cloned under `<version>/baselines/<Name>/<Name>-main/` keep
their own licenses, and adapted third-party files carry their own license notes (for example
`v2/deployment/board/src/LICENSE_pocketfft.md`).

## Citation

Citation entries will be added when the papers are published.
