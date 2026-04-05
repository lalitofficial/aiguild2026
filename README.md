# AI_Guild_APP_26

This directory now has a minimal Python data-project scaffold around the existing notebook workflow.

## Recommended Python

Use Python `3.12` when recreating the environment. The current notebook metadata targets Python `3.12.12`, and some ML packages used here can lag behind the newest Python releases.

## Quick Start

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

If `python3.12` is not available, use your local `python3`, but be aware the current `.venv` in this directory was created with Python `3.13.7`.

## Current Dependencies

The existing notebook imports:

- `numpy`
- `pandas`
- `dask[dataframe]`
- `scikit-learn`
- `lightgbm`
- `catboost`

`pyarrow` is also included in `requirements.txt` because Dask dataframe and parquet workflows typically need it locally.

## Layout

```text
.
├── artifacts/        # Generated outputs
├── data/
│   ├── raw/          # Source data snapshots
│   ├── interim/      # Intermediate transformed data
│   └── processed/    # Model-ready datasets
├── models/           # Trained model files
├── notebooks/        # New notebooks should go here
├── reports/          # Figures, tables, and exports
├── src/
│   └── ai_guild_app_26/
└── notebookb2b81e8ffc.ipynb
```

The existing notebook was left in place intentionally to avoid breaking any current references. New notebooks should be added under `notebooks/`.

## Backtesting

To evaluate improvements against the current notebook logic offline, run:

```bash
PYTHONPATH=src ./.venv/bin/python -m ai_guild_app_26.notebook_backtester
```

Or via Make:

```bash
make backtest
```

The backtester:

- mirrors the current notebook feature engineering and model stack
- uses forward-in-time folds instead of Kaggle submissions for comparison
- caches aggregated telemetry features under `artifacts/backtests/`
- writes per-fold metrics and out-of-fold predictions for experiment tracking
# aiguild2026
