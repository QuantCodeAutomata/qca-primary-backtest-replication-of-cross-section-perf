# CSPR Replication Repository – Agent Knowledge

## Repository Purpose
Replication of the Cross-Section Performance Reversion (CSPR) paper across three experiments:
- **Exp 1**: Primary backtest (2011-2017, 100 most traded US stocks, 12 strategy variants)
- **Exp 2**: Matrix diagnostics (raw vs market-net correlation matrices)
- **Exp 3**: Woodbury computational benchmark

## Package Structure
```
cspr/
  __init__.py          – Package init
  data.py              – Massive API data fetching
  garch_utils.py       – GARCH(1,1) fitting and recursive updates (arch library)
  matrix_utils.py      – Correlation matrix construction, regularisation, Woodbury
  signals.py           – CSPR signal variants S1, S2, S3
  portfolio.py         – Hedging (H0-H3), weight normalisation, factor exposures
  universe.py          – Dynamic universe maintenance, data-quality filter
  backtest.py          – Main backtest engine
  diagnostics.py       – Matrix diagnostics for Exp 2
  woodbury_benchmark.py – Woodbury benchmark for Exp 3
  visualisation.py     – All plots (matplotlib/seaborn)
tests/                 – pytest test suite
results/               – Output directory (plots, CSVs, RESULTS.md)
run_experiments.py     – Main entry point
```

## Key Implementation Choices
- **Universe**: Top-100 by trailing 63-day average daily dollar volume
- **Monthly refit**: First trading day of each calendar month
- **GARCH window**: 200 trading days
- **Correlation window**: 200 trading days
- **Beta estimation window**: 252 trading days
- **Factor exposure window**: 252 trading days
- **Volatility factor**: Long 20 lowest-vol / short 20 highest-vol (21-day trailing vol)
- **Weight normalisation**: Unit gross exposure (sum |w_i| = 1)
- **Rank transform (S3)**: Centered percentile ranks in [-0.5, 0.5]
- **Matrix regularisation**: Spectral truncation to target condition number 1000
- **Woodbury**: Schur-complement / block-matrix identity (equivalent to Woodbury)

## Libraries Used
- `arch` – GARCH(1,1) fitting (Context7 confirmed)
- `numpy/scipy` – Linear algebra, matrix operations
- `pandas` – Time series management
- `matplotlib/seaborn` – All visualisations
- `massive` – Data fetching (MASSIVE_TOKEN env var required)

## Running
```bash
# With synthetic data (no API key needed)
USE_SYNTHETIC=1 python run_experiments.py

# With live data
MASSIVE_TOKEN=<key> python run_experiments.py

# Tests
pytest tests/ -v
```

## Environment Variables
- `MASSIVE_TOKEN` – Massive API key for live data
- `USE_SYNTHETIC` – Set to '1' to use synthetic data

## Paper Target Values
- S1_H0 Sharpe: ~0.263
- S2_H0 Sharpe: ~0.972
- S2_H3 Sharpe: ~1.235
- S3_H3 Sharpe: ~1.278
- Raw avg correlation: ~0.245
- Residual avg correlation: ~0.053
- Raw condition number: ~3.78e3
- Stabilised condition number: ~8.30e1
- Woodbury speedup at n=500: ~18.3x
