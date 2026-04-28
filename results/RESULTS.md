# CSPR Replication – Experiment Results

## Experiment 1: Primary CSPR Backtest (2011-2017)

### Strategy Variant Performance Metrics

|   sharpe_ratio |   annualised_return |   annualised_vol |   max_drawdown |   return_per_trade |   n_trades | variant   |
|---------------:|--------------------:|-----------------:|---------------:|-------------------:|-----------:|:----------|
|     0.152056   |         0.00617585  |        0.0406157 |      -0.130879 |        2.45073e-05 |       1824 | S1_H2     |
|     0.148572   |         0.00596818  |        0.0401702 |      -0.151235 |        2.36832e-05 |       1824 | S1_H1     |
|     0.140412   |         0.00557441  |        0.0397004 |      -0.160697 |        2.21207e-05 |       1824 | S1_H3     |
|     0.119532   |         0.00455945  |        0.0381442 |      -0.147555 |        1.80931e-05 |       1824 | S2_H2     |
|     0.11568    |         0.00472719  |        0.0408642 |      -0.132393 |        1.87587e-05 |       1824 | S1_H0     |
|     0.0794475  |         0.00298137  |        0.0375263 |      -0.155215 |        1.18308e-05 |       1824 | S2_H3     |
|     0.0740013  |         0.00283473  |        0.0383065 |      -0.147571 |        1.12489e-05 |       1824 | S2_H0     |
|     0.0739495  |         0.00280123  |        0.0378804 |      -0.152011 |        1.1116e-05  |       1824 | S2_H1     |
|     0.00649193 |         0.000215269 |        0.0331595 |      -0.115803 |        8.54243e-07 |       1824 | S3_H2     |
|    -0.0275023  |        -0.000898722 |        0.0326781 |      -0.123143 |       -3.56636e-06 |       1824 | S3_H3     |
|    -0.035795   |        -0.00117795  |        0.0329081 |      -0.119672 |       -4.67439e-06 |       1824 | S3_H1     |
|    -0.0397317  |        -0.00131937  |        0.033207  |      -0.115325 |       -5.2356e-06  |       1824 | S3_H0     |

### Implementation Choices

| Choice | Value |
|--------|-------|
| Universe | Top-100 US stocks by trailing 63-day average daily dollar volume |
| Monthly refit | First trading day of each calendar month |
| GARCH window | 200 trading days |
| Correlation window | 200 trading days |
| Beta estimation window | 252 trading days |
| Factor exposure window | 252 trading days |
| Volatility factor | Long 20 lowest-vol / short 20 highest-vol (21-day trailing vol) |
| Weight normalisation | Unit gross exposure (sum |w_i| = 1) |
| Transaction costs | None (base replication) |
| Rank transform (S3) | Centered percentile ranks in [-0.5, 0.5] |
| Matrix regularisation | Spectral truncation to target condition number 1000 |

### Paper Target Sharpe Ratios (approximate)

| Variant | Paper Target | Notes |
|---------|-------------|-------|
| S1_H0 (raw/no hedge) | ~0.263 | Weakest baseline |
| S2_H0 (market-net/no hedge) | ~0.972 | Market-net improvement |
| S2_H3 (market-net/both hedges) | ~1.235 | Best hedged |
| S3_H3 (ranked/both hedges) | ~1.278 | Best overall |

---

## Experiment 2: Matrix Diagnostics

### Diagnostic Statistics Summary

|       | date                |   n_stocks |   raw_avg_corr |   raw_cond |   raw_cond_reg |   raw_n_dropped |   resid_avg_corr |   resid_cond |   resid_cond_reg |   resid_n_dropped |
|:------|:--------------------|-----------:|---------------:|-----------:|---------------:|----------------:|-----------------:|-------------:|-----------------:|------------------:|
| count | 12                  |         12 |     12         |     12     |        12      |        12       |     12           |      12      |          12      |                12 |
| mean  | 2014-06-18 00:00:00 |        150 |      0.368103  |   5828.36  |      1185.59   |        17.9167  |     -0.000257352 |     182.055  |         182.055  |                 0 |
| min   | 2011-01-03 00:00:00 |        150 |      0.327163  |   4473.8   |      1122.2    |        14       |     -0.00130594  |     146.91   |         146.91   |                 0 |
| 25%   | 2012-09-24 12:00:00 |        150 |      0.361254  |   5482.56  |      1156      |        18       |     -0.000911881 |     165.687  |         165.687  |                 0 |
| 50%   | 2014-06-18 00:00:00 |        150 |      0.373974  |   5812.72  |      1177.85   |        18       |     -0.000296426 |     177.584  |         177.584  |                 0 |
| 75%   | 2016-03-10 12:00:00 |        150 |      0.380122  |   6277.18  |      1210.53   |        19       |      0.000428532 |     190.926  |         190.926  |                 0 |
| max   | 2017-12-01 00:00:00 |        150 |      0.393767  |   6952.89  |      1248.53   |        20       |      0.000695441 |     234.508  |         234.508  |                 0 |
| std   | nan                 |          0 |      0.0202877 |    702.571 |        40.2919 |         1.72986 |      0.00075212  |      25.8058 |          25.8058 |                 0 |

### Key Findings

- Average raw-return correlation: **0.3681** (paper: ~0.245)
- Average market-net residual correlation: **-0.0003** (paper: ~0.053)
- Average raw condition number: **5.83e+03** (paper: ~3.78e3)
- Average residual condition number: **1.82e+02**
- Average raw condition number (regularised): **1.19e+03** (paper: ~8.30e1)

---

## Experiment 3: Woodbury Computational Benchmark

### Runtime and Speedup Results

|   n |   time_a_median_s |   time_b_median_s |   speedup |   max_abs_error_multipliers |   rel_frob_error |
|----:|------------------:|------------------:|----------:|----------------------------:|-----------------:|
|  50 |        0.00594446 |        0.00213539 |   2.78379 |                 1.31839e-16 |      8.71295e-16 |
| 100 |        0.0812247  |        0.0116132  |   6.99417 |                 1.38778e-16 |      1.17739e-15 |
| 200 |        0.468676   |        0.132541   |   3.53607 |                 1.80411e-16 |      1.59038e-15 |
| 300 |        1.59993    |        0.416338   |   3.84286 |                 2.1684e-16  |      1.95124e-15 |
| 500 |        8.51677    |        1.8181     |   4.68443 |                 5.55112e-16 |      2.71603e-15 |

### Key Findings

- Maximum speedup achieved: **6.99x** at n=100
- Speedup at n=500: **4.68x** (paper: ~18.3x)
- Maximum numerical error: **5.55e-16** (machine precision expected)

---

## Plots Generated

- `exp1_cumulative_returns.png` – Cumulative returns for all 12 variants
- `exp1_grouped_cumulative.png` – Cumulative returns grouped by signal type
- `exp1_sharpe_comparison.png` – Sharpe ratio bar chart
- `exp1_return_histograms.png` – Daily return distributions
- `exp2_correlation_heatmaps.png` – Raw vs residual correlation heatmaps
- `exp2_eigenvalue_spectra.png` – Eigenvalue spectra comparison
- `exp3_woodbury_speedup.png` – Woodbury speedup vs matrix dimension
