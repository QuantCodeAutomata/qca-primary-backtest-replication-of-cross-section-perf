"""
Woodbury computational benchmark (Experiment 3).

Benchmarks runtime and numerical equivalence of:
  Method A – direct inversion of each leave-one-out submatrix R_{JJ}
  Method B – Woodbury / Schur-complement reuse of the full-matrix inverse

The Woodbury identity (paper notation):
    (R + UV)^{-1} = R^{-1} - R^{-1} U (I + V R^{-1} U)^{-1} V R^{-1}

In practice we use the block-matrix (Schur complement) identity for
principal submatrices, which is equivalent and more numerically stable:
    R_{JJ}^{-1} = (R^{-1}_{JJ}) - (R^{-1}_{Ji})(R^{-1}_{iJ}) / R^{-1}_{ii}

This avoids re-inverting from scratch for each leave-one-out submatrix.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Synthetic matrix generation
# ---------------------------------------------------------------------------

def generate_synthetic_correlation_matrix(
    n: int,
    avg_corr: float = 0.10,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a synthetic positive-definite correlation matrix with
    approximately `avg_corr` average off-diagonal correlation.

    Uses a one-factor model: R = (1-rho)*I + rho*11' where rho is chosen
    to match the target average correlation.

    Parameters
    ----------
    n : int
        Matrix dimension.
    avg_corr : float
        Target average off-diagonal correlation.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        (n x n) symmetric positive-definite correlation matrix.
    """
    rng = np.random.default_rng(seed)
    # One-factor model
    rho = avg_corr
    R = rho * np.ones((n, n)) + (1 - rho) * np.eye(n)
    # Add small idiosyncratic noise for realism
    noise = rng.standard_normal((n, n)) * 0.02
    noise = (noise + noise.T) / 2.0
    R = R + noise
    np.fill_diagonal(R, 1.0)
    # Ensure PSD
    vals, vecs = np.linalg.eigh(R)
    vals = np.maximum(vals, 1e-6)
    R = vecs @ np.diag(vals) @ vecs.T
    # Normalise to correlation matrix
    d = np.sqrt(np.diag(R))
    R = R / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    return R


# ---------------------------------------------------------------------------
# Method A: direct inversion
# ---------------------------------------------------------------------------

def method_a_direct(
    R: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute all leave-one-out submatrix inverses by direct inversion.

    For each i, explicitly form R_{JJ} and invert it.

    Parameters
    ----------
    R : np.ndarray
        (n x n) correlation matrix.

    Returns
    -------
    tuple
        (loo_invs, multipliers) where:
          loo_invs[i] is the (n-1 x n-1) inverse of R_{JJ}
          multipliers[i] is the (n-1,) vector R_{i,J} R_{J,J}^{-1}
    """
    n = R.shape[0]
    loo_invs = np.empty((n, n - 1, n - 1), dtype=np.float64)
    multipliers = np.empty((n, n - 1), dtype=np.float64)

    for i in range(n):
        j_idx = np.delete(np.arange(n), i)
        R_JJ = R[np.ix_(j_idx, j_idx)]
        R_iJ = R[i, j_idx]

        try:
            R_JJ_inv = np.linalg.inv(R_JJ)
        except np.linalg.LinAlgError:
            R_JJ_inv = np.linalg.pinv(R_JJ)

        loo_invs[i] = R_JJ_inv
        multipliers[i] = R_iJ @ R_JJ_inv

    return loo_invs, multipliers


# ---------------------------------------------------------------------------
# Method B: Woodbury / Schur-complement
# ---------------------------------------------------------------------------

def method_b_woodbury(
    R: np.ndarray,
    R_inv: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute all leave-one-out submatrix inverses using the Schur-complement
    (Woodbury) identity, reusing the pre-computed full-matrix inverse.

    Block-matrix identity (Schur complement):
        R_{JJ}^{-1} = R^{-1}_{JJ} - R^{-1}_{Ji} R^{-1}_{iJ} / R^{-1}_{ii}

    This avoids re-inverting from scratch for each i.

    Parameters
    ----------
    R : np.ndarray
        (n x n) correlation matrix.
    R_inv : np.ndarray, optional
        Pre-computed inverse of R.  If None, computed internally.

    Returns
    -------
    tuple
        (loo_invs, multipliers) — same structure as method_a_direct.
    """
    n = R.shape[0]

    if R_inv is None:
        try:
            R_inv = np.linalg.inv(R)
        except np.linalg.LinAlgError:
            R_inv = np.linalg.pinv(R)

    loo_invs = np.empty((n, n - 1, n - 1), dtype=np.float64)
    multipliers = np.empty((n, n - 1), dtype=np.float64)

    for i in range(n):
        j_idx = np.delete(np.arange(n), i)
        R_iJ = R[i, j_idx]

        # Schur complement formula using full inverse
        A_inv_JJ = R_inv[np.ix_(j_idx, j_idx)]
        A_inv_Ji = R_inv[j_idx, i]
        A_inv_ii = R_inv[i, i]

        loo_inv = A_inv_JJ - np.outer(A_inv_Ji, A_inv_Ji) / max(A_inv_ii, 1e-12)
        loo_invs[i] = loo_inv
        multipliers[i] = R_iJ @ loo_inv

    return loo_invs, multipliers


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

def benchmark_single(
    R: np.ndarray,
    n_repeats: int = 5,
) -> Dict[str, float]:
    """
    Benchmark Method A vs Method B on a single matrix.

    Parameters
    ----------
    R : np.ndarray
        (n x n) correlation matrix.
    n_repeats : int
        Number of repetitions for timing.

    Returns
    -------
    dict
        Keys: n, time_a_median, time_b_median, speedup,
              max_abs_error_multipliers, rel_frob_error.
    """
    n = R.shape[0]

    # Warm up
    _ = method_a_direct(R)
    _ = method_b_woodbury(R)

    # Time Method A
    times_a = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        loo_a, mult_a = method_a_direct(R)
        times_a.append(time.perf_counter() - t0)

    # Pre-compute full inverse for Method B (outside timing loop for fair comparison
    # of the per-day cost when the full inverse is already available)
    try:
        R_inv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        R_inv = np.linalg.pinv(R)

    # Time Method B (including full inversion to be conservative)
    times_b_full = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        try:
            R_inv_local = np.linalg.inv(R)
        except np.linalg.LinAlgError:
            R_inv_local = np.linalg.pinv(R)
        loo_b, mult_b = method_b_woodbury(R, R_inv_local)
        times_b_full.append(time.perf_counter() - t0)

    time_a = float(np.median(times_a))
    time_b = float(np.median(times_b_full))
    speedup = time_a / time_b if time_b > 0 else np.inf

    # Numerical comparison
    max_abs_err = float(np.max(np.abs(mult_a - mult_b)))
    frob_a = float(np.linalg.norm(mult_a))
    rel_frob = float(np.linalg.norm(mult_a - mult_b)) / max(frob_a, 1e-12)

    return {
        "n": n,
        "time_a_median_s": time_a,
        "time_b_median_s": time_b,
        "speedup": speedup,
        "max_abs_error_multipliers": max_abs_err,
        "rel_frob_error": rel_frob,
    }


def run_woodbury_benchmark(
    dimensions: Optional[List[int]] = None,
    avg_corr: float = 0.10,
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Run the Woodbury benchmark across multiple matrix dimensions.

    Parameters
    ----------
    dimensions : list of int, optional
        Matrix sizes to test.  Defaults to [50, 100, 200, 300, 500].
    avg_corr : float
        Average off-diagonal correlation for synthetic matrices.
    n_repeats : int
        Timing repetitions per dimension.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Benchmark results with columns: n, time_a_median_s, time_b_median_s,
        speedup, max_abs_error_multipliers, rel_frob_error.
    """
    if dimensions is None:
        dimensions = [50, 100, 200, 300, 500]

    records = []
    for n in dimensions:
        logger.info("Benchmarking n=%d ...", n)
        R = generate_synthetic_correlation_matrix(n, avg_corr=avg_corr, seed=seed)
        result = benchmark_single(R, n_repeats=n_repeats)
        records.append(result)
        logger.info(
            "  n=%d: A=%.4fs, B=%.4fs, speedup=%.2fx, max_err=%.2e",
            n, result["time_a_median_s"], result["time_b_median_s"],
            result["speedup"], result["max_abs_error_multipliers"],
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_woodbury_speedup(
    benchmark_df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot speedup ratio vs matrix dimension.

    Parameters
    ----------
    benchmark_df : pd.DataFrame
        Output of run_woodbury_benchmark.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    ax1.plot(benchmark_df["n"], benchmark_df["speedup"], "o-", color="steelblue",
             linewidth=2, markersize=8)
    ax1.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax1.set_xlabel("Matrix Dimension n")
    ax1.set_ylabel("Speedup (Method A / Method B)")
    ax1.set_title("Woodbury Speedup vs Matrix Dimension")
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.semilogy(benchmark_df["n"], benchmark_df["time_a_median_s"], "o-",
                 color="tomato", label="Method A (direct)", linewidth=2)
    ax2.semilogy(benchmark_df["n"], benchmark_df["time_b_median_s"], "s-",
                 color="steelblue", label="Method B (Woodbury)", linewidth=2)
    ax2.set_xlabel("Matrix Dimension n")
    ax2.set_ylabel("Median Runtime (seconds)")
    ax2.set_title("Runtime Comparison")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved Woodbury benchmark plot to %s", save_path)

    return fig
