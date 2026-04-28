"""
Correlation matrix construction, regularisation, and diagnostics.

Implements:
  - Sample correlation matrix from return / residual series
  - Pseudo-inverse via spectral truncation (paper's "relaxed pseudo-inverse")
  - Woodbury-based leave-one-out submatrix inverse
  - Diagnostic statistics (average off-diagonal correlation, condition number,
    eigenvalue spectrum)
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import eigh

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Correlation matrix construction
# ---------------------------------------------------------------------------

def build_correlation_matrix(
    returns: np.ndarray,
    ensure_psd: bool = True,
) -> np.ndarray:
    """
    Compute the sample correlation matrix from a (T x N) return array.

    Parameters
    ----------
    returns : np.ndarray
        Shape (T, N).  Rows are time, columns are assets.
    ensure_psd : bool
        If True, project to nearest PSD matrix if needed.

    Returns
    -------
    np.ndarray
        (N x N) symmetric correlation matrix with unit diagonal.
    """
    # Complete-case: drop rows with any NaN
    mask = np.all(np.isfinite(returns), axis=1)
    clean = returns[mask]

    if clean.shape[0] < 2:
        n = returns.shape[1]
        return np.eye(n)

    corr = np.corrcoef(clean, rowvar=False)
    # Enforce symmetry and unit diagonal
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)

    if ensure_psd:
        corr = nearest_psd(corr)
        np.fill_diagonal(corr, 1.0)  # Re-enforce unit diagonal after PSD projection

    return corr


def nearest_psd(matrix: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """
    Project a symmetric matrix to the nearest positive semi-definite matrix
    by clipping negative eigenvalues to epsilon.

    Parameters
    ----------
    matrix : np.ndarray
        Symmetric (N x N) matrix.
    epsilon : float
        Minimum eigenvalue floor.

    Returns
    -------
    np.ndarray
        PSD matrix.
    """
    vals, vecs = eigh(matrix)
    vals = np.maximum(vals, epsilon)
    psd = vecs @ np.diag(vals) @ vecs.T
    psd = (psd + psd.T) / 2.0
    # Note: unit diagonal is NOT forced here; callers that need a correlation
    # matrix should re-enforce np.fill_diagonal(psd, 1.0) after this call.
    return psd


# ---------------------------------------------------------------------------
# Pseudo-inverse via spectral truncation
# ---------------------------------------------------------------------------

def regularised_pseudo_inverse(
    corr: np.ndarray,
    target_condition: float = 1e3,
) -> Tuple[np.ndarray, int]:
    """
    Compute a regularised pseudo-inverse of a correlation matrix by
    spectral truncation: eigenvalues below a threshold are set to zero
    in the inverse, effectively dropping them.

    The threshold is chosen so that the retained inverse has a condition
    number at most `target_condition`.

    Parameters
    ----------
    corr : np.ndarray
        (N x N) symmetric correlation matrix.
    target_condition : float
        Maximum allowed condition number of the regularised inverse.

    Returns
    -------
    tuple
        (pinv, n_dropped) where pinv is the (N x N) pseudo-inverse and
        n_dropped is the number of eigenvalues discarded.
    """
    vals, vecs = eigh(corr)
    # Sort descending
    idx = np.argsort(vals)[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]

    # Threshold: keep eigenvalues >= max_val / target_condition
    max_val = vals[0]
    threshold = max_val / target_condition

    keep = vals >= threshold
    n_dropped = int(np.sum(~keep))

    inv_vals = np.where(keep, 1.0 / vals, 0.0)
    pinv = vecs @ np.diag(inv_vals) @ vecs.T
    pinv = (pinv + pinv.T) / 2.0

    return pinv, n_dropped


# ---------------------------------------------------------------------------
# Woodbury leave-one-out submatrix inverse
# ---------------------------------------------------------------------------

def woodbury_loo_inverses(
    corr: np.ndarray,
    full_inv: np.ndarray,
) -> np.ndarray:
    """
    Compute all leave-one-out submatrix inverses using the block-matrix
    (Schur complement) identity, which is equivalent to the Woodbury
    identity for rank-1 updates.

    For each index i, the (N-1)x(N-1) principal submatrix R_{JJ} (J = all
    except i) has inverse:

        R_{JJ}^{-1} = (full_inv_{JJ} - full_inv_{Ji} full_inv_{iJ} /
                        full_inv_{ii})

    This follows from the block-matrix inversion lemma (Schur complement).

    Parameters
    ----------
    corr : np.ndarray
        (N x N) correlation matrix (used only for shape; not inverted here).
    full_inv : np.ndarray
        Pre-computed inverse (or pseudo-inverse) of the full (N x N) matrix.

    Returns
    -------
    np.ndarray
        Shape (N, N-1, N-1).  Element [i] is the inverse of R_{JJ} for
        J = all indices except i.
    """
    n = corr.shape[0]
    loo_invs = np.empty((n, n - 1, n - 1), dtype=np.float64)

    for i in range(n):
        j_idx = np.delete(np.arange(n), i)
        # Block sub-matrices of full_inv
        A_inv_JJ = full_inv[np.ix_(j_idx, j_idx)]
        A_inv_Ji = full_inv[j_idx, i]          # shape (n-1,)
        A_inv_ii = full_inv[i, i]              # scalar

        # Schur complement formula
        loo_inv = A_inv_JJ - np.outer(A_inv_Ji, A_inv_Ji) / A_inv_ii
        loo_invs[i] = loo_inv

    return loo_invs


def woodbury_conditional_multipliers(
    corr: np.ndarray,
    full_inv: np.ndarray,
) -> np.ndarray:
    """
    Compute the conditional-mean multiplier vectors m_i = R_{i,J} R_{J,J}^{-1}
    for all i using the Woodbury / Schur-complement approach.

    Parameters
    ----------
    corr : np.ndarray
        (N x N) correlation matrix.
    full_inv : np.ndarray
        Pre-computed inverse of the full matrix.

    Returns
    -------
    np.ndarray
        Shape (N, N-1).  Row i is the multiplier vector for stock i.
    """
    n = corr.shape[0]
    multipliers = np.empty((n, n - 1), dtype=np.float64)

    for i in range(n):
        j_idx = np.delete(np.arange(n), i)
        R_iJ = corr[i, j_idx]                  # (n-1,)
        A_inv_JJ = full_inv[np.ix_(j_idx, j_idx)]
        A_inv_Ji = full_inv[j_idx, i]
        A_inv_ii = full_inv[i, i]

        loo_inv = A_inv_JJ - np.outer(A_inv_Ji, A_inv_Ji) / A_inv_ii
        multipliers[i] = R_iJ @ loo_inv

    return multipliers


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def matrix_diagnostics(corr: np.ndarray) -> Dict[str, float]:
    """
    Compute diagnostic statistics for a correlation matrix.

    Parameters
    ----------
    corr : np.ndarray
        (N x N) symmetric correlation matrix.

    Returns
    -------
    dict
        Keys: avg_off_diag_corr, condition_number, max_off_diag_corr,
              min_eigenvalue, max_eigenvalue, effective_rank.
    """
    n = corr.shape[0]
    # Off-diagonal elements
    mask = ~np.eye(n, dtype=bool)
    off_diag = corr[mask]

    vals = eigh(corr, eigvals_only=True)
    vals_pos = vals[vals > 0]

    cond = float(vals[-1] / vals[0]) if vals[0] > 0 else np.inf
    eff_rank = float(np.exp(-(vals_pos / vals_pos.sum() * np.log(vals_pos / vals_pos.sum())).sum())) if len(vals_pos) > 0 else 0.0

    return {
        "avg_off_diag_corr": float(np.mean(off_diag)),
        "condition_number": cond,
        "max_off_diag_corr": float(np.max(off_diag)),
        "min_eigenvalue": float(vals[0]),
        "max_eigenvalue": float(vals[-1]),
        "effective_rank": eff_rank,
        "n_assets": n,
    }
