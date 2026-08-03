"""Helpers for the centered-prior comparison notebook."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _block(p: int, rho: float, pair: tuple[int, int]) -> np.ndarray:
    matrix = np.eye(p)
    i, j = pair
    matrix[i, j] = matrix[j, i] = rho
    return matrix


def scenario_matrices(name: str, p: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return the true correlation and fixed QA template for one scenario."""
    if p != 3:
        raise ValueError("The released prior experiment is specified for p=3.")
    template = _block(p, 0.55, (0, 1))
    if name == "identity":
        return np.eye(p), np.eye(p)
    if name == "matched_block":
        return template.copy(), template.copy()
    if name == "misspecified_center":
        return _block(p, 0.55, (1, 2)), template.copy()
    if name == "near_boundary":
        return _block(p, 0.85, (0, 1)), template.copy()
    raise ValueError(f"Unknown scenario: {name}")


def apply_corrected_coverage(
    replications: pd.DataFrame, corrected: pd.DataFrame
) -> pd.DataFrame:
    """Replace the historical coverage column with strict-lower-triangle coverage."""
    keys = ["scenario", "rep", "prior"]
    result = replications.drop(columns=["coverage90_offdiag"], errors="ignore").merge(
        corrected[keys + ["coverage90_offdiag"]], on=keys, how="left", validate="one_to_one"
    )
    if result["coverage90_offdiag"].isna().any():
        raise ValueError("Corrected coverage is missing for one or more replication rows.")
    return result
