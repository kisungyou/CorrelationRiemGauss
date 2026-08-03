"""Notebook-friendly helpers for the rolling-correlation application."""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_TICKERS = ("SPY", "EFA", "IEF", "GLD")


def synthetic_price_panel(
    *,
    n_days: int = 900,
    tickers: tuple[str, ...] = DEFAULT_TICKERS,
    seed: int = 20260727,
) -> pd.DataFrame:
    """Create a deterministic regime-switching price panel for offline checks."""
    if len(tickers) != 4:
        raise ValueError("The public synthetic design currently expects four tickers.")
    rng = np.random.default_rng(seed)
    corr_a = np.array(
        [[1.0, 0.75, -0.35, 0.05], [0.75, 1.0, -0.25, 0.12],
         [-0.35, -0.25, 1.0, 0.08], [0.05, 0.12, 0.08, 1.0]]
    )
    corr_b = np.array(
        [[1.0, 0.55, -0.05, 0.20], [0.55, 1.0, 0.02, 0.25],
         [-0.05, 0.02, 1.0, 0.40], [0.20, 0.25, 0.40, 1.0]]
    )
    daily_vol = np.array([0.012, 0.013, 0.006, 0.010])
    returns = np.empty((n_days, 4))
    for day in range(n_days):
        corr = corr_a if (day // 225) % 2 == 0 else corr_b
        covariance = np.outer(daily_vol, daily_vol) * corr
        returns[day] = rng.multivariate_normal(np.zeros(4), covariance)
    dates = pd.bdate_range("2018-01-02", periods=n_days)
    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


def rolling_correlations(
    prices: pd.DataFrame,
    *,
    window: int = 60,
    stride: int = 20,
    min_eigenvalue: float = 1e-8,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Convert prices to full-rank rolling correlation matrices."""
    log_returns = np.log(prices).diff().dropna()
    matrices: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    for start in range(0, len(log_returns) - window + 1, stride):
        stop = start + window
        block = log_returns.iloc[start:stop]
        corr = block.corr().to_numpy(dtype=float)
        eig = np.linalg.eigvalsh(corr)
        valid = bool(np.isfinite(corr).all() and eig[0] > min_eigenvalue)
        if valid:
            matrices.append(corr)
        lower = corr[np.tril_indices(corr.shape[0], k=-1)]
        rows.append(
            {
                "window_id": len(rows),
                "window_start": block.index[0],
                "window_end": block.index[-1],
                "min_eigenvalue": float(eig[0]),
                "condition_number": float(eig[-1] / eig[0]),
                "mean_offdiag": float(lower.mean()),
                "valid_full_rank": valid,
            }
        )
    return np.asarray(matrices), pd.DataFrame(rows)
