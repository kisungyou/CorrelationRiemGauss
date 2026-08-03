"""Small deterministic runs used by the public notebooks.

These functions are deliberately modest.  They exercise the same public
implementation as the paper-scale studies without pretending that an
interactive notebook can repeat a multi-day Monte Carlo grid.
"""

from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np
import pandas as pd

from .core import rgcorr


def center_for(p: int, name: str) -> np.ndarray:
    """Return one of the centers used in the numerical studies."""
    if name == "identity":
        return np.eye(p)
    if name == "block":
        return rgcorr.block_correlation(p, 0.55)
    if name == "equicorr":
        return rgcorr.equicorrelation(p, 0.35)
    if name == "near_boundary":
        rho = 0.82 if p == 3 else 0.55
        return rgcorr.equicorrelation(p, rho)
    raise ValueError(f"Unknown center: {name}")


def run_p2_validation(
    *,
    repetitions: int = 20,
    n: int = 50,
    z0: float = 0.55,
    sigma: float = 0.7,
    sampler_size: int = 300,
    seed: int = 20260709,
) -> pd.DataFrame:
    """Run a quick version of the exact two-dimensional validation."""
    rows: list[dict[str, float | int]] = []
    center = np.array([[1.0, np.tanh(z0)], [np.tanh(z0), 1.0]])
    for rep in range(repetitions):
        model = rgcorr(2, random_state=seed + rep)
        rng = np.random.default_rng(seed + 10_000 + rep)
        z = z0 + sigma / np.sqrt(2.0) * rng.standard_normal(n)
        correlations = np.tanh(z)
        sample = [np.array([[1.0, r], [r, 1.0]]) for r in correlations]
        fit = model.fit_p2_mle(sample)
        draws = model.sample(center, sigma, sampler_size, method="p2", seed=seed + rep)
        sampled_z = np.arctanh(np.clip(draws.samples[:, 0, 1], -1 + 1e-14, 1 - 1e-14))
        rows.append(
            {
                "rep": rep,
                "n": n,
                "z0": z0,
                "sigma_true": sigma,
                "zhat": fit.details["zhat"],
                "sigma_hat": fit.sigma,
                "center_r_hat": fit.center[0, 1],
                "sampler_z_mean": float(sampled_z.mean()),
                "sampler_z_var": float(sampled_z.var(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def run_normalizer_demo(
    *,
    p: int = 3,
    center: str = "block",
    sigmas: Iterable[float] = (0.25,),
    methods: Iterable[str] = ("leading", "laplace", "importance", "rqmc"),
    n_samples: int = 128,
    seed: int = 20260709,
) -> pd.DataFrame:
    """Compare normalizer methods on a small grid."""
    model = rgcorr(p, distance_restarts=1, random_state=seed)
    matrix = center_for(p, center)
    rows: list[dict[str, float | int | str | bool]] = []
    for sigma in sigmas:
        for offset, method in enumerate(methods):
            started = time.perf_counter()
            try:
                kwargs = {}
                if method in {"importance", "rqmc"}:
                    kwargs = {"n_samples": n_samples, "seed": seed + offset}
                result = model.log_normalizing_constant(
                    matrix, sigma, method=method, return_result=True, **kwargs
                )
                rows.append(
                    {
                        "p": p,
                        "center": center,
                        "sigma": sigma,
                        "method": method,
                        "logZ": result.logZ,
                        "ess": result.ess,
                        "mcse_logZ": result.mcse_logZ,
                        "elapsed": time.perf_counter() - started,
                        "success": True,
                    }
                )
            except Exception as exc:  # retained so the notebook shows failures
                rows.append(
                    {
                        "p": p,
                        "center": center,
                        "sigma": sigma,
                        "method": method,
                        "logZ": np.nan,
                        "ess": np.nan,
                        "mcse_logZ": np.nan,
                        "elapsed": time.perf_counter() - started,
                        "success": False,
                        "message": repr(exc),
                    }
                )
    return pd.DataFrame(rows)


def run_mle_demo(
    *,
    n: int = 6,
    sigma: float = 0.25,
    seed: int = 20260709,
) -> pd.DataFrame:
    """Exercise sampling, a Frechet fit, and a Laplace-likelihood fit."""
    model = rgcorr(3, distance_restarts=1, distance_maxiter=80, random_state=seed)
    truth = center_for(3, "block")
    # A small proposal draw is a workflow check, not a paper-scale experiment.
    sampled = model.sample(
        truth,
        sigma,
        n,
        method="rqmc-sir",
        n_proposal=64,
        proposal_scale=2.0,
        seed=seed,
    )
    data = list(sampled.samples)
    started = time.perf_counter()
    frechet = model.fit_frechet(data, maxiter=18)
    frechet_time = time.perf_counter() - started
    started = time.perf_counter()
    likelihood = model.fit_mle(data, z_method="laplace", maxiter=12, init=frechet, seed=seed)
    likelihood_time = time.perf_counter() - started
    return pd.DataFrame(
        [
            {
                "estimator": "Frechet",
                "center_error": model.quotient_distance(frechet.center, truth),
                "sigma_hat": frechet.sigma,
                "sigma_error": frechet.sigma - sigma,
                "elapsed": frechet_time,
            },
            {
                "estimator": "Laplace likelihood",
                "center_error": model.quotient_distance(likelihood.center, truth),
                "sigma_hat": likelihood.sigma,
                "sigma_error": likelihood.sigma - sigma,
                "elapsed": likelihood_time,
            },
        ]
    )


def run_sampler_demo(
    *,
    n_samples: int = 40,
    n_proposal: int = 128,
    sigma: float = 0.25,
    seed: int = 20260709,
) -> pd.DataFrame:
    """Run a compact comparison of all four sampling approaches."""
    rows: list[dict[str, float | str]] = []
    center = center_for(3, "block")
    for offset, method in enumerate(("sir", "rqmc-sir", "mcmc", "laplace")):
        model = rgcorr(3, distance_restarts=1, distance_maxiter=80, random_state=seed + offset)
        kwargs: dict[str, float | int] = {"seed": seed + offset}
        if method in {"sir", "rqmc-sir"}:
            kwargs.update(n_proposal=n_proposal, proposal_scale=2.0)
        elif method == "mcmc":
            kwargs.update(burnin=20, thin=1, rw_scale=0.8)
        started = time.perf_counter()
        result = model.sample(center, sigma, n_samples, method=method, **kwargs)
        elapsed = time.perf_counter() - started
        radial2 = model.radial_squared(result.samples, center)
        rows.append(
            {
                "method": method,
                "radial2_mean": float(radial2.mean()),
                "radial2_sd": float(radial2.std(ddof=1)),
                "elapsed": elapsed,
                "ess": result.diagnostics.get("ess", np.nan),
                "acceptance_rate": result.diagnostics.get("acceptance_rate", np.nan),
            }
        )
    return pd.DataFrame(rows)
