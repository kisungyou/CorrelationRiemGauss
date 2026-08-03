"""Numerical checks for the Cholesky--SVD quotient-distance implementation.

After installing the package as shown in the repository quick start, run from
the repository root with

    python tests/test_distance_stability.py

The checks are deterministic and intentionally small.  They validate the exact
p=2 formula, compare the Cholesky--SVD objective with the direct mathematical
formula on well-conditioned inputs, verify the analytic gradient by central
finite differences, and exercise a near-boundary correlation matrix without
spectral padding.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from rgcorr import rgcorr


def random_corr(p: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(p, p))
    s = a @ a.T + np.eye(p)
    d = np.sqrt(np.diag(s))
    return s / np.outer(d, d)


def direct_objective(delta: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> float:
    vals, vecs = linalg.eigh(c1, check_finite=False)
    invsqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    dvec = np.exp(delta)
    b = (dvec[:, None] * c2) * dvec[None, :]
    a = 0.5 * (invsqrt @ b @ invsqrt + (invsqrt @ b @ invsqrt).T)
    eig = linalg.eigvalsh(a, check_finite=False)
    if np.min(eig) <= 0.0:
        raise FloatingPointError("direct formula lost positive definiteness")
    return float(np.sum(np.log(eig) ** 2))


def check_p2() -> None:
    model = rgcorr(2, distance_restarts=4, random_state=7)
    for r1, r2 in ((0.2, 0.7), (-0.4, 0.6), (0.9, -0.8)):
        c1 = np.array([[1.0, r1], [r1, 1.0]])
        c2 = np.array([[1.0, r2], [r2, 1.0]])
        got = model.quotient_distance(c1, c2)
        expected = np.sqrt(2.0) * abs(np.arctanh(r1) - np.arctanh(r2))
        np.testing.assert_allclose(got, expected, rtol=2e-10, atol=2e-10)


def check_objective_and_gradient() -> None:
    rng = np.random.default_rng(13)
    for p in (3, 5):
        model = rgcorr(p, random_state=13)
        for _ in range(4):
            c1 = random_corr(p, rng)
            c2 = random_corr(p, rng)
            delta = rng.normal(scale=1.25, size=p)
            l1 = linalg.cholesky(c1, lower=True, check_finite=False)
            l2 = linalg.cholesky(c2, lower=True, check_finite=False)
            f, grad = model._distance_objective(delta, l1, l2)
            f_direct = direct_objective(delta, c1, c2)
            np.testing.assert_allclose(f, f_direct, rtol=2e-9, atol=2e-9)

            eps = 1e-6
            grad_fd = np.empty(p)
            for j in range(p):
                step = np.zeros(p)
                step[j] = eps
                f_plus = model._distance_objective(delta + step, l1, l2)[0]
                f_minus = model._distance_objective(delta - step, l1, l2)[0]
                grad_fd[j] = (f_plus - f_minus) / (2.0 * eps)
            np.testing.assert_allclose(grad, grad_fd, rtol=2e-6, atol=2e-6)


def check_near_boundary() -> None:
    p = 5
    rho = 0.999999
    c2 = np.full((p, p), rho)
    np.fill_diagonal(c2, 1.0)
    c2 = (1.0 - 1e-7) * c2 + 1e-7 * np.eye(p)
    np.fill_diagonal(c2, 1.0)
    model = rgcorr(p, jitter=1e-12, random_state=5)
    l1 = np.eye(p)
    l2 = linalg.cholesky(c2, lower=True, check_finite=False)
    for scale in (0.0, 4.0, 8.0):
        delta = np.linspace(-scale, scale, p)
        value, grad = model._distance_objective(delta, l1, l2)
        assert np.isfinite(value)
        assert np.all(np.isfinite(grad))
        assert value >= 0.0


if __name__ == "__main__":
    check_p2()
    check_objective_and_gradient()
    check_near_boundary()
    print("All Cholesky--SVD distance checks passed.")
