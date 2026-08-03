"""Core implementation for quotient-affine Riemannian Gaussian models on
full-rank correlation matrices.

The main public class is ``rgcorr``.  The name is intentionally lower-case to
match the manuscript notation requested by the project: it stands for
"Riemannian Gaussian correlation".

This module implements the computational primitives used in the manuscript:

* quotient-affine distance through diagonal scaling optimization with a
  positivity-preserving relative Cholesky--SVD objective;
* quotient logarithm, horizontal lift, and quotient volume density;
* density/log-density evaluation with several normalizing-constant options;
* sampling by the exact p=2 sampler, chart Metropolis--Hastings, and
  sampling-importance-resampling;
* Fréchet and likelihood-based parameter estimation;
* basic mixture/classification utilities used in the planned experiments.

The exact likelihood is computationally demanding.  The implementation is
therefore designed for correctness and reproducibility in small to moderate
sizes, rather than for very large p.  In the experiment scripts, parallelism is
applied at the level of independent replicates or grid points, with BLAS thread
counts set to one, so that one process occupies approximately one core.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import math
import time
import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg, optimize, special, stats


Array = np.ndarray


@dataclass
class DistanceResult:
    distance: float
    squared_distance: float
    delta: Array
    success: bool
    objective: float
    niter: int
    message: str
    multistart_gap: float
    unresolved_evaluations: int = 0
    min_relative_singular_value: Optional[float] = None
    boundary_hits: int = 0


@dataclass
class NormalizingResult:
    logZ: float
    method: str
    n_samples: int = 0
    ess: Optional[float] = None
    mcse_logZ: Optional[float] = None
    elapsed: Optional[float] = None
    details: Optional[Dict[str, Any]] = None


@dataclass
class FitResult:
    center: Array
    sigma: float
    method: str
    objective: float
    success: bool
    message: str
    niter: int
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["center"] = np.asarray(self.center)
        return out


@dataclass
class SampleResult:
    samples: Array
    method: str
    diagnostics: Dict[str, Any]


# -----------------------------------------------------------------------------
# Basic linear algebra helpers
# -----------------------------------------------------------------------------

def _sym(A: Array) -> Array:
    return 0.5 * (np.asarray(A) + np.asarray(A).T)


def _strict_lower_indices(p: int) -> Tuple[Array, Array]:
    return np.tril_indices(p, k=-1)


def _dim_corr(p: int) -> int:
    return p * (p - 1) // 2


def _assert_square(A: Array, name: str = "matrix") -> None:
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} must be a square matrix; got shape {A.shape}.")


def _spd_eigh(A: Array, eps: float = 1e-12) -> Tuple[Array, Array]:
    vals, vecs = linalg.eigh(_sym(A), check_finite=False)
    if np.min(vals) <= eps:
        raise np.linalg.LinAlgError(
            f"matrix is not numerically positive definite; min eigenvalue {np.min(vals):.3e}"
        )
    return vals, vecs


def spd_log(A: Array) -> Array:
    vals, vecs = _spd_eigh(A)
    return (vecs * np.log(vals)) @ vecs.T


def spd_sqrt(A: Array) -> Array:
    vals, vecs = _spd_eigh(A)
    return (vecs * np.sqrt(vals)) @ vecs.T


def spd_invsqrt(A: Array) -> Array:
    vals, vecs = _spd_eigh(A)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def spd_inv(A: Array) -> Array:
    vals, vecs = _spd_eigh(A)
    return (vecs * (1.0 / vals)) @ vecs.T


def logsumexp(a: Array) -> float:
    return float(special.logsumexp(np.asarray(a)))


def effective_sample_size_from_logweights(logw: Array) -> float:
    logw = np.asarray(logw, dtype=float)
    lw = logw - special.logsumexp(logw)
    return float(np.exp(-special.logsumexp(2.0 * lw)))


def weighted_mean_from_logweights(values: Array, logw: Array) -> float:
    values = np.asarray(values, dtype=float)
    lw = np.asarray(logw, dtype=float) - special.logsumexp(logw)
    return float(np.sum(np.exp(lw) * values))


def weighted_var_from_logweights(values: Array, logw: Array) -> float:
    values = np.asarray(values, dtype=float)
    mu = weighted_mean_from_logweights(values, logw)
    lw = np.asarray(logw, dtype=float) - special.logsumexp(logw)
    return float(np.sum(np.exp(lw) * (values - mu) ** 2))


def multivariate_t_logpdf(x: Array, mean: Array, scale: Array, df: float) -> Array:
    """Log-density of an elliptical multivariate t distribution.

    Parameters
    ----------
    x:
        Array of shape (..., d).
    mean:
        Mean/location vector of length d.
    scale:
        Positive definite scale matrix.
    df:
        Degrees of freedom.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    mean = np.asarray(mean, dtype=float)
    d = mean.size
    L = linalg.cholesky(scale, lower=True, check_finite=False)
    diff = (x - mean).T
    sol = linalg.solve_triangular(L, diff, lower=True, check_finite=False)
    quad = np.sum(sol * sol, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    const = special.gammaln((df + d) / 2.0) - special.gammaln(df / 2.0)
    const -= 0.5 * (d * np.log(df * np.pi) + logdet)
    return const - 0.5 * (df + d) * np.log1p(quad / df)


def sample_multivariate_t(
    rng: np.random.Generator, mean: Array, scale: Array, df: float, size: int
) -> Array:
    mean = np.asarray(mean, dtype=float)
    d = mean.size
    L = linalg.cholesky(scale, lower=True, check_finite=False)
    z = rng.standard_normal(size=(size, d)) @ L.T
    g = rng.chisquare(df, size=size) / df
    return mean + z / np.sqrt(g)[:, None]


def qmc_multivariate_t(
    mean: Array, scale: Array, df: float, size: int, seed: int
) -> Array:
    """Randomized Sobol quasi-Monte Carlo draws from an elliptical t proposal."""
    mean = np.asarray(mean, dtype=float)
    d = mean.size
    # Sobol requires powers of two for balance. Use the next power and truncate.
    m_power = int(np.ceil(np.log2(size)))
    sampler = stats.qmc.Sobol(d=d + 1, scramble=True, seed=seed)
    u = sampler.random_base2(m_power)[:size]
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    z = stats.norm.ppf(u[:, :d])
    chi = stats.chi2.ppf(u[:, d], df) / df
    L = linalg.cholesky(scale, lower=True, check_finite=False)
    return mean + (z @ L.T) / np.sqrt(chi)[:, None]


def set_unit_diagonal(C: Array) -> Array:
    C = _sym(np.asarray(C, dtype=float))
    np.fill_diagonal(C, 1.0)
    return C


# -----------------------------------------------------------------------------
# Main class
# -----------------------------------------------------------------------------

class rgcorr:
    """Riemannian Gaussian model for full-rank correlation matrices.

    Parameters
    ----------
    p:
        Matrix dimension.
    chart:
        Computational chart.  Currently ``"cholesky"`` is implemented.
    distance_restarts:
        Number of random restarts for the diagonal-scaling optimization used in
        the quotient-affine distance.
    distance_maxiter:
        Maximum L-BFGS-B iterations for each distance subproblem.
    delta_bound:
        Box bound for log-diagonal variables in the inner distance problem.
        The mathematical problem is unconstrained, but this bound is useful for
        numerical stability. Increase it if the optimizer terminates on the
        boundary.
    fd_eps:
        Base finite-difference step for chart tangent vectors used in the
        volume-density calculation.
    distance_singular_tol:
        Relative singular-value threshold used by the Cholesky--SVD evaluation
        of the inner distance objective.  A trial point whose relative smallest
        singular value falls below this threshold is treated as numerically
        unresolved and receives a penalty.  Positive singular values are not
        clipped or padded.
    warn_distance_failures:
        If True, warn when an individual restart or trial point fails.  The
        default is False because randomized integration can create many benign
        near-boundary trial points.
    random_state:
        Optional random seed.
    """

    def __init__(
        self,
        p: int,
        chart: str = "cholesky",
        distance_restarts: int = 3,
        distance_maxiter: int = 200,
        delta_bound: float = 8.0,
        fd_eps: float = 2e-5,
        jitter: float = 1e-10,
        distance_singular_tol: float = 1e-14,
        warn_distance_failures: bool = False,
        random_state: Optional[int] = None,
    ) -> None:
        if p < 2:
            raise ValueError("p must be at least 2.")
        if chart != "cholesky":
            raise NotImplementedError("Only the normalized-Cholesky chart is implemented.")
        self.p = int(p)
        self.d = _dim_corr(self.p)
        self.chart = chart
        self.distance_restarts = int(distance_restarts)
        self.distance_maxiter = int(distance_maxiter)
        self.delta_bound = float(delta_bound)
        self.fd_eps = float(fd_eps)
        self.jitter = float(jitter)
        self.distance_singular_tol = float(distance_singular_tol)
        if not (0.0 < self.distance_singular_tol < 1.0):
            raise ValueError("distance_singular_tol must lie in (0,1).")
        self.warn_distance_failures = bool(warn_distance_failures)
        self.distance_invalid_penalty = 1e12
        self.rng = np.random.default_rng(random_state)
        self.lower = _strict_lower_indices(self.p)

    # ------------------------------------------------------------------
    # Correlation and chart utilities
    # ------------------------------------------------------------------

    def validate_corr(self, C: Array, name: str = "C") -> Array:
        C = _sym(np.asarray(C, dtype=float))
        _assert_square(C, name)
        if C.shape[0] != self.p:
            raise ValueError(f"{name} must have shape ({self.p},{self.p}); got {C.shape}.")
        if not np.allclose(np.diag(C), 1.0, atol=1e-7):
            raise ValueError(f"{name} must have unit diagonal.")
        vals = linalg.eigvalsh(C, check_finite=False)
        if vals[0] <= self.jitter:
            raise ValueError(f"{name} is not numerically full-rank positive definite; min eig={vals[0]:.3e}.")
        return C

    def project_to_corr(self, S: Array) -> Array:
        S = _sym(np.asarray(S, dtype=float))
        vals = linalg.eigvalsh(S, check_finite=False)
        if vals[0] <= 0:
            S = S + (abs(vals[0]) + self.jitter) * np.eye(S.shape[0])
        d = np.sqrt(np.diag(S))
        C = S / np.outer(d, d)
        return set_unit_diagonal(C)

    def theta(self, C: Array) -> Array:
        C = self.validate_corr(C)
        L = linalg.cholesky(C, lower=True, check_finite=False)
        return np.diag(1.0 / np.diag(L)) @ L

    def chart_coords(self, C: Array) -> Array:
        Gamma = self.theta(C)
        return Gamma[self.lower].copy()

    def from_chart(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float)
        if x.size != self.d:
            raise ValueError(f"chart vector must have length {self.d}; got {x.size}.")
        Gamma = np.eye(self.p)
        Gamma[self.lower] = x
        S = Gamma @ Gamma.T
        d = np.sqrt(np.diag(S))
        C = S / np.outer(d, d)
        return set_unit_diagonal(C)

    def chart_basis_tangents(self, x: Array, eps: Optional[float] = None) -> List[Array]:
        x = np.asarray(x, dtype=float)
        eps0 = self.fd_eps if eps is None else float(eps)
        tangents: List[Array] = []
        for j in range(self.d):
            h = eps0 * (1.0 + abs(x[j]))
            xp = x.copy(); xp[j] += h
            xm = x.copy(); xm[j] -= h
            E = (self.from_chart(xp) - self.from_chart(xm)) / (2.0 * h)
            E = _sym(E)
            np.fill_diagonal(E, 0.0)
            tangents.append(E)
        return tangents

    # ------------------------------------------------------------------
    # Affine-invariant SPD geometry
    # ------------------------------------------------------------------

    @staticmethod
    def ai_inner(P: Array, U: Array, V: Array) -> float:
        Pinv = spd_inv(P)
        return float(np.trace(Pinv @ U @ Pinv @ V))

    @staticmethod
    def ai_log(P: Array, Q: Array) -> Array:
        """Affine-invariant logarithm evaluated through relative Cholesky factors.

        If ``P=L_P L_P.T`` and ``Q=L_Q L_Q.T``, the singular values and left
        singular vectors of ``L_P^{-1}L_Q`` give the eigensystem of
        ``L_P^{-1} Q L_P^{-T}``.  This avoids forming a symmetric inverse
        square root and preserves positivity by construction.
        """
        P = _sym(np.asarray(P, dtype=float))
        Q = _sym(np.asarray(Q, dtype=float))
        LP = linalg.cholesky(P, lower=True, check_finite=False)
        LQ = linalg.cholesky(Q, lower=True, check_finite=False)
        X = linalg.solve_triangular(LP, LQ, lower=True, check_finite=False)
        U, singular, _ = linalg.svd(X, full_matrices=False, check_finite=False)
        if np.any(singular <= 0.0) or not np.all(np.isfinite(singular)):
            raise np.linalg.LinAlgError("relative Cholesky factor is numerically singular")
        log_relative = (U * (2.0 * np.log(singular))) @ U.T
        return _sym(LP @ log_relative @ LP.T)

    @staticmethod
    def ai_exp(P: Array, U: Array) -> Array:
        Ps = spd_sqrt(P)
        Pi = spd_invsqrt(P)
        return _sym(Ps @ linalg.expm(Pi @ U @ Pi) @ Ps)

    @staticmethod
    def ai_distance_squared(P: Array, Q: Array) -> float:
        """Squared affine-invariant distance from relative Cholesky singular values."""
        P = _sym(np.asarray(P, dtype=float))
        Q = _sym(np.asarray(Q, dtype=float))
        LP = linalg.cholesky(P, lower=True, check_finite=False)
        LQ = linalg.cholesky(Q, lower=True, check_finite=False)
        X = linalg.solve_triangular(LP, LQ, lower=True, check_finite=False)
        singular = linalg.svdvals(X, check_finite=False)
        if np.any(singular <= 0.0) or not np.all(np.isfinite(singular)):
            return float("inf")
        return float(4.0 * np.sum(np.log(singular) ** 2))

    # ------------------------------------------------------------------
    # Quotient geometry
    # ------------------------------------------------------------------

    def d_pi(self, C: Array, U: Array) -> Array:
        C = self.validate_corr(C)
        U = _sym(np.asarray(U, dtype=float))
        D = np.diag(np.diag(U))
        H = U - 0.5 * (D @ C + C @ D)
        H = _sym(H)
        np.fill_diagonal(H, 0.0)
        return H

    def horizontal_lift(self, C: Array, H: Array) -> Array:
        """Horizontal lift of a hollow tangent matrix H at C.

        The lift has the form U = H + A C + C A, with A diagonal.  The diagonal
        vector a solves (I+B(C))a = -diag(C^{-1}H), where
        B(C) = C^{-1} \\circ C is the Hadamard product.
        """
        C = self.validate_corr(C)
        H = _sym(np.asarray(H, dtype=float))
        np.fill_diagonal(H, 0.0)
        Cinv = spd_inv(C)
        B = Cinv * C  # Hadamard product
        rhs = -np.diag(Cinv @ H)
        a = linalg.solve(np.eye(self.p) + B, rhs, assume_a="sym", check_finite=False)
        A = np.diag(a)
        U = _sym(H + A @ C + C @ A)
        return U

    def _distance_objective(
        self, delta: Array, L1: Array, L2: Array
    ) -> Tuple[float, Array]:
        """Inner quotient-distance objective via a relative Cholesky SVD.

        Write ``C1=L1 L1.T`` and ``C2=L2 L2.T`` and set
        ``X(delta)=L1^{-1} D(delta) L2``.  The matrix used in the affine-
        invariant distance is orthogonally similar to ``X X.T``.  Therefore
        the objective is exactly ``4*sum(log(s_i(X))**2)``.  This formulation
        cannot create spurious negative eigenvalues and does not modify the
        mathematical objective by spectral padding.
        """
        delta = np.asarray(delta, dtype=float)
        Dvec = np.exp(delta)
        if not np.all(np.isfinite(Dvec)):
            raise FloatingPointError("non-finite diagonal scaling")

        Y = Dvec[:, None] * L2
        X = linalg.solve_triangular(L1, Y, lower=True, check_finite=False)
        U, singular, Vh = linalg.svd(X, full_matrices=False, check_finite=False)
        if not np.all(np.isfinite(singular)) or singular[-1] <= 0.0:
            raise np.linalg.LinAlgError("relative Cholesky factor is numerically singular")
        relative_min = float(singular[-1] / singular[0])
        if relative_min <= self.distance_singular_tol:
            raise np.linalg.LinAlgError(
                "relative Cholesky factor is too ill-conditioned for reliable "
                f"double-precision evaluation; s_min/s_max={relative_min:.3e}"
            )

        logs = np.log(singular)
        f = float(4.0 * np.sum(logs**2))

        # For F(X)=4 sum_i log(s_i(X))^2,
        # grad_X F = U diag(8 log(s_i)/s_i) V^T.
        grad_X = (U * (8.0 * logs / singular)) @ Vh
        grad_Y = linalg.solve_triangular(
            L1.T, grad_X, lower=False, check_finite=False
        )
        grad = np.sum(grad_Y * Y, axis=1)
        return f, np.asarray(grad, dtype=float)

    @staticmethod
    def _distance_relative_singular_value(delta: Array, L1: Array, L2: Array) -> float:
        dvec = np.exp(np.asarray(delta, dtype=float))
        y = dvec[:, None] * L2
        x = linalg.solve_triangular(L1, y, lower=True, check_finite=False)
        singular = linalg.svdvals(x, check_finite=False)
        if singular[0] <= 0.0 or not np.all(np.isfinite(singular)):
            return 0.0
        return float(singular[-1] / singular[0])

    def _distance_objective_safe(
        self, delta: Array, L1: Array, L2: Array, diagnostics: Optional[Dict[str, int]] = None
    ) -> Tuple[float, Array]:
        """Penalty-protected version of the inner distance objective.

        Optimizers may briefly enter regions where the relative Cholesky factor
        is too ill-conditioned for a reliable double-precision SVD gradient.
        Returning a large smooth penalty keeps the restart alive while preserving
        the exact objective at all accepted trial points.
        """
        try:
            f, g = self._distance_objective(delta, L1, L2)
            if not np.isfinite(f) or not np.all(np.isfinite(g)):
                raise FloatingPointError("non-finite distance objective")
            return f, g
        except Exception:
            if diagnostics is not None:
                diagnostics["unresolved"] = diagnostics.get("unresolved", 0) + 1
            delta = np.asarray(delta, dtype=float)
            penalty = self.distance_invalid_penalty * (1.0 + 1e-4 * float(np.dot(delta, delta)))
            grad = 2e-4 * self.distance_invalid_penalty * delta
            return float(penalty), grad

    def quotient_distance(
        self,
        C1: Array,
        C2: Array,
        return_details: bool = False,
        starts: Optional[Sequence[Array]] = None,
    ) -> Union[float, DistanceResult]:
        """Compute the quotient-affine distance between two correlation matrices."""
        C1 = self.validate_corr(C1, "C1")
        C2 = self.validate_corr(C2, "C2")
        L1 = linalg.cholesky(C1, lower=True, check_finite=False)
        L2 = linalg.cholesky(C2, lower=True, check_finite=False)
        if starts is None:
            starts_list: List[Array] = [np.zeros(self.p)]
            for _ in range(max(0, self.distance_restarts - 1)):
                starts_list.append(self.rng.normal(scale=0.35, size=self.p))
        else:
            starts_list = [np.asarray(s, dtype=float) for s in starts]

        bounds = [(-self.delta_bound, self.delta_bound)] * self.p
        best = None
        values: List[float] = []
        diagnostics: Dict[str, int] = {"unresolved": 0}
        for start in starts_list:
            def fun(delta: Array) -> Tuple[float, Array]:
                return self._distance_objective_safe(delta, L1, L2, diagnostics)
            try:
                res = optimize.minimize(
                    fun=fun,
                    x0=start,
                    jac=True,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": self.distance_maxiter, "ftol": 1e-11, "gtol": 1e-7},
                )
                if np.isfinite(res.fun) and float(res.fun) < 0.5 * self.distance_invalid_penalty:
                    values.append(float(res.fun))
                    if best is None or res.fun < best.fun:
                        best = res
                elif self.warn_distance_failures:
                    warnings.warn("distance optimization stayed in invalid numerical region for one start")
            except Exception as exc:  # pragma: no cover - defensive branch
                if self.warn_distance_failures:
                    warnings.warn(f"distance optimization failed from one start: {exc}")

        if best is None:
            raise RuntimeError("all distance optimizations failed or stayed in invalid numerical regions.")
        f = max(float(best.fun), 0.0)
        sorted_vals = np.sort(np.asarray(values)) if values else np.asarray([f])
        gap = float(sorted_vals[1] - sorted_vals[0]) if sorted_vals.size > 1 else 0.0
        min_relative = self._distance_relative_singular_value(best.x, L1, L2)
        boundary_tol = max(1e-8, 1e-6 * self.delta_bound)
        boundary_hits = int(np.sum(np.abs(np.asarray(best.x)) >= self.delta_bound - boundary_tol))
        out = DistanceResult(
            distance=math.sqrt(f),
            squared_distance=f,
            delta=np.asarray(best.x, dtype=float),
            success=bool(best.success),
            objective=f,
            niter=int(best.nit),
            message=str(best.message),
            multistart_gap=gap,
            unresolved_evaluations=int(diagnostics.get("unresolved", 0)),
            min_relative_singular_value=float(min_relative),
            boundary_hits=boundary_hits,
        )
        return out if return_details else out.distance

    def quotient_log(self, base: Array, target: Array, return_distance: bool = False) -> Union[Array, Tuple[Array, DistanceResult]]:
        base = self.validate_corr(base, "base")
        target = self.validate_corr(target, "target")
        dr = self.quotient_distance(base, target, return_details=True)
        D = np.diag(np.exp(dr.delta))
        lifted_target = D @ target @ D
        V_ai = self.ai_log(base, lifted_target)
        V_q = self.d_pi(base, V_ai)
        return (V_q, dr) if return_distance else V_q

    def metric_tensor(self, x: Array) -> Tuple[Array, Array]:
        C = self.from_chart(x)
        tangents = self.chart_basis_tangents(x)
        lifts = [self.horizontal_lift(C, E) for E in tangents]
        Cinv = spd_inv(C)
        A = [Cinv @ U for U in lifts]
        G = np.empty((self.d, self.d))
        for i in range(self.d):
            for j in range(i, self.d):
                val = np.trace(A[i] @ Cinv @ lifts[j])
                G[i, j] = G[j, i] = float(val)
        G = _sym(G)
        return G, C

    def log_volume_density(self, x: Array) -> float:
        G, _ = self.metric_tensor(x)
        # small ridge protects against finite-difference roundoff only.
        sign, ld = np.linalg.slogdet(G + self.jitter * np.eye(self.d))
        if sign <= 0:
            raise np.linalg.LinAlgError("chart metric tensor is not positive definite.")
        return 0.5 * float(ld)

    # ------------------------------------------------------------------
    # Normalizing constants and densities
    # ------------------------------------------------------------------

    def scalar_curvature_p3_block(self, C: Array) -> Optional[float]:
        """Known scalar curvature on the p=3 block-correlation curve.

        The curve has C[0,1]=r and C[0,2]=C[1,2]=0 up to permutation/sign.
        This helper only detects the displayed orientation.
        """
        C = self.validate_corr(C)
        if self.p != 3:
            return None
        if abs(C[0, 2]) < 1e-8 and abs(C[1, 2]) < 1e-8:
            r = float(C[0, 1])
            return -0.75 * (1.0 - r * r)
        return None

    def _proposal_params(
        self,
        center: Array,
        sigma: float,
        proposal_scale: float = 2.0,
        ridge: float = 1e-8,
    ) -> Tuple[Array, Array, Array]:
        x0 = self.chart_coords(center)
        G0, _ = self.metric_tensor(x0)
        cov = (proposal_scale * sigma) ** 2 * linalg.inv(G0 + ridge * np.eye(self.d), check_finite=False)
        cov = _sym(cov + ridge * np.eye(self.d))
        return x0, G0, cov

    def _log_unnormalized_at_x(self, x: Array, center: Array, sigma: float) -> Tuple[float, float]:
        Cx = self.from_chart(x)
        dr = self.quotient_distance(Cx, center, return_details=True)
        logJ = self.log_volume_density(x)
        return -0.5 * dr.squared_distance / (sigma * sigma) + logJ, dr.squared_distance

    def log_normalizing_constant(
        self,
        center: Array,
        sigma: float,
        method: str = "laplace",
        n_samples: int = 4096,
        df: float = 5.0,
        proposal_scale: float = 2.0,
        seed: Optional[int] = None,
        qmc: bool = False,
        return_result: bool = False,
        scalar_curvature: Optional[float] = None,
    ) -> Union[float, NormalizingResult]:
        """Evaluate or estimate log Z(center, sigma)."""
        center = self.validate_corr(center, "center")
        sigma = float(sigma)
        if sigma <= 0:
            raise ValueError("sigma must be positive.")
        t0 = time.time()
        method = method.lower()

        if self.p == 2 and method in {"auto", "p2", "exact", "analytic"}:
            logZ = 0.5 * math.log(2.0 * math.pi) + math.log(sigma)
            res = NormalizingResult(logZ=logZ, method="p2", elapsed=time.time() - t0)
            return res if return_result else res.logZ

        if method in {"auto", "laplace", "leading"}:
            logZ = 0.5 * self.d * math.log(2.0 * math.pi * sigma * sigma)
            scal = scalar_curvature
            if scal is None:
                scal = self.scalar_curvature_p3_block(center)
            if method == "laplace" and scal is not None:
                corr = 1.0 - scal * sigma * sigma / 6.0
                if corr > 0:
                    logZ += math.log(corr)
            res = NormalizingResult(
                logZ=float(logZ), method="laplace" if method == "laplace" else "leading", elapsed=time.time() - t0,
                details={"scalar_curvature": scal},
            )
            return res if return_result else res.logZ

        if method not in {"importance", "rqmc"}:
            raise ValueError(f"unknown normalizing-constant method: {method}")

        rng = np.random.default_rng(seed)
        x0, _, cov = self._proposal_params(center, sigma, proposal_scale=proposal_scale)
        if method == "rqmc" or qmc:
            xs = qmc_multivariate_t(x0, cov, df=df, size=n_samples, seed=0 if seed is None else seed)
            method_name = "rqmc"
        else:
            xs = sample_multivariate_t(rng, x0, cov, df=df, size=n_samples)
            method_name = "importance"
        logq = multivariate_t_logpdf(xs, x0, cov, df=df)
        logw = np.empty(n_samples)
        radii2 = np.empty(n_samples)
        for m in range(n_samples):
            lu, r2 = self._log_unnormalized_at_x(xs[m], center, sigma)
            logw[m] = lu - logq[m]
            radii2[m] = r2
        logZ = logsumexp(logw) - math.log(n_samples)
        ess = effective_sample_size_from_logweights(logw)
        # Delta-method MCSE for log mean weight.
        w_norm = np.exp(logw - np.max(logw))
        mean_w = np.mean(w_norm)
        mcse = float(np.std(w_norm, ddof=1) / math.sqrt(n_samples) / max(mean_w, 1e-300))
        details = {
            "logweights": logw,
            "radii2": radii2,
            "proposal_df": df,
            "proposal_scale": proposal_scale,
            "weighted_radial2": weighted_mean_from_logweights(radii2, logw),
            "weighted_radial2_var": weighted_var_from_logweights(radii2, logw),
        }
        res = NormalizingResult(
            logZ=float(logZ), method=method_name, n_samples=n_samples, ess=ess,
            mcse_logZ=mcse, elapsed=time.time() - t0, details=details,
        )
        return res if return_result else res.logZ

    def log_density(
        self,
        C: Array,
        center: Array,
        sigma: float,
        normalized: bool = True,
        z_method: str = "laplace",
        **z_kwargs: Any,
    ) -> float:
        C = self.validate_corr(C, "C")
        center = self.validate_corr(center, "center")
        dr = self.quotient_distance(C, center, return_details=True)
        out = -0.5 * dr.squared_distance / (sigma * sigma)
        if normalized:
            out -= self.log_normalizing_constant(center, sigma, method=z_method, **z_kwargs)
        return float(out)

    def density(self, C: Array, center: Array, sigma: float, **kwargs: Any) -> float:
        return float(math.exp(self.log_density(C, center, sigma, **kwargs)))

    def log_likelihood(
        self,
        data: Sequence[Array],
        center: Array,
        sigma: float,
        z_method: str = "laplace",
        **z_kwargs: Any,
    ) -> float:
        center = self.validate_corr(center, "center")
        S = 0.0
        for C in data:
            S += self.quotient_distance(C, center, return_details=True).squared_distance
        logZ = self.log_normalizing_constant(center, sigma, method=z_method, **z_kwargs)
        return float(-0.5 * S / (sigma * sigma) - len(data) * logZ)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample_p2(self, center: Array, sigma: float, n_samples: int, seed: Optional[int] = None) -> SampleResult:
        if self.p != 2:
            raise ValueError("sample_p2 is only available when p=2.")
        center = self.validate_corr(center)
        r0 = float(center[0, 1])
        z0 = np.arctanh(np.clip(r0, -1 + 1e-14, 1 - 1e-14))
        rng = np.random.default_rng(seed)
        z = z0 + (sigma / math.sqrt(2.0)) * rng.standard_normal(n_samples)
        r = np.tanh(z)
        samples = np.zeros((n_samples, 2, 2))
        samples[:, 0, 0] = 1.0
        samples[:, 1, 1] = 1.0
        samples[:, 0, 1] = samples[:, 1, 0] = r
        return SampleResult(samples=samples, method="p2", diagnostics={"z0": z0})

    def sample_sir(
        self,
        center: Array,
        sigma: float,
        n_samples: int,
        n_proposal: int = 8192,
        df: float = 5.0,
        proposal_scale: float = 2.0,
        seed: Optional[int] = None,
        qmc: bool = False,
    ) -> SampleResult:
        if self.p == 2:
            return self.sample_p2(center, sigma, n_samples, seed=seed)
        rng = np.random.default_rng(seed)
        x0, _, cov = self._proposal_params(center, sigma, proposal_scale=proposal_scale)
        if qmc:
            xs = qmc_multivariate_t(x0, cov, df=df, size=n_proposal, seed=0 if seed is None else seed)
            method_name = "rqmc-sir"
        else:
            xs = sample_multivariate_t(rng, x0, cov, df=df, size=n_proposal)
            method_name = "sir"
        logq = multivariate_t_logpdf(xs, x0, cov, df=df)
        logw = np.empty(n_proposal)
        r2 = np.empty(n_proposal)
        for m in range(n_proposal):
            lu, rr = self._log_unnormalized_at_x(xs[m], center, sigma)
            logw[m] = lu - logq[m]
            r2[m] = rr
        probs = np.exp(logw - special.logsumexp(logw))
        idx = rng.choice(n_proposal, size=n_samples, replace=True, p=probs)
        samples = np.asarray([self.from_chart(xs[i]) for i in idx])
        diagnostics = {
            "ess": effective_sample_size_from_logweights(logw),
            "logZ_hat": logsumexp(logw) - math.log(n_proposal),
            "proposal_df": df,
            "proposal_scale": proposal_scale,
            "weighted_radial2": weighted_mean_from_logweights(r2, logw),
        }
        return SampleResult(samples=samples, method=method_name, diagnostics=diagnostics)

    def sample_mcmc(
        self,
        center: Array,
        sigma: float,
        n_samples: int,
        burnin: int = 1000,
        thin: int = 5,
        rw_scale: float = 0.8,
        seed: Optional[int] = None,
        x0: Optional[Array] = None,
    ) -> SampleResult:
        if self.p == 2:
            return self.sample_p2(center, sigma, n_samples, seed=seed)
        rng = np.random.default_rng(seed)
        x_center, _, cov0 = self._proposal_params(center, sigma, proposal_scale=1.0)
        cov_rw = (rw_scale ** 2) * cov0
        L = linalg.cholesky(cov_rw + 1e-10 * np.eye(self.d), lower=True, check_finite=False)
        x = x_center.copy() if x0 is None else np.asarray(x0, dtype=float).copy()
        current_log, current_r2 = self._log_unnormalized_at_x(x, center, sigma)
        total_steps = burnin + n_samples * thin
        samples: List[Array] = []
        trace_r2: List[float] = []
        accepted = 0
        for it in range(total_steps):
            xp = x + rng.standard_normal(self.d) @ L.T
            prop_log, prop_r2 = self._log_unnormalized_at_x(xp, center, sigma)
            if math.log(rng.uniform()) < prop_log - current_log:
                x = xp
                current_log = prop_log
                current_r2 = prop_r2
                accepted += 1
            if it >= burnin and ((it - burnin) % thin == 0):
                samples.append(self.from_chart(x))
                trace_r2.append(current_r2)
        diagnostics = {
            "acceptance_rate": accepted / total_steps,
            "trace_radial2": np.asarray(trace_r2),
            "burnin": burnin,
            "thin": thin,
            "rw_scale": rw_scale,
        }
        return SampleResult(samples=np.asarray(samples), method="mcmc", diagnostics=diagnostics)

    def sample_laplace_proposal(
        self,
        center: Array,
        sigma: float,
        n_samples: int,
        seed: Optional[int] = None,
    ) -> SampleResult:
        rng = np.random.default_rng(seed)
        x0, _, cov = self._proposal_params(center, sigma, proposal_scale=1.0)
        xs = rng.multivariate_normal(x0, cov, size=n_samples)
        samples = np.asarray([self.from_chart(x) for x in xs])
        return SampleResult(samples=samples, method="laplace-proposal", diagnostics={})

    def sample(
        self,
        center: Array,
        sigma: float,
        n_samples: int,
        method: str = "sir",
        **kwargs: Any,
    ) -> SampleResult:
        method = method.lower()
        if method in {"p2", "analytic"}:
            return self.sample_p2(center, sigma, n_samples, **kwargs)
        if method in {"sir", "rqmc-sir"}:
            if method == "rqmc-sir":
                kwargs.setdefault("qmc", True)
            return self.sample_sir(center, sigma, n_samples, **kwargs)
        if method in {"mcmc", "mh", "metropolis"}:
            return self.sample_mcmc(center, sigma, n_samples, **kwargs)
        if method in {"laplace", "laplace-proposal"}:
            return self.sample_laplace_proposal(center, sigma, n_samples, **kwargs)
        raise ValueError(f"unknown sampling method: {method}")

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------

    def fit_p2_mle(self, data: Sequence[Array]) -> FitResult:
        if self.p != 2:
            raise ValueError("fit_p2_mle is only available for p=2.")
        r = np.asarray([self.validate_corr(C)[0, 1] for C in data], dtype=float)
        z = np.arctanh(np.clip(r, -1 + 1e-14, 1 - 1e-14))
        zhat = float(np.mean(z))
        sigma2 = float(2.0 * np.mean((z - zhat) ** 2))
        sigma = math.sqrt(max(sigma2, 1e-15))
        center = np.array([[1.0, math.tanh(zhat)], [math.tanh(zhat), 1.0]])
        ll = self.log_likelihood(data, center, sigma, z_method="p2")
        return FitResult(center=center, sigma=sigma, method="p2-mle", objective=-ll, success=True,
                         message="closed-form p=2 MLE", niter=0, details={"zhat": zhat})

    def fit_frechet(
        self,
        data: Sequence[Array],
        weights: Optional[ArrayLike] = None,
        maxiter: int = 120,
        starts: Optional[Sequence[Array]] = None,
    ) -> FitResult:
        data = [self.validate_corr(C) for C in data]
        n = len(data)
        if n == 0:
            raise ValueError("data must be nonempty.")
        if self.p == 2 and weights is None:
            return self.fit_p2_mle(data)
        if weights is None:
            w = np.ones(n) / n
        else:
            w = np.asarray(weights, dtype=float)
            if w.size != n:
                raise ValueError("weights must have one entry per observation.")
            w = w / np.sum(w)
        if starts is None:
            x0 = np.mean(np.asarray([self.chart_coords(C) for C in data]), axis=0)
            starts_list = [x0]
        else:
            starts_list = [np.asarray(s, dtype=float) for s in starts]
        best = None

        def obj(theta: Array) -> float:
            C0 = self.from_chart(theta)
            return float(sum(wi * self.quotient_distance(Ci, C0, return_details=True).squared_distance
                             for wi, Ci in zip(w, data)))

        for start in starts_list:
            res = optimize.minimize(
                obj, start, method="Nelder-Mead",
                options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-7, "adaptive": True},
            )
            if best is None or res.fun < best.fun:
                best = res
        center = self.from_chart(best.x)
        S = sum(wi * self.quotient_distance(Ci, center, return_details=True).squared_distance
                for wi, Ci in zip(w, data))
        sigma = math.sqrt(max(S / self.d, 1e-15))
        return FitResult(center=center, sigma=sigma, method="frechet", objective=float(best.fun),
                         success=bool(best.success), message=str(best.message), niter=int(best.nit),
                         details={"theta": best.x, "weighted_S": S})

    def expected_radial2(
        self,
        center: Array,
        sigma: float,
        method: str = "importance",
        n_samples: int = 4096,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Tuple[float, NormalizingResult]:
        res = self.log_normalizing_constant(center, sigma, method=method, n_samples=n_samples,
                                            seed=seed, return_result=True, **kwargs)
        if res.details is None or "weighted_radial2" not in res.details:
            # For leading Laplace approximation, E[r^2] approx d sigma^2.
            return self.d * sigma * sigma, res
        return float(res.details["weighted_radial2"]), res

    def fit_mle(
        self,
        data: Sequence[Array],
        z_method: str = "laplace",
        maxiter: int = 80,
        seed: Optional[int] = 1234,
        n_z_samples: int = 4096,
        init: Optional[FitResult] = None,
        profile_sigma: bool = False,
    ) -> FitResult:
        """Fit the normalized model by numerical maximum likelihood.

        For p=2 this dispatches to the closed-form estimator.  For p>2 the
        likelihood can be exact up to numerical integration error if
        ``z_method`` is ``"importance"`` or ``"rqmc"``.  The default ``"laplace"``
        is deterministic and useful for fast initialization.
        """
        data = [self.validate_corr(C) for C in data]
        if self.p == 2:
            return self.fit_p2_mle(data)
        if init is None:
            init = self.fit_frechet(data, maxiter=max(30, maxiter // 2))
        theta0 = self.chart_coords(init.center)
        eta0 = math.log(init.sigma)

        def S_of_center(C0: Array) -> float:
            return float(sum(self.quotient_distance(Ci, C0, return_details=True).squared_distance for Ci in data))

        def negloglik(par: Array) -> float:
            theta = par[:self.d]
            eta = float(par[self.d])
            sigma = math.exp(eta)
            C0 = self.from_chart(theta)
            S = S_of_center(C0)
            logZ = self.log_normalizing_constant(C0, sigma, method=z_method, n_samples=n_z_samples, seed=seed)
            return float(0.5 * S / (sigma * sigma) + len(data) * logZ)

        res = optimize.minimize(
            negloglik, np.r_[theta0, eta0], method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-5, "adaptive": True},
        )
        theta = res.x[:self.d]
        sigma = math.exp(float(res.x[self.d]))
        center = self.from_chart(theta)
        return FitResult(center=center, sigma=sigma, method=f"mle-{z_method}", objective=float(res.fun),
                         success=bool(res.success), message=str(res.message), niter=int(res.nit),
                         details={"theta": theta, "eta": math.log(sigma), "init": init.to_dict()})

    def fit_mixture_em(
        self,
        data: Sequence[Array],
        n_components: int,
        n_iter: int = 30,
        covariance: str = "isotropic",
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Basic QA-Riemannian Gaussian mixture using Fréchet M-steps.

        This is intended for the application protocol and as a baseline utility.
        The M-step uses weighted Fréchet centers and scalar component scales.
        """
        data = [self.validate_corr(C) for C in data]
        n = len(data)
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=n_components, replace=False)
        centers = [data[i].copy() for i in idx]
        sigmas = np.ones(n_components)
        pis = np.ones(n_components) / n_components
        loglik_trace: List[float] = []
        for _ in range(n_iter):
            logresp = np.empty((n, n_components))
            for i, C in enumerate(data):
                for k in range(n_components):
                    r2 = self.quotient_distance(C, centers[k], return_details=True).squared_distance
                    # Fréchet-mixture approximation uses leading local normalizer.
                    logZ = 0.5 * self.d * math.log(2.0 * math.pi * sigmas[k] ** 2)
                    logresp[i, k] = math.log(pis[k] + 1e-300) - 0.5 * r2 / (sigmas[k] ** 2) - logZ
            ll = float(np.sum(special.logsumexp(logresp, axis=1)))
            loglik_trace.append(ll)
            logresp -= special.logsumexp(logresp, axis=1)[:, None]
            resp = np.exp(logresp)
            Nk = resp.sum(axis=0) + 1e-12
            pis = Nk / n
            new_centers: List[Array] = []
            new_sigmas = np.empty(n_components)
            for k in range(n_components):
                fit = self.fit_frechet(data, weights=resp[:, k], maxiter=60)
                new_centers.append(fit.center)
                S = sum(resp[i, k] * self.quotient_distance(data[i], fit.center, return_details=True).squared_distance
                        for i in range(n))
                new_sigmas[k] = math.sqrt(max(S / (Nk[k] * self.d), 1e-12))
            centers = new_centers
            sigmas = new_sigmas
        return {"pis": pis, "centers": np.asarray(centers), "sigmas": sigmas,
                "responsibilities": resp, "loglik_trace": np.asarray(loglik_trace)}

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    @staticmethod
    def equicorrelation(p: int, rho: float) -> Array:
        C = np.full((p, p), rho, dtype=float)
        np.fill_diagonal(C, 1.0)
        vals = linalg.eigvalsh(C, check_finite=False)
        if vals[0] <= 0:
            raise ValueError("equicorrelation parameter is outside the positive-definite range.")
        return C

    @staticmethod
    def block_correlation(p: int, rho: float, block: Tuple[int, int] = (0, 1)) -> Array:
        C = np.eye(p)
        i, j = block
        C[i, j] = C[j, i] = rho
        return C

    def radial_squared(self, samples: Sequence[Array], center: Array) -> Array:
        return np.asarray([self.quotient_distance(C, center, return_details=True).squared_distance for C in samples])


__all__ = [
    "rgcorr",
    "DistanceResult",
    "NormalizingResult",
    "FitResult",
    "SampleResult",
]
