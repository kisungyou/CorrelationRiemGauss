"""Public implementation and examples for quotient-affine Gaussian models."""

from .core import DistanceResult, FitResult, NormalizingResult, SampleResult, rgcorr

__all__ = [
    "rgcorr",
    "DistanceResult",
    "NormalizingResult",
    "FitResult",
    "SampleResult",
]
