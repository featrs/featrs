"""Scalers: StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler."""

from __future__ import annotations

from typing import Any

from ._base import FeatrsTransformer, InverseTransformMixin

__all__ = ["MaxAbsScaler", "MinMaxScaler", "RobustScaler", "StandardScaler"]


class StandardScaler(InverseTransformMixin, FeatrsTransformer):
    """Standardize ``Float64`` columns to zero mean and unit variance.

    Computes ``(x - mean) / std`` per column with the population standard
    deviation (``ddof=0``), as scikit-learn does. Nulls are ignored when
    fitting and stay null. Non-``Float64`` columns of a DataFrame pass through
    unchanged; NumPy input is converted to ``Float64``.

    Parameters
    ----------
    with_mean : bool, default=True
        Subtract the mean.
    with_std : bool, default=True
        Divide by the standard deviation.

    Notes
    -----
    With ``with_std=True``, fitting a constant ``Float64`` column raises
    ``ComputationError`` instead of using a scale of 1. If the column sum
    overflows and produces a non-finite mean, fitting raises
    ``InvalidInputError`` before the zero-variance check. Set
    ``with_std=False`` to disable standard-deviation scaling.
    """

    _native_name = "StandardScaler"

    def __init__(self, *, with_mean: bool = True, with_std: bool = True) -> None:
        self.with_mean = with_mean
        self.with_std = with_std


class MinMaxScaler(InverseTransformMixin, FeatrsTransformer):
    """Scale ``Float64`` columns to ``feature_range`` using the fitted min and max.

    Parameters
    ----------
    feature_range : tuple of (float, float), default=(0.0, 1.0)
        Desired range of the transformed training data.
    """

    _native_name = "MinMaxScaler"

    def __init__(self, *, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range

    def _native_params(self) -> dict[str, Any]:
        lo, hi = self.feature_range
        return {"feature_range": (float(lo), float(hi))}


class RobustScaler(InverseTransformMixin, FeatrsTransformer):
    """Scale ``Float64`` columns with the median and interquartile range.

    Parameters
    ----------
    with_centering : bool, default=True
        Subtract the median.
    with_scaling : bool, default=True
        Divide by the interquartile range (75th minus 25th percentile).
    """

    _native_name = "RobustScaler"

    def __init__(self, *, with_centering: bool = True, with_scaling: bool = True) -> None:
        self.with_centering = with_centering
        self.with_scaling = with_scaling


class MaxAbsScaler(InverseTransformMixin, FeatrsTransformer):
    """Scale ``Float64`` columns by their maximum absolute value.

    Training values map into ``[-1, 1]``; zeros stay zero, so sparsity is kept.
    """

    _native_name = "MaxAbsScaler"

    def __init__(self) -> None:
        pass
