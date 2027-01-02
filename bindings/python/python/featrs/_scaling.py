"""Scalers: StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from ._base import FeatrsTransformer, InverseTransformMixin, _FittedState

__all__ = ["MaxAbsScaler", "MinMaxScaler", "RobustScaler", "StandardScaler"]


def _by_input(fitted: _FittedState, pairs: list[tuple[str, float]]) -> npt.NDArray[np.float64]:
    """Fitted ``(column, value)`` pairs as an array in input order.

    Columns without a fitted value (such as non-``Float64`` ones) are ``nan``.
    """
    by_name = dict(pairs)
    return np.array([by_name.get(n, np.nan) for n in fitted.input_names], dtype=np.float64)


def _optional(
    fitted: _FittedState, pairs: list[tuple[str, float]] | None
) -> npt.NDArray[np.float64] | None:
    """Like ``_by_input``, but ``None`` for an attribute the settings turn off."""
    return None if pairs is None else _by_input(fitted, pairs)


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

    Attributes
    ----------
    mean_ : ndarray of shape (n_features_in_,) or None
        Mean of each feature in the training data, or ``None`` when
        ``with_mean=False`` (scikit-learn also reports it with
        ``with_std=True``).
    var_ : ndarray of shape (n_features_in_,) or None
        Population variance of each feature, or ``None`` when
        ``with_std=False``.
    scale_ : ndarray of shape (n_features_in_,) or None
        Standard deviation of each feature, or ``None`` when
        ``with_std=False``.

    Features that are not scaled (non-``Float64`` columns) are ``nan``.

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

    @property
    def mean_(self) -> npt.NDArray[np.float64] | None:
        """Mean of each feature in the training data, in input order."""
        fitted = self._check_fitted()
        core: Any = fitted.core
        return _optional(fitted, core.mean())

    @property
    def scale_(self) -> npt.NDArray[np.float64] | None:
        """Standard deviation of each feature in the training data, in input order."""
        fitted = self._check_fitted()
        core: Any = fitted.core
        return _optional(fitted, core.std())

    @property
    def var_(self) -> npt.NDArray[np.float64] | None:
        """Population variance of each feature in the training data, in input order."""
        scale = self.scale_
        return None if scale is None else scale**2


class MinMaxScaler(InverseTransformMixin, FeatrsTransformer):
    """Scale ``Float64`` columns to ``feature_range`` using the fitted min and max.

    Parameters
    ----------
    feature_range : tuple of (float, float), default=(0.0, 1.0)
        Desired range of the transformed training data.

    Attributes
    ----------
    data_min_ : ndarray of shape (n_features_in_,)
        Minimum of each feature in the training data.
    data_max_ : ndarray of shape (n_features_in_,)
        Maximum of each feature in the training data.
    data_range_ : ndarray of shape (n_features_in_,)
        ``data_max_ - data_min_``.
    scale_ : ndarray of shape (n_features_in_,)
        Per-feature scale, ``(max - min) / data_range_`` of the fitted
        ``feature_range``.
    min_ : ndarray of shape (n_features_in_,)
        Per-feature offset, ``min - data_min_ * scale_``, so that
        ``X * scale_ + min_`` is the transformed value. For extreme data or
        feature ranges these float64 coefficients can overflow or underflow
        where ``transform``, which does not use them, stays finite.

    Features that are not scaled (non-``Float64`` columns) are ``nan``.
    """

    _native_name = "MinMaxScaler"

    def __init__(self, *, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range

    def _native_params(self) -> dict[str, Any]:
        lo, hi = self.feature_range
        return {"feature_range": (float(lo), float(hi))}

    def _min_max(
        self, fitted: _FittedState | None = None
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        state = self._check_fitted() if fitted is None else fitted
        core: Any = state.core
        triples = core.data_min_max()
        lo = _by_input(state, [(n, a) for n, a, _ in triples])
        hi = _by_input(state, [(n, b) for n, _, b in triples])
        return lo, hi

    @property
    def data_min_(self) -> npt.NDArray[np.float64]:
        """Minimum of each feature in the training data, in input order."""
        return self._min_max()[0]

    @property
    def data_max_(self) -> npt.NDArray[np.float64]:
        """Maximum of each feature in the training data, in input order."""
        return self._min_max()[1]

    @property
    def data_range_(self) -> npt.NDArray[np.float64]:
        """Range of each feature in the training data, in input order."""
        lo, hi = self._min_max()
        return hi - lo

    @property
    def scale_(self) -> npt.NDArray[np.float64]:
        """Per-feature scale of the fitted transformation, in input order."""
        fitted = self._check_fitted()
        core: Any = fitted.core
        fitted_range: tuple[float, float] = core.fitted_feature_range()
        lo, hi = self._min_max(fitted)
        r_min, r_max = fitted_range
        return (r_max - r_min) / (hi - lo)

    @property
    def min_(self) -> npt.NDArray[np.float64]:
        """Per-feature offset of the fitted transformation, in input order."""
        fitted = self._check_fitted()
        core: Any = fitted.core
        fitted_range: tuple[float, float] = core.fitted_feature_range()
        lo, hi = self._min_max(fitted)
        r_min, r_max = fitted_range
        scale = (r_max - r_min) / (hi - lo)
        return r_min - lo * scale


class RobustScaler(InverseTransformMixin, FeatrsTransformer):
    """Scale ``Float64`` columns with the median and interquartile range.

    Parameters
    ----------
    with_centering : bool, default=True
        Subtract the median.
    with_scaling : bool, default=True
        Divide by the interquartile range (75th minus 25th percentile).

    Attributes
    ----------
    center_ : ndarray of shape (n_features_in_,) or None
        Median of each feature in the training data, or ``None`` when
        ``with_centering=False``.
    scale_ : ndarray of shape (n_features_in_,) or None
        Interquartile range of each feature, or ``None`` when
        ``with_scaling=False``.

    Features that are not scaled (non-``Float64`` columns) are ``nan``.
    """

    _native_name = "RobustScaler"

    def __init__(self, *, with_centering: bool = True, with_scaling: bool = True) -> None:
        self.with_centering = with_centering
        self.with_scaling = with_scaling

    @property
    def center_(self) -> npt.NDArray[np.float64] | None:
        """Median of each feature in the training data, in input order."""
        fitted = self._check_fitted()
        core: Any = fitted.core
        return _optional(fitted, core.center())

    @property
    def scale_(self) -> npt.NDArray[np.float64] | None:
        """Interquartile range of each feature in the training data, in input order."""
        fitted = self._check_fitted()
        core: Any = fitted.core
        return _optional(fitted, core.scale())


class MaxAbsScaler(InverseTransformMixin, FeatrsTransformer):
    """Scale ``Float64`` columns by their maximum absolute value.

    Training values map into ``[-1, 1]``; zeros stay zero, so sparsity is kept.

    Attributes
    ----------
    max_abs_ : ndarray of shape (n_features_in_,)
        Largest absolute value of each feature in the training data.
    scale_ : ndarray of shape (n_features_in_,)
        Per-feature divisor: ``max_abs_``, with ``1.0`` for an all-zero
        feature, which ``transform`` passes through unchanged.

    Features that are not scaled (non-``Float64`` columns) are ``nan``.
    """

    _native_name = "MaxAbsScaler"

    @property
    def max_abs_(self) -> npt.NDArray[np.float64]:
        """Largest absolute value of each feature in the training data, in input order."""
        fitted = self._check_fitted()
        core: Any = fitted.core
        return _by_input(fitted, core.max_abs())

    @property
    def scale_(self) -> npt.NDArray[np.float64]:
        """Per-feature divisor of the fitted transformation, in input order."""
        max_abs = self.max_abs_
        return np.where(max_abs == 0.0, 1.0, max_abs)
