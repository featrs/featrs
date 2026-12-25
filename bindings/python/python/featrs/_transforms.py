"""Distribution transforms, discretization and outlier handling.

LogTransformer, PowerTransformer, QuantileTransformer, Normalizer, Binarizer,
KBinsDiscretizer, Winsorizer, OutlierClipper and AutoScaler.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ._base import FeatrsTransformer, InverseTransformMixin
from ._scaling import _by_input

__all__ = [
    "AutoScaler",
    "Binarizer",
    "KBinsDiscretizer",
    "LogTransformer",
    "Normalizer",
    "OutlierClipper",
    "PowerTransformer",
    "QuantileTransformer",
    "Winsorizer",
]


def _columns(columns: Sequence[str] | None) -> object:
    """A column subset for the native constructor.

    A bare string is passed through so the native constructor rejects it
    instead of splitting it into characters.
    """
    if columns is None or isinstance(columns, str):
        return columns
    return list(columns)


class LogTransformer(InverseTransformMixin, FeatrsTransformer):
    """Apply a logarithm to ``Float64`` columns.

    The NumPy equivalents are ``np.log``, ``np.log1p``, ``np.log2`` and
    ``np.log10``; ``method="log"`` with a ``base`` computes
    ``np.log(x) / np.log(base)``. Nulls stay null and ``NaN`` stays ``NaN``.
    Columns of other dtypes pass through unchanged.

    Parameters
    ----------
    method : {"log1p", "log", "log2", "log10"}, default="log1p"
        The logarithm. ``"log1p"`` is ``ln(1 + x)``, defined for ``x > -1`` and
        zero at zero.
    base : float or None, default=None
        Base of the logarithm for ``method="log"`` (``None`` is the natural
        logarithm). Must be finite, positive and not 1. Setting it with any
        other ``method`` is an error.
    check_positive : bool, default=True
        Reject training data outside the logarithm's domain (``x <= 0``, or
        ``x <= -1`` for ``"log1p"``) at ``fit``. When ``False`` such values
        become ``NaN`` or ``-inf`` at ``transform``, as in NumPy.
    columns : sequence of str or None, default=None
        Columns to transform. ``None`` uses every ``Float64`` column. Each
        named column must be ``Float64``.

    Notes
    -----
    scikit-learn has no log transformer; ``FunctionTransformer(np.log1p)`` is
    the closest. The domain check only runs on the training data: values
    outside the domain seen at ``transform`` follow IEEE-754 (``NaN`` or
    ``-inf``). ``inverse_transform`` applies ``exp``, ``expm1`` or ``base**y``.
    """

    _native_name = "LogTransformer"

    def __init__(
        self,
        *,
        method: str = "log1p",
        base: float | None = None,
        check_positive: bool = True,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.method = method
        self.base = base
        self.check_positive = check_positive
        self.columns = columns

    def _native_params(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "base": None if self.base is None else float(self.base),
            "check_positive": self.check_positive,
            "columns": _columns(self.columns),
        }


class PowerTransformer(InverseTransformMixin, FeatrsTransformer):
    """Make ``Float64`` columns more Gaussian with a Yeo-Johnson or Box-Cox transform.

    The power parameter ``lambda`` of each column is the maximum-likelihood
    estimate on the training data's non-null, finite values; the transformed
    column is then standardized to zero mean and unit variance when
    ``standardize`` is true. Nulls stay null. Columns of other dtypes pass
    through unchanged.

    Parameters
    ----------
    method : {"yeo-johnson", "box-cox"}, default="yeo-johnson"
        ``"box-cox"`` requires strictly positive values, at ``fit`` and at
        ``transform``; ``"yeo-johnson"`` accepts any real value.
    standardize : bool, default=True
        Standardize the transformed output (population standard deviation).

    Attributes
    ----------
    lambdas_ : ndarray of shape (n_features_in_,)
        The fitted ``lambda`` of each input column, in input order. ``NaN``
        for a column that is not ``Float64``.

    Notes
    -----
    scikit-learn maximizes the same log-likelihood with Brent's method and an
    unbounded search; featrs uses a golden-section search over
    ``lambda`` in ``[-5, 5]``. On data whose optimum lies inside that interval
    the two agree to about ``1e-6`` in ``lambda``; outside it featrs stops at
    the boundary. A column that is constant after the transform cannot be
    standardized and is rejected (``ComputationError``) where scikit-learn
    leaves it unscaled.
    """

    _native_name = "PowerTransformer"

    def __init__(self, *, method: str = "yeo-johnson", standardize: bool = True) -> None:
        self.method = method
        self.standardize = standardize

    @property
    def lambdas_(self) -> npt.NDArray[np.float64]:
        """The fitted ``lambda`` of each input column, in input order."""
        core: Any = self._check_fitted()
        return _by_input(self, core.lambdas())


class QuantileTransformer(InverseTransformMixin, FeatrsTransformer):
    """Map ``Float64`` columns to a uniform or normal distribution by their quantiles.

    ``fit`` stores ``min(n_quantiles, n_samples)`` evenly spaced quantiles of
    each column's non-null, finite training values; ``transform`` maps each
    value to its rank on that grid by linear interpolation, then through the
    inverse normal CDF for ``output_distribution="normal"``. Values outside
    the training range clip to rank 0 or 1. Nulls stay null and ``NaN`` stays
    ``NaN``.

    Parameters
    ----------
    n_quantiles : int, default=1000
        Number of quantiles of the reference grid (at least 1).
    output_distribution : {"uniform", "normal"}, default="uniform"
        Target distribution of the transformed data.

    Attributes
    ----------
    quantiles_ : ndarray of shape (min(n_quantiles, n_samples), n_features_in_)
        The fitted quantiles of each input column, one column per input
        column in input order. ``NaN`` for a column that is not ``Float64``.

    Notes
    -----
    Differences from scikit-learn:

    * No ``subsample``: featrs always computes the quantiles from every
      training row (scikit-learn subsamples to 10,000 rows by default).
      Pass ``subsample`` larger than the data to scikit-learn to compare.
    * Ties: scikit-learn averages the forward and backward interpolation, so a
      run of equal values maps to the middle of its rank range; featrs maps an
      exact reference value to that reference's rank. Data without repeated
      values transforms identically.
    * For ``output_distribution="normal"``, ranks are clipped to
      ``[1e-15, 1 - 1e-15]`` before the inverse normal CDF (about ±7.9),
      where scikit-learn clips to ``[1e-7, 1 - 1e-7]`` (about ±5.2).
    """

    _native_name = "QuantileTransformer"

    def __init__(self, *, n_quantiles: int = 1000, output_distribution: str = "uniform") -> None:
        self.n_quantiles = n_quantiles
        self.output_distribution = output_distribution

    @property
    def quantiles_(self) -> npt.NDArray[np.float64]:
        """The fitted quantiles, one column per input column."""
        core: Any = self._check_fitted()
        by_name: dict[str, list[float]] = dict(core.quantiles())
        n_quantiles = len(next(iter(by_name.values())))
        out = np.full((n_quantiles, len(self._input_names)), np.nan)
        for i, name in enumerate(self._input_names):
            if name in by_name:
                out[:, i] = by_name[name]
        return out


class Normalizer(FeatrsTransformer):
    """Scale each row to unit norm.

    Every column must be ``Float64``: the norm runs across all columns of a
    row. Nulls and ``NaN`` values are left out of the norm and stay missing.
    A row whose norm is zero is left unchanged.

    Parameters
    ----------
    norm : {"l2", "l1", "max"}, default="l2"
        The norm each row is divided by.

    Notes
    -----
    ``fit`` learns nothing (it only validates dtypes), as in scikit-learn.
    scikit-learn rejects missing values; featrs ignores them when computing
    the norm.
    """

    _native_name = "Normalizer"

    def __init__(self, *, norm: str = "l2") -> None:
        self.norm = norm


class Binarizer(FeatrsTransformer):
    """Threshold ``Float64`` columns: values above ``threshold`` become 1, others 0.

    Parameters
    ----------
    threshold : float, default=0.0
        Values strictly greater than ``threshold`` map to ``1.0``. Must be
        finite.

    Notes
    -----
    Missing data stays missing: nulls stay null and, unlike scikit-learn
    (which maps ``NaN`` to 0), ``NaN`` becomes null. Columns of other dtypes
    pass through unchanged. ``fit`` learns nothing.
    """

    _native_name = "Binarizer"

    def __init__(self, *, threshold: float = 0.0) -> None:
        self.threshold = threshold

    def _native_params(self) -> dict[str, Any]:
        return {"threshold": float(self.threshold)}


class KBinsDiscretizer(FeatrsTransformer):
    """Bin ``Float64`` columns into intervals.

    Parameters
    ----------
    n_bins : int, default=5
        Number of bins per column (at least 2). Fewer bins are produced where
        bin edges coincide (constant columns, heavily tied quantiles, merged
        k-means centers); see ``n_bins_``.
    strategy : {"uniform", "quantile", "kmeans"}, default="uniform"
        Equal-width bins, equal-population bins, or bins whose edges are the
        midpoints between 1-D k-means centers.
    encode : {"ordinal", "onehot-dense", "onehot", "onehot-dense-drop-first"}, default="ordinal"
        ``"ordinal"`` replaces each column with its bin index (``Float64``).
        ``"onehot-dense"`` (and its alias ``"onehot"``) replaces each column
        with one dense 0/1 column per bin, named ``{column}_bin_{j}``;
        ``"onehot-dense-drop-first"`` drops the first of them.

    Attributes
    ----------
    n_bins_ : ndarray of shape (n_discretized_columns,)
        Effective number of bins of each discretized column, in input order.

    Notes
    -----
    Differences from scikit-learn:

    * The default ``encode`` is ``"ordinal"`` (scikit-learn: ``"onehot"``,
      sparse). featrs output is always dense, so ``"onehot"`` behaves as
      ``"onehot-dense"``.
    * ``"quantile"`` edges interpolate linearly between order statistics
      (scikit-learn's ``quantile_method="linear"``).
    * ``"kmeans"`` seeds the centers at evenly spaced ranks of the distinct
      values and runs Lloyd's algorithm; scikit-learn seeds at the centers of
      uniform bins. Well-separated clusters give the same bins; ambiguous data
      can converge differently.
    * Only edges that are exactly equal are merged; scikit-learn also merges
      bins narrower than ``1e-8``.
    * Missing values are kept: in ordinal mode nulls stay null and non-finite
      values become ``NaN``; in one-hot modes both give all-zero rows.
      scikit-learn rejects missing values.
    * Columns of other dtypes pass through unchanged.
    """

    _native_name = "KBinsDiscretizer"

    def __init__(
        self, *, n_bins: int = 5, strategy: str = "uniform", encode: str = "ordinal"
    ) -> None:
        self.n_bins = n_bins
        self.strategy = strategy
        self.encode = encode

    @property
    def n_bins_(self) -> npt.NDArray[np.int64]:
        """Effective number of bins of each discretized column, in input order."""
        # Class-specific native methods are not in the NativeTransformer protocol.
        core: Any = self._check_fitted()
        counts: list[int | None] = core.effective_bins(list(self._input_names))
        return np.asarray([n for n in counts if n is not None], dtype=np.int64)


class Winsorizer(FeatrsTransformer):
    """Clip ``Float64`` columns at quantiles of the training data.

    For each column, ``fit`` learns the ``quantiles[0]`` and ``quantiles[1]``
    quantiles of the non-null, finite training values (linear interpolation,
    NumPy's default), and ``transform`` clamps every value into that range.
    Nulls stay null and ``NaN`` stays ``NaN``; ``±inf`` is clipped.

    Parameters
    ----------
    quantiles : tuple of (float, float), default=(0.05, 0.95)
        Lower and upper quantile, with ``0 <= lower < upper <= 1``.
    columns : sequence of str or None, default=None
        Columns to clip. ``None`` uses every ``Float64`` column; columns of
        other dtypes pass through unchanged.

    Notes
    -----
    scikit-learn has no winsorizer. The result equals
    ``np.clip(x, *np.quantile(x_train, quantiles))`` per column.
    """

    _native_name = "Winsorizer"

    def __init__(
        self,
        *,
        quantiles: tuple[float, float] = (0.05, 0.95),
        columns: Sequence[str] | None = None,
    ) -> None:
        self.quantiles = quantiles
        self.columns = columns

    def _native_params(self) -> dict[str, Any]:
        lo, hi = self.quantiles
        return {"quantiles": (float(lo), float(hi)), "columns": _columns(self.columns)}


class OutlierClipper(FeatrsTransformer):
    """Clip ``Float64`` columns to fences derived from a statistical rule.

    Parameters
    ----------
    method : {"iqr", "zscore", "mad"}, default="iqr"
        ``"iqr"``: Tukey's fences ``[Q1 - k*IQR, Q3 + k*IQR]``.
        ``"zscore"``: ``mean ± k*std`` (population standard deviation).
        ``"mad"``: ``median ± k*1.4826*MAD`` (median absolute deviation).
    k : float or None, default=None
        Multiplier of the fences; finite and positive. ``None`` uses 1.5 for
        ``"iqr"`` and 3.0 for ``"zscore"`` and ``"mad"``.
    columns : sequence of str or None, default=None
        Columns to clip. ``None`` uses every ``Float64`` column; columns of
        other dtypes pass through unchanged.

    Notes
    -----
    scikit-learn has no outlier clipper. Statistics are computed from the
    non-null, finite training values (quartiles by linear interpolation).
    A column without spread (constant, or zero IQR/std/MAD) passes through
    unchanged instead of collapsing onto one value. Nulls stay null and
    ``NaN`` stays ``NaN``.
    """

    _native_name = "OutlierClipper"

    def __init__(
        self,
        *,
        method: str = "iqr",
        k: float | None = None,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.method = method
        self.k = k
        self.columns = columns

    def _native_params(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "k": None if self.k is None else float(self.k),
            "columns": _columns(self.columns),
        }


class AutoScaler(FeatrsTransformer):
    """Choose a scaler per ``Float64`` column from its distribution.

    With ``strategy="auto"`` each column goes to the scaler matching its
    shape: mostly-zero or near-constant columns to ``MaxAbsScaler``, columns
    with extreme outliers to ``RobustScaler``, skewed columns to
    ``PowerTransformer``, flat (low-kurtosis) columns to ``MinMaxScaler``, and
    everything else to ``StandardScaler``. Columns of other dtypes, and
    ``Float64`` columns with no finite value, pass through unchanged.

    Parameters
    ----------
    strategy : {"auto", "standard", "minmax", "robust", "maxabs", "power"}, default="auto"
        ``"auto"`` uses the heuristic; any other value forces that scaler on
        every ``Float64`` column (its own errors are not caught).

    Attributes
    ----------
    chosen_ : str or None
        The scaler(s) applied, e.g. ``"StandardScaler+RobustScaler"``.
    column_types_ : dict of str to str
        The strategy applied to each scaled column.

    Notes
    -----
    Output columns are grouped by the chosen scaler, with pass-through
    columns last, not in input order. A fitted ``AutoScaler`` cannot be
    pickled: its fitted state holds the chosen scalers as trait objects.
    """

    _native_name = "AutoScaler"
    _unpicklable_reason = (
        "its fitted state holds the sub-transformers it chose at fit time, "
        "which featrs cannot serialize yet"
    )

    def __init__(self, *, strategy: str = "auto") -> None:
        self.strategy = strategy

    @property
    def chosen_(self) -> str | None:
        """The scaler(s) applied, e.g. ``"StandardScaler+RobustScaler"``."""
        core: Any = self._check_fitted()  # chosen_name is AutoScaler-specific
        name: str | None = core.chosen_name()
        return name

    @property
    def column_types_(self) -> dict[str, str]:
        """The strategy applied to each scaled column, in inspection order."""
        core: Any = self._check_fitted()
        types: list[tuple[str, str]] | None = core.column_types()
        return dict(types or [])
