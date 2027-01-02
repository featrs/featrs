"""Feature selectors: VarianceThreshold, ConstantColumnRemover,
DuplicateColumnRemover, SelectKBest, SelectPercentile, CorrelationThreshold,
MutualInformationSelector."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np

from ._base import FeatrsTransformer, SupervisedMixin
from .exceptions import InvalidParameterError

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = [
    "ConstantColumnRemover",
    "CorrelationThreshold",
    "DuplicateColumnRemover",
    "MutualInformationSelector",
    "SelectKBest",
    "SelectPercentile",
    "VarianceThreshold",
]


class _Scored(Protocol):
    def scores(self) -> list[tuple[str, float]] | None: ...


class _SelectorMixin:
    """``get_support`` for transformers whose output is a subset of the input."""

    def get_support(self: Any, indices: bool = False) -> npt.NDArray[Any]:
        """Mask (or integer indices) of the input features that were selected.

        Parameters
        ----------
        indices : bool, default=False
            Return the integer positions of the selected features instead of a
            boolean mask over the input features.

        Notes
        -----
        The mask is over the input features in input order, and the output
        of ``transform`` keeps that order, so ``X[:, get_support()]`` equals
        ``transform(X)``.
        """
        fitted = self._check_fitted()
        selected = set(fitted.core.feature_names_out(list(fitted.input_names)))
        mask = np.array([name in selected for name in fitted.input_names], dtype=bool)
        return np.flatnonzero(mask) if indices else mask


class _ScoresMixin:
    """``scores_`` for selectors whose native object reports feature scores."""

    @property
    def scores_(self: Any) -> npt.NDArray[np.float64]:
        """Score of each input feature from the last fit, in input order.

        Features that were not scored (columns that are not ``Float64``)
        are ``nan``.
        """
        fitted = self._check_fitted()
        core = cast("_Scored", fitted.core)
        by_name = dict(core.scores() or [])
        return np.array([by_name.get(n, np.nan) for n in fitted.input_names], dtype=np.float64)


# ---------------------------------------------------------------------------
# Unsupervised selectors
# ---------------------------------------------------------------------------


class VarianceThreshold(_SelectorMixin, FeatrsTransformer):
    """Remove ``Float64`` features whose variance does not exceed ``threshold``.

    A feature is kept only when its population variance (``ddof=0``) is
    strictly greater than ``threshold``, so ``threshold=0`` removes exactly the
    constant features. This is the same rule as scikit-learn's
    ``VarianceThreshold``.

    Parameters
    ----------
    threshold : float, default=0.0
        Features with a variance less than or equal to this are removed.
        Must be finite and non-negative.

    Notes
    -----
    Differences from :class:`sklearn.feature_selection.VarianceThreshold`:

    * Only ``Float64`` columns are scored and kept. Columns of any other
      dtype (integers, strings, ...) in a Polars or pandas frame are
      **dropped** from the output. NumPy input is converted to ``Float64``,
      so every column is scored.
    * Variance is computed over finite values only. Missing values (``null``,
      or ``NaN`` in NumPy/pandas input) and ``±inf`` do not contribute, and a
      column with no finite value is dropped.
    * If no feature passes, ``fit`` raises
      :class:`~featrs.exceptions.InvalidInputError` (scikit-learn raises a
      ``ValueError`` too).
    """

    _native_name = "VarianceThreshold"

    def __init__(self, *, threshold: float = 0.0) -> None:
        self.threshold = threshold

    def _native_params(self) -> dict[str, Any]:
        return {"threshold": float(self.threshold)}


class ConstantColumnRemover(_SelectorMixin, FeatrsTransformer):
    """Remove columns of any dtype that hold a single distinct value.

    Parameters
    ----------
    ignore_nulls : bool, default=True
        If True, nulls are ignored when counting distinct values, so a column
        that is constant apart from nulls (or entirely null) is removed. If
        False, any column that contains a null is kept.

    Notes
    -----
    Unlike :class:`VarianceThreshold`, every dtype is checked (strings,
    integers, booleans, dates, ...). ``NaN`` in a Polars ``Float64`` column is
    a value: ``[NaN, NaN]`` is constant, ``[NaN, 1.0]`` is not. If every
    column is constant, ``fit`` raises
    :class:`~featrs.exceptions.InvalidInputError`. scikit-learn has no direct
    equivalent; ``VarianceThreshold(threshold=0)`` is the closest for numeric
    data.
    """

    _native_name = "ConstantColumnRemover"
    _array_dtype = "infer"
    _accepts_strings = True

    def __init__(self, *, ignore_nulls: bool = True) -> None:
        self.ignore_nulls = ignore_nulls


class DuplicateColumnRemover(_SelectorMixin, FeatrsTransformer):
    """Remove columns whose values duplicate an earlier column.

    Two columns are duplicates when they have the same dtype and equal values
    at every row. The leftmost column of each duplicate group is kept, so the
    output keeps the input order.

    Parameters
    ----------
    consider_nulls : bool, default=False
        If False, null positions must match exactly. If True, a null in either
        column counts as equal to any value, so ``[1, null]`` duplicates
        ``[1, 5]``.

    Notes
    -----
    Columns of different dtypes are never duplicates (an ``Int64`` column and
    a ``Float64`` column with equal values are both kept). ``NaN`` equals
    ``NaN``. The comparison is pairwise, ``O(rows * columns^2)``.
    scikit-learn has no equivalent.
    """

    _native_name = "DuplicateColumnRemover"
    _array_dtype = "infer"
    _accepts_strings = True

    def __init__(self, *, consider_nulls: bool = False) -> None:
        self.consider_nulls = consider_nulls


class CorrelationThreshold(_SelectorMixin, FeatrsTransformer):
    """Remove ``Float64`` features highly correlated with an earlier feature.

    Columns are visited in input order; a column is dropped when its absolute
    correlation with any already-kept column is greater than or equal to
    ``threshold``. The output keeps the input order.

    Parameters
    ----------
    threshold : float, default=0.9
        Absolute correlation at or above which a feature is dropped, in
        ``[0, 1]``. ``1.0`` drops only perfectly correlated features; ``0.0``
        keeps only the first feature.
    method : {"pearson", "spearman"}, default="pearson"
        Correlation coefficient.

    Notes
    -----
    Only ``Float64`` columns are considered; columns of other dtypes are
    dropped from the output. Correlations use pairwise-complete rows (both
    values present and finite). An undefined correlation (a constant column,
    or fewer than three complete rows) counts as ``0``, so such a column is
    kept whenever ``threshold > 0``. scikit-learn has no equivalent.
    """

    _native_name = "CorrelationThreshold"

    def __init__(
        self, *, threshold: float = 0.9, method: Literal["pearson", "spearman"] = "pearson"
    ) -> None:
        self.threshold = threshold
        self.method = method

    def _native_params(self) -> dict[str, Any]:
        return {"threshold": float(self.threshold), "method": self.method}


# ---------------------------------------------------------------------------
# Supervised selectors
# ---------------------------------------------------------------------------


def _native_k(k: int | Literal["all"]) -> int | None:
    if isinstance(k, str):
        if k != "all":
            raise InvalidParameterError(f"k must be a positive integer or 'all', got {k!r}")
        return None
    return k


class SelectKBest(SupervisedMixin, _ScoresMixin, _SelectorMixin, FeatrsTransformer):
    """Keep the ``k`` ``Float64`` features with the highest univariate scores.

    Parameters
    ----------
    score_func : {"f_classif", "f_regression"}, default="f_classif"
        Scoring function: the ANOVA F-value between each feature and class
        labels (``f_classif``), or the F-value of a univariate linear
        regression on a continuous target (``f_regression``), as in
        :func:`sklearn.feature_selection.f_classif` /
        :func:`~sklearn.feature_selection.f_regression`.
    k : int or "all", default=10
        Number of features to keep. ``"all"`` (or any ``k`` at least the
        number of scored features) keeps every scored feature.

    Attributes
    ----------
    scores_ : ndarray of shape (n_features_in_,)
        Score of each input feature, ``nan`` for features that were not
        scored.

    Notes
    -----
    Differences from :class:`sklearn.feature_selection.SelectKBest`:

    * ``score_func`` is a string, not a callable; there are no p-values
      (``pvalues_``).
    * Among equal scores at the cut-off, the feature earlier in the input is
      kept.
    * Only ``Float64`` columns are scored; columns of other dtypes are
      dropped from the output.
    * ``k`` larger than the number of features keeps all of them instead of
      raising.
    * ``y`` must be numeric for ``f_regression``; ``f_classif`` also accepts
      class names (strings or categories).
    * Rows with a missing feature or target value are excluded per feature
      instead of raising. A feature that separates the classes perfectly
      scores ``inf``, as in scikit-learn; a constant feature scores ``0``
      where scikit-learn reports ``nan``.
    """

    _native_name = "SelectKBest"

    def __init__(
        self,
        *,
        score_func: Literal["f_classif", "f_regression"] = "f_classif",
        k: int | Literal["all"] = 10,
    ) -> None:
        self.score_func = score_func
        self.k = k

    def _is_classification(self) -> bool:
        return self.score_func == "f_classif"

    def _native_params(self) -> dict[str, Any]:
        return {"score_func": self.score_func, "k": _native_k(self.k)}


class SelectPercentile(SupervisedMixin, _ScoresMixin, _SelectorMixin, FeatrsTransformer):
    """Keep the highest-scoring ``percentile`` percent of ``Float64`` features.

    Parameters
    ----------
    score_func : {"f_classif", "f_regression"}, default="f_classif"
        Scoring function, as for :class:`SelectKBest`.
    percentile : float, default=10
        Percentage of features to keep, in ``(0, 100]``. The number kept is
        ``ceil(percentile * n_scored / 100)``, and at least one.

    Attributes
    ----------
    scores_ : ndarray of shape (n_features_in_,)
        Score of each input feature, ``nan`` for features that were not
        scored.

    Notes
    -----
    Differences from :class:`sklearn.feature_selection.SelectPercentile`:

    * The number of features kept is ``ceil(percentile * n / 100)`` (at least
      one); scikit-learn keeps the features scoring above the
      ``100 - percentile`` percentile of the scores, which can keep a
      different count when scores tie.
    * Among equal scores at the cut-off, the feature whose name sorts first
      is kept.
    * ``percentile=0`` is rejected (scikit-learn keeps no features).
    * See :class:`SelectKBest` for scoring, dtype and target differences.
    """

    _native_name = "SelectPercentile"

    def __init__(
        self,
        *,
        score_func: Literal["f_classif", "f_regression"] = "f_classif",
        percentile: float = 10,
    ) -> None:
        self.score_func = score_func
        self.percentile = percentile

    def _is_classification(self) -> bool:
        return self.score_func == "f_classif"

    def _native_params(self) -> dict[str, Any]:
        return {"score_func": self.score_func, "percentile": float(self.percentile)}


class MutualInformationSelector(SupervisedMixin, _ScoresMixin, _SelectorMixin, FeatrsTransformer):
    """Keep the ``k`` ``Float64`` features with the highest mutual information
    with the target.

    Mutual information is estimated with k-nearest-neighbour estimators: the
    Kraskov (KSG) estimator for a continuous target, and Ross's
    continuous/discrete estimator for class labels, the ones
    :func:`sklearn.feature_selection.mutual_info_regression` /
    :func:`~sklearn.feature_selection.mutual_info_classif` use.

    Parameters
    ----------
    k : int or "all", default=10
        Number of features to keep.
    task : {"classification", "regression"}, default="classification"
        Whether ``y`` holds class labels or a continuous value.
    n_neighbors : int, default=3
        Number of neighbours of the estimator.

    Attributes
    ----------
    scores_ : ndarray of shape (n_features_in_,)
        Estimated mutual information (nats) of each input feature, ``nan``
        for features that were not scored.

    Notes
    -----
    Differences from scikit-learn's ``mutual_info_*`` with ``SelectKBest``:

    * featrs is deterministic: scikit-learn adds small random noise to
      continuous variables (``random_state``) and featrs does not. It
      min-max scales each feature (and a regression target) to ``[0, 1]``
      where scikit-learn scales to unit variance; the estimate is invariant
      under either in theory but the finite-sample values differ. Expect
      similar rankings for clearly informative features, not equal scores.
    * Among equal scores at the cut-off, the feature whose name sorts first
      is kept.
    * Rows with a missing or non-finite feature or target are excluded per
      feature instead of raising. ``y`` must be numeric for
      ``task="regression"``; ``task="classification"`` also accepts class
      names (strings or categories).
    * The estimator is brute force: ``O(rows^2 * features)``.
    """

    _native_name = "MutualInformationSelector"

    def __init__(
        self,
        *,
        k: int | Literal["all"] = 10,
        task: Literal["classification", "regression"] = "classification",
        n_neighbors: int = 3,
    ) -> None:
        self.k = k
        self.task = task
        self.n_neighbors = n_neighbors

    def _is_classification(self) -> bool:
        return self.task == "classification"

    def _native_params(self) -> dict[str, Any]:
        return {"k": _native_k(self.k), "task": self.task, "n_neighbors": self.n_neighbors}
