"""Missing values: SimpleImputer, AutoImputer, MissingIndicator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from ._base import FeatrsTransformer
from ._io import ArrayDtype

__all__ = ["AutoImputer", "MissingIndicator", "SimpleImputer"]


class SimpleImputer(FeatrsTransformer):
    """Fill missing values of ``Float64`` columns with a per-column statistic.

    Both null and ``NaN`` count as missing: they are left out of the
    statistic and filled at ``transform``.

    Parameters
    ----------
    strategy : {"mean", "median", "most_frequent", "constant"}, default="mean"
        The fill value: the column mean, median, mode (smallest value on a
        tie), or ``fill_value``.
    fill_value : float or None, default=None
        The fill value for ``strategy="constant"`` (``None`` means 0.0, as in
        scikit-learn). Ignored by the other strategies. Must not be ``NaN``.

    Attributes
    ----------
    statistics_ : ndarray of shape (n_features_in_,)
        The fill value of each input column, in input order. ``NaN`` for a
        column the imputer does not fill: one that is not ``Float64``, or one
        whose mean or median is not finite (it had no missing value at fit).

    Notes
    -----
    Differences from scikit-learn:

    * A mean or median that is not finite (such as the mean of a column with
      ``inf``) is rejected at ``fit`` if the column has a missing value, and
      otherwise at ``transform`` once a missing value appears in it.
    * A column with no observed value is rejected (``ComputationError``)
      for ``"mean"``, ``"median"`` and ``"most_frequent"``; scikit-learn
      drops it (``keep_empty_features=False``).
    * Columns of other dtypes pass through unchanged, missing values
      included; there is no string ``fill_value``.
    * No ``missing_values`` or ``add_indicator`` (use
      :class:`MissingIndicator`).
    """

    _native_name = "SimpleImputer"

    def __init__(self, *, strategy: str = "mean", fill_value: float | None = None) -> None:
        self.strategy = strategy
        self.fill_value = fill_value

    def _native_params(self) -> dict[str, Any]:
        fill = None if self.fill_value is None else float(self.fill_value)
        return {"strategy": self.strategy, "fill_value": fill}

    @property
    def statistics_(self) -> npt.NDArray[np.float64]:
        """The fill value of each input column, in input order."""
        core: Any = self._check_fitted()
        by_name: dict[str, float] = dict(core.statistics())
        return np.array([by_name.get(n, np.nan) for n in self._input_names], dtype=np.float64)


class AutoImputer(FeatrsTransformer):
    """Choose an imputation strategy per ``Float64`` column from its data.

    For each ``Float64`` column with a missing value (null or ``NaN``):

    1. an entirely missing column follows ``null_column_behavior``;
    2. a column whose null fraction is at least ``high_null_threshold`` is
       left unchanged (``"skipped"``);
    3. otherwise it is filled with its median when ``|skewness| >
       skew_threshold``, and with its mean otherwise.

    ``strategy`` replaces steps 2 and 3 with one strategy for every column.
    Columns without missing values, and columns of other dtypes, pass through.

    Parameters
    ----------
    strategy : {"mean", "median", "most_frequent", "constant"} or None, default=None
        ``None`` uses the heuristic above; anything else forces that
        :class:`SimpleImputer` strategy on every column.
    fill_value : float or None, default=None
        Fill value of a forced ``"constant"`` strategy (``None`` means 0.0).
    high_null_threshold : float, default=0.5
        Null fraction at or above which the heuristic leaves a column
        unchanged. Nonnegative; values above 1 disable the skip.
    skew_threshold : float or None, default=1.0
        ``|skewness|`` above which the heuristic uses the median. Finite and
        nonnegative; ``None`` disables the test (always the mean).
    null_column_behavior : {"drop", "error", "fill"}, default="drop"
        What to do with an entirely missing column: remove it from the
        output, raise at ``fit``, or fill it with 0.0. A forced ``"constant"``
        strategy fills it with ``fill_value`` instead.

    Attributes
    ----------
    chosen_ : str or None
        The strategies used, e.g. ``"Mean+Median"``.
    column_types_ : dict of str to str
        The decision for each column that had a missing value: ``"mean"``,
        ``"median"``, ``"most_frequent"``, ``"constant"``, ``"skipped"`` or
        ``"dropped"``.

    Notes
    -----
    scikit-learn has no equivalent. Output columns are grouped by strategy,
    with pass-through columns last, not in input order. A fitted
    ``AutoImputer`` cannot be pickled: its fitted state holds the chosen
    imputers as trait objects.
    """

    _native_name = "AutoImputer"
    _unpicklable_reason = (
        "its fitted state holds the sub-transformers it chose at fit time, "
        "which featrs cannot serialize yet"
    )

    def __init__(
        self,
        *,
        strategy: str | None = None,
        fill_value: float | None = None,
        high_null_threshold: float = 0.5,
        skew_threshold: float | None = 1.0,
        null_column_behavior: str = "drop",
    ) -> None:
        self.strategy = strategy
        self.fill_value = fill_value
        self.high_null_threshold = high_null_threshold
        self.skew_threshold = skew_threshold
        self.null_column_behavior = null_column_behavior

    def _native_params(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "fill_value": None if self.fill_value is None else float(self.fill_value),
            "high_null_threshold": float(self.high_null_threshold),
            "skew_threshold": None if self.skew_threshold is None else float(self.skew_threshold),
            "null_column_behavior": self.null_column_behavior,
        }

    @property
    def chosen_(self) -> str | None:
        """The strategies used, e.g. ``"Mean+Median"``."""
        core: Any = self._check_fitted()  # chosen_name is AutoImputer-specific
        name: str | None = core.chosen_name()
        return name

    @property
    def column_types_(self) -> dict[str, str]:
        """The decision for each column that had a missing value."""
        core: Any = self._check_fitted()
        types: list[tuple[str, str]] | None = core.column_types()
        return dict(types or [])


class MissingIndicator(FeatrsTransformer):
    """Append a 0/1 column marking the missing values of each column.

    For every selected column ``c`` the output gains ``c_missing``
    (``Float64``): 1.0 where ``c`` is null, 0.0 elsewhere. Input columns are
    kept unchanged. Works on columns of any dtype.

    Parameters
    ----------
    columns : sequence of str or None, default=None
        Columns to mark. ``None`` marks every column of the training frame.

    Attributes
    ----------
    features_ : ndarray of shape (n_indicators,)
        Input-column indices of the marked columns, in the order of their
        indicators in the output.

    Notes
    -----
    Differences from scikit-learn's ``MissingIndicator(features="all")``:

    * The output keeps the input columns and appends the indicators (as
      ``SimpleImputer(add_indicator=True)`` does), rather than returning the
      indicators alone; indicators are ``Float64`` 0/1, not ``bool``.
    * Null and, in a float column, ``NaN`` count as missing, as in
      ``SimpleImputer``: the indicator marks the cells the imputer fills.
    * There is no ``features="missing-only"``: every selected column gets an
      indicator whether or not it had missing values at ``fit``.
    """

    _native_name = "MissingIndicator"
    _array_dtype: ClassVar[ArrayDtype] = "infer"
    _accepts_strings: ClassVar[bool] = True

    def __init__(self, *, columns: Sequence[str] | None = None) -> None:
        self.columns = columns

    def _native_params(self) -> dict[str, Any]:
        cols = self.columns
        return {"columns": cols if cols is None or isinstance(cols, str) else list(cols)}

    @property
    def features_(self) -> npt.NDArray[np.intp]:
        """Input-column indices of the marked columns, in indicator order."""
        core: Any = self._check_fitted()
        position = {n: i for i, n in enumerate(self._input_names)}
        return np.array([position[c] for c in core.columns()], dtype=np.intp)
