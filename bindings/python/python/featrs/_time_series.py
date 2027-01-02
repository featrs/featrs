"""Time-series features: Lagger, RollingAggregator, ExpandingAggregator,
ExponentiallyWeightedMovingAverage, Difference, CyclicalEncoder.

Except for :class:`CyclicalEncoder`, these read neighbouring rows, so the rows
must be in time order and every output row depends on the rows before it
(``_row_independent = False``). Transforming a subset or a reordering of the
rows is not the same as subsetting or reordering the output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from ._base import FeatrsTransformer, column_list
from .exceptions import InvalidParameterError

if TYPE_CHECKING:
    import polars as pl

__all__ = [
    "CyclicalEncoder",
    "Difference",
    "ExpandingAggregator",
    "ExponentiallyWeightedMovingAverage",
    "Lagger",
    "RollingAggregator",
]

Aggregation = Literal["mean", "std", "min", "max", "sum"]


class _WindowTransformer(FeatrsTransformer):
    """Shared ``columns`` handling: ``None`` means every input column."""

    _row_independent: ClassVar[bool] = False
    columns: Sequence[str] | None

    def _resolved_columns(self, df: pl.DataFrame) -> list[str]:
        columns = column_list(self.columns)
        return list(df.columns) if columns is None else columns


class Lagger(_WindowTransformer):
    """Append lagged copies of columns, like :meth:`pandas.DataFrame.shift`.

    For every column and every lag ``p`` in ``periods`` a column
    ``{column}_lag_{p}`` is appended whose row ``i`` holds the value of row
    ``i - p``. The first ``p`` rows are missing.

    Parameters
    ----------
    columns : str, sequence of str or None, default=None
        Columns to lag. ``None`` lags every input column. Any dtype can be
        lagged.
    periods : int or sequence of int, default=(1,)
        Unique positive lags. Zero and negative lags are rejected at fit.

    Notes
    -----
    Rows must be in time order; each output row depends on earlier rows, so
    transforming a subset of rows is not row-wise equivalent. The values
    equal ``df[column].shift(p)`` in pandas; the shifted-in positions are
    ``null`` (``NaN`` in NumPy/pandas output).
    """

    _native_name = "Lagger"

    def __init__(
        self, *, columns: Sequence[str] | None = None, periods: int | Sequence[int] = (1,)
    ) -> None:
        self.columns = columns
        self.periods = periods

    def _native_params_for(self, df: pl.DataFrame) -> dict[str, Any]:
        periods: list[int]
        if isinstance(self.periods, Integral):
            periods = [int(self.periods)]
        else:
            periods = list(cast("Sequence[int]", self.periods))
        return {"columns": self._resolved_columns(df), "periods": periods}


class RollingAggregator(_WindowTransformer):
    """Append a rolling-window statistic, like :meth:`pandas.DataFrame.rolling`.

    For every column a ``Float64`` column ``{column}_{function}_{window}`` is
    appended whose row ``i`` aggregates rows ``i - window + 1 .. i``.

    Parameters
    ----------
    window : int
        Window length in rows, ``>= 2``. Required.
    function : {"mean", "std", "min", "max", "sum"}, default="mean"
        Statistic over each window.
    columns : str, sequence of str or None, default=None
        ``Float64`` columns to aggregate. ``None`` uses every input column
        (all must be ``Float64``).
    max_rolling_work : int or None, default=None
        Positive work limit shared across columns in each ``transform``.
        ``None`` uses the Rust default of 100,000,000. Mean, sum and std
        charge ``window`` units per full window without nulls. Min and max
        charge one unit per row plus ``window`` for each all-NaN window or
        window where both signs of zero tie for the extreme. Exceeding the
        limit raises ``InvalidInputError``.

    Notes
    -----
    Differences from ``df.rolling(window).<function>()`` in pandas:

    * The window must be full: the first ``window - 1`` rows are missing
      (pandas' default ``min_periods=window``; there is no ``min_periods``
      option).
    * ``std`` is the population standard deviation (``ddof=0``); pandas
      defaults to ``ddof=1``.
    * A window containing a missing value is missing (pandas with
      ``min_periods=window`` agrees). A Polars ``NaN`` is a value: it makes
      ``mean``/``sum``/``std`` ``NaN`` and is skipped by ``min``/``max``.
    * ``window=1`` is rejected.
    * A result beyond the float64 range from finite values is missing,
      where pandas gives ``±inf``.
    """

    _native_name = "RollingAggregator"
    # Older pickles lack this instance attribute.
    max_rolling_work: int | None = None

    def __init__(
        self,
        *,
        window: int,
        function: Aggregation = "mean",
        columns: Sequence[str] | None = None,
        max_rolling_work: int | None = None,
    ) -> None:
        self.max_rolling_work = max_rolling_work
        self.window = window
        self.function = function
        self.columns = columns

    def _native_params_for(self, df: pl.DataFrame) -> dict[str, Any]:
        return {
            "columns": self._resolved_columns(df),
            "window": self.window,
            "max_rolling_work": self.max_rolling_work,
            "function": self.function,
        }


class ExpandingAggregator(_WindowTransformer):
    """Append an expanding-window statistic, like :meth:`pandas.DataFrame.expanding`.

    For every column a ``Float64`` column ``{column}_expanding_{function}`` is
    appended whose row ``i`` aggregates rows ``0 .. i``.

    Parameters
    ----------
    function : {"mean", "std", "min", "max", "sum"}, default="mean"
        Statistic over the rows so far.
    min_periods : int, default=1
        Number of non-missing values needed before a value is produced,
        ``>= 1``.
    columns : str, sequence of str or None, default=None
        ``Float64`` columns to aggregate. ``None`` uses every input column
        (all must be ``Float64``).

    Notes
    -----
    Differences from ``df.expanding(min_periods).<function>()`` in pandas:

    * ``std`` is the population standard deviation (``ddof=0``); pandas
      defaults to ``ddof=1``.
    * A row whose own value is missing outputs a missing value (the
      statistic still includes every earlier value); pandas outputs the
      statistic of the earlier values.
    * A Polars ``NaN`` is a value: it makes every later ``mean``/``sum``/
      ``std`` ``NaN`` and is skipped by ``min``/``max``.
    * A result beyond the float64 range from finite values is missing,
      where pandas gives ``±inf``.
    """

    _native_name = "ExpandingAggregator"

    def __init__(
        self,
        *,
        function: Aggregation = "mean",
        min_periods: int = 1,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.function = function
        self.min_periods = min_periods
        self.columns = columns

    def _native_params_for(self, df: pl.DataFrame) -> dict[str, Any]:
        return {
            "columns": self._resolved_columns(df),
            "function": self.function,
            "min_periods": self.min_periods,
        }


class ExponentiallyWeightedMovingAverage(_WindowTransformer):
    """Append an exponentially weighted statistic, like :meth:`pandas.DataFrame.ewm`.

    Exactly one of ``com``, ``span``, ``halflife`` or ``alpha`` sets the
    smoothing factor, with pandas' definitions. For every column a
    ``Float64`` column ``{column}_ewm_{statistic}_{alpha}`` is appended, where
    ``alpha`` is the resolved smoothing factor.

    Parameters
    ----------
    com : float or None, default=None
        Center of mass, ``alpha = 1 / (1 + com)``, ``com >= 0``.
    span : float or None, default=None
        Span, ``alpha = 2 / (span + 1)``, ``span >= 1``.
    halflife : float or None, default=None
        Half-life in rows, ``alpha = 1 - exp(ln(0.5) / halflife)``,
        ``halflife > 0``.
    alpha : float or None, default=None
        Smoothing factor in ``(0, 1]``.
    statistic : {"mean", "std", "var"}, default="mean"
        Statistic to compute.
    adjust : bool, default=True
        For ``mean``: normalise by the sum of the weights (pandas'
        ``adjust=True``) instead of the recursive form
        ``y[i] = alpha * x[i] + (1 - alpha) * y[i-1]``.
    min_periods : int, default=0
        Number of non-missing values needed before a value is produced.
    ignore_na : bool, default=False
        How missing values are handled (see Notes).
    columns : str, sequence of str or None, default=None
        ``Float64`` columns to smooth. ``None`` uses every input column
        (all must be ``Float64``).

    Notes
    -----
    Without missing values, ``mean`` equals pandas'
    ``ewm(..., adjust=adjust, min_periods=min_periods).mean()``.
    Differences from pandas:

    * ``var`` and ``std`` are the *biased* estimators computed with the
      recursive (unadjusted) mean, i.e. pandas'
      ``ewm(..., adjust=False).var(bias=True)``, whatever ``adjust`` is; they
      are missing until two values have been seen. pandas defaults to
      ``bias=False``.
    * Missing values: with ``ignore_na=True`` the recursion skips missing
      rows, and the values at non-missing rows equal pandas'
      ``ignore_na=True``; the missing rows themselves are missing where pandas
      repeats the previous value. With ``ignore_na=False`` a missing value
      makes that row and every later row missing (pandas keeps going). A
      Polars ``NaN`` is a value and propagates.
    * There is no ``times`` argument.
    * A result beyond the float64 range from finite values is missing,
      where pandas gives ``±inf``.
    """

    _native_name = "ExponentiallyWeightedMovingAverage"

    def __init__(
        self,
        *,
        com: float | None = None,
        span: float | None = None,
        halflife: float | None = None,
        alpha: float | None = None,
        statistic: Literal["mean", "std", "var"] = "mean",
        adjust: bool = True,
        min_periods: int = 0,
        ignore_na: bool = False,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.com = com
        self.span = span
        self.halflife = halflife
        self.alpha = alpha
        self.statistic = statistic
        self.adjust = adjust
        self.min_periods = min_periods
        self.ignore_na = ignore_na
        self.columns = columns

    def _native_params_for(self, df: pl.DataFrame) -> dict[str, Any]:
        return {
            "columns": self._resolved_columns(df),
            "com": self.com,
            "span": self.span,
            "halflife": self.halflife,
            "alpha": self.alpha,
            "statistic": self.statistic,
            "adjust": self.adjust,
            "min_periods": self.min_periods,
            "ignore_na": self.ignore_na,
        }


class Difference(_WindowTransformer):
    """Append differences or percentage changes, like :meth:`pandas.DataFrame.diff`
    and :meth:`pandas.DataFrame.pct_change`.

    For every column a ``Float64`` column ``{column}_diff_{periods}`` (or
    ``{column}_pct_{periods}``) is appended holding ``x[i] - x[i - periods]``
    (or ``(x[i] - x[i - periods]) / x[i - periods]``).

    Parameters
    ----------
    periods : int, default=1
        Positive lag to difference against. Zero and negative periods are
        rejected at fit for both differences and percentage changes.
    pct_change : bool, default=False
        Compute the relative change instead of the difference.
    columns : str, sequence of str or None, default=None
        ``Float64`` columns to difference. ``None`` uses every input column
        (all must be ``Float64``).

    Notes
    -----
    Values equal pandas' ``diff(periods)`` and
    ``pct_change(periods, fill_method=None)``, except that a percentage
    change from a previous value of exactly ``0`` is missing where pandas
    gives ``±inf`` (or ``NaN`` for ``0 → 0``), and that a result beyond the
    float64 range from finite values is missing where pandas gives ``±inf``.
    """

    _native_name = "Difference"

    def __init__(
        self,
        *,
        periods: int = 1,
        pct_change: bool = False,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.periods = periods
        self.pct_change = pct_change
        self.columns = columns

    def _native_params_for(self, df: pl.DataFrame) -> dict[str, Any]:
        return {
            "columns": self._resolved_columns(df),
            "periods": self.periods,
            "pct_change": self.pct_change,
        }


class CyclicalEncoder(FeatrsTransformer):
    """Encode cyclical features (hour, weekday, month, ...) as sine and cosine.

    For every ``column: period`` in ``periods``, the columns
    ``{column}_sin = sin(2π · x / period)`` and
    ``{column}_cos = cos(2π · x / period)`` are appended, so that values at
    the two ends of a cycle (hour 23 and hour 0) are close.

    Parameters
    ----------
    periods : mapping of str to int
        Each ``Float64`` column to encode and its period, e.g.
        ``{"hour": 24, "month": 12}``. Periods must be ``>= 1``. Required.

    Notes
    -----
    Each row is encoded on its own, so unlike the other time-series
    transformers the output is row-wise. Missing values stay missing;
    non-finite values give ``NaN``. scikit-learn and pandas have no
    equivalent; the values match ``numpy.sin(2 * numpy.pi * x / period)``.
    NumPy input has columns ``x0, x1, ...``, so ``periods`` must use those
    names for it.
    """

    _native_name = "CyclicalEncoder"

    def __init__(self, *, periods: Mapping[str, int]) -> None:
        self.periods = periods

    def _native_params(self) -> dict[str, Any]:
        if not isinstance(self.periods, Mapping):
            raise InvalidParameterError(
                f"CyclicalEncoder: periods must be a mapping of column name to period, "
                f"got {type(self.periods).__name__}"
            )
        return {"periods": [(str(c), p) for c, p in self.periods.items()]}
