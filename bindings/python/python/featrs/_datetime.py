"""Datetime features: DatetimeFeatures, TimeSince, HolidayEncoder.

These read ``Date`` and ``Datetime`` columns, so they need a Polars or pandas
DataFrame; NumPy float arrays carry no dates.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ._base import FeatrsTransformer
from .exceptions import InvalidParameterError

__all__ = ["DatetimeFeatures", "HolidayEncoder", "TimeSince"]

Component = Literal[
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "second",
    "weekday",
    "day_of_year",
    "week_of_year",
    "quarter",
    "is_weekend",
]

_EPOCH = dt.datetime(1970, 1, 1)


def _columns(columns: Sequence[str] | None) -> list[str] | None:
    if columns is None:
        return None
    if isinstance(columns, str):
        return [columns]
    return [str(c) for c in columns]


class DatetimeFeatures(FeatrsTransformer):
    """Append calendar components of ``Date``/``Datetime`` columns.

    For every column and component a column ``{column}_{component}`` is
    appended (e.g. ``order_date_month``). The input columns are kept.

    Parameters
    ----------
    columns : sequence of str or None, default=None
        ``Date``/``Datetime`` columns to read. ``None`` uses every ``Date``
        and ``Datetime`` column seen in ``fit``.
    components : sequence of str, default=("year", "month", "day")
        Components to extract, in output order: ``"year"``, ``"month"``,
        ``"day"``, ``"hour"``, ``"minute"``, ``"second"``, ``"weekday"``
        (0 = Monday), ``"day_of_year"``, ``"week_of_year"`` (ISO week),
        ``"quarter"``, ``"is_weekend"`` (``1.0`` on Saturday and Sunday).

    Notes
    -----
    The values equal pandas' ``Series.dt`` accessors: ``year``, ``month``,
    ``day``, ``hour``, ``minute``, ``second``, ``weekday`` (``dayofweek``),
    ``dayofyear``, ``isocalendar().week`` and ``quarter``. Components are
    ``Int32`` except ``is_weekend``, which is ``Float64``. On a ``Date``
    column ``hour``/``minute``/``second`` are ``0``. Missing dates give
    missing components. A generated name that collides with an input column
    fails ``fit`` with :class:`~featrs.exceptions.InvalidInputError`.
    """

    _native_name = "DatetimeFeatures"
    _array_dtype = "infer"

    def __init__(
        self,
        *,
        columns: Sequence[str] | None = None,
        components: Sequence[Component] = ("year", "month", "day"),
    ) -> None:
        self.columns = columns
        self.components = components

    def _native_params(self) -> dict[str, Any]:
        components = (
            [self.components] if isinstance(self.components, str) else list(self.components)
        )
        return {"columns": _columns(self.columns), "components": components}


def _epoch_microseconds(value: object) -> int:
    """A reference instant as microseconds since 1970-01-01 (naive = UTC)."""
    # NaT (NumPy's or pandas') is the only value that differs from itself. It
    # would otherwise become i64::MIN or NaN (issue #661).
    if isinstance(value, (np.datetime64, dt.date)) and value != value:
        raise InvalidParameterError(f"reference must not be NaT, got {value!r}")
    if isinstance(value, np.datetime64):
        return int(value.astype("datetime64[us]").astype(np.int64))
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(dt.UTC).replace(tzinfo=None)
        return (value - _EPOCH) // dt.timedelta(microseconds=1)
    if isinstance(value, dt.date):
        return (dt.datetime(value.year, value.month, value.day) - _EPOCH) // dt.timedelta(
            microseconds=1
        )
    raise InvalidParameterError(
        f"reference must be 'min', 'max', a datetime.datetime, a datetime.date "
        f"or a numpy.datetime64, got {value!r}"
    )


class TimeSince(FeatrsTransformer):
    """Append the signed time elapsed since a reference instant.

    For every ``Date``/``Datetime`` column a ``Float64`` column
    ``{column}_since_{unit}`` is appended holding ``(value - reference)`` in
    ``unit``.

    Parameters
    ----------
    columns : sequence of str or None, default=None
        ``Date``/``Datetime`` columns to read. ``None`` uses every ``Date``
        and ``Datetime`` column seen in ``fit``.
    unit : {"seconds", "minutes", "hours", "days", "weeks"}, default="days"
        Unit of the output.
    reference : "min", "max", datetime.datetime, datetime.date or numpy.datetime64, default="min"
        ``"min"``/``"max"`` learn each column's earliest/latest value in
        ``fit``. A fixed instant applies to every column; a naive datetime is
        read as UTC, an aware one is converted to UTC.

    Notes
    -----
    Values before the reference are negative. Time zones of the data are
    ignored: the elapsed time is computed from the stored UTC instants.
    ``Date`` columns have whole-day resolution (a fixed reference is floored
    to its day). Missing values stay missing. A ``"min"``/``"max"``
    reference on an all-missing column fails ``fit``. pandas equivalent:
    ``(s - reference) / pd.Timedelta(1, unit)``.
    """

    _native_name = "TimeSince"
    _array_dtype = "infer"

    def __init__(
        self,
        *,
        columns: Sequence[str] | None = None,
        unit: Literal["seconds", "minutes", "hours", "days", "weeks"] = "days",
        reference: Literal["min", "max"] | dt.date | np.datetime64 = "min",
    ) -> None:
        self.columns = columns
        self.unit = unit
        self.reference = reference

    def _native_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"columns": _columns(self.columns), "unit": self.unit}
        if isinstance(self.reference, str):
            params["reference"] = self.reference
        else:
            params["reference"] = "fixed"
            params["fixed_reference_us"] = _epoch_microseconds(self.reference)
        return params


class HolidayEncoder(FeatrsTransformer):
    """Flag dates that are statutory holidays of a country.

    For every ``Date``/``Datetime`` column a ``Float64`` column
    ``{column}_is_holiday`` is appended: ``1.0`` on a holiday, ``0.0``
    otherwise.

    Parameters
    ----------
    columns : sequence of str or None, default=None
        ``Date``/``Datetime`` columns to read. ``None`` uses every ``Date``
        and ``Datetime`` column seen in ``fit``.
    country : {"US", "GB", "DE", "FR", "JP", "IN"}, default="US"
        ISO 3166-1 alpha-2 code of the calendar: US federal holidays,
        England and Wales bank holidays, German nationwide holidays, French
        national holidays, Japanese national holidays, Indian
        central-government gazetted holidays.

    Notes
    -----
    Calendars are computed from fixed-date, n-th-weekday and Easter-based
    rules, valid for any year. Holidays without such a rule (lunar festivals,
    Japan's equinox days), observed/substitute days, regional holidays and
    one-off government moves are not included. A timezone-aware ``Datetime``
    uses its local calendar date. Missing dates give missing flags.
    """

    _native_name = "HolidayEncoder"
    _array_dtype = "infer"

    def __init__(
        self,
        *,
        columns: Sequence[str] | None = None,
        country: Literal["US", "GB", "DE", "FR", "JP", "IN"] = "US",
    ) -> None:
        self.columns = columns
        self.country = country

    def _native_params(self) -> dict[str, Any]:
        return {"columns": _columns(self.columns), "country": self.country}
