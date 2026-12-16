from __future__ import annotations

import datetime as dt

import polars as pl

import featrs

from cases import Case

# Datetime (not Date) columns in microseconds: pandas has no date dtype, so a
# Date column comes back from pandas as a Datetime and the pandas round-trip
# contract test would compare different dtypes. Date input is tested in
# test_datetime.py.
_X = pl.DataFrame(
    {
        "ordered_at": pl.datetime_range(
            dt.datetime(2023, 12, 20, 8), dt.datetime(2024, 1, 8, 8), "13h", eager=True
        ),
        "amount": [float(i % 7) for i in range(36)],
    }
).with_columns(
    shipped_at=pl.col("ordered_at") + pl.duration(days=2, hours=3),
)

_DATES = (
    "needs Date/Datetime columns; sklearn's checks only generate numeric arrays, "
    "which carry no dates"
)

CASES = [
    Case(
        "DatetimeFeatures",
        featrs.DatetimeFeatures,
        _X,
        numpy_ok=False,
        skip_check_estimator=_DATES,
    ),
    Case(
        "DatetimeFeatures-all-components",
        lambda: featrs.DatetimeFeatures(
            columns=["ordered_at"],
            components=(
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
            ),
        ),
        _X,
        numpy_ok=False,
        skip_check_estimator=_DATES,
    ),
    Case("TimeSince", featrs.TimeSince, _X, numpy_ok=False, skip_check_estimator=_DATES),
    Case(
        "TimeSince-fixed",
        lambda: featrs.TimeSince(
            columns=["shipped_at"], unit="hours", reference=dt.datetime(2024, 1, 1)
        ),
        _X,
        numpy_ok=False,
        skip_check_estimator=_DATES,
    ),
    Case("HolidayEncoder", featrs.HolidayEncoder, _X, numpy_ok=False, skip_check_estimator=_DATES),
    Case(
        "HolidayEncoder-GB",
        lambda: featrs.HolidayEncoder(columns=["shipped_at"], country="GB"),
        _X,
        numpy_ok=False,
        skip_check_estimator=_DATES,
    ),
]
