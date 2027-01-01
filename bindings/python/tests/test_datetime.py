"""Datetime transformers: parity with pandas, edge cases, properties."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.pipeline import make_pipeline

import featrs
from featrs.exceptions import InvalidInputError, InvalidParameterError

ALL_COMPONENTS = (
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
)


def _pandas_component(s: pd.Series, component: str) -> np.ndarray:
    acc = s.dt
    values = {
        "year": acc.year,
        "month": acc.month,
        "day": acc.day,
        "hour": acc.hour,
        "minute": acc.minute,
        "second": acc.second,
        "weekday": acc.day_of_week,
        "day_of_year": acc.day_of_year,
        "week_of_year": acc.isocalendar().week,
        "quarter": acc.quarter,
        "is_weekend": (acc.day_of_week >= 5).astype(float),
    }[component]
    return np.asarray(values, dtype=np.float64)


@pytest.fixture
def timestamps(rng: np.random.Generator) -> pl.Series:
    # Random instants across ~30 years, microsecond precision.
    start = dt.datetime(1995, 1, 1)
    seconds = rng.integers(0, 30 * 365 * 86_400, 400)
    micros = rng.integers(0, 1_000_000, 400)
    values = [
        start + dt.timedelta(seconds=int(s), microseconds=int(u))
        for s, u in zip(seconds, micros, strict=True)
    ]
    return pl.Series("ts", values, dtype=pl.Datetime("us"))


# ---------------------------------------------------------------------------
# DatetimeFeatures
# ---------------------------------------------------------------------------


def test_datetime_features_match_pandas_dt(timestamps: pl.Series) -> None:
    df = timestamps.to_frame()
    out = featrs.DatetimeFeatures(components=ALL_COMPONENTS).fit_transform(df)
    assert out.columns == ["ts", *[f"ts_{c}" for c in ALL_COMPONENTS]]
    s = timestamps.to_pandas()
    for c in ALL_COMPONENTS:
        np.testing.assert_array_equal(out[f"ts_{c}"].to_numpy(), _pandas_component(s, c), c)
    assert out["ts_month"].dtype == pl.Int32
    assert out["ts_is_weekend"].dtype == pl.Float64


def test_datetime_features_on_date_columns(timestamps: pl.Series) -> None:
    dates = timestamps.dt.date().alias("d")
    out = featrs.DatetimeFeatures(components=ALL_COMPONENTS).fit_transform(dates.to_frame())
    s = pd.Series(pd.to_datetime(dates.to_pandas()))
    for c in ALL_COMPONENTS:
        np.testing.assert_array_equal(out[f"d_{c}"].to_numpy(), _pandas_component(s, c), c)
    assert out["d_hour"].unique().to_list() == [0]


def test_datetime_features_defaults_nulls_and_discovery() -> None:
    df = pl.DataFrame(
        {
            "d": [dt.date(2024, 2, 29), None],
            "x": [1.0, 2.0],
            "t": [dt.datetime(2023, 12, 31, 23, 59, 58), dt.datetime(2024, 1, 6)],
        }
    )
    out = featrs.DatetimeFeatures().fit_transform(df)
    assert out.columns == [
        "d",
        "x",
        "t",
        "d_year",
        "d_month",
        "d_day",
        "t_year",
        "t_month",
        "t_day",
    ]
    assert out.row(0)[3:] == (2024, 2, 29, 2023, 12, 31)
    assert out.row(1)[3:6] == (None, None, None)
    est = featrs.DatetimeFeatures(columns=["t"], components=["weekday", "is_weekend"])
    out = est.fit_transform(df)
    # 2023-12-31 is a Sunday, 2024-01-06 a Saturday.
    assert out["t_weekday"].to_list() == [6, 5]
    assert out["t_is_weekend"].to_list() == [1.0, 1.0]


def test_datetime_features_timezone_aware() -> None:
    df = pl.DataFrame({"t": [dt.datetime(2024, 1, 1, 12)]}).with_columns(
        pl.col("t").dt.replace_time_zone("UTC")
    )
    out = featrs.DatetimeFeatures(components=("hour",)).fit_transform(df)
    assert out["t_hour"].to_list() == [12]


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"components": ("year", "fortnight")}, "components must be one of"),
        ({"components": ()}, "at least one component"),
        ({"columns": []}, "columns must not be empty"),
    ],
)
def test_datetime_features_invalid_params(params, match) -> None:
    with pytest.raises(InvalidParameterError, match=match):
        featrs.DatetimeFeatures(**params).fit(pl.DataFrame({"d": [dt.date(2024, 1, 1)]}))


@pytest.mark.parametrize(
    "est", [featrs.DatetimeFeatures(), featrs.TimeSince(), featrs.HolidayEncoder()], ids=repr
)
def test_datetime_transformers_need_date_columns(est) -> None:
    with pytest.raises(InvalidInputError, match="no Date or Datetime columns"):
        est.fit(pl.DataFrame({"x": [1.0, 2.0]}))
    with pytest.raises(InvalidInputError, match="no Date or Datetime columns"):
        est.fit(np.ones((2, 2)))
    with pytest.raises(InvalidInputError, match="expected Date or Datetime"):
        est.set_params(columns=["x"]).fit(pl.DataFrame({"x": [1.0]}))
    est.set_params(columns=None)
    with pytest.raises(InvalidInputError, match="0 sample"):
        est.fit(pl.DataFrame({"d": []}, schema={"d": pl.Date}))
    est.fit(pl.DataFrame({"d": [dt.date(2024, 1, 1)]}))
    with pytest.raises(InvalidInputError, match="not found"):
        est.transform(pl.DataFrame({"e": [dt.date(2024, 1, 1)]}))


def test_datetime_features_name_collision() -> None:
    df = pl.DataFrame({"d": [dt.date(2024, 1, 1)], "d_year": [1]})
    with pytest.raises(InvalidInputError, match="d_year"):
        featrs.DatetimeFeatures().fit(df)


def test_datetime_features_pandas_input(timestamps: pl.Series) -> None:
    pdf = timestamps.to_frame().to_pandas()
    out = featrs.DatetimeFeatures(components=("quarter",)).fit_transform(pdf)
    assert isinstance(out, pd.DataFrame)
    np.testing.assert_array_equal(out["ts_quarter"], pdf["ts"].dt.quarter)


def test_datetime_features_can_impute_missing_pandas_date_parts() -> None:
    pdf = pd.DataFrame({"ts": pd.to_datetime(["2023-01-01", None, "2025-01-01"])})
    pipe = make_pipeline(featrs.DatetimeFeatures(components=("year",)), featrs.SimpleImputer())
    out = pipe.fit_transform(pdf)
    np.testing.assert_array_equal(out["ts_year"], [2023.0, 2024.0, 2025.0])
    assert out["ts_year"].dtype == np.float64


# ---------------------------------------------------------------------------
# TimeSince
# ---------------------------------------------------------------------------

_UNITS = {"seconds": "s", "minutes": "min", "hours": "h", "days": "D", "weeks": "W"}


@pytest.mark.parametrize("unit", list(_UNITS))
@pytest.mark.parametrize("reference", ["min", "max", dt.datetime(2010, 6, 15, 12, 30)])
def test_time_since_matches_pandas(unit, reference, timestamps: pl.Series) -> None:
    out = featrs.TimeSince(unit=unit, reference=reference).fit_transform(timestamps.to_frame())
    s = timestamps.to_pandas()
    ref = (
        {"min": s.min(), "max": s.max()}.get(reference, reference)
        if isinstance(reference, str)
        else reference
    )
    expected = (s - pd.Timestamp(ref)) / pd.Timedelta(1, _UNITS[unit])
    assert out.columns == ["ts", f"ts_since_{unit}"]
    np.testing.assert_allclose(out[f"ts_since_{unit}"], expected, rtol=1e-12)


def test_time_since_reference_learned_at_fit(timestamps: pl.Series) -> None:
    df = timestamps.to_frame()
    est = featrs.TimeSince().fit(df)
    later = df.with_columns(pl.col("ts") + pl.duration(days=10))
    out = est.transform(later)["ts_since_days"]
    s = timestamps.to_pandas()
    np.testing.assert_allclose(out, (s + pd.Timedelta(days=10) - s.min()) / pd.Timedelta(days=1))


@pytest.mark.parametrize(
    "reference",
    [
        dt.date(2024, 1, 2),
        dt.datetime(2024, 1, 2),
        dt.datetime(2024, 1, 1, 19, tzinfo=dt.timezone(dt.timedelta(hours=-5))),
        np.datetime64("2024-01-02T00:00:00"),
        pd.Timestamp("2024-01-02"),
    ],
    ids=repr,
)
def test_time_since_fixed_reference_types(reference) -> None:
    df = pl.DataFrame({"d": [dt.date(2024, 1, 1), None, dt.date(2024, 1, 9)]})
    out = featrs.TimeSince(reference=reference).fit_transform(df)["d_since_days"]
    assert out.to_list() == [-1.0, None, 7.0]


def test_time_since_date_columns_have_day_resolution() -> None:
    df = pl.DataFrame({"d": [dt.date(2024, 1, 1), dt.date(2024, 1, 4)]})
    out = featrs.TimeSince(unit="hours").fit_transform(df)["d_since_hours"]
    assert out.to_list() == [0.0, 72.0]


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("tz", [None, "UTC", "America/New_York"])
def test_datetime_features_pandas_nat(unit: str, tz: str | None) -> None:
    # pandas stores the smallest int64 for NaT, which is no valid date (#785).
    times = pd.Series(pd.to_datetime(["2024-01-01 12:00", None])).dt.as_unit(unit)
    x = pd.DataFrame({"t": times.dt.tz_localize(tz)})
    components = ["year", "hour", "week_of_year"]
    out = featrs.DatetimeFeatures(components=components).fit_transform(x)
    assert out[["t_year", "t_hour", "t_week_of_year"]].iloc[0].tolist() == [2024, 12, 1]
    assert out[["t_year", "t_hour", "t_week_of_year"]].iloc[1].isna().all()


def test_time_since_timezone_aware() -> None:
    df = pl.DataFrame({"t": [dt.datetime(2024, 1, 1, 12)]}).with_columns(
        pl.col("t").dt.replace_time_zone("UTC")
    )
    ref = dt.datetime(2024, 1, 1, 7, tzinfo=dt.timezone(dt.timedelta(hours=-5)))  # 12:00 UTC
    out = featrs.TimeSince(unit="hours", reference=ref).fit_transform(df)
    assert out["t_since_hours"].to_list() == [0.0]


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"unit": "years"}, "unit must be one of"),
        ({"reference": "median"}, "reference must be"),
        ({"reference": 1_700_000_000}, "reference must be"),
        ({"reference": np.datetime64("NaT")}, "must not be NaT"),
        ({"reference": np.datetime64("NaT", "us")}, "must not be NaT"),
        ({"reference": pd.NaT}, "must not be NaT"),
        ({"columns": []}, "columns must not be empty"),
    ],
)
def test_time_since_invalid_params(params, match) -> None:
    with pytest.raises(InvalidParameterError, match=match):
        featrs.TimeSince(**params).fit(pl.DataFrame({"d": [dt.date(2024, 1, 1)]}))


def test_time_since_all_null_column() -> None:
    df = pl.DataFrame({"d": [None, None]}, schema={"d": pl.Date})
    with pytest.raises(InvalidInputError, match="all-null"):
        featrs.TimeSince().fit(df)
    out = featrs.TimeSince(reference=dt.date(2024, 1, 1)).fit_transform(df)
    assert out["d_since_days"].null_count() == 2


# ---------------------------------------------------------------------------
# HolidayEncoder
# ---------------------------------------------------------------------------

HOLIDAYS = {
    "US": [dt.date(2024, 7, 4), dt.date(2024, 11, 28), dt.date(2024, 1, 15), dt.date(2021, 6, 19)],
    "GB": [dt.date(2024, 4, 1), dt.date(2024, 8, 26), dt.date(2024, 12, 26)],
    "DE": [dt.date(2024, 10, 3), dt.date(2024, 5, 9), dt.date(2024, 5, 20)],
    "FR": [dt.date(2024, 7, 14), dt.date(2024, 5, 8), dt.date(2024, 4, 1)],
    "JP": [dt.date(2024, 1, 8), dt.date(2024, 2, 23), dt.date(2024, 5, 3)],
    "IN": [dt.date(2024, 1, 26), dt.date(2024, 8, 15), dt.date(2024, 10, 2)],
}
NOT_HOLIDAYS = {
    "US": [dt.date(2024, 7, 5), dt.date(2020, 6, 19)],  # Juneteenth since 2021
    "GB": [dt.date(2024, 7, 4)],
    "DE": [dt.date(2024, 10, 31)],  # Reformation Day is regional only
    "FR": [dt.date(2024, 3, 29)],  # Good Friday is not a French holiday
    "JP": [dt.date(2024, 7, 4)],
    "IN": [dt.date(2024, 7, 4)],
}


@pytest.mark.parametrize("country", list(HOLIDAYS))
def test_holiday_encoder_known_dates(country) -> None:
    dates = HOLIDAYS[country] + NOT_HOLIDAYS[country]
    out = featrs.HolidayEncoder(country=country).fit_transform(pl.DataFrame({"d": dates}))
    flags = out["d_is_holiday"].to_list()
    assert flags == [1.0] * len(HOLIDAYS[country]) + [0.0] * len(NOT_HOLIDAYS[country])


def test_holiday_encoder_datetime_nulls_and_unfitted_years() -> None:
    df = pl.DataFrame({"t": [dt.datetime(2024, 12, 25, 18), None]})
    est = featrs.HolidayEncoder().fit(df)
    assert est.transform(df)["t_is_holiday"].to_list() == [1.0, None]
    # Years outside the fitted span are computed from the rules.
    later = pl.DataFrame({"t": [dt.datetime(2031, 7, 4), dt.datetime(1999, 7, 5)]})
    assert est.transform(later)["t_is_holiday"].to_list() == [1.0, 0.0]


@pytest.mark.parametrize("country", ["us", "UK", "XX"])
def test_holiday_encoder_invalid_country(country) -> None:
    with pytest.raises(InvalidParameterError, match="country must be one of"):
        featrs.HolidayEncoder(country=country).fit(pl.DataFrame({"d": [dt.date(2024, 1, 1)]}))


def test_refit_with_new_params() -> None:
    df = pl.DataFrame({"d": [dt.date(2024, 7, 14)]})
    est = featrs.HolidayEncoder().fit(df)
    assert est.transform(df)["d_is_holiday"].to_list() == [0.0]
    est.set_params(country="FR").fit(df)
    assert est.transform(df)["d_is_holiday"].to_list() == [1.0]


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


@settings(max_examples=80, deadline=None)
@given(
    st.lists(
        st.datetimes(min_value=dt.datetime(1900, 1, 1), max_value=dt.datetime(2200, 12, 31)),
        min_size=1,
        max_size=20,
    )
)
def test_property_components_match_python_datetime(values: list[dt.datetime]) -> None:
    df = pl.DataFrame({"t": pl.Series(values, dtype=pl.Datetime("us"))})
    out = featrs.DatetimeFeatures(components=ALL_COMPONENTS).fit_transform(df)
    for i, v in enumerate(values):
        expected = (
            v.year,
            v.month,
            v.day,
            v.hour,
            v.minute,
            v.second,
            v.weekday(),
            v.timetuple().tm_yday,
            v.isocalendar().week,
            (v.month - 1) // 3 + 1,
            1.0 if v.weekday() >= 5 else 0.0,
        )
        assert out.row(i)[1:] == expected


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.dates(min_value=dt.date(1950, 1, 1), max_value=dt.date(2100, 1, 1)), min_size=1),
    st.dates(min_value=dt.date(1950, 1, 1), max_value=dt.date(2100, 1, 1)),
)
def test_property_time_since_fixed_date(values: list[dt.date], ref: dt.date) -> None:
    out = featrs.TimeSince(reference=ref).fit_transform(pl.DataFrame({"d": values}))
    assert out["d_since_days"].to_list() == [float((v - ref).days) for v in values]
