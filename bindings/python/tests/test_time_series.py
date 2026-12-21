"""Time-series transformers: parity with pandas, edge cases, properties."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import featrs
from featrs.exceptions import InvalidInputError, InvalidParameterError

from conftest import assert_frame_close


@pytest.fixture
def series(rng: np.random.Generator) -> np.ndarray:
    return 50 + np.cumsum(rng.normal(0, 1, 120))


def _out(est, x: np.ndarray, **extra: np.ndarray) -> np.ndarray:
    """The single generated column for input column ``v``."""
    df = pl.DataFrame({"v": x, **extra})
    out = est.fit_transform(df)
    return out[:, df.width].to_numpy()


def test_time_series_transformers_are_not_row_independent() -> None:
    for cls in (
        featrs.Lagger,
        featrs.RollingAggregator,
        featrs.ExpandingAggregator,
        featrs.ExponentiallyWeightedMovingAverage,
        featrs.Difference,
    ):
        assert cls._row_independent is False
    assert featrs.CyclicalEncoder._row_independent is True


# ---------------------------------------------------------------------------
# Lagger
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("periods", [1, 3, (1, 7, 2)])
def test_lagger_matches_pandas_shift(periods, series) -> None:
    s = pd.Series(series)
    est = featrs.Lagger(columns=["v"], periods=periods)
    out = est.fit_transform(pl.DataFrame({"v": series}))
    lags = [periods] if isinstance(periods, int) else list(periods)
    assert out.columns == ["v", *[f"v_lag_{p}" for p in lags]]
    for p in lags:
        np.testing.assert_array_equal(out[f"v_lag_{p}"].to_numpy(), s.shift(p).to_numpy())


def test_lagger_any_dtype_and_default_all_columns() -> None:
    df = pl.DataFrame({"s": ["a", "b", "c"], "n": [1, 2, 3]})
    out = featrs.Lagger().fit_transform(df)
    assert out.columns == ["s", "n", "s_lag_1", "n_lag_1"]
    assert out["s_lag_1"].to_list() == [None, "a", "b"]
    assert out["n_lag_1"].dtype == pl.Int64


def test_lagger_numpy_input() -> None:
    X = np.arange(8.0).reshape(4, 2)
    out = featrs.Lagger(periods=(1, 2)).fit_transform(X)
    np.testing.assert_array_equal(out[:, 2], [np.nan, 0, 2, 4])
    np.testing.assert_array_equal(out[:, 3], [np.nan, np.nan, 0, 2])


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"periods": 0}, "period must be >= 1, got 0"),
        ({"periods": -2}, "period must be >= 1, got -2"),
        ({"periods": (1, 7, -1)}, "period must be >= 1, got -1"),
        ({"periods": (1, 0)}, "period must be >= 1, got 0"),
        ({"periods": (1, 1)}, "unique"),
        ({"periods": ()}, "at least one lag"),
        ({"columns": []}, "at least one column"),
        ({"periods": "1"}, "Lagger: .*str"),
    ],
)
def test_lagger_invalid_params(params, match) -> None:
    with pytest.raises(InvalidParameterError, match=match):
        featrs.Lagger(**params).fit(pl.DataFrame({"v": [1.0, 2.0]}))


# ---------------------------------------------------------------------------
# RollingAggregator / ExpandingAggregator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("function", ["mean", "sum", "min", "max", "std"])
@pytest.mark.parametrize("window", [2, 5, 30])
def test_rolling_matches_pandas(function, window, series) -> None:
    ours = _out(featrs.RollingAggregator(window=window, function=function), series)
    roll = pd.Series(series).rolling(window)
    # Documented: featrs' std is the population standard deviation.
    theirs = roll.std(ddof=0) if function == "std" else getattr(roll, function)()
    np.testing.assert_allclose(ours, theirs.to_numpy(), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("function", ["mean", "sum", "min", "max", "std"])
def test_rolling_missing_values_match_pandas(function, series, rng) -> None:
    x = series.copy()
    x[rng.random(x.size) < 0.1] = np.nan
    # NumPy NaN is missing; a window holding one is missing, as with pandas'
    # default min_periods=window.
    out = featrs.RollingAggregator(window=4, function=function).fit_transform(x[:, None])[:, 1]
    roll = pd.Series(x).rolling(4)
    theirs = roll.std(ddof=0) if function == "std" else getattr(roll, function)()
    np.testing.assert_allclose(out, theirs.to_numpy(), rtol=1e-9, atol=1e-9)


def test_rolling_work_shared_across_columns() -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
    est = featrs.RollingAggregator(window=2, max_rolling_work=8)
    assert est.fit_transform(df).shape == (3, 4)
    est.set_params(max_rolling_work=7).fit(df)
    with pytest.raises(InvalidInputError, match="max_rolling_work budget of 7"):
        est.transform(df)


@pytest.mark.parametrize("function", ["min", "max"])
def test_rolling_extreme_fold_budget(function) -> None:
    est = featrs.RollingAggregator(window=2, function=function, max_rolling_work=3)
    assert est.fit_transform(pl.DataFrame({"x": [1.0, 2.0, 3.0]})).shape == (3, 2)
    with pytest.raises(InvalidInputError, match="max_rolling_work"):
        est.transform(pl.DataFrame({"x": [np.nan, np.nan, np.nan]}))


def test_legacy_rolling_params() -> None:
    cls = featrs.RollingAggregator
    state = cls(window=2).__getstate__()
    del state["max_rolling_work"]
    restored = cls.__new__(cls)
    restored.__setstate__(state)
    assert restored.get_params()["max_rolling_work"] is None
    assert restored.fit_transform(pl.DataFrame({"x": [1.0, 2.0]})).shape == (2, 2)


def test_rolling_polars_nan_is_a_value() -> None:
    x = [1.0, np.nan, 3.0, 4.0]
    assert _out(featrs.RollingAggregator(window=2, function="max"), np.array(x)).tolist()[1:] == [
        1.0,
        3.0,
        4.0,
    ]
    assert np.isnan(_out(featrs.RollingAggregator(window=2), np.array(x))[1])


@pytest.mark.parametrize("function", ["mean", "sum", "min", "max", "std"])
@pytest.mark.parametrize("min_periods", [1, 4])
def test_expanding_matches_pandas(function, min_periods, series) -> None:
    est = featrs.ExpandingAggregator(function=function, min_periods=min_periods)
    ours = _out(est, series)
    exp = pd.Series(series).expanding(min_periods=min_periods)
    theirs = exp.std(ddof=0) if function == "std" else getattr(exp, function)()
    np.testing.assert_allclose(ours, theirs.to_numpy(), rtol=1e-9, atol=1e-9)


def test_expanding_missing_row_is_missing() -> None:
    # Documented difference: pandas outputs the statistic of earlier rows.
    x = np.array([1.0, 3.0, np.nan, 5.0])
    ours = featrs.ExpandingAggregator().fit_transform(x[:, None])[:, 1]
    np.testing.assert_array_equal(ours, [1.0, 2.0, np.nan, 3.0])
    np.testing.assert_array_equal(pd.Series(x).expanding().mean(), [1.0, 2.0, 2.0, 3.0])


def test_aggregators_require_float_columns() -> None:
    df = pl.DataFrame({"v": [1.0, 2.0, 3.0], "n": [1, 2, 3]})
    for est in (
        featrs.RollingAggregator(window=2),
        featrs.ExpandingAggregator(),
        featrs.ExponentiallyWeightedMovingAverage(alpha=0.5),
        featrs.Difference(),
    ):
        with pytest.raises(InvalidInputError, match="expected Float64"):
            est.fit(df)  # columns=None means every column, including "n"
        est.set_params(columns=["v"]).fit(df)
        with pytest.raises(InvalidInputError, match="'missing'"):
            est.set_params(columns=["missing"]).fit(df)


@pytest.mark.parametrize(
    ("est", "match"),
    [
        (featrs.RollingAggregator(window=1), "window must be >= 2"),
        (featrs.RollingAggregator(window=-3), "negative"),
        (featrs.RollingAggregator(window=2, max_rolling_work=0), "max_rolling_work must be >= 1"),
        (featrs.RollingAggregator(window=2, max_rolling_work=-1), "negative"),
        (featrs.RollingAggregator(window=3, function="median"), "function must be one of"),  # type: ignore[arg-type]
        (featrs.ExpandingAggregator(min_periods=0), "min_periods must be >= 1"),
        (featrs.ExpandingAggregator(function="var"), "function must be one of"),  # type: ignore[arg-type]
    ],
    ids=repr,
)
def test_aggregator_invalid_params(est, match) -> None:
    with pytest.raises(InvalidParameterError, match=match):
        est.fit(pl.DataFrame({"v": [1.0, 2.0, 3.0]}))


# ---------------------------------------------------------------------------
# ExponentiallyWeightedMovingAverage
# ---------------------------------------------------------------------------

_SMOOTHING = [{"alpha": 0.3}, {"alpha": 1.0}, {"span": 10}, {"com": 2.5}, {"halflife": 4}]


@pytest.mark.parametrize("smoothing", _SMOOTHING, ids=str)
@pytest.mark.parametrize("adjust", [True, False])
@pytest.mark.parametrize("min_periods", [0, 5])
def test_ewm_mean_matches_pandas(smoothing, adjust, min_periods, series) -> None:
    est = featrs.ExponentiallyWeightedMovingAverage(
        **smoothing, adjust=adjust, min_periods=min_periods
    )
    theirs = pd.Series(series).ewm(**smoothing, adjust=adjust, min_periods=min_periods).mean()
    np.testing.assert_allclose(_out(est, series), theirs.to_numpy(), rtol=1e-9)


@pytest.mark.parametrize("statistic", ["var", "std"])
@pytest.mark.parametrize("adjust", [True, False])
def test_ewm_var_std_match_pandas_biased_unadjusted(statistic, adjust, series) -> None:
    est = featrs.ExponentiallyWeightedMovingAverage(span=8, statistic=statistic, adjust=adjust)
    ours = _out(est, series)
    # Documented: biased estimator on the recursive mean, whatever adjust is.
    theirs = getattr(pd.Series(series).ewm(span=8, adjust=False), statistic)(bias=True)
    assert np.isnan(ours[0])  # needs two values; pandas reports 0.0
    np.testing.assert_allclose(ours[1:], theirs.to_numpy()[1:], rtol=1e-9, atol=1e-12)


def test_ewm_missing_values() -> None:
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    pandas_skip = pd.Series(x).ewm(alpha=0.5, ignore_na=True).mean().to_numpy()
    skip = featrs.ExponentiallyWeightedMovingAverage(alpha=0.5, ignore_na=True)
    out = skip.fit_transform(x[:, None])[:, 1]
    assert np.isnan(out[2])
    np.testing.assert_allclose(np.delete(out, 2), np.delete(pandas_skip, 2), rtol=1e-12)
    propagate = featrs.ExponentiallyWeightedMovingAverage(alpha=0.5)
    out = propagate.fit_transform(x[:, None])[:, 1]
    assert np.isnan(out[2:]).all()
    assert not np.isnan(out[:2]).any()


def test_ewm_output_name_uses_resolved_alpha() -> None:
    est = featrs.ExponentiallyWeightedMovingAverage(span=3, statistic="std").fit(
        pl.DataFrame({"v": [1.0, 2.0]})
    )
    assert list(est.get_feature_names_out()) == ["v", "v_ewm_std_0.5"]


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({}, "exactly one of com, span, halflife or alpha"),
        ({"alpha": 0.5, "span": 3}, "exactly one"),
        ({"alpha": 0.0}, "alpha must be in"),
        ({"alpha": 1.5}, "alpha must be in"),
        ({"span": 0.5}, "span must be >= 1"),
        ({"com": -1}, "com must be >= 0"),
        ({"halflife": 0}, "halflife must be > 0"),
        ({"alpha": float("nan")}, "alpha must be in"),
        ({"span": float("inf")}, "span must be finite"),
        ({"alpha": 0.5, "statistic": "median"}, "statistic must be one of"),
        ({"alpha": 0.5, "min_periods": -1}, "negative"),
    ],
)
def test_ewm_invalid_params(params, match) -> None:
    est = featrs.ExponentiallyWeightedMovingAverage(**params)
    with pytest.raises(InvalidParameterError, match=match):
        est.fit(pl.DataFrame({"v": [1.0, 2.0]}))


# ---------------------------------------------------------------------------
# Difference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("periods", [-1, 0])
@pytest.mark.parametrize("pct_change", [False, True])
def test_difference_rejects_non_positive_periods(periods, pct_change) -> None:
    est = featrs.Difference(periods=periods, pct_change=pct_change)
    with pytest.raises(InvalidParameterError, match=f"period must be >= 1, got {periods}"):
        est.fit_transform(pl.DataFrame({"v": [1.0, 2.0]}))


@pytest.mark.parametrize("periods", [1, 3])
@pytest.mark.parametrize("pct_change", [False, True])
def test_difference_matches_pandas(periods, pct_change, series) -> None:
    est = featrs.Difference(periods=periods, pct_change=pct_change)
    out = est.fit_transform(pl.DataFrame({"v": series}))
    s = pd.Series(series)
    theirs = s.pct_change(periods, fill_method=None) if pct_change else s.diff(periods)
    name = f"v_{'pct' if pct_change else 'diff'}_{periods}"
    assert out.columns == ["v", name]
    np.testing.assert_allclose(out[name].to_numpy(), theirs.to_numpy(), rtol=1e-9, atol=1e-12)


def test_pct_change_from_zero_is_missing() -> None:
    out = _out(featrs.Difference(pct_change=True), np.array([0.0, 2.0, 0.0, 0.0]))
    np.testing.assert_array_equal(out, [np.nan, np.nan, -1.0, np.nan])
    theirs = pd.Series([0.0, 2.0, 0.0, 0.0]).pct_change(fill_method=None)
    assert theirs.iloc[1] == np.inf  # documented difference


# ---------------------------------------------------------------------------
# CyclicalEncoder
# ---------------------------------------------------------------------------


def test_cyclical_encoder_values() -> None:
    hours = np.arange(48.0)
    df = pl.DataFrame({"hour": hours % 24, "month": hours % 12 + 1})
    out = featrs.CyclicalEncoder(periods={"month": 12, "hour": 24}).fit_transform(df)
    assert out.columns == ["hour", "month", "month_sin", "month_cos", "hour_sin", "hour_cos"]
    np.testing.assert_allclose(out["hour_sin"], np.sin(2 * np.pi * (hours % 24) / 24), atol=1e-12)
    np.testing.assert_allclose(out["hour_cos"], np.cos(2 * np.pi * (hours % 24) / 24), atol=1e-12)
    # 23:00 and 01:00 are equally close to midnight.
    enc = out.select("hour_sin", "hour_cos").to_numpy()
    assert np.isclose(np.linalg.norm(enc[23] - enc[0]), np.linalg.norm(enc[1] - enc[0]))


def test_cyclical_encoder_missing_and_non_finite() -> None:
    df = pl.DataFrame({"h": [6.0, None, np.inf]})
    out = featrs.CyclicalEncoder(periods={"h": 24}).fit_transform(df)
    assert out["h_sin"][1] is None
    assert np.isnan(out["h_sin"][2])


@pytest.mark.parametrize(
    ("periods", "match"),
    [
        ({}, "at least one column"),
        ({"h": 0}, "period must be >= 1"),
        ({"h": -24}, "negative"),
        ([("h", 24)], "must be a mapping"),
    ],
)
def test_cyclical_encoder_invalid_periods(periods, match) -> None:
    with pytest.raises(InvalidParameterError, match=match):
        featrs.CyclicalEncoder(periods=periods).fit(pl.DataFrame({"h": [1.0]}))


def test_cyclical_encoder_bad_input() -> None:
    with pytest.raises(InvalidInputError, match="expected Float64"):
        featrs.CyclicalEncoder(periods={"h": 24}).fit(pl.DataFrame({"h": [1, 2]}))
    with pytest.raises(InvalidInputError, match="not found"):
        featrs.CyclicalEncoder(periods={"hour": 24}).fit(pl.DataFrame({"h": [1.0]}))


# ---------------------------------------------------------------------------
# Shared edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "est",
    [
        featrs.Lagger(),
        featrs.RollingAggregator(window=2),
        featrs.ExpandingAggregator(),
        featrs.ExponentiallyWeightedMovingAverage(alpha=0.5),
        featrs.Difference(),
        featrs.CyclicalEncoder(periods={"v": 7}),
    ],
    ids=repr,
)
def test_empty_frame_and_missing_column_at_transform(est) -> None:
    with pytest.raises(InvalidInputError, match="0 sample"):
        est.fit(pl.DataFrame({"v": []}, schema={"v": pl.Float64}))
    est.fit(pl.DataFrame({"v": [1.0, 2.0, 3.0], "w": [4.0, 5.0, 6.0]}))
    with pytest.raises(InvalidInputError, match="not found"):
        est.transform(pl.DataFrame({"w": [1.0, 2.0]}))


def test_refit_with_different_columns_and_window(series) -> None:
    df = pl.DataFrame({"a": series, "b": series * 2})
    est = featrs.RollingAggregator(window=3).fit(df)
    assert list(est.get_feature_names_out()) == ["a", "b", "a_mean_3", "b_mean_3"]
    est.set_params(window=5, function="sum", columns=["b"]).fit(df)
    out = est.transform(df)
    assert out.columns == ["a", "b", "b_sum_5"]
    np.testing.assert_allclose(out["b_sum_5"], pd.Series(series * 2).rolling(5).sum(), rtol=1e-9)
    # A different frame: the columns resolve again (columns=None) on refit.
    est.set_params(columns=None).fit(df.select("a"))
    assert list(est.get_feature_names_out()) == ["a", "a_sum_5"]


def test_transform_on_new_rows_uses_only_those_rows(series) -> None:
    # Fitting learns nothing from the values: transform of a later chunk
    # starts its windows afresh, like calling pandas on that chunk.
    est = featrs.Lagger(periods=2).fit(pl.DataFrame({"v": series[:60]}))
    out = est.transform(pl.DataFrame({"v": series[60:]}))
    np.testing.assert_array_equal(out["v_lag_2"], pd.Series(series[60:]).shift(2))


def test_pandas_input_round_trip(series) -> None:
    pdf = pd.DataFrame({"v": series}, index=pd.date_range("2024-01-01", periods=120, freq="h"))
    out = featrs.Difference().fit_transform(pdf)
    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(pdf.index)
    assert_frame_close(
        pl.from_pandas(out.reset_index(drop=True)),
        pl.from_pandas(pdf.assign(v_diff_1=pdf["v"].diff()).reset_index(drop=True)),
    )


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

_values = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


@settings(max_examples=60, deadline=None)
@given(
    arrays(np.float64, st.integers(1, 40), elements=_values),
    st.lists(st.integers(1, 10), min_size=1, max_size=4, unique=True),
)
def test_property_lag_k_shifts_by_k(x: np.ndarray, lags: list[int]) -> None:
    out = featrs.Lagger(periods=lags).fit_transform(pl.DataFrame({"v": x}))
    n = x.size
    for k in lags:
        col = out[f"v_lag_{k}"].to_list()
        for i in range(n):
            j = i - k
            assert col[i] == (x[j] if 0 <= j < n else None)


@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, st.integers(2, 40), elements=_values), st.integers(2, 6))
def test_property_rolling_sum_is_difference_of_expanding_sums(x: np.ndarray, w: int) -> None:
    rolling = _out(featrs.RollingAggregator(window=w, function="sum"), x)
    expanding = _out(featrs.ExpandingAggregator(function="sum"), x)
    for i in range(x.size):
        if i < w - 1:
            assert np.isnan(rolling[i])
        else:
            before = expanding[i - w] if i >= w else 0.0
            np.testing.assert_allclose(rolling[i], expanding[i] - before, rtol=1e-6, atol=1e-3)
