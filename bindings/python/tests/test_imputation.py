"""Imputation and missing-value indicators: parity with scikit-learn, edge
cases, properties."""

from __future__ import annotations

import pickle

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn import impute as ski

import featrs
from featrs.exceptions import (
    ComputationError,
    InvalidInputError,
    InvalidParameterError,
    NotFittedError,
    SerializationError,
)


@pytest.fixture
def gappy(rng) -> np.ndarray:
    """Every column has gaps at fit time (featrs only fills those columns)."""
    X = np.column_stack(
        [
            rng.normal(170, 10, 300),
            rng.lognormal(10, 1, 300),
            rng.poisson(3, 300).astype(np.float64),
        ]
    )
    X[rng.random(X.shape) < 0.15] = np.nan
    X[0, :] = np.nan
    return X


# ---------------------------------------------------------------------------
# SimpleImputer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ({}, {}),
        ({"strategy": "mean"}, {"strategy": "mean"}),
        ({"strategy": "median"}, {"strategy": "median"}),
        ({"strategy": "most_frequent"}, {"strategy": "most_frequent"}),
        ({"strategy": "constant"}, {"strategy": "constant", "fill_value": 0.0}),
        (
            {"strategy": "constant", "fill_value": -7.5},
            {"strategy": "constant", "fill_value": -7.5},
        ),
    ],
    ids=repr,
)
def test_simple_imputer_parity_with_sklearn(ours, theirs, gappy) -> None:
    a = featrs.SimpleImputer(**ours).fit(gappy)
    b = ski.SimpleImputer(**theirs).fit(gappy)
    X_test = gappy[::-1] * 1.5
    np.testing.assert_allclose(a.transform(X_test), b.transform(X_test), rtol=1e-12)
    assert not np.isnan(a.transform(X_test)).any()
    # scikit-learn keeps a constant fill as an object array.
    np.testing.assert_allclose(a.statistics_, b.statistics_.astype(np.float64), rtol=1e-12)


def test_simple_imputer_statistics_nan_for_columns_it_does_not_fill() -> None:
    df = pl.DataFrame({"s": ["x", None], "a": [1.0, None], "b": [1.0, float("inf")], "k": [1, 2]})
    est = featrs.SimpleImputer().fit(df)
    np.testing.assert_array_equal(est.statistics_, [np.nan, 1.0, np.nan, np.nan])


def test_simple_imputer_statistics_needs_fit_and_survives_pickling(gappy) -> None:
    est = featrs.SimpleImputer(strategy="median")
    assert not hasattr(est, "statistics_")
    with pytest.raises(NotFittedError):
        _ = est.statistics_
    est.fit(gappy)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).statistics_, est.statistics_)


def test_simple_imputer_most_frequent_tie_takes_smallest() -> None:
    X = np.array([[3.0], [1.0], [3.0], [1.0], [np.nan]])
    a = featrs.SimpleImputer(strategy="most_frequent").fit_transform(X)
    b = ski.SimpleImputer(strategy="most_frequent").fit_transform(X)
    np.testing.assert_array_equal(a, b)
    assert a[4, 0] == 1.0


def test_simple_imputer_fills_columns_complete_at_fit() -> None:
    # As in scikit-learn (issue #202).
    est = featrs.SimpleImputer().fit(pl.DataFrame({"a": [1.0, None, 3.0], "b": [1.0, 2.0, 3.0]}))
    out = est.transform(pl.DataFrame({"a": [None, 5.0], "b": [None, 5.0]}))
    assert out["a"].to_list() == [2.0, 5.0]
    assert out["b"].to_list() == [2.0, 5.0]


def test_simple_imputer_complete_column_without_a_finite_mean() -> None:
    est = featrs.SimpleImputer().fit(pl.DataFrame({"a": [1.0, None], "b": [1.0, float("inf")]}))
    same = pl.DataFrame({"a": [1.0], "b": [float("inf")]})
    assert est.transform(same).equals(same)
    missing = pl.DataFrame({"a": [1.0], "b": [None]}, schema={"a": pl.Float64, "b": pl.Float64})
    with pytest.raises(ComputationError, match="'b' has missing values"):
        pickle.loads(pickle.dumps(est)).transform(missing)


def test_simple_imputer_polars_nan_counts_as_missing() -> None:
    df = pl.DataFrame({"a": [1.0, float("nan"), None, 5.0]})
    out = featrs.SimpleImputer().fit_transform(df)
    assert out["a"].to_list() == [1.0, 3.0, 3.0, 5.0]


def test_simple_imputer_other_dtypes_pass_through() -> None:
    df = pl.DataFrame({"a": [1.0, None], "k": [1, None], "s": ["x", None]})
    out = featrs.SimpleImputer(strategy="constant", fill_value=9).fit_transform(df)
    assert out["a"].to_list() == [1.0, 9.0]
    assert out["k"].to_list() == [1, None]
    assert out["s"].to_list() == ["x", None]


@pytest.mark.parametrize("strategy", ["mean", "median", "most_frequent"])
def test_simple_imputer_all_missing_column(strategy) -> None:
    # Documented difference: scikit-learn drops an empty column.
    df = pl.DataFrame({"a": [None, None]}, schema={"a": pl.Float64})
    with pytest.raises(ComputationError, match="no non-missing values"):
        featrs.SimpleImputer(strategy=strategy).fit(df)
    out = featrs.SimpleImputer(strategy="constant", fill_value=1).fit_transform(df)
    assert out["a"].to_list() == [1.0, 1.0]


def test_simple_imputer_transform_missing_column() -> None:
    est = featrs.SimpleImputer().fit(pl.DataFrame({"a": [1.0, None], "b": [None, 2.0]}))
    with pytest.raises(InvalidInputError, match="not found"):
        est.transform(pl.DataFrame({"a": [None]}, schema={"a": pl.Float64}))


def test_simple_imputer_refit_with_new_strategy(gappy) -> None:
    est = featrs.SimpleImputer().fit(gappy)
    mean = est.transform(gappy)
    est.set_params(strategy="median").fit(gappy)
    np.testing.assert_allclose(
        est.transform(gappy), ski.SimpleImputer(strategy="median").fit_transform(gappy)
    )
    assert not np.allclose(est.transform(gappy), mean)


# ---------------------------------------------------------------------------
# MissingIndicator
# ---------------------------------------------------------------------------


def test_missing_indicator_parity_with_sklearn(gappy) -> None:
    X = gappy.copy()
    X[:, 2] = np.where(np.isnan(X[:, 2]), 1.0, X[:, 2])  # one column with no gaps
    ours = featrs.MissingIndicator().fit(X)
    theirs = ski.MissingIndicator(features="all").fit(X)
    X_test = np.vstack([X[:50], np.full((1, 3), np.nan)])
    out = ours.transform(X_test)
    # featrs keeps the input and appends the indicators.
    np.testing.assert_array_equal(out[:, :3], X_test)
    np.testing.assert_array_equal(out[:, 3:], theirs.transform(X_test).astype(np.float64))
    np.testing.assert_array_equal(ours.features_, theirs.features_)
    assert list(ours.get_feature_names_out()) == [
        "x0",
        "x1",
        "x2",
        "x0_missing",
        "x1_missing",
        "x2_missing",
    ]


def test_missing_indicator_any_dtype_and_polars_nan() -> None:
    df = pl.DataFrame(
        {
            "f": [1.0, None, float("nan")],
            "s": ["a", None, "c"],
            "d": pl.Series([None, 1, 2], dtype=pl.Date),
        }
    )
    out = featrs.MissingIndicator().fit_transform(df)
    assert out.columns == ["f", "s", "d", "f_missing", "s_missing", "d_missing"]
    # A Polars NaN counts as missing, as in SimpleImputer (issue #690).
    assert out["f_missing"].to_list() == [0.0, 1.0, 1.0]
    assert out["s_missing"].to_list() == [0.0, 1.0, 0.0]
    assert out["d_missing"].to_list() == [1.0, 0.0, 0.0]


def test_missing_indicator_subset() -> None:
    df = pl.DataFrame({"a": [1.0, None], "b": [None, 2.0]})
    est = featrs.MissingIndicator(columns=["b"]).fit(df)
    assert est.transform(df).columns == ["a", "b", "b_missing"]
    np.testing.assert_array_equal(est.features_, [1])
    with pytest.raises(InvalidInputError, match="not found"):
        featrs.MissingIndicator(columns=["zzz"]).fit(df)
    with pytest.raises(InvalidInputError, match="not found"):
        est.transform(pl.DataFrame({"a": [1.0]}))


def test_missing_indicator_features_follow_indicator_order() -> None:
    df = pl.DataFrame({"a": [1.0, None], "b": [None, 2.0], "c": [1.0, 2.0]})
    est = featrs.MissingIndicator(columns=["c", "a"])
    assert not hasattr(est, "features_")
    with pytest.raises(NotFittedError):
        _ = est.features_
    est.fit(df)
    assert est.transform(df).columns[3:] == ["c_missing", "a_missing"]
    np.testing.assert_array_equal(est.features_, [2, 0])
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).features_, [2, 0])


def test_missing_indicator_name_collision() -> None:
    df = pl.DataFrame({"a": [1.0, None], "a_missing": [0.0, 0.0]})
    with pytest.raises(InvalidInputError, match="collides"):
        featrs.MissingIndicator(columns=["a"]).fit(df)


# ---------------------------------------------------------------------------
# AutoImputer
# ---------------------------------------------------------------------------


@pytest.fixture
def auto_frame(rng) -> pl.DataFrame:
    n = 200

    def gaps(values: np.ndarray, fraction: float) -> pl.Series:
        mask = rng.random(n) < fraction
        mask[0] = True
        return pl.Series([None if m else float(v) for v, m in zip(values, mask, strict=True)])

    return pl.DataFrame(
        {
            "symmetric": gaps(rng.normal(0, 1, n), 0.1),
            "skewed": gaps(rng.lognormal(0, 1, n), 0.1),
            "sparse": gaps(rng.normal(0, 1, n), 0.8),
            "empty": pl.Series([None] * n, dtype=pl.Float64),
            "complete": rng.normal(0, 1, n),
            "label": ["x"] * n,
        }
    )


def test_auto_imputer_heuristic(auto_frame) -> None:
    est = featrs.AutoImputer().fit(auto_frame)
    assert est.column_types_ == {
        "symmetric": "mean",
        "skewed": "median",
        "sparse": "skipped",
        "empty": "dropped",
    }
    assert est.chosen_ == "Mean+Median+Skipped+Dropped"
    out = est.transform(auto_frame)
    assert "empty" not in out.columns
    assert sorted(out.columns) == sorted(c for c in auto_frame.columns if c != "empty")
    assert out["symmetric"].null_count() == 0
    assert out["skewed"].null_count() == 0
    assert out["sparse"].null_count() == auto_frame["sparse"].null_count()
    assert out["symmetric"].to_list() == pytest.approx(
        auto_frame["symmetric"].fill_null(auto_frame["symmetric"].mean()).to_list()
    )
    assert out["skewed"].to_list() == pytest.approx(
        auto_frame["skewed"].fill_null(auto_frame["skewed"].median()).to_list()
    )


def test_auto_imputer_null_column_behavior(auto_frame) -> None:
    with pytest.raises(InvalidInputError, match="entirely null"):
        featrs.AutoImputer(null_column_behavior="error").fit(auto_frame)
    out = featrs.AutoImputer(null_column_behavior="fill").fit_transform(auto_frame)
    assert out["empty"].to_list() == [0.0] * auto_frame.height


def test_auto_imputer_forced_strategy_matches_sklearn(gappy) -> None:
    for strategy in ("mean", "median", "most_frequent"):
        ours = featrs.AutoImputer(strategy=strategy).fit_transform(gappy)
        theirs = ski.SimpleImputer(strategy=strategy).fit_transform(gappy)
        np.testing.assert_allclose(ours, theirs, rtol=1e-12)


def test_auto_imputer_forced_constant_fills_empty_column(auto_frame) -> None:
    est = featrs.AutoImputer(strategy="constant", fill_value=-1).fit(auto_frame)
    assert set(est.column_types_.values()) == {"constant"}
    out = est.transform(auto_frame)
    assert out["empty"].to_list() == [-1.0] * auto_frame.height
    assert out["sparse"].null_count() == 0


def test_auto_imputer_thresholds(auto_frame) -> None:
    # No skip; skew test disabled: every column is mean-imputed.
    est = featrs.AutoImputer(high_null_threshold=2.0, skew_threshold=None).fit(auto_frame)
    types = est.column_types_
    assert types["sparse"] == "mean"
    assert types["skewed"] == "mean"
    # A huge skew threshold also means the mean.
    assert featrs.AutoImputer(skew_threshold=1e9).fit(auto_frame).column_types_["skewed"] == "mean"


def test_auto_imputer_all_columns_dropped() -> None:
    df = pl.DataFrame({"a": [None, None]}, schema={"a": pl.Float64})
    est = featrs.AutoImputer().fit(df)
    assert est.transform(df).width == 0
    assert list(est.get_feature_names_out()) == []


def test_auto_imputer_all_columns_dropped_keeps_row_count() -> None:
    df = pl.DataFrame({"a": [None, None]}, schema={"a": pl.Float64})
    est = featrs.AutoImputer()
    # Polars 1 cannot represent a frame with rows but no columns.
    polars_rows = 2 if int(pl.__version__.split(".")[0]) >= 2 else 0
    assert est.fit_transform(df).shape == (polars_rows, 0)
    assert est.transform(df).shape == (polars_rows, 0)
    assert est.transform(df.to_pandas()).shape == (2, 0)
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        assert est.transform(df.to_numpy()).shape == (2, 0)


def test_auto_imputer_fitted_attributes_and_pickle(auto_frame) -> None:
    est = featrs.AutoImputer()
    with pytest.raises(NotFittedError):
        _ = est.chosen_
    pickle.loads(pickle.dumps(est))
    est.fit(auto_frame)
    with pytest.raises(SerializationError):
        pickle.dumps(est)


def test_auto_imputer_no_missing_values() -> None:
    est = featrs.AutoImputer().fit(pl.DataFrame({"a": [1.0, 2.0]}))
    assert est.chosen_ is None
    assert est.column_types_ == {}
    assert est.transform(pl.DataFrame({"a": [None, 2.0]}))["a"][0] is None


# ---------------------------------------------------------------------------
# Shared edge cases
# ---------------------------------------------------------------------------

ALL = [featrs.SimpleImputer, featrs.AutoImputer, featrs.MissingIndicator]


@pytest.mark.parametrize("cls", ALL)
def test_empty_frame_is_rejected(cls) -> None:
    with pytest.raises(InvalidInputError, match="0 sample"):
        cls().fit(pl.DataFrame({"a": []}, schema={"a": pl.Float64}))


@pytest.mark.parametrize("cls", [featrs.SimpleImputer, featrs.AutoImputer])
def test_no_float_column_is_rejected(cls) -> None:
    with pytest.raises(InvalidInputError, match="Float64"):
        cls().fit(pl.DataFrame({"s": ["a", None]}))


@pytest.mark.parametrize(
    "est",
    [
        featrs.SimpleImputer(strategy="mode"),
        featrs.SimpleImputer(strategy="constant", fill_value=float("nan")),
        featrs.SimpleImputer(fill_value="zero"),
        featrs.AutoImputer(strategy="knn"),
        featrs.AutoImputer(high_null_threshold=-0.1),
        featrs.AutoImputer(high_null_threshold=float("nan")),
        featrs.AutoImputer(skew_threshold=-1.0),
        featrs.AutoImputer(skew_threshold=float("inf")),
        featrs.AutoImputer(null_column_behavior="ignore"),
        featrs.MissingIndicator(columns=[]),
        featrs.MissingIndicator(columns="a"),
    ],
    ids=repr,
)
def test_invalid_params_raise_at_fit(est) -> None:
    df = pl.DataFrame({"a": [1.0, None, 3.0]})
    with pytest.raises(InvalidParameterError):
        est.fit(df)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

values = st.one_of(st.floats(min_value=-1e6, max_value=1e6), st.just(np.nan))


@settings(max_examples=80, deadline=None)
@given(
    arrays(np.float64, st.tuples(st.integers(2, 30), st.integers(1, 3)), elements=values),
    st.sampled_from(["mean", "median", "most_frequent", "constant"]),
)
def test_property_simple_imputer_matches_sklearn(X: np.ndarray, strategy: str) -> None:
    observed = ~np.isnan(X)
    # Every column needs a gap (featrs fills only those) and a value.
    X[0, :] = np.nan
    if strategy != "constant" and not observed[1:].any(axis=0).all():
        return
    ours = featrs.SimpleImputer(strategy=strategy).fit_transform(X)
    theirs = ski.SimpleImputer(strategy=strategy, keep_empty_features=True).fit_transform(X)
    assert not np.isnan(ours).any()
    np.testing.assert_array_equal(ours[~np.isnan(X)], X[~np.isnan(X)])
    np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9)


@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, st.tuples(st.integers(1, 30), st.integers(1, 4)), elements=values))
def test_property_missing_indicator_marks_exactly_nan(X: np.ndarray) -> None:
    out = featrs.MissingIndicator().fit_transform(X)
    n = X.shape[1]
    np.testing.assert_array_equal(out[:, n:], np.isnan(X).astype(np.float64))
    np.testing.assert_array_equal(out[:, :n], X)
