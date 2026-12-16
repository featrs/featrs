"""Scalers: numerical parity with scikit-learn, edge cases, properties."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn import preprocessing as skp

import featrs
from featrs.exceptions import ComputationError, InvalidInputError

PAIRS = [
    (featrs.StandardScaler(), skp.StandardScaler()),
    (featrs.StandardScaler(with_mean=False), skp.StandardScaler(with_mean=False)),
    (featrs.StandardScaler(with_std=False), skp.StandardScaler(with_std=False)),
    (featrs.MinMaxScaler(), skp.MinMaxScaler()),
    (featrs.MinMaxScaler(feature_range=(-2.0, 3.0)), skp.MinMaxScaler(feature_range=(-2.0, 3.0))),
    (featrs.RobustScaler(), skp.RobustScaler()),
    (featrs.RobustScaler(with_centering=False), skp.RobustScaler(with_centering=False)),
    (featrs.MaxAbsScaler(), skp.MaxAbsScaler()),
]


@pytest.mark.parametrize(("ours", "theirs"), PAIRS, ids=lambda p: repr(p))
def test_parity_with_sklearn(ours, theirs, rng) -> None:
    X = np.column_stack(
        [rng.normal(5, 2, 500), rng.lognormal(0, 1, 500), rng.uniform(-10, 10, 500)]
    )
    X_test = X[:50] * 1.5 - 1
    np.testing.assert_allclose(
        ours.fit(X).transform(X_test), theirs.fit(X).transform(X_test), rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(ours.inverse_transform(ours.transform(X_test)), X_test, rtol=1e-9)


@pytest.mark.parametrize(("ours", "theirs"), PAIRS, ids=lambda p: repr(p))
def test_parity_with_missing_values(ours, theirs, rng) -> None:
    X = rng.normal(0, 1, (200, 3))
    X[rng.random(X.shape) < 0.1] = np.nan
    ours_out = ours.fit_transform(X)
    theirs_out = theirs.fit_transform(X)
    # NaN in NumPy means missing for both libraries and stays missing.
    np.testing.assert_array_equal(np.isnan(ours_out), np.isnan(X))
    np.testing.assert_allclose(ours_out, theirs_out, rtol=1e-10, atol=1e-12)


def test_polars_nan_is_a_value_null_is_missing() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, None, 3.0]})
    out = featrs.StandardScaler().fit_transform(df)
    assert out["a"].null_count() == 1
    assert out["a"][2] is None


def test_non_float_columns_pass_through() -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "k": [1, 2, 3], "s": ["a", "b", "c"]})
    out = featrs.StandardScaler().fit_transform(df)
    assert out.columns == ["x", "k", "s"]
    assert out["k"].to_list() == [1, 2, 3]
    assert out["s"].to_list() == ["a", "b", "c"]


@pytest.mark.parametrize("cls", [featrs.StandardScaler, featrs.MinMaxScaler, featrs.RobustScaler])
def test_constant_column_is_rejected(cls) -> None:
    # Documented difference: scikit-learn scales a constant column by 1.
    with pytest.raises(ComputationError):
        cls().fit(pl.DataFrame({"a": [2.0, 2.0, 2.0]}))


def test_constant_column_max_abs_zero() -> None:
    out = featrs.MaxAbsScaler().fit_transform(pl.DataFrame({"a": [0.0, 0.0]}))
    assert out["a"].to_list() == [0.0, 0.0]


def test_no_float_columns_is_invalid_input() -> None:
    with pytest.raises(InvalidInputError, match="no Float64 columns"):
        featrs.StandardScaler().fit(pl.DataFrame({"s": ["a", "b"]}))


def test_empty_frame_is_rejected() -> None:
    with pytest.raises(InvalidInputError, match="0 sample"):
        featrs.StandardScaler().fit(pl.DataFrame({"a": []}, schema={"a": pl.Float64}))
    with pytest.raises(InvalidInputError, match="0 feature"):
        featrs.StandardScaler().fit(np.empty((3, 0)))


def test_transform_missing_column_is_invalid_input() -> None:
    sc = featrs.StandardScaler().fit(pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 5.0]}))
    with pytest.raises(InvalidInputError):
        sc.transform(pl.DataFrame({"a": [1.0]}))


def test_invalid_feature_range_raises_at_fit() -> None:
    est = featrs.MinMaxScaler(feature_range=(1.0, 0.0))
    with pytest.raises(ValueError):  # noqa: PT011 - featrs or param error, both ValueError
        est.fit(pl.DataFrame({"a": [1.0, 2.0]}))


def test_set_params_takes_effect_on_refit(rng) -> None:
    X = rng.normal(3, 2, (100, 2))
    est = featrs.StandardScaler().fit(X)
    assert abs(est.transform(X).mean()) < 1e-12
    est.set_params(with_mean=False).fit(X)
    assert est.transform(X).mean() > 0.5


finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, st.tuples(st.integers(3, 40), st.integers(1, 4)), elements=finite))
def test_property_standard_scaler_matches_sklearn(X: np.ndarray) -> None:
    if np.any(np.ptp(X, axis=0) < 1e-3):
        return  # constant (or nearly) columns: documented difference
    ours = featrs.StandardScaler().fit_transform(X)
    theirs = skp.StandardScaler().fit_transform(X)
    np.testing.assert_allclose(ours, theirs, rtol=1e-7, atol=1e-7)


@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, st.tuples(st.integers(2, 40), st.integers(1, 4)), elements=finite))
def test_property_min_max_in_range_and_invertible(X: np.ndarray) -> None:
    if np.any(np.ptp(X, axis=0) < 1e-3):
        return
    est = featrs.MinMaxScaler()
    out = est.fit_transform(X)
    assert out.min() >= -1e-12
    assert out.max() <= 1 + 1e-12
    np.testing.assert_allclose(est.inverse_transform(out), X, rtol=1e-9, atol=1e-6)
