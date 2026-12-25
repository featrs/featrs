"""Distribution transforms, discretization and outlier handling: parity with
NumPy / scikit-learn, edge cases, properties."""

from __future__ import annotations

import inspect
import pickle
import warnings

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn import preprocessing as skp

import featrs
from featrs.exceptions import (
    ComputationError,
    InvalidInputError,
    InvalidParameterError,
    NotFittedError,
    SerializationError,
)


@pytest.fixture
def positive(rng) -> np.ndarray:
    return np.column_stack(
        [rng.lognormal(0, 0.7, 400), rng.gamma(2, 2, 400), rng.uniform(1, 10, 400)]
    )


@pytest.fixture
def mixed(rng) -> np.ndarray:
    return np.column_stack(
        [rng.normal(0, 2, 400), rng.standard_t(4, 400), rng.exponential(1, 400) - 0.5]
    )


# ---------------------------------------------------------------------------
# LogTransformer (NumPy is the reference)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "reference"),
    [
        ({}, np.log1p),
        ({"method": "log1p"}, np.log1p),
        ({"method": "log"}, np.log),
        ({"method": "log2"}, np.log2),
        ({"method": "log10"}, np.log10),
        ({"method": "log", "base": 3.0}, lambda x: np.log(x) / np.log(3.0)),
    ],
    ids=lambda p: repr(p) if isinstance(p, dict) else "",
)
def test_log_parity_with_numpy(params, reference, positive) -> None:
    est = featrs.LogTransformer(**params)
    out = est.fit_transform(positive)
    np.testing.assert_allclose(out, reference(positive), rtol=1e-14)
    np.testing.assert_allclose(est.inverse_transform(out), positive, rtol=1e-12)


def test_log_columns_subset_and_passthrough() -> None:
    df = pl.DataFrame({"a": [1.0, 10.0], "b": [100.0, 1000.0], "k": [1, 2], "s": ["x", "y"]})
    out = featrs.LogTransformer(method="log10", columns=["b"]).fit_transform(df)
    assert out["a"].to_list() == [1.0, 10.0]
    assert out["b"].to_list() == [2.0, 3.0]
    assert out["k"].to_list() == [1, 2]
    assert out["s"].to_list() == ["x", "y"]


def test_log_domain_check() -> None:
    df = pl.DataFrame({"a": [0.0, 1.0, 2.0]})
    featrs.LogTransformer().fit(df)  # log1p: 0 is in the domain
    with pytest.raises(InvalidInputError, match="positivity"):
        featrs.LogTransformer(method="log").fit(df)
    # Without the check, NumPy semantics: log(0) = -inf, log(-1) = NaN.
    est = featrs.LogTransformer(method="log", check_positive=False).fit(df)
    out = est.transform(pl.DataFrame({"a": [0.0, -1.0, None]}))
    assert out["a"][0] == -np.inf
    assert np.isnan(out["a"][1])
    assert out["a"][2] is None


def test_log_nan_and_null() -> None:
    df = pl.DataFrame({"a": [1.0, float("nan"), None, 3.0]})
    out = featrs.LogTransformer(method="log").fit_transform(df)
    assert np.isnan(out["a"][1])
    assert out["a"][2] is None
    assert out["a"].null_count() == 1


def test_log_all_missing_column_is_rejected() -> None:
    with pytest.raises(ComputationError):
        featrs.LogTransformer().fit(
            pl.DataFrame({"a": [None, float("nan")]}, schema={"a": pl.Float64})
        )


# ---------------------------------------------------------------------------
# PowerTransformer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("method", ["yeo-johnson", "box-cox"])
def test_power_parity_with_sklearn(method, standardize, positive, mixed) -> None:
    X = positive if method == "box-cox" else np.hstack([positive, mixed])
    ours = featrs.PowerTransformer(method=method, standardize=standardize).fit(X)
    theirs = skp.PowerTransformer(method=method, standardize=standardize).fit(X)
    # Golden-section vs Brent: lambdas agree to ~1e-7, outputs to ~1e-6.
    X_test = X[:100] * 1.1
    np.testing.assert_allclose(ours.transform(X_test), theirs.transform(X_test), atol=1e-5)
    np.testing.assert_allclose(
        ours.inverse_transform(ours.transform(X_test)), X_test, rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("method", ["yeo-johnson", "box-cox"])
def test_power_lambdas_match_sklearn(method, positive) -> None:
    ours = featrs.PowerTransformer(method=method).fit(positive)
    theirs = skp.PowerTransformer(method=method).fit(positive)
    np.testing.assert_allclose(ours.lambdas_, theirs.lambdas_, atol=1e-5)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(ours)).lambdas_, ours.lambdas_)


def test_lambdas_and_quantiles_are_nan_for_columns_not_transformed() -> None:
    df = pl.DataFrame({"k": [1, 2, 3], "a": [1.0, 2.0, 4.0]})
    lambdas = featrs.PowerTransformer().fit(df).lambdas_
    np.testing.assert_array_equal(np.isnan(lambdas), [True, False])
    quantiles = featrs.QuantileTransformer().fit(df).quantiles_
    np.testing.assert_array_equal(
        quantiles, np.array([[np.nan, 1.0], [np.nan, 2.0], [np.nan, 4.0]])
    )


@pytest.mark.parametrize(
    ("cls", "attribute"),
    [(featrs.PowerTransformer, "lambdas_"), (featrs.QuantileTransformer, "quantiles_")],
)
def test_transform_fitted_attributes_need_fit(cls, attribute) -> None:
    est = cls()
    assert not hasattr(est, attribute)
    with pytest.raises(NotFittedError):
        getattr(est, attribute)


def test_power_box_cox_rejects_non_positive() -> None:
    est = featrs.PowerTransformer(method="box-cox")
    with pytest.raises(InvalidInputError, match="strictly positive"):
        est.fit(pl.DataFrame({"a": [0.0, 1.0, 2.0]}))
    est.fit(pl.DataFrame({"a": [0.5, 1.0, 2.0]}))
    with pytest.raises(InvalidInputError, match="strictly positive"):
        est.transform(pl.DataFrame({"a": [-1.0]}))


def test_power_constant_column_without_standardize() -> None:
    out = featrs.PowerTransformer(standardize=False).fit_transform(
        pl.DataFrame({"a": [3.0, 3.0, 3.0]})
    )
    assert out["a"].n_unique() == 1


def test_power_one_sample_is_rejected() -> None:
    with pytest.raises(ComputationError, match="zero variance"):
        featrs.PowerTransformer().fit(np.array([[3.0, 1.0]]))


def test_power_constant_column_is_rejected() -> None:
    with pytest.raises(ComputationError, match="zero variance"):
        featrs.PowerTransformer().fit(pl.DataFrame({"a": [3.0, 3.0, 3.0]}))


def test_power_nulls_ignored_and_preserved(mixed) -> None:
    X = mixed.copy()
    X[::7, 0] = np.nan
    ours = featrs.PowerTransformer().fit_transform(X)
    theirs = skp.PowerTransformer().fit_transform(X)
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(X))
    np.testing.assert_allclose(ours, theirs, atol=1e-5)


def test_power_refit_with_new_method(positive) -> None:
    est = featrs.PowerTransformer().fit(positive)
    yj = est.transform(positive)
    est.set_params(method="box-cox").fit(positive)
    bc = est.transform(positive)
    assert not np.allclose(yj, bc)
    np.testing.assert_allclose(
        bc, skp.PowerTransformer(method="box-cox").fit_transform(positive), atol=1e-5
    )


# ---------------------------------------------------------------------------
# QuantileTransformer
# ---------------------------------------------------------------------------


def _sk_quantile(X: np.ndarray, **params) -> skp.QuantileTransformer:
    """scikit-learn's transformer with featrs' (linear) quantile grid.

    Recent scikit-learn computes the grid with
    ``np.nanpercentile(..., method="averaged_inverted_cdf")``; featrs uses
    linear interpolation. Swapping the grid in isolates the mapping itself.
    """
    sk = skp.QuantileTransformer(subsample=None, **params).fit(X)
    sk.quantiles_ = np.percentile(X, sk.references_ * 100, axis=0)
    return sk


@pytest.mark.parametrize("n_quantiles", [2, 10, 100, 400])
@pytest.mark.parametrize("output_distribution", ["uniform", "normal"])
def test_quantile_parity_with_sklearn(n_quantiles, output_distribution, mixed) -> None:
    params = {"n_quantiles": n_quantiles, "output_distribution": output_distribution}
    ours = featrs.QuantileTransformer(**params).fit(mixed)
    theirs = _sk_quantile(mixed, **params)
    X_test = np.vstack([mixed[:50] * 1.3, mixed[100:150]])
    a, b = ours.transform(X_test), theirs.transform(X_test)
    # The normal output differs only where scikit-learn clips (|z| ~ 5.2).
    inside = np.abs(b) < 5.19
    np.testing.assert_allclose(a[inside], b[inside], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        ours.inverse_transform(a)[inside], theirs.inverse_transform(b)[inside], atol=1e-8
    )


def test_quantile_grid_is_linear_percentiles(mixed) -> None:
    # The grid points map to evenly spaced ranks.
    n = 11
    est = featrs.QuantileTransformer(n_quantiles=n).fit(mixed)
    grid = np.percentile(mixed, np.linspace(0, 100, n), axis=0)
    np.testing.assert_allclose(est.quantiles_, grid, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).quantiles_, est.quantiles_)
    np.testing.assert_allclose(
        est.transform(grid), np.tile(np.linspace(0, 1, n)[:, None], 3), atol=1e-12
    )


def test_quantile_normal_clip_bound() -> None:
    # featrs clips ranks to [1e-15, 1 - 1e-15]; scikit-learn to [1e-7, 1 - 1e-7].
    est = featrs.QuantileTransformer(output_distribution="normal").fit(
        np.arange(10.0).reshape(-1, 1)
    )
    out = est.transform(np.array([[-100.0], [100.0]]))
    assert out[0, 0] == pytest.approx(-7.94, abs=0.01)
    assert out[1, 0] == pytest.approx(7.94, abs=0.01)


def test_quantile_out_of_range_clips_and_missing_preserved() -> None:
    est = featrs.QuantileTransformer(n_quantiles=5).fit(pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}))
    out = est.transform(pl.DataFrame({"a": [-5.0, 2.5, 99.0, None, float("nan")]}))
    assert out["a"].to_list()[:3] == [0.0, 0.5, 1.0]
    assert out["a"][3] is None
    assert np.isnan(out["a"][4])


def test_quantile_constant_column_maps_to_half() -> None:
    out = featrs.QuantileTransformer().fit_transform(pl.DataFrame({"a": [2.0, 2.0, 2.0]}))
    assert out["a"].to_list() == [0.5, 0.5, 0.5]


def test_quantile_refit_on_new_data(rng) -> None:
    est = featrs.QuantileTransformer(n_quantiles=50)
    X = rng.normal(0, 1, (200, 1))
    est.fit(X)
    assert est.transform(np.array([[0.0]]))[0, 0] == pytest.approx(0.5, abs=0.1)
    est.fit(X + 10)
    assert est.transform(np.array([[0.0]]))[0, 0] == 0.0


# ---------------------------------------------------------------------------
# Normalizer and Binarizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_normalizer_parity_with_sklearn(norm, mixed) -> None:
    X = np.vstack([mixed, np.zeros((1, 3))])
    np.testing.assert_allclose(
        featrs.Normalizer(norm=norm).fit(X).transform(X),
        skp.Normalizer(norm=norm).fit(X).transform(X),
        rtol=1e-12,
        atol=1e-15,
    )


def test_normalizer_ignores_missing_values() -> None:
    df = pl.DataFrame({"a": [3.0, None, float("nan")], "b": [4.0, 2.0, 1.0]})
    out = featrs.Normalizer().fit_transform(df)
    assert out["a"][0] == pytest.approx(0.6)
    assert out["b"][0] == pytest.approx(0.8)
    assert out["a"][1] is None
    assert out["b"][1] == 1.0
    assert np.isnan(out["a"][2])
    assert out["b"][2] == 1.0


def test_normalizer_needs_float_columns_only() -> None:
    with pytest.raises(InvalidInputError, match="Float64"):
        featrs.Normalizer().fit(pl.DataFrame({"a": [1.0], "s": ["x"]}))


@pytest.mark.parametrize("threshold", [0.0, 0.5, -1.25])
def test_binarizer_parity_with_sklearn(threshold, mixed) -> None:
    np.testing.assert_array_equal(
        featrs.Binarizer(threshold=threshold).fit(mixed).transform(mixed),
        skp.Binarizer(threshold=threshold).fit(mixed).transform(mixed),
    )


def test_binarizer_keeps_missing_values_missing() -> None:
    # Documented difference: scikit-learn maps NaN to 0.
    out = featrs.Binarizer().fit_transform(np.array([[1.0], [np.nan], [-1.0]]))
    assert out[0, 0] == 1.0
    assert np.isnan(out[1, 0])
    assert out[2, 0] == 0.0
    df = pl.DataFrame({"a": [float("nan"), None, 2.0], "s": ["x", "y", "z"]})
    pout = featrs.Binarizer().fit_transform(df)
    assert pout["a"].to_list() == [None, None, 1.0]
    assert pout["s"].to_list() == ["x", "y", "z"]


# ---------------------------------------------------------------------------
# KBinsDiscretizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encode", ["ordinal", "onehot-dense"])
@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
# 400 rows: with these n_bins no quantile boundary falls exactly on an
# observation (see test_kbins_quantile_edge_on_observation).
@pytest.mark.parametrize("n_bins", [2, 4, 5, 9])
def test_kbins_parity_with_sklearn(n_bins, strategy, encode, mixed) -> None:
    ours = featrs.KBinsDiscretizer(n_bins=n_bins, strategy=strategy, encode=encode).fit(mixed)
    # scikit-learn >= 1.7 takes quantile_method; "linear" is what 1.6 always used.
    has_method = "quantile_method" in inspect.signature(skp.KBinsDiscretizer).parameters
    extra = {"quantile_method": "linear"} if strategy == "quantile" and has_method else {}
    theirs = skp.KBinsDiscretizer(n_bins=n_bins, strategy=strategy, encode=encode, **extra)
    theirs.fit(mixed)
    X_test = np.vstack([mixed, mixed[:20] * 3])  # includes out-of-range values
    np.testing.assert_array_equal(ours.transform(X_test), theirs.transform(X_test))
    np.testing.assert_array_equal(ours.n_bins_, theirs.n_bins_)


def test_kbins_quantile_edge_on_observation() -> None:
    # A boundary at an exact order statistic (here the 4/7 quantile of 0..14
    # is position 8) is that observation, which goes to the upper bin. NumPy's
    # percentile arithmetic (100 * 4/7) can round such an edge past the
    # observation; featrs computes the position exactly (featrs #494).
    x = np.arange(15.0).reshape(-1, 1)
    out = featrs.KBinsDiscretizer(n_bins=7, strategy="quantile").fit(x).transform(x)
    assert out[8, 0] == 4.0
    assert out[7, 0] == 3.0


def test_kbins_kmeans_matches_sklearn_on_separated_clusters(rng) -> None:
    centers = np.array([-20.0, 0.0, 15.0, 40.0])
    X = np.concatenate([c + rng.normal(0, 1, 100) for c in centers]).reshape(-1, 1)
    ours = featrs.KBinsDiscretizer(n_bins=4, strategy="kmeans").fit(X)
    theirs = skp.KBinsDiscretizer(n_bins=4, strategy="kmeans", encode="ordinal").fit(X)
    np.testing.assert_array_equal(ours.transform(X), theirs.transform(X))


def test_kbins_onehot_names_and_drop_first() -> None:
    df = pl.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "s": ["w", "x", "y", "z"]})
    out = featrs.KBinsDiscretizer(n_bins=2, encode="onehot").fit_transform(df)
    assert out.columns == ["a_bin_0", "a_bin_1", "s"]
    assert out["a_bin_1"].to_list() == [0.0, 0.0, 1.0, 1.0]
    dropped = featrs.KBinsDiscretizer(n_bins=2, encode="onehot-dense-drop-first").fit(df)
    assert list(dropped.get_feature_names_out()) == ["a_bin_1", "s"]


def test_kbins_constant_and_tied_columns_collapse() -> None:
    df = pl.DataFrame({"c": [5.0] * 6, "t": [0.0, 0.0, 0.0, 0.0, 1.0, 2.0]})
    est = featrs.KBinsDiscretizer(n_bins=4, strategy="quantile").fit(df)
    np.testing.assert_array_equal(est.n_bins_, [1, 2])
    assert est.transform(df)["c"].to_list() == [0.0] * 6
    with pytest.raises(InvalidInputError, match="single bin"):
        featrs.KBinsDiscretizer(encode="onehot-dense-drop-first").fit(df)


def test_kbins_missing_values() -> None:
    est = featrs.KBinsDiscretizer(n_bins=2).fit(pl.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]}))
    out = est.transform(pl.DataFrame({"a": [None, float("nan"), 3.0]}))
    assert out["a"][0] is None
    assert np.isnan(out["a"][1])
    onehot = featrs.KBinsDiscretizer(n_bins=2, encode="onehot").fit(
        pl.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    )
    out = onehot.transform(pl.DataFrame({"a": [None, float("nan"), 3.0]}))
    assert out.rows() == [(0.0, 0.0), (0.0, 0.0), (0.0, 1.0)]


def test_kbins_n_bins_needs_fit() -> None:
    with pytest.raises(NotFittedError):
        _ = featrs.KBinsDiscretizer().n_bins_


# ---------------------------------------------------------------------------
# Winsorizer and OutlierClipper (NumPy is the reference)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantiles", [(0.05, 0.95), (0.0, 0.5), (0.1, 1.0), (0.25, 0.75)])
def test_winsorizer_parity_with_numpy(quantiles, mixed) -> None:
    X_test = mixed[:80] * 2
    lo, hi = np.quantile(mixed, quantiles, axis=0)
    out = featrs.Winsorizer(quantiles=quantiles).fit(mixed).transform(X_test)
    np.testing.assert_allclose(out, np.clip(X_test, lo, hi), rtol=1e-14)


def test_winsorizer_subset_and_missing() -> None:
    df = pl.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0, 100.0], "b": [-50.0, 0.0, 1.0, 2.0, 3.0], "s": list("vwxyz")}
    )
    est = featrs.Winsorizer(quantiles=(0.0, 0.75), columns=["a"]).fit(df)
    out = est.transform(df)
    assert out["a"].to_list() == [1.0, 2.0, 3.0, 4.0, 4.0]
    assert out["b"].to_list() == df["b"].to_list()
    missing = est.transform(
        pl.DataFrame({"a": [None, float("nan"), float("inf")], "b": [0.0] * 3, "s": ["x"] * 3})
    )
    assert missing["a"][0] is None
    assert np.isnan(missing["a"][1])
    assert missing["a"][2] == 4.0


def _iqr_bounds(x: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    q1, q3 = np.quantile(x, [0.25, 0.75], axis=0)
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def _zscore_bounds(x: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    return x.mean(axis=0) - k * x.std(axis=0), x.mean(axis=0) + k * x.std(axis=0)


def _mad_bounds(x: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med), axis=0)
    return med - k * 1.4826 * mad, med + k * 1.4826 * mad


@pytest.mark.parametrize(
    ("method", "k", "bounds"),
    [
        ("iqr", None, lambda x: _iqr_bounds(x, 1.5)),
        ("iqr", 3.0, lambda x: _iqr_bounds(x, 3.0)),
        ("zscore", None, lambda x: _zscore_bounds(x, 3.0)),
        ("zscore", 1.0, lambda x: _zscore_bounds(x, 1.0)),
        ("mad", None, lambda x: _mad_bounds(x, 3.0)),
        ("mad", 2.0, lambda x: _mad_bounds(x, 2.0)),
    ],
)
def test_outlier_clipper_parity_with_numpy(method, k, bounds, mixed) -> None:
    X_test = mixed * 3
    lo, hi = bounds(mixed)
    out = featrs.OutlierClipper(method=method, k=k).fit(mixed).transform(X_test)
    np.testing.assert_allclose(out, np.clip(X_test, lo, hi), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", ["iqr", "zscore", "mad"])
def test_outlier_clipper_zero_spread_passes_through(method) -> None:
    df = pl.DataFrame({"c": [2.0] * 5, "z": [0.0, 0.0, 0.0, 0.0, 1000.0]})
    est = featrs.OutlierClipper(method=method).fit(df)
    out = est.transform(pl.DataFrame({"c": [-9.0, 99.0], "z": [-5.0, 1000.0]}))
    assert out["c"].to_list() == [-9.0, 99.0]
    if method != "zscore":  # zero IQR / MAD: no spread, pass through
        assert out["z"].to_list() == [-5.0, 1000.0]


# ---------------------------------------------------------------------------
# AutoScaler
# ---------------------------------------------------------------------------


def test_auto_scaler_heuristic(rng) -> None:
    n = 500
    df = pl.DataFrame(
        {
            "sparse": np.where(rng.random(n) < 0.8, 0.0, rng.normal(5, 1, n)),
            "outliers": np.concatenate([rng.normal(0, 1, n - 1), [500.0]]),
            "skewed": rng.exponential(1.0, n),
            "flat": rng.uniform(0, 1, n),
            "gaussian": rng.normal(10, 2, n),
            "label": ["x"] * n,
        }
    )
    est = featrs.AutoScaler().fit(df)
    assert est.column_types_ == {
        "sparse": "maxabs",
        "outliers": "robust",
        "skewed": "power",
        "flat": "minmax",
        "gaussian": "standard",
    }
    assert est.chosen_ == ("MaxAbsScaler+RobustScaler+PowerTransformer+MinMaxScaler+StandardScaler")
    out = est.transform(df)
    assert sorted(out.columns) == sorted(df.columns)
    assert out.columns[-1] == "label"  # pass-through columns come last
    np.testing.assert_allclose(
        out["gaussian"].to_numpy(),
        skp.StandardScaler().fit_transform(df[["gaussian"]].to_numpy())[:, 0],
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    ("strategy", "theirs"),
    [
        ("standard", skp.StandardScaler()),
        ("minmax", skp.MinMaxScaler()),
        ("robust", skp.RobustScaler()),
        ("maxabs", skp.MaxAbsScaler()),
    ],
)
def test_auto_scaler_forced_strategy(strategy, theirs, mixed) -> None:
    est = featrs.AutoScaler(strategy=strategy).fit(mixed)
    np.testing.assert_allclose(est.transform(mixed), theirs.fit_transform(mixed), rtol=1e-10)
    assert set(est.column_types_.values()) == {strategy}


def test_auto_scaler_fitted_attributes_and_pickle(mixed) -> None:
    est = featrs.AutoScaler()
    with pytest.raises(NotFittedError):
        _ = est.chosen_
    with pytest.raises(NotFittedError):
        _ = est.column_types_
    pickle.loads(pickle.dumps(est))  # unfitted: parameters only
    est.fit(mixed)
    with pytest.raises(SerializationError):
        pickle.dumps(est)


def test_auto_scaler_all_missing_column_passes_through() -> None:
    df = pl.DataFrame(
        {"a": [1.0, 2.0, 4.0], "n": [None, None, None]}, schema_overrides={"n": pl.Float64}
    )
    est = featrs.AutoScaler().fit(df)
    assert "n" not in est.column_types_
    assert est.transform(df)["n"].null_count() == 3


# ---------------------------------------------------------------------------
# Shared edge cases
# ---------------------------------------------------------------------------

ALL = [
    featrs.LogTransformer,
    featrs.PowerTransformer,
    featrs.QuantileTransformer,
    featrs.Normalizer,
    featrs.Binarizer,
    featrs.KBinsDiscretizer,
    featrs.Winsorizer,
    featrs.OutlierClipper,
    featrs.AutoScaler,
]


@pytest.mark.parametrize("cls", ALL)
def test_empty_frame_is_rejected(cls) -> None:
    with pytest.raises(InvalidInputError, match="0 sample"):
        cls().fit(pl.DataFrame({"a": []}, schema={"a": pl.Float64}))


@pytest.mark.parametrize("cls", ALL)
def test_no_float_column_is_rejected(cls) -> None:
    with pytest.raises(InvalidInputError):
        cls().fit(pl.DataFrame({"s": ["a", "b", "c"]}))


@pytest.mark.parametrize(
    "cls",
    [
        featrs.LogTransformer,
        featrs.PowerTransformer,
        featrs.QuantileTransformer,
        featrs.KBinsDiscretizer,
        featrs.Winsorizer,
        featrs.OutlierClipper,
        featrs.AutoScaler,
    ],
)
def test_transform_missing_column_is_invalid_input(cls) -> None:
    est = cls().fit(pl.DataFrame({"a": [1.0, 2.0, 3.0, 5.0], "b": [3.0, 5.0, 8.0, 9.0]}))
    with pytest.raises(InvalidInputError):
        est.transform(pl.DataFrame({"a": [1.0]}))


@pytest.mark.parametrize(
    ("cls", "column_param"),
    [
        (featrs.LogTransformer, "columns"),
        (featrs.Winsorizer, "columns"),
        (featrs.OutlierClipper, "columns"),
    ],
)
def test_named_columns_must_exist_and_be_float(cls, column_param) -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "s": ["x", "y", "z"]})
    with pytest.raises(InvalidInputError, match="not found"):
        cls(**{column_param: ["missing"]}).fit(df)
    with pytest.raises(InvalidInputError):
        cls(**{column_param: ["s"]}).fit(df)


@pytest.mark.parametrize(
    "est",
    [
        featrs.LogTransformer(method="ln"),
        featrs.LogTransformer(method="log2", base=2.0),
        featrs.LogTransformer(base=1.0, method="log"),
        featrs.LogTransformer(base=-2.0, method="log"),
        featrs.LogTransformer(columns=[]),
        featrs.LogTransformer(columns="a"),
        featrs.PowerTransformer(method="boxcox"),
        featrs.QuantileTransformer(n_quantiles=0),
        featrs.QuantileTransformer(n_quantiles=-3),
        featrs.QuantileTransformer(output_distribution="gaussian"),
        featrs.Normalizer(norm="l3"),
        featrs.Binarizer(threshold=float("nan")),
        featrs.Binarizer(threshold=float("inf")),
        featrs.KBinsDiscretizer(n_bins=1),
        featrs.KBinsDiscretizer(n_bins=100_000),
        featrs.KBinsDiscretizer(strategy="tree"),
        featrs.KBinsDiscretizer(encode="sparse"),
        featrs.Winsorizer(quantiles=(0.5, 0.5)),
        featrs.Winsorizer(quantiles=(-0.1, 0.9)),
        featrs.Winsorizer(quantiles=(0.1, 1.1)),
        featrs.Winsorizer(columns=()),
        featrs.OutlierClipper(method="tukey"),
        featrs.OutlierClipper(k=0.0),
        featrs.OutlierClipper(k=float("inf")),
        featrs.AutoScaler(strategy="quantile"),
    ],
    ids=repr,
)
def test_invalid_params_raise_at_fit(est) -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(InvalidParameterError):
        est.fit(df)
    with pytest.raises(InvalidParameterError):
        est.fit_transform(df)


def test_kmeans_accepts_large_n_bins() -> None:
    # The uniform/quantile cap does not apply to kmeans (one bin per value).
    est = featrs.KBinsDiscretizer(n_bins=100_000, strategy="kmeans")
    est.fit(pl.DataFrame({"a": [1.0, 2.0, 3.0]}))
    np.testing.assert_array_equal(est.n_bins_, [3])


def test_polars_nan_versus_null() -> None:
    # In Polars input NaN is a value; NumPy NaN becomes null on the way in.
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, float("nan"), None]})
    out = featrs.Winsorizer(quantiles=(0.25, 0.75)).fit_transform(df)
    assert np.isnan(out["a"][4])
    assert out["a"][5] is None
    arr = featrs.Winsorizer(quantiles=(0.25, 0.75)).fit_transform(df.to_numpy())
    assert np.isnan(arr[4, 0])
    assert np.isnan(arr[5, 0])


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
matrices = arrays(np.float64, st.tuples(st.integers(2, 40), st.integers(1, 3)), elements=finite)


@settings(max_examples=60, deadline=None)
@given(matrices, matrices)
def test_property_quantile_uniform_is_monotone_rank(X: np.ndarray, Y: np.ndarray) -> None:
    if X.shape[1] != Y.shape[1]:
        Y = Y[:, :1].repeat(X.shape[1], axis=1)
    est = featrs.QuantileTransformer(n_quantiles=25).fit(X)
    out = est.transform(Y)
    assert np.all((out >= 0.0) & (out <= 1.0))
    for j in range(Y.shape[1]):
        order = np.argsort(Y[:, j], kind="stable")
        assert np.all(np.diff(out[order, j]) >= -1e-12)


@settings(max_examples=60, deadline=None)
@given(matrices)
def test_property_winsorizer_bounded_and_idempotent(X: np.ndarray) -> None:
    est = featrs.Winsorizer(quantiles=(0.1, 0.9)).fit(X)
    out = est.transform(X)
    lo, hi = np.quantile(X, [0.1, 0.9], axis=0)
    assert np.all(out >= np.minimum(lo, hi) - 1e-9)
    assert np.all(out <= np.maximum(lo, hi) + 1e-9)
    np.testing.assert_array_equal(est.transform(out), out)


@settings(max_examples=60, deadline=None)
@given(matrices, st.integers(2, 8))
def test_property_kbins_ordinal_in_range(X: np.ndarray, n_bins: int) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = featrs.KBinsDiscretizer(n_bins=n_bins, strategy="quantile").fit(X)
    out = est.transform(X * 2)
    assert np.all(out >= 0)
    assert np.all(out <= est.n_bins_ - 1)
    np.testing.assert_array_equal(out, np.round(out))


@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, st.tuples(st.integers(1, 30), st.integers(1, 4)), elements=finite))
def test_property_normalizer_unit_norm(X: np.ndarray) -> None:
    out = featrs.Normalizer().fit_transform(X)
    norms = np.linalg.norm(out, axis=1)
    zero = np.all(X == 0, axis=1)
    np.testing.assert_allclose(norms[~zero], 1.0, rtol=1e-9)
    np.testing.assert_array_equal(out[zero], 0.0)


@settings(max_examples=60, deadline=None)
@given(
    arrays(
        np.float64,
        st.tuples(st.integers(1, 30), st.integers(1, 3)),
        elements=st.floats(min_value=1e-3, max_value=1e6),
    )
)
def test_property_log_inverse_round_trip(X: np.ndarray) -> None:
    for method in ("log", "log1p", "log2", "log10"):
        est = featrs.LogTransformer(method=method).fit(X)
        np.testing.assert_allclose(est.inverse_transform(est.transform(X)), X, rtol=1e-12)
