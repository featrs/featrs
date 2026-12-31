"""Feature selectors: parity with scikit-learn, edge cases, properties."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn import feature_selection as skfs

import featrs
from featrs.exceptions import (
    ComputationError,
    InvalidInputError,
    InvalidParameterError,
    NotFittedError,
)


@pytest.fixture
def classification(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = 300
    y = rng.integers(0, 3, n).astype(np.float64)
    X = np.column_stack(
        [
            y * 1.0 + rng.normal(0, 1, n),
            y * 0.2 + rng.normal(0, 1, n),
            rng.normal(0, 1, n),
            y * 3.0 + rng.normal(0, 1, n),
            rng.uniform(-1, 1, n),
            y * 0.5 + rng.normal(0, 1, n),
        ]
    )
    return X, y


@pytest.fixture
def regression(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = 300
    X = rng.normal(0, 1, (n, 6))
    y = 3 * X[:, 0] - 1.0 * X[:, 3] + 0.3 * X[:, 5] + rng.normal(0, 1, n)
    return X, y


# ---------------------------------------------------------------------------
# VarianceThreshold
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0, 2.0])
def test_variance_threshold_parity(threshold: float, rng: np.random.Generator) -> None:
    X = np.column_stack(
        [
            np.full(50, 4.0),
            rng.normal(0, 0.5, 50),
            rng.normal(0, 1.2, 50),
            rng.normal(0, 3, 50),
            # Population variance exactly 1.0: removed at threshold=1 (strict).
            np.tile([0.0, 2.0], 25),
        ]
    )
    ours = featrs.VarianceThreshold(threshold=threshold).fit(X)
    theirs = skfs.VarianceThreshold(threshold=threshold).fit(X)
    np.testing.assert_array_equal(ours.get_support(), theirs.get_support())
    np.testing.assert_array_equal(ours.transform(X), theirs.transform(X))


def test_variance_threshold_keeps_strictly_above() -> None:
    df = pl.DataFrame({"exact": [0.0, 2.0, 0.0, 2.0], "above": [0.0, 2.1, 0.0, 2.1]})
    out = featrs.VarianceThreshold(threshold=1.0).fit_transform(df)
    assert out.columns == ["above"]


def test_variance_threshold_nan_is_missing_like_sklearn(rng: np.random.Generator) -> None:
    X = rng.normal(0, 1, (80, 4))
    X[:, 3] = 7.0
    X[rng.random(X.shape) < 0.1] = np.nan
    ours = featrs.VarianceThreshold(threshold=0.8).fit(X)
    theirs = skfs.VarianceThreshold(threshold=0.8).fit(X)
    np.testing.assert_array_equal(ours.get_support(), theirs.get_support())


def test_variance_threshold_drops_non_float_columns() -> None:
    # Documented difference: only Float64 columns are scored and kept.
    df = pl.DataFrame({"x": [1.0, 2.0, 4.0], "n": [1, 2, 3], "s": ["a", "b", "c"]})
    out = featrs.VarianceThreshold().fit_transform(df)
    assert out.columns == ["x"]


def test_variance_threshold_all_removed_raises() -> None:
    with pytest.raises(InvalidInputError, match="no features meet"):
        featrs.VarianceThreshold().fit(pl.DataFrame({"a": [1.0, 1.0], "b": [2.0, 2.0]}))


@pytest.mark.parametrize("threshold", [-0.1, float("nan"), float("inf")])
def test_variance_threshold_invalid_threshold(threshold: float) -> None:
    est = featrs.VarianceThreshold(threshold=threshold)  # no validation in __init__
    with pytest.raises(InvalidParameterError, match="threshold"):
        est.fit(np.ones((3, 2)))


def test_variance_threshold_transform_checks_schema() -> None:
    est = featrs.VarianceThreshold().fit(pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 5.0]}))
    with pytest.raises(InvalidInputError, match="Missing column 'a'"):
        est.transform(pl.DataFrame({"b": [1.0]}))
    with pytest.raises(InvalidInputError, match="Dtype mismatch"):
        est.transform(pl.DataFrame({"a": [1], "b": [1.0]}))


# ---------------------------------------------------------------------------
# ConstantColumnRemover / DuplicateColumnRemover
# ---------------------------------------------------------------------------


def test_constant_column_remover_any_dtype() -> None:
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "c_float": [1.0, 1.0, 1.0],
            "c_str": ["a", "a", "a"],
            "s": ["a", "b", "a"],
            "c_bool": [True, True, True],
            "i": [1, 1, 2],
        }
    )
    out = featrs.ConstantColumnRemover().fit_transform(df)
    assert out.columns == ["x", "s", "i"]


def test_constant_column_remover_nulls() -> None:
    df = pl.DataFrame(
        {"x": [1.0, 2.0, 3.0], "one_and_null": [5.0, None, 5.0], "all_null": [None, None, None]},
        schema_overrides={"all_null": pl.Float64},
    )
    assert featrs.ConstantColumnRemover().fit_transform(df).columns == ["x"]
    out = featrs.ConstantColumnRemover(ignore_nulls=False).fit_transform(df)
    assert out.columns == ["x", "one_and_null", "all_null"]


def test_constant_column_remover_polars_nan_is_a_value() -> None:
    df = pl.DataFrame({"nan_nan": [np.nan, np.nan], "nan_one": [np.nan, 1.0]})
    assert featrs.ConstantColumnRemover().fit_transform(df).columns == ["nan_one"]


def test_constant_column_remover_all_constant_raises() -> None:
    with pytest.raises(InvalidInputError, match="constant"):
        featrs.ConstantColumnRemover().fit(pl.DataFrame({"a": [1, 1], "b": ["x", "x"]}))


def test_constant_column_remover_numpy_matches_variance_zero(rng: np.random.Generator) -> None:
    X = rng.normal(0, 1, (20, 4))
    X[:, 1] = 3.0
    out = featrs.ConstantColumnRemover().fit_transform(X)
    np.testing.assert_array_equal(out, skfs.VarianceThreshold().fit_transform(X))


def test_duplicate_column_remover() -> None:
    df = pl.DataFrame(
        {
            "a": [1.0, 2.0, 3.0],
            "b": [1.0, 2.0, 3.0],
            "a_int": [1, 2, 3],  # different dtype: never a duplicate
            "s": ["x", "y", "z"],
            "s2": ["x", "y", "z"],
            "c": [3.0, 2.0, 1.0],
        }
    )
    est = featrs.DuplicateColumnRemover().fit(df)
    assert est.transform(df).columns == ["a", "a_int", "s", "c"]
    np.testing.assert_array_equal(est.get_support(), [True, False, True, True, False, True])
    np.testing.assert_array_equal(est.get_support(indices=True), [0, 2, 3, 5])


def test_duplicate_column_remover_consider_nulls() -> None:
    df = pl.DataFrame({"a": [1.0, None, 3.0], "b": [1.0, 2.0, 3.0]})
    assert featrs.DuplicateColumnRemover().fit_transform(df).columns == ["a", "b"]
    assert featrs.DuplicateColumnRemover(consider_nulls=True).fit_transform(df).columns == ["a"]


def test_removers_missing_column_at_transform() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 3.0]})
    for est in (featrs.ConstantColumnRemover(), featrs.DuplicateColumnRemover()):
        est.fit(df)
        with pytest.raises(InvalidInputError, match="not found"):
            est.transform(pl.DataFrame({"b": [1.0]}))


# ---------------------------------------------------------------------------
# SelectKBest / SelectPercentile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("score_func", "sk_func", "data"),
    [
        ("f_classif", skfs.f_classif, "classification"),
        ("f_regression", skfs.f_regression, "regression"),
    ],
)
@pytest.mark.parametrize("k", [1, 3, 5])
def test_select_k_best_parity(score_func, sk_func, data, k, request) -> None:
    X, y = request.getfixturevalue(data)
    ours = featrs.SelectKBest(score_func=score_func, k=k).fit(X, y)
    theirs = skfs.SelectKBest(sk_func, k=k).fit(X, y)
    np.testing.assert_allclose(ours.scores_, theirs.scores_, rtol=1e-9)
    np.testing.assert_array_equal(ours.get_support(), theirs.get_support())
    np.testing.assert_allclose(ours.transform(X), theirs.transform(X), rtol=0)
    np.testing.assert_array_equal(ours.get_feature_names_out(), theirs.get_feature_names_out())


def test_select_k_best_all_and_large_k(classification) -> None:
    X, y = classification
    assert featrs.SelectKBest(k="all").fit_transform(X, y).shape == X.shape
    # featrs keeps every feature for k > n_features; scikit-learn raises.
    assert featrs.SelectKBest(k=100).fit_transform(X, y).shape == X.shape


def test_select_k_best_constant_feature_scores_zero() -> None:
    # Documented difference: scikit-learn's f_classif gives nan.
    X = np.column_stack([[1.0, 2, 3, 4, 5, 6], np.ones(6)])
    y = np.array([0.0, 0, 0, 1, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sklearn warns about the constant feature
        assert np.isnan(skfs.f_classif(X, y)[0][1])
    assert featrs.SelectKBest(k=1).fit(X, y).scores_[1] == 0.0


def test_select_k_best_perfect_separation_is_inf() -> None:
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert featrs.SelectKBest(k=1).fit(X, y).scores_[0] == np.inf


def test_select_k_best_scores_skip_non_float_columns() -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 5.0, 6.0], "n": [1, 2, 3, 4], "z": [0.0, 1.0, 0.0, 1.0]})
    est = featrs.SelectKBest(k="all").fit(df, [0, 0, 1, 1])
    assert np.isnan(est.scores_[1])
    assert list(est.get_feature_names_out()) == ["x", "z"]


def test_select_k_best_nulls_excluded_per_feature(rng: np.random.Generator) -> None:
    X = rng.normal(0, 1, (60, 2))
    y = (rng.random(60) > 0.5).astype(float)
    X[:, 0] += 2 * y
    Xn = X.copy()
    Xn[:5, 1] = np.nan
    ours = featrs.SelectKBest(k="all").fit(Xn, y).scores_
    keep = ~np.isnan(Xn[:, 1])
    np.testing.assert_allclose(ours[1], skfs.f_classif(X[keep, 1:], y[keep])[0][0], rtol=1e-9)
    np.testing.assert_allclose(ours[0], skfs.f_classif(X[:, :1], y)[0][0], rtol=1e-9)


@pytest.mark.parametrize("percentile", [10, 34, 50, 100])
def test_select_percentile_parity(percentile: float, regression) -> None:
    X, y = regression
    ours = featrs.SelectPercentile(score_func="f_regression", percentile=percentile).fit(X, y)
    theirs = skfs.SelectPercentile(skfs.f_regression, percentile=percentile).fit(X, y)
    np.testing.assert_allclose(ours.scores_, theirs.scores_, rtol=1e-9)
    # With distinct scores both keep ceil(percentile * n / 100) features
    # (scikit-learn keeps scores above the (100 - percentile)th percentile).
    n_keep = int(np.ceil(percentile * X.shape[1] / 100))
    assert ours.get_support().sum() == n_keep
    top = set(np.argsort(-theirs.scores_)[:n_keep])
    assert set(ours.get_support(indices=True)) == top


@pytest.mark.parametrize("kind", ["numpy", "pandas", "polars"])
@pytest.mark.parametrize(
    "make",
    [
        lambda: featrs.SelectKBest(k=3),
        lambda: featrs.SelectPercentile(percentile=50),
        lambda: featrs.MutualInformationSelector(k=3),
    ],
)
def test_score_selectors_output_matches_the_support_mask(make, kind, classification) -> None:
    # The top feature (x3) comes after weaker selected ones, so a score-ordered
    # output would not match the mask over the input (#687).
    X, y = classification
    names = [f"x{i}" for i in range(X.shape[1])]
    data = {
        "numpy": X,
        "pandas": pd.DataFrame(X, columns=names),
        "polars": pl.DataFrame(X, schema=names),
    }[kind]
    est = make().fit(data, y)
    support = est.get_support()
    out = np.asarray(est.transform(data))
    np.testing.assert_array_equal(out, X[:, support])
    np.testing.assert_array_equal(est.get_feature_names_out(), np.array(names)[support])


def test_select_percentile_keeps_at_least_one(classification) -> None:
    X, y = classification
    assert featrs.SelectPercentile(percentile=1).fit_transform(X, y).shape[1] == 1


@pytest.mark.parametrize("percentile", [0, -5, 100.5, float("nan")])
def test_select_percentile_invalid(percentile: float, classification) -> None:
    X, y = classification
    with pytest.raises(InvalidParameterError, match="percentile"):
        featrs.SelectPercentile(percentile=percentile).fit(X, y)


@pytest.mark.parametrize(
    "est",
    [
        featrs.SelectKBest(k=0),
        featrs.SelectKBest(k=-1),
        featrs.SelectKBest(k="most"),  # type: ignore[arg-type]
        featrs.SelectKBest(score_func="chi2"),  # type: ignore[arg-type]
        featrs.SelectPercentile(score_func="mutual_info"),  # type: ignore[arg-type]
        featrs.MutualInformationSelector(k=0),
        featrs.MutualInformationSelector(n_neighbors=0),
        featrs.MutualInformationSelector(task="ranking"),  # type: ignore[arg-type]
    ],
    ids=repr,
)
def test_supervised_invalid_params(est, classification) -> None:
    X, y = classification
    with pytest.raises(InvalidParameterError):
        est.fit(X, y)


@pytest.mark.parametrize(
    "make",
    [
        lambda: featrs.SelectKBest(k=2),
        lambda: featrs.SelectPercentile(percentile=50),
        lambda: featrs.MutualInformationSelector(k=2),
    ],
)
def test_supervised_target_errors(make, classification) -> None:
    X, y = classification
    with pytest.raises(InvalidInputError, match="requires y"):
        make().fit(X)
    with pytest.raises(InvalidInputError, match="inconsistent numbers of samples"):
        make().fit(X, y[:-1])
    # class names score as their indices (#692)
    names = make().fit(X, np.where(y > 0, "pos", "neg"))
    numeric = make().fit(X, (y > 0).astype(float))
    np.testing.assert_allclose(names.scores_, numeric.scores_, rtol=1e-12)


@pytest.mark.parametrize(
    "make",
    [
        featrs.SelectKBest,
        featrs.SelectPercentile,
        featrs.MutualInformationSelector,
    ],
)
@pytest.mark.parametrize(
    ("make_target", "nullable"),
    [
        pytest.param(lambda y: np.array(y, dtype=np.int64), False, id="numpy"),
        pytest.param(lambda y: np.array(y, dtype=object), True, id="numpy-object"),
        pytest.param(pl.Series, True, id="polars-series"),
        pytest.param(lambda y: pl.Series(y).to_frame(), True, id="polars-frame"),
        pytest.param(lambda y: pd.Series(y, dtype="Int64"), True, id="pandas-series"),
        pytest.param(lambda y: pd.Series(y, dtype="Int64").to_frame(), True, id="pandas-frame"),
        pytest.param(lambda y: pd.array(y, dtype="Int64"), True, id="pandas-integer-array"),
        pytest.param(lambda y: pd.Index(y, dtype="Int64"), True, id="pandas-integer-index"),
        pytest.param(pd.Categorical, True, id="pandas-categorical"),
        pytest.param(
            lambda y: pd.Categorical(pd.array(y, dtype="Int64")),
            True,
            id="pandas-nullable-categorical",
        ),
        pytest.param(pa.array, True, id="pyarrow-array"),
        pytest.param(lambda y: pa.chunked_array([y[:4], y[4:]]), True, id="pyarrow-chunked"),
        pytest.param(
            lambda y: pl.Series(y, dtype=pl.Int64).cast(pl.Decimal(20, 0)),
            True,
            id="polars-decimal",
        ),
    ],
)
def test_classification_preserves_large_integer_labels(make, make_target, nullable) -> None:
    X = np.array([0.0, 0.1, 0.3, 0.2, 5.0, 5.1, 5.6, 5.4, 2.5, 2.6])[:, None]
    labels = [2**53 + 1] * 4 + [2**53] * 4
    expected = make().fit(X[:8], [1.0] * 4 + [0.0] * 4).scores_
    y = make_target([*labels, None, None] if nullable else labels)
    actual = make().fit(X[: len(y)], y).scores_
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "make",
    [
        lambda: featrs.SelectKBest(k=2, score_func="f_regression"),
        lambda: featrs.SelectPercentile(percentile=50, score_func="f_regression"),
        lambda: featrs.MutualInformationSelector(k=2, task="regression"),
    ],
)
def test_regression_targets_must_be_numeric(make, classification) -> None:
    X, y = classification
    with pytest.raises(InvalidInputError, match="expected Float64"):
        make().fit(X, np.where(y > 0, "pos", "neg"))


def test_f_classif_single_class_rejected() -> None:
    with pytest.raises(InvalidInputError, match="1 unique class"):
        featrs.SelectKBest(k=1).fit(np.arange(6.0).reshape(3, 2), [1, 1, 1])


@pytest.mark.parametrize(
    "make",
    [
        lambda: featrs.SelectKBest(k=1),
        lambda: featrs.SelectPercentile(percentile=50),
        lambda: featrs.MutualInformationSelector(k=1),
    ],
)
def test_supervised_missing_column_at_transform(make) -> None:
    df = pl.DataFrame({"a": [0.0, 0.1, 1.0, 1.1, 2.0, 2.2], "b": [3.0, 1.0, 2.0, 5.0, 4.0, 0.0]})
    est = make().fit(df, [0, 0, 1, 1, 2, 2])
    # featrs reports a selected column missing at transform as a
    # ComputationError for the score-based selectors (and InvalidInputError
    # for VarianceThreshold and the removers).
    with pytest.raises(ComputationError, match='"a" not found'):
        est.transform(df.select("b"))


def test_scores_unfitted_raises() -> None:
    est = featrs.SelectKBest()
    with pytest.raises(NotFittedError):
        _ = est.scores_
    assert not hasattr(est, "scores_")


def test_refit_with_new_data_and_params(classification, regression) -> None:
    X, y = classification
    est = featrs.SelectKBest(k=2).fit(X, y)
    first = est.get_support(indices=True)
    Xr, yr = regression
    est.set_params(score_func="f_regression", k=3).fit(Xr, yr)
    assert est.transform(Xr).shape == (Xr.shape[0], 3)
    assert {0, 3} <= set(est.get_support(indices=True))
    assert len(first) == 2


def test_select_k_best_pandas_target(classification) -> None:
    X, y = classification
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    out = featrs.SelectKBest(k=2).fit_transform(df, pd.Series(y))
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["f0", "f3"]  # input order


# ---------------------------------------------------------------------------
# MutualInformationSelector
# ---------------------------------------------------------------------------


def test_mutual_information_classification_ranking(classification) -> None:
    X, y = classification
    ours = featrs.MutualInformationSelector(k="all").fit(X, y).scores_
    theirs = skfs.mutual_info_classif(X, y, n_neighbors=3, random_state=0)
    # Documented: different scaling and no jitter, so scores differ; the
    # informative features rank the same, and the scores agree loosely.
    assert set(np.argsort(-ours)[:2]) == set(np.argsort(-theirs)[:2]) == {0, 3}
    np.testing.assert_allclose(ours, theirs, atol=0.05)


def test_mutual_information_regression_ranking(regression) -> None:
    X, y = regression
    ours = featrs.MutualInformationSelector(k=2, task="regression").fit(X, y)
    theirs = skfs.mutual_info_regression(X, y, n_neighbors=3, random_state=0)
    assert set(ours.get_support(indices=True)) == set(np.argsort(-theirs)[:2]) == {0, 3}
    np.testing.assert_allclose(ours.scores_, theirs, atol=0.1)
    assert np.all(ours.scores_ >= 0)


def test_mutual_information_detects_nonlinear_dependency(rng: np.random.Generator) -> None:
    x = rng.uniform(-3, 3, 400)
    noise = rng.uniform(-3, 3, 400)
    y = x**2 + rng.normal(0, 0.1, 400)
    X = np.column_stack([noise, x])
    # The Pearson-based f_regression misses y = x^2; mutual information finds it.
    assert featrs.MutualInformationSelector(k=1, task="regression").fit(X, y).get_support()[1]


def test_mutual_information_is_deterministic(classification) -> None:
    X, y = classification
    a = featrs.MutualInformationSelector(k="all").fit(X, y).scores_
    b = featrs.MutualInformationSelector(k="all").fit(X[::-1], y[::-1]).scores_
    np.testing.assert_allclose(a, b, rtol=1e-12)


# ---------------------------------------------------------------------------
# CorrelationThreshold
# ---------------------------------------------------------------------------


def _greedy_reference(df: pd.DataFrame, threshold: float, method: str) -> list[str]:
    corr = df.corr(method=method).abs().fillna(0.0)
    kept: list[str] = []
    for c in df.columns:
        if all(corr.loc[c, k] < threshold for k in kept):
            kept.append(c)
    return kept


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("threshold", [0.3, 0.8, 0.95])
def test_correlation_threshold_matches_pandas(method, threshold, rng) -> None:
    n = 200
    a = rng.normal(0, 1, n)
    b = rng.normal(0, 1, n)
    pdf = pd.DataFrame(
        {
            "a": a,
            "a_near": a + rng.normal(0, 0.2, n),
            "b": b,
            "a_cubed": a**3,
            "mix": a + b,
            "noise": rng.normal(0, 1, n),
        }
    )
    est = featrs.CorrelationThreshold(threshold=threshold, method=method)
    out = est.fit_transform(pl.from_pandas(pdf))
    assert out.columns == _greedy_reference(pdf, threshold, method)


def test_correlation_threshold_constant_column_kept() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "c": [5.0] * 4})
    assert featrs.CorrelationThreshold(threshold=0.5).fit_transform(df).columns == ["a", "c"]


@pytest.mark.parametrize("threshold", [-0.1, 1.5, float("nan")])
def test_correlation_threshold_invalid(threshold: float) -> None:
    with pytest.raises(InvalidParameterError, match="threshold"):
        featrs.CorrelationThreshold(threshold=threshold).fit(np.eye(3))
    with pytest.raises(InvalidParameterError, match="method"):
        featrs.CorrelationThreshold(method="kendall").fit(np.eye(3))  # type: ignore[arg-type]


def test_no_float_columns_is_invalid_input() -> None:
    df = pl.DataFrame({"s": ["a", "b", "c"], "n": [1, 2, 3]})
    with pytest.raises(InvalidInputError, match="no Float64 columns"):
        featrs.CorrelationThreshold().fit(df)
    with pytest.raises(InvalidInputError, match="no f64 columns"):
        featrs.SelectKBest().fit(df, [0, 1, 0])


@pytest.mark.parametrize(
    "est",
    [
        featrs.VarianceThreshold(),
        featrs.ConstantColumnRemover(),
        featrs.DuplicateColumnRemover(),
        featrs.CorrelationThreshold(),
    ],
    ids=repr,
)
def test_empty_frames_rejected(est) -> None:
    with pytest.raises(InvalidInputError, match="0 sample"):
        est.fit(pl.DataFrame({"a": []}, schema={"a": pl.Float64}))
    with pytest.raises(InvalidInputError, match="0 feature"):
        est.fit(np.empty((3, 0)))


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

_values = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False)
_matrices = arrays(np.float64, st.tuples(st.integers(4, 30), st.integers(1, 6)), elements=_values)


def _is_ordered_subset(out: list[str], names: list[str]) -> bool:
    positions = [names.index(n) for n in out]
    return positions == sorted(positions) and len(set(out)) == len(out)


@settings(max_examples=60, deadline=None)
@given(X=_matrices, threshold=st.sampled_from([0.0, 0.5, 0.99]))
def test_property_unsupervised_selectors_keep_input_order(X: np.ndarray, threshold) -> None:
    names = [f"x{i}" for i in range(X.shape[1])]
    for est in (
        featrs.CorrelationThreshold(threshold=threshold),
        featrs.DuplicateColumnRemover(),
    ):
        out = list(est.fit(X).get_feature_names_out())
        assert _is_ordered_subset(out, names)
        np.testing.assert_array_equal(est.transform(X), X[:, est.get_support()])
    if np.ptp(X, axis=0).max() > 0:
        vt = featrs.VarianceThreshold().fit(X)
        assert _is_ordered_subset(list(vt.get_feature_names_out()), names)
        np.testing.assert_array_equal(vt.get_support(), np.ptp(X, axis=0) > 0)


@settings(max_examples=60, deadline=None)
@given(X=_matrices, k=st.integers(1, 8), seed=st.integers(0, 2**16))
def test_property_select_k_best_keeps_top_scores_in_input_order(
    X: np.ndarray, k: int, seed: int
) -> None:
    y = np.random.default_rng(seed).normal(0, 1, X.shape[0])
    est = featrs.SelectKBest(score_func="f_regression", k=k).fit(X, y)
    out = list(est.get_feature_names_out())
    assert len(out) == min(k, X.shape[1])
    positions = [int(n[1:]) for n in out]
    assert positions == sorted(positions)  # input order
    scores = est.scores_[positions]
    unselected = np.delete(est.scores_, [int(n[1:]) for n in out])
    assert unselected.size == 0 or unselected.max() <= scores.min()
