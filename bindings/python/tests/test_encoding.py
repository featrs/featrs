"""Encoders: parity with scikit-learn / reference implementations, edge cases,
properties."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal
from sklearn import preprocessing as skp
from sklearn.feature_extraction import FeatureHasher as SkFeatureHasher
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

import featrs
from featrs.exceptions import InvalidInputError, InvalidParameterError, NotFittedError

CITIES = ["Delhi", "Mumbai", "Pune", "Chennai", "Kolkata", "Zürich", "東京"]


@pytest.fixture
def frame(rng) -> pl.DataFrame:
    n = 300
    return pl.DataFrame(
        {
            "city": rng.choice(CITIES, n).tolist(),
            "plan": rng.choice(["basic", "pro", "enterprise"], n, p=[0.6, 0.3, 0.1]).tolist(),
            "age": rng.normal(40, 10, n),
        }
    )


@pytest.fixture
def target(rng) -> np.ndarray:
    return rng.normal(50, 20, 300)


# ---------------------------------------------------------------------------
# OneHotEncoder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (featrs.OneHotEncoder(), skp.OneHotEncoder(sparse_output=False)),
        (
            featrs.OneHotEncoder(drop_first=True),
            skp.OneHotEncoder(sparse_output=False, drop="first"),
        ),
        (
            featrs.OneHotEncoder(handle_unknown="ignore"),
            skp.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
        ),
    ],
    ids=["default", "drop_first", "ignore"],
)
def test_one_hot_parity_with_sklearn(ours, theirs, frame) -> None:
    train = frame.select("city", "plan")
    test = train.head(50)
    if ours.handle_unknown == "ignore":
        test = test.with_columns(
            pl.when(pl.int_range(50) % 7 == 0)
            .then(pl.lit("Paris"))
            .otherwise(pl.col("city"))
            .alias("city")
        )
    ours.fit(train)
    theirs.fit(train.to_pandas())
    out = ours.transform(test)
    np.testing.assert_array_equal(out.to_numpy(), theirs.transform(test.to_pandas()))
    assert out.columns == list(theirs.get_feature_names_out())
    assert out.columns == list(ours.get_feature_names_out())
    assert set(out.dtypes) == {pl.Float64}


def _assert_same_categories(ours, theirs) -> None:
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        assert a.dtype == object
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (featrs.OneHotEncoder(), skp.OneHotEncoder()),
        (featrs.OneHotEncoder(drop_first=True), skp.OneHotEncoder(drop="first")),
        (featrs.OrdinalEncoder(), skp.OrdinalEncoder()),
    ],
    ids=["one_hot", "one_hot_drop_first", "ordinal"],
)
def test_categories_match_sklearn(ours, theirs, frame) -> None:
    train = frame.select("plan", "city")
    ours.fit(train)
    theirs.fit(train.to_pandas())
    _assert_same_categories(ours.categories_, theirs.categories_)
    _assert_same_categories(pickle.loads(pickle.dumps(ours)).categories_, ours.categories_)


def test_categories_are_empty_for_columns_without_any() -> None:
    df = pl.DataFrame(
        {"x": [1.0, 2.0], "none": [None, None], "c": ["b", "a"]},
        schema_overrides={"none": pl.String},
    )
    one_hot = featrs.OneHotEncoder().fit(df)
    _assert_same_categories(one_hot.categories_, [[], [], ["a", "b"]])
    ordinal = featrs.OrdinalEncoder().fit(df.drop("x"))
    _assert_same_categories(ordinal.categories_, [[], ["a", "b"]])


def test_label_encoder_classes_match_sklearn(frame) -> None:
    ours = featrs.LabelEncoder().fit(frame.select("city"))
    theirs = skp.LabelEncoder().fit(frame["city"].to_numpy())
    np.testing.assert_array_equal(ours.classes_, theirs.classes_)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(ours)).classes_, ours.classes_)


@pytest.mark.parametrize(
    ("cls", "attribute"),
    [
        (featrs.OneHotEncoder, "categories_"),
        (featrs.OrdinalEncoder, "categories_"),
        (featrs.LabelEncoder, "classes_"),
    ],
)
def test_fitted_attributes_need_fit(cls, attribute) -> None:
    est = cls()
    assert not hasattr(est, attribute)
    with pytest.raises(NotFittedError):
        getattr(est, attribute)


def test_one_hot_unknown_error_vs_ignore() -> None:
    train = pl.DataFrame({"color": ["red", "blue", "red"]})
    unseen = pl.DataFrame({"color": ["red", "mauve"]})
    with pytest.raises(InvalidInputError, match="mauve"):
        featrs.OneHotEncoder().fit(train).transform(unseen)
    out = featrs.OneHotEncoder(handle_unknown="ignore").fit(train).transform(unseen)
    assert out.rows() == [(0.0, 1.0), (0.0, 0.0)]


def test_one_hot_nulls_are_all_zero_rows_and_ignore_non_strings() -> None:
    df = pl.DataFrame({"c": ["a", None, "b"], "x": [1.0, 2.0, 3.0]})
    enc = featrs.OneHotEncoder().fit(df)
    out = enc.transform(df)
    assert out.columns == ["c_a", "c_b"]
    assert out.rows() == [(1.0, 0.0), (0.0, 0.0), (0.0, 1.0)]


def test_one_hot_single_category_and_drop_first() -> None:
    df = pl.DataFrame({"c": ["only", "only"], "d": ["x", "y"]})
    assert featrs.OneHotEncoder().fit_transform(df).columns == ["c_only", "d_x", "d_y"]
    # A single-category column has nothing left after dropping its first category.
    assert featrs.OneHotEncoder(drop_first=True).fit_transform(df).columns == ["d_y"]


def test_one_hot_requires_a_string_column() -> None:
    with pytest.raises(InvalidInputError, match="no string columns"):
        featrs.OneHotEncoder().fit(pl.DataFrame({"x": [1.0, 2.0]}))


def test_one_hot_output_budget() -> None:
    df = pl.DataFrame({"c": [str(i) for i in range(100)]})
    with pytest.raises(InvalidInputError, match="max_output_cells"):
        featrs.OneHotEncoder(max_output_cells=99).fit(df).transform(df)
    with pytest.raises(InvalidParameterError):
        featrs.OneHotEncoder(max_output_cells=0).fit(df)


def test_one_hot_numpy_input_encodes_text_of_values() -> None:
    arr = np.array([["a", 1], ["b", 2], ["a", 1]], dtype=object)
    enc = featrs.OneHotEncoder().fit(arr)
    assert list(enc.get_feature_names_out()) == ["x0_a", "x0_b", "x1_1", "x1_2"]
    np.testing.assert_array_equal(enc.transform(arr)[:, :2], [[1, 0], [0, 1], [1, 0]])


def test_unicode_categories(frame) -> None:
    enc = featrs.OneHotEncoder().fit(frame.select("city"))
    assert "city_東京" in enc.get_feature_names_out()
    assert "city_Zürich" in enc.get_feature_names_out()


# ---------------------------------------------------------------------------
# OrdinalEncoder and LabelEncoder
# ---------------------------------------------------------------------------


def test_ordinal_parity_with_sklearn(frame) -> None:
    X = frame.select("city", "plan")
    ours = featrs.OrdinalEncoder().fit(X)
    theirs = skp.OrdinalEncoder().fit(X.to_pandas())
    out = ours.transform(X)
    assert set(out.dtypes) == {pl.UInt32}
    np.testing.assert_array_equal(out.to_numpy(), theirs.transform(X.to_pandas()))


def test_ordinal_ignore_matches_sklearn_use_encoded_value_nan() -> None:
    train = pl.DataFrame({"c": ["b", "a", "c"]})
    test = pl.DataFrame({"c": ["c", "zzz", "a"]})
    ours = featrs.OrdinalEncoder(handle_unknown="ignore").fit(train).transform(test)
    theirs = (
        skp.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        .fit(train.to_pandas())
        .transform(test.to_pandas())
    )
    assert ours["c"].to_list() == [2, None, 0]
    np.testing.assert_array_equal(ours.to_numpy().astype(float), theirs)
    with pytest.raises(InvalidInputError, match="zzz"):
        featrs.OrdinalEncoder().fit(train).transform(test)


def test_ordinal_rejects_non_string_columns_and_keeps_nulls() -> None:
    with pytest.raises(InvalidInputError, match="String"):
        featrs.OrdinalEncoder().fit(pl.DataFrame({"c": ["a"], "x": [1.0]}))
    out = featrs.OrdinalEncoder().fit_transform(pl.DataFrame({"c": ["b", None, "a"]}))
    assert out["c"].to_list() == [1, None, 0]


def test_label_encoder_matches_sklearn_on_its_single_column(frame) -> None:
    ours = featrs.LabelEncoder().fit_transform(frame.select("city"))
    theirs = skp.LabelEncoder().fit_transform(frame["city"].to_numpy())
    np.testing.assert_array_equal(ours["city"].to_numpy(), theirs)


def test_label_encoder_is_bound_to_its_fitted_column() -> None:
    enc = featrs.LabelEncoder().fit(pl.DataFrame({"label": ["b", "a", "b"]}))
    assert enc.transform(pl.DataFrame({"label": ["a", None]}))["label"].to_list() == [0, None]
    with pytest.raises(InvalidInputError, match="label"):
        enc.transform(pl.DataFrame({"other": ["a"]}))
    with pytest.raises(InvalidInputError, match="single column"):
        featrs.LabelEncoder().fit(pl.DataFrame({"a": ["x"], "b": ["y"]}))
    with pytest.raises(InvalidInputError, match="'c'"):
        enc.transform(pl.DataFrame({"label": ["c"]}))
    ignoring = featrs.LabelEncoder(handle_unknown="ignore").fit(pl.DataFrame({"label": ["a"]}))
    assert ignoring.transform(pl.DataFrame({"label": ["c"]}))["label"].to_list() == [None]


def test_label_encoder_accepts_a_one_column_array() -> None:
    out = featrs.LabelEncoder().fit_transform(np.array([["dog"], ["cat"], ["dog"]]))
    np.testing.assert_array_equal(out.ravel(), [1, 0, 1])


# ---------------------------------------------------------------------------
# Count / frequency / binary
# ---------------------------------------------------------------------------


def test_count_and_frequency_match_pandas_value_counts(frame) -> None:
    X = frame.with_columns(
        pl.when(pl.int_range(pl.len()) % 11 == 0).then(None).otherwise(pl.col("city")).alias("city")
    )
    counts = featrs.CountEncoder().fit_transform(X)
    freqs = featrs.FrequencyEncoder().fit_transform(X)
    assert counts.columns == ["city", "plan"] == freqs.columns
    assert counts.dtypes == [pl.UInt32, pl.UInt32]
    for col in ("city", "plan"):
        s = X[col].to_pandas()
        expected_counts = s.map(s.value_counts())
        expected_freqs = s.map(s.value_counts(normalize=True))
        np.testing.assert_array_equal(counts[col].to_numpy(), expected_counts.to_numpy())
        np.testing.assert_allclose(freqs[col].to_numpy(), expected_freqs.to_numpy(), rtol=1e-15)
    assert counts["city"].null_count() == X["city"].null_count()


def test_count_and_frequency_unseen_is_zero() -> None:
    train = pl.DataFrame({"c": ["a", "a", "b"]})
    test = pl.DataFrame({"c": ["a", "new"]})
    assert featrs.CountEncoder().fit(train).transform(test)["c"].to_list() == [2, 0]
    assert featrs.FrequencyEncoder().fit(train).transform(test)["c"].to_list() == [2 / 3, 0.0]


def test_binary_bits_reconstruct_the_ordinal_code(frame) -> None:
    X = frame.select("city", "plan", "age")
    out = featrs.BinaryEncoder().fit_transform(X)
    codes = featrs.OrdinalEncoder().fit_transform(X.select("city", "plan"))
    for col, n_cats in (("city", 7), ("plan", 3)):
        bits = [c for c in out.columns if c.startswith(f"{col}_bit_")]
        assert len(bits) == int(np.ceil(np.log2(n_cats)))
        value = sum(out[b].to_numpy().astype(int) << i for i, b in enumerate(bits))
        np.testing.assert_array_equal(value, codes[col].to_numpy())
    # Non-string columns pass through in place.
    assert out.columns[-1] == "age"
    np.testing.assert_array_equal(out["age"].to_numpy(), X["age"].to_numpy())


def test_binary_unseen_and_null_are_null_bits() -> None:
    enc = featrs.BinaryEncoder().fit(pl.DataFrame({"c": ["a", "b", "c"]}))
    out = enc.transform(pl.DataFrame({"c": ["c", "zzz", None]}))
    assert out.rows() == [(0, 1), (None, None), (None, None)]
    single = featrs.BinaryEncoder().fit_transform(pl.DataFrame({"c": ["x", "x"]}))
    assert single.columns == ["c_bit_0"]
    assert single["c_bit_0"].to_list() == [0, 0]


# ---------------------------------------------------------------------------
# TargetEncoder
# ---------------------------------------------------------------------------


def _target_reference(cats: pd.Series, y: np.ndarray, smooth: float) -> pd.Series:
    """featrs' documented formula, with pandas."""
    ok = ~np.isnan(y)
    stats = pd.DataFrame({"c": cats[ok], "y": y[ok]}).groupby("c")["y"].agg(["sum", "count"])
    global_mean = y[ok].mean()
    enc = (stats["sum"] + smooth * global_mean) / (stats["count"] + smooth)
    return cats.map(enc).fillna(global_mean).where(cats.notna())


@pytest.mark.parametrize("smooth", [0.0, 1.0, 10.0])
def test_target_matches_reference_formula(frame, target, smooth) -> None:
    y = target.copy()
    y[::17] = np.nan  # rows with a missing target are left out of every statistic
    out = featrs.TargetEncoder(smooth=smooth).fit_transform(frame, y)
    for col in ("city", "plan"):
        expected = _target_reference(frame[col].to_pandas(), y, smooth)
        np.testing.assert_allclose(out[col].to_numpy(), expected.to_numpy(), rtol=1e-12)
    np.testing.assert_array_equal(out["age"].to_numpy(), frame["age"].to_numpy())


@pytest.mark.parametrize("smooth", [0.5, 1.0, 25.0])
def test_target_matches_sklearn_fit_then_transform(frame, target, smooth) -> None:
    X = frame.select("city", "plan")
    test = pl.DataFrame({"city": ["Pune", "Paris", "東京"], "plan": ["pro", "basic", "free"]})
    ours = featrs.TargetEncoder(smooth=smooth).fit(X, target)
    theirs = skp.TargetEncoder(smooth=smooth, target_type="continuous").fit(X.to_pandas(), target)
    for data in (X, test):  # unseen categories encode as the global target mean in both
        np.testing.assert_allclose(
            ours.transform(data).to_numpy(), theirs.transform(data.to_pandas()), rtol=1e-12
        )


def test_target_fit_transform_is_not_cross_fitted(frame, target) -> None:
    # Documented difference: sklearn's fit_transform cross-fits; featrs does not.
    X = frame.select("city", "plan")
    ours = featrs.TargetEncoder(smooth=1.0)
    np.testing.assert_array_equal(
        ours.fit_transform(X, target).to_numpy(), ours.fit(X, target).transform(X).to_numpy()
    )
    theirs = skp.TargetEncoder(smooth=1.0, target_type="continuous", cv=5)
    cross_fitted = theirs.fit_transform(X.to_pandas(), target)
    assert not np.allclose(cross_fitted, theirs.transform(X.to_pandas()))


def test_target_unseen_is_global_mean_and_nulls_stay_null() -> None:
    X = pl.DataFrame({"c": ["a", "a", "b"]})
    enc = featrs.TargetEncoder(smooth=0.0).fit(X, [1.0, 3.0, 8.0])
    out = enc.transform(pl.DataFrame({"c": ["a", "b", "new", None]}))
    assert out["c"].to_list() == [2.0, 8.0, 4.0, None]


def test_target_requires_numeric_y_and_valid_smooth() -> None:
    X = pl.DataFrame({"c": ["a", "b"]})
    with pytest.raises(InvalidInputError, match="Float64"):
        featrs.TargetEncoder().fit(X, ["yes", "no"])
    with pytest.raises(InvalidInputError, match="requires y"):
        featrs.TargetEncoder().fit(X)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(InvalidParameterError, match="smooth"):
            featrs.TargetEncoder(smooth=bad).fit(X, [1.0, 2.0])
    with pytest.raises(InvalidInputError, match="inconsistent"):
        featrs.TargetEncoder().fit(X, [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# LeaveOneOutEncoder
# ---------------------------------------------------------------------------


def _loo_reference(cats: list[str | None], y: np.ndarray, alpha: float) -> list[float | None]:
    out: list[float | None] = []
    for i, c in enumerate(cats):
        if c is None:
            out.append(None)
            continue
        others = [j for j in range(len(cats)) if j != i and not np.isnan(y[j])]
        same = [j for j in others if cats[j] == c]
        prior = float(np.mean(y[others]))
        n = len(same)
        if n == 0:
            out.append(prior)
        else:
            out.append((float(np.sum(y[same])) + alpha * prior) / (n + alpha))
    return out


@pytest.mark.parametrize("alpha", [0.0, 1.5])
def test_loo_matches_reference(rng, alpha) -> None:
    cats: list[str | None] = rng.choice(["a", "b", "c", "d"], 60).tolist()
    cats[5] = None
    cats[0] = "singleton"
    y = rng.normal(0, 1, 60)
    y[7] = np.nan
    X = pl.DataFrame({"c": pl.Series(cats, dtype=pl.String), "x": rng.normal(size=60)})
    out = featrs.LeaveOneOutEncoder(alpha=alpha).fit_transform(X, y)
    expected = _loo_reference(cats, y, alpha)
    got = out["c"].to_list()
    assert got[5] is None
    np.testing.assert_allclose(
        [g for g in got if g is not None], [e for e in expected if e is not None], rtol=1e-10
    )


def test_loo_two_rows_swap_targets() -> None:
    X = pl.DataFrame({"cat": ["a", "a"]})
    out = featrs.LeaveOneOutEncoder().fit_transform(X, [0.0, 10.0])
    assert out["cat"].to_list() == [10.0, 0.0]


def test_loo_training_encoding_ignores_own_target(rng) -> None:
    X = pl.DataFrame({"c": rng.choice(["a", "b"], 30).tolist()})
    y = rng.normal(size=30)
    base = featrs.LeaveOneOutEncoder(alpha=1.0).fit_transform(X, y)["c"].to_numpy()
    y2 = y.copy()
    y2[4] += 1000.0
    moved = featrs.LeaveOneOutEncoder(alpha=1.0).fit_transform(X, y2)["c"].to_numpy()
    assert moved[4] == pytest.approx(base[4], rel=1e-12)
    assert not np.allclose(np.delete(moved, 4), np.delete(base, 4))


def test_loo_transform_encodes_any_frame_row_by_row(rng) -> None:
    # GH 686: transform works on subsets and new rows, so a Pipeline can predict
    X = pl.DataFrame({"c": rng.choice(["a", "b"], 20).tolist(), "x": rng.normal(size=20)})
    y = rng.normal(size=20)
    enc = featrs.LeaveOneOutEncoder().fit(X, y)
    full = enc.transform(X)
    assert_frame_equal(enc.transform(X.head(5)), full.head(5))
    assert_frame_equal(enc.transform(X.reverse()), full.reverse())
    assert_frame_equal(enc.transform(X.select("x", "c")).select("c", "x"), full)
    # only fit_transform leaves each row's own target out
    assert not np.allclose(enc.fit_transform(X, y)["c"].to_numpy(), full["c"].to_numpy())


def test_loo_in_a_pipeline_predicts_on_new_data(rng) -> None:
    X = pd.DataFrame({"c": rng.choice(["a", "b", "c"], 40)})
    y = rng.normal(size=40)
    model = make_pipeline(featrs.LeaveOneOutEncoder(), LinearRegression()).fit(X, y)
    assert model.predict(pd.DataFrame({"c": ["a", "zzz"]})).shape == (2,)


def test_loo_transform_uses_full_sample_means() -> None:
    X = pl.DataFrame({"c": ["a", "a", "b", "b", "b"]})
    y = np.array([1.0, 3.0, 4.0, 5.0, 6.0])
    alpha = 2.0
    enc = featrs.LeaveOneOutEncoder(alpha=alpha).fit(X, y)
    out = enc.transform(pl.DataFrame({"c": ["a", "b", "zzz", None]}))
    g = y.mean()
    assert out["c"].to_list() == pytest.approx(
        [(4.0 + alpha * g) / (2 + alpha), (15.0 + alpha * g) / (3 + alpha), g, None],
        nan_ok=True,
    )
    # transform agrees with TargetEncoder's smoothed mean formula.
    te = featrs.TargetEncoder(smooth=alpha).fit(X, y).transform(pl.DataFrame({"c": ["a", "b"]}))
    np.testing.assert_allclose(out["c"].to_numpy()[:2], te["c"].to_numpy(), rtol=1e-12)
    pdf = enc.transform(pd.DataFrame({"c": ["b"]}))
    assert isinstance(pdf, pd.DataFrame)
    with pytest.raises(NotFittedError):
        featrs.LeaveOneOutEncoder().transform(X)
    # the old name still works, with a FutureWarning
    with pytest.warns(FutureWarning, match="transform_unseen is deprecated"):
        assert_frame_equal(enc.transform_unseen(pl.DataFrame({"c": ["b"]})), out[1:2])


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_loo_keeps_no_training_rows(rng, method) -> None:
    # A saved model must not carry its training data. "secret" has no usable
    # target, so it is in the training rows but not among the encodings.
    def saved(n: int) -> bytes:
        X = pl.DataFrame({"c": ["secret", *["a", "b"] * n], "x": rng.normal(size=2 * n + 1)})
        enc = featrs.LeaveOneOutEncoder()
        getattr(enc, method)(X, np.array([np.nan, *rng.normal(size=2 * n)]))
        return pickle.dumps(enc)

    assert b"secret" not in saved(10)
    assert len(saved(1000)) == len(saved(10))


@settings(max_examples=60, deadline=None)
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(["a", "b", "c", "", None]),
            st.sampled_from(["x", "y", None]),
            st.floats(width=64) | st.sampled_from([1e16, -1e16, 1.0, -0.0]),
        ),
        min_size=1,
        max_size=30,
    ),
    alpha=st.sampled_from([0.0, 1e-16, 0.5, 1e300]),
)
def test_loo_fit_matches_the_state_of_fit_transform(rows, alpha) -> None:
    # fit skips the training encodings, so it learns by another path than
    # fit_transform. Both must give the same bits, or the same error.
    c, d, y = zip(*rows, strict=True)
    X = pl.DataFrame({"c": c, "d": d}, schema={"c": pl.String, "d": pl.String})
    new = pl.DataFrame(
        {"c": ["a", "b", "c", "", "new", None], "d": ["x", "y", "new", None] + ["x"] * 2}
    )
    results = []
    for method in ("fit", "fit_transform"):
        enc = featrs.LeaveOneOutEncoder(alpha=alpha)
        try:
            getattr(enc, method)(X, np.array(y))
        except InvalidInputError as e:
            results.append(str(e))
        else:
            out = enc.transform(new)
            bits = [[None if v is None else v.hex() for v in out[name]] for name in out.columns]
            results.append((bits, list(enc.get_feature_names_out())))
    assert results[0] == results[1]


def test_loo_fit_errors_speak_of_fit() -> None:
    X = pl.DataFrame({"c": ["a", "b"], "x": [1.0, 2.0]})
    for frame, y, match in [
        (X.select("x"), [1.0, 2.0], r"^LeaveOneOutEncoder\.fit: no String columns found"),
        (X, ["1", "2"], r"^LeaveOneOutEncoder\.fit: target column .* expected Float64"),
        (X, [np.nan, np.nan], r"^LeaveOneOutEncoder\.fit: target column contains no non-null"),
    ]:
        fresh = featrs.LeaveOneOutEncoder()
        with pytest.raises(InvalidInputError, match=match):
            fresh.fit(frame, y)
        with pytest.raises(NotFittedError):
            fresh.transform(X)

        fitted = featrs.LeaveOneOutEncoder().fit(X, [1.0, 2.0])
        with pytest.raises(InvalidInputError, match=match):
            fitted.fit(frame, y)
        assert fitted.transform(X)["c"].to_list() == [1.0, 2.0]
        assert list(fitted.feature_names_in_) == ["c", "x"]


def test_loo_invalid_alpha() -> None:
    with pytest.raises(InvalidParameterError, match="alpha"):
        featrs.LeaveOneOutEncoder(alpha=-0.1).fit(pl.DataFrame({"c": ["a"]}), [1.0])


# ---------------------------------------------------------------------------
# FeatureHasher (different hash function from sklearn: test invariants)
# ---------------------------------------------------------------------------


def test_feature_hasher_invariants(frame) -> None:
    X = frame.select("city", "plan", "age")
    out = featrs.FeatureHasher(n_features=32).fit_transform(X)
    assert out.columns == [f"hashed_{i}" for i in range(32)]
    values = out.to_numpy()
    assert set(np.unique(values)) <= {-2.0, -1.0, 0.0, 1.0, 2.0}
    # Two string cells per row: their signed contributions have total |.| <= 2
    # and the same parity.
    l1 = np.abs(values).sum(axis=1)
    assert np.all(l1 <= 2)
    assert np.all(l1 % 2 == 0)
    # Equal rows hash equally; hashing is stateless across fits.
    again = featrs.FeatureHasher(n_features=32).fit(X.head(3)).transform(X)
    assert_frame_equal(out, again)


def test_feature_hasher_shares_sklearn_invariants_but_not_buckets() -> None:
    values = [f"v{i}" for i in range(200)]
    ours = featrs.FeatureHasher(n_features=4096).fit_transform(pl.DataFrame({"c": values}))
    theirs = SkFeatureHasher(n_features=4096, input_type="string").transform([[v] for v in values])
    ours_np = ours.to_numpy()
    theirs_np = theirs.toarray()
    # One value per row: exactly one non-zero cell of magnitude 1 in both.
    np.testing.assert_array_equal(np.abs(ours_np).sum(axis=1), 1)
    np.testing.assert_array_equal(np.abs(theirs_np).sum(axis=1), 1)
    # Signs are balanced-ish in both; bucket choices differ (XXH3 vs MurmurHash3).
    assert 0.3 < (ours_np.sum(axis=1) > 0).mean() < 0.7
    assert (np.argmax(np.abs(ours_np), axis=1) != np.argmax(np.abs(theirs_np), axis=1)).any()


def test_feature_hasher_field_aware_and_column_selection() -> None:
    df = pl.DataFrame({"a": ["red", "blue"], "b": ["blue", "red"], "n": [1.0, 2.0]})
    plain = featrs.FeatureHasher(n_features=64).fit_transform(df)
    # Value-only hashing: swapping values across columns gives the same row.
    np.testing.assert_array_equal(plain.row(0), plain.row(1))
    aware = featrs.FeatureHasher(n_features=1 << 16, field_aware=True).fit_transform(df)
    assert aware.row(0) != aware.row(1)
    only_a = featrs.FeatureHasher(n_features=64, columns=["a"]).fit_transform(df)
    assert np.abs(only_a.to_numpy()).sum() == 2
    with pytest.raises(InvalidInputError):
        featrs.FeatureHasher(columns=["n"]).fit(df)
    with pytest.raises(InvalidInputError):
        featrs.FeatureHasher(columns=["missing"]).fit(df)
    with pytest.raises(InvalidParameterError):
        featrs.FeatureHasher(n_features=0).fit(df)
    with pytest.raises(InvalidParameterError):
        featrs.FeatureHasher(n_features=-3).fit(df)


def test_feature_hasher_nulls_contribute_nothing() -> None:
    out = featrs.FeatureHasher(n_features=8).fit_transform(pl.DataFrame({"c": [None, "x"]}))
    assert np.abs(out.to_numpy()).sum(axis=1).tolist() == [0.0, 1.0]


# ---------------------------------------------------------------------------
# RareCategoryGrouper
# ---------------------------------------------------------------------------


def test_rare_grouper_matches_sklearn_infrequent_categories(frame) -> None:
    X = frame.select("city", "plan")
    for min_frequency in (40, 0.25):
        ours = featrs.RareCategoryGrouper(min_frequency=min_frequency).fit_transform(X)
        theirs = skp.OneHotEncoder(min_frequency=min_frequency).fit(X.to_pandas())
        for j, col in enumerate(X.columns):
            found = theirs.infrequent_categories_[j]
            infrequent = set() if found is None else set(found)
            relabeled = set(X.filter(ours[col] == "Other")[col].to_list())
            assert relabeled == infrequent


def test_rare_grouper_semantics() -> None:
    train = pl.DataFrame({"c": ["a", "a", "a", "b", None], "n": [1.0, 2.0, 3.0, 4.0, 5.0]})
    test = pl.DataFrame({"c": ["a", "b", "new", None], "n": [0.0, 0.0, 0.0, 0.0]})
    out = featrs.RareCategoryGrouper(min_frequency=2).fit(train).transform(test)
    assert out["c"].to_list() == ["a", "Other", "Other", None]
    assert out["n"].to_list() == [0.0] * 4
    out = (
        featrs.RareCategoryGrouper(min_frequency=0.5, other_label="?", treat_null_as_rare=True)
        .fit(train)
        .transform(test)
    )
    assert out["c"].to_list() == ["a", "?", "?", "?"]
    # Every category rare: valid, everything becomes other_label.
    out = featrs.RareCategoryGrouper(min_frequency=100).fit_transform(train)
    assert out["c"].to_list() == ["Other"] * 4 + [None]


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan"), True, "5", -1])
def test_rare_grouper_invalid_threshold(bad) -> None:
    with pytest.raises(InvalidParameterError):
        featrs.RareCategoryGrouper(min_frequency=bad).fit(pl.DataFrame({"c": ["a"]}))


def test_rare_grouper_requires_string_columns() -> None:
    with pytest.raises(InvalidInputError, match="no selected columns"):
        featrs.RareCategoryGrouper().fit(pl.DataFrame({"n": [1.0]}))
    with pytest.raises(InvalidInputError, match="String"):
        featrs.RareCategoryGrouper(columns=["n"]).fit(pl.DataFrame({"n": [1.0]}))


# ---------------------------------------------------------------------------
# StringCleaner
# ---------------------------------------------------------------------------


def test_string_cleaner_pipeline_order_and_unicode() -> None:
    df = pl.DataFrame(
        {"t": ["  ÉCOLE   normale\tSUPÉRIEURE ", None, "ß straße"], "n": [1.0, 2.0, 3.0]}
    )
    out = featrs.StringCleaner(
        trim=True, collapse_internal_ws=True, case_style="lower", replacements=[("é", "e")]
    ).fit_transform(df)
    assert out["t"].to_list() == ["ecole normale superieure", None, "ß straße"]
    upper = featrs.StringCleaner(case_style="upper").fit_transform(df.select("t"))
    assert upper["t"][2] == "SS STRASSE"
    camel = featrs.StringCleaner(case_style="camel").fit_transform(df.select("t"))
    assert camel["t"][0] == "ÉcoleNormaleSupérieure"
    title = featrs.StringCleaner(case_style="title").fit_transform(df.select("t"))
    assert title["t"][0] == "École Normale Supérieure"


def test_string_cleaner_regex_captures() -> None:
    df = pl.DataFrame({"code": ["A-001", "b-42", "zz"]})
    out = featrs.StringCleaner(
        replacements=[(r"^(?P<l>\w)-0*(\d+)$", "${l}#$2"), (r"z", "$$")]
    ).fit_transform(df)
    assert out["code"].to_list() == ["A#1", "b#42", "$$"]


@pytest.mark.parametrize(
    "replacements",
    [[("(", "x")], [("a", "$1")], [("(?P<x>a)", "${y}")], [("a",)], ["ab"]],
)
def test_string_cleaner_invalid_replacements_are_parameter_errors(replacements) -> None:
    with pytest.raises(InvalidParameterError):
        featrs.StringCleaner(replacements=replacements).fit(pl.DataFrame({"t": ["a"]}))


def test_string_cleaner_replacement_growth_budget() -> None:
    df = pl.DataFrame({"t": ["a", "a"]})
    cleaner = featrs.StringCleaner(replacements=[("a", "$0$0")], max_replacement_work=1)
    with pytest.raises(InvalidInputError, match="max_replacement_work"):
        cleaner.fit_transform(df)
    same_size = featrs.StringCleaner(replacements=[("a", "b")], max_replacement_work=0)
    assert same_size.fit_transform(df)["t"].to_list() == ["b", "b"]


def test_string_cleaner_legacy_pickle_defaults_to_native_budget() -> None:
    state = featrs.StringCleaner(replacements=[("a", "aa")]).__getstate__()
    del state["max_replacement_work"]
    restored = featrs.StringCleaner.__new__(featrs.StringCleaner)
    restored.__setstate__(state)
    assert restored.get_params()["max_replacement_work"] is None
    assert restored.fit_transform(pl.DataFrame({"t": ["a"]}))["t"].to_list() == ["aa"]


def test_string_cleaner_errors() -> None:
    with pytest.raises(InvalidParameterError, match="case_style"):
        featrs.StringCleaner(case_style="snake").fit(pl.DataFrame({"t": ["a"]}))  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError, match="String"):
        featrs.StringCleaner(columns=["n"]).fit(pl.DataFrame({"n": [1.0]}))
    enc = featrs.StringCleaner(columns=["t"]).fit(pl.DataFrame({"t": ["a"]}))
    with pytest.raises(InvalidInputError, match="'t'"):
        enc.transform(pl.DataFrame({"u": ["a"]}))


@pytest.mark.parametrize(
    "cls", [featrs.FeatureHasher, featrs.RareCategoryGrouper, featrs.StringCleaner]
)
def test_columns_is_read_only_when_the_native_transformer_is_made(cls) -> None:
    """A value that is not a sequence is a parameter error, and an iterator is read once."""
    df = pl.DataFrame({"t": ["a", "b"]})
    with pytest.raises(InvalidParameterError, match="not iterable"):
        cls(columns=1).fit(df)
    expected = cls(columns=["t"]).fit(df).transform(df)
    assert cls(columns=(c for c in ["t"])).fit(df).transform(df).equals(expected)


# ---------------------------------------------------------------------------
# Shared edge cases
# ---------------------------------------------------------------------------

ALL_UNSUPERVISED = [
    featrs.OneHotEncoder,
    featrs.OrdinalEncoder,
    featrs.CountEncoder,
    featrs.FrequencyEncoder,
    featrs.BinaryEncoder,
    featrs.FeatureHasher,
    featrs.RareCategoryGrouper,
    featrs.StringCleaner,
]


@pytest.mark.parametrize("cls", ALL_UNSUPERVISED)
def test_empty_frame_is_rejected(cls) -> None:
    with pytest.raises(InvalidInputError, match="0 sample"):
        cls().fit(pl.DataFrame({"c": []}, schema={"c": pl.String}))


@pytest.mark.parametrize("cls", ALL_UNSUPERVISED[:5])
def test_missing_or_retyped_column_at_transform(cls) -> None:
    enc = cls().fit(pl.DataFrame({"c": ["a", "b"], "d": ["x", "y"]}))
    with pytest.raises(InvalidInputError):
        enc.transform(pl.DataFrame({"c": ["a"]}))
    with pytest.raises(InvalidInputError):
        enc.transform(pl.DataFrame({"c": [1.0], "d": ["x"]}))


@pytest.mark.parametrize("cls", [featrs.TargetEncoder, featrs.LeaveOneOutEncoder])
def test_supervised_need_a_string_column(cls) -> None:
    with pytest.raises(InvalidInputError):
        cls().fit(pl.DataFrame({"n": [1.0, 2.0]}), [1.0, 2.0])


def test_refit_with_different_data_and_params() -> None:
    enc = featrs.OneHotEncoder()
    assert enc.fit_transform(pl.DataFrame({"c": ["a", "b"]})).columns == ["c_a", "c_b"]
    enc.set_params(drop_first=True)
    assert enc.fit_transform(pl.DataFrame({"z": ["p", "q", "r"]})).columns == ["z_q", "z_r"]
    with pytest.raises(InvalidInputError):
        enc.transform(pl.DataFrame({"c": ["a"]}))
    te = featrs.TargetEncoder()
    first = te.fit(pl.DataFrame({"c": ["a", "b"]}), [0.0, 1.0]).transform(
        pl.DataFrame({"c": ["a"]})
    )
    second = te.set_params(smooth=0.0).fit(pl.DataFrame({"c": ["a", "b"]}), [0.0, 1.0])
    assert second.transform(pl.DataFrame({"c": ["a"]}))["c"][0] == 0.0
    assert first["c"][0] == pytest.approx(0.25)


def test_nul_in_generated_column_name() -> None:
    # OneHotEncoder names its output '{column}_{category}'. Python Polars
    # cannot take a column name with NUL through the Arrow C interface, so the
    # bindings reject it as invalid input rather than letting the export panic.
    df = pl.DataFrame({"c": ["a\x00b"]})
    with pytest.raises(InvalidInputError, match="NUL byte"):
        featrs.OneHotEncoder().fit_transform(df)
    est = featrs.OneHotEncoder().fit(df)
    with pytest.raises(InvalidInputError, match="NUL byte"):
        est.transform(df)


def test_nul_inside_values_is_fine() -> None:
    out = featrs.OrdinalEncoder().fit_transform(pl.DataFrame({"c": ["a\x00b", "a"]}))
    assert out["c"].to_list() == [1, 0]


def test_pipeline_with_sklearn(frame, target) -> None:
    from sklearn.linear_model import Ridge

    pipe = make_pipeline(featrs.OneHotEncoder(handle_unknown="ignore"), Ridge())
    pipe.fit(frame.select("city", "plan"), target)
    assert pipe.predict(frame.select("city", "plan").head(5)).shape == (5,)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

# NUL is excluded: a column *name* containing it cannot cross the Arrow C
# interface (see test_nul_in_generated_column_name).
_category = st.text(
    alphabet=st.characters(codec="utf-8", blacklist_characters="\x00"), min_size=0, max_size=6
)


@settings(max_examples=60, deadline=None)
@given(st.lists(_category, min_size=1, max_size=40), st.lists(_category, min_size=1, max_size=40))
def test_property_one_hot_rows_sum_to_one(a: list[str], b: list[str]) -> None:
    n = min(len(a), len(b))
    df = pl.DataFrame({"a": a[:n], "b": b[:n]})
    # Generated names start with "a_" or "b_", so they cannot collide.
    out = featrs.OneHotEncoder().fit_transform(df)
    assert out.width == df["a"].n_unique() + df["b"].n_unique()
    values = out.to_numpy()
    assert set(np.unique(values)) <= {0.0, 1.0}
    # Exactly one hot cell per input column in every row.
    np.testing.assert_array_equal(values.sum(axis=1), 2.0)


@settings(max_examples=60, deadline=None)
@given(st.lists(_category, min_size=1, max_size=60))
def test_property_ordinal_codes_are_a_bijection(values: list[str]) -> None:
    df = pl.DataFrame({"c": values})
    codes = featrs.OrdinalEncoder().fit_transform(df)["c"].to_list()
    uniques = sorted(set(values), key=lambda s: s.encode())
    assert sorted(set(codes)) == list(range(len(uniques)))
    mapping = dict(zip(values, codes, strict=True))
    assert len(set(mapping.values())) == len(mapping)
    assert [uniques[c] for c in codes] == values


_CATEGORICAL_INPUTS = {
    "pandas Categorical": lambda: pd.DataFrame(
        {"color": pd.Categorical(["red", "blue", "red", "green"]), "size": ["S", "M", "S", "L"]}
    ),
    "polars Categorical": lambda: pl.DataFrame(
        {
            "color": pl.Series(["red", "blue", "red", "green"], dtype=pl.Categorical),
            "size": ["S", "M", "S", "L"],
        }
    ),
    "polars Enum": lambda: pl.DataFrame(
        {
            "color": pl.Series(
                ["red", "blue", "red", "green"], dtype=pl.Enum(["blue", "green", "red"])
            ),
            "size": ["S", "M", "S", "L"],
        }
    ),
}


@pytest.mark.parametrize("make", _CATEGORICAL_INPUTS.values(), ids=_CATEGORICAL_INPUTS.keys())
@pytest.mark.parametrize(
    "encoder",
    [featrs.OneHotEncoder, featrs.OrdinalEncoder, featrs.CountEncoder, featrs.FrequencyEncoder],
)
def test_encoders_encode_categorical_columns_like_strings(make, encoder) -> None:
    # Categorical and Enum columns used to be dropped or rejected (#647).
    X = make()
    as_strings = pl.DataFrame(
        {"color": ["red", "blue", "red", "green"], "size": ["S", "M", "S", "L"]}
    )
    expected = encoder().fit_transform(as_strings)
    out = encoder().set_output(transform="polars").fit_transform(X)
    assert_frame_equal(out, expected)


def test_categorical_columns_that_are_not_encoded_keep_their_dtype() -> None:
    # Not an Enum: old Polars versions hand one back as a Categorical.
    cat = pl.Series(["a", "b", "b"], dtype=pl.Categorical)
    X = pl.DataFrame({"cat": cat, "text": ["a", "b", "b"], "other": cat})
    # A Categorical and a String column are never duplicates of each other.
    kept = featrs.DuplicateColumnRemover().fit_transform(X)
    assert kept.schema == X.select("cat", "text").schema
    assert featrs.ConstantColumnRemover().fit_transform(X).schema == X.schema
    marked = featrs.MissingIndicator().fit_transform(X)
    assert marked.select(X.columns).schema == X.schema
    cleaned = featrs.StringCleaner(columns=["cat"], trim=True).fit_transform(X)
    assert cleaned.schema == {"cat": pl.String, "text": pl.String, "other": cat.dtype}
    # A plain string selects the column of that name, not one whose name it contains.
    X = pl.DataFrame({"category": cat, "cat": cat})
    for grouper in (
        featrs.StringCleaner(columns="category"),
        featrs.RareCategoryGrouper(columns="category", min_frequency=1),
    ):
        out = grouper.fit_transform(X)
        assert out.schema == {"category": pl.String, "cat": cat.dtype}
