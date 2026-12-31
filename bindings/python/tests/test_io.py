"""Container conversion: copy behaviour, null/NaN semantics, names, shapes."""

from __future__ import annotations

import datetime
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import featrs
from featrs import _featrs
from featrs._io import _columns_major, target_to_polars, to_polars
from featrs.exceptions import InvalidInputError


def _address(s: pl.Series) -> int:
    buffers = s._get_buffers() if hasattr(s, "_get_buffers") else None
    if buffers is not None:
        return int(buffers["values"]._get_buffer_info()[0])
    return int(s.to_numpy().__array_interface__["data"][0])


@pytest.mark.parametrize("n", [1, 1_000, 1_000_000])
def test_polars_round_trip_through_rust_shares_buffers(n: int) -> None:
    # The documented zero-copy claim: a Float64 column crosses into Rust and
    # back without its data buffer being copied.
    df = pl.DataFrame({"a": np.arange(n, dtype=np.float64), "b": np.ones(n)})
    out = _featrs._echo(df)
    assert out.equals(df)
    for name in df.columns:
        assert _address(out[name]) == _address(df[name])


def test_round_trip_preserves_dtypes_and_nulls() -> None:
    df = pl.DataFrame(
        {
            "f": [1.0, None, float("nan")],
            "i": [1, None, 3],
            "s": ["x", None, "z"],
            "b": [True, False, None],
            "d": [None, datetime.date(2024, 1, 2), datetime.date(2025, 3, 4)],
            "t": [datetime.datetime(2024, 1, 2, 3, 4, 5), None, None],
        }
    )
    out = _featrs._echo(df)
    assert out.schema == df.schema
    assert out.equals(df, null_equal=True)


def test_numpy_nan_becomes_null() -> None:
    df, container = to_polars(np.array([[1.0, np.nan], [np.nan, 4.0]]), array_dtype="float")
    assert container.kind == "numpy"
    assert df.columns == ["x0", "x1"]
    assert df.null_count().row(0) == (1, 1)
    assert df.select(pl.all().is_nan().sum()).row(0) == (0, 0)


def test_pandas_nan_becomes_null_and_index_is_restored() -> None:
    pdf = pd.DataFrame({"a": [1.0, np.nan, 3.0, 7.0]}, index=[10, 20, 30, 40])
    df, _ = to_polars(pdf)
    assert df["a"].null_count() == 1
    out = featrs.StandardScaler().fit_transform(pdf)
    assert isinstance(out, pd.DataFrame)
    assert list(out.index) == [10, 20, 30, 40]
    assert np.isnan(out["a"].iloc[1])


@pytest.mark.parametrize(
    ("dtype", "large_id"),
    [("Int64", 2**53 + 1), ("UInt64", 2**63 + 11)],
)
def test_pandas_output_preserves_nullable_large_integers(dtype, large_id) -> None:
    index = pd.Index(["a", "b", "c"], name="row")
    pdf = pd.DataFrame(
        {
            "id": pd.array([large_id, None, large_id + 1], dtype=dtype),
            "row": [1, 2, 3],
            "x": [1.0, np.nan, 3.0],
        },
        index=index,
    )
    out = featrs.StandardScaler().fit_transform(pdf)
    assert out.index.equals(index)
    assert int(out["id"].iloc[0]) == large_id
    assert pd.isna(out["id"].iloc[1])
    assert int(out["id"].iloc[2]) == large_id + 1
    assert out["row"].dtype == pdf["row"].dtype
    assert np.isnan(out["x"].iloc[1])


def test_polars_nan_is_a_value() -> None:
    df = pl.DataFrame({"a": [1.0, float("nan"), 3.0]})
    converted, _ = to_polars(df)
    assert converted["a"].null_count() == 0
    assert converted["a"].is_nan().sum() == 1


def test_numpy_integer_and_bool_become_float64() -> None:
    df, _ = to_polars(np.array([[1, 2], [3, 4]], dtype=np.int32), array_dtype="float")
    assert df.dtypes == [pl.Float64, pl.Float64]
    df, _ = to_polars(np.array([[True], [False]]), array_dtype="float")
    assert df.dtypes == [pl.Float64]


def test_numpy_string_dtype() -> None:
    arr = np.array([["a", 1], [None, 2.5]], dtype=object)
    df, _ = to_polars(arr, array_dtype="string")
    assert df.dtypes == [pl.String, pl.String]
    assert df.row(1) == (None, "2.5")


def test_single_column_array() -> None:
    df, _ = to_polars(np.arange(5.0).reshape(-1, 1), array_dtype="float")
    assert df.shape == (5, 1)


@pytest.mark.parametrize("n_rows", [1, 2047, 2048, 2049, 5000])
@pytest.mark.parametrize(
    "layout", ["C", "F", "strided", "float32", "int64", "nan"], ids=lambda s: s
)
def test_array_layouts_convert_exactly(n_rows: int, layout: str) -> None:
    # Conversion transposes in blocks of rows; check every memory layout, and
    # row counts on and around a block boundary, against plain NumPy.
    rng = np.random.default_rng(n_rows)
    base = rng.normal(size=(n_rows, 6))
    arr = {
        "C": base,
        "F": np.asfortranarray(base),
        "strided": base[:, ::2],
        "float32": base.astype(np.float32),
        "int64": (base * 10).astype(np.int64),
        "nan": np.where(base > 1, np.nan, base),
    }[layout]
    df, _ = to_polars(arr, array_dtype="float")
    assert df.columns == [f"x{j}" for j in range(arr.shape[1])]
    assert all(dt == pl.Float64 for dt in df.dtypes)
    expected = arr.astype(np.float64)
    got = df.to_numpy()  # nulls come back as NaN
    np.testing.assert_array_equal(got, expected)
    assert df.null_count().sum_horizontal().item() == int(np.isnan(expected).sum())


def test_fortran_float64_array_is_not_copied() -> None:
    arr = np.asfortranarray(np.arange(12.0).reshape(4, 3))
    assert np.shares_memory(_columns_major(arr), arr)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("cls", [featrs.VarianceThreshold, featrs.CorrelationThreshold])
def test_numpy_output_of_a_pass_through_selector_is_a_writeable_copy(cls: type, order: str) -> None:
    # Both selectors keep every column, so the input's buffers reach the output.
    X = np.array(np.random.default_rng(0).normal(size=(1000, 3)), order=order)
    expected = X.copy()
    out = cls().fit(X).transform(X)
    assert out.flags.writeable
    assert not np.shares_memory(out, X)
    X[0, 0] = 99.0
    np.testing.assert_array_equal(out, expected)


def test_list_of_lists_and_array_like() -> None:
    out = featrs.MinMaxScaler().fit_transform([[0.0, 1.0], [2.0, 3.0]])
    np.testing.assert_allclose(out, [[0.0, 0.0], [1.0, 1.0]])


def test_lazyframe_and_arrow_table() -> None:
    lf = pl.LazyFrame({"a": [1.0, 2.0, 3.0]})
    assert isinstance(featrs.StandardScaler().fit_transform(lf), pl.DataFrame)
    table = pa.table({"a": [1.0, 2.0, 3.0]})
    assert isinstance(featrs.StandardScaler().fit_transform(table), pl.DataFrame)


@pytest.mark.parametrize(
    ("X", "match"),
    [
        (np.arange(3.0), "Expected 2D array"),
        (np.zeros((2, 2, 2)), "3 dimensions"),
        (np.array([[1 + 2j]]), "Complex"),
        (pl.Series("a", [1.0]), "polars Series"),
        (pd.Series([1.0]), "pandas Series"),
    ],
)
def test_bad_shapes_are_rejected(X: object, match: str) -> None:
    with pytest.raises(InvalidInputError, match=match):
        featrs.StandardScaler().fit(X)


def test_sparse_is_rejected() -> None:
    sparse = pytest.importorskip("scipy.sparse")
    with pytest.raises(InvalidInputError, match="Sparse"):
        featrs.StandardScaler().fit(sparse.csr_matrix(np.eye(3)))


def test_object_array_with_unconvertible_value_raises_type_error() -> None:
    arr = np.array([[1.0, {"a": 1}]], dtype=object)
    with pytest.raises(TypeError):
        featrs.StandardScaler().fit(arr)


def test_frame_fitted_array_transformed_warns_and_maps_by_position() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 6.0, 9.0]})
    est = featrs.StandardScaler().fit(df)
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        out = est.transform(df.to_numpy())
    np.testing.assert_allclose(out, est.transform(df).to_numpy())


def test_array_fitted_frame_transformed_warns_and_maps_by_position() -> None:
    arr = np.array([[1.0, 4.0], [2.0, 6.0], [3.0, 9.0]])
    est = featrs.StandardScaler().fit(arr)
    with pytest.warns(UserWarning, match="has feature names"):
        out = est.transform(pl.DataFrame({"p": arr[:, 0], "q": arr[:, 1]}))
    np.testing.assert_allclose(out.to_numpy(), est.transform(arr))


def test_matching_containers_do_not_warn() -> None:
    arr = np.array([[1.0], [2.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        featrs.StandardScaler().fit(arr).transform(arr)


def test_pandas_non_string_columns_are_unnamed() -> None:
    pdf = pd.DataFrame(np.arange(6.0).reshape(3, 2))
    est = featrs.StandardScaler().fit(pdf)
    assert not hasattr(est, "feature_names_in_")
    assert list(est.get_feature_names_out()) == ["x0", "x1"]


def test_get_feature_names_out_with_custom_names_for_array_fit() -> None:
    est = featrs.StandardScaler().fit(np.arange(6.0).reshape(3, 2))
    assert list(est.get_feature_names_out(["left", "right"])) == ["left", "right"]
    with pytest.raises(InvalidInputError, match="length"):
        est.get_feature_names_out(["only_one"])


@pytest.mark.parametrize(
    "est",
    [
        featrs.PolynomialFeatures(degree=3),
        featrs.InteractionFeatures(),
        featrs.RatioFeatures(),
        featrs.Lagger(periods=1),
        featrs.MissingIndicator(),
        featrs.KBinsDiscretizer(n_bins=2, encode="onehot"),
    ],
    ids=lambda est: type(est).__name__,
)
def test_get_feature_names_out_renames_generated_names_for_array_fit(est) -> None:
    X = np.array([[1.0, 2.0, 5.0], [3.0, 4.0, 1.0], [5.0, 7.0, 2.0]])
    renamed = est.fit(X).get_feature_names_out(["a", "b", "c"])
    fitted_on_frame = est.fit(pl.DataFrame(X, schema=["a", "b", "c"], orient="row"))
    assert list(renamed) == list(fitted_on_frame.get_feature_names_out())


def test_get_feature_names_out_swaps_array_names() -> None:
    est = featrs.InteractionFeatures().fit(np.arange(6.0).reshape(3, 2))
    assert list(est.get_feature_names_out(["x1", "x0"])) == ["x1", "x0", "x1_x_x0"]


def test_ratio_names_keep_the_fitted_direction_for_array_fit() -> None:
    # The pair is x0 / x1. A frame fit sorts its names, so it would give a_div_b.
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    est = featrs.RatioFeatures().fit(X)
    names = list(est.get_feature_names_out(["b", "a"]))
    assert names == ["b", "a", "b_div_a"]
    np.testing.assert_allclose(np.asarray(est.transform(X))[:, 2], X[:, 0] / X[:, 1])


def test_get_feature_names_out_keeps_learned_text_for_array_fit() -> None:
    # Only the column is renamed, not a category or term that reads like one.
    X = np.array([["x1", "u"], ["x0", "v"]], dtype=object)
    ohe = featrs.OneHotEncoder().fit(X)
    assert list(ohe.get_feature_names_out(["a", "b"])) == ["a_x0", "a_x1", "b_u", "b_v"]
    vectorizer = featrs.CountVectorizer().fit(X[:, :1])
    assert list(vectorizer.get_feature_names_out(["a"])) == ["x0", "x1"]


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        ([2**53, 2**53 + 1, np.nan], [0.0, 1.0, None]),
        ((2**63, 2**63 - 1), [1.0, 0.0]),
        ([[2**53 + 1], [2**53], [np.nan]], [1.0, 0.0, None]),
        ([0.25, 1.5, np.nan], [0.25, 1.5, None]),
        (["a", np.nan, "nan"], ["a", None, "nan"]),
        (
            [np.datetime64("2024-01-01"), np.datetime64("2024-01-02"), np.datetime64("NaT", "D")],
            ["2024-01-01", "2024-01-02", None],
        ),
        (
            [np.timedelta64(24, "h"), np.timedelta64(1, "D"), np.timedelta64("NaT", "D")],
            ["1 day, 0:00:00", "1 day, 0:00:00", None],
        ),
        ([np.datetime64("NaT", "D"), "NaT"], [None, "NaT"]),
    ],
)
def test_classification_preserves_sequence_labels(y, expected) -> None:
    assert target_to_polars(y, len(y), classification=True)["target"].to_list() == expected


def test_target_conversion() -> None:
    assert target_to_polars([1, 2, 3], 3).dtypes == [pl.Float64]
    assert target_to_polars(np.array(["a", "b"]), 2).dtypes == [pl.String]
    # a missing class name in a list stays missing; the class name "nan" does not
    labels = target_to_polars(["a", np.nan, "nan"], 3)["target"].to_list()
    assert labels == ["a", None, "nan"]
    assert target_to_polars(pd.Series([1.0, np.nan]), 2)["target"].null_count() == 1
    assert target_to_polars(pl.Series([True, False]), 2).dtypes == [pl.Float64]
    assert target_to_polars(np.array([[1.0], [2.0]]), 2).height == 2
    with pytest.raises(InvalidInputError, match="inconsistent numbers of samples"):
        target_to_polars([1, 2], 3)
    with pytest.raises(InvalidInputError, match="1-dimensional"):
        target_to_polars(np.zeros((2, 2)), 2)


@pytest.mark.parametrize(
    "y",
    [
        [1.0, None, 0.0, 1.0],
        [1, pd.NA, 0, 1],
        np.array([1, np.float32("nan"), 0, 1], dtype=object),
        np.array([np.int64(1), None, np.int64(0), np.int64(1)], dtype=object),
        pd.Series([True, None, False, True], dtype="boolean"),
        pd.Series([1, None, 0, 1], dtype="Int64"),
    ],
)
def test_numeric_target_with_missing_values_is_float64(y) -> None:
    out = target_to_polars(y, 4)["target"]
    assert out.dtype == pl.Float64
    assert out.to_list() == [1.0, None, 0.0, 1.0]
    X = pl.DataFrame({"c": ["a", "a", "b", "b"]})
    featrs.TargetEncoder().fit(X, y)


def test_object_target_of_strings_and_missing_values_stays_string() -> None:
    out = target_to_polars(np.array(["a", None, pd.NA], dtype=object), 3)["target"]
    assert out.dtype == pl.String
    assert out.to_list() == ["a", None, None]


def test_object_target_past_the_float_range_stays_string() -> None:
    out = target_to_polars(np.array([10**400, None], dtype=object), 2)["target"]
    assert out.dtype == pl.String


def test_pandas_na_in_an_object_array_is_missing() -> None:
    ohe = featrs.OneHotEncoder().fit(np.array([["a"], [pd.NA], ["b"]], dtype=object))
    assert list(ohe.get_feature_names_out()) == ["x0_a", "x0_b"]
