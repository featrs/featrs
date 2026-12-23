"""AutoTypeDetector: detection, encoding, fitted attributes, pickling."""

from __future__ import annotations

import pickle

import numpy as np
import polars as pl
import pytest

import featrs
from featrs.exceptions import (
    ComputationError,
    InvalidInputError,
    InvalidParameterError,
    NotFittedError,
    SerializationError,
)


@pytest.fixture
def frame() -> pl.DataFrame:
    n = 30
    return pl.DataFrame(
        {
            "price": np.linspace(1, 30, n),
            "qty": list(range(n)),
            "channel": ["web", "store", "phone"] * (n // 3),
            "customer": [f"C{i}" for i in range(n)],
            "zip": [str(10000 + i) for i in range(n)],
        }
    )


def test_column_types_and_output(frame: pl.DataFrame) -> None:
    est = featrs.AutoTypeDetector(cat_threshold=5, hash_buckets=4).fit(frame)
    assert est.column_types_ == {
        "price": "numeric",
        "qty": "numeric",
        "channel": "categorical",
        "customer": "high_cardinality",
        "zip": "numeric",
    }
    out = est.transform(frame)
    assert list(est.get_feature_names_out()) == out.columns
    # Numeric columns pass through unchanged, string-numbers stay strings.
    assert out["price"].to_list() == frame["price"].to_list()
    assert out["qty"].dtype == pl.Int64
    assert out["zip"].dtype == pl.String
    assert out.width == 3 + 3 + 4  # price, qty, zip + 3 one-hot + 4 hash columns


def test_numeric_string_threshold(frame: pl.DataFrame) -> None:
    mixed = frame.with_columns(
        zip=pl.Series([str(10000 + i) if i % 4 else "unknown" for i in range(30)])
    )
    loose = featrs.AutoTypeDetector(numeric_string_threshold=0.5).fit(mixed)
    strict = featrs.AutoTypeDetector(numeric_string_threshold=1.0).fit(mixed)
    assert loose.column_types_["zip"] == "numeric"
    assert strict.column_types_["zip"] == "high_cardinality"


def test_unfitted_and_pickling(frame: pl.DataFrame) -> None:
    est = featrs.AutoTypeDetector()
    with pytest.raises(NotFittedError):
        _ = est.column_types_
    assert not hasattr(est, "column_types_")
    est = pickle.loads(pickle.dumps(est)).fit(frame)
    with pytest.raises(SerializationError, match="cannot be pickled"):
        pickle.dumps(est)


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"hash_buckets": 0}, "hash_buckets"),
        ({"max_output_cells": 0}, "max_output_cells"),
        ({"numeric_string_threshold": 1.5}, "numeric_string_threshold"),
        ({"numeric_string_threshold": float("nan")}, "numeric_string_threshold"),
        ({"cat_threshold": -1}, "negative"),
    ],
)
def test_invalid_params(params, match, frame: pl.DataFrame) -> None:
    with pytest.raises(InvalidParameterError, match=match):
        featrs.AutoTypeDetector(**params).fit(frame)


def test_output_budget(frame: pl.DataFrame) -> None:
    # The budget covers one-hot and hashed columns (featrs #615); here the
    # hasher trips first, and the core reports that as a ComputationError.
    with pytest.raises((InvalidInputError, ComputationError), match="max_output_cells budget"):
        featrs.AutoTypeDetector(max_output_cells=10).fit_transform(frame)
    one_hot_only = frame.select("channel")
    with pytest.raises(InvalidInputError, match="max_output_cells budget"):
        featrs.AutoTypeDetector(max_output_cells=10).fit_transform(one_hot_only)


def test_missing_column_and_refit(frame: pl.DataFrame) -> None:
    est = featrs.AutoTypeDetector().fit(frame)
    with pytest.raises(InvalidInputError):
        est.transform(frame.drop("channel"))
    est.set_params(cat_threshold=50).fit(frame.select("customer"))
    assert est.column_types_ == {"customer": "categorical"}
    with pytest.raises(InvalidInputError, match="0 sample"):
        est.fit(frame.head(0))


@pytest.mark.parametrize(
    "dtype", [pl.Categorical, pl.Enum(["blue", "red"])], ids=["Categorical", "Enum"]
)
def test_categorical_columns_are_detected_as_categorical(dtype) -> None:
    # They used to be classified as numeric (#647).
    X = pl.DataFrame(
        {"color": pl.Series(["red", "blue", "red"], dtype=dtype), "x": [1.0, 2.0, 3.0]}
    )
    assert featrs.AutoTypeDetector().fit(X).column_types_["color"] == "categorical"


def test_pandas_categorical_column_is_detected_as_categorical() -> None:
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"color": pd.Categorical(["red", "blue", "red"]), "x": [1.0, 2.0, 3.0]})
    assert featrs.AutoTypeDetector().fit(X).column_types_["color"] == "categorical"
