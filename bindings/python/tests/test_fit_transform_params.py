"""``fit_transform`` rejects keyword arguments that ``fit`` rejects."""

from __future__ import annotations

import polars as pl
import pytest

import featrs


def test_fit_transform_rejects_unknown_fit_params() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 1.0, 5.0, 3.0]})
    with pytest.raises(TypeError, match="unexpected keyword argument 'sample_weight'"):
        featrs.StandardScaler().fit_transform(df, sample_weight=[1.0, 1.0, 1.0, 1.0])


def test_supervised_fit_transform_rejects_unknown_fit_params() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 1.0, 5.0, 3.0]})
    y = [0, 1, 0, 1]
    with pytest.raises(TypeError, match="unexpected keyword argument 'sample_weight'"):
        featrs.SelectKBest(k=1).fit_transform(df, y, sample_weight=[1.0, 1.0, 1.0, 1.0])
