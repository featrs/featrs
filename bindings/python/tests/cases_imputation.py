from __future__ import annotations

import numpy as np
import polars as pl

import featrs

from cases import Case

_rng = np.random.default_rng(11)
_N = 50


def _with_nulls(values: np.ndarray, fraction: float) -> list[float | None]:
    mask = _rng.random(values.shape[0]) < fraction
    mask[0] = True  # at least one gap per column
    return [None if m else float(v) for v, m in zip(values, mask, strict=True)]


_X = pl.DataFrame(
    {
        "height": _with_nulls(_rng.normal(170, 10, _N), 0.1),
        "income": _with_nulls(_rng.lognormal(10, 1.0, _N), 0.2),
        "visits": _with_nulls(_rng.poisson(3, _N).astype(np.float64), 0.15),
    },
    schema={"height": pl.Float64, "income": pl.Float64, "visits": pl.Float64},
)
# AutoImputer exercises every decision: mean, median (skewed), skipped
# (mostly null) and dropped (entirely null).
_AUTO = _X.with_columns(
    pl.Series("sparse", _with_nulls(_rng.normal(0, 1, _N), 0.8), dtype=pl.Float64),
    pl.Series("empty", [None] * _N, dtype=pl.Float64),
)
# MissingIndicator reads any dtype.
_MIXED = _X.with_columns(
    pl.Series("city", [None if i % 7 == 0 else f"c{i % 4}" for i in range(_N)], dtype=pl.String),
)

_AUTO_PICKLE = {
    "check_estimators_pickle": "AutoImputer's fitted state holds its chosen imputers as "
    "trait objects, which cannot be serialized",
}

CASES = [
    Case("SimpleImputer", featrs.SimpleImputer, _X),
    Case("SimpleImputer-median", lambda: featrs.SimpleImputer(strategy="median"), _X),
    Case("SimpleImputer-most-frequent", lambda: featrs.SimpleImputer(strategy="most_frequent"), _X),
    Case(
        "SimpleImputer-constant",
        lambda: featrs.SimpleImputer(strategy="constant", fill_value=-1.0),
        _X,
    ),
    Case(
        "AutoImputer",
        featrs.AutoImputer,
        _AUTO,
        picklable=False,
        expected_failed_checks=_AUTO_PICKLE,
    ),
    Case(
        "AutoImputer-forced-median",
        lambda: featrs.AutoImputer(strategy="median", null_column_behavior="fill"),
        _AUTO,
        picklable=False,
        expected_failed_checks=_AUTO_PICKLE,
    ),
    Case("MissingIndicator", featrs.MissingIndicator, _MIXED, numpy_ok=False),
    Case(
        "MissingIndicator-subset",
        lambda: featrs.MissingIndicator(columns=("income", "city")),
        _MIXED,
        numpy_ok=False,
        skip_check_estimator="names columns that NumPy input (x0, x1, ...) does not have",
    ),
]
