from __future__ import annotations

import numpy as np
import polars as pl

import featrs

from cases import Case

_rng = np.random.default_rng(0)
_X = pl.DataFrame(
    {
        "a": _rng.normal(10, 3, 40),
        "b": _rng.exponential(2.0, 40),
        "c": _rng.uniform(-5, 5, 40),
    }
)

# featrs rejects zero-variance / zero-range / zero-IQR columns instead of
# scaling them by 1 as scikit-learn does; one sample is always constant.
_CONSTANT = {
    "check_fit2d_1sample": "featrs scalers reject constant columns (one sample is constant)"
}

CASES = [
    Case("StandardScaler", featrs.StandardScaler, _X, expected_failed_checks=_CONSTANT),
    Case(
        "StandardScaler-no-mean",
        lambda: featrs.StandardScaler(with_mean=False),
        _X,
        expected_failed_checks=_CONSTANT,
    ),
    Case(
        "MinMaxScaler",
        lambda: featrs.MinMaxScaler(feature_range=(-1.0, 1.0)),
        _X,
        expected_failed_checks=_CONSTANT,
    ),
    Case("RobustScaler", featrs.RobustScaler, _X, expected_failed_checks=_CONSTANT),
    Case("MaxAbsScaler", featrs.MaxAbsScaler, _X),
]
