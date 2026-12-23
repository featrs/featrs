from __future__ import annotations

import numpy as np
import polars as pl

import featrs

from cases import Case

_rng = np.random.default_rng(11)
_n = 30
_X = pl.DataFrame(
    {
        "price": _rng.uniform(5, 50, _n),
        "earnings": _rng.normal(2, 1, _n),
        "volume": _rng.exponential(1000, _n),
    }
)
# A non-Float64 column passes through PolynomialFeatures unchanged.
_WITH_ID = _X.with_columns(ticker=pl.Series([f"T{i:02d}" for i in range(_n)]))

CASES = [
    Case("PolynomialFeatures", featrs.PolynomialFeatures, _X),
    Case(
        "PolynomialFeatures-interaction",
        lambda: featrs.PolynomialFeatures(degree=3, interaction_only=True, include_bias=False),
        _X,
    ),
    Case(
        "PolynomialFeatures-passthrough",
        featrs.PolynomialFeatures,
        _WITH_ID,
        numpy_ok=False,
        skip_check_estimator="covered by the PolynomialFeatures case",
    ),
    Case("InteractionFeatures", featrs.InteractionFeatures, _X),
    Case(
        "InteractionFeatures-columns",
        lambda: featrs.InteractionFeatures(columns=("volume", "price"), include_self_products=True),
        _X,
        numpy_ok=False,
        skip_check_estimator=(
            "columns names 'volume'/'price', which sklearn's generated arrays "
            "(x0, x1, ...) do not have; the InteractionFeatures case runs the checks"
        ),
    ),
    Case("RatioFeatures", featrs.RatioFeatures, _X),
    Case(
        "RatioFeatures-reciprocal",
        lambda: featrs.RatioFeatures(columns=["price", "earnings"], include_reciprocal=True),
        _X,
        numpy_ok=False,
        skip_check_estimator=(
            "columns names 'price'/'earnings', which sklearn's generated arrays "
            "(x0, x1, ...) do not have; the RatioFeatures case runs the checks"
        ),
    ),
]
