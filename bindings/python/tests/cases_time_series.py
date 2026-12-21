from __future__ import annotations

import numpy as np
import polars as pl

import featrs

from cases import Case

_rng = np.random.default_rng(3)
_n = 48
# Hourly sales of one store, in time order.
_X = pl.DataFrame(
    {
        "sales": 100 + 10 * np.sin(np.arange(_n) * 2 * np.pi / 24) + _rng.normal(0, 2, _n),
        "temperature": 15 + _rng.normal(0, 3, _n),
    }
)
_HOURS = pl.DataFrame(
    {
        "hour": (np.arange(_n) % 24).astype(np.float64),
        "month": (np.arange(_n) % 12 + 1).astype(np.float64),
    }
)

# Every output row reads earlier rows, so it is not a function of its own row.
_ORDER = {
    "check_methods_subset_invariance": (
        "each output row depends on the rows before it (lags/windows), so transforming "
        "a subset of rows does not give the matching subset of the output"
    ),
    "check_methods_sample_order_invariance": (
        "each output row depends on the rows before it (lags/windows), so reordering "
        "the rows changes the values, not just their order"
    ),
}
_NAMED = (
    "columns names 'sales', which sklearn's generated arrays (x0, x1, ...) do not have; "
    "the columns=None case of the same class runs the checks"
)

CASES = [
    Case("Lagger", featrs.Lagger, _X, expected_failed_checks=_ORDER),
    Case(
        "Lagger-columns",
        lambda: featrs.Lagger(columns=["sales"], periods=(1, 24, 7)),
        _X,
        numpy_ok=False,
        skip_check_estimator=_NAMED,
    ),
    Case(
        "RollingAggregator",
        lambda: featrs.RollingAggregator(window=3),
        _X,
        expected_failed_checks=_ORDER,
    ),
    Case(
        "RollingAggregator-std",
        lambda: featrs.RollingAggregator(
            window=6, function="std", columns=["sales"], max_rolling_work=300
        ),
        _X,
        numpy_ok=False,
        skip_check_estimator=_NAMED,
    ),
    Case("ExpandingAggregator", featrs.ExpandingAggregator, _X, expected_failed_checks=_ORDER),
    Case(
        "ExpandingAggregator-max",
        lambda: featrs.ExpandingAggregator(function="max", min_periods=3, columns=["sales"]),
        _X,
        numpy_ok=False,
        skip_check_estimator=_NAMED,
    ),
    Case(
        "ExponentiallyWeightedMovingAverage",
        lambda: featrs.ExponentiallyWeightedMovingAverage(alpha=0.3),
        _X,
        expected_failed_checks=_ORDER,
    ),
    Case(
        "ExponentiallyWeightedMovingAverage-span-var",
        lambda: featrs.ExponentiallyWeightedMovingAverage(
            span=12, statistic="var", columns=["sales"]
        ),
        _X,
        numpy_ok=False,
        skip_check_estimator=_NAMED,
    ),
    Case("Difference", featrs.Difference, _X, expected_failed_checks=_ORDER),
    Case(
        "Difference-pct",
        lambda: featrs.Difference(periods=24, pct_change=True, columns=["sales"]),
        _X,
        numpy_ok=False,
        skip_check_estimator=_NAMED,
    ),
    Case(
        "CyclicalEncoder",
        lambda: featrs.CyclicalEncoder(periods={"hour": 24, "month": 12}),
        _HOURS,
        numpy_ok=False,
        skip_check_estimator=(
            "periods names 'hour'/'month', which sklearn's generated arrays do not have; "
            "the CyclicalEncoder-x0 case runs the checks"
        ),
    ),
    # Columns named like array input, so the same params work on NumPy.
    Case(
        "CyclicalEncoder-x0",
        lambda: featrs.CyclicalEncoder(periods={"x0": 24}),
        _HOURS.rename({"hour": "x0", "month": "x1"}),
    ),
]
