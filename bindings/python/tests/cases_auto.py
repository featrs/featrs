from __future__ import annotations

import numpy as np
import polars as pl

import featrs

from cases import Case

_rng = np.random.default_rng(5)
_n = 40
_X = pl.DataFrame(
    {
        "price": _rng.uniform(1, 100, _n),
        "quantity": _rng.integers(1, 10, _n),
        "channel": _rng.choice(["web", "store", "phone"], _n).tolist(),
        "customer_id": [f"C{i:04d}" for i in range(_n)],
        "zip": [str(10000 + i * 7) for i in range(_n)],
    }
)

_UNPICKLABLE = (
    "a fitted AutoTypeDetector holds its run-time chosen encoders as trait objects, "
    "which featrs cannot serialize, so pickling raises SerializationError"
)

CASES = [
    Case(
        "AutoTypeDetector",
        lambda: featrs.AutoTypeDetector(cat_threshold=5, hash_buckets=8),
        _X,
        picklable=False,
        numpy_ok=False,  # mixed string/number columns; numeric arrays are covered below
        expected_failed_checks={"check_estimators_pickle": _UNPICKLABLE},
    ),
    Case(
        "AutoTypeDetector-numeric",
        featrs.AutoTypeDetector,
        _X.select("price", "quantity"),
        picklable=False,
        expected_failed_checks={"check_estimators_pickle": _UNPICKLABLE},
    ),
]
