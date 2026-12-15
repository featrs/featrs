from __future__ import annotations

import numpy as np
import polars as pl

import featrs

from cases import Case

_rng = np.random.default_rng(7)
_n = 60
_labels = np.repeat([0.0, 1.0, 2.0], _n // 3)
_signal = _labels * 2.0 + _rng.normal(0, 0.5, _n)

# Numeric features with one constant and one near-copy, as selectors see them.
_X = pl.DataFrame(
    {
        "signal": _signal,
        "weak": _labels * 0.3 + _rng.normal(0, 1.0, _n),
        "noise": _rng.normal(0, 1.0, _n),
        "constant": np.full(_n, 3.0),
        "signal_copy": _signal * 2.0 + _rng.normal(0, 1e-3, _n),
    }
)
_y_class = _labels
_y_reg = _signal * 1.5 + _rng.normal(0, 0.3, _n)

# Mixed dtypes for the dtype-agnostic removers.
_amount = _rng.gamma(2.0, 10.0, _n)
_MIXED = pl.DataFrame(
    {
        "amount": _amount,
        "amount_dup": _amount,
        "store": _rng.choice(["north", "south", "east"], _n).tolist(),
        "country": ["DE"] * _n,
        "units": _rng.integers(0, 20, _n),
        "flag": [True] * _n,
    }
)

# featrs rejects a fit that keeps no feature; one sample makes every feature
# constant, and the error does not use the wording sklearn's check expects.
_ONE_SAMPLE = {
    "check_fit2d_1sample": (
        "featrs raises InvalidInputError when every feature is constant (as one sample is) "
        "with a message that lacks the '1 sample' wording the check looks for"
    )
}
# Supervised selectors take numeric targets only.
_SUPERVISED = {
    "check_dtype_object": (
        "y must be numeric; a non-numeric target raises InvalidInputError without the "
        "'Unknown label type' wording the check looks for"
    ),
    "check_fit2d_1sample": (
        "one sample has one class; featrs' f_classif rejects it with 'only 1 unique "
        "class(es)', not the '1 class' wording the check looks for"
    ),
}

CASES = [
    Case("VarianceThreshold", featrs.VarianceThreshold, _X, expected_failed_checks=_ONE_SAMPLE),
    Case(
        "VarianceThreshold-threshold",
        lambda: featrs.VarianceThreshold(threshold=0.5),
        _X,
        skip_check_estimator=(
            "threshold=0.5 removes every feature of some of sklearn's small synthetic "
            "datasets, so fit raises; the default-threshold case runs the checks"
        ),
    ),
    Case(
        "ConstantColumnRemover",
        featrs.ConstantColumnRemover,
        _MIXED,
        # Mixed dtypes become an object array; the case's own NumPy path is
        # covered with a numeric frame in test_selection.py.
        numpy_ok=False,
        expected_failed_checks=_ONE_SAMPLE,
    ),
    Case(
        "ConstantColumnRemover-numeric",
        featrs.ConstantColumnRemover,
        _X,
        expected_failed_checks=_ONE_SAMPLE,
    ),
    Case(
        "DuplicateColumnRemover",
        featrs.DuplicateColumnRemover,
        _MIXED,
        numpy_ok=False,
        skip_check_estimator="covered by the DuplicateColumnRemover-numeric case",
    ),
    Case("DuplicateColumnRemover-numeric", featrs.DuplicateColumnRemover, _X),
    Case(
        "SelectKBest",
        lambda: featrs.SelectKBest(k=2),
        _X,
        y=_y_class,
        expected_failed_checks=_SUPERVISED,
    ),
    Case(
        "SelectKBest-regression",
        lambda: featrs.SelectKBest(score_func="f_regression", k="all"),
        _X,
        y=_y_reg,
        expected_failed_checks={"check_dtype_object": _SUPERVISED["check_dtype_object"]},
    ),
    Case(
        "SelectPercentile",
        lambda: featrs.SelectPercentile(percentile=40),
        _X,
        y=_y_class,
        expected_failed_checks=_SUPERVISED,
    ),
    Case("CorrelationThreshold", featrs.CorrelationThreshold, _X),
    Case(
        "CorrelationThreshold-spearman",
        lambda: featrs.CorrelationThreshold(threshold=0.8, method="spearman"),
        _X,
    ),
    Case(
        "MutualInformationSelector",
        lambda: featrs.MutualInformationSelector(k=2),
        _X,
        y=_y_class,
        expected_failed_checks={"check_dtype_object": _SUPERVISED["check_dtype_object"]},
    ),
    Case(
        "MutualInformationSelector-regression",
        lambda: featrs.MutualInformationSelector(k=3, task="regression", n_neighbors=5),
        _X,
        y=_y_reg,
        expected_failed_checks={"check_dtype_object": _SUPERVISED["check_dtype_object"]},
    ),
]
