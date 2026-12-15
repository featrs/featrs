from __future__ import annotations

import numpy as np
import polars as pl

import featrs

from cases import Case

_rng = np.random.default_rng(0)
_N = 40
_city = _rng.choice(["Delhi", "Mumbai", "Pune", "Chennai", "Kolkata"], _N).tolist()
_city[3] = None
_city[17] = None
_plan = _rng.choice(["basic", "pro", "enterprise"], _N, p=[0.5, 0.35, 0.15]).tolist()

# Realistic mixed frame: string categoricals (with nulls) next to numeric columns.
_X = pl.DataFrame(
    {
        "city": pl.Series(_city, dtype=pl.String),
        "plan": _plan,
        "age": _rng.normal(35, 9, _N),
        "visits": _rng.integers(0, 20, _N),
    }
)
# Encoders with integer (UInt32) output keep nulls as null, and pandas turns a
# nullable integer column into float64, so test_pandas_round_trip would compare
# Float64 to UInt32. Their contract cases use null-free columns; null handling
# is tested in test_encoding.py.
_X_no_nulls = _X.with_columns(pl.col("city").fill_null("Agra"))
_X_strings = _X_no_nulls.select("city", "plan")
_y = (_rng.random(_N) * 100).round(2)

_MESSY = pl.DataFrame(
    {
        "name": ["  Ada   LOVELACE ", "grace hopper", None, "ALAN\tturing  ", " émile  Borel"] * 4,
        "code": ["A-001", "b-002", "C-003", None, "e-005"] * 4,
        "score": np.arange(20, dtype=np.float64),
    }
)

_INT_CODES = "{} emits UInt32 {} instead of preserving the float64 input dtype"
_STRING_OUTPUT = (
    "{} returns String columns; scikit-learn's transformer checks compare outputs "
    "numerically (subtraction / assert_allclose), which cannot apply to strings"
)
_NUMERIC_TARGET = (
    "featrs requires a numeric target: check_dtype_object passes string labels, which are "
    "rejected with InvalidInputError ('expected Float64') rather than scikit-learn's "
    "'Unknown label type' message"
)
_LOO_TRAINING_FRAME = (
    "LeaveOneOutEncoder.transform only accepts the exact training frame and raises "
    "InvalidInputError for {} (new data goes through transform_unseen)"
)

CASES = [
    Case("OneHotEncoder", featrs.OneHotEncoder, _X),
    Case(
        "OneHotEncoder-drop-first-ignore",
        lambda: featrs.OneHotEncoder(drop_first=True, handle_unknown="ignore"),
        _X,
    ),
    Case(
        "LabelEncoder",
        featrs.LabelEncoder,
        _X_no_nulls.select("city"),
        skip_check_estimator=(
            "LabelEncoder.fit takes a frame with exactly one column and is bound to that "
            "column; scikit-learn's checks fit on arrays with several columns"
        ),
    ),
    Case(
        "OrdinalEncoder",
        featrs.OrdinalEncoder,
        _X_strings,
        expected_failed_checks={
            "check_transformer_preserve_dtypes": _INT_CODES.format(
                "OrdinalEncoder", "category codes"
            )
        },
    ),
    Case(
        "OrdinalEncoder-ignore",
        lambda: featrs.OrdinalEncoder(handle_unknown="ignore"),
        _X_strings,
        expected_failed_checks={
            "check_transformer_preserve_dtypes": _INT_CODES.format(
                "OrdinalEncoder", "category codes"
            )
        },
    ),
    Case(
        "CountEncoder",
        featrs.CountEncoder,
        _X_no_nulls,
        expected_failed_checks={
            "check_transformer_preserve_dtypes": _INT_CODES.format("CountEncoder", "counts")
        },
    ),
    Case("FrequencyEncoder", featrs.FrequencyEncoder, _X),
    Case(
        "BinaryEncoder",
        featrs.BinaryEncoder,
        _X_no_nulls,
        expected_failed_checks={
            "check_transformer_preserve_dtypes": _INT_CODES.format("BinaryEncoder", "bit columns")
        },
    ),
    Case(
        "TargetEncoder",
        featrs.TargetEncoder,
        _X,
        _y,
        expected_failed_checks={"check_dtype_object": _NUMERIC_TARGET},
    ),
    Case(
        "TargetEncoder-unsmoothed",
        lambda: featrs.TargetEncoder(smooth=0.0),
        _X,
        _y,
        expected_failed_checks={"check_dtype_object": _NUMERIC_TARGET},
    ),
    Case(
        "LeaveOneOutEncoder",
        lambda: featrs.LeaveOneOutEncoder(alpha=2.0),
        _X,
        _y,
        # transform(X_train) applies the same leave-one-out encodings as
        # fit_transform, so the two agree on the training frame.
        transform_matches_fit_transform=True,
        # test_numpy_input transforms a column subset, which LOO rejects for
        # the same reason as any non-training frame (tested in test_encoding).
        numpy_ok=False,
        expected_failed_checks={
            "check_dtype_object": _NUMERIC_TARGET,
            "check_methods_sample_order_invariance": _LOO_TRAINING_FRAME.format(
                "a row-permuted training frame"
            ),
            "check_methods_subset_invariance": _LOO_TRAINING_FRAME.format(
                "a row subset of the training frame"
            ),
            "check_fit_idempotent": _LOO_TRAINING_FRAME.format("a held-out test split"),
        },
    ),
    Case("FeatureHasher", lambda: featrs.FeatureHasher(n_features=16), _X),
    Case(
        "FeatureHasher-field-aware",
        lambda: featrs.FeatureHasher(n_features=8, columns=["plan", "city"], field_aware=True),
        _X,
        numpy_ok=False,
        skip_check_estimator=(
            "this case selects the named columns 'plan' and 'city', which scikit-learn's "
            "x0..xN arrays do not have; the FeatureHasher case runs check_estimator"
        ),
    ),
    Case(
        "RareCategoryGrouper",
        lambda: featrs.RareCategoryGrouper(min_frequency=8, treat_null_as_rare=True),
        _X,
        skip_check_estimator=_STRING_OUTPUT.format("RareCategoryGrouper"),
    ),
    Case(
        "RareCategoryGrouper-fraction",
        lambda: featrs.RareCategoryGrouper(columns=["city"], min_frequency=0.2, other_label="rare"),
        _X,
        numpy_ok=False,
        skip_check_estimator=_STRING_OUTPUT.format("RareCategoryGrouper"),
    ),
    Case(
        "StringCleaner",
        lambda: featrs.StringCleaner(
            trim=True,
            collapse_internal_ws=True,
            case_style="title",
            replacements=[(r"^(\w)-0*(\d+)$", "${1}#$2")],
        ),
        _MESSY,
        skip_check_estimator=_STRING_OUTPUT.format("StringCleaner"),
    ),
]
