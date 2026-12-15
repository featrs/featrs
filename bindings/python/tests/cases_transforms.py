from __future__ import annotations

import numpy as np
import polars as pl

import featrs

from cases import Case

_rng = np.random.default_rng(7)
_N = 60

# Strictly positive, right-skewed columns: valid for every log and Box-Cox.
_POS = pl.DataFrame(
    {
        "income": _rng.lognormal(10, 0.8, _N),
        "age": _rng.uniform(18, 90, _N),
        "ratio": _rng.uniform(0.01, 1.0, _N),
    }
)
# Mixed-sign, partly heavy-tailed columns.
_MIXED = pl.DataFrame(
    {
        "temp": _rng.normal(12, 8, _N),
        "delta": _rng.standard_t(3, _N),
        "load": _rng.exponential(2.0, _N),
    }
)
# Outliers to clip.
_OUTLIERS = pl.DataFrame(
    {
        "price": np.concatenate([_rng.normal(100, 10, _N - 3), [400.0, -150.0, 900.0]]),
        "qty": _rng.poisson(5, _N).astype(np.float64),
    }
)

# scikit-learn's check data is centred on 0, so it holds values outside the
# domain of log1p (x <= -1) and Box-Cox (x <= 0), which featrs rejects at fit
# (InvalidInputError). The positive_only tag cannot help: it shifts the data
# to start at 0 (still outside the Box-Cox and log domains) and requires the
# error message "Negative values in data".
_DOMAIN_CHECKS = [
    "check_estimators_fit_returns_self",
    "check_estimators_overwrite_params",
    "check_n_features_in_after_fitting",
    "check_positive_only_tag_during_fit",
    "check_readonly_memmap_input",
    "check_transformer_data_not_an_array",
    "check_transformer_general",
    "check_transformer_preserve_dtypes",
]
_LOG_FAILS = {
    c: "check data has values <= -1, outside log1p's domain; check_positive=True rejects them"
    for c in _DOMAIN_CHECKS
}
_BOX_COX_FAILS = {
    c: "check data has values <= 0, which Box-Cox rejects"
    for c in [
        *_DOMAIN_CHECKS,
        "check_estimators_dtypes",
        # Fails at fit on the domain check, before pickling is attempted.
        "check_estimators_pickle",
        "check_pipeline_consistency",
    ]
}

# Standardizing a one-sample (constant) column divides by zero; featrs raises
# ComputationError instead of scaling by 1.
_ONE_SAMPLE = {
    "check_fit2d_1sample": "PowerTransformer(standardize=True) rejects a constant column "
    "(one sample is constant) instead of leaving it unscaled"
}

_NAMED_COLUMNS = "names columns that NumPy input (x0, x1, ...) does not have"

CASES = [
    Case("LogTransformer", featrs.LogTransformer, _POS, expected_failed_checks=_LOG_FAILS),
    Case(
        "LogTransformer-base2-subset",
        lambda: featrs.LogTransformer(method="log", base=2.0, columns=("income", "age")),
        _POS,
        numpy_ok=False,
        skip_check_estimator=_NAMED_COLUMNS,
    ),
    Case(
        "LogTransformer-unchecked-log10",
        lambda: featrs.LogTransformer(method="log10", check_positive=False),
        _POS,
    ),
    Case("PowerTransformer", featrs.PowerTransformer, _MIXED, expected_failed_checks=_ONE_SAMPLE),
    Case(
        "PowerTransformer-box-cox",
        lambda: featrs.PowerTransformer(method="box-cox"),
        _POS,
        expected_failed_checks={**_ONE_SAMPLE, **_BOX_COX_FAILS},
    ),
    Case(
        "PowerTransformer-no-standardize",
        lambda: featrs.PowerTransformer(standardize=False),
        _MIXED,
    ),
    Case("QuantileTransformer", lambda: featrs.QuantileTransformer(n_quantiles=20), _MIXED),
    Case(
        "QuantileTransformer-normal",
        lambda: featrs.QuantileTransformer(n_quantiles=50, output_distribution="normal"),
        _MIXED,
    ),
    Case("Normalizer", featrs.Normalizer, _MIXED),
    Case("Normalizer-l1", lambda: featrs.Normalizer(norm="l1"), _MIXED),
    Case("Normalizer-max", lambda: featrs.Normalizer(norm="max"), _MIXED),
    Case("Binarizer", lambda: featrs.Binarizer(threshold=1.5), _MIXED),
    Case("KBinsDiscretizer", featrs.KBinsDiscretizer, _MIXED),
    Case(
        "KBinsDiscretizer-quantile-onehot",
        lambda: featrs.KBinsDiscretizer(n_bins=3, strategy="quantile", encode="onehot-dense"),
        _MIXED,
    ),
    Case(
        "KBinsDiscretizer-kmeans-drop-first",
        lambda: featrs.KBinsDiscretizer(
            n_bins=4, strategy="kmeans", encode="onehot-dense-drop-first"
        ),
        _MIXED,
        expected_failed_checks={
            "check_fit2d_1sample": "one sample gives a single bin, and dropping the first "
            "(only) bin would remove the feature, so featrs rejects it",
        },
    ),
    Case("Winsorizer", featrs.Winsorizer, _OUTLIERS),
    Case(
        "Winsorizer-subset",
        lambda: featrs.Winsorizer(quantiles=(0.1, 0.9), columns=("price",)),
        _OUTLIERS,
        numpy_ok=False,
        skip_check_estimator=_NAMED_COLUMNS,
    ),
    Case("OutlierClipper", featrs.OutlierClipper, _OUTLIERS),
    Case("OutlierClipper-zscore", lambda: featrs.OutlierClipper(method="zscore", k=2.0), _OUTLIERS),
    Case("OutlierClipper-mad", lambda: featrs.OutlierClipper(method="mad"), _OUTLIERS),
    Case(
        "AutoScaler",
        featrs.AutoScaler,
        pl.concat([_MIXED, _OUTLIERS], how="horizontal"),
        picklable=False,
        expected_failed_checks={
            "check_estimators_pickle": "AutoScaler's fitted state holds its chosen scalers "
            "as trait objects, which cannot be serialized",
        },
    ),
    Case(
        "AutoScaler-robust",
        lambda: featrs.AutoScaler(strategy="robust"),
        _OUTLIERS,
        picklable=False,
        expected_failed_checks={
            "check_fit2d_1sample": "a forced RobustScaler rejects a zero-IQR column "
            "(one sample has zero IQR) instead of scaling it by 1",
            "check_estimators_pickle": "AutoScaler's fitted state holds its chosen scalers "
            "as trait objects, which cannot be serialized",
        },
    ),
]
