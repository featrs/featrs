"""Benchmark workloads: one entry per transformer, three implementations each.

Every workload compares featrs with scikit-learn and, where Polars can
express the same computation, a hand-written Polars implementation. Each
implementation is given its library's native input format, so a benchmark
measures the library and not a conversion it would never do in practice:

* featrs: a ``polars.DataFrame`` (nulls for missing values);
* scikit-learn: a float64 ``numpy.ndarray`` (``NaN`` for missing values);
* Polars: the same ``polars.DataFrame``, using expressions only.

The conversion cost of handing featrs a NumPy array or pandas frame instead
is measured separately (see ``conversion`` in ``run.py``).

A workload's ``fit`` returns fitted state; its ``transform`` maps a frame or
array with that state. All three implementations compute the same result;
``check.py`` verifies that before anything is timed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl


@dataclass(frozen=True)
class Impl:
    fit: Callable[[Any], Any]
    transform: Callable[[Any, Any], Any]


@dataclass(frozen=True)
class Workload:
    name: str
    #: "float" (numeric features) or "category" (string features).
    data: str
    featrs: Impl
    sklearn: Impl | None
    polars: Impl | None
    #: Largest feature count this workload runs at (output width can explode).
    max_features: int = 10_000
    #: Whether the workload can take missing values.
    missing_ok: bool = True


def _featrs(make: Callable[[], Any]) -> Impl:
    return Impl(fit=lambda X: make().fit(X), transform=lambda est, X: est.transform(X))


def _sk(make: Callable[[], Any]) -> Impl:
    return Impl(fit=lambda X: make().fit(X), transform=lambda est, X: est.transform(X))


def _pl_standard() -> Impl:
    def fit(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            [pl.all().mean().name.suffix("__mean"), pl.all().std(ddof=0).name.suffix("__std")]
        )

    def transform(stats: pl.DataFrame, df: pl.DataFrame) -> pl.DataFrame:
        row = stats.row(0, named=True)
        return df.with_columns(
            [(pl.col(c) - row[f"{c}__mean"]) / row[f"{c}__std"] for c in df.columns]
        )

    return Impl(fit, transform)


def _pl_minmax() -> Impl:
    def fit(df: pl.DataFrame) -> pl.DataFrame:
        return df.select([pl.all().min().name.suffix("__min"), pl.all().max().name.suffix("__max")])

    def transform(stats: pl.DataFrame, df: pl.DataFrame) -> pl.DataFrame:
        row = stats.row(0, named=True)
        return df.with_columns(
            [
                (pl.col(c) - row[f"{c}__min"]) / (row[f"{c}__max"] - row[f"{c}__min"])
                for c in df.columns
            ]
        )

    return Impl(fit, transform)


def _pl_maxabs() -> Impl:
    def fit(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(pl.all().abs().max())

    def transform(stats: pl.DataFrame, df: pl.DataFrame) -> pl.DataFrame:
        row = stats.row(0, named=True)
        return df.with_columns([pl.col(c) / row[c] for c in df.columns])

    return Impl(fit, transform)


def _pl_robust() -> Impl:
    def fit(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            [
                pl.all().median().name.suffix("__med"),
                (pl.all().quantile(0.75, "linear") - pl.all().quantile(0.25, "linear")).name.suffix(
                    "__iqr"
                ),
            ]
        )

    def transform(stats: pl.DataFrame, df: pl.DataFrame) -> pl.DataFrame:
        row = stats.row(0, named=True)
        return df.with_columns(
            [(pl.col(c) - row[f"{c}__med"]) / row[f"{c}__iqr"] for c in df.columns]
        )

    return Impl(fit, transform)


def _pl_mean_impute() -> Impl:
    def fit(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(pl.all().mean())

    def transform(stats: pl.DataFrame, df: pl.DataFrame) -> pl.DataFrame:
        row = stats.row(0, named=True)
        return df.with_columns([pl.col(c).fill_null(row[c]) for c in df.columns])

    return Impl(fit, transform)


def _pl_l2_normalize() -> Impl:
    def fit(df: pl.DataFrame) -> None:
        return None

    def transform(_: None, df: pl.DataFrame) -> pl.DataFrame:
        # Compute the row norms once. Writing `pl.col(c) / norm_expr` per
        # column re-evaluates the norm for every column, which made this
        # baseline both slow and, at 16 threads, exhaust memory.
        norm = df.select(pl.sum_horizontal(pl.all() ** 2).sqrt()).to_series()
        return df.select(pl.all() / pl.lit(norm))

    return Impl(fit, transform)


def _pl_variance_threshold() -> Impl:
    def fit(df: pl.DataFrame) -> list[str]:
        variances = df.select(pl.all().var(ddof=0)).row(0, named=True)
        return [c for c, v in variances.items() if v is not None and v > 0.0]

    def transform(keep: list[str], df: pl.DataFrame) -> pl.DataFrame:
        return df.select(keep)

    return Impl(fit, transform)


def _pl_one_hot() -> Impl:
    def fit(df: pl.DataFrame) -> dict[str, list[str]]:
        return {c: df[c].drop_nulls().unique().sort().to_list() for c in df.columns}

    def transform(cats: dict[str, list[str]], df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            [
                (pl.col(c) == v).fill_null(False).cast(pl.Float64).alias(f"{c}_{v}")
                for c, values in cats.items()
                for v in values
            ]
        )

    return Impl(fit, transform)


def workloads() -> list[Workload]:
    from sklearn import feature_selection as skf
    from sklearn import impute as ski
    from sklearn import preprocessing as skp

    import featrs

    out = [
        Workload(
            "StandardScaler",
            "float",
            _featrs(featrs.StandardScaler),
            _sk(skp.StandardScaler),
            _pl_standard(),
        ),
        Workload(
            "MinMaxScaler",
            "float",
            _featrs(featrs.MinMaxScaler),
            _sk(skp.MinMaxScaler),
            _pl_minmax(),
        ),
        Workload(
            "RobustScaler",
            "float",
            _featrs(featrs.RobustScaler),
            _sk(skp.RobustScaler),
            _pl_robust(),
        ),
        Workload(
            "MaxAbsScaler",
            "float",
            _featrs(featrs.MaxAbsScaler),
            _sk(skp.MaxAbsScaler),
            _pl_maxabs(),
        ),
    ]
    if hasattr(featrs, "SimpleImputer"):
        out.append(
            Workload(
                "SimpleImputer(mean)",
                "float",
                _featrs(lambda: featrs.SimpleImputer(strategy="mean")),
                _sk(lambda: ski.SimpleImputer(strategy="mean")),
                _pl_mean_impute(),
            )
        )
    if hasattr(featrs, "Normalizer"):
        out.append(
            Workload(
                "Normalizer(l2)",
                "float",
                _featrs(lambda: featrs.Normalizer(norm="l2")),
                _sk(lambda: skp.Normalizer(norm="l2")),
                _pl_l2_normalize(),
                missing_ok=False,
            )
        )
    if hasattr(featrs, "PowerTransformer"):
        out.append(
            Workload(
                "PowerTransformer(yeo-johnson)",
                "float",
                _featrs(featrs.PowerTransformer),
                _sk(skp.PowerTransformer),
                None,
                max_features=16,
            )
        )
    if hasattr(featrs, "QuantileTransformer"):
        out.append(
            Workload(
                "QuantileTransformer(uniform)",
                "float",
                _featrs(featrs.QuantileTransformer),
                # featrs fits on every row; scikit-learn subsamples 10k rows by
                # default, so give it the same full-data workload.
                _sk(lambda: skp.QuantileTransformer(subsample=None)),
                None,
            )
        )
    if hasattr(featrs, "VarianceThreshold"):
        out.append(
            Workload(
                "VarianceThreshold(0)",
                "float",
                _featrs(featrs.VarianceThreshold),
                _sk(skf.VarianceThreshold),
                _pl_variance_threshold(),
                missing_ok=False,
            )
        )
    if hasattr(featrs, "PolynomialFeatures"):
        out.append(
            Workload(
                "PolynomialFeatures(degree=2)",
                "float",
                _featrs(lambda: featrs.PolynomialFeatures(degree=2)),
                _sk(lambda: skp.PolynomialFeatures(degree=2)),
                None,
                max_features=16,
                missing_ok=False,
            )
        )
    if hasattr(featrs, "OneHotEncoder"):
        out.append(
            Workload(
                "OneHotEncoder",
                "category",
                # Raise featrs's dense-output safety budget (100M cells by
                # default) so the 1M-row case runs; sklearn has no such cap.
                _featrs(lambda: featrs.OneHotEncoder(max_output_cells=10**9)),
                _sk(lambda: skp.OneHotEncoder(sparse_output=False)),
                _pl_one_hot(),
                max_features=16,
                missing_ok=False,
            )
        )
    return out


def make_data(
    kind: str, n_rows: int, n_features: int, distribution: str, missing: float, seed: int = 0
) -> tuple[pl.DataFrame, np.ndarray]:
    """Return the same data as a Polars frame and as a NumPy array."""
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_features)]
    if kind == "category":
        # 20 categories per column, Zipf-like frequencies.
        probs = 1.0 / np.arange(1, 21)
        probs /= probs.sum()
        codes = rng.choice(20, size=(n_rows, n_features), p=probs)
        arr = np.char.add("c", codes.astype(str)).astype(object)
        df = pl.DataFrame({n: arr[:, i].astype(str) for i, n in enumerate(names)})
        return df, arr
    if distribution == "normal":
        arr = rng.normal(10.0, 3.0, size=(n_rows, n_features))
    elif distribution == "lognormal":
        arr = rng.lognormal(0.0, 1.5, size=(n_rows, n_features))
    else:
        raise ValueError(distribution)
    if missing > 0:
        arr[rng.random(arr.shape) < missing] = np.nan
    df = pl.DataFrame({n: arr[:, i] for i, n in enumerate(names)}).fill_nan(None)
    return df, arr
