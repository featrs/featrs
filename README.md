# featrs

[![Crates.io](https://img.shields.io/crates/v/featrs)](https://crates.io/crates/featrs)
[![Docs.rs](https://img.shields.io/docsrs/featrs)](https://docs.rs/featrs)
[![PyPI](https://img.shields.io/pypi/v/featrs)](https://pypi.org/project/featrs/)
[![Python](https://img.shields.io/pypi/pyversions/featrs)](https://pypi.org/project/featrs/)
[![CI](https://github.com/featrs/featrs/actions/workflows/ci.yml/badge.svg)](https://github.com/featrs/featrs/actions/workflows/ci.yml)
[![GitHub Stars](https://img.shields.io/github/stars/featrs/featrs?style=social)](https://github.com/featrs/featrs)
[![MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Feature engineering library for Rust and Python, inspired by scikit-learn.

Built on [Polars](https://pola.rs) — all transformations operate natively on `DataFrame` and preserve column names.

> **Read the write-up:** why a feature engineering API designed for NumPy arrays
> changes when it moves to named Polars columns, and what `AutoScaler` decides
> per column, is at
> [adityavikram.dev/blog/featrs-scikit-learn-for-rust](https://adityavikram.dev/blog/featrs-scikit-learn-for-rust).

## Installation

Rust:

```toml
[dependencies]
featrs = "0.7"
```

Python (3.11 or newer):

```bash
pip install featrs
```

See [Python](#python) for the optional extras and supported platforms.

## Python

The [`featrs` package on PyPI](https://pypi.org/project/featrs/) exposes 50
of the crate's transformers behind scikit-learn's estimator API: scalers,
imputers, encoders, discretizers, feature selection, text vectorizers,
datetime and time-series features, and the `Auto*` transformers. They are
the same Rust code, not a Python port.

```bash
pip install featrs                 # polars + numpy
pip install "featrs[pandas]"       # + pandas and pyarrow, for pandas input/output
pip install "featrs[sklearn]"      # + scikit-learn, for Pipeline / clone / check_estimator
pip install "featrs[all]"          # everything above
```

Wheels are built for CPython 3.11 and newer (one abi3 wheel per platform) on
Linux (x86_64 and aarch64, glibc 2.28 or newer), macOS (Apple silicon,
Intel) and Windows (x64). Elsewhere, including Alpine and other musl-based
Linux, pip builds from source, which needs Rust 1.91 or newer.

- **Inputs and outputs:** Polars, pandas or NumPy in; the same container
  type out by default, or choose with `set_output`. Polars and pandas keep
  column names, nulls and the dtypes of the columns a transformer does not
  change. NumPy input is converted to float64.
- **Speed at the boundary:** a Polars frame crosses into Rust without a
  copy (about 0.03-0.2 ms at any row count). NumPy and pandas input is
  converted first. Rust releases the GIL while it computes, so other Python
  threads keep running.
- **scikit-learn:** `get_params` / `set_params`, `clone`, `Pipeline`,
  `ColumnTransformer`, cross-validation, `get_feature_names_out` and
  `check_estimator`.
- **Pickling:** fitted transformers pickle, and load in the same featrs
  version. The exceptions are fitted `AutoScaler`, `AutoImputer` and
  `AutoTypeDetector`, which raise `SerializationError`.
- **Errors:** Rust errors become Python exceptions (subclasses of
  `featrs.exceptions.FeatrsError`); a Rust panic becomes
  `featrs.exceptions.InternalError` instead of crashing the interpreter.

```python
import polars as pl
import featrs
from sklearn.pipeline import make_pipeline

df = pl.DataFrame({
    "age": [23.0, 35.0, None, 52.0],
    "income": [32_000.0, 54_000.0, 61_000.0, 120_000.0],
    "city": ["Paris", "Lyon", "Paris", "Nice"],
})

pipe = make_pipeline(featrs.SimpleImputer(strategy="median"), featrs.StandardScaler())
out = pipe.fit_transform(df)   # polars.DataFrame; "city" passes through untouched
```

```mermaid
flowchart LR
    A["polars / pandas / NumPy"] --> B["featrs (Python)<br/>sklearn API, input conversion"]
    B -- "Arrow C Data Interface<br/>(Polars: no copy)" --> C["featrs._featrs<br/>PyO3 extension, GIL released"]
    C --> D["featrs crate<br/>Fit / Transform"]
    D --> C --> B --> E["same container as the input"]
```

**Differences from scikit-learn** worth knowing before switching:
`AutoImputer` only fills columns that had missing values at `fit`
(`SimpleImputer` fills every `Float64` column); `NaN` in a Polars float column stays `NaN` rather than becoming
null (in NumPy and pandas input it becomes null), and only the imputers
fill it; and numeric transformers act on `Float64` columns, passing other
columns through, but reject a frame that has no `Float64` column at all.

**[Python benchmarks](bindings/python/benchmarks/RESULTS.md)** (Ryzen 7 7700X,
10k–1M rows, 1 and 16 threads). Across 216 numeric cases, featrs with Polars
input beat scikit-learn with NumPy input in 197 fits and 187 transforms.
With NumPy input for both, featrs was faster in 134 fits and 71 transforms.
For example, on 1M rows × 64 columns of normal data with one thread,
`StandardScaler.transform` took 113 ms in featrs with Polars input, 282 ms
in featrs with NumPy input and 195 ms in scikit-learn.

[`docs/python.md`](docs/python.md) is the full guide: data conversion and
where copies happen, every difference from scikit-learn, pickling, threads,
the API table, and building from source.

## Quick start

```rust
use featrs::prelude::*;

let mut scaler = StandardScaler::new();
scaler.fit(data.clone())?;
let scaled = scaler.transform(data)?;
```

## Features

| Category | Component | Description |
|---|---|---|
| **Scaling** | `StandardScaler` | Z-score normalization (mean 0, variance 1) |
| | `MinMaxScaler` | Scale to `[0, 1]` or custom range |
| | `RobustScaler` | Scale using median and IQR (outlier-robust) |
| | `MaxAbsScaler` | Scale by maximum absolute value; training values map to `[-1, 1]`, sparsity preserved |
| | `AutoScaler` | Pick the scaler per column from the column's own statistics (sparsity, outliers, skew, kurtosis) |
| | `Winsorizer` | Clip extreme values at configurable quantiles (outlier capping) |
| | `OutlierClipper` | Clip outliers via IQR, Z-score, or MAD statistical fences |
| | `KBinsDiscretizer` | Bin continuous features into `n_bins` discrete bins (uniform, quantile, or k-means) as ordinal or one-hot |
| **Distribution Transforms** | `LogTransformer` | Apply `ln`, `log1p`, `log2`, `log10`, or a logarithm with a custom base |
| | `PowerTransformer` | Apply Yeo-Johnson or Box-Cox with a power fitted per column by maximum likelihood |
| | `QuantileTransformer` | Map values to a uniform or normal distribution using fitted quantiles |
| **Normalization** | `Normalizer` | Row-wise L1, L2, or Max normalization |
| | `Binarizer` | Threshold-based binarization; in Float64 columns, nulls and NaN pass through as null |
| **Encoding** | `OneHotEncoder` | Create binary dummy columns for categories; unseen categories error by default (`HandleUnknown`) |
| | `LabelEncoder` | Encode labels as `0..n_classes-1` integers |
| | `OrdinalEncoder` | Per-column category → integer encoding |
| | `CountEncoder` | Replace categories with their raw occurrence counts |
| | `FrequencyEncoder` | Replace categories with their observed relative frequencies |
| | `BinaryEncoder` | Encode categories as binary digit columns using `max(1, ceil(log₂(n_categories)))` columns |
| | `TargetEncoder` | Replace categories with the smoothed mean of a supervised target |
| | `LeaveOneOutEncoder` | Replace categories with a leave-one-out supervised target mean (no self-leak on training rows) |
| | `CyclicalEncoder` | Sin/cos encoding for cyclical features (hour, month) |
| | `FeatureHasher` | Hash strings into a fixed number of buckets |
| | `StringCleaner` | Trim, normalize case, and regex-replace string values |
| | `RareCategoryGrouper` | Group rare and unseen categories into `"Other"` |
| **Imputation** | `SimpleImputer` | Fill nulls with mean, median, mode, or constant |
| | `AutoImputer` | Pick the imputation strategy per column from the column's null fraction and skew |
| | `MissingIndicator` | Binary columns marking where values were missing |
| **Feature Generation** | `PolynomialFeatures` | Generate polynomial and interaction features |
| | `InteractionFeatures` | Append pairwise products of `Float64` columns, optionally including squares |
| | `RatioFeatures` | Append pairwise ratios of `Float64` columns, optionally in both directions |
| | `Lagger` | Create lag features for time-series forecasting |
| | `RollingAggregator` | Rolling window mean, std, min, max, sum |
| | `ExpandingAggregator` | Expanding (cumulative) window mean, sum, min, max, std |
| | `ExponentiallyWeightedMovingAverage` | EWMA mean, variance, and std with exponential decay |
| | `Difference` | Differencing (`x[t] - x[t-1]`) and percentage change |
| | `DatetimeFeatures` | Extract year/month/weekday/quarter/… components from date columns |
| | `TimeSince` | Elapsed time from a reference timestamp (`{column}_since_{unit}`) in seconds…weeks |
| | `HolidayEncoder` | Binary `{column}_is_holiday` indicator for a country's statutory holidays (US, GB, DE, FR, JP, IN) |
| **Text** | `CharacterNGramVectorizer` | Character n-gram term-count features (char, or char-within-word-boundary) |
| | `CountVectorizer` | Bag-of-words term counts from a tokenized text column |
| | `TFIDFVectorizer` | TF-IDF weights from a text column (word counts reweighted by inverse document frequency) |
| **Pipeline** | `Pipeline` | Sequentially chain multiple transformers |
| | `ColumnTransformer` | Apply different transformers to different columns |
| | `FeatureUnion` | Apply every transformer to the full input and concatenate the outputs |
| | `ConditionalPipeline` | Route each column to a transformer by dtype, name pattern, or custom predicate |
| | `CachedPipeline` | Cache each step's output and replay it for a repeated input |
| **Selection** | `VarianceThreshold` | Remove low-variance features |
| | `ConstantColumnRemover` | Drop columns of any dtype with at most one distinct non-null value by default |
| | `DuplicateColumnRemover` | Keep the first of each group of columns with identical dtypes and values |
| | `SelectKBest` | Select top-k features by statistical test (ANOVA F) |
| | `SelectPercentile` | Select the top N% of features by statistical test |
| | `CorrelationThreshold` | Drop features highly correlated with others |
| | `MutualInformationSelector` | Rank/select top-k features by mutual information with the target |
| **Auto** | `AutoTypeDetector` | Auto-detect column types (incl. numeric-string columns) and apply default transforms |
| | `AutoPipeline` | Infer a preprocessing plan from the frame and assemble a fitted, inspectable `Pipeline`: cleaning, encoding, imputation and scaling |
| **Schema** | `SchemaSpec` / `validate_schema` | Describe a transformer's required input columns and dtypes, check a frame before transforming, and report every mismatch in one error |
| **Output schema** | `FeatureNamesOut` | Report the exact output column names, in order, that a fitted transformer's `transform` emits — without materialising data. Implemented by every transformer and threaded through `Pipeline`, `ColumnTransformer`, `FeatureUnion`, `ConditionalPipeline`, and `CachedPipeline` |
| **Streaming** | `FitPartial` | Fit `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `VarianceThreshold`, `SimpleImputer`, `TargetEncoder` and `LeaveOneOutEncoder` one batch at a time, and with the `quantiles` feature `RobustScaler`, `Winsorizer`, `OutlierClipper`, `KBinsDiscretizer` and `QuantileTransformer` from approximate quantiles; `StreamingPipeline` chains the ones that fit on a `DataFrame` alone (not the two encoders), one pass per step; `TransformStreaming` transforms any stream of batches lazily |
| | `OnlineStatistics` | Running count, mean, variance, min and max in O(1) memory, mergeable across batches; approximate quantiles with the `quantiles` feature |
| | `PerColumnOnlineStatistics` | One `OnlineStatistics` per `Float64` column of a stream of `DataFrame` batches |
| **Diagnostics** | `DataQualityReport` | Summarise nulls, per-column stats and outliers, cardinality, duplicate rows/columns, constant columns, and the preprocessing it recommends |
| | `DriftDetector` (experimental) | Compare later data with a reference frame, column by column: Kolmogorov–Smirnov, chi-squared, PSI, Jensen-Shannon or Wasserstein |

## Cargo features

| Feature | What it enables |
|---|---|
| `lazy` | `LazyFrame` support (`FitLazy`, `TransformLazy`, `LazyPipeline`). Needs Rust 1.95+. |
| `parallel` | Spreads heavy fits and transforms over the rayon thread pool: text vectorizers and `StringCleaner`, `Normalizer`, `FeatureHasher`, `PowerTransformer`, `QuantileTransformer`, the string encoders, feature selection, batched scaler fits and others. Output is identical to the default build. |
| `quantiles` | Approximate quantiles from a t-digest, for `OnlineStatistics::new_with_quantiles` and for fitting the quantile-based transformers (`RobustScaler`, `Winsorizer`, `OutlierClipper` IQR, `KBinsDiscretizer` quantile, `QuantileTransformer`, `SimpleImputer` median) in batches. Adds the `tdigest` dependency. |
| `serde` | `Serialize`/`Deserialize` for every leaf transformer's parameters and finalized fitted state (pickling, saving fitted models); an in-progress `FitPartial` batch fit is not serialized, and the `Auto*` transformers and pipeline/automation types are excluded. Enables `polars/serde`. |
| `onnx` | Experimental: `export::onnx` exports a fitted `Pipeline` of `StandardScaler` steps as an ONNX model. Adds the `prost` dependency. |

## Examples

Every snippet is a fragment: it assumes a `df: DataFrame` is already in scope and
shows the transformer calls alone. Wrap the body in a function returning
`Result<_, featrs::traits::Error>` to run it as written.

### StandardScaler

```rust
use featrs::prelude::*;

let mut scaler = StandardScaler::new();
scaler.fit(df.clone())?;
let scaled = scaler.transform(df)?;
```

### AutoScaler

```rust
use featrs::prelude::*;

let mut scaler = AutoScaler::new();
scaler.fit(df.clone())?;
// Which scaler each Float64 column got, e.g. "StandardScaler+RobustScaler".
println!("{:?}", scaler.chosen_name());
let scaled = scaler.transform(df)?;
```

### Inverse transforms

Invertible transformers implement `InverseTransform`, which maps output features
back to the input domain. Scalers, `LogTransformer`, `PowerTransformer`, and
`QuantileTransformer` support it; encoders, binarizers, discretizers, and feature
selectors do not. Roundtrips are approximate, so compare with a tolerance.

```rust
use featrs::prelude::*;

let mut scaler = StandardScaler::new();
scaler.fit(df.clone())?;
let scaled = scaler.transform(df.clone())?;
// Original units again, e.g. to read model predictions as raw values.
let restored = scaler.inverse_transform(scaled)?;

// Capability discovery for a transformer you did not construct yourself.
assert!(scaler.is_invertible());
```

### Pipeline

```rust
use featrs::prelude::*;

let mut pipeline = Pipeline::new(vec![
    ("scale".into(), Box::new(StandardScaler::new())),
    ("poly".into(), Box::new(PolynomialFeatures::new(2)?)),
])?;
pipeline.fit(df.clone())?;
let result = pipeline.transform(df)?;
```

### ColumnTransformer

```rust
use featrs::prelude::*;

let ct = ColumnTransformer::new(
    vec![("scale".into(), Box::new(StandardScaler::new()), vec!["feat_a".into()])],
    Remainder::Passthrough,
);
```

### FeatureUnion

Every transformer receives the full input and their outputs are concatenated
horizontally. Transformers that preserve their input column names collide, so
pair the union with branches that emit distinct columns.

```rust
use featrs::prelude::*;

let mut union = FeatureUnion::new(vec![
    (
        "scaled_a".into(),
        Box::new(ColumnTransformer::new(
            vec![("s".into(), Box::new(StandardScaler::new()), vec!["feat_a".into()])],
            Remainder::Drop,
        )),
    ),
    (
        "scaled_b".into(),
        Box::new(ColumnTransformer::new(
            vec![("s".into(), Box::new(StandardScaler::new()), vec!["feat_b".into()])],
            Remainder::Drop,
        )),
    ),
])?;
union.fit(df.clone())?;
let result = union.transform(df)?;
```

### ConditionalPipeline

Instead of naming the columns each transformer receives, supply rules.
Every column goes to the first rule that matches it, so a column is
transformed once and never duplicated. Columns no rule matches go to the
optional `fallback` and are dropped without one.

```rust
use featrs::prelude::*;
use featrs::pipeline::conditional_pipeline::ColumnPredicate;

let mut cp = ConditionalPipeline::new()
    // Rules are tried in this order, so the name rule has to come before
    // `IsString` to claim `user_id` on a string column.
    .rule(ColumnPredicate::NameMatches(".*_id$".into()), Box::new(FeatureHasher::new(&["user_id"], 16)))
    .rule(ColumnPredicate::IsFloat64, Box::new(StandardScaler::new()))
    .rule(ColumnPredicate::IsString, Box::new(OneHotEncoder::new()))
    .fallback(Box::new(MissingIndicator::all()));
cp.fit(df.clone())?;
let routed = cp.transform(df)?;
// Which transformer claimed which column, in frame order.
for (column, label) in cp.assignments().unwrap_or(&[]) {
    println!("{column} -> {label}");
}
```

`ColumnPredicate::Custom` takes a `Fn(&Column) -> bool + Send + Sync` closure,
so data-dependent routing (cardinality, null fraction) works too. The closure
runs before any transformer and must not panic.

### CachedPipeline

Wraps a `Pipeline` and remembers each step's output, so re-transforming an
input it has already seen replays the cached frames instead of recomputing
them. The key is the input's schema (column names + dtypes) plus row count:
cheap, but blind to value changes that leave the schema alone, so it cannot tell
one frame from another of the same shape and height — use it only for repeated
calls on inputs known to be identical, and call `clear_cache()` before
transforming a different frame of the same shape. Entries are bounded by
`max_cache_entries` (default 16, oldest evicted first); `0` disables caching.

```rust
use featrs::prelude::*;

let pipeline = Pipeline::new(vec![
    ("scale".into(), Box::new(StandardScaler::new())),
    ("poly".into(), Box::new(PolynomialFeatures::new(2)?)),
])?;
let mut cached = CachedPipeline::new(pipeline).max_cache_entries(4);

cached.fit(df.clone())?;
let first = cached.transform(df.clone())?;  // computes and caches
let second = cached.transform(df)?;         // replayed from the cache
assert_eq!(cached.cache_size(), 1);
assert!(second.equals_missing(&first));

// Before transforming a different frame of the same shape, drop the stale entries.
cached.clear_cache();
```

### PolynomialFeatures (builder pattern)

```rust
use featrs::prelude::*;

let pf = PolynomialFeatures::builder()
    .degree(3)
    .include_bias(false)
    .interaction_only(true)
    .build()?;
```

### Feature Selection

```rust
use featrs::prelude::*;

let mut vt = VarianceThreshold::new(0.01);
vt.fit(features.clone())?;
let filtered = vt.transform(features)?;

let mut skb = SelectKBest::new(5, Box::new(FClassif::new()));
skb.fit(features.clone(), target)?;
let selected = skb.transform(features)?;
```

### Time Series — Lag Features

```rust
use featrs::prelude::*;

let mut lagger = Lagger::new(&["sales", "revenue"], &[1, 7, 30]);
lagger.fit(df.clone())?;
let lagged = lagger.transform(df)?;  // adds sales_lag_1, sales_lag_7, ...
```

### Time Series — Rolling Windows

```rust
use featrs::prelude::*;
use featrs::time_series::rolling::RollingFn;

let mut rolling = RollingAggregator::new(&["price"], 7, RollingFn::Mean);
rolling.fit(df.clone())?;
let result = rolling.transform(df)?;  // adds price_mean_7
```

### Time Series — Differencing

```rust
use featrs::prelude::*;

let mut diff = Difference::diff(&["sales"], 1);
diff.fit(df.clone())?;
let result = diff.transform(df)?;  // adds sales_diff_1

let mut pct = Difference::pct_change(&["price"], 1);
pct.fit(df.clone())?;
let result = pct.transform(df)?;  // adds price_pct_1
```

### Cyclical Encoding

```rust
use featrs::prelude::*;

let mut enc = CyclicalEncoder::new(&["hour"], 24);
enc.fit(df.clone())?;
let result = enc.transform(df)?;  // adds hour_sin, hour_cos
```

### Fitting in batches

Data larger than memory can be fitted one batch at a time with `FitPartial`:
`partial_fit` per batch, then `finalize_fit` (or `fit_batches` for an
iterator). `TransformStreaming::transform_batches` transforms a stream of
batches lazily, for every transformer.

| Fits in batches | Notes |
|---|---|
| `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `VarianceThreshold` | Running statistics in O(columns) memory |
| `SimpleImputer` | Mean, constant and most-frequent are exact; the median needs `quantiles` and is approximate |
| `TargetEncoder`, `LeaveOneOutEncoder` | Take `(features, target)` batches; one entry per category |
| `RobustScaler`, `Winsorizer`, `OutlierClipper` (IQR), `KBinsDiscretizer` (quantile), `QuantileTransformer` | Need `quantiles`; parameters come from a t-digest, so they are approximate |

`PowerTransformer` does not fit in batches yet ([#565](https://github.com/featrs/featrs/issues/565)).

```rust
use featrs::prelude::*;

let mut scaler = StandardScaler::new();
for batch in batches.iter().cloned() {   // e.g. chunks read from disk
    scaler.partial_fit(batch)?;
}
scaler.finalize_fit()?;                   // or: scaler.fit_batches(batches)?

for scaled in scaler.transform_batches(more_batches) {
    let scaled = scaled?;                 // one batch in memory at a time
}
```

`StreamingPipeline` chains steps that fit on a `DataFrame` alone and fits them
with one pass over the data per step, so the source is a closure that opens
the batches again each time:

```rust
let mut pipeline = StreamingPipeline::new(vec![
    ("standard".into(), Box::new(StandardScaler::new())),
    ("minmax".into(), Box::new(MinMaxScaler::new())),
])?;
pipeline.fit_batches(|| read_chunks().map(Ok))?;  // read_chunks() yields DataFrames
```

The fitted parameters match `fit` on the concatenated batches: exactly for
`MinMaxScaler` and `MaxAbsScaler`, and up to floating-point rounding for the
means and variances. The quantile-based fits are approximate. A
`LeaveOneOutEncoder` fitted in batches keeps no rows, so `transform` (and
`transform_batches`) is rejected: map `transform_unseen` over the batches
instead. Every batch must hold the `Float64` columns of the first. Each impl's
documentation lists how its batched fit can differ from `fit`.

### Feature Hasher

```rust
use featrs::prelude::*;

let mut fh = FeatureHasher::new(&["user_id", "category"], 100);
fh.fit(df.clone())?;
let hashed = fh.transform(df)?;  // 100 hashed columns
```

By default only the value is hashed, so the same string in `user_id` and
`category` lands in the same bucket. `.field_aware(true)` hashes the column
name with the value, so the two columns are hashed as separate features
(hash collisions remain possible). The hash input changes for every value,
so refit downstream models after switching it.

```rust
let mut fh = FeatureHasher::new(&["user_id", "category"], 100).field_aware(true);
```

Buckets come from XXH3-64 with fixed seeds, so a value lands in the same
bucket in every release from 0.7.0 on, on every target except big-endian
AArch64 (see the `FeatureHasher` docs). Hashed output can be stored, and a
model trained on it stays valid after an upgrade.

### Target encoding (leave-one-out)

```rust
use featrs::prelude::*;
use polars::prelude::*;

let x = df!(
    "city" => &["paris", "paris", "berlin", "berlin", "berlin"],
    "spend" => &[10.0_f64, 20.0, 30.0, 40.0, 50.0]
)?;
let y = df!("revenue" => &[100.0_f64, 120.0, 200.0, 220.0, 240.0])?;

let mut enc = LeaveOneOutEncoder::new().alpha(1.0);
enc.fit(x.clone(), y)?;

// Training rows: each row's category mean and smoothing prior both exclude its own target.
let encoded = enc.transform(x)?;

// Unseen rows: full-sample category means smoothed with alpha; unseen categories get the global mean.
let new_rows = enc.transform_unseen(df!("city" => &["paris", "tokyo"])?)?;
```

### AutoImputer

```rust
use featrs::prelude::*;

let mut imp = AutoImputer::new();
imp.fit(df.clone())?;
// Which strategy each Float64 column got, e.g. "Mean+Median".
println!("{:?}", imp.chosen_name());
let filled = imp.transform(df)?;
```

### Missing Indicator

```rust
use featrs::prelude::*;

let mut ind = MissingIndicator::all();
ind.fit(df.clone())?;
let marked = ind.transform(df)?;  // adds {col}_missing where nulls exist
```

### Auto-Type Detection

```rust
use featrs::prelude::*;

let mut atd = AutoTypeDetector::new()
    .cat_threshold(30)             // one-hot if < 30 unique values
    .hash_buckets(200)             // hash to 200 buckets otherwise
    .numeric_string_threshold(0.9); // >= 90% numeric-looking -> passthrough
atd.fit(df.clone())?;
let result = atd.transform(df)?;
```

### AutoPipeline

```rust
use featrs::prelude::*;
use featrs::traits::{Fit, Transform};

let mut auto = AutoPipeline::new(
    AutoPipelineConfig::default()
        .target("churned")                     // held out, never transformed
        .imputer(AutoImputerConfig::default()) // fill Float64 nulls
        .scaler(AutoScalerConfig::default())   // scale Float64 columns
        .cat_threshold(30),
);
auto.fit(df.clone())?;

// Review what was inferred before transforming.
for (name, _) in auto.prepared_pipeline()?.steps() {
    println!("{name}");
}

let features = auto.transform(df)?; // the target column is dropped
```

It drops all-null columns, removes constants, expands datetime components,
one-hot encodes low-cardinality strings, hashes or target-encodes
high-cardinality strings, and freezes the feature schema so `transform`
rejects drifted inputs.

### Data Quality Report

```rust
use featrs::prelude::*;

let report = DataQualityReport::from_dataframe(&df)?;
// Per-column findings and frame-level totals.
println!("{} nulls in {} cells", report.overall.total_nulls, report.overall.total_cells);
for r in &report.columns {
    println!("{}: {:?} cardinality, {} unique", r.name, r.cardinality, r.unique_count);
}
// Preprocessing suggestions: DropColumn, ImputeColumn, ScaleColumn, EncodeColumn,
// RemoveDuplicates (CleanStrings is reserved for a later revision).
for rec in &report.recommendations {
    println!("{rec:?}");
}
report.print_summary();      // to_markdown() written to stdout
let md = report.to_markdown();  // GitHub-friendly tables
```

### Drift Detection (experimental)

```rust
use featrs::prelude::*;

let mut detector = DriftDetector::default(); // or DriftDetector::new(DriftConfig { .. })
detector.fit(training_df)?;

let report = detector.detect(&production_df)?;
for name in &report.drifted_columns {
    println!("{name} has drifted");
}
for c in &report.per_column {
    // `status` says why a column was not tested.
    println!("{}: {:?} {:?} {:.3} p={:?}", c.column, c.status, c.test, c.statistic, c.p_value);
}
```

By default numeric columns get a Kolmogorov–Smirnov test and categorical ones a
chi-squared test. Set `DriftConfig::test` for PSI, Jensen-Shannon or
Wasserstein.

## Roadmap

Work is tracked in [GitHub milestones](https://github.com/featrs/featrs/milestones). Open issues are grouped by release so contributors can pick a target and see what ships with it.

| Milestone | Focus | Target |
|---|---|---|
| [v0.4.0](https://github.com/featrs/featrs/milestone/1) | New transformers: scalers, encoders, cleaners | Released (Aug 2026) |
| [v0.4.1](https://github.com/featrs/featrs/milestone/7) | Correctness fixes for encoders, discretizers, and variance | Released (Sep 2026) |
| [v0.5.0](https://github.com/featrs/featrs/milestone/2) | Text, time-series, feature selection | Released (Oct 2026) |
| [v0.6.0](https://github.com/featrs/featrs/milestone/3) | Pipeline composition & automation (FeatureUnion, AutoPipeline, SchemaValidator) | Released (Nov 2026) |
| [v0.7.0](https://github.com/featrs/featrs/milestone/4) | Performance workstream (benchmarks, Polars-native kernels, rayon, ahash) + LazyFrame & streaming | Released (Dec 2026) |
| [v0.8.0](https://github.com/featrs/featrs/milestone/5) | Quality & docs hardening (lints, doc tests) | Dec 2026 |
| [v1.0.0](https://github.com/featrs/featrs/milestone/6) | Persistence (serde), tracing, ONNX export, pipeline versioning | Mar 2027 |

The performance milestones are ordered: benchmarks (Phase 0) land first, then Polars-native kernels, rayon, and ahash. ahash must stabilize before serde persistence ships so the on-disk hash format never changes.

New contributors: start with a `good first issue` in the next milestone.

## Resources

- [Crates.io](https://crates.io/crates/featrs)
- [Docs.rs](https://docs.rs/featrs)
- [PyPI](https://pypi.org/project/featrs/)
- [Python guide](docs/python.md)
- [GitHub](https://github.com/featrs/featrs)

## Star History

[![Star History](https://starchart.cc/featrs/featrs.svg?variant=adaptive)](https://starchart.cc/featrs/featrs)

## License

MIT
