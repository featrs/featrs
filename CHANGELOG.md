# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Optional `onnx` feature (experimental): `export::onnx::export_pipeline_to_onnx`
  and `save_pipeline_to_onnx` export a fitted `Pipeline` of `StandardScaler`
  steps as an ONNX model. Other steps are an error that names the step. The
  module docs say where a model differs from `transform`: overflow gives an
  infinite value instead of an error, and nulls are not supported (part of #90).
- `StreamingPipeline::resume_fit_batches`, which continues fitting from the
  first step without a finished fit after a failed `fit_batches` or
  `resume_fit_batches` call instead of refitting earlier steps (#788).
- `DriftDetector` (experimental) in `src/automation/drift_detector.rs`: fit it
  on a reference frame, then `detect` reports which columns of a later frame
  have shifted, using a Kolmogorov–Smirnov, chi-squared, PSI, Jensen-Shannon
  or Wasserstein comparison per column (#92).
- `FClassif` (so `SelectKBest` and `SelectPercentile` with `f_classif`) and
  `MutualInformationSelector` with `MITask::Classification` accept `String` and
  `Categorical` class names as the target, scored as class indices. Regression
  targets must still be `Float64` (#692).
- Fitted statistics of the scalers: `StandardScaler::mean` and `std`,
  `MinMaxScaler::data_min_max` and `fitted_feature_range`,
  `RobustScaler::center` and `scale`, and `MaxAbsScaler::max_abs`. The
  Python scalers expose them as scikit-learn's fitted attributes (`mean_`,
  `var_`, `scale_`, `data_min_`, `data_max_`, `data_range_`, `min_`,
  `center_`, `max_abs_`), in input order (part of #688).
- Fitted state of the imputers: `SimpleImputer::statistics` (the fill value
  of each column) and `MissingIndicator::columns` (the columns marked). The
  Python classes expose them as `SimpleImputer.statistics_` and
  `MissingIndicator.features_` (part of #688).
- Fitted categories of the encoders: `OneHotEncoder::categories`,
  `OrdinalEncoder::categories` and `LabelEncoder::classes`, exposed in Python
  as `categories_` and `classes_` (part of #688).
- Fitted state of `PowerTransformer` (`lambdas`), `QuantileTransformer`
  (`quantiles`) and the text vectorizers (`vocabulary`, and `idf` of
  `TFIDFVectorizer`), exposed in Python as `lambdas_`, `quantiles_`,
  `vocabulary_` and `idf_` (part of #688).
- Optional `serde` feature: `Serialize`/`Deserialize` for the parameters and
  fitted state of every leaf transformer. The `Auto*` transformers, pipeline
  and automation types, and an in-progress `FitPartial` batch fit are not
  serialized. Serialized fitted state is only guaranteed to load with the
  same featrs version.
- Python bindings in `bindings/python` (PyPI package `featrs`, not yet
  published). They are built with PyO3 and maturin as a separate,
  unpublished workspace crate and expose every transformer with
  scikit-learn's estimator API. Polars input reaches Rust without a copy,
  pandas and NumPy input is converted, and the GIL is released. Fitted
  transformers can be pickled. See `docs/python.md`. The Rust crate's API is
  unchanged.
- `Transform::transform_batch`, a provided method that transforms one batch of
  a stream. It calls `transform` unless a transformer overrides it (#646).

### Changed

- `TFIDFVectorizer.fit` no longer checks `max_output_cells`. If the dense
  output would exceed the limit, `transform` now raises the error. You can
  fit on the full corpus and transform it in smaller batches (#790).

### Changed (breaking)

- `DataFrameTransformer` has `Any` as a supertrait, so a type that borrows
  data no longer implements it. `Pipeline` and the other compositions already
  refused such a type as a step (part of #90).
- Python `LeaveOneOutEncoder.transform` encodes any frame with the
  full-sample smoothed category means (what `transform_unseen` did), so the
  encoder works in a scikit-learn `Pipeline` that predicts on new data.
  `fit_transform` still leaves each row's own target out. `transform_unseen`
  is a deprecated alias (#686).
- `PolynomialFeatures` names a power with its exponent: `a^2` (was `a^`), and
  a product with powers as `a^2_b_inter`. Products of distinct columns keep
  their `a_b_inter` names. `degree >= 3` without `interaction_only` now works,
  in Rust and Python, instead of failing on colliding names (#691).
- `AutoTypeDetector` names a hashed column's outputs after it:
  `<column>_hashed_0` (was `hashed_0`), as one-hot outputs are
  `<column>_<value>`. Two high-cardinality columns used to emit the same
  `hashed_*` names, so `transform` always failed on them (#260).
- `SelectKBest`, `SelectPercentile` and `MutualInformationSelector` emit
  the selected columns in input order instead of highest score first, so
  `transform` matches `get_support()` and `get_feature_names_out()` as in
  scikit-learn. Which columns are selected is unchanged, and `scores()`
  still lists the scores highest first (#687).
- `SimpleImputer` learns a fill value for every `Float64` column, so a value
  that first goes missing at `transform` is filled instead of passed through.
  Every `Float64` column of the fit frame is now required at `transform`
  (#202).
- `RollingAggregator` now limits work across all columns in each transform
  to 100 million units by default. Mean, sum and standard deviation count
  each element in complete windows without nulls. Min and max count rows
  plus elements in windows that need a full fold to preserve NaN or signed
  zero results. Set `max_rolling_work` in Rust or Python to adjust the limit
  (#602).
- In Rust and Python, `Lagger` and `Difference` now require periods of at
  least 1, including percentage changes. A single zero or negative lag
  rejects the entire list at fit. Zero used the current row and negative
  periods read future rows. Remove zero periods and compute intentional
  leads separately before calling these transformers (#220, #638).
- `Lagger`, `Difference`, `CyclicalEncoder` and `RollingAggregator` return
  `Error::InvalidInput` from `fit`, `transform` and `feature_names_out` when a
  generated name (such as `x_lag_1`) already exists, instead of silently
  overwriting that column (#219). This includes a column configured twice and
  a frame that already went through the same transformer.
- `ExpandingAggregator` does the same (#592). It used to replace an input
  column named like a generated one (such as `x_expanding_mean`), as its
  documentation described; `fit`, `transform` and `feature_names_out` now
  return `Error::InvalidInput` instead.

- `PolynomialFeatures::builder()` now defaults to `include_bias(true)`, as its
  documentation, `PolynomialFeatures::new` and `Default` already said
  (#543). The builder used to default to `false`, so
  `builder().degree(n).build()` now emits a `bias` column and rejects an input
  column named `bias` at `fit`. Call `.include_bias(false)` to keep the
  previous output.
- `ColumnTransformer` keeps a transformer's error variant instead of
  reporting every `fit` and `transform` failure as `Error::Computation`
  (#223). Errors from `AutoImputer`, `AutoScaler` and `AutoPipeline` that
  start in a delegated transformer change with it: for example, a
  non-finite `AutoImputer` fill and the `AutoPipeline` one-hot
  `max_output_cells` budget now return `Error::InvalidInput`. Callers that
  matched `Error::Computation` for those errors need to match the delegate's
  variant.
- `LabelEncoder` and `OrdinalEncoder` reject a category that was not seen
  during `fit` with `Error::InvalidInput` instead of encoding it as null,
  matching `OneHotEncoder` (#231, #197). Both take
  `.handle_unknown(HandleUnknown::Ignore)` to keep the null. `LabelEncoder`
  also requires its input to be exactly the fitted column, by name, in
  `transform` and `feature_names_out`. It used to encode whatever column came
  first, and panicked on a frame with no columns (#193).
- `VarianceThreshold` now keeps a feature only when its variance is strictly
  greater than the threshold, as scikit-learn does (#279). The default
  `threshold = 0.0` therefore removes constant columns (and a column with one
  finite value) instead of keeping every column, and a variance exactly equal
  to a positive threshold is dropped. A non-constant column whose variance
  underflows to `0.0` is still kept at the default threshold. When no feature
  passes, `fit` and `finalize_fit` return `Error::InvalidInput` as before, so
  the default threshold now errors on a frame of constant columns.
- `AutoPipeline::fit` applies `max_output_cells` only to the encoders in the
  fitted plan (#621). A high-cardinality column that is target-encoded is no
  longer rejected over the rows x `hash_buckets` of a hasher the plan does not
  use. When the plan does hash, the hasher's budget error at `fit` now returns
  `Error::InvalidInput`, like the one-hot budget error, instead of
  `Error::Computation`.

### Fixed

- `AutoPipeline::prepared_pipeline()` now includes a leading `"validate_schema"`
  step that removes the configured target column when present and enforces the
  frozen feature schema (column set, dtypes, and order), so calling
  `transform`, `transform_batch`, or `feature_names_out` on the returned
  `Pipeline` cannot leak raw target labels or bypass schema validation.
  Assembled plans always start with `"validate_schema"` (replacing the
  pass-through `"identity"` step when no other step applies), and
  `feature_names_out` now rejects duplicate target names instead of filtering
  them out (#818).
- `serde_json` now round-trips valid fitted `OutlierClipper`, `SelectKBest`,
  and `SelectPercentile` instances that hold non-finite bounds or scores
  (such as constant-column `OutlierClipper` pass-through bounds or `+inf`
  perfect-separation scores), encoding non-finite values as `"inf"`, `"-inf"`,
  or `"NaN"` in human-readable formats while keeping binary formats unchanged.
  `OutlierClipper::transform` also rejects tampered `NaN` bounds with an
  error instead of flattening or panicking (#821).
- A batch that fails in `FitPartial::fit_batches` now drops the statistics of
  the batches before it, so a later `finalize_fit` returns an error instead of
  fitting on part of the data (#789).
- Python: NumPy output is always writeable and never shares memory with the
  input. A selector that kept every column, such as `VarianceThreshold` or
  `CorrelationThreshold`, returned a read-only array, and for Fortran-order
  `float64` input that array was a view of the caller's data (#787).
- `DatetimeFeatures.transform` no longer panics on a column with a timezone
  and a null whose stored value is out of range, as in a pandas column with
  `NaT`. A null gives null features. A `Datetime` that is not null and lies
  outside the years -262143 to 262142 in UTC returns `Error::InvalidInput`
  instead of panicking (#785).
- `QuantileTransformer` finds the whole run of equal fitted quantiles that a
  frequent value leaves, and gives the value the middle rank of that run.
  Rounding could leave the run out of order, and the rank could then be far
  off (0.98 instead of 0.58 in one case). The fitted quantiles now always
  ascend, and some others change in the last digit. Refit a saved transformer
  to get the corrected quantiles (#786).
- `AutoScaler` no longer chooses a different scaler when the same data is in
  smaller units. It compared the standard deviation and the IQR with a fixed
  `1e-12`; a column now counts as constant when its minimum equals its
  maximum, as in `StandardScaler` (#742).
- `FClassif` leaves out rows with a `NaN` or infinite feature value, as it does
  nulls and as `FRegression` does. A single `NaN` used to rank the column last,
  and an infinity was an error (#740).
- `CachedPipeline` names itself, not `Pipeline`, when a step returns the wrong
  number of rows or no columns (#745).
- `SelectPercentile` no longer keeps one column too many for a percentile that
  an `f32` rounds up, such as `0.8` of 125 columns (#741).
- `LazyPipeline::feature_names_out` returns `Error::InvalidInput` for a step
  that returns no columns, as `Pipeline` does (#746).
- Python: every transformer with a `columns` parameter accepts one name as a
  plain string. `LogTransformer`, `Winsorizer`, `OutlierClipper`,
  `MissingIndicator`, `FeatureHasher`, `RareCategoryGrouper` and
  `StringCleaner` used to reject it (#743).
- `OrdinalEncoder::fit` returns `Error::InvalidInput` for a frame with 0 rows,
  like the other encoders, instead of marking itself fitted with no categories
  (#744).
- Loading saved state whose parts do not match, such as an edited file, no
  longer makes `transform` panic or skip columns without an error. It now
  returns `Error::Computation` in `BinaryEncoder`, `FrequencyEncoder`,
  `TargetEncoder`, `LeaveOneOutEncoder`, `MaxAbsScaler`, `KBinsDiscretizer`,
  `CountVectorizer`, `TFIDFVectorizer` and `CharacterNGramVectorizer` (#747).
- Python: `get_feature_names_out(input_features)` of a transformer fitted on an
  array uses the given names in generated names too (`a_lag_1`, `a_x_b`), which
  kept `x0`, `x1` before (#659).
- `SelectKBest` ranks a `NaN` score after every number, `-inf` included,
  as `SelectPercentile` does. It used to rank `NaN` first and select that
  column over every finite score (#226).
- `AutoPipeline` encodes a target-encoded column that is never present on a
  row with a target as the target prior, as an unseen category is. It used to
  pass that column through as `String`, so the output was not all numeric
  (#644).
- `transform_batches` transforms every batch when a `CachedPipeline` is
  involved, directly or inside another pipeline type. Batches with the same
  schema and row count used to return the first batch's output (#646).
- `AutoTypeDetector.fit` rejects a plan whose generated names collide with
  another output, such as a one-hot `cat_a` next to an input column `cat_a`.
  It used to fit and then fail every `transform` with polars'
  duplicate-column error (#260).
- `Difference`, `RollingAggregator`, `ExpandingAggregator` and
  `ExponentiallyWeightedMovingAverage` return `null` instead of `±inf` for a
  result beyond the `f64` range from finite input, such as the rolling sum of
  `[f64::MAX, f64::MAX]`. Later representable results are kept (#556).
- Python: without `set_output`, `transform` follows scikit-learn's global
  `transform_output` config when scikit-learn is imported. `OrdinalEncoder`,
  `CountEncoder` and `BinaryEncoder` no longer claim to preserve `float64` in
  `__sklearn_tags__` (#689).
- `Winsorizer` clips at the exact data point when a quantile falls on one.
  Going through a percentage turned `quantiles(0.29, 0.57)` on `0..=100` into
  `28.999999999999996` and `56.99999999999999` (#654).
- `OnlineStatistics` moves its origin to the mean once the values have
  cancelled, so a later small value is not rounded away: `1e16, -1e16, 1.0`
  (added or merged) had mean 0 instead of 1/3 (#655).
- `StandardScaler` and `MinMaxScaler` `transform_lazy` fail the collect on a
  finite value whose scaled result overflows, as eager `transform` does,
  instead of returning `±inf` (#650).
- The error for an overflowed statistic reads the same in `StandardScaler`,
  `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, `Normalizer` and
  `SimpleImputer`: `<who>: <statistic> overflowed or is not finite. Input
  values are too large for f64 computation.` `RobustScaler`'s median and
  `MaxAbsScaler` lacked the "overflowed or" clause (#373).
- `PowerTransformer` with `standardize(true)` fits varying columns whose
  transformed standard deviation is below `f64::EPSILON`, such as
  `[1e-20, 2e-20, 3e-20, 5e-20, 8e-20]`, instead of rejecting them as
  constant. Constant columns, and columns the power transform collapses to
  rounding noise, are still rejected (#641).
- `MissingIndicator` now marks `NaN` in float columns as missing, like
  `SimpleImputer` and `AutoImputer`, so the indicator flags exactly the cells
  the imputers fill. A Polars `NaN` was marked `0.0` before (#690).
- `DataQualityReport` no longer misses outliers at extreme scales: a column
  whose squared deviations underflow (eleven zeros and one `1e-200`) now gets
  its true standard deviation and z-score outlier, and the MAD rule compares
  deviations past `f64::MAX` at half scale instead of as `inf > inf` (#657).
- `OrdinalEncoder`, `CountEncoder` and `FrequencyEncoder` no longer drop a
  `String` column that is all null at `fit`: it stays in the output and
  encodes to all null. `OneHotEncoder` documents that such a column has no
  categories and so no output column (#203).
- Python `TimeSince(reference=...)` rejects `NaT` (`np.datetime64("NaT")` or
  `pd.NaT`) with `InvalidParameterError`. A NumPy `NaT` was read as
  `i64::MIN` microseconds, so every duration came out about 1e8 days (#661).
- Python: a numeric or nullable boolean target with `None` or `pd.NA` (such as
  `[1.0, None, 0.0]` or a pandas `boolean` Series) is a `Float64` target with
  nulls instead of a `String` one that supervised estimators reject, and
  `pd.NA` or `pd.NaT` in an object array is missing instead of the category
  `"<NA>"` (#660).
- `QuantileTransformer` maps a value equal to a run of tied quantile
  references to the middle rank of the run. It took the
  rank of whichever duplicate the search found, so a tied value jumped half
  the output range away from values just below it (#201).
- `AutoPipeline` no longer target-encodes against a single-class integer or
  boolean target, which turned every high-cardinality category into the same
  constant. It needs exactly two classes, as documented, and hashes
  otherwise (#645).
- `CorrelationThreshold` with `threshold(1.0)` keeps a pair whose Pearson
  correlation is close to but below 1, such as `[0, 1, 2]` and
  `[0, 1.000001, 2]`. Only a gap within the rounding error of the sums
  (`4 * n * EPSILON`, at most the old `1e-12`) still counts as a perfect
  correlation (#656).
- Python: the encoders, `AutoTypeDetector` and the other estimators that
  accept string columns read pandas `Categorical`, Polars `Categorical` and
  `Enum`, and Arrow dictionary columns as strings. They were dropped,
  rejected or classified as numeric (#647).
- `SimpleImputer` `Mean` and `Median` fit finite columns whose sum overflows,
  such as `[1e308, 1.5e308]`, and fill with their representable statistic
  instead of rejecting them. `DataQualityReport` now recommends `Mean` for
  such columns, as the fill it checks is the imputer's own mean (#652).
- `Normalizer` scales finite rows whose L1 or L2 total overflows (such as
  `[1e155, 1e155]` under L2) by first dividing by their largest absolute value,
  instead of rejecting them. Only a row with an infinite value is still
  rejected (#651).
- `VarianceThreshold::fit` no longer keeps a column whose variance is
  representable but whose sum of squared deviations overflows, so it agrees
  with `fit_batches` (#648).
- `ExponentiallyWeightedMovingAverage` `Var` and `Std` keep the running mean
  with its rounding error (a two-sum pair), so a large constant shift no longer
  rounds it away: `[1e16, 1e16 + 2, 1e16]` gave variance 0.5 instead of the
  0.75 of `[0, 2, 0]` (#649).
- `KBinsDiscretizer` uniform edges recover the rounding errors of `max - min`,
  `span * i` and `/ k`, so a boundary that falls exactly on a value is that
  value and the value lands in its own bin: 7 over `0..=25` with 25 bins was in
  bin 6. Spans where `span * i` would overflow keep the previous form (#643).
- `SelectPercentile` treats `-0.0` and `0.0` scores as equal, as
  `SelectKBest` does, so the column name breaks the tie between them (#658).
- `TimeSince` converts `Datetime` deltas directly to the requested unit so
  values such as 11 seconds and 13 minutes are returned exactly (#653).
- `DatetimeFeatures` day-of-year and `HolidayEncoder` now use the local
  calendar date of timezone-aware datetimes (#642).
- `FRegression` scores infinity only for a feature exactly on a line with the
  target. A near-perfect feature could tie with it and win by column order
  (#502).
- `RollingAggregator` and `ExpandingAggregator` sums and means no longer lose
  small values next to large ones that cancel, in any order or at any scale
  (#507).
- `RatioFeatures` reports the generated column when finite inputs overflow
  with a nonzero adjusted divisor. With the divisor floor disabled, exact
  division by zero retains its IEEE-754 behavior (#555).
- `PolynomialFeatures` and `InteractionFeatures` `transform` return
  `Error::InvalidInput` naming the generated term, its input columns and
  their values when a power or product of finite inputs overflows `f64`,
  instead of returning a column of `inf`. Products of values above about
  `1.3e154` (degree 2) or `5.6e102` (degree 3) used to overflow silently.
  Null, NaN and infinite input still pass through unchanged (#554).
- `StandardScaler`, `MinMaxScaler`, `RobustScaler` and `MaxAbsScaler`
  `transform` return `Error::InvalidInput` naming the column when a finite
  value would come out as `±inf`, instead of returning `inf`. This happened
  with `RobustScaler::fit_transform` on a tight cluster plus one extreme
  outlier, and with the other scalers on unseen data far outside a tiny fitted
  scale. Non-finite input still passes through unchanged (#557).
- `StandardScaler`, `MinMaxScaler` and `RobustScaler` now treat a column as
  constant only when it is constant, not when its spread is below an absolute
  `f64::EPSILON`. A column on a small scale, such as `[1e-17, 2e-17, 3e-17,
  4e-17]`, used to be rejected as constant by all three. `MinMaxScaler` and
  `RobustScaler` now scale it. `StandardScaler` scales it as long as its
  variance doesn't underflow to zero, so a spread near `1e-300` is still
  rejected. A truly constant column still gets the same error, and
  `StandardScaler::fit` now also rejects one far from zero (for example every
  value `1e9 + 0.1`), which it used to let through with a rounding-sized
  standard deviation (#558).
- `MinMaxScaler` keeps the column span and the feature-range width apart
  instead of storing their ratio, which could round past `f64::MAX` or
  underflow to zero with both finite. `[0.0, 3.0]` with `feature_range((0.0,
  f64::MAX))` used to fail `transform` on its own training maximum, and
  `[0.0, 2.0]` with `feature_range((0.0, f64::from_bits(1)))` mapped both
  values to `0.0` and divided by zero in `inverse_transform`. For columns
  with finite extrema, the training min and max now map to the range
  endpoints exactly and back, and every finite training value lands inside
  the range. A tiny span with a wide range, such as `[0.0, 1e-15]` with
  `(0.0, 1e308)`, is no longer rejected at fit; unseen values that really
  scale past `f64::MAX` are still refused by `transform` (#563).

## [0.7.0] - 2026-12-14

**Milestone:** [v0.7.0 - Performance Workstream (Phases 0-3) & Scale](https://github.com/featrs/featrs/milestone/4)

### Added

- `SimpleImputer`, `TargetEncoder` and `LeaveOneOutEncoder` implement
  `FitPartial` (#80). Their fills and encodings match `fit` on the
  concatenated batches, bit for bit when the batches arrive in row order and
  up to rounding otherwise, with the same edge-case handling and errors.
  `SimpleImputer` keeps O(columns) state for `Mean` and `Constant` and one
  count per distinct value for `MostFrequent`; `Median` needs the `quantiles`
  feature and is approximate (a t-digest). The encoders take
  `(features, target)` batches and keep one entry per category. A batched
  `LeaveOneOutEncoder` keeps no rows, so only `transform_unseen` works on it.
  `TargetEncoder::alpha` and `LeaveOneOutEncoder::alpha` now clear a fitted
  encoder, as `StandardScaler::with_mean` does.
- `StreamingPipeline` chains `FitPartial` transformers (`StreamingTransformer`
  steps) and fits them on batches: `fit_batches` takes a closure returning the
  batches as `Result<DataFrame>` items, so a chunked file reader can report
  IO errors. Each step is fitted on the output of the finalized steps before
  it, so the source is read once per step and must yield the same batches each
  time. Transform output matches an eager `Pipeline` on the concatenated data,
  `transform_batches` streams it, and a failed fit leaves the pipeline
  unfitted. `Pipeline` and `DataFrameTransformer` are unchanged (#80).
- `FitPartial` fits a transformer one batch at a time, so data larger than
  memory can be fitted: `partial_fit` per batch, then `finalize_fit`, or
  `fit_batches` for an iterator. `StandardScaler`, `MinMaxScaler`,
  `MaxAbsScaler` and `VarianceThreshold` implement it. Their parameters match
  `fit` on the concatenated batches, exactly for the min-max and max-abs
  scalers and up to rounding for means and variances, and `finalize_fit`
  reports the errors `fit` reports, with four exceptions, each a rounding or
  overflow limit of one side: the running mean does not overflow near
  `f64::MAX` where `fit`'s does; a constant column far from zero (every value
  `1e9 + 0.1`, say) is rejected for zero variance where `fit`'s rounding can
  let it through; a spread near `1e154`, such as `[0.0, 2e154]`, gets a finite
  variance where `fit`'s sum of squared deviations overflows; and the running
  mean is centred on the first value, so when huge values cancel (`2^55`,
  `-2^55`, `3.0`) a small mean can be lost, depending on batch order. The
  first batch fixes the `Float64`
  columns. A later batch that differs is rejected without changing the fit,
  and empty batches are skipped. `TransformStreaming::transform_batches`
  lazily transforms a stream of batches for every transformer, pipelines
  included (#80).
- `FitPartial` is implemented for `RobustScaler`, `Winsorizer`,
  `OutlierClipper`, `KBinsDiscretizer` and `QuantileTransformer`, so the
  quantile-based transformers can be fitted on data larger than memory. With
  the `quantiles` feature their median, quartiles, clipping bounds, bin edges
  and reference grid come from a t-digest per column: they are approximate,
  within about one percent of the rank on large columns, depend on the order of
  the batches, and on a column of up to about fifty values can be off by half a
  sample in rank. Everything else `fit` does is applied to the estimates:
  validation before any batch is read, nulls, `NaN` and `±Inf` left out,
  constant columns, repeated bin edges, and the errors. Two parts need no
  quantile and work without the feature: `KBinsDiscretizer` with the uniform
  strategy gives the same edges as `fit` bit for bit, and `OutlierClipper` with
  the z-score rule matches `fit` up to rounding. `OutlierClipper` with the `MAD`
  rule and `KBinsDiscretizer` with the k-means strategy cannot be fitted in
  batches and return `InvalidInput`, as do the IQR rule and the quantile
  strategy without the feature. `RobustScaler`'s `with_centering` and
  `with_scaling` keep a batched fit in progress, and `Winsorizer::columns`,
  `OutlierClipper::columns` and the `OutlierClipper::method` and
  `KBinsDiscretizer::strategy` calls that change the running statistics drop it
  and clear the fitted state (#80).
- `OnlineStatistics` keeps a running count, mean, sample and population
  variance, standard deviation, minimum and maximum of a stream of values in
  O(1) memory, and two accumulators over disjoint data can be merged.
  `PerColumnOnlineStatistics` keeps one per `Float64` column of a stream of
  `DataFrame` batches and rejects a batch whose `Float64` columns differ from
  the first. Only finite values are counted; `NaN` and `±Inf` are tallied
  separately. Values are accumulated relative to the first one and at a
  quarter scale, so a large common offset keeps a small variance and values
  across the whole `f64` range do not overflow the state. The new `quantiles`
  feature adds approximate quantiles through a t-digest
  (`OnlineStatistics::new_with_quantiles`) (#81).
- A `parallel` cargo feature runs `Normalizer::transform` and
  `FeatureHasher::transform` on the rayon thread pool. Output is identical to
  the default build: the normalizer applies the same arithmetic to every value,
  and the hasher's bucket sums are exact. At 10,000 x 100 the normalizer is
  about 79% faster and the hasher about 73% faster than the default build.
  rayon is already in the dependency graph through Polars (#25).
- Criterion benchmark suites in `benches/` cover the scalers, one-hot encoding,
  polynomial features, feature hashing, composed pipelines, rolling
  aggregation, and the statistics kernels the scalers rely on, with hand loops
  and Polars kernels measured side by side (#21). The default profile divides
  every row count by ten; `FEATRS_BENCH_PROFILE=full` runs the larger sizes.
- `FeatureHasher::field_aware(true)` hashes the source column name together
  with each value, so the same value in two selected columns is hashed as two
  separate features and rows with values swapped between columns are no longer
  identical by construction (hash collisions remain possible). The default
  stays value-only hashing, but its bucket and sign assignment changes with the
  XXH3 hash below (see "Changed (breaking)"), so hashes and fitted pipelines
  from before that change are not comparable. Field-aware output is not
  comparable with the default output (#428).
- `AutoPipeline::max_output_cells` and `AutoTypeDetector::max_output_cells`
  set the one-hot output budget their internal encoder uses (default
  `util::DEFAULT_MAX_OUTPUT_CELLS`), so callers of either helper can raise it
  without replacing the encoder. Changing either budget after `fit` clears
  the fitted plan and requires a re-fit (#404).

### Changed

- `FeatureHasher::transform` moves each bucket into its output column instead
  of copying it, and allocates the buckets zeroed instead of cloning one. The
  default build's transform is about 55% faster on the feature-hashing
  benchmark (#25).
- `StandardScaler`, `MinMaxScaler`, `RobustScaler`, and `VarianceThreshold`
  compute their fit statistics with Polars kernels instead of hand loops.
  `MinMaxScaler::fit` and `RobustScaler::fit` no longer copy the column into a
  `Vec`, and `RobustScaler::fit` uses the Polars quantile kernel. Fit time
  drops by about 80% for `MinMaxScaler` and 35% for `RobustScaler` on the
  scaler benchmarks (#24).
- `Pipeline` has an inherent `fit_transform` that fits and transforms in one
  pass, so each step's `transform` runs once. Calling `pipeline.fit_transform(x)`
  used to take the `FitTransform` default, `fit(x.clone())` then `transform(x)`,
  which transformed every intermediate step twice. Output, errors, and the
  fitted state are unchanged. Code that is generic over `FitTransform` still
  uses the trait default (#389).
- `CachedPipeline` has an inherent `fit_transform` that fits and transforms in
  one pass, so each step's `transform` runs once instead of twice. Output,
  errors, fitted state, and the cache contents afterwards match `fit(x)`
  followed by `transform(x)`; the pass clears the cache like `fit` does and
  repopulates it with the frames it produced. Code that is generic over
  `FitTransform` still uses the trait default (#389).

### Changed (breaking)

- `FeatureHasher` hashes with XXH3-64 under two frozen seeds instead of the
  standard library's `DefaultHasher`. `DefaultHasher` is SipHash, and its
  algorithm is unspecified and may change between Rust releases. XXH3's output is
  fixed by the xxHash specification, so a value now maps to the same bucket and
  sign in every build and every later release, on every target except
  big-endian AArch64. This moves every value to a new bucket and sign once:
  re-fit any model trained on `FeatureHasher` output with this release, and
  regenerate stored hashed output from the original strings. Stored output
  holds bucket sums, so it cannot be converted. `transform` is about a third faster on the feature-hashing
  benchmark (#26).
- `LeaveOneOutEncoder` training encodings no longer depend on the row's own
  target. The smoothing prior and the singleton fallback are now the mean of
  the other rows' usable targets instead of the global mean over every row,
  and both the prior and the category statistic are built from compensated
  sums of the other rows, so an extreme own value cannot cancel them away and
  small targets survive when large ones cancel. A row
  holding the only usable target in the frame is encoded as null.
  `transform_unseen` is unchanged (#430).
- `DataFrameTransformer` now requires `Send + Sync`. Custom pipeline steps
  using thread-local or otherwise non-thread-safe state must replace that state
  with thread-safe equivalents before they can be used as pipeline steps (#23).
- `BinaryEncoder::transform` emits nulls in each bit column for unseen
  categories. Previously they shared the all-zero code of the first fitted
  category. Fitted category codes, column names, and dtypes stay the same
  (#276).
- `util::replace_f64_column` and `util::replace_f64_column_opt` take an `op`
  argument after `who` and before the mapping closure, so their column errors
  can name the method that ran. **Migration:** pass `"transform"` from a forward
  path or `"inverse_transform"` from an inverse path (#383).
- `OneHotEncoder`, `CountVectorizer`, `CharacterNGramVectorizer`, and
  `TFIDFVectorizer` reject a dense output of more than `max_output_cells`
  rows times output columns with `Error::InvalidInput` before allocating it,
  instead of building an output of any size. The default budget is
  `util::DEFAULT_MAX_OUTPUT_CELLS` (100 million cells, about 800 MB of
  `Float64`), and the cell count uses checked arithmetic, so an overflowing
  shape is rejected too. `TFIDFVectorizer` applies the check in `fit` as well,
  since fitting counts the training documents. **Migration:** call
  `.max_output_cells(n)` with a larger `n` when the memory is available.
  `AutoTypeDetector` and `AutoPipeline` build their `OneHotEncoder` internally
  with the default budget; use `AutoTypeDetector::max_output_cells` and
  `AutoPipeline::max_output_cells` to raise it (#392, #404).
- `FeatureHasher` rejects a dimension the allocator cannot hold with
  `Error::InvalidInput` before `transform` allocates its bucket vectors and
  output columns, instead of panicking with a capacity overflow, and
  `FeatureHasher::max_output_cells` sets the dense-output budget (default
  `util::DEFAULT_MAX_OUTPUT_CELLS`). The bound covers the per-feature bucket
  and `Column` headers and the row values, so it holds with
  `.max_output_cells(usize::MAX)` and on 32-bit targets. The budget also
  bounds `n_features` on a 0-row frame, where `transform` still allocates one
  bucket vector and one column per feature (#429).
- `PolynomialFeatures`, `InteractionFeatures`, and `RatioFeatures` reject a
  configuration that generates more than `max_terms` terms with
  `Error::InvalidInput` before generating any of them, instead of building a
  term table or pair list of any size. The default budget is
  `util::DEFAULT_MAX_TERMS` (one million terms), and the count uses checked
  arithmetic, so a count that overflows `usize` is rejected too.
  `PolynomialFeatures` also generates its power vectors one at a time instead
  of storing one per term, so a configuration within the budget no longer
  allocates a term table that grows as terms times input columns. Output names
  and values within the budget are unchanged. **Migration:** call
  `.max_terms(n)` (on `InteractionFeatures::builder()` for
  `InteractionFeatures`) with a larger `n` when the memory is available (#391).
- `CharacterNGramVectorizer::fit` bounds the intermediate n-gram vocabulary
  while it is built and returns `Error::InvalidInput` when a corpus exceeds
  `max_terms` **distinct** n-grams or `max_term_bytes` bytes of keys, instead of
  collecting an unbounded map that `max_features` truncates only afterwards.
  Both budgets are checked per n-gram, before the key is allocated: `fit`
  updates the corpus vocabulary in place rather than counting each row into a
  temporary map, so a single document can no longer allocate its whole key set
  before a limit runs, and the byte charge covers the key's characters, the
  allocator's overhead and the hash-map slots rather than the characters alone.
  The count budget is `util::DEFAULT_MAX_TERMS` and the byte budget is
  `util::DEFAULT_MAX_TERM_BYTES`; both count distinct terms, not n-gram
  occurrences across rows, so ordinary corpora such as 40,000 rows of
  `"hello world"` (27 distinct terms, 1,080,000 occurrences) and a single 8.1 MB
  document with 126 distinct terms still fit under the defaults. A third
  budget, `max_ngram_work` (`util::DEFAULT_MAX_NGRAM_WORK`), bounds one
  document's enumeration work in characters, so a wide `ngram_range` over a
  long string is refused before it is walked; it no longer derives from
  `max_term_bytes`, which is what used to reject small-vocabulary rows under a
  tight byte budget. **Migration:** raise `.max_terms(n)`,
  `.max_term_bytes(n)` or `.max_ngram_work(n)`, or shorten `ngram_range` (#417).
- `ConstantColumnRemover::ignore_nulls` and `DuplicateColumnRemover::consider_nulls`
  clear the fitted plan. Calling either after `fit` makes `transform` return
  `Error::NotFitted` until the remover is fitted again, instead of applying the
  selection made under the old null policy. **Migration:** call `fit` after
  setting the null policy, before `transform`; set the policy first in the
  builder chain (#299).

### Fixed

- `Difference::pct_change` now divides by any nonzero previous value. It
  used to return null whenever the previous value was within `f64::EPSILON`
  of zero, so a series on a small scale (for example `[1e-300, 2e-300,
  3e-300]`, or prices quoted in units of `1e-17`) came back all null. A
  previous value of exactly zero still gives null (#185).
- `MutualInformationSelector` with `MITask::Regression` scores a feature with
  fewer than three usable rows `0.0`. The estimator scores any two distinct
  points `ψ(2) - ψ(1) = 1` nat whatever their relationship to the target, so a
  mostly missing column with two usable rows used to outrank, and be selected
  over, a fully observed feature that carries real signal (#278).
- `CorrelationThreshold` treats a pair of columns with fewer than three
  complete rows as uncorrelated (`0.0`) instead of measuring a correlation
  from two rows. Two points always give a Pearson or Spearman correlation of
  exactly `±1`, so on partially overlapping data a column whose only two shared
  rows held unrelated values was dropped at any threshold. Frames with two rows
  now keep their columns at every threshold above `0.0` (#250).
- Changing the column selection, epsilon, or reciprocal setting of a fitted
  `RatioFeatures`, or the interaction or bias setting of a fitted
  `PolynomialFeatures`, now requires a fresh fit before using the new settings.
  Reapplying equivalent settings keeps the existing fit (#281, #282, #296).
- `CharacterNGramVectorizer::fit` under `Analyzer::CharWb` counts the padded
  characters of every word in a document before generating any n-gram. The work
  check used to run after each word and enumerate it immediately, so a short
  first word fit the budget and the vocabulary limit fired first: `"c ab"` under
  `.max_ngram_work(3)` and `.max_terms(1)` reported `max_terms` for a document
  that already exceeded the work budget. Both word orders now report
  `max_ngram_work`, and a document whose padded words total exactly the budget
  still fits and observes `max_terms` (#512).
- `SelectPercentile` computes its feature count without rounding an exact
  boundary up, so 28% of 25 scored columns keeps seven columns instead of
  eight. The old expression divided by 100 before multiplying and produced
  `7.000000000000001`, which `ceil` raised to eight (#492).
- `StandardScaler::with_mean` and `with_std`, `RobustScaler::with_centering`
  and `with_scaling`, and `QuantileTransformer::n_quantiles` now clear the
  fitted state when called after `fit`, so the transformer must be refit,
  matching `PowerTransformer` and `LogTransformer`. Previously they changed the
  setting but kept the old fit, so `transform` and `inverse_transform` used
  stale parameters without an error; they now return `Error::NotFitted` (#311).
- `CountVectorizer` and `TFIDFVectorizer` reject a `Tokenizer::WordRegex` token
  that contains a space when `ngram_range` goes above `1`, in both `fit` and
  `transform`, with `Error::InvalidInput`. N-grams are joined with a space, so
  `["x y", "z"]` and `["x", "y z"]` both became the term `"x y z"` and were
  counted in one column. Unigram-only vectorizers and the whitespace tokenizer
  are unchanged (#303).
- `AutoPipeline::transform` rejects feature columns in a different order than
  at fit instead of passing them through reordered, and
  `AutoPipeline::feature_names_out` rejects missing, unexpected, duplicate, or
  reordered feature columns the same way `transform` does instead of reporting
  names for an input `transform` would refuse (#439).
- `MutualInformationSelector` with `MITask::Classification` drops rows whose
  label occurs only once before a feature is scored. They were already left out
  of the sample count but still counted as neighbours of the other rows and in
  the range the feature is scaled by, so they changed the scores. Scores on
  data with such labels change; data without them scores as before (#423).
- `DataQualityReport` no longer suggests a scaler that rejects the column it
  inspected. A zero-IQR column with outliers is no longer offered
  `RobustScaler`, and a skewed column the power transform collapses falls back
  to `RobustScaler`, then `StandardScaler`, as `AutoScaler` does. The report
  now fits the scaler it suggests, so a skewed column costs one
  `PowerTransformer` fit; a suggestion that already fitted is unchanged (#305).
- `LazyPipeline::fit` and `fit_lazy` reject an intermediate step whose eager
  `transform` changes the row count or returns a `DataFrame` with 0 columns,
  matching `Pipeline::fit`. The error names the offending step, and a failed
  fit leaves the pipeline unfitted (#418).
- `ColumnTransformer` records its passthrough columns at fit time, so
  `transform` and `feature_names_out` keep the fitted names and order instead of
  deriving the remainder from each batch. A fitted passthrough column missing
  from a later input now returns `Error::InvalidInput` instead of silently
  narrowing the output, and an unclaimed column that was absent at fit is
  ignored instead of silently widening it. `AutoImputer` excludes the columns it
  dropped from that remainder, so later inputs can omit them (#319).
- `KBinsDiscretizer.fit` with `BinStrategy::Uniform` or `BinStrategy::Quantile`
  returns `Error::InvalidInput` when `n_bins` exceeds the new
  `KBinsDiscretizer::MAX_N_BINS` (65,536), before building any bin edges. A
  `usize::MAX` value no longer panics with a capacity overflow, and a large one
  no longer allocates memory in proportion to `n_bins`. A column that is
  constant collapses to a single bin without building edges, so such a fit used
  to succeed at any `n_bins` and is now rejected too. **Migration:** keep
  `n_bins` at or below `MAX_N_BINS`. `BinStrategy::KMeans` is unchanged (#393).
- `DataQualityReport` recommends imputation for `Float64` columns whose only
  missing values are `NaN`, when the suggested fill value is finite (#343).
- `StringCleaner::collapse_internal_ws` preserves the original leading and
  trailing whitespace when trimming is disabled (#265).
- `FeatureUnion::transform` and `feature_names_out` reject an input whose
  column set differs from the one fitted, returning `Error::InvalidInput` that
  names the first unexpected or missing column instead of silently widening the
  output (#340).
- `BinaryEncoder.fit` now rejects generated `{column}_bit_{j}` names that
  collide with another output column, returning `Error::InvalidInput` instead
  of fitting and then failing `transform` on the same frame (#307).
- `AutoPipeline::from_inferred_schema` enables automatic imputation for a
  `Float64` column whose only missing values are `NaN`, matching what
  `AutoImputer` treats as missing (#388).
- `inverse_transform` column errors on `StandardScaler`, `MinMaxScaler`,
  `RobustScaler`, `MaxAbsScaler`, `LogTransformer`, `PowerTransformer`, and
  `QuantileTransformer` now name `inverse_transform` instead of `transform`.
  Missing-column and dtype errors raised by the shared column helpers no longer
  repeat the Polars reason after the message (#383).
- `DatetimeFeatures.transform` returns `Error::InvalidInput` with the column
  name and actual dtype when a fitted column is no longer Date or Datetime (#339).
- `PolynomialFeatures.fit` detects generated-name collisions for degree three
  or higher with ordinary powers without building the full list of terms (#345).
- `FRegression` skips rows with non-finite feature or target values per
  feature, so NaN and infinity no longer corrupt feature scores (#342).
- `MinMaxScaler` now returns `Error::InvalidInput` at fit when a finite
  column's span (`max - min`) overflows f64, matching `StandardScaler` and
  `RobustScaler`, instead of fitting a zero scale that flattens the column
  and makes `inverse_transform` return NaN (#286).
- `SimpleImputer` with `Strategy::Mean` or `Strategy::Median` now returns
  `Error::InvalidInput` at fit when the computed fill overflows or is not
  finite, instead of writing infinity or NaN into missing values (#287).
  A ±inf already in the column always makes the Mean non-finite, and makes
  the Median non-finite only when it is one of the middle values. `AutoImputer`
  delegates `Mean` and `Median` to `SimpleImputer`. Its non-finite fill error
  reaches callers as `Error::Computation` through its `ColumnTransformer`, with
  the original `SimpleImputer` message included (#375).
- `CONTRIBUTING.md` now tells contributors to implement `Fit<DataFrame>` (not the
  nonexistent two-parameter `Fit<DataFrame, DataFrame>`), and names
  `FitSupervised<DataFrame, DataFrame>` for supervised transformers (#336).
- `InteractionFeatures.fit` now rejects an explicit empty column selection
  with `Error::InvalidInput` instead of silently auto-discovering every
  `Float64` column (#284).
- `FeatureHasher.fit` now rejects an empty column selection with
  `Error::InvalidInput` instead of fitting and emitting all-zero hash buckets
  (#289).
- `FeatureHasher.fit` now rejects a zero-row frame with `Error::InvalidInput`,
  matching the other text transformers, instead of fitting on no data (#290).
- `Normalizer` now scales every row whose computed norm is greater than zero.
  Rows whose norm was positive but below `f64::EPSILON` (for example
  `[1e-20, 2e-20]`) used to be returned unchanged; only rows whose computed
  norm is zero are left as is now (#310).
- `Normalizer` L2 now rescales by the largest absolute component when the sum
  of squares falls below the normal `f64` range, so rows such as `[1e-170, 0]`
  or `[5e-324, 5e-324]` come out unit norm instead of unchanged or off by
  several percent. Rows whose sum of squares overflows still return an error
  (#367).
- The prelude now re-exports `RollingFn`, `ExpandingFn`, `ColumnPredicate`, and
  `CorrelationMethod`, so `use featrs::prelude::*` is enough to configure
  `RollingAggregator`, `ExpandingAggregator`, `ConditionalPipeline`, and
  `CorrelationThreshold` (#332).
- `NumericStats` now treats two `NaN` fields as equal, so a summary with
  undefined `skew` and `kurtosis` (a constant column) compares equal to itself.
  Reports whose remaining fields match then compare equal as well. Note that
  `NumericStats` no longer derives `PartialEq`, so constant patterns such as
  `matches!(stats, BASELINE)` no longer compile; compare with `==` instead
  (#344).
- `SimpleImputer::fit` rejects a frame with no `Float64` column with
  `Error::InvalidInput`, matching `AutoImputer` and `Winsorizer`. It used to
  fit an empty plan, so an all-integer frame with nulls fit and transformed
  without error and kept its nulls (#302).

## [0.6.0] - 2026-11-10

**Milestone:** [v0.6.0 - Pipeline Composition & Automation](https://github.com/featrs/featrs/milestone/3)

### Added

- `AutoPipeline` in `src/automation/auto_pipeline.rs` builds a complete
  preprocessing `Pipeline` from a `DataFrame`'s inferred schema and exposes it
  through `prepared_pipeline()`, so the inferred plan can be reviewed before it
  is applied. `fit` drops all-null columns, removes constant columns (when
  configured), expands datetime components, optionally trims and collapses
  string whitespace, groups rare categories, one-hot encodes low-cardinality
  strings, hashes high-cardinality strings (or target-encodes them for a binary
  classification target), and imputes and scales `Float64` columns when
  `AutoImputerConfig` / `AutoScalerConfig` are supplied. Unseen one-hot
  categories are ignored by default so new data can be scored;
  `AutoPipelineConfig::handle_unknown` restores the strict behaviour. `AutoPipelineConfig`
  carries every threshold and toggle, `from_inferred_schema` derives a sensible
  default plan from the frame, and `transform` validates the input against the
  schema frozen at fit time and drops the target column. `AutoPipeline` and its
  config types are exported from the prelude (#85).

- `FeatureNamesOut` in `src/traits/output_names.rs` reports the columns a
  fitted transformer's `transform` emits, as metadata, without materialising a
  frame. The trait is implemented by every transformer: pass-through and
  in-place transformers return their input names, selectors return the learned
  subset, and generators (encoders, interactions, lags, rolling windows, date
  and text features, …) append the exact names they create. Implementations
  that require fitted state return `Error::NotFitted` before `fit`.
  `FeatureNamesOut` is now a supertrait of
  `DataFrameTransformer`, so `Pipeline::feature_names_out` threads names through
  every step, and `ColumnTransformer`, `FeatureUnion`, `ConditionalPipeline`,
  and `CachedPipeline` aggregate their children in the same order their
  `transform` stacks them (#83). Custom `DataFrameTransformer` implementations
  inherit an identity default that returns the input names even before `fit`.
  Override it when `transform` drops, renames, or generates columns.

- `InverseTransform<X>` in `src/traits/inverse.rs` reverses an invertible
  transformer: `inverse_transform` maps data from the transformer's output space
  back to its input space, so predictions can be read in original units and a
  step can be checked with `inverse_transform(transform(x)) ≈ x`. It is
  implemented by `StandardScaler` (`x * std + mean`), `MinMaxScaler`
  (`(x - range_min) / scale + min`, extrapolating outside the fitted range),
  `RobustScaler` (`x * scale + center`), `MaxAbsScaler` (`x * max_abs`),
  `LogTransformer` (`exp`, `expm1`, `2^y`, `10^y`, `b^y` per `LogMethod`),
  `PowerTransformer` (Box-Cox and Yeo-Johnson inverses plus the undo of the
  optional standardization) and `QuantileTransformer` (interpolation on the
  stored reference grid). Calling `inverse_transform` before `fit` returns
  `Error::NotFitted`; a value outside the fitted transform's range — one whose
  inverse base would be non-positive for Box-Cox or Yeo-Johnson — returns
  `Error::InvalidInput`. `HasInverse::is_invertible` reports the capability for
  each of them. Composition-level inverses (`Pipeline`, `ColumnTransformer`,
  `FeatureUnion`) are not included: those steps are type-erased to
  `Box<dyn DataFrameTransformer>` and cannot forward `inverse_transform` without
  changing their public construction API (#84).

- `CachedPipeline` in `src/pipeline/cached_pipeline.rs` wraps a `Pipeline` and
  caches each step's output by input schema (column names and dtypes) and row
  count. On a cache hit, `transform` returns the final output computed for the
  original frame even if the current frame has different values. Call
  `clear_cache()` before transforming a different frame with the same schema
  and row count. The cache holds up to `max_cache_entries` inputs (16 by
  default) with FIFO eviction. `0` disables caching entirely. `cache_size()`
  reports the current count, and a re-fit clears the cache (#75).

- `ConditionalPipeline` in `src/pipeline/conditional_pipeline.rs` routes each
  column to a transformer by [`ColumnPredicate`]: dtype (`IsFloat64`, `IsInt`,
  `IsString`, `IsDatetime`, `IsBoolean`), a regex on the column name
  (`NameMatches`), or a user closure (`Custom`). Rules are tried in declaration
  order and the first match claims the column, so a column is transformed once
  and never duplicated; columns no rule claims go to the optional `fallback`
  transformer or are dropped. Each transformer receives only its own columns.
- `DataQualityReport` in `src/automation/data_quality_report.rs` summarises a
  frame before modelling: per-column nulls, `NaN` and `±Inf` counts, unique
  counts and cardinality buckets, `Float64` moments
  (mean/std/min/max/median/skew/kurtosis), IQR, Z-score and MAD outlier counts,
  string length and mode stats, plus frame-level duplicated rows, duplicated
  columns and constant columns. It also emits `Recommendation`s (drop, impute,
  scale, encode, remove duplicates) so `AutoPipeline` can consume the same
  heuristics. Diagnostic, not a transformer: no fitted state, the input frame is
  never modified. `print_summary` and `to_markdown` render the report; `to_json`
  waits on the optional `serde` feature (issue #28).

- `SchemaValidator` foundation in `src/traits/schema.rs`: a transformer can now
  describe the input it needs with `SchemaSpec` / `ColumnRequirement`
  (`Named`, `Dtype { min_count }`, `NameOnly`) via the new `RequiresSchema`
  trait, and `validate_schema(&spec, &df)` reports every unmet requirement in one
  `InvalidInput` error (`Missing column …`, `Dtype mismatch on …`,
  `Require >= N Float64 columns, found M`) instead of failing late inside Polars.
  Validation is schema-only, so a null-only column still satisfies a dtype
  requirement. Once a transformer is fitted its spec names the columns it
  learned, so a frame carrying the right dtypes under different names is
  rejected up front rather than failing inside `transform`. `StandardScaler`,
  `MinMaxScaler`, `RobustScaler`, `Binarizer`, `OneHotEncoder` and
  `VarianceThreshold` implement `RequiresSchema` (#82).

- `AutoScaler` in `src/preprocessing/auto_scaler.rs` picks a scaling strategy
  per `Float64` column from the column's own statistics instead of making the
  caller choose between `StandardScaler`, `MinMaxScaler`, `RobustScaler`,
  `MaxAbsScaler` and `PowerTransformer`. `fit` inspects each column and
  delegates to a `ColumnTransformer` that runs one chosen scaler per strategy
  subset, so a frame mixing an outlier-heavy column and a near-Gaussian one is
  handled in a single pass. The heuristic order is most-specific-first:
  >50% exact zeros → `MaxAbsScaler`; negligible variance → `MaxAbsScaler` (the
  only delegate that accepts a constant column); `max|x - median| / IQR > 10` →
  `RobustScaler`; `|skew| > 1` → `PowerTransformer`; raw kurtosis < 2 →
  `MinMaxScaler`; otherwise `StandardScaler`. `ScalingStrategy::Auto` is the
  default and `strategy(...)` forces a single scaler for every column;
  `chosen_name()` and `column_types()` expose the selection (#86).
- `AutoImputer` in `src/preprocessing/auto_imputer.rs` picks an imputation
  strategy per `Float64` column from the column's missing-value pattern and
  distribution instead of making the caller choose between `Mean`, `Median`,
  `MostFrequent` and `Constant`. `fit` skips columns with no missing value,
  follows `NullColumnBehavior` for an entirely null column (`Drop` by default,
  plus `Error` and `Fill`), leaves a column at or above
  `high_null_threshold` (default `0.5`) unchanged, and otherwise picks
  `Median` when `|skewness| > skew_threshold` (default `1.0`) and `Mean`
  otherwise. Delegation runs through a `ColumnTransformer` with one
  `SimpleImputer` per strategy subset, so a frame mixing a near-Gaussian
  column, a skewed one and a `String` column is handled in a single pass;
  `force_strategy(...)` replaces the heuristic, and `chosen_name()` and
  `column_types()` expose the selection (#87).

### Fixed

- `StandardScaler.fit`, `RobustScaler.fit` and `Normalizer.transform` now
  return `Error::InvalidInput` when a statistic or a row norm overflows on
  finite inputs of extreme magnitude (about `1e300`).
  Previously the overflow gave an infinite standard deviation or norm, and the
  features were silently scaled to `0.0` (#181).
- A failed `fit` now clears the fitted state of `StandardScaler`,
  `MinMaxScaler`, `RobustScaler`, `SimpleImputer`, `Normalizer`,
  `PowerTransformer`, `QuantileTransformer`, `InteractionFeatures` and
  `FeatureHasher`. Previously a re-fit that returned an error kept the
  parameters of the earlier fit, and `transform` silently used them on new
  data (#195).
- `OneHotEncoder` with `drop_first` and the default `HandleUnknown::Error` now
  rejects an unseen value in a column that had a single category at `fit`.
  Such a column produces no output, so the unknown check skipped it and the
  unseen value went through (#204).
- `AutoTypeDetector::fit` now rejects a DataFrame with 0 columns with
  `Error::InvalidInput`, instead of fitting and failing later at `transform`
  with a less clear error (#206).
- `FeatureUnion::fit` now rejects a DataFrame with 0 columns with
  `Error::InvalidInput`, matching `ColumnTransformer` and
  `ConditionalPipeline`, instead of fitting and failing later at `transform`
  with "produced no output columns" (#253).
- `RollingAggregator::fit` and `Difference::fit` now reject configured columns
  that are not `Float64` with `Error::InvalidInput`, instead of reporting the
  transformer fitted and failing later at `transform`. Frames that previously
  fit with a `String` or integer configured column now hard-error; cast those
  columns before fitting (#221).
- `PolynomialFeatures.transform` now carries columns of other dtypes (an
  identifier, a label) through unchanged, after the generated features.
  Previously it returned only the generated features,
  so `[a (f64), label (str)]` came back as `[a, a^]` with the label silently
  dropped. A carried-through column whose name equals a generated one is
  rejected with `Error::InvalidInput` (at `fit`, and at `transform` for a
  column that only appears then) (#207).
- `MissingIndicator` now rejects generated indicator column names that collide
  with existing input columns or other planned indicator columns, returning
  `Error::InvalidInput` at `fit` and `transform` instead of silently
  overwriting user columns with Polars' `with_column` (#196).
- `AutoTypeDetector::transform` now preserves original column ordering instead
  of hoisting one-hot and feature-hashed columns ahead of numeric pass-through
  columns. Output columns follow the fitted DataFrame column order, with encoded
  expansions replacing categorical and high-cardinality columns in-place (#205).
- `LogTransformer::method`, `columns` and `check_positive` now clear the fitted
  state when called after `fit`, so the transformer must be refit, matching
  `PowerTransformer`'s builders. Previously `method` kept the fit: fitting
  `Log1p` on `[0, 1, 2]` and then switching to `Ln` transformed to
  `[-inf, 0, 0.693]` without an error, and `inverse_transform` used the new
  method too. `transform` and `inverse_transform` now return `Error::NotFitted`
  until the refit, which re-runs the domain check for the new method (#208).
- `KBinsDiscretizer.fit` (one-hot modes) and `PolynomialFeatures.fit` now
  reject generated output names that collide, returning `Error::InvalidInput`
  instead of fitting and then failing every `transform` with a duplicate-column
  error. For `KBinsDiscretizer` that is a `{column}_bin_{j}` name equal to a
  column passed through unchanged; for `PolynomialFeatures` it is two terms
  with the same name, such as an input column `a_b_inter` next to the `a * b`
  interaction. Because term names do not encode exponents, `PolynomialFeatures`
  with `degree >= 3` and `interaction_only(false)` always produces such a
  collision (`a^2` and `a^3` are both named `a^`) and now fails at `fit`
  instead of at `transform` (#209).
- `Binarizer` now rejects input frames with no `Float64` column at both fit
  and transform time using the shared `require_f64_columns` check, so strings
  and dates no longer pass through unchanged and silently leak their dtype to
  downstream steps. The error matches what every sibling numeric transformer
  already emits. Non-`Float64` columns accompanying at least one `Float64`
  column keep their pass-through behaviour (#182). Frames that previously fit
  and transformed successfully because they held no `Float64` column at all
  now hard-error; cast them before fitting.
- `QuantileTransformer` no longer treats a column with genuine but tiny spread
  as constant. The degeneracy guard used an absolute `f64::EPSILON` threshold,
  so any column whose range was below ~2.2e-16 (for example
  `[1e-300, 2e-300, 3e-300, 4e-300, 5e-300]`) collapsed to the constant
  mid-value `0.5` and silently dropped the feature's information. The guard is
  now degenerate only when the endpoints are equal, so such a column ranks as
  `[0, 0.25, 0.5, 0.75, 1]`, while a genuinely constant column (including an
  all-zero one) keeps its documented `0.5` (#180).
- `StringCleaner.fit` now validates each replacement template against the
  pattern it runs on and returns `Error::InvalidInput` naming the bad
  template, instead of passing it through to `transform`, where the `regex`
  crate expands a reference to a nonexistent capture group into an empty
  string and silently blanks every matched cell. A template such as
  `.replace("[a-z]", "$1")` — `$1` on a pattern without capture groups — or
  a `${name}` reference to an undefined group is now rejected at `fit`.
  Valid templates are unaffected: `$0` (the whole match), in-range numbered
  references, references to groups the pattern does define, and the `$$`
  escape for a literal dollar sign all still fit and expand as before (#288).

## [0.5.0] - 2026-10-02

### Added

- `FeatureUnion` in `src/pipeline/feature_union.rs` mirrors
  `sklearn.pipeline.FeatureUnion`: every configured transformer is fitted on the
  **full** input `DataFrame` and their outputs are concatenated horizontally, so
  independent feature extractors operating on the same columns contribute
  complementary features side by side (unlike `ColumnTransformer`, which
  partitions columns among transformers). Duplicate output column names are
  rejected before stacking with an error naming the two clashing transformers,
  and any transformer whose output row count differs from the input's is
  reported by name (#73).

- `HolidayEncoder` in `src/preprocessing/holiday_encoder.rs` appends a binary
  `Float64` `{column}_is_holiday` indicator (`1.0`/`0.0`, nulls preserved) to
  every configured `Date`/`Datetime` column, marking whether each row's date
  falls on a statutory holiday of the selected `HolidayCountry` (`US`, `GB`,
  `DE`, `FR`, `JP`, `IN`). Calendars are computed from explicit per-country
  rules in pure Rust — fixed dates, nth-weekday-of-month dates (including the
  last occurrence), and Easter-relative dates from the Gregorian computus — so
  no holiday data file, new dependency, or network access is needed and every
  year is covered. `fit` scopes the holiday set to the years present in the
  data, `transform` resolves dates outside that span from the rules, and
  holidays that are not Gregorian-derivable (lunar festivals, Japan's equinox
  days) are documented as out of scope rather than guessed (#60).

- `OneHotEncoder` in `src/preprocessing/encoder.rs` now rejects categories
  unseen during `fit` instead of silently encoding them as an all-zeros row,
  which is indistinguishable from the dropped baseline when `drop_first` is
  enabled. The new `HandleUnknown` enum selects the policy: `Error` (default)
  names the offending column and value in an `Error::InvalidInput`, while
  `Ignore` keeps the previous all-zeros behaviour as an explicit opt-in
  (#137). `AutoTypeDetector` one-hots its categorical columns with the default
  policy, so it now reports the same unseen-category failure (wrapped as
  `Error::Computation`) instead of emitting all-zeros columns.

- `MutualInformationSelector` in
  `src/feature_selection/mutual_information_selector.rs` ranks `Float64`
  features by mutual information with a single target column and keeps the top
  `k`, so non-linear dependencies are caught where correlation only sees
  straight lines. Scores come from a brute-force Kraskov-Stögbauer-Grassberger
  k-nearest neighbour estimator (no spatial index, `O(rows²)` per feature, no
  new dependency); `MITask::Regression` and `MITask::Classification` cover
  continuous and discrete targets, `n_neighbors` tunes the neighbourhood, ties
  break by column name, and constant features score `0` (#53).

- `TFIDFVectorizer` in `src/preprocessing/text/tfidf_vectorizer.rs` reweights
  the bag-of-words counts of a `String` column by inverse document frequency:
  `fit` learns the vocabulary and one idf per term through the existing
  `CountVectorizer`, and `transform` emits the TF-IDF weights as `Float64`
  columns. The term frequency (`RawCount`, `TermFrequency`, `Binary`, `LogTf`),
  the idf formula (`Unsmoothed`, `Smoothed`, `Probabilistic`) and the row
  normalization (`None`, `L1`, `L2`) are all configurable, and `sublinear_tf`
  applies `1 + ln(count)` to the raw counts before weighting (#77).
- `SelectPercentile` in `src/feature_selection/select_percentile.rs` ranks
  features with a scoring function and keeps the top `percentile` percent of
  them, rounding up to at least one feature. Ties break on column name and
  `NaN` scores rank last. The new `FRegression` scorer in
  `src/feature_selection/select_kbest.rs` scores each `Float64` feature against
  a continuous target with the F-statistic derived from Pearson's `r` (#52).
- `CharacterNGramVectorizer` in `src/preprocessing/text/char_ngram_vectorizer.rs`
  vectorizes a `String` column into character-level n-gram term counts, with a
  `CharOnly` analyzer and a `CharWb` analyzer that keeps n-grams inside word
  boundaries. Term selection is configurable via `ngram_range`, `min_df`,
  `max_df` and `max_features`, with deterministic (frequency, then
  alphabetical) vocabulary ordering (#78).
- `CountVectorizer` in `src/preprocessing/text/count_vectorizer.rs` turns a
  `String` column into a bag-of-words matrix: each row is a document, each
  `Float64` column a learned term. Documents are tokenized on whitespace or
  with a user-supplied `WordRegex`, lowercased and stop-word filtered before
  `ngram_range` n-grams are formed. Term selection is configurable via
  `min_df`, `max_df` and `max_features`, with a deterministic (frequency, then
  alphabetical) vocabulary order (#76).
- `ExponentiallyWeightedMovingAverage` in `src/time_series/ewma.rs` computes
  exponentially weighted moving average mean, variance, and standard deviation
  over a time series. Supports `alpha`, `span`, `com`, and `half_life`
  smoothing, plus the pandas-style `adjust`, `min_periods`, and `ignore_na`
  options (#63).
- `TimeSince` in `src/preprocessing/time_since.rs` computes the signed elapsed
  time from a reference timestamp for `Date`/`Datetime` columns, emitted as a
  `Float64` `{column}_since_{unit}` column. The reference is a fixed
  microsecond-since-epoch instant, or the per-column min/max learned at fit;
  the unit is configurable (seconds through weeks) (#61).

### Changed

- `Pipeline` and `ColumnTransformer` (`src/pipeline/`) now validate the same
  way in both phases. `Pipeline::transform` and `ColumnTransformer::transform`
  reject a `DataFrame` with 0 rows, matching what `fit` already did for
  `Pipeline` and what `ColumnTransformer::fit` now does before its 0-column
  check (previously a 0-row frame went through every step and came back as an
  opaque error from the first transformer, or as an empty frame from
  `Pipeline::transform`). A `ColumnTransformer` whose configuration can never
  produce output — no transformers with `Remainder::Drop` — is now rejected by
  `fit` with `Error::InvalidInput` instead of by `transform` with "produced no
  output columns". Column-name collisions across output sources are detected
  before stacking and reported as `Error::InvalidInput` naming the column and
  both sources, rather than surfacing as a raw Polars `hstack` error wrapped in
  `Error::Computation`; this covers both two transformers emitting the same
  generated name and a generated name colliding with a remainder-passthrough
  column (no silent precedence). `ColumnTransformer::new` keeps its signature —
  configuration is checked at `fit`, not at construction. Valid inputs are
  unaffected (#150).

- `AutoTypeDetector` (`src/preprocessing/auto_type.rs`) now samples the non-null
  values of every `String` column and classifies it `Numeric` when at least
  `numeric_string_threshold` of them parse as a number or an ISO 8601
  date/datetime, instead of sending numeric-looking strings to one-hot or
  hashing. The new `numeric_string_threshold` builder method sets that fraction
  (default `0.95`); `fit` rejects values outside `0.0..=1.0` or `NaN` with
  `Error::InvalidInput`. A column that was previously `Categorical` purely
  because its values were numeric strings is now `Numeric`, so downstream
  pipeline shapes change — a string column classified `Numeric` is still
  forwarded untouched as a `String`, and parsing it stays up to the caller.
  Every numeric dtype (`Float32` and the narrow `Int8`/`UInt*` types included,
  not just `Float64`/`Int64`/`Int32`) is now matched explicitly and documented
  as passing through unscaled (#139).

## [0.4.1] - 2026-09-05

### Fixed

- `OneHotEncoder.fit` now rejects generated output names that collide with an
  existing input column or another generated one-hot column (e.g. column `a`
  with category `b_c` and column `a_b` with category `c` both producing
  `a_b_c`), returning `Error::InvalidInput` instead of silently overwriting
  or mis-naming columns (#138).
- `CyclicalEncoder.fit` now rejects periods below 1 with
  `Error::InvalidInput` instead of silently emitting `NaN`/`±Inf`
  sin/cos encodings (`two_pi * v / 0.0`). Period `1` remains valid,
  and fit no longer leaves stale fitted state after a failed re-fit (#149).
- `LeaveOneOutEncoder.transform` no longer silently returns full-sample target
  means when the transform frame is not the exact training frame (a row subset,
  new rows, or a different column set), which leaked each row's own target into
  the training features. It now returns `Error::InvalidInput` in that case, and
  a new explicit `transform_unseen` method applies the full-sample per-category
  means for genuinely new data (#135).
- `VarianceThreshold.fit` now computes each column's variance over finite
  values only, excluding `±Inf`. Previously a column containing a single `±Inf`
  produced a non-finite (NaN/Inf) variance, so its mean and variance were
  meaningless regardless of the finite values; such columns are now selected
  (or dropped) purely on the variance of their finite values, and columns with
  no finite values are skipped, matching the finite-values-only convention used
  by the scalers (#148).
- `LeaveOneOutEncoder` documentation now states the smoothing denominator for
  every row class. Rows whose own target is null or non-finite never contribute
  to their category's statistics, so their leave-one-out set is the `category_n`
  other usable rows and the smoothed denominator is `category_n + alpha`; the
  `category_n - 1 + alpha` form applies only when the row's own target is
  excluded. New tests pin the encoded values against the formula; the encoded
  values themselves are unchanged (#136).
- `KBinsDiscretizer` uniform bin edges are now pinned to the exact observed
  minimum and maximum. Previously `min + (max - min) * k / k` could round off
  the maximum (e.g. `min=3.0`, `max=6.7`, `k=3` produced a final edge of
  `6.700000000000001`), violating the documented inclusive-last-bin contract.
  The effective bin count per column is now exposed via
  `KBinsDiscretizer::effective_bins`, and the docs state that when duplicate
  boundaries collapse the one-hot output width may be smaller than the
  configured `n_bins` (#140).

## [0.4.0] - 2026-08-25

### Added

- `PowerTransformer` for Yeo-Johnson and Box-Cox power transformations,
  with per-column maximum-likelihood lambda estimation and optional
  standardization (#130).

- `ExpandingAggregator` for computing expanding (cumulative) window
  statistics — mean, sum, min, max, and population standard deviation — where
  the statistic at each row covers all rows up to and including it. New
  `Float64` columns named `{column}_expanding_{function}` are appended; nulls
  do not contribute to the accumulator but keep their row position in the
  output, and `min_periods` (default `1`) controls how many non-null
  observations are required before a value is produced (#62).
- `DatetimeFeatures` for extracting calendar components (`Year`, `Month`,
  `Day`, `Hour`, `Minute`, `Second`, `Weekday`, `DayOfYear`, `WeekOfYear`,
  `Quarter`, `IsWeekend`) from `Date`/`Datetime` columns into new columns
  named `{col}_{component}` (`Int32`, except the weekend flag which is
  `Float64`). Columns auto-discover when unspecified; empty component lists
  default to `Year`/`Month`/`Day`; weekday is 0-based (`0 = Monday`) and the
  weekend flag marks Saturday/Sunday; nulls propagate; `Date` columns
  zero-fill time-of-day components; generated-name collisions with input
  columns are rejected at fit and transform. (#59).
- `KBinsDiscretizer` for binning continuous `Float64` features into discrete
  bins using one of three strategies — equal-width (`Uniform`), equal-population
  (`Quantile`), or 1-D k-means (`KMeans`) — and encoding each bin either as an
  ordinal integer column or as one-hot binary columns (optionally dropping the
  first bin to avoid multicollinearity). Non-`Float64` columns pass through,
  out-of-range transform values are clipped to the nearest bin, and columns
  with fewer distinct values than requested bins naturally collapse to fewer
  bins. Missing values are mode-specific: `Ordinal` keeps `null` as `null` and
  emits non-finite inputs as `NaN`, while the one-hot modes encode both as
  all-zero bin columns. (#50).
- `CorrelationThreshold` for removing features that are highly correlated with
  other features, keeping the first (in input order) column from each group of
  mutually correlated columns above a configurable absolute-correlation
  threshold. Supports Pearson and Spearman correlation methods. Non-`Float64`
  columns pass through (are dropped from the output); null/`NaN` values are
  skipped pairwise; undefined correlations (e.g. constant columns) are treated
  as zero so such columns are kept (at threshold `0.0` they are dropped like
  any other). (#51).

### Fixed

- `RollingAggregator` no longer compacts nulls out of fixed-size windows:
  input nulls keep their row positions and a window containing a missing
  value produces a missing result, so output length always matches input
  length. Null-free aggregation behavior is unchanged (#146).
- `FClassif` now uses centered accumulation for ANOVA means and sums of
  squares, so decimal-valued constant features score `0.0`, decimal-valued
  perfect separators score positive infinity, and small real variance remains
  distinguishable at large offsets. Null target rows are excluded without
  losing alignment with their corresponding feature rows (#147).
- `InteractionFeatures.transform` now rejects generated-name collisions
  instead of silently overwriting input data: if an input column already has
  a name that a generated product column would take (e.g. a column literally
  named `a_x_b`), or two distinct pairs generate the same name because input
  names contain the `_x_` separator, `transform` returns `Error::InvalidInput`
  naming the conflict — matching the existing `RatioFeatures` behavior (#142).
- `Binarizer.transform` no longer conflates missing data with a
  below-threshold value: `NaN` inputs are now emitted as null (matching the
  polars-null pass-through behavior of sibling transformers) instead of
  silently becoming `0.0`. Non-finite thresholds (`NaN`, ±`Inf`) are rejected
  at fit time with `Error::InvalidInput` — previously every value silently
  binarized to `0.0` under a `NaN` threshold (#141).

## [0.3.7] - 2026-08-20

### Added

- `ConstantColumnRemover` for removing columns that contain only a single
  unique value (all dtypes). Supports an `ignore_nulls` toggle: by default
  null-only columns are removed, with `ignore_nulls(false)` any column
  containing a null is preserved (#64).
- `DuplicateColumnRemover` for removing columns that are perfect duplicates of
  an earlier column (same dtype and values, keeping the first occurrence).
  Supports a `consider_nulls` toggle: by default null positions must match
  exactly, with `consider_nulls(true)` a null is treated as equal to any value
  (#65).
- `RatioFeatures` for creating element-wise ratio features (`a / b`) from
  pairs of `Float64` columns, with lexicographic pair ordering, an optional
  reciprocal (`b / a`), and an `epsilon` floor on the divisor to avoid
  division-by-zero (#69).
- `FrequencyEncoder` for replacing categorical string values with their
  observed relative frequencies (proportions in `[0, 1]`) learned from the
  training data. Frequencies are normalized by the number of non-null
  observations per column (so they sum to approximately `1.0`), categories
  unseen at transform time are encoded as `0.0`, nulls are preserved as null,
  and the output columns are `Float64` (#54).
- `BinaryEncoder` for encoding categorical string values as binary digit
  columns: each category receives a sorted ordinal ID and each ID is
  decomposed into `max(1, ⌈log₂(n_categories)⌉)` `UInt32` bit columns named
  `{column}_bit_{i}` (least-significant bit first), replacing the source
  column in place while non-string columns pass through. Unseen categories
  encode as an all-zeros vector, nulls are preserved as null across the bit
  columns, and generated-name collisions are rejected rather than silently
  overwriting data (#57).
- `TargetEncoder` for replacing categorical string values with the smoothed
  mean of a supervised target: `(n * cat_mean + alpha * global_mean) /
  (n + alpha)`. The encoder is supervised (`FitSupervised`), takes a
  single-column `Float64` target at fit time, encodes each fitted String
  column in place as `Float64` while non-string columns pass through,
  encodes unseen categories as the global target mean, and preserves nulls.
  Null and non-finite target rows are excluded from all statistics (#56).
- `LeaveOneOutEncoder` for supervised target encoding with leave-one-out
  cross-fitting: each training row is encoded with its category's target
  mean computed from all *other* rows (excluding its own target, which
  avoids target leakage into the training features). Transforming the exact
  training frame returns the per-row leave-one-out encodings; transforming
  new rows returns the full-sample per-category means. Singleton categories
  fall back to the global target mean, unseen categories encode as the
  global mean, nulls are preserved, and an optional `alpha` smoothing pulls
  encodings toward the global mean (#58).
- `StringCleaner` for trimming and collapsing whitespace, normalizing Unicode
  case, and applying pre-compiled regex replacements to selected String
  columns while preserving nulls and the input schema (#67).
- `RareCategoryGrouper` for relabeling infrequent categories in String columns
  to a configurable `"Other"` label, with absolute-count (`MinCount`) or
  relative-frequency (`MinFrequency`) thresholds. Rare and unseen categories
  are grouped, nulls are preserved (or grouped via `treat_null_as_rare`), and
  the column schema is unchanged (#66).
- `MaxAbsScaler` for scaling each `Float64` column by its maximum absolute
  value: training values map into `[-1, 1]` (out-of-sample values may exceed
  the range), without centering, preserving sparsity (zeros remain zeros).
  All-zero columns are left unchanged, nulls and `NaN` are preserved,
  and `NaN`/`±Inf` values are ignored when learning the maximum (#47).
- `Winsorizer` for clipping extreme values at configurable quantiles of the
  training data: values below the lower quantile are raised to it, values
  above the upper quantile are lowered to it, with quantile bounds learned
  per `Float64` column (auto-discovered or explicitly selected). Nulls and
  `NaN` are preserved, `±Inf` is clipped to the bounds, and invalid quantile
  pairs are rejected at fit time (#71).
- `OutlierClipper` for clipping outliers to bounds learned from a
  statistical rule: Tukey's IQR fences (`k = 1.5` by default), z-scores
  (`k = 3`), or the robust median absolute deviation (`k = 3`, MAD scaled by
  the 1.4826 consistency factor). Bounds are learned per `Float64` column
  (auto-discovered or explicitly selected); nulls and `NaN` are preserved,
  `±Inf` is clipped to the bounds, zero-spread and degenerate-overflow
  columns pass through unchanged, and a non-positive multiplier is rejected
  at fit time (#72).

### Fixed

- `ColumnTransformer.transform` now returns a clear `NotFitted` error when
  called before `fit`, and a failed re-fit resets the fitted state so stale
  transformer output cannot be used (#42).

## [0.3.6] - 2026-08-10

### Added

- `CountEncoder` for replacing categorical string values with their raw
  occurrence counts (`u32`) learned from the training data. Categories unseen
  at transform time are encoded as `0`, nulls are preserved as null, and the
  output columns are `UInt32`. The integer-dtype counterpart to frequency
  (proportion) encoding (#55).
- `LogTransformer` for applying logarithmic transformations (`ln`, `log1p`,
  `log2`, `log10`, arbitrary base via `LogMethod::LogBase`) to `Float64`
  columns, with auto-discovery of columns, configurable positive-value
  validation, and null preservation (#70).
- `QuantileTransformer` for transforming features to uniform or standard
  normal distributions via quantile ranks, with configurable `n_quantiles`
  and `OutputDistribution` (#104).

### Fixed

- `Pipeline` now tracks its own fitted state: `transform` before `fit`
  returns a clear `NotFitted` error ("Pipeline has not been fitted...")
  instead of a misleading `Computation` error wrapping an inner step's
  message. `Pipeline::fit`/`transform` also preserve the original error
  variant (`InvalidInput`/`NotFitted`) from failing steps instead of
  collapsing everything into `Computation`. A failed re-fit resets the
  fitted flag so `transform` cannot silently use stale state (#13).
- `PolynomialFeatures.fit` now validates that input columns do not share the
  `"bias"` name with the synthetic bias column, returning a clear
  `InvalidInput` error at fit time instead of crashing on duplicate column
  names during transform (#41).
- `ColumnTransformer.fit` now rejects overlapping column specs, returning a
  clear `InvalidInput` error naming the colliding column and transformer at
  fit time instead of surfacing a confusing hstack error during `transform`
  (#36).

## [0.3.5] - 2026-07-12

### Added

- `InteractionFeatures` for generating pairwise interaction features
  (element-wise products of input column pairs) without the full
  polynomial expansion. Supports `columns`, `min_degree`, and
  `max_degree` configuration via `InteractionFeaturesBuilder` (#68).

### Fixed

- `StandardScaler.fit` now computes variance using the fitted mean
  regardless of `with_mean`. Previously the variance was computed against
  `col_mean` (0.0 when `with_mean` is false), producing incorrect scaling
  when `with_mean = false` (#35).
- `CyclicalEncoder.fit` now validates input columns and configuration
  at fit time, surfacing errors early instead of failing during
  `transform` (#98).
- `Lagger.fit` now rejects duplicate periods at fit time, returning a clear
  `InvalidInput` error instead of silently overwriting lag columns on
  `transform` (Polars `DataFrame::with_column` replaces same-named columns).
- `MissingIndicator.transform` now always adds indicator columns, even
  when the transform data has no nulls. Previously the indicator column
  was conditionally omitted, breaking downstream pipeline schema stability
  (#32).
- `MinMaxScaler.fit` now errors on all-null and all-`f64::NAN` columns
  instead of silently fitting NaN parameters and propagating NaN through
  `transform`. The constant-column guard was bypassed because
  `(NaN).abs() < f64::EPSILON` is `false` per IEEE 754 (#33).
- `SelectKBest.fit` now validates that `k > 0` at fit time, returning a
  clear `InvalidInput` error for `k == 0` instead of failing silently or
  with an opaque downstream error (#44).
- `Binarizer.fit` now rejects empty DataFrames (0 rows) with an
  `InvalidInput` error, matching the convention of every other transformer
  in the crate (#46).
- `StandardScaler.fit` and `RobustScaler.fit` now filter `f64::NAN` values
  before computing statistics (mean, variance, median, IQR) instead of
  silently producing NaN parameters that propagate through `transform`.
  All-null and all-NaN columns now error at fit time (#35).

## [0.3.3] - 2026-07-08

### Fixed

- Corrected `NotFitted` hint messages across all unsupervised transformers
  (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Normalizer`,
  `Binarizer`, `OneHotEncoder`, `LabelEncoder`, `OrdinalEncoder`,
  `SimpleImputer`, `PolynomialFeatures`, `VarianceThreshold`). Each now
  mentions its own name and tells the user to call `.fit(...)` before
  `.transform(...)` instead of the generic "call fit" message (#30).
- `SimpleImputer` `MostFrequent` strategy now deterministically breaks ties
  (the first mode in column order) instead of silently picking a random
  value via unstable sort (#29).

## [0.3.2] - 2026-07-08

### Fixed

- `Normalizer` Max (L∞) norm now uses absolute values (`max(|x_i|)`) instead
  of `max(x_i)`, correcting the normalized output for any row containing
  negative values. The existing `test_max_normalization` test only used
  positive values, so the bug was previously hidden; a regression test
  covering negative values has been added (#9).

## [0.3.1] - 2026-07-07

### Fixed

- `FeatureHasher.fit` now validates that each configured column has `String`
  dtype, surfacing type errors at fit time instead of pushing them to
  `transform`. Non-String columns (e.g. numeric) now fail fast per the
  pipeline contract (#6).

## [0.3.0] - 2026-07-06

### Changed (breaking)

- **Split `Fit` into `Fit` and `FitSupervised`.** Unsupervised transformers now
  implement `Fit<X>` with `fit(&mut self, x: X)` (no target). Only supervised
  transformers (`SelectKBest`) implement `FitSupervised<X, Y>` with
  `fit(&mut self, x: X, y: Y)`. **Migration:** drop the second argument to
  `.fit(...)` on every transformer except `SelectKBest` (e.g.
  `scaler.fit(df, target)` → `scaler.fit(df)`). `use featrs::traits::FitSupervised;`
  where you call `SelectKBest::fit`.
- **`MissingIndicator` moved** from `featrs::traits::missing_indicator` to
  `featrs::preprocessing::missing_indicator`. The prelude re-export is
  unchanged. **Migration:** update any direct `use featrs::traits::missing_indicator`
  paths.
- **`PolynomialFeatures::new` and `PolynomialFeaturesBuilder::build` now return
  `Result<Self>`** instead of panicking on `degree == 0` / missing degree.
  **Migration:** add `.unwrap()` (tests) or `?` (fallible code) at call sites.
- **`Pipeline::new` now returns `Result<Self>`** instead of panicking on empty
  steps. **Migration:** add `.unwrap()` or `?`.
- **`FeatureHasher` uses the signed hashing trick.** Each bucket is now
  incremented by `+1.0` or `-1.0` (determined by a second independent hash),
  so the expected bucket value is zero and collisions no longer bias the mean.
  **Migration:** downstream models trained on unsigned `FeatureHasher` output
  may need retraining; the column count and dtypes are unchanged.

### Added

- `FitTransform::fit_transform(&mut self, x: X) -> Result<Output>` with a
  default implementation of `fit` followed by `transform`. Types may override
  it with a single-pass implementation. `FitSupervised` is re-exported from
  the prelude.
- Tests for the signed hashing trick (`hash_to_bucket` determinism, sign ∈
  `{-1, +1}`, integral bucket values).

### Fixed

- `partial_cmp().unwrap()` → `total_cmp()` at the four float-sort sites
  (NaN-bearing columns no longer panic).
- `AutoTypeDetector::transform` no longer re-fits sub-transformers on every
  call (idempotent, O(N) per call).
- All production `unwrap()`/`expect()` replaced with `Result`-based errors;
  `clippy::unwrap_used`/`expect_used` now denied in production code.

### Changed (non-breaking)

- Declared MSRV 1.91 in `Cargo.toml` (`rust-version = "1.91"`); floor set by
  `polars 0.54` (`_` array lengths, `strict_abs`, transitive `sysinfo`).
- Rewrote CI: cargo caching, Linux/macOS/Windows matrix, rustdoc with
  `-D warnings`, dedicated MSRV job, `cargo audit`, concurrency cancellation.
- Added crate-level lints (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
  and a `clippy.toml`; fixed the 10 `missing_docs` violations.
- Consolidated duplicated preprocessing helpers into a new `util` module
  (`numeric_f64_columns`, `require_f64_columns`, `replace_f64_column`); the
  scaler/polynomial `fit`/`transform` share one copy of the column logic.
- Collapsed the byte-identical crate-root and `prelude` re-export lists into a
  single canonical list in `prelude` (`pub use crate::prelude::*` at root).
- Regression tests for NaN sorts and the first `AutoTypeDetector` tests.

## [0.2.0] - 2026-07-06

### Added

- Time-series transformers: `Lagger`, `RollingAggregator` (with `RollingFn`),
  `Difference`, `CyclicalEncoder`.
- `FeatureHasher` for hashed categorical encoding.
- `AutoTypeDetector` with `ColumnType` inference and a `PolynomialFeaturesBuilder`.
- `prelude` module re-exporting the public API.
- Integration tests covering end-to-end pipelines, feature selection, encoders,
  and imputation.

### Changed

- Actionable error messages across all transformers.
- Polished README with badges, quick start, and feature matrix.

## [0.1.0] - 2026-07-06

### Added

- Core trait hierarchy: `Fit`, `Transform`, `FitTransform` with `Error`/`Result`.
- Preprocessing: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Normalizer`,
  `Binarizer`, `OneHotEncoder`, `LabelEncoder`, `OrdinalEncoder`, `SimpleImputer`,
  `PolynomialFeatures`, `MissingIndicator`.
- Feature selection: `SelectKBest` with `FClassif`, `VarianceThreshold`.
- Pipeline primitives: `Pipeline`, `ColumnTransformer` with `Remainder`.
- Comprehensive API docs, module docs, and contributing guide.

[Unreleased]: https://github.com/featrs/featrs/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/featrs/featrs/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/featrs/featrs/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/featrs/featrs/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/featrs/featrs/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/featrs/featrs/compare/v0.3.7...v0.4.0
[0.3.7]: https://github.com/featrs/featrs/compare/v0.3.6...v0.3.7
[0.3.6]: https://github.com/featrs/featrs/compare/v0.3.5...v0.3.6
[0.3.5]: https://github.com/featrs/featrs/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/featrs/featrs/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/featrs/featrs/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/featrs/featrs/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/featrs/featrs/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/featrs/featrs/releases/tag/v0.3.0
[0.2.0]: https://github.com/featrs/featrs/releases/tag/v0.2.0
[0.1.0]: https://github.com/featrs/featrs/releases/tag/v0.1.0
