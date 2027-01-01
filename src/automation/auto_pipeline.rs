//! Schema-driven automatic preprocessing pipeline.
//!
//! [`AutoPipeline`] inspects the input [`DataFrame`] once, decides how every
//! column should be treated, assembles the matching cleaning, encoding and
//! scaling steps into a [`Pipeline`], and exposes that fitted pipeline for
//! inspection. It is the "one call, sensible defaults" entry point of the
//! crate: instead of hand-wiring a [`ColumnTransformer`]
//! for every dataset, callers describe policy once and reuse the result.
//!
//! # What is decided from the data
//!
//! | Column kind | Treatment |
//! |---|---|
//! | all-null | dropped (always) |
//! | constant (≤ 1 non-null distinct value) | dropped when [`remove_constant`](AutoPipelineConfig::remove_constant) |
//! | exact duplicate of an earlier column | dropped when [`remove_duplicates`](AutoPipelineConfig::remove_duplicates) |
//! | `Date` / `Datetime` | component columns added, originals dropped, when [`detect_datetime`](AutoPipelineConfig::detect_datetime) |
//! | `String`, low cardinality | [`StringCleaner`] when configured, [`RareCategoryGrouper`] when configured, one-hot encoded |
//! | `String`, high cardinality | [`StringCleaner`], optional grouper, then target encoding (classification target) or feature hashing |
//! | `String` that looks numeric | forwarded unchanged as `String` (matching [`AutoTypeDetector`]) |
//! | `Float64` | [`AutoImputer`] when configured, then [`AutoScaler`] when configured |
//! | other numeric (`Int*`, `UInt*`, `Float32`) | forwarded unchanged; imputing and scaling are `Float64`-only |
//! | anything else (`Boolean`, nested …) | forwarded unchanged |
//!
//! The target column named by [`target`](AutoPipelineConfig::target) is never
//! part of the output. It is only used, and only required, when a high
//! cardinality `String` column is target-encoded: that path needs a
//! classification target, detected by dtype (`Int*`, `UInt*` or `Boolean`)
//! with two distinct non-null values, and cast to `Float64` for
//! [`TargetEncoder`]. A target with one class or more than two is hashed
//! instead, because a per-category mean is only meaningful for a binary
//! target. A `Float32`/`Float64` target is treated as continuous, so
//! high-cardinality strings are hashed instead.
//!
//! # Schema contract
//!
//! `fit` freezes the feature columns and dtypes it saw (after removing the
//! target). `transform` requires exactly those columns with those dtypes in the
//! fitted order and rejects missing, retyped, extra, and reordered columns with
//! [`Error::InvalidInput`]. A model fitted on `(age, city)` therefore cannot
//! silently score a frame that renamed `city`, reordered the columns, or
//! switched `city` to `Int64`.
//!
//! # Example
//!
//! ```rust
//! use featrs::automation::auto_pipeline::{
//!     AutoPipeline, AutoPipelineConfig, AutoScalerConfig,
//! };
//! use featrs::traits::{Fit, Transform};
//! use polars::prelude::{Column, DataFrame, NamedFrom, Series};
//!
//! let x = DataFrame::new(
//!     3,
//!     vec![Column::from(Series::new(
//!         "height".into(),
//!         &[1.0_f64, 2.0, 3.0],
//!     ))],
//! )?;
//!
//! let mut auto = AutoPipeline::new(
//!     AutoPipelineConfig::default().scaler(AutoScalerConfig::default()),
//! );
//! auto.fit(x.clone())?;
//! let out = auto.transform(x)?;
//!
//! assert_eq!(out.get_column_names(), vec!["height"]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::{HashMap, HashSet};

use polars::prelude::*;

use crate::pipeline::column_transformer::Remainder;
use crate::pipeline::{ColumnTransformer, DataFrameTransformer, Pipeline};
use crate::preprocessing::auto_imputer::{AutoImputer, NullColumnBehavior};
use crate::preprocessing::auto_scaler::{AutoScaler, ScalingStrategy};
use crate::preprocessing::auto_type::{AutoTypeDetector, ColumnType};
use crate::preprocessing::constant_column_remover::ConstantColumnRemover;
use crate::preprocessing::datetime_features::DatetimeFeatures;
use crate::preprocessing::duplicate_column_remover::DuplicateColumnRemover;
use crate::preprocessing::encoder::{HandleUnknown, OneHotEncoder};
use crate::preprocessing::encoder_target::TargetEncoder;
use crate::preprocessing::feature_hasher::FeatureHasher;
use crate::preprocessing::imputer::Strategy;
use crate::preprocessing::rare_category_grouper::{RareCategoryGrouper, Threshold};
use crate::preprocessing::string_cleaner::StringCleaner;
use crate::traits::output_names::{ensure_fitted, fitted_state, identity_names};
use crate::traits::schema::{SchemaSpec, validate_schema};
use crate::traits::{Error, FeatureNamesOut, Fit, FitSupervised, Result, Transform};
use crate::util::{DEFAULT_MAX_OUTPUT_CELLS, is_datetime_dtype};

/// Configuration for the [`AutoScaler`] step.
///
/// Mirrors the builder of [`AutoScaler`]. Kept as plain data so
/// [`AutoPipelineConfig`] stays cloneable and a pipeline can be re-fitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoScalerConfig {
    /// Scaling strategy passed to [`AutoScaler::strategy`].
    pub strategy: ScalingStrategy,
}

impl Default for AutoScalerConfig {
    fn default() -> Self {
        Self {
            strategy: ScalingStrategy::Auto,
        }
    }
}

impl AutoScalerConfig {
    /// Create a config using [`ScalingStrategy::Auto`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Force one scaling strategy instead of the per-column heuristic.
    pub fn strategy(mut self, strategy: ScalingStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    fn build(&self) -> AutoScaler {
        AutoScaler::new().strategy(self.strategy)
    }
}

/// Configuration for the [`AutoImputer`] step.
///
/// Mirrors the builders of [`AutoImputer`]. Kept as plain data so
/// [`AutoPipelineConfig`] stays cloneable and a pipeline can be re-fitted.
/// See [`AutoImputer::high_null_threshold`] and [`AutoImputer::skew_threshold`]
/// for valid values and how to disable either heuristic.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoImputerConfig {
    /// Force one imputation strategy for every imputed column.
    pub force_strategy: Option<Strategy>,
    /// Null fraction at or above which a column is left unchanged
    /// (default `0.5`).
    pub high_null_threshold: f64,
    /// `|skewness|` above which the median is used instead of the mean
    /// (default `1.0`).
    pub skew_threshold: f64,
    /// How to handle a `Float64` column that is entirely missing.
    pub null_column_behavior: NullColumnBehavior,
}

impl Default for AutoImputerConfig {
    fn default() -> Self {
        Self {
            force_strategy: None,
            high_null_threshold: 0.5,
            skew_threshold: 1.0,
            null_column_behavior: NullColumnBehavior::Drop,
        }
    }
}

impl AutoImputerConfig {
    /// Create a config using the per-column heuristic.
    pub fn new() -> Self {
        Self::default()
    }

    /// Force one [`Strategy`] for every imputed column.
    pub fn force_strategy(mut self, strategy: Strategy) -> Self {
        self.force_strategy = Some(strategy);
        self
    }

    /// Set the null fraction at or above which a column is left unchanged.
    pub fn high_null_threshold(mut self, threshold: f64) -> Self {
        self.high_null_threshold = threshold;
        self
    }

    /// Set the `|skewness|` above which the median is used.
    pub fn skew_threshold(mut self, threshold: f64) -> Self {
        self.skew_threshold = threshold;
        self
    }

    /// Set how an entirely missing `Float64` column is handled.
    pub fn null_column_behavior(mut self, behavior: NullColumnBehavior) -> Self {
        self.null_column_behavior = behavior;
        self
    }

    fn build(&self) -> AutoImputer {
        let mut imputer = AutoImputer::new()
            .high_null_threshold(self.high_null_threshold)
            .skew_threshold(self.skew_threshold)
            .null_column_behavior(self.null_column_behavior);
        if let Some(strategy) = self.force_strategy {
            imputer = imputer.force_strategy(strategy);
        }
        imputer
    }
}

/// Configuration for the [`RareCategoryGrouper`] step.
///
/// Mirrors the builders of [`RareCategoryGrouper`]. Kept as plain data so
/// [`AutoPipelineConfig`] stays cloneable and a pipeline can be re-fitted.
#[derive(Debug, Clone, PartialEq)]
pub struct RareCategoryGrouperConfig {
    /// Categories below this threshold are relabeled (default
    /// [`Threshold::MinCount`]).
    pub threshold: Threshold,
    /// Label used for rare and unseen categories (default `"Other"`).
    pub other_label: String,
    /// Whether nulls are relabeled too (default `false`).
    pub treat_null_as_rare: bool,
}

impl Default for RareCategoryGrouperConfig {
    fn default() -> Self {
        Self {
            threshold: Threshold::MinCount(5),
            other_label: "Other".to_string(),
            treat_null_as_rare: false,
        }
    }
}

impl RareCategoryGrouperConfig {
    /// Create a config with the grouper defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the rarity threshold.
    pub fn threshold(mut self, threshold: Threshold) -> Self {
        self.threshold = threshold;
        self
    }

    /// Set the label for rare and unseen categories.
    pub fn other_label(mut self, label: impl Into<String>) -> Self {
        self.other_label = label.into();
        self
    }

    /// Relabel nulls along with rare categories.
    pub fn treat_null_as_rare(mut self, treat: bool) -> Self {
        self.treat_null_as_rare = treat;
        self
    }

    fn build(&self, columns: &[String]) -> RareCategoryGrouper {
        let refs = column_refs(columns);
        RareCategoryGrouper::new()
            .columns(&refs)
            .threshold(self.threshold)
            .other_label(&self.other_label)
            .treat_null_as_rare(self.treat_null_as_rare)
    }
}

/// Policy for [`AutoPipeline`].
///
/// The defaults are deliberately conservative: only all-null, constant and
/// datetime columns are touched. Enable scaling, imputation or string cleanup
/// explicitly (or use [`AutoPipeline::from_inferred_schema`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AutoPipelineConfig {
    /// Column to use as the supervised target. Never emitted by `transform`.
    pub target: Option<String>,
    /// `String` columns with fewer distinct non-null values than this are
    /// one-hot encoded; the rest are high cardinality (default `20`).
    pub cat_threshold: usize,
    /// Number of hashed output columns for high-cardinality strings
    /// (default `100`).
    pub hash_buckets: usize,
    /// Expand `Date`/`Datetime` columns into component columns
    /// (default `true`).
    pub detect_datetime: bool,
    /// Drop columns with a single distinct non-null value (default `true`).
    pub remove_constant: bool,
    /// Drop columns that exactly duplicate an earlier column
    /// (default `false`).
    pub remove_duplicates: bool,
    /// Trim and collapse whitespace in `String` columns before encoding
    /// (default `false`).
    pub normalize_strings: bool,
    /// Policy for one-hot categories that were not seen at fit time
    /// (default [`HandleUnknown::Ignore`], so new data can be scored).
    pub handle_unknown: HandleUnknown,
    /// Optional rare-category grouping before encoding.
    pub rare_category_grouper: Option<RareCategoryGrouperConfig>,
    /// Optional automatic scaling of numeric columns.
    pub scaler: Option<AutoScalerConfig>,
    /// Optional automatic imputation of numeric columns.
    pub imputer: Option<AutoImputerConfig>,
}

impl Default for AutoPipelineConfig {
    fn default() -> Self {
        Self {
            target: None,
            cat_threshold: 20,
            hash_buckets: 100,
            detect_datetime: true,
            remove_constant: true,
            remove_duplicates: false,
            normalize_strings: false,
            handle_unknown: HandleUnknown::Ignore,
            rare_category_grouper: None,
            scaler: None,
            imputer: None,
        }
    }
}

impl AutoPipelineConfig {
    /// Create the default configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the supervised target column.
    pub fn target(mut self, target: impl Into<String>) -> Self {
        self.target = Some(target.into());
        self
    }

    /// Set the one-hot cardinality threshold.
    pub fn cat_threshold(mut self, threshold: usize) -> Self {
        self.cat_threshold = threshold;
        self
    }

    /// Set the number of feature-hashing buckets.
    pub fn hash_buckets(mut self, buckets: usize) -> Self {
        self.hash_buckets = buckets;
        self
    }

    /// Enable or disable datetime component extraction.
    pub fn detect_datetime(mut self, detect: bool) -> Self {
        self.detect_datetime = detect;
        self
    }

    /// Enable or disable constant-column removal.
    pub fn remove_constant(mut self, remove: bool) -> Self {
        self.remove_constant = remove;
        self
    }

    /// Enable or disable duplicate-column removal.
    pub fn remove_duplicates(mut self, remove: bool) -> Self {
        self.remove_duplicates = remove;
        self
    }

    /// Enable or disable string whitespace normalization.
    pub fn normalize_strings(mut self, normalize: bool) -> Self {
        self.normalize_strings = normalize;
        self
    }

    /// Set the policy for one-hot categories unseen at fit time.
    pub fn handle_unknown(mut self, policy: HandleUnknown) -> Self {
        self.handle_unknown = policy;
        self
    }

    /// Add rare-category grouping before encoding.
    pub fn rare_category_grouper(mut self, config: RareCategoryGrouperConfig) -> Self {
        self.rare_category_grouper = Some(config);
        self
    }

    /// Add automatic scaling of numeric columns.
    pub fn scaler(mut self, config: AutoScalerConfig) -> Self {
        self.scaler = Some(config);
        self
    }

    /// Add automatic imputation of numeric columns.
    pub fn imputer(mut self, config: AutoImputerConfig) -> Self {
        self.imputer = Some(config);
        self
    }
}

/// Preprocessing pipeline assembled from an inferred data schema.
///
/// Call [`fit`](Fit::fit) once on training data, then
/// [`transform`](Transform::transform) any frame with the same feature schema.
/// `transform` and [`feature_names_out`](FeatureNamesOut::feature_names_out)
/// reject missing, unexpected, duplicate, or reordered feature columns; the
/// target column may appear anywhere or be absent. The assembled steps are
/// available through [`prepared_pipeline`](AutoPipeline::prepared_pipeline).
///
/// `AutoPipeline` owns the assembled [`Pipeline`], so the pipeline is refitted
/// as a unit and its steps keep their configuration across re-fits. The
/// encoders' output budget set by [`max_output_cells`](AutoPipeline::max_output_cells) is
/// kept across re-fits too; changing it after `fit` clears the fitted plan and
/// requires a re-fit, because the budget is baked into the assembled encoder.
pub struct AutoPipeline {
    fitted: bool,
    config: AutoPipelineConfig,
    max_output_cells: usize,
    inner: Option<Pipeline>,
}

impl AutoPipeline {
    /// Create an unfitted pipeline from `config`.
    ///
    /// `config` is not validated here; invalid values (for example
    /// [`hash_buckets`](AutoPipelineConfig::hash_buckets) = 0) are reported by
    /// [`fit`](Fit::fit).
    pub fn new(config: AutoPipelineConfig) -> Self {
        Self {
            fitted: false,
            config,
            max_output_cells: DEFAULT_MAX_OUTPUT_CELLS,
            inner: None,
        }
    }

    /// Set the output-cell budget of the internal encoders (default
    /// [`DEFAULT_MAX_OUTPUT_CELLS`]).
    ///
    /// The internal [`OneHotEncoder`] rejects an output of more than `n` cells
    /// (rows times one-hot columns) at transform, before allocating it, and the
    /// internal [`FeatureHasher`] rejects more than `n` cells (rows times hash
    /// buckets) at fit as well as at transform. Both errors are reported as
    /// [`Error::InvalidInput`] with the original message. The budget applies
    /// only to the encoders in the fitted plan, so a target-encoded column is
    /// not checked against `hash_buckets`.
    ///
    /// The budget is baked into the assembled encoder when [`fit`](Fit::fit)
    /// runs. Changing it after a successful fit clears the fitted plan, so
    /// `transform` returns [`Error::NotFitted`] until the pipeline is refitted.
    pub fn max_output_cells(mut self, n: usize) -> Self {
        if self.max_output_cells != n {
            self.max_output_cells = n;
            self.fitted = false;
            self.inner = None;
        }
        self
    }

    /// Build a pipeline whose policy is inferred from `df`.
    ///
    /// The returned pipeline uses the default configuration plus automatic
    /// imputation when a `Float64` column has missing values (null or `NaN`) and automatic
    /// scaling when the frame has at least one `Float64` column.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when `df` has 0 rows or 0 columns.
    pub fn from_inferred_schema(df: &DataFrame) -> Result<Self> {
        if df.height() == 0 {
            return Err(Error::InvalidInput(
                "AutoPipeline::from_inferred_schema: the DataFrame has 0 rows.".to_string(),
            ));
        }
        if df.width() == 0 {
            return Err(Error::InvalidInput(
                "AutoPipeline::from_inferred_schema: the DataFrame has 0 columns.".to_string(),
            ));
        }

        let mut config = AutoPipelineConfig::default();
        // `AutoImputer` and `AutoScaler` only operate on Float64 columns, so
        // only those enable the numeric steps.
        let numeric = df
            .columns()
            .iter()
            .filter(|column| matches!(column.dtype(), DataType::Float64));
        let mut has_numeric = false;
        let mut has_missing_numeric = false;
        for column in numeric {
            has_numeric = true;
            // Polars does not count NaN as null, but `AutoImputer` treats it as
            // missing, so check for both.
            if column.null_count() > 0
                || column
                    .f64()
                    .is_ok_and(|ca| ca.iter().flatten().any(f64::is_nan))
            {
                has_missing_numeric = true;
                break;
            }
        }
        if has_missing_numeric {
            config.imputer = Some(AutoImputerConfig::default());
        }
        if has_numeric {
            config.scaler = Some(AutoScalerConfig::default());
        }
        Ok(Self::new(config))
    }

    /// The policy this pipeline was built with.
    pub fn config(&self) -> &AutoPipelineConfig {
        &self.config
    }

    /// Whether [`fit`](Fit::fit) has completed successfully.
    pub fn is_fitted(&self) -> bool {
        self.fitted
    }

    /// The assembled, fitted pipeline, for inspection or reuse.
    ///
    /// The leading `"validate_schema"` step removes the configured target
    /// column when present and enforces the feature schema frozen at fit time,
    /// so transforming or calling
    /// [`feature_names_out`](FeatureNamesOut::feature_names_out) through the
    /// returned pipeline preserves the same invariants as [`AutoPipeline`]
    /// itself.
    ///
    /// Before a successful `fit` this returns [`Error::NotFitted`]; there is no
    /// assembled pipeline to inspect yet.
    pub fn prepared_pipeline(&self) -> Result<&Pipeline> {
        fitted_state(
            self.fitted,
            self.inner.as_ref(),
            "AutoPipeline",
            "prepared_pipeline",
        )
    }

    /// Build the step list for a feature frame, using `y` for target encoding.
    fn assemble(
        &self,
        features: &DataFrame,
        y: Option<&DataFrame>,
        classification: bool,
    ) -> Result<Pipeline> {
        let config = &self.config;
        let feature_schema: Vec<(String, DataType)> = features
            .columns()
            .iter()
            .map(|column| (column.name().to_string(), column.dtype().clone()))
            .collect();
        let height = features.height();
        let all_names: Vec<String> = features
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();

        // Columns that carry no information and cannot be encoded: all null.
        let all_null: Vec<String> = features
            .columns()
            .iter()
            .filter(|column| column.null_count() == height)
            .map(|column| column.name().to_string())
            .collect();
        let after_null: Vec<String> = all_names
            .iter()
            .filter(|name| !all_null.contains(name))
            .cloned()
            .collect();
        if after_null.is_empty() {
            return Err(Error::InvalidInput(
                "AutoPipeline.fit: every feature column is entirely null; no columns remain to model."
                    .to_string(),
            ));
        }
        let working = select_columns(features, &after_null, "AutoPipeline.fit")?;

        // Constant columns are a fit-time decision, not a transform-time one.
        let constant: Vec<String> = if config.remove_constant {
            let mut constant = Vec::new();
            for column in working.columns() {
                if is_constant(column)? {
                    constant.push(column.name().to_string());
                }
            }
            if constant.len() == working.width() {
                return Err(Error::InvalidInput(format!(
                    "AutoPipeline.fit: all {} feature column(s) are constant (≤ 1 distinct non-null value). No columns remain to model.",
                    working.width()
                )));
            }
            constant
        } else {
            Vec::new()
        };

        let survivors_after_constant: Vec<String> = working
            .get_column_names()
            .iter()
            .filter(|name| {
                !constant
                    .iter()
                    .any(|constant| constant.as_str() == name.as_str())
            })
            .map(|name| name.to_string())
            .collect();
        let after_constant =
            select_columns(&working, &survivors_after_constant, "AutoPipeline.fit")?;

        // Duplicate removal is probed on the post-constant frame so the plan
        // names the columns that actually reach the encoder.
        let mut deduplicated = false;
        let mut planned_names = survivors_after_constant;
        if config.remove_duplicates {
            let mut remover = DuplicateColumnRemover::new();
            remover.fit(after_constant.clone())?;
            let names: Vec<String> = after_constant
                .get_column_names()
                .iter()
                .map(|name| name.to_string())
                .collect();
            let survivors = remover.feature_names_out(&names)?;
            if survivors.len() < names.len() {
                deduplicated = true;
                planned_names = survivors;
            }
        }
        let planned = select_columns(&after_constant, &planned_names, "AutoPipeline.fit")?;

        let string_columns: Vec<String> = planned
            .columns()
            .iter()
            .filter(|column| matches!(column.dtype(), DataType::String))
            .map(|column| column.name().to_string())
            .collect();

        // Column classification reuses the crate's detector: it owns the
        // numeric-looking-string and cardinality-threshold rules. When strings
        // are normalized, classify the cleaned values so trimming cannot push
        // a column over the cardinality threshold.
        let detection_frame = if config.normalize_strings && !string_columns.is_empty() {
            let refs = column_refs(&string_columns);
            let mut cleaner = StringCleaner::new()
                .columns(&refs)
                .trim()
                .collapse_internal_ws();
            cleaner.fit(planned.clone())?;
            cleaner.transform(planned.clone())?
        } else {
            planned.clone()
        };
        // The detector is used only to classify columns, which does not depend
        // on its bucket count or budget. The assembled encoders enforce
        // `hash_buckets` and `max_output_cells` on the outputs the plan
        // actually produces, so a target-encoded column is not rejected over a
        // hasher it never uses. Fitting the detector's encoders allocates no
        // output.
        let mut detector = AutoTypeDetector::new()
            .cat_threshold(config.cat_threshold)
            .hash_buckets(1)
            .max_output_cells(usize::MAX);
        detector.detect(&detection_frame)?;
        let detected: HashMap<String, ColumnType> = detector
            .column_types()
            .unwrap_or(&[])
            .iter()
            .map(|(name, kind)| (name.clone(), kind.clone()))
            .collect();

        let mut numeric = Vec::new();
        let mut datetime = Vec::new();
        let mut low_cardinality = Vec::new();
        let mut high_cardinality = Vec::new();

        for column in planned.columns() {
            let name = column.name().to_string();
            let dtype = column.dtype();
            if is_datetime_dtype(dtype) {
                if config.detect_datetime {
                    datetime.push(name);
                }
                continue;
            }
            // `AutoImputer` and `AutoScaler` only handle Float64. Other
            // numeric dtypes fall through to the passthrough remainder so
            // their values are never coerced lossily.
            if matches!(dtype, DataType::Float64) {
                numeric.push(name);
                continue;
            }
            if !matches!(dtype, DataType::String) {
                continue;
            }
            match detected.get(&name) {
                Some(ColumnType::Categorical) => low_cardinality.push(name),
                Some(ColumnType::HighCardinality) => high_cardinality.push(name),
                // Numeric-looking strings are forwarded unchanged; anything
                // the detector left undecided is a passthrough too.
                _ => {}
            }
        }

        let use_target_encoder =
            config.target.is_some() && classification && !high_cardinality.is_empty();

        let mut steps: Vec<(String, Box<dyn DataFrameTransformer>)> = vec![(
            "validate_schema".to_string(),
            Box::new(SchemaGuard::new(config.target.clone(), feature_schema)),
        )];
        if !all_null.is_empty() {
            steps.push((
                "drop_all_null".to_string(),
                Box::new(DropColumns::new(all_null)),
            ));
        }
        if !constant.is_empty() {
            steps.push((
                "remove_constant".to_string(),
                Box::new(ConstantColumnRemover::new()),
            ));
        }
        if deduplicated {
            steps.push((
                "remove_duplicates".to_string(),
                Box::new(DuplicateColumnRemover::new()),
            ));
        }
        if !datetime.is_empty() {
            let refs = column_refs(&datetime);
            steps.push((
                "datetime_features".to_string(),
                Box::new(DatetimeFeatures::new().columns(&refs)),
            ));
            steps.push((
                "drop_datetime_sources".to_string(),
                Box::new(DropColumns::new(datetime)),
            ));
        }
        if config.normalize_strings && !string_columns.is_empty() {
            let refs = column_refs(&string_columns);
            steps.push((
                "clean_strings".to_string(),
                Box::new(
                    StringCleaner::new()
                        .columns(&refs)
                        .trim()
                        .collapse_internal_ws(),
                ),
            ));
        }
        if let Some(grouper) = &config.rare_category_grouper {
            let encoded: Vec<String> = low_cardinality
                .iter()
                .chain(high_cardinality.iter())
                .cloned()
                .collect();
            if !encoded.is_empty() {
                steps.push((
                    "group_rare_categories".to_string(),
                    Box::new(grouper.build(&encoded)),
                ));
            }
        }
        if use_target_encoder {
            steps.push(target_encoder_step(high_cardinality.clone(), y)?);
        }

        let mut entries: Vec<ColumnEntry> = Vec::new();
        if let Some(entry) = numeric_entry(numeric, config)? {
            entries.push(entry);
        }
        if !low_cardinality.is_empty() {
            entries.push((
                "categorical".to_string(),
                Box::new(
                    OneHotEncoder::new()
                        .handle_unknown(config.handle_unknown)
                        .max_output_cells(self.max_output_cells),
                ),
                low_cardinality,
            ));
        }
        if !high_cardinality.is_empty() && !use_target_encoder {
            let refs = column_refs(&high_cardinality);
            entries.push((
                "high_cardinality".to_string(),
                Box::new(
                    FeatureHasher::new(&refs, config.hash_buckets)
                        .max_output_cells(self.max_output_cells),
                ),
                high_cardinality,
            ));
        }
        if !entries.is_empty() {
            steps.push((
                "column_transformers".to_string(),
                Box::new(ColumnTransformer::new(entries, Remainder::Passthrough)),
            ));
        }

        Pipeline::new(steps)
    }
}

type ColumnEntry = (String, Box<dyn DataFrameTransformer>, Vec<String>);

fn numeric_entry(columns: Vec<String>, config: &AutoPipelineConfig) -> Result<Option<ColumnEntry>> {
    if columns.is_empty() || (config.imputer.is_none() && config.scaler.is_none()) {
        return Ok(None);
    }
    let mut steps: Vec<(String, Box<dyn DataFrameTransformer>)> = Vec::new();
    if let Some(imputer) = &config.imputer {
        steps.push(("imputer".to_string(), Box::new(imputer.build())));
    }
    if let Some(scaler) = &config.scaler {
        steps.push(("scaler".to_string(), Box::new(scaler.build())));
    }
    Ok(Some((
        "numeric".to_string(),
        Box::new(Pipeline::new(steps)?),
        columns,
    )))
}

fn target_encoder_step(
    columns: Vec<String>,
    y: Option<&DataFrame>,
) -> Result<(String, Box<dyn DataFrameTransformer>)> {
    let y = y.ok_or_else(|| {
        Error::InvalidInput(
            "AutoPipeline.fit: target encoding requires the configured target column.".to_string(),
        )
    })?;
    let original_target = y
        .columns()
        .first()
        .ok_or_else(|| {
            Error::InvalidInput(
                "AutoPipeline.fit: target encoding requires a non-empty target.".to_string(),
            )
        })?
        .as_materialized_series();
    let target_series = original_target.cast(&DataType::Float64).map_err(|error| {
        Error::InvalidInput(format!(
            "AutoPipeline.fit: the target must be numeric for target encoding: {error}"
        ))
    })?;
    // Keep the established numeric encoding for labels that remain distinct.
    // Reject a lossy cast instead of silently turning two classes into one.
    if original_target.dtype().is_integer() {
        let count = |series: &Series| {
            series.drop_nulls().n_unique().map_err(|error| {
                Error::Computation(format!(
                    "AutoPipeline.fit: failed to count target classes for target encoding: {error}"
                ))
            })
        };
        if count(original_target)? != count(&target_series)? {
            return Err(Error::InvalidInput(
                "AutoPipeline.fit: distinct target classes collapse when converted to Float64 for target encoding."
                    .to_string(),
            ));
        }
    }
    let target_frame =
        DataFrame::new(y.height(), vec![Column::from(target_series)]).map_err(|error| {
            Error::Computation(format!(
                "AutoPipeline.fit: failed to prepare the target for target encoding: {error}"
            ))
        })?;
    Ok((
        "target_encode_high_cardinality".to_string(),
        Box::new(TargetEncoderStep::new(columns, target_frame)),
    ))
}

impl Fit<DataFrame> for AutoPipeline {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset first: a failed re-fit must not leave the previous plan
        // usable with the new data.
        self.fitted = false;
        self.inner = None;

        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "AutoPipeline.fit: the DataFrame has 0 rows.".to_string(),
            ));
        }
        if x.width() == 0 {
            return Err(Error::InvalidInput(
                "AutoPipeline.fit: the DataFrame has 0 columns.".to_string(),
            ));
        }
        if self.config.hash_buckets == 0 {
            return Err(Error::InvalidInput(
                "AutoPipeline.fit: hash_buckets must be at least 1.".to_string(),
            ));
        }
        if let Some(target) = self.config.target.as_deref()
            && target.trim().is_empty()
        {
            return Err(Error::InvalidInput(
                "AutoPipeline.fit: the target column name must not be empty.".to_string(),
            ));
        }

        let (features, y, classification) = if let Some(target) = self.config.target.clone() {
            let target_column = x.column(target.as_str()).map_err(|_| {
                Error::InvalidInput(format!(
                    "AutoPipeline.fit: target column '{target}' is not present in the DataFrame."
                ))
            })?;
            // Target encoding averages the target per category, which is only
            // meaningful for a binary classification target. Multiclass and
            // single-class integer targets are hashed below instead: a
            // constant target would encode every category as that constant.
            let distinct_targets = target_column.drop_nulls().n_unique().map_err(|error| {
                Error::Computation(format!(
                    "AutoPipeline.fit: failed to count distinct target values: {error}"
                ))
            })?;
            let classification = (target_column.dtype().is_integer()
                || matches!(target_column.dtype(), DataType::Boolean))
                && distinct_targets == 2;
            let y = DataFrame::new(
                x.height(),
                vec![Column::from(target_column.as_materialized_series().clone())],
            )
            .map_err(|error| {
                Error::Computation(format!(
                    "AutoPipeline.fit: failed to isolate target column '{target}': {error}"
                ))
            })?;
            (
                strip_target(x, Some(target.as_str()))?,
                Some(y),
                classification,
            )
        } else {
            (x, None, false)
        };

        if features.width() == 0 {
            return Err(Error::InvalidInput(
                "AutoPipeline.fit: no feature columns remain after removing the target."
                    .to_string(),
            ));
        }

        let feature_names: Vec<String> = features
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();
        let mut pipeline = self.assemble(&features, y.as_ref(), classification)?;
        pipeline.fit(features)?;
        // `Pipeline::fit` never transforms its last step, and the column
        // transformer only rejects colliding output names (an input column
        // named like a generated one, e.g. `color_red`) when it builds its
        // output. Plan the names now, so a plan whose `transform` would always
        // fail is rejected here.
        if let Err(e) = pipeline.feature_names_out(&feature_names) {
            return Err(match e {
                Error::InvalidInput(msg) => Error::InvalidInput(format!(
                    "AutoPipeline.fit: the fitted plan cannot produce its output: {msg} \
                     Rename the input column that collides with a generated name."
                )),
                other => other,
            });
        }
        self.inner = Some(pipeline);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for AutoPipeline {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        self.prepared_pipeline()?.transform(x)
    }

    fn transform_batch(&self, x: DataFrame) -> Result<DataFrame> {
        self.prepared_pipeline()?.transform_batch(x)
    }
}

impl FeatureNamesOut for AutoPipeline {
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        self.prepared_pipeline()?.feature_names_out(input_columns)
    }
}

/// Remove the target column if it is present, leaving the features.
fn strip_target(x: DataFrame, target: Option<&str>) -> Result<DataFrame> {
    let Some(target) = target else {
        return Ok(x);
    };
    if !x
        .get_column_names()
        .iter()
        .any(|name| name.as_str() == target)
    {
        return Ok(x);
    }
    let keep: Vec<&str> = x
        .get_column_names()
        .iter()
        .filter(|name| name.as_str() != target)
        .map(|name| name.as_str())
        .collect();
    if keep.is_empty() {
        return DataFrame::new(x.height(), Vec::<Column>::new()).map_err(|error| {
            Error::Computation(format!(
                "AutoPipeline: failed to remove target column '{target}': {error}"
            ))
        });
    }
    x.select(keep).map_err(|error| {
        Error::Computation(format!(
            "AutoPipeline: failed to remove target column '{target}': {error}"
        ))
    })
}

/// Leading step of every assembled [`AutoPipeline`] plan: removes the
/// configured target column when present and enforces the exact feature schema
/// (column set, dtypes and order) frozen at fit time.
struct SchemaGuard {
    target: Option<String>,
    feature_names: Vec<String>,
    schema_spec: SchemaSpec,
    fitted: bool,
}

impl SchemaGuard {
    fn new(target: Option<String>, feature_schema: Vec<(String, DataType)>) -> Self {
        let feature_names = feature_schema
            .iter()
            .map(|(name, _)| name.clone())
            .collect();
        let schema_spec = SchemaSpec::from_names(feature_schema);
        Self {
            target,
            feature_names,
            schema_spec,
            fitted: false,
        }
    }

    /// Check feature column names (target already removed) against the
    /// layout frozen at fit time: no duplicates, nothing missing, nothing
    /// extra, and the fitted order. The output keeps the input's column
    /// order, so a reordered input would silently reorder the output.
    fn validate_feature_columns(&self, columns: &[&str], phase: &str) -> Result<()> {
        let mut seen = HashSet::with_capacity(columns.len());
        if let Some(name) = columns.iter().copied().find(|&name| !seen.insert(name)) {
            return Err(Error::InvalidInput(format!(
                "AutoPipeline.{phase}: duplicate column '{name}' in the input."
            )));
        }
        self.validate_unique_feature_columns(columns, &seen, phase)
    }

    fn validate_unique_feature_columns(
        &self,
        columns: &[&str],
        seen: &HashSet<&str>,
        phase: &str,
    ) -> Result<()> {
        if let Some(name) = self
            .feature_names
            .iter()
            .find(|name| !seen.contains(name.as_str()))
        {
            return Err(Error::InvalidInput(format!(
                "AutoPipeline.{phase}: fitted column '{name}' is missing from the input."
            )));
        }
        let expected: HashSet<&str> = self.feature_names.iter().map(String::as_str).collect();
        if let Some(name) = columns
            .iter()
            .copied()
            .find(|&name| !expected.contains(name))
        {
            return Err(Error::InvalidInput(format!(
                "AutoPipeline.{phase}: unexpected column '{name}'. The feature schema was frozen at fit time."
            )));
        }
        // Same set, no duplicates: both lists have the same length, so zip
        // covers every position.
        if let Some((position, (actual, fitted))) = columns
            .iter()
            .copied()
            .zip(&self.feature_names)
            .enumerate()
            .find(|(_, (actual, fitted))| *actual != fitted.as_str())
        {
            return Err(Error::InvalidInput(format!(
                "AutoPipeline.{phase}: column order differs from the fitted order. \
                 Position {position} is '{actual}' but was '{fitted}' at fit time."
            )));
        }
        Ok(())
    }

    fn prepare(&self, x: DataFrame, phase: &str) -> Result<DataFrame> {
        if x.height() == 0 {
            return Err(Error::InvalidInput(format!(
                "AutoPipeline.{phase}: the DataFrame has 0 rows."
            )));
        }
        let features = strip_target(x, self.target.as_deref())?;
        // Freeze the feature schema: missing or retyped columns are drift.
        validate_schema(&self.schema_spec, &features)?;
        let names: Vec<&str> = features
            .get_column_names()
            .iter()
            .map(|name| name.as_str())
            .collect();
        self.validate_feature_columns(&names, phase)?;
        Ok(features)
    }
}

impl Fit<DataFrame> for SchemaGuard {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        self.prepare(x, "fit")?;
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for SchemaGuard {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        ensure_fitted(self.fitted, "SchemaGuard")?;
        self.prepare(x, "transform")
    }
}

impl FeatureNamesOut for SchemaGuard {
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "SchemaGuard")?;
        let mut seen = HashSet::with_capacity(input_columns.len());
        if let Some(name) = input_columns
            .iter()
            .find(|name| !seen.insert(name.as_str()))
        {
            return Err(Error::InvalidInput(format!(
                "AutoPipeline.feature_names_out: duplicate column '{name}' in the input."
            )));
        }
        let feature_columns: Vec<&str> = match self.target.as_deref() {
            Some(target) => input_columns
                .iter()
                .map(String::as_str)
                .filter(|&name| name != target)
                .collect(),
            None => input_columns.iter().map(String::as_str).collect(),
        };
        // `self.feature_names` never contains the configured target, so `seen`
        // holds the exact presence set needed to check missing features.
        self.validate_unique_feature_columns(&feature_columns, &seen, "feature_names_out")?;
        Ok(feature_columns.into_iter().map(str::to_string).collect())
    }
}

/// Remove a fixed set of columns, preserving the order of the survivors.
struct DropColumns {
    columns: Vec<String>,
    fitted: bool,
}

impl DropColumns {
    fn new(columns: Vec<String>) -> Self {
        Self {
            columns,
            fitted: false,
        }
    }
}

impl Fit<DataFrame> for DropColumns {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        let present: HashSet<&str> = x
            .get_column_names()
            .iter()
            .map(|name| name.as_str())
            .collect();
        for column in &self.columns {
            if !present.contains(column.as_str()) {
                return Err(Error::InvalidInput(format!(
                    "DropColumns.fit: column '{column}' is not present in the input DataFrame."
                )));
            }
        }
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for DropColumns {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        ensure_fitted(self.fitted, "DropColumns")?;
        let keep: Vec<&str> = x
            .get_column_names()
            .iter()
            .filter(|name| {
                !self
                    .columns
                    .iter()
                    .any(|column| column.as_str() == name.as_str())
            })
            .map(|name| name.as_str())
            .collect();
        x.select(keep).map_err(|error| {
            Error::Computation(format!(
                "DropColumns.transform: failed to select columns: {error}"
            ))
        })
    }
}

impl FeatureNamesOut for DropColumns {
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "DropColumns")?;
        Ok(input_columns
            .iter()
            .filter(|name| !self.columns.contains(name))
            .cloned()
            .collect())
    }
}

/// Adapter that makes [`TargetEncoder`] (a `FitSupervised` transformer) usable
/// as a sequential [`Pipeline`] step on the whole feature frame.
struct TargetEncoderStep {
    encoder: TargetEncoder,
    columns: Vec<String>,
    /// Training target, held only until `fit` succeeds: the fitted encoder
    /// keeps per-category statistics, so retaining the rows afterwards would
    /// keep the full target column alive for the pipeline's lifetime.
    target: Option<DataFrame>,
    fitted: bool,
}

impl TargetEncoderStep {
    fn new(columns: Vec<String>, target: DataFrame) -> Self {
        Self {
            encoder: TargetEncoder::new(),
            columns,
            target: Some(target),
            fitted: false,
        }
    }
}

impl Fit<DataFrame> for TargetEncoderStep {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Check the consumed-target guard before touching any state, so a
        // rejected re-fit leaves the fitted encoder usable.
        let target = self.target.take().ok_or_else(|| {
            Error::InvalidInput(
                "TargetEncoderStep.fit: the training target was already consumed by a \
                 previous fit; build a new step to fit again."
                    .to_string(),
            )
        })?;
        self.fitted = false;
        let result = select_columns(&x, &self.columns, "TargetEncoderStep.fit")
            .and_then(|subset| self.encoder.fit(subset, target.clone()));
        match result {
            Ok(()) => {
                self.fitted = true;
                Ok(())
            }
            Err(error) => {
                // Keep the target so a failed fit can be retried.
                self.target = Some(target);
                Err(error)
            }
        }
    }
}

impl Transform<DataFrame> for TargetEncoderStep {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        ensure_fitted(self.fitted, "TargetEncoderStep")?;
        let subset = select_columns(&x, &self.columns, "TargetEncoderStep.transform")?;
        let encoded = self.encoder.transform(subset)?;
        let mut columns: Vec<Column> = encoded.columns().to_vec();
        // The encoder skips a column with no row where both it and the target
        // are present, and passes it through as String (#644). It holds no
        // target information, so every category gets the prior, as an unseen
        // category does.
        let fitted = self.encoder.fitted_columns();
        if let Some(prior) = self.encoder.global_mean() {
            let skipped = columns
                .iter_mut()
                .filter(|column| !fitted.iter().any(|name| name == column.name()));
            for column in skipped {
                let values: Float64Chunked = column
                    .str()
                    .map_err(|e| Error::Computation(e.to_string()))?
                    .iter()
                    .map(|value| value.map(|_| prior))
                    .collect();
                *column = values.with_name(column.name().clone()).into_column();
            }
        }
        let mut out = x;
        for column in &columns {
            let name = column.name().to_string();
            out.replace(name.as_str(), column.clone())
                .map_err(|error| {
                    Error::Computation(format!(
                        "TargetEncoderStep.transform: failed to replace column '{name}': {error}"
                    ))
                })?;
        }
        Ok(out)
    }
}

impl FeatureNamesOut for TargetEncoderStep {
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        identity_names(self.fitted, "TargetEncoderStep", input_columns)
    }
}

/// Rows in the first prefix [`is_constant`] looks at. Each next prefix is
/// [`PREFIX_GROWTH`] times longer.
const FIRST_PREFIX_ROWS: usize = 256;
const PREFIX_GROWTH: usize = 16;

/// A column is constant when it has at most one distinct non-null value.
///
/// Counting unique values sorts or hashes the whole column, so growing prefixes
/// are counted first: once one holds too many values, the column does too.
fn is_constant(column: &Column) -> Result<bool> {
    // `n_unique` counts null as one distinct value.
    let allowed = 1 + usize::from(column.null_count() > 0);
    let within_allowed = |rows: &Column| {
        rows.n_unique()
            .map(|distinct| distinct <= allowed)
            .map_err(|error| {
                Error::Computation(format!(
                    "AutoPipeline.fit: failed to count unique values in column '{}': {error}",
                    column.name()
                ))
            })
    };
    let mut rows = FIRST_PREFIX_ROWS;
    // Shorter prefixes only, so a constant column costs little more than before.
    while rows <= column.len() / PREFIX_GROWTH {
        if !within_allowed(&column.slice(0, rows))? {
            return Ok(false);
        }
        rows *= PREFIX_GROWTH;
    }
    within_allowed(column)
}

fn column_refs(columns: &[String]) -> Vec<&str> {
    columns.iter().map(String::as_str).collect()
}

fn select_columns(df: &DataFrame, columns: &[String], who: &str) -> Result<DataFrame> {
    let refs = column_refs(columns);
    df.select(refs)
        .map_err(|error| Error::Computation(format!("{who}: failed to select columns: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::{NamedFrom, Series};

    fn frame(columns: Vec<Column>) -> DataFrame {
        let height = columns.first().map(|column| column.len()).unwrap_or(0);
        DataFrame::new(height, columns).unwrap()
    }

    fn f64_column(name: &str, values: &[f64]) -> Column {
        Column::from(Series::new(name.into(), values))
    }

    fn str_column(name: &str, values: &[&str]) -> Column {
        Column::from(Series::new(name.into(), values))
    }

    fn i64_column(name: &str, values: &[i64]) -> Column {
        Column::from(Series::new(name.into(), values))
    }

    proptest::proptest! {
        /// Counting prefixes first must agree with counting the whole column,
        /// also when only one row differs. 4,096 rows is the shortest column
        /// with a prefix, which then ends at row 256.
        #[test]
        fn prop_is_constant_matches_n_unique(
            fill in proptest::sample::select(vec![0.0, -0.0, f64::NAN, 1.0]),
            rows in proptest::sample::select(vec![1usize, 4095, 4096, 5000]),
            edits in proptest::collection::vec(
                (
                    proptest::sample::select(vec![0usize, 1, 255, 256, 4094]),
                    proptest::sample::select(vec![
                        None, Some(0.0), Some(-0.0), Some(f64::NAN), Some(-f64::NAN), Some(1.0),
                    ]),
                ),
                0..4,
            ),
        ) {
            let mut values = vec![Some(fill); rows];
            for (row, value) in edits {
                values[row % rows] = value;
            }
            let floats = Series::new("floats".into(), &values);
            let strings = floats.cast(&DataType::String).unwrap();
            for column in [Column::from(floats), Column::from(strings)] {
                let nulls = usize::from(column.null_count() > 0);
                let expected = column.n_unique().unwrap() - nulls <= 1;
                proptest::prop_assert_eq!(is_constant(&column).unwrap(), expected);
            }
        }
    }

    #[test]
    fn all_numeric_with_scaler_matches_manual_pipeline() {
        let x = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0, 4.0]),
            f64_column("b", &[10.0, 20.0, 30.0, 40.0]),
        ]);

        let mut manual = Pipeline::new(vec![(
            "scaler".to_string(),
            Box::new(AutoScaler::new()) as Box<dyn DataFrameTransformer>,
        )])
        .unwrap();
        manual.fit(x.clone()).unwrap();
        let expected = manual.transform(x.clone()).unwrap();

        let mut auto =
            AutoPipeline::new(AutoPipelineConfig::default().scaler(AutoScalerConfig::default()));
        auto.fit(x.clone()).unwrap();
        let actual = auto.transform(x).unwrap();

        assert!(actual.equals_missing(&expected));
        let step_names: Vec<&str> = auto
            .prepared_pipeline()
            .unwrap()
            .steps()
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(
            step_names,
            vec!["validate_schema", "column_transformers"],
            "only the schema guard and column transformer should be needed"
        );
    }

    #[test]
    fn mixed_numeric_and_categorical_uses_one_hot() {
        let x = frame(vec![
            f64_column("height", &[1.0, 2.0, 3.0, 4.0]),
            str_column("city", &["a", "b", "a", "b"]),
        ]);
        let mut auto =
            AutoPipeline::new(AutoPipelineConfig::default().scaler(AutoScalerConfig::default()));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();
        assert!(names.contains(&"height".to_string()));
        assert!(names.contains(&"city_a".to_string()));
        assert!(names.contains(&"city_b".to_string()));
        assert_eq!(out.width(), 3);
    }

    #[test]
    fn low_cardinality_strings_are_one_hot_encoded() {
        let x = frame(vec![str_column("city", &["a", "b", "a", "c"])]);
        // Exactly 3 distinct values vs threshold 3: not below the threshold,
        // so this is high-cardinality and hashed.
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().cat_threshold(3));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();
        assert!(out.get_column_names()[0].starts_with("hashed_"));

        // Exactly 2 distinct values is below the threshold: one-hot.
        let x = frame(vec![str_column("city", &["a", "b", "a", "b"])]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().cat_threshold(3));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();
        let names: Vec<&str> = out
            .get_column_names()
            .iter()
            .map(|name| name.as_str())
            .collect();
        assert_eq!(names, vec!["city_a", "city_b"]);
    }

    /// #614: an input column named like a generated output column makes every
    /// `transform` fail, so `fit` rejects the plan instead of succeeding.
    #[test]
    fn fit_rejects_a_plan_whose_output_names_collide() {
        // One-hot output `color_red` next to an input column `color_red`.
        let one_hot = frame(vec![
            str_column("color", &["red", "blue", "red", "blue"]),
            f64_column("color_red", &[0.5, 1.5, 2.5, 3.5]),
        ]);
        // Hashed output `hashed_0` next to an input column `hashed_0`.
        let hashed = frame(vec![
            str_column("user", &["a", "b", "c", "d"]),
            f64_column("hashed_0", &[0.5, 1.5, 2.5, 3.5]),
        ]);
        let configs = [
            AutoPipelineConfig::default(),
            AutoPipelineConfig::default()
                .cat_threshold(2)
                .hash_buckets(3),
        ];
        for (x, config, name) in [
            (one_hot, configs[0].clone(), "color_red"),
            (hashed, configs[1].clone(), "hashed_0"),
        ] {
            let mut pipeline = AutoPipeline::new(config);
            let err = pipeline.fit(x.clone()).unwrap_err();
            assert!(
                matches!(&err, Error::InvalidInput(m) if m.contains(name)),
                "{name}: {err:?}"
            );
            assert!(matches!(
                pipeline.transform(x).unwrap_err(),
                Error::NotFitted(_)
            ));
        }
    }

    /// #613: the pipeline forwards its budget to the automatic feature hasher.
    #[test]
    fn max_output_cells_budget_is_forwarded_to_the_feature_hasher() {
        // 4 distinct values over cat_threshold(2) are hashed into 3
        // buckets: 4 rows x 3 buckets = 12 cells, checked at fit.
        let x = frame(vec![str_column("user", &["a", "b", "c", "d"])]);
        let config = AutoPipelineConfig::default()
            .cat_threshold(2)
            .hash_buckets(3);
        let err = AutoPipeline::new(config.clone())
            .max_output_cells(11)
            .fit(x.clone())
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert!(
            err.to_string().contains("max_output_cells budget of 11"),
            "{err}"
        );

        let mut exact = AutoPipeline::new(config).max_output_cells(12);
        exact.fit(x.clone()).unwrap();
        assert_eq!(exact.transform(x).unwrap().width(), 3);
    }

    /// #621: a target-encoded column is not checked against a hasher budget,
    /// because the plan builds no hasher for it.
    #[test]
    fn target_encoded_column_ignores_the_hasher_budget() {
        // 4 distinct values over cat_threshold(2) with a binary target are
        // target-encoded: 4 rows x 1 column, though 4 x 3 buckets = 12 > 11.
        let x = frame(vec![
            str_column("user", &["a", "b", "c", "d"]),
            Column::new("y".into(), &[0i64, 1, 0, 1]),
        ]);
        let config = AutoPipelineConfig::default()
            .target("y")
            .cat_threshold(2)
            .hash_buckets(3);
        let mut pipeline = AutoPipeline::new(config.clone()).max_output_cells(11);
        pipeline.fit(x.clone()).unwrap();
        let out = pipeline.transform(x.clone()).unwrap();
        assert_eq!(out.get_column_names(), ["user"]);

        // A bucket count too large to allocate is not checked either.
        let mut huge = AutoPipeline::new(config.hash_buckets(usize::MAX)).max_output_cells(11);
        huge.fit(x.clone()).unwrap();
        assert_eq!(huge.transform(x).unwrap().get_column_names(), ["user"]);
    }

    /// #668: the step drops the training target once fitted, keeping only
    /// the encoder's per-category statistics, and still transforms both
    /// seen and unseen categories.
    #[test]
    fn target_encoder_step_drops_the_target_after_fit() {
        let x = frame(vec![str_column("user", &["a", "b", "a", "b"])]);
        let y = frame(vec![f64_column("y", &[0.0, 1.0, 0.0, 1.0])]);
        let mut step = TargetEncoderStep::new(vec!["user".to_string()], y);
        step.fit(x.clone()).unwrap();
        assert!(
            step.target.is_none(),
            "the fitted step must not retain training target rows"
        );

        let trained = step.transform(x.clone()).unwrap();
        let unseen = step
            .transform(frame(vec![str_column("user", &["a", "unseen"])]))
            .unwrap();
        assert_eq!(trained.get_column_names(), ["user"]);
        assert_eq!(unseen.height(), 2);

        // The target is consumed, so fitting the same step again is an
        // error rather than silently reusing stale rows.
        let err = step
            .fit(frame(vec![str_column("user", &["a", "b"])]))
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");

        // The rejected re-fit must not change any state: the fitted encoder
        // still transforms exactly as before.
        assert!(step.transform(x).unwrap().equals_missing(&trained));
    }

    /// #404: the pipeline forwards its one-hot budget to the automatic encoder,
    /// and the default budget leaves a small output unchanged.
    #[test]
    fn max_output_cells_budget_is_forwarded_to_the_one_hot_encoder() {
        let x = frame(vec![str_column("city", &["a", "b", "c", "a"])]);
        // 4 rows x 3 categories = 12 cells.
        let mut over =
            AutoPipeline::new(AutoPipelineConfig::default().cat_threshold(5)).max_output_cells(11);
        over.fit(x.clone()).unwrap();
        let err = over.transform(x.clone()).unwrap_err();
        // The encoder returns InvalidInput, and the assembled pipeline keeps
        // that variant while adding the step and transformer names.
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("max_output_cells budget of 11"), "{msg}");
        assert!(msg.contains("12 cells"), "{msg}");

        let mut exact =
            AutoPipeline::new(AutoPipelineConfig::default().cat_threshold(5)).max_output_cells(12);
        exact.fit(x.clone()).unwrap();
        assert_eq!(exact.transform(x.clone()).unwrap().width(), 3);

        let mut default = AutoPipeline::new(AutoPipelineConfig::default().cat_threshold(5));
        assert_eq!(
            default.max_output_cells, DEFAULT_MAX_OUTPUT_CELLS,
            "the default budget must not change"
        );
        default.fit(x.clone()).unwrap();
        assert!(
            default
                .transform(x.clone())
                .unwrap()
                .equals_missing(&exact.transform(x).unwrap())
        );
    }

    /// #404: the budget is captured by the assembled encoder, so changing it
    /// after fit must invalidate the fitted plan and require a re-fit.
    #[test]
    fn changing_max_output_cells_after_fit_requires_refit() {
        let x = frame(vec![str_column("city", &["a", "b", "c", "a"])]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().cat_threshold(5));
        auto.fit(x.clone()).unwrap();
        assert_eq!(auto.transform(x.clone()).unwrap().width(), 3);

        let auto = auto.max_output_cells(DEFAULT_MAX_OUTPUT_CELLS);
        assert!(auto.is_fitted());
        let mut auto = auto.max_output_cells(11);
        assert!(matches!(
            auto.transform(x.clone()),
            Err(Error::NotFitted(_))
        ));

        auto.fit(x.clone()).unwrap();
        let err = auto.transform(x).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert!(
            err.to_string().contains("max_output_cells budget of 11"),
            "{err}"
        );
    }

    #[test]
    fn classification_target_encodes_high_cardinality_strings() {
        let x = frame(vec![
            str_column("city", &["a", "b", "c", "d", "e", "f"]),
            Column::from(Series::new("y".into(), &[0_i32, 1, 0, 1, 0, 1])),
        ]);
        let mut auto =
            AutoPipeline::new(AutoPipelineConfig::default().target("y").cat_threshold(3));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();
        assert_eq!(names, vec!["city"]);
        assert_eq!(out.column("city").unwrap().dtype(), &DataType::Float64);
        assert!(
            !names.iter().any(|name| name.starts_with("hashed_")),
            "target encoding replaces feature hashing"
        );
    }

    #[test]
    fn continuous_target_hashes_high_cardinality_strings() {
        let x = frame(vec![
            str_column("city", &["a", "b", "c", "d", "e", "f"]),
            f64_column("y", &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        ]);
        let mut auto = AutoPipeline::new(
            AutoPipelineConfig::default()
                .target("y")
                .cat_threshold(3)
                .hash_buckets(8),
        );
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        assert_eq!(out.width(), 8);
        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();
        assert!(names[0].starts_with("hashed_"));
        assert!(!names.contains(&"y".to_string()));
    }

    #[test]
    fn default_config_is_a_passthrough_for_plain_numeric_data() {
        let x = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0]),
            f64_column("b", &[4.0, 5.0, 6.0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default());
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x.clone()).unwrap();

        assert!(out.equals_missing(&x));
        let step_names: Vec<&str> = auto
            .prepared_pipeline()
            .unwrap()
            .steps()
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(step_names, vec!["validate_schema"]);
        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();
        assert_eq!(names, vec!["a", "b"]);
    }

    #[test]
    fn all_null_columns_are_dropped() {
        let x = frame(vec![
            Column::from(Series::new("empty".into(), &[None::<f64>, None, None])),
            f64_column("a", &[1.0, 2.0, 3.0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default());
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        assert_eq!(out.get_column_names().len(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn all_null_features_error() {
        let x = frame(vec![Column::from(Series::new(
            "empty".into(),
            &[None::<f64>, None, None],
        ))]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default());
        let error = auto.fit(x).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
    }

    #[test]
    fn datetime_features_replace_the_source_column() {
        let dates = Series::new(
            "when".into(),
            &[
                19_723_i32, // 2024-01-01
                19_724, 19_725,
            ],
        )
        .cast(&DataType::Date)
        .unwrap();
        let x = frame(vec![Column::from(dates), f64_column("a", &[1.0, 2.0, 3.0])]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default());
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        let names: Vec<&str> = out
            .get_column_names()
            .iter()
            .map(|name| name.as_str())
            .collect();
        assert_eq!(names, vec!["a", "when_year", "when_month", "when_day"]);
    }

    #[test]
    fn normalize_strings_trims_before_encoding() {
        let x = frame(vec![str_column("city", &["  a ", "b", "a"])]);
        let mut auto = AutoPipeline::new(
            AutoPipelineConfig::default()
                .cat_threshold(3)
                .normalize_strings(true),
        );
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        let names: Vec<&str> = out
            .get_column_names()
            .iter()
            .map(|name| name.as_str())
            .collect();
        assert_eq!(names, vec!["city_a", "city_b"]);
    }

    #[test]
    fn rare_category_grouper_runs_before_encoding() {
        let x = frame(vec![str_column("city", &["a", "a", "b", "c"])]);
        let mut auto = AutoPipeline::new(
            AutoPipelineConfig::default()
                .cat_threshold(10)
                .rare_category_grouper(
                    RareCategoryGrouperConfig::default().threshold(Threshold::MinCount(2)),
                ),
        );
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        let mut names: Vec<&str> = out
            .get_column_names()
            .iter()
            .map(|name| name.as_str())
            .collect();
        names.sort_unstable();
        assert_eq!(names, vec!["city_Other", "city_a"]);
    }

    #[test]
    fn schema_drift_is_rejected() {
        let x = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0]),
            f64_column("b", &[4.0, 5.0, 6.0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default());
        auto.fit(x).unwrap();

        let missing = frame(vec![f64_column("a", &[1.0, 2.0, 3.0])]);
        assert!(matches!(
            auto.transform(missing).unwrap_err(),
            Error::InvalidInput(_)
        ));

        let extra = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0]),
            f64_column("b", &[4.0, 5.0, 6.0]),
            f64_column("c", &[7.0, 8.0, 9.0]),
        ]);
        let error = auto.transform(extra).unwrap_err();
        assert!(
            error.to_string().contains("unexpected column 'c'"),
            "unexpected error: {error}"
        );

        let retyped = frame(vec![
            Column::from(Series::new("a".into(), &[1_i64, 2, 3])),
            f64_column("b", &[4.0, 5.0, 6.0]),
        ]);
        assert!(matches!(
            auto.transform(retyped).unwrap_err(),
            Error::InvalidInput(_)
        ));
    }

    #[test]
    fn reordered_input_is_rejected() {
        let x = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0]),
            f64_column("b", &[4.0, 5.0, 6.0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default());
        auto.fit(x.clone()).unwrap();
        assert_eq!(
            auto.transform(x).unwrap().get_column_names(),
            vec!["a", "b"]
        );

        let reordered = frame(vec![
            f64_column("b", &[4.0, 5.0, 6.0]),
            f64_column("a", &[1.0, 2.0, 3.0]),
        ]);
        let error = auto.transform(reordered).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("Position 0 is 'b' but was 'a' at fit time"),
            "unexpected error: {error}"
        );

        let names = vec!["b".to_string(), "a".to_string()];
        let error = auto.feature_names_out(&names).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
        assert!(
            error.to_string().contains("column order differs"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn reordered_input_with_a_target_is_rejected() {
        let x = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0, 4.0]),
            Column::from(Series::new("y".into(), &[0_i32, 1, 0, 1])),
            f64_column("b", &[4.0, 5.0, 6.0, 7.0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().target("y"));
        auto.fit(x).unwrap();

        // The target may sit anywhere, or be absent: only feature order counts.
        let moved_target = frame(vec![
            Column::from(Series::new("y".into(), &[0_i32, 1, 0, 1])),
            f64_column("a", &[1.0, 2.0, 3.0, 4.0]),
            f64_column("b", &[4.0, 5.0, 6.0, 7.0]),
        ]);
        assert_eq!(
            auto.transform(moved_target).unwrap().get_column_names(),
            vec!["a", "b"]
        );
        let names = vec!["a".to_string(), "b".to_string()];
        assert_eq!(auto.feature_names_out(&names).unwrap(), names);
        let with_target = vec!["y".to_string(), "a".to_string(), "b".to_string()];
        assert_eq!(auto.feature_names_out(&with_target).unwrap(), names);

        let reordered = frame(vec![
            f64_column("b", &[4.0, 5.0, 6.0, 7.0]),
            Column::from(Series::new("y".into(), &[0_i32, 1, 0, 1])),
            f64_column("a", &[1.0, 2.0, 3.0, 4.0]),
        ]);
        assert!(matches!(
            auto.transform(reordered).unwrap_err(),
            Error::InvalidInput(_)
        ));
        let reordered_names = vec!["b".to_string(), "y".to_string(), "a".to_string()];
        assert!(matches!(
            auto.feature_names_out(&reordered_names).unwrap_err(),
            Error::InvalidInput(_)
        ));
    }

    #[test]
    fn feature_names_out_rejects_what_transform_rejects() {
        let x = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0]),
            f64_column("b", &[4.0, 5.0, 6.0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default());
        auto.fit(x).unwrap();

        let extra = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let error = auto.feature_names_out(&extra).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
        assert!(
            error.to_string().contains("unexpected column 'c'"),
            "unexpected error: {error}"
        );

        let missing = vec!["a".to_string()];
        let error = auto.feature_names_out(&missing).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
        assert!(
            error.to_string().contains("'b' is missing"),
            "unexpected error: {error}"
        );

        let duplicate = vec!["a".to_string(), "a".to_string(), "b".to_string()];
        let error = auto.feature_names_out(&duplicate).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
        assert!(
            error.to_string().contains("duplicate column 'a'"),
            "unexpected error: {error}"
        );

        assert!(auto.feature_names_out(&[]).is_err());
        let valid = vec!["a".to_string(), "b".to_string()];
        assert_eq!(auto.feature_names_out(&valid).unwrap(), valid);
    }

    #[test]
    fn not_fitted_errors() {
        let auto = AutoPipeline::new(AutoPipelineConfig::default());
        let x = frame(vec![f64_column("a", &[1.0, 2.0, 3.0])]);
        let names: Vec<String> = vec!["a".to_string()];

        assert!(matches!(
            auto.transform(x).unwrap_err(),
            Error::NotFitted(_)
        ));
        assert!(matches!(auto.prepared_pipeline(), Err(Error::NotFitted(_))));
        assert!(matches!(
            auto.feature_names_out(&names).unwrap_err(),
            Error::NotFitted(_)
        ));
    }

    #[test]
    fn empty_frames_are_rejected() {
        let empty = DataFrame::new(0, Vec::<Column>::new()).unwrap();
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default());
        assert!(matches!(
            auto.fit(empty).unwrap_err(),
            Error::InvalidInput(_)
        ));
        assert!(matches!(
            AutoPipeline::from_inferred_schema(&DataFrame::new(3, Vec::<Column>::new()).unwrap()),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn from_inferred_schema_enables_scaler_and_imputer() {
        let x = frame(vec![Column::from(Series::new(
            "a".into(),
            &[Some(1.0_f64), None, Some(3.0)],
        ))]);
        let auto = AutoPipeline::from_inferred_schema(&x).unwrap();
        assert!(auto.config().scaler.is_some());
        assert!(auto.config().imputer.is_some());

        let strings = frame(vec![str_column("city", &["a", "b"])]);
        let auto = AutoPipeline::from_inferred_schema(&strings).unwrap();
        assert!(auto.config().scaler.is_none());
        assert!(auto.config().imputer.is_none());
    }

    #[test]
    fn from_inferred_schema_imputes_nan_only_missing() {
        let x = frame(vec![f64_column("x", &[1.0, f64::NAN, 3.0])]);
        let mut auto = AutoPipeline::from_inferred_schema(&x).unwrap();
        assert!(auto.config().imputer.is_some());

        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();
        let values = out.column("x").unwrap().f64().unwrap().clone();
        assert_eq!(values.null_count(), 0);
        assert!(!values.iter().flatten().any(f64::is_nan));
    }

    #[test]
    fn forced_scaler_strategy_is_kept() {
        let x = frame(vec![f64_column("a", &[1.0, 2.0, 3.0, 4.0])]);
        let mut auto = AutoPipeline::new(
            AutoPipelineConfig::default()
                .scaler(AutoScalerConfig::default().strategy(ScalingStrategy::MinMax)),
        );
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();
        let column = out.column("a").unwrap();
        let series = column.f64().unwrap();
        let values: Vec<Option<f64>> = (0..series.len()).map(|index| series.get(index)).collect();
        // Min-max scales the four distinct values to 0, 1/3, 2/3, 1.
        assert!((values[0].unwrap() - 0.0).abs() < 1e-9);
        assert!((values[3].unwrap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn feature_names_out_matches_transform_output() {
        let x = frame(vec![
            f64_column("height", &[1.0, 2.0, 3.0, 4.0]),
            str_column("city", &["a", "b", "a", "b"]),
        ]);
        let mut auto =
            AutoPipeline::new(AutoPipelineConfig::default().scaler(AutoScalerConfig::default()));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x.clone()).unwrap();

        let input: Vec<String> = x
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();
        let expected: Vec<String> = auto.feature_names_out(&input).unwrap();
        let actual: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();
        assert_eq!(expected, actual);
    }

    #[test]
    fn imputer_fills_missing_numeric_values() {
        let x = frame(vec![Column::from(Series::new(
            "a".into(),
            &[Some(1.0_f64), None, Some(3.0), Some(5.0)],
        ))]);
        let mut auto =
            AutoPipeline::new(AutoPipelineConfig::default().imputer(AutoImputerConfig::default()));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        assert_eq!(out.column("a").unwrap().null_count(), 0);
        // The heuristic uses the mean for an approximately symmetric column:
        // (1 + 3 + 5) / 3 = 3.
        let filled = out.column("a").unwrap().f64().unwrap().get(1).unwrap();
        assert!((filled - 3.0).abs() < 1e-9, "filled value was {filled}");
    }

    #[test]
    fn empty_string_target_is_rejected() {
        let config = AutoPipelineConfig {
            target: Some("  ".to_string()),
            ..AutoPipelineConfig::default()
        };
        let mut auto = AutoPipeline::new(config);
        let x = frame(vec![f64_column("a", &[1.0, 2.0])]);
        assert!(matches!(auto.fit(x).unwrap_err(), Error::InvalidInput(_)));
    }

    #[test]
    fn missing_target_is_rejected() {
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().target("y"));
        let x = frame(vec![f64_column("a", &[1.0, 2.0])]);
        let error = auto.fit(x).unwrap_err();
        assert!(
            error.to_string().contains("target column 'y'"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn zero_hash_buckets_is_rejected() {
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().hash_buckets(0));
        let x = frame(vec![f64_column("a", &[1.0, 2.0])]);
        assert!(matches!(auto.fit(x).unwrap_err(), Error::InvalidInput(_)));
    }

    #[test]
    fn all_constant_features_error() {
        let x = frame(vec![
            f64_column("a", &[1.0, 1.0, 1.0]),
            f64_column("b", &[2.0, 2.0, 2.0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default());
        assert!(matches!(auto.fit(x).unwrap_err(), Error::InvalidInput(_)));
    }

    #[test]
    fn constant_columns_survive_when_removal_is_disabled() {
        let x = frame(vec![
            f64_column("a", &[1.0, 1.0, 1.0]),
            f64_column("b", &[1.0, 2.0, 3.0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().remove_constant(false));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();
        assert_eq!(out.width(), 2);
    }

    #[test]
    fn duplicate_columns_are_removed_when_enabled() {
        let x = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0]),
            f64_column("a_copy", &[1.0, 2.0, 3.0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().remove_duplicates(true));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();
        assert_eq!(out.get_column_names(), vec!["a"]);
    }

    #[test]
    fn refit_replaces_the_previous_plan() {
        let first = frame(vec![f64_column("a", &[1.0, 2.0, 3.0])]);
        let mut auto =
            AutoPipeline::new(AutoPipelineConfig::default().scaler(AutoScalerConfig::default()));
        auto.fit(first).unwrap();
        let step_names: Vec<&str> = auto
            .prepared_pipeline()
            .unwrap()
            .steps()
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(step_names, vec!["validate_schema", "column_transformers"]);

        let second = frame(vec![f64_column("b", &[4.0, 5.0, 6.0])]);
        auto.fit(second.clone()).unwrap();
        let out = auto.transform(second).unwrap();
        assert_eq!(out.get_column_names(), vec!["b"]);
    }

    #[test]
    fn integer_columns_are_not_sent_to_float_only_steps() {
        let x = frame(vec![i64_column("counts", &[1, 2, 3])]);
        let mut auto =
            AutoPipeline::new(AutoPipelineConfig::default().scaler(AutoScalerConfig::default()));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x.clone()).unwrap();

        assert!(out.equals_missing(&x));
        assert_eq!(out.column("counts").unwrap().dtype(), &DataType::Int64);
    }

    #[test]
    fn mixed_integer_and_float_columns_keep_integer_precision() {
        let x = frame(vec![
            i64_column("counts", &[1, 2, 3]),
            f64_column("height", &[10.0, 20.0, 30.0]),
        ]);
        let mut auto =
            AutoPipeline::new(AutoPipelineConfig::default().scaler(AutoScalerConfig::default()));
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        let counts = out.column("counts").unwrap();
        assert_eq!(counts.dtype(), &DataType::Int64);
        assert_eq!(counts.i64().unwrap().get(0), Some(1));
        assert_eq!(out.column("height").unwrap().dtype(), &DataType::Float64);
    }

    #[test]
    fn unseen_categories_are_ignored_by_default() {
        let train = frame(vec![str_column("city", &["a", "b", "a", "b"])]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().cat_threshold(5));
        auto.fit(train).unwrap();

        let new = frame(vec![str_column("city", &["a", "c"])]);
        let out = auto.transform(new).unwrap();
        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();

        assert_eq!(names, vec!["city_a", "city_b"]);
        assert_eq!(
            out.column("city_a").unwrap().f64().unwrap().get(1),
            Some(0.0)
        );
    }

    #[test]
    fn strict_unknown_policy_rejects_new_categories() {
        let train = frame(vec![str_column("city", &["a", "b", "a", "b"])]);
        let mut auto = AutoPipeline::new(
            AutoPipelineConfig::default()
                .cat_threshold(5)
                .handle_unknown(HandleUnknown::Error),
        );
        auto.fit(train).unwrap();

        let new = frame(vec![str_column("city", &["a", "c"])]);
        assert!(auto.transform(new).is_err());
    }

    #[test]
    fn grouper_absorbs_unseen_categories_even_without_a_rare_value_at_fit() {
        let train = frame(vec![str_column("city", &["a", "b", "a", "b"])]);
        let mut auto = AutoPipeline::new(
            AutoPipelineConfig::default()
                .cat_threshold(5)
                .rare_category_grouper(
                    RareCategoryGrouperConfig::default().threshold(Threshold::MinCount(1)),
                ),
        );
        auto.fit(train).unwrap();

        let new = frame(vec![str_column("city", &["c", "a"])]);
        let out = auto.transform(new).unwrap();

        // `Other` was never seen at fit, so the unseen category encodes to an
        // all-zeros row instead of failing.
        assert_eq!(out.width(), 2);
        assert_eq!(
            out.column("city_a").unwrap().f64().unwrap().get(1),
            Some(1.0)
        );
    }

    #[test]
    fn target_encoded_column_without_a_target_row_gets_the_prior() {
        // `bad` is never present on a row with a target (#644).
        let x = frame(vec![
            str_column("good", &["a", "b", "c", "d"]),
            Column::from(Series::new(
                "bad".into(),
                &[None, None, Some("p"), Some("q")],
            )),
            Column::from(Series::new("y".into(), &[Some(0i32), Some(1), None, None])),
        ]);
        let mut auto =
            AutoPipeline::new(AutoPipelineConfig::default().target("y").cat_threshold(2));
        auto.fit(x.clone()).unwrap();

        let out = auto.transform(x).unwrap();

        for name in ["good", "bad"] {
            assert_eq!(
                out.column(name).unwrap().dtype(),
                &DataType::Float64,
                "{name}"
            );
        }
        let bad: Vec<Option<f64>> = out.column("bad").unwrap().f64().unwrap().iter().collect();
        // 0.5 is the mean of the two usable targets; null stays null.
        assert_eq!(bad, [None, None, Some(0.5), Some(0.5)]);
    }

    #[test]
    fn single_class_integer_targets_are_hashed_instead_of_target_encoded() {
        let x = frame(vec![
            str_column("city", &["a", "b", "c", "d"]),
            Column::from(Series::new(
                "y".into(),
                &[Some(1i32), Some(1), None, Some(1)],
            )),
        ]);
        let mut auto = AutoPipeline::new(
            AutoPipelineConfig::default()
                .target("y")
                .cat_threshold(2)
                .hash_buckets(4),
        );
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        assert_eq!(out.width(), 4);
        assert!(out.column("hashed_0").is_ok());
    }

    #[test]
    fn multiclass_integer_targets_are_hashed_instead_of_target_encoded() {
        let x = frame(vec![
            str_column("city", &["a", "b", "c", "d", "e", "f"]),
            Column::from(Series::new("y".into(), &[0i32, 1, 2, 0, 1, 2])),
        ]);
        let mut auto = AutoPipeline::new(
            AutoPipelineConfig::default()
                .target("y")
                .cat_threshold(3)
                .hash_buckets(4),
        );
        auto.fit(x.clone()).unwrap();
        let out = auto.transform(x).unwrap();

        assert_eq!(out.width(), 4);
        assert!(out.get_column_names()[0].as_str().starts_with("hashed_"));
    }

    /// #818: transforming or querying `feature_names_out` through
    /// `prepared_pipeline()` must strip the configured target column and match
    /// `AutoPipeline` across labeled, reordered-target, and unlabeled inputs.
    #[test]
    fn prepared_pipeline_strips_target_and_matches_auto_pipeline() {
        // Minimal reproduction from #818 (no encoding/scaling steps).
        let train = frame(vec![i64_column("id", &[1, 2]), i64_column("y", &[0, 1])]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::new().target("y"));
        auto.fit(train.clone()).unwrap();

        let prepared = auto.prepared_pipeline().unwrap();
        let safe = auto.transform(train.clone()).unwrap();
        let via_prepared = prepared.transform(train.clone()).unwrap();
        assert_eq!(safe.get_column_names(), vec!["id"]);
        assert!(via_prepared.equals_missing(&safe));

        let via_auto_batch = auto.transform_batch(train.clone()).unwrap();
        assert!(via_auto_batch.equals_missing(&safe));
        let via_prepared_batch = prepared.transform_batch(train).unwrap();
        assert!(via_prepared_batch.equals_missing(&safe));

        // Target column with a different dtype at transform time is still stripped.
        let retyped_target = frame(vec![
            i64_column("id", &[1, 2]),
            str_column("y", &["zero", "one"]),
        ]);
        assert!(
            prepared
                .transform(retyped_target.clone())
                .unwrap()
                .equals_missing(&auto.transform(retyped_target).unwrap())
        );

        let moved_target = frame(vec![i64_column("y", &[1, 0]), i64_column("id", &[1, 2])]);
        assert!(
            prepared
                .transform(moved_target.clone())
                .unwrap()
                .equals_missing(&auto.transform(moved_target).unwrap())
        );

        let unlabeled = frame(vec![i64_column("id", &[1, 2])]);
        assert!(
            prepared
                .transform(unlabeled.clone())
                .unwrap()
                .equals_missing(&auto.transform(unlabeled).unwrap())
        );

        for names in [
            vec!["id".to_string(), "y".to_string()],
            vec!["y".to_string(), "id".to_string()],
            vec!["id".to_string()],
        ] {
            let expected = auto.feature_names_out(&names).unwrap();
            let actual = prepared.feature_names_out(&names).unwrap();
            assert_eq!(expected, vec!["id".to_string()]);
            assert_eq!(actual, expected);
        }

        // Richer plan with numeric scaling and one-hot encoding.
        let rich = frame(vec![
            f64_column("height", &[1.0, 2.0, 3.0, 4.0]),
            str_column("city", &["a", "b", "a", "b"]),
            i64_column("y", &[0, 1, 0, 1]),
        ]);
        let mut rich_auto = AutoPipeline::new(
            AutoPipelineConfig::default()
                .target("y")
                .scaler(AutoScalerConfig::default()),
        );
        rich_auto.fit(rich.clone()).unwrap();
        let rich_prepared = rich_auto.prepared_pipeline().unwrap();

        let expected = rich_auto.transform(rich.clone()).unwrap();
        let actual = rich_prepared.transform(rich).unwrap();
        assert!(actual.equals_missing(&expected));
        assert!(
            !actual
                .get_column_names()
                .iter()
                .any(|name| name.as_str() == "y")
        );

        let rich_names = vec!["height".to_string(), "city".to_string(), "y".to_string()];
        assert_eq!(
            rich_prepared.feature_names_out(&rich_names).unwrap(),
            rich_auto.feature_names_out(&rich_names).unwrap()
        );

        // Target-encoded high-cardinality string: prepared_pipeline() must
        // produce identical output whether labels are original, flipped, or omitted.
        let te_train = frame(vec![
            str_column("city", &["a", "b", "c", "d", "e", "f"]),
            Column::from(Series::new("y".into(), &[0_i32, 1, 0, 1, 0, 1])),
        ]);
        let mut te_auto =
            AutoPipeline::new(AutoPipelineConfig::default().target("y").cat_threshold(3));
        te_auto.fit(te_train.clone()).unwrap();
        let te_prepared = te_auto.prepared_pipeline().unwrap();

        let te_expected = te_auto.transform(te_train.clone()).unwrap();
        assert_eq!(te_expected.get_column_names(), vec!["city"]);
        assert!(
            te_prepared
                .transform(te_train)
                .unwrap()
                .equals_missing(&te_expected)
        );
        let te_flipped = frame(vec![
            str_column("city", &["a", "b", "c", "d", "e", "f"]),
            Column::from(Series::new("y".into(), &[1_i32, 0, 1, 0, 1, 0])),
        ]);
        assert!(
            te_prepared
                .transform(te_flipped)
                .unwrap()
                .equals_missing(&te_expected)
        );
        let te_unlabeled = frame(vec![str_column("city", &["a", "b", "c", "d", "e", "f"])]);
        assert!(
            te_prepared
                .transform(te_unlabeled)
                .unwrap()
                .equals_missing(&te_expected)
        );

        // Target named like a generated one-hot column is stripped before
        // encoding, so the output contains the generated indicator, not raw labels.
        let colliding_target = frame(vec![
            str_column("city", &["a", "b", "a", "b"]),
            i64_column("city_a", &[10, 20, 30, 40]),
        ]);
        let mut colliding_auto = AutoPipeline::new(AutoPipelineConfig::default().target("city_a"));
        colliding_auto.fit(colliding_target.clone()).unwrap();
        let colliding_out = colliding_auto
            .prepared_pipeline()
            .unwrap()
            .transform(colliding_target)
            .unwrap();
        assert_eq!(
            colliding_out.column("city_a").unwrap().dtype(),
            &DataType::Float64
        );
        assert_eq!(
            colliding_out
                .column("city_a")
                .unwrap()
                .f64()
                .unwrap()
                .get(0),
            Some(1.0)
        );
    }

    /// #818: `prepared_pipeline()` must enforce the same frozen feature schema
    /// (missing, extra, retyped, reordered, empty, and duplicate columns) as
    /// `AutoPipeline`.
    #[test]
    fn prepared_pipeline_enforces_fitted_schema_and_rejects_drift() {
        let train = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0]),
            f64_column("b", &[4.0, 5.0, 6.0]),
            i64_column("y", &[0, 1, 0]),
        ]);
        let mut auto = AutoPipeline::new(AutoPipelineConfig::default().target("y"));
        auto.fit(train.clone()).unwrap();
        let prepared = auto.prepared_pipeline().unwrap();

        // Missing feature column.
        let missing = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0]),
            i64_column("y", &[0, 1, 0]),
        ]);
        assert!(matches!(
            prepared.transform(missing).unwrap_err(),
            Error::InvalidInput(_)
        ));

        // Target-only frame (all feature columns missing).
        let target_only = frame(vec![i64_column("y", &[0, 1, 0])]);
        assert!(matches!(
            prepared.transform(target_only).unwrap_err(),
            Error::InvalidInput(_)
        ));

        // Unexpected extra column.
        let extra = frame(vec![
            f64_column("a", &[1.0, 2.0, 3.0]),
            f64_column("b", &[4.0, 5.0, 6.0]),
            f64_column("c", &[7.0, 8.0, 9.0]),
        ]);
        let err = prepared.transform(extra).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("unexpected column 'c'"), "{err}");

        // Retyped column.
        let retyped = frame(vec![
            i64_column("a", &[1, 2, 3]),
            f64_column("b", &[4.0, 5.0, 6.0]),
        ]);
        assert!(matches!(
            prepared.transform(retyped).unwrap_err(),
            Error::InvalidInput(_)
        ));

        // Reordered features.
        let reordered = frame(vec![
            f64_column("b", &[4.0, 5.0, 6.0]),
            i64_column("y", &[0, 1, 0]),
            f64_column("a", &[1.0, 2.0, 3.0]),
        ]);
        let err = prepared.transform(reordered.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("column order differs"), "{err}");
        assert!(matches!(
            prepared.transform_batch(reordered).unwrap_err(),
            Error::InvalidInput(_)
        ));

        // Zero-row frame.
        assert!(matches!(
            prepared.transform(train.head(Some(0))).unwrap_err(),
            Error::InvalidInput(_)
        ));

        // Schema and duplicate checks in `feature_names_out`.
        for bad_names in [
            vec!["a".to_string()],
            vec!["y".to_string()],
            vec!["a".to_string(), "b".to_string(), "c".to_string()],
            vec!["b".to_string(), "a".to_string()],
            vec!["b".to_string(), "y".to_string(), "a".to_string()],
            vec!["a".to_string(), "a".to_string(), "b".to_string()],
            vec![
                "y".to_string(),
                "y".to_string(),
                "a".to_string(),
                "b".to_string(),
            ],
            vec![],
        ] {
            assert!(
                matches!(
                    prepared.feature_names_out(&bad_names).unwrap_err(),
                    Error::InvalidInput(_)
                ),
                "expected InvalidInput for {bad_names:?}"
            );
            assert!(
                matches!(
                    auto.feature_names_out(&bad_names).unwrap_err(),
                    Error::InvalidInput(_)
                ),
                "expected AutoPipeline InvalidInput for {bad_names:?}"
            );
        }
    }
}
