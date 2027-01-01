//! `featrs` — feature engineering for Rust, inspired by scikit-learn.
//!
//! Built on [Polars](https://pola.rs), all transformations operate on
//! `DataFrame` and preserve column names throughout.
//!
//! # Quick start
//!
//! ```rust
//! use featrs::prelude::*;
//! use polars::prelude::{Column, DataFrame, NamedFrom, Series};
//!
//! let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
//! let df = DataFrame::new(3, vec![col])?;
//!
//! let mut scaler = StandardScaler::new();
//! scaler.fit(df.clone())?;
//! let scaled = scaler.transform(df)?;
//! assert_eq!(scaled.height(), 3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Modules
//!
//! | Module | Description |
//! |---|---|
//! | [`automation`] | Data-quality diagnostics (`DataQualityReport`), distribution drift (`DriftDetector`) and schema-driven `AutoPipeline` |
//! | `export` | ONNX export of a fitted `Pipeline` (experimental, `onnx` feature) |
//! | [`prelude`] | Convenient glob-import of the most common types |
//! | [`preprocessing`] | Scaling, encoding, normalization, imputation, binarization, polynomial features, feature hashing, log transformation, auto-type detection |
//! | [`pipeline`] | `Pipeline` (sequential), `ColumnTransformer` (per-column transforms), `FeatureUnion` (parallel transforms), `ConditionalPipeline` (predicate-routed columns) and `CachedPipeline` (cached step outputs) and `StreamingPipeline` (fitted on batches) |
//! | [`feature_selection`] | `VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `MutualInformationSelector`, `CorrelationThreshold` |
//! | [`traits`] | Core `Fit`, `Transform`, `FitTransform` traits and error types |
//! | [`streaming`] | Running statistics over batches (`OnlineStatistics`, `PerColumnOnlineStatistics`); batched fitting is the `FitPartial` trait in [`traits::streaming`] |
//! | [`time_series`] | Lag features, rolling windows, difference, cyclical encoding |
//! | [`util`] | Helpers for finding, validating, and replacing `Float64` columns, plus default limits for feature generation |
//!
//! # Serialization (`serde` feature)
//!
//! With the optional `serde` Cargo feature, every leaf transformer in
//! [`preprocessing`], [`feature_selection`] and [`time_series`] implements
//! `serde::Serialize` and `serde::Deserialize`, together with the public
//! configuration enums it holds. The serialized form carries the parameters
//! and the finalized fitted state, so a fitted transformer can be saved and
//! restored with any serde format and transforms exactly as before.
//!
//! - An in-progress [`FitPartial`] batched fit
//!   is **not** serialized: a restored transformer has no batches pending, so
//!   call `finalize_fit` before saving. Only finalized fitted state is kept.
//! - `StringCleaner` stores its regex patterns and recompiles them on
//!   deserialization.
//! - `SelectKBest` and `SelectPercentile` store their score function by
//!   [`ScoreFunction::serde_name`](feature_selection::select_kbest::ScoreFunction::serde_name).
//!   The built-in `FClassif` and `FRegression` serialize; a custom score
//!   function makes serialization fail with an error.
//! - Non-finite fitted bounds (`OutlierClipper`) and feature scores
//!   (`SelectKBest`, `SelectPercentile`) are serialized as `"inf"`, `"-inf"`,
//!   or `"NaN"` in human-readable formats such as JSON, and as native `f64`
//!   values in binary formats such as MessagePack.
//! - `LeaveOneOutEncoder` stores its training frames through Polars' own
//!   serde support (Arrow IPC), so every dtype round-trips exactly. This is
//!   why the feature also enables `polars/serde`.
//! - `AutoScaler`, `AutoImputer`, `AutoTypeDetector`, the [`pipeline`] types
//!   and the [`automation`] types hold boxed transformers and do not
//!   implement serde.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
// Production code must not `unwrap()`/`expect()` Polars results — route every
// failure through `Error` instead. Tests are exempt.
#![deny(clippy::unwrap_used, clippy::expect_used)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

pub mod automation;
#[cfg(feature = "onnx")]
pub mod export;
pub mod feature_selection;
pub mod pipeline;
pub mod preprocessing;
pub mod streaming;
pub mod time_series;
pub mod traits;
pub mod util;

/// Convenient glob import of the most common types.
///
/// ```rust
/// use featrs::prelude::*;
///
/// let _scaler = StandardScaler::new();
/// ```
pub mod prelude {
    pub use crate::automation::auto_pipeline::{
        AutoImputerConfig, AutoPipeline, AutoPipelineConfig, AutoScalerConfig,
        RareCategoryGrouperConfig,
    };
    pub use crate::automation::data_quality_report::{
        Cardinality, ColumnQualityReport, DataQualityReport, NumericStats, OutlierInfo,
        OverallQuality, Recommendation, StringStats,
    };
    pub use crate::automation::drift_detector::{
        ColumnDriftInfo, DriftConfig, DriftDetector, DriftReport, DriftStatTest, DriftStatus,
    };
    pub use crate::feature_selection::CorrelationThreshold;
    pub use crate::feature_selection::MITask;
    pub use crate::feature_selection::MutualInformationSelector;
    pub use crate::feature_selection::SelectKBest;
    pub use crate::feature_selection::SelectPercentile;
    pub use crate::feature_selection::VarianceThreshold;
    pub use crate::feature_selection::correlation_threshold::CorrelationMethod;
    pub use crate::feature_selection::select_kbest::FClassif;
    pub use crate::feature_selection::select_kbest::FRegression;
    pub use crate::pipeline::CachedPipeline;
    pub use crate::pipeline::ColumnTransformer;
    pub use crate::pipeline::ConditionalPipeline;
    pub use crate::pipeline::DataFrameTransformer;
    pub use crate::pipeline::FeatureUnion;
    #[cfg(feature = "lazy")]
    pub use crate::pipeline::LazyPipeline;
    pub use crate::pipeline::Pipeline;
    pub use crate::pipeline::StreamingPipeline;
    pub use crate::pipeline::StreamingTransformer;
    pub use crate::pipeline::column_transformer::Remainder;
    pub use crate::pipeline::conditional_pipeline::ColumnPredicate;
    pub use crate::preprocessing::auto_imputer::{
        AutoImputer, ImputationStrategy, NullColumnBehavior,
    };
    pub use crate::preprocessing::auto_scaler::{AutoScaler, ScalingStrategy};
    pub use crate::preprocessing::auto_type::{AutoTypeDetector, ColumnType};
    pub use crate::preprocessing::binarizer::Binarizer;
    pub use crate::preprocessing::constant_column_remover::ConstantColumnRemover;
    pub use crate::preprocessing::datetime_features::DatetimeComponent;
    pub use crate::preprocessing::datetime_features::DatetimeFeatures;
    pub use crate::preprocessing::duplicate_column_remover::DuplicateColumnRemover;
    pub use crate::preprocessing::encoder::BinaryEncoder;
    pub use crate::preprocessing::encoder::CountEncoder;
    pub use crate::preprocessing::encoder::FrequencyEncoder;
    pub use crate::preprocessing::encoder::HandleUnknown;
    pub use crate::preprocessing::encoder::LabelEncoder;
    pub use crate::preprocessing::encoder::OneHotEncoder;
    pub use crate::preprocessing::encoder::OrdinalEncoder;
    pub use crate::preprocessing::encoder_loo::LeaveOneOutEncoder;
    pub use crate::preprocessing::encoder_target::TargetEncoder;
    pub use crate::preprocessing::feature_hasher::FeatureHasher;
    pub use crate::preprocessing::holiday_encoder::{HolidayCountry, HolidayEncoder};
    pub use crate::preprocessing::imputer::SimpleImputer;
    pub use crate::preprocessing::imputer::Strategy;
    pub use crate::preprocessing::interaction_features::InteractionFeatures;
    pub use crate::preprocessing::interaction_features::InteractionFeaturesBuilder;
    pub use crate::preprocessing::kbins_discretizer::BinStrategy;
    pub use crate::preprocessing::kbins_discretizer::EncodeMode;
    pub use crate::preprocessing::kbins_discretizer::KBinsDiscretizer;
    pub use crate::preprocessing::log_transformer::LogMethod;
    pub use crate::preprocessing::log_transformer::LogTransformer;
    pub use crate::preprocessing::max_abs_scaler::MaxAbsScaler;
    pub use crate::preprocessing::missing_indicator::MissingIndicator;
    pub use crate::preprocessing::normalizer::Norm;
    pub use crate::preprocessing::normalizer::Normalizer;
    pub use crate::preprocessing::outlier_clipper::ClipMethod;
    pub use crate::preprocessing::outlier_clipper::OutlierClipper;
    pub use crate::preprocessing::polynomial_features::PolynomialFeatures;
    pub use crate::preprocessing::polynomial_features::PolynomialFeaturesBuilder;
    pub use crate::preprocessing::power_transformer::PowerMethod;
    pub use crate::preprocessing::power_transformer::PowerTransformer;
    pub use crate::preprocessing::quantile_transformer::OutputDistribution;
    pub use crate::preprocessing::quantile_transformer::QuantileTransformer;
    pub use crate::preprocessing::rare_category_grouper::RareCategoryGrouper;
    pub use crate::preprocessing::rare_category_grouper::Threshold;
    pub use crate::preprocessing::ratio_features::RatioFeatures;
    pub use crate::preprocessing::scaler::MinMaxScaler;
    pub use crate::preprocessing::scaler::RobustScaler;
    pub use crate::preprocessing::scaler::StandardScaler;
    pub use crate::preprocessing::string_cleaner::{CaseStyle, StringCleaner, StringReplacement};
    pub use crate::preprocessing::text::char_ngram_vectorizer::{
        Analyzer, CharacterNGramVectorizer,
    };
    pub use crate::preprocessing::text::count_vectorizer::{CountVectorizer, Tokenizer};
    pub use crate::preprocessing::text::tfidf_vectorizer::{
        IDFWeighting, NormMethod, TFIDFVectorizer, TfWeighting,
    };
    pub use crate::preprocessing::time_since::{ReferenceTime, TimeSince, TimeUnit};
    pub use crate::preprocessing::winsorizer::Winsorizer;
    pub use crate::streaming::online_stats::{OnlineStatistics, PerColumnOnlineStatistics};
    pub use crate::time_series::cyclical::CyclicalEncoder;
    pub use crate::time_series::diff::Difference;
    pub use crate::time_series::ewma::{
        EWMASmoothing, EWMAStatistic, ExponentiallyWeightedMovingAverage,
    };
    pub use crate::time_series::expanding::{ExpandingAggregator, ExpandingFn};
    pub use crate::time_series::lag::Lagger;
    pub use crate::time_series::rolling::{RollingAggregator, RollingFn};
    pub use crate::traits::inverse::{HasInverse, InverseTransform};
    pub use crate::traits::output_names::FeatureNamesOut;
    pub use crate::traits::schema::{
        ColumnRequirement, RequiresSchema, SchemaSpec, SchemaViolation, check_schema,
        validate_schema,
    };
    pub use crate::traits::streaming::{FitPartial, TransformStreaming};
    pub use crate::traits::{Error, Fit, FitSupervised, FitTransform, Result, Transform};
    #[cfg(feature = "lazy")]
    pub use crate::traits::{FitLazy, TransformLazy};
}

// --- Shallow re-exports at crate root ---
// The canonical list lives in `prelude`; the root re-exports it so that
// `featrs::StandardScaler` and `featrs::prelude::StandardScaler` both work.
// Add new public types to `prelude` only.
pub use crate::prelude::*;

#[cfg(test)]
mod property_test_support;
