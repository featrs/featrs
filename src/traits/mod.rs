//! Core traits and error types for the featrs library.
//!
//! The library is built around four traits that mirror the scikit-learn API:
//!
//! - [`Fit`] — learn parameters from unsupervised data (`fit(X)`)
//! - [`FitSupervised`] — learn parameters from data plus a target (`fit(X, y)`)
//! - [`Transform`] — apply a learned transformation (`transform`)
//! - [`FitTransform`] — convenience trait that provides a default
//!   `fit_transform(X)` for any type implementing both [`Fit`] and [`Transform`]
//!
//! Schema validation lives in [`schema`]: transformers that can describe their
//! input implement [`schema::RequiresSchema`], and callers use
//! [`schema::validate_schema`] (or [`schema::check_schema`] for the structured
//! violations) to check a frame against that description up front.
//!
//! Reversibility lives in [`inverse`]: invertible transformers implement
//! [`inverse::InverseTransform`] to map output features back to the input
//! domain, and advertise that capability through [`inverse::HasInverse`].
//!
//! Output schemas live in [`output_names`]: every transformer implements
//! [`output_names::FeatureNamesOut`] to report the column names its
//! `transform` emits without materialising data, which is the output-side
//! counterpart to the input requirements in [`schema`].
//!
//! Batched fitting lives in [`streaming`]: transformers whose statistics can
//! be accumulated implement [`streaming::FitPartial`] (the scalers,
//! `VarianceThreshold`, `SimpleImputer`, `TargetEncoder`,
//! `LeaveOneOutEncoder`, and with the `quantiles` feature `RobustScaler`,
//! `Winsorizer`, `OutlierClipper`, `KBinsDiscretizer` and
//! `QuantileTransformer`), and every transformer gets
//! [`streaming::TransformStreaming`] to transform a stream of batches.
//! [`StreamingPipeline`](crate::pipeline::StreamingPipeline) chains the
//! unsupervised ones (those that fit on a `DataFrame`) and fits them on
//! batches; `TargetEncoder` and `LeaveOneOutEncoder` fit on
//! `(features, target)` batches and are not pipeline steps.
//!
//! Unsupervised transformers (scalers, encoders, imputers, …) implement
//! [`Fit`]; the few supervised ones (e.g. `SelectKBest`) implement
//! [`FitSupervised`] instead. This mirrors scikit-learn's split between
//! `fit(X)` and `fit(X, y)`, so callers no longer pass a dummy target to
//! unsupervised transformers.
//!
//! # Errors
//!
//! All fallible operations return [`Result<T>`], which wraps [`enum@Error`].
//! [`enum@Error`] has three variants:
//! - [`Error::InvalidInput`] — wrong dimensions, types, or empty data
//! - [`Error::NotFitted`] — `transform` called before `fit`
//! - [`Error::Computation`] — numerical issues (zero variance, singular matrices, etc.)

use thiserror::Error;

pub mod inverse;
#[cfg(feature = "lazy")]
pub mod lazy;
pub mod output_names;
pub mod schema;
pub mod streaming;

pub use inverse::{HasInverse, InverseTransform};
#[cfg(feature = "lazy")]
pub use lazy::{FitLazy, TransformLazy};
pub use output_names::FeatureNamesOut;
pub use schema::{
    ColumnRequirement, RequiresSchema, SchemaSpec, SchemaViolation, check_schema, validate_schema,
};
pub use streaming::{FitPartial, TransformStreaming};

/// Errors that can occur during feature engineering operations.
#[derive(Error, Debug)]
pub enum Error {
    /// Input data has invalid shape, type, or is empty.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// `transform` was called before `fit`.
    #[error("not fitted: {0}")]
    NotFitted(String),

    /// Numerical computation failed (e.g. zero variance, singular matrix).
    #[error("computation error: {0}")]
    Computation(String),
}

/// Convenience alias for `std::result::Result<T, Error>`.
pub type Result<T> = std::result::Result<T, Error>;

/// Learn parameters from unsupervised data.
///
/// `X` is the feature data (e.g. `DataFrame`). Implement this trait for
/// transformers that do not need a target (scalers, encoders, imputers, …).
/// Supervised transformers implement [`FitSupervised`] instead.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::scaler::StandardScaler;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut scaler = StandardScaler::new();
/// scaler.fit(df.clone())?;
/// let scaled = scaler.transform(df)?;
/// assert_eq!(scaled.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait Fit<X> {
    /// The type returned by `fit`. Usually `()`.
    type Output;

    /// Fit the transformer to the data.
    ///
    /// After calling `fit`, the transformer stores the learned parameters
    /// internally. Calling `transform` before `fit` returns
    /// [`Error::NotFitted`].
    fn fit(&mut self, x: X) -> Result<Self::Output>;
}

/// Learn parameters from data plus a supervised target.
///
/// `X` is the feature data and `Y` is the target data (both typically
/// `DataFrame`). Implement this trait for transformers that need a target,
/// such as [`SelectKBest`](crate::feature_selection::SelectKBest). Unsupervised
/// transformers implement [`Fit`] instead.
pub trait FitSupervised<X, Y> {
    /// The type returned by `fit`. Usually `()`.
    type Output;

    /// Fit the transformer to the data and target.
    ///
    /// After calling `fit`, the transformer stores the learned parameters
    /// internally. Calling `transform` before `fit` returns
    /// [`Error::NotFitted`].
    fn fit(&mut self, x: X, y: Y) -> Result<Self::Output>;
}

/// Apply a learned transformation to data.
///
/// `X` is the input data (e.g. `DataFrame`). The output type [`Output`](Transform::Output)
/// is typically also `DataFrame`.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::scaler::StandardScaler;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut scaler = StandardScaler::new();
/// scaler.fit(df.clone())?;
/// let scaled = scaler.transform(df)?;
/// assert_eq!(scaled.width(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait Transform<X> {
    /// The type of the transformed output.
    type Output;

    /// Transform the data using the fitted parameters.
    ///
    /// Returns [`Error::NotFitted`] if the transformer has not been fitted yet.
    fn transform(&self, x: X) -> Result<Self::Output>;

    /// Transform one batch of a stream, for
    /// [`TransformStreaming::transform_batches`].
    ///
    /// The default calls [`transform`](Transform::transform). Override it when
    /// `transform` can reuse the output of an earlier call.
    fn transform_batch(&self, x: X) -> Result<Self::Output> {
        self.transform(x)
    }
}

/// Convenience trait for types that implement both [`Fit`] and [`Transform`].
///
/// This trait does not provide type erasure; it only adds the default
/// [`fit_transform`](FitTransform::fit_transform) that calls `fit(X)` and then
/// `transform(X)`. Boxed pipeline steps use
/// [`DataFrameTransformer`](crate::pipeline::DataFrameTransformer), which
/// requires `Fit<DataFrame, Output = ()>`,
/// `Transform<DataFrame, Output = DataFrame>`, [`FeatureNamesOut`], `Send`, and
/// `Sync`.
///
/// Implemented for every type that satisfies both bounds: the blanket impl
/// below is the only implementation of this trait, so a type cannot provide its
/// own. [`fit_transform`](FitTransform::fit_transform) is therefore always the
/// default body below, `fit(X)` followed by `transform(X)`, and it needs
/// `X: Clone` because the same input is handed to both calls.
///
/// # Single-pass implementations
///
/// The blanket impl covers every `T: Fit<X> + Transform<X>`, so a downstream
/// `impl FitTransform<X> for MyType` is a conflicting implementation and does
/// not compile:
///
/// ```rust,compile_fail
/// use featrs::Result;
/// use featrs::traits::{Fit, FitTransform, Transform};
/// use polars::prelude::DataFrame;
///
/// struct MyType;
///
/// impl Fit<DataFrame> for MyType {
///     type Output = ();
///     fn fit(&mut self, _x: DataFrame) -> Result<()> {
///         Ok(())
///     }
/// }
///
/// impl Transform<DataFrame> for MyType {
///     type Output = DataFrame;
///     fn transform(&self, x: DataFrame) -> Result<DataFrame> {
///         Ok(x)
///     }
/// }
///
/// // error[E0119]: conflicting implementations of trait `FitTransform<DataFrame>`
/// // for type `MyType`
/// impl FitTransform<DataFrame> for MyType {
///     fn fit_transform(&mut self, x: DataFrame) -> Result<DataFrame> {
///         self.fit(x.clone())?;
///         self.transform(x)
///     }
/// }
/// ```
///
/// A type that needs a single pass over `x` defines an inherent method with the
/// same name instead. Method-call syntax resolves to the inherent method, so
/// `my_type.fit_transform(x)` skips the clone:
///
/// ```rust
/// use featrs::Result;
/// use featrs::traits::{Fit, FitTransform, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// #[derive(Default)]
/// struct PassThrough {
///     fitted: bool,
///     fits: usize,
/// }
///
/// impl Fit<DataFrame> for PassThrough {
///     type Output = ();
///     fn fit(&mut self, _x: DataFrame) -> Result<()> {
///         self.fitted = true;
///         self.fits += 1;
///         Ok(())
///     }
/// }
///
/// impl Transform<DataFrame> for PassThrough {
///     type Output = DataFrame;
///     fn transform(&self, x: DataFrame) -> Result<DataFrame> {
///         if !self.fitted {
///             return Err(featrs::Error::NotFitted("PassThrough".into()));
///         }
///         Ok(x)
///     }
/// }
///
/// impl PassThrough {
///     // One pass: `x` is never cloned, `fit` is inlined here.
///     fn fit_transform(&mut self, x: DataFrame) -> Result<DataFrame> {
///         self.fitted = true;
///         self.transform(x)
///     }
/// }
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut pass = PassThrough::default();
/// let out = pass.fit_transform(df)?;
/// assert_eq!(out.height(), 3);
/// // 0 means the inherent method ran; the trait default would have called `fit`.
/// assert_eq!(pass.fits, 0);
///
/// // The blanket impl still applies, so generic code keeps working unchanged.
/// fn accepts<T: FitTransform<DataFrame>>() {}
/// accepts::<PassThrough>();
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// This is a workaround, not a specialization: code generic over
/// `T: FitTransform<X>` still calls the trait default, and the inherent method
/// is only reachable through a concrete receiver. Making the override part of
/// the trait would mean dropping the blanket impl and giving each type its own
/// `FitTransform` impl, by hand or through a macro — see issue #384.
pub trait FitTransform<X>: Fit<X> + Transform<X> {
    /// Fit to `x`, then transform `x`, returning the transformed output.
    ///
    /// Clones `x` so it can be both fit on and transformed. This is the only
    /// implementation: the blanket impl below covers every `T: Fit<X> +
    /// Transform<X>`, so a type cannot override it. For a single-pass version,
    /// define an inherent method on the type — see the [trait docs](FitTransform).
    fn fit_transform(&mut self, x: X) -> Result<<Self as Transform<X>>::Output>
    where
        X: Clone,
    {
        self.fit(x.clone())?;
        self.transform(x)
    }
}

impl<T, X> FitTransform<X> for T where T: Fit<X> + Transform<X> {}
