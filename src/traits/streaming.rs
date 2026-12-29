//! Fitting and transforming data that arrives in batches.
//!
//! [`FitPartial`] fits a transformer one batch at a time, so a dataset larger
//! than memory can be fitted by reading it in chunks.
//! [`TransformStreaming`] transforms a stream of batches lazily, one batch at
//! a time, for every transformer.
//!
//! # Fitting in batches
//!
//! Call [`partial_fit`](FitPartial::partial_fit) once per batch, then
//! [`finalize_fit`](FitPartial::finalize_fit) to derive the parameters.
//! [`fit_batches`](FitPartial::fit_batches) does both for an iterator.
//!
//! - The first batch with rows fixes the tracked columns, as `fit` would.
//!   Every later batch must hold the same `Float64` columns, or
//!   `partial_fit` rejects it before updating anything.
//! - A batch with no rows is skipped.
//! - The transformer is not fitted between `partial_fit` and `finalize_fit`.
//! - The running statistics survive `finalize_fit`: more `partial_fit` calls
//!   continue from the batches already seen, and the next `finalize_fit`
//!   covers all of them. Call [`reset_partial_fit`](FitPartial::reset_partial_fit)
//!   (or `fit`) to start over.
//! - A failed `finalize_fit` keeps the running statistics, so more batches
//!   can still be added.
//!
//! The parameters match `fit` on the concatenated batches: exactly for
//! minima and maxima, and up to floating-point rounding for means and
//! variances. Each implementation documents where it can differ from `fit`.
//!
//! A supervised transformer is fitted on `(features, target)` batches:
//! `FitPartial<(DataFrame, DataFrame)>`, as `TargetEncoder` and
//! `LeaveOneOutEncoder` are. Their first batch with rows fixes the `String`
//! columns, where the scalers' fixes the `Float64` columns.
//!
//! # Approximate quantiles
//!
//! With the `quantiles` cargo feature the transformers that need quantiles
//! also implement [`FitPartial`], from a t-digest per column: `RobustScaler`,
//! `Winsorizer`, `QuantileTransformer`, and `OutlierClipper` and
//! `KBinsDiscretizer` with the `IQR` rule and the quantile strategy. Their
//! parameters are approximate: the error is smallest near the tails, and
//! typically within about one percent of the rank in the middle of the
//! distribution, and it depends on the order of the batches. The parts that
//! need no quantile stay exact or exact up to rounding without the feature:
//! `KBinsDiscretizer` with the uniform strategy, and `OutlierClipper` with the
//! z-score rule. `OutlierClipper` with the `MAD` rule and `KBinsDiscretizer`
//! with the k-means strategy cannot be fitted in batches and return
//! [`Error::InvalidInput`](super::Error::InvalidInput). The documentation of
//! each `FitPartial` implementation lists how its result can differ from `fit`.
//!
//! To fit a chain of transformers on batches, use
//! [`StreamingPipeline`](crate::pipeline::StreamingPipeline), which reads the
//! data once per step.
//!
//! # Example
//!
//! ```rust
//! use featrs::prelude::*;
//! use polars::prelude::*;
//!
//! let batches = vec![df!("x" => [1.0, 2.0])?, df!("x" => [3.0, 4.0])?];
//!
//! let mut scaler = StandardScaler::new();
//! scaler.fit_batches(batches.clone())?;
//!
//! let scaled = scaler
//!     .transform_batches(batches)
//!     .collect::<featrs::traits::Result<Vec<DataFrame>>>()?;
//! let first = scaled[0].column("x")?.f64()?.get(0).unwrap();
//! assert!((first + 1.3416).abs() < 1e-4);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use super::{Result, Transform};
use polars::prelude::DataFrame;

/// Fit a transformer one batch at a time.
///
/// See the [module documentation](self) for the batch sequence and how the
/// result relates to `fit`.
pub trait FitPartial<X> {
    /// Update the running statistics with one batch.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](super::Error::InvalidInput) if the batch does
    /// not match the columns fixed by the first batch, or the first batch has
    /// no column the transformer can fit. A rejected batch changes nothing.
    fn partial_fit(&mut self, x: X) -> Result<()>;

    /// Derive the fitted parameters from every batch seen so far.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](super::Error::InvalidInput) if no batch with
    /// rows was seen, and otherwise the errors `fit` returns for the
    /// concatenated batches, such as a constant column. One exception: the
    /// running mean does not overflow, so for values near `f64::MAX`
    /// `finalize_fit` can succeed, or report a later check, where `fit`
    /// reports that the mean overflowed.
    fn finalize_fit(&mut self) -> Result<()>;

    /// Drop the running statistics and the fitted parameters, so the next
    /// `partial_fit` starts a new fit.
    fn reset_partial_fit(&mut self);

    /// Fit on every batch of `batches`, starting from scratch.
    ///
    /// Equivalent to [`reset_partial_fit`](Self::reset_partial_fit), one
    /// [`partial_fit`](Self::partial_fit) per batch, then
    /// [`finalize_fit`](Self::finalize_fit).
    ///
    /// A batch that `partial_fit` rejects drops the statistics of the batches
    /// before it, so a later `finalize_fit` cannot fit on part of the data.
    fn fit_batches<I>(&mut self, batches: I) -> Result<()>
    where
        I: IntoIterator<Item = X>,
        Self: Sized,
    {
        self.reset_partial_fit();
        for batch in batches {
            if let Err(error) = self.partial_fit(batch) {
                self.reset_partial_fit();
                return Err(error);
            }
        }
        self.finalize_fit()
    }
}

/// Transform a stream of batches lazily, one batch at a time.
///
/// Implemented for every [`Transform`] from `DataFrame` to `DataFrame`,
/// pipelines included. Each batch is transformed only when the returned
/// iterator reaches it, so at most one batch and its output are held at a
/// time. Concatenating the outputs equals transforming the concatenated
/// input for every row-wise transformer.
pub trait TransformStreaming {
    /// Transform each batch of `batches` as the iterator is advanced.
    fn transform_batches<I>(&self, batches: I) -> impl Iterator<Item = Result<DataFrame>>
    where
        I: IntoIterator<Item = DataFrame>;
}

impl<T> TransformStreaming for T
where
    T: Transform<DataFrame, Output = DataFrame> + ?Sized,
{
    fn transform_batches<I>(&self, batches: I) -> impl Iterator<Item = Result<DataFrame>>
    where
        I: IntoIterator<Item = DataFrame>,
    {
        batches
            .into_iter()
            .map(move |batch| self.transform_batch(batch))
    }
}
