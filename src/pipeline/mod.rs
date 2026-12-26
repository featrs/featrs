//! Pipeline composition utilities.
//!
//! Analogous to `sklearn.pipeline` and `sklearn.compose`.
//! - [`Pipeline`] chains multiple transformers sequentially.
//! - [`ColumnTransformer`] applies different transformers to different column subsets.
//! - [`FeatureUnion`] applies every transformer to the full input and concatenates outputs.
//! - [`ConditionalPipeline`] routes columns to transformers through predicates.
//! - [`CachedPipeline`] wraps a [`Pipeline`] and replays cached step outputs for
//!   repeated inputs.
//! - [`StreamingPipeline`] is a `Pipeline` of [`FitPartial`](crate::traits::FitPartial)
//!   steps that is fitted on batches, one pass over the data per step, for data
//!   larger than memory.
//! - [`DataFrameTransformer`] is a trait alias for type erasure.
//!
//! # Inversion
//!
//! [`InverseTransform`](crate::traits::InverseTransform) is implemented by the
//! leaf transformers that store enough state to reconstruct their input:
//! [`StandardScaler`](crate::preprocessing::scaler::StandardScaler),
//! [`MinMaxScaler`](crate::preprocessing::scaler::MinMaxScaler),
//! [`RobustScaler`](crate::preprocessing::scaler::RobustScaler),
//! [`MaxAbsScaler`](crate::preprocessing::max_abs_scaler::MaxAbsScaler),
//! [`LogTransformer`](crate::preprocessing::log_transformer::LogTransformer),
//! [`PowerTransformer`](crate::preprocessing::power_transformer::PowerTransformer)
//! and
//! [`QuantileTransformer`](crate::preprocessing::quantile_transformer::QuantileTransformer).
//!
//! The composition types on this page do **not** implement it. [`Pipeline`],
//! [`ColumnTransformer`], [`FeatureUnion`], [`ConditionalPipeline`] and
//! [`CachedPipeline`] hold their steps as `Box<dyn DataFrameTransformer>`
//! ([`DataFrameTransformer`]). That trait object is `Fit<DataFrame> +
//! Transform<DataFrame> + FeatureNamesOut` plus `Send + Sync`;
//! [`InverseTransform`](crate::traits::InverseTransform) is not one of its
//! bounds, so a composition has no way to call `inverse_transform` on a step.
//! None of them implements [`HasInverse`](crate::traits::HasInverse) either. A
//! `Pipeline` whose steps are all invertible is therefore not invertible
//! itself. Adding an inverse bound to the stored steps would change the public
//! construction API, so composition-level inverses are excluded for now (#84)
//! and the exclusion is also recorded in `CHANGELOG.md` under the
//! `InverseTransform` entry. There is no `inverse_transform` to call here:
//!
//! ```rust,compile_fail,E0599
//! use featrs::pipeline::Pipeline;
//! use featrs::preprocessing::scaler::{MinMaxScaler, StandardScaler};
//! use featrs::traits::inverse::InverseTransform;
//! use featrs::traits::{Fit, Transform};
//! use polars::prelude::{Column, DataFrame, NamedFrom, Series};
//!
//! let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 4.0, 8.0]));
//! let df = DataFrame::new(4, vec![col]).unwrap();
//!
//! let mut pipeline = Pipeline::new(vec![
//!     ("standard".into(), Box::new(StandardScaler::new())),
//!     ("minmax".into(), Box::new(MinMaxScaler::new())),
//! ])
//! .unwrap();
//! pipeline.fit(df.clone()).unwrap();
//! let composed = pipeline.transform(df).unwrap();
//!
//! // error[E0599]: no method named `inverse_transform` found for struct `Pipeline`
//! let _ = pipeline.inverse_transform(composed).unwrap();
//! ```
//!
//! To recover the input units, keep the fitted steps outside the composition
//! and apply their inverses in reverse order: the inverse of the step that ran
//! last is applied first. The two scalers a `Pipeline` would hold work the same
//! way when they are driven directly, because the fitted handles stay
//! reachable:
//!
//! ```rust
//! use featrs::preprocessing::scaler::{MinMaxScaler, StandardScaler};
//! use featrs::traits::inverse::InverseTransform;
//! use featrs::traits::{Fit, Transform};
//! use polars::prelude::{Column, DataFrame, NamedFrom, Series};
//!
//! let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 4.0, 8.0]));
//! let df = DataFrame::new(4, vec![col])?;
//!
//! let mut standard = StandardScaler::new();
//! standard.fit(df.clone())?;
//! let scaled = standard.transform(df)?;
//!
//! let mut minmax = MinMaxScaler::new();
//! minmax.fit(scaled.clone())?;
//! let composed = minmax.transform(scaled)?;
//!
//! // Reverse order: min-max ran last, so its inverse runs first.
//! let unscaled = minmax.inverse_transform(composed)?;
//! let restored = standard.inverse_transform(unscaled)?;
//!
//! let vals: Vec<f64> = restored.column("x")?.f64()?.iter().flatten().collect();
//! assert!((vals[0] - 1.0).abs() < 1e-12);
//! assert!((vals[3] - 8.0).abs() < 1e-12);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A wrapper only helps if it owns the concrete transformer values and applies
//! the inverses itself; a wrapper around a [`Pipeline`] has nothing to forward
//! the call to, for the same type-erasure reason.

pub mod cached_pipeline;
pub mod column_transformer;
pub mod conditional_pipeline;
pub mod feature_union;
#[cfg(feature = "lazy")]
pub mod lazy_pipeline;
pub mod streaming_pipeline;

pub use cached_pipeline::CachedPipeline;
pub use column_transformer::ColumnTransformer;
pub use conditional_pipeline::ConditionalPipeline;
pub use feature_union::FeatureUnion;
#[cfg(feature = "lazy")]
pub use lazy_pipeline::{LazyPipeline, LazyTransformer};
pub use streaming_pipeline::{StreamingPipeline, StreamingTransformer};

use crate::traits::{Error, FeatureNamesOut, Fit, Result, Transform};
use polars::prelude::*;

/// Trait alias for [`Box<dyn ...>`](Box) type erasure in [`Pipeline`],
/// [`ColumnTransformer`] and [`FeatureUnion`].
///
/// Automatically implemented for any type that satisfies
/// [`Fit<DataFrame, Output = ()>`](crate::traits::Fit),
/// [`Transform<DataFrame, Output = DataFrame>`](crate::traits::Transform),
/// [`FeatureNamesOut`], [`Send`], and [`Sync`].
/// [`FeatureNamesOut`] is a supertrait, so every pipeline step can also report
/// its output schema before transforming data.
pub trait DataFrameTransformer:
    Fit<DataFrame, Output = ()>
    + Transform<DataFrame, Output = DataFrame>
    + FeatureNamesOut
    + Send
    + Sync
{
}
impl<T> DataFrameTransformer for T where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FeatureNamesOut
        + Send
        + Sync
{
}

/// Sequential pipeline of data transformations.
///
/// Each step is `(name, transformer)`. Calling `fit(X)` fits all steps
/// sequentially (passing each step's output into the next). Calling
/// `transform(X)` passes data through every step.
///
/// # Inversion
///
/// `Pipeline` does not implement
/// [`InverseTransform`](crate::traits::InverseTransform), even when every step
/// does. Steps are stored as
/// [`Box<dyn DataFrameTransformer>`](DataFrameTransformer), whose bounds do not
/// include the inverse trait, so the pipeline cannot forward
/// `inverse_transform` to them. See the
/// [module docs](crate::pipeline#inversion) for applying the per-step inverses
/// in reverse order by hand.
///
/// # Validation
///
/// Both `fit` and `transform` reject a `DataFrame` with 0 rows
/// ([`Error::InvalidInput`]) — the same policy [`ColumnTransformer`] applies.
/// `fit` rejects an empty step list in [`Pipeline::new`]. There is no
/// column-count requirement: a step that needs columns of its own reports that
/// itself. Because the row check runs in `transform` too, a step that drops
/// every row makes a nested `Pipeline` downstream of it fail rather than pass an
/// empty frame along; no transformer in this crate drops rows.
///
/// # Example
///
/// ```rust
/// use featrs::pipeline::Pipeline;
/// use featrs::preprocessing::scaler::StandardScaler;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut pipeline = Pipeline::new(vec![
///     ("scale".into(), Box::new(StandardScaler::new())),
/// ])?;
/// pipeline.fit(df.clone())?;
/// let result = pipeline.transform(df)?;
/// assert_eq!(result.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Pipeline {
    steps: Vec<(String, Box<dyn DataFrameTransformer>)>,
    fitted: bool,
}

impl Pipeline {
    /// Create a new pipeline with the given steps.
    ///
    /// Each step is a `(name, transformer)` pair. The name is used for
    /// inspection and debugging.
    ///
    /// Returns [`Error::InvalidInput`] if `steps` is empty.
    pub fn new(steps: Vec<(String, Box<dyn DataFrameTransformer>)>) -> Result<Self> {
        if steps.is_empty() {
            return Err(Error::InvalidInput(
                "Pipeline::new: at least one step is required. \
                 Provide a non-empty Vec of (name, transformer) pairs."
                    .into(),
            ));
        }
        Ok(Self {
            steps,
            fitted: false,
        })
    }

    /// Returns a reference to the pipeline steps.
    pub fn steps(&self) -> &[(String, Box<dyn DataFrameTransformer>)] {
        &self.steps
    }

    /// Whether every step finished fitting, as recorded by [`Fit::fit`].
    ///
    /// A [`CachedPipeline`] mirrors this flag, so a failure in the final
    /// transform of its single-pass `fit_transform` leaves the wrapper fitted,
    /// exactly as `fit` followed by `transform` would.
    pub(crate) fn is_fitted(&self) -> bool {
        self.fitted
    }

    /// Fit every step on `x` and return the transformed output in one pass.
    ///
    /// Produces the same result and errors as `fit(x.clone())` followed by
    /// `transform(x)`, but runs each step's `transform` once instead of
    /// transforming every intermediate step a second time. This inherent
    /// method takes precedence over [`FitTransform::fit_transform`] for
    /// method calls on a `Pipeline`; generic code bound on
    /// [`FitTransform`] still uses the trait's default.
    ///
    /// [`FitTransform::fit_transform`]: crate::traits::FitTransform::fit_transform
    /// [`FitTransform`]: crate::traits::FitTransform
    pub fn fit_transform(&mut self, x: DataFrame) -> Result<DataFrame> {
        self.fit_steps(x, true)
    }

    /// Fit the steps in order, threading each step's output into the next.
    ///
    /// When `transform_last` is false the last step is only fitted and the
    /// returned frame is its input; otherwise it is the pipeline output. The
    /// pipeline counts as fitted before the last transform runs, so a failure
    /// there leaves it fitted, as `fit` followed by `transform` would.
    fn fit_steps(&mut self, x: DataFrame, transform_last: bool) -> Result<DataFrame> {
        self.fit_steps_with("Pipeline", "Pipeline", x, transform_last, &mut |_| {})
    }

    /// [`Pipeline::fit_steps`] with the two knobs a caller outside this module
    /// needs. It is the only copy of the step loop: [`Fit::fit`],
    /// [`Pipeline::fit_transform`] and
    /// [`CachedPipeline::fit_transform`](crate::pipeline::CachedPipeline::fit_transform)
    /// all run through it.
    ///
    /// `fit_label` names the type in `fit` and intermediate-transform errors,
    /// `transform_label` the type in the final transform's. They differ for
    /// `CachedPipeline`, which fits through the wrapped `Pipeline` but
    /// transforms through its own step walk, so `fit` followed by `transform`
    /// already names those two types in the errors it reports.
    ///
    /// `on_step_output` observes every frame the loop produces, in step order:
    /// each intermediate transform's output, then the final transform's when
    /// `transform_last` is true. It runs before the frame is threaded into the
    /// next step, so a caller that stores the frame stores the frame the next
    /// step receives. [`Fit::fit`] passes a no-op.
    pub(crate) fn fit_steps_with(
        &mut self,
        fit_label: &str,
        transform_label: &str,
        x: DataFrame,
        transform_last: bool,
        on_step_output: &mut impl FnMut(&DataFrame),
    ) -> Result<DataFrame> {
        self.fitted = false;
        ensure_non_empty_rows_for(fit_label, "fit", &x)?;
        let mut x_curr = x;
        let last = self.steps.len() - 1;
        for (i, (name, transformer)) in self.steps.iter_mut().enumerate() {
            transformer
                .fit(x_curr.clone())
                .map_err(|e| wrap_step_error_for(fit_label, e, i, name, "fit"))?;
            if i != last {
                let in_rows = x_curr.height();
                let out = transformer.transform(x_curr).map_err(|e| {
                    wrap_step_error_for(fit_label, e, i, name, "intermediate transform")
                })?;
                ensure_step_output_for(
                    fit_label,
                    in_rows,
                    &out,
                    i,
                    name,
                    "intermediate transform",
                )?;
                on_step_output(&out);
                x_curr = out;
            }
        }
        self.fitted = true;
        if transform_last {
            let (name, transformer) = &self.steps[last];
            let in_rows = x_curr.height();
            let out = transformer
                .transform(x_curr)
                .map_err(|e| wrap_step_error_for(transform_label, e, last, name, "transform"))?;
            ensure_step_output_for(transform_label, in_rows, &out, last, name, "transform")?;
            on_step_output(&out);
            x_curr = out;
        }
        Ok(x_curr)
    }
}

/// Shared empty-frame policy for the composition layer: `Pipeline`,
/// `ColumnTransformer`, `ConditionalPipeline`, `CachedPipeline`, and
/// [`FeatureUnion`] reject a frame with 0 rows in both `fit` and `transform`. `fit` checks the row count before the column count,
/// because `DataFrame::empty()` is 0x0. `fit` additionally rejects a 0-column
/// frame where it can produce no output.
pub(crate) fn ensure_non_empty_rows(x: &DataFrame, who: &str) -> Result<()> {
    if x.height() == 0 {
        return Err(Error::InvalidInput(format!(
            "{who} received a DataFrame with 0 rows."
        )));
    }
    Ok(())
}

/// [`ensure_non_empty_rows`] with the pipeline type and phase named separately,
/// mirroring [`ensure_step_output_for`]. The label is formatted only when the
/// frame is rejected, so the accepted path allocates nothing.
pub(crate) fn ensure_non_empty_rows_for(owner: &str, phase: &str, x: &DataFrame) -> Result<()> {
    if x.height() != 0 {
        return Ok(());
    }
    ensure_non_empty_rows(x, &format!("{owner}.{phase}"))
}

/// Reject a step output that changed the row count or came back with no
/// columns. `in_rows` is the step's input height, captured before the input
/// was moved into the step.
pub(crate) fn ensure_step_output(
    in_rows: usize,
    out: &DataFrame,
    i: usize,
    name: &str,
    phase: &str,
) -> Result<()> {
    ensure_step_output_for("Pipeline", in_rows, out, i, name, phase)
}

/// [`ensure_step_output`] with the pipeline type named in the error message.
pub(crate) fn ensure_step_output_for(
    owner: &str,
    in_rows: usize,
    out: &DataFrame,
    i: usize,
    name: &str,
    phase: &str,
) -> Result<()> {
    if out.height() != in_rows {
        return Err(Error::InvalidInput(format!(
            "{owner}: step {i} ('{name}') failed during {phase}: returned {} rows but the input has {in_rows} rows.",
            out.height(),
        )));
    }
    if out.width() == 0 {
        return Err(Error::InvalidInput(format!(
            "{owner}: step {i} ('{name}') failed during {phase}: returned a DataFrame with 0 columns.",
        )));
    }
    Ok(())
}

/// Thread input names through every step, rejecting a step that returns
/// no columns. Shared by [`Pipeline`] and `LazyPipeline` (with the `lazy`
/// feature) so both report the same error, named for their own type.
pub(crate) fn feature_names_out_steps<'a>(
    owner: &str,
    steps: impl IntoIterator<Item = (&'a str, &'a dyn FeatureNamesOut)>,
    input_columns: &[String],
) -> Result<Vec<String>> {
    let mut names = input_columns.to_vec();
    for (i, (name, transformer)) in steps.into_iter().enumerate() {
        names = transformer
            .feature_names_out(&names)
            .map_err(|e| wrap_step_error_for(owner, e, i, name, "feature_names_out"))?;
        if names.is_empty() {
            return Err(Error::InvalidInput(format!(
                "{owner}: step {i} ('{name}') failed during feature_names_out: returned 0 columns."
            )));
        }
    }
    Ok(names)
}

fn wrap_step_error(e: Error, i: usize, name: &str, phase: &str) -> Error {
    wrap_step_error_for("Pipeline", e, i, name, phase)
}

/// [`wrap_step_error`] with the pipeline type named in the message.
pub(crate) fn wrap_step_error_for(
    owner: &str,
    e: Error,
    i: usize,
    name: &str,
    phase: &str,
) -> Error {
    let msg = format!("{owner}: step {i} ('{name}') failed during {phase}: {e}");
    match e {
        Error::NotFitted(_) => Error::NotFitted(msg),
        Error::InvalidInput(_) => Error::InvalidInput(msg),
        Error::Computation(_) => Error::Computation(msg),
    }
}

/// How a composite runs a child: through [`Transform::transform`] or
/// [`Transform::transform_batch`].
type StepTransform = fn(&dyn DataFrameTransformer, DataFrame) -> Result<DataFrame>;

impl Fit<DataFrame> for Pipeline {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fit_steps(x, false).map(|_| ())
    }
}

impl Pipeline {
    /// Run the steps in order, each through `run`.
    fn transform_with(&self, x: DataFrame, run: StepTransform) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "Pipeline has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        ensure_non_empty_rows(&x, "Pipeline.transform")?;
        let mut x_curr = x;
        for (i, (name, transformer)) in self.steps.iter().enumerate() {
            let in_rows = x_curr.height();
            let out = run(&**transformer, x_curr)
                .map_err(|e| wrap_step_error(e, i, name, "transform"))?;
            ensure_step_output(in_rows, &out, i, name, "transform")?;
            x_curr = out;
        }
        Ok(x_curr)
    }
}

impl Transform<DataFrame> for Pipeline {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        self.transform_with(x, |step, x| step.transform(x))
    }

    fn transform_batch(&self, x: DataFrame) -> Result<DataFrame> {
        self.transform_with(x, |step, x| step.transform_batch(x))
    }
}

impl FeatureNamesOut for Pipeline {
    /// Thread the input names through every step's output plan, in order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "Pipeline has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            ));
        }
        feature_names_out_steps(
            "Pipeline",
            self.steps
                .iter()
                .map(|(name, step)| (name.as_str(), &**step as &dyn FeatureNamesOut)),
            input_columns,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocessing::binarizer::Binarizer;
    use crate::preprocessing::scaler::StandardScaler;
    use crate::traits::FitTransform;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 3.0, 5.0]));
        let b = Column::from(Series::new("b".into(), &[2.0f64, 4.0, 6.0]));
        DataFrame::new(3, vec![a, b]).unwrap()
    }

    #[test]
    fn test_pipeline_single_step() {
        let scaler = StandardScaler::new();
        let mut pipeline = Pipeline::new(vec![("scaler".into(), Box::new(scaler))]).unwrap();
        let df = make_test_df();

        pipeline.fit(df.clone()).unwrap();
        let result = pipeline.transform(df).unwrap();

        assert_eq!(result.width(), 2);
        assert_eq!(result.height(), 3);
    }

    #[test]
    fn test_pipeline_multi_step() {
        let scaler = StandardScaler::new();
        let binarizer = Binarizer::new(0.0);
        let mut pipeline = Pipeline::new(vec![
            ("scaler".into(), Box::new(scaler)),
            ("binarizer".into(), Box::new(binarizer)),
        ])
        .unwrap();
        let df = make_test_df();

        pipeline.fit(df.clone()).unwrap();
        let result = pipeline.transform(df).unwrap();

        assert_eq!(result.width(), 2);
        assert_eq!(result.height(), 3);
    }

    /// Test-only step that returns only the first row, so its output height
    /// differs from its input.
    struct FirstRowOnly;

    impl Fit<DataFrame> for FirstRowOnly {
        type Output = ();

        fn fit(&mut self, _x: DataFrame) -> Result<()> {
            Ok(())
        }
    }

    impl Transform<DataFrame> for FirstRowOnly {
        type Output = DataFrame;

        fn transform(&self, x: DataFrame) -> Result<DataFrame> {
            Ok(x.head(Some(1)))
        }
    }

    impl FeatureNamesOut for FirstRowOnly {
        fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
            Ok(input_columns.to_vec())
        }
    }

    #[test]
    fn test_pipeline_rejects_step_that_drops_rows() {
        // Single step: the last step is not transformed during fit, so fit
        // succeeds and the row-count check is exercised by transform.
        let mut pipeline = Pipeline::new(vec![(
            "first".into(),
            Box::new(FirstRowOnly) as Box<dyn DataFrameTransformer>,
        )])
        .unwrap();
        let df = make_test_df();
        pipeline.fit(df.clone()).unwrap();

        let result = pipeline.transform(df);
        assert!(
            matches!(&result, Err(Error::InvalidInput(msg)) if msg.contains("step 0")),
            "expected InvalidInput naming step 0, got {:?}",
            result.as_ref().map(|out| out.shape()),
        );
    }

    #[test]
    fn test_pipeline_fit_rejects_intermediate_step_that_drops_rows() {
        // An intermediate step is transformed during fit, so fit must reject it.
        let mut pipeline = Pipeline::new(vec![
            (
                "first".into(),
                Box::new(FirstRowOnly) as Box<dyn DataFrameTransformer>,
            ),
            ("binarizer".into(), Box::new(Binarizer::new(2.0))),
        ])
        .unwrap();
        let df = make_test_df();

        let result = pipeline.fit(df);
        assert!(
            matches!(&result, Err(Error::InvalidInput(msg)) if msg.contains("step 0")),
            "expected InvalidInput naming step 0, got {:?}",
            result.as_ref().map(|_| ()),
        );
    }

    #[test]
    fn test_pipeline_fit_transform_rejects_last_step_that_drops_rows() {
        // fit_transform transforms the last step itself, so it must apply the
        // same row-count check as transform and leave the pipeline fitted.
        let mut pipeline = Pipeline::new(vec![(
            "first".into(),
            Box::new(FirstRowOnly) as Box<dyn DataFrameTransformer>,
        )])
        .unwrap();

        let result = pipeline.fit_transform(make_test_df());
        assert!(
            matches!(&result, Err(Error::InvalidInput(msg))
                if msg.contains("step 0 ('first') failed during transform: returned 1 rows")),
            "expected InvalidInput naming step 0, got {:?}",
            result.as_ref().map(|out| out.shape()),
        );
        assert!(pipeline.fitted);
    }

    #[test]
    fn test_pipeline_empty_steps_error() {
        let result = Pipeline::new(vec![]);
        assert!(result.is_err(), "Pipeline::new must reject empty steps");
    }

    #[test]
    fn test_pipeline_not_fitted() {
        let scaler = StandardScaler::new();
        let pipeline = Pipeline::new(vec![("scaler".into(), Box::new(scaler))]).unwrap();
        let df = make_test_df();
        let err = pipeline.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::NotFitted(_)),
            "expected NotFitted, got {err:?}",
        );
    }

    #[test]
    fn test_pipeline_fit_preserves_invalid_input() {
        let scaler = StandardScaler::new();
        let mut pipeline = Pipeline::new(vec![("scaler".into(), Box::new(scaler))]).unwrap();
        let int_col = Column::from(Series::new("x".into(), &[1_i64, 2, 3]));
        let df_no_f64 = DataFrame::new(3, vec![int_col]).unwrap();
        let err = pipeline.fit(df_no_f64).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
    }

    #[test]
    fn test_pipeline_transform_preserves_invalid_input() {
        let scaler = StandardScaler::new();
        let mut pipeline = Pipeline::new(vec![("scaler".into(), Box::new(scaler))]).unwrap();
        let df = make_test_df();
        pipeline.fit(df).unwrap();

        // Transform a dataframe missing column "a", causing an InvalidInput error.
        let col_b = Column::from(Series::new("b".into(), &[2.0f64, 4.0, 6.0]));
        let df_missing_a = DataFrame::new(3, vec![col_b]).unwrap();
        let err = pipeline.transform(df_missing_a).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
    }

    #[test]
    fn test_pipeline_transform_rejects_zero_row_frame() {
        // `fit` rejects a 0-row frame but `transform` happily runs each step on
        // one, so the same degenerate input behaves differently per phase.
        let scaler = StandardScaler::new();
        let mut pipeline = Pipeline::new(vec![("scaler".into(), Box::new(scaler))]).unwrap();
        let df = make_test_df();
        pipeline.fit(df.clone()).unwrap();

        let err = pipeline.transform(df.head(Some(0))).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        assert!(err.to_string().contains("0 rows"), "{err}");
    }

    #[test]
    fn test_pipeline_failed_refit_resets_fitted() {
        let scaler = StandardScaler::new();
        let mut pipeline = Pipeline::new(vec![("scaler".into(), Box::new(scaler))]).unwrap();
        let df = make_test_df();

        // First fit succeeds.
        pipeline.fit(df.clone()).unwrap();
        assert!(pipeline.transform(df.clone()).is_ok());

        // Second fit on invalid data fails — fitted should be reset.
        let int_col = Column::from(Series::new("x".into(), &[1_i64, 2, 3]));
        let df_no_f64 = DataFrame::new(3, vec![int_col]).unwrap();
        assert!(pipeline.fit(df_no_f64).is_err());

        // Transform should now return NotFitted, not silently use old state.
        let err = pipeline.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::NotFitted(_)),
            "expected NotFitted after failed refit, got {err:?}",
        );
    }

    /// Identity step that counts how many times `transform` runs.
    struct CountingStep(Arc<AtomicUsize>);

    impl Fit<DataFrame> for CountingStep {
        type Output = ();
        fn fit(&mut self, _x: DataFrame) -> Result<()> {
            Ok(())
        }
    }

    impl Transform<DataFrame> for CountingStep {
        type Output = DataFrame;
        fn transform(&self, x: DataFrame) -> Result<DataFrame> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(x)
        }
    }

    impl FeatureNamesOut for CountingStep {}

    #[test]
    fn test_pipeline_fit_transform_transforms_each_step_once() {
        let first = Arc::new(AtomicUsize::new(0));
        let second = Arc::new(AtomicUsize::new(0));
        let mut pipeline = Pipeline::new(vec![
            ("first".into(), Box::new(CountingStep(first.clone()))),
            ("second".into(), Box::new(CountingStep(second.clone()))),
        ])
        .unwrap();

        let out = pipeline.fit_transform(make_test_df()).unwrap();

        assert!(out.equals(&make_test_df()));
        assert_eq!(first.load(Ordering::SeqCst), 1, "first step transforms");
        assert_eq!(second.load(Ordering::SeqCst), 1, "second step transforms");
        // The pipeline is fitted afterwards, as with `fit`.
        assert!(pipeline.transform(make_test_df()).is_ok());
    }

    #[test]
    fn test_pipeline_fit_transform_matches_fit_then_transform() {
        let build = || {
            Pipeline::new(vec![
                ("scaler".into(), Box::new(StandardScaler::new())),
                ("binarizer".into(), Box::new(Binarizer::new(0.0))),
            ])
            .unwrap()
        };
        let df = make_test_df();

        let mut two_pass = build();
        two_pass.fit(df.clone()).unwrap();
        let expected = two_pass.transform(df.clone()).unwrap();

        let mut one_pass = build();
        let got = one_pass.fit_transform(df.clone()).unwrap();
        assert!(got.equals_missing(&expected), "{got:?} != {expected:?}");

        // Generic callers still reach the trait's default implementation.
        let mut generic = build();
        let via_trait = FitTransform::fit_transform(&mut generic, df).unwrap();
        assert!(via_trait.equals_missing(&expected));
    }

    #[test]
    fn test_pipeline_fit_transform_errors_match_fit() {
        let mut pipeline =
            Pipeline::new(vec![("scaler".into(), Box::new(StandardScaler::new()))]).unwrap();
        let df = make_test_df();
        pipeline.fit(df.clone()).unwrap();

        // A 0-row frame is rejected before any step runs and resets `fitted`.
        let err = pipeline.fit_transform(df.head(Some(0))).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("Pipeline.fit"), "{err}");
        assert!(matches!(
            pipeline.transform(df).unwrap_err(),
            Error::NotFitted(_)
        ));
    }

    /// Step that fits but whose `transform` always fails.
    struct FailingTransform;

    impl Fit<DataFrame> for FailingTransform {
        type Output = ();
        fn fit(&mut self, _x: DataFrame) -> Result<()> {
            Ok(())
        }
    }

    impl Transform<DataFrame> for FailingTransform {
        type Output = DataFrame;
        fn transform(&self, _x: DataFrame) -> Result<DataFrame> {
            Err(Error::Computation("boom".into()))
        }
    }

    impl FeatureNamesOut for FailingTransform {}

    #[test]
    fn test_pipeline_fit_transform_last_step_failure_matches_fit_then_transform() {
        let mut pipeline = Pipeline::new(vec![
            ("scaler".into(), Box::new(StandardScaler::new())),
            ("fail".into(), Box::new(FailingTransform)),
        ])
        .unwrap();

        let err = pipeline.fit_transform(make_test_df()).unwrap_err();
        assert!(matches!(err, Error::Computation(_)), "{err:?}");
        assert!(
            err.to_string()
                .contains("step 1 ('fail') failed during transform"),
            "{err}"
        );
        // `fit` succeeded before the final transform failed, so the pipeline
        // stays fitted, exactly as with `fit` followed by `transform`.
        assert!(pipeline.fitted);
    }
}
