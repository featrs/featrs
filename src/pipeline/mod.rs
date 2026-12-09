//! Pipeline composition utilities.
//!
//! Analogous to `sklearn.pipeline` and `sklearn.compose`.
//! - [`Pipeline`] chains multiple transformers sequentially.
//! - [`ColumnTransformer`] applies different transformers to different column subsets.
//! - [`FeatureUnion`] applies every transformer to the full input and concatenates outputs.
//! - [`ConditionalPipeline`] routes columns to transformers through predicates.
//! - [`CachedPipeline`] wraps a [`Pipeline`] and replays cached step outputs for
//!   repeated inputs.
//! - [`DataFrameTransformer`] is a trait alias for type erasure.

pub mod cached_pipeline;
pub mod column_transformer;
pub mod conditional_pipeline;
pub mod feature_union;
#[cfg(feature = "lazy")]
pub mod lazy_pipeline;

pub use cached_pipeline::CachedPipeline;
pub use column_transformer::ColumnTransformer;
pub use conditional_pipeline::ConditionalPipeline;
pub use feature_union::FeatureUnion;
#[cfg(feature = "lazy")]
pub use lazy_pipeline::{LazyPipeline, LazyTransformer};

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

    /// Fit every step and return the transformed frame, walking the chain once.
    ///
    /// A specialized [`FitTransform`](crate::traits::FitTransform) impl is not
    /// possible for `Pipeline`: the blanket impl in [`crate::traits`] covers
    /// every `Fit + Transform` type, so an explicit impl conflicts (E0119).
    /// This inherent method is what `pipeline.fit_transform(x)` resolves to.
    ///
    /// [`Pipeline::fit`] already transforms each non-final step to build the
    /// next step's input, so the trait default would transform those steps a
    /// second time. This path fits every step on the previous step's output and
    /// transforms that output exactly once per step. Values match
    /// `fit(x.clone())` followed by `transform(x)`.
    pub fn fit_transform(&mut self, x: DataFrame) -> Result<DataFrame> {
        self.fitted = false;
        ensure_non_empty_rows(&x, "Pipeline.fit_transform")?;
        let mut x_curr = x;
        for (i, (name, transformer)) in self.steps.iter_mut().enumerate() {
            // `fit` consumes its input; `transform` needs the same frame, so
            // the clone is the fit copy and `x_curr` feeds the transform.
            transformer
                .fit(x_curr.clone())
                .map_err(|e| wrap_step_error(e, i, name, "fit"))?;
            let in_rows = x_curr.height();
            let out = transformer
                .transform(x_curr)
                .map_err(|e| wrap_step_error(e, i, name, "transform"))?;
            ensure_step_output(in_rows, &out, i, name, "transform")?;
            x_curr = out;
        }
        self.fitted = true;
        Ok(x_curr)
    }
}

/// Shared empty-frame policy for the composition layer: `Pipeline`,
/// `ColumnTransformer`, `ConditionalPipeline`, and `CachedPipeline` reject a
/// frame with 0 rows in both `fit` and `transform`; [`FeatureUnion`] rejects
/// one at `fit` only. `fit` checks the row count before the column count,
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

fn wrap_step_error(e: Error, i: usize, name: &str, phase: &str) -> Error {
    let msg = format!(
        "Pipeline: step {} ('{}') failed during {}: {}",
        i, name, phase, e,
    );
    match e {
        Error::NotFitted(_) => Error::NotFitted(msg),
        Error::InvalidInput(_) => Error::InvalidInput(msg),
        Error::Computation(_) => Error::Computation(msg),
    }
}

impl Fit<DataFrame> for Pipeline {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        ensure_non_empty_rows(&x, "Pipeline.fit")?;
        let mut x_curr = x;
        let n = self.steps.len();
        for (i, (name, transformer)) in self.steps.iter_mut().enumerate() {
            let is_last = i == n - 1;
            transformer
                .fit(x_curr.clone())
                .map_err(|e| wrap_step_error(e, i, name, "fit"))?;
            if !is_last {
                let in_rows = x_curr.height();
                let out = transformer
                    .transform(x_curr)
                    .map_err(|e| wrap_step_error(e, i, name, "intermediate transform"))?;
                ensure_step_output(in_rows, &out, i, name, "intermediate transform")?;
                x_curr = out;
            }
        }
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for Pipeline {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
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
            let out = transformer
                .transform(x_curr)
                .map_err(|e| wrap_step_error(e, i, name, "transform"))?;
            ensure_step_output(in_rows, &out, i, name, "transform")?;
            x_curr = out;
        }
        Ok(x_curr)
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
        let mut names = input_columns.to_vec();
        for (i, (name, transformer)) in self.steps.iter().enumerate() {
            names = transformer
                .feature_names_out(&names)
                .map_err(|e| wrap_step_error(e, i, name, "feature_names_out"))?;
        }
        Ok(names)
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
        pipeline.fit(df.clone()).unwrap();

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

    /// Test-only step that counts its `transform` calls and scales column `a`
    /// by `factor`.
    struct CountingStep {
        transforms: Arc<AtomicUsize>,
        factor: f64,
    }

    impl CountingStep {
        fn new(transforms: Arc<AtomicUsize>, factor: f64) -> Self {
            Self { transforms, factor }
        }
    }

    impl Fit<DataFrame> for CountingStep {
        type Output = ();

        fn fit(&mut self, _x: DataFrame) -> Result<()> {
            Ok(())
        }
    }

    impl Transform<DataFrame> for CountingStep {
        type Output = DataFrame;

        fn transform(&self, mut x: DataFrame) -> Result<DataFrame> {
            self.transforms.fetch_add(1, Ordering::SeqCst);
            let scaled = x
                .column("a")
                .map_err(|e| Error::Computation(e.to_string()))?
                .as_materialized_series()
                .f64()
                .map_err(|e| Error::Computation(e.to_string()))?
                * self.factor;
            x.with_column(Series::new("a".into(), scaled).into())
                .map_err(|e| Error::Computation(e.to_string()))?;
            Ok(x)
        }
    }

    impl FeatureNamesOut for CountingStep {
        fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
            Ok(input_columns.to_vec())
        }
    }

    fn counting_pipeline(first: Arc<AtomicUsize>, second: Arc<AtomicUsize>) -> Pipeline {
        Pipeline::new(vec![
            (
                "first".into(),
                Box::new(CountingStep::new(first, 2.0)) as Box<dyn DataFrameTransformer>,
            ),
            (
                "second".into(),
                Box::new(CountingStep::new(second, 3.0)) as Box<dyn DataFrameTransformer>,
            ),
        ])
        .unwrap()
    }

    #[test]
    fn test_pipeline_fit_transform_transforms_each_step_once() {
        let df = make_test_df();
        let first = Arc::new(AtomicUsize::new(0));
        let second = Arc::new(AtomicUsize::new(0));
        let mut pipeline = counting_pipeline(first.clone(), second.clone());

        let got = pipeline.fit_transform(df.clone()).unwrap();

        let counts = (first.load(Ordering::SeqCst), second.load(Ordering::SeqCst));
        assert_eq!(
            counts,
            (1, 1),
            "transform counts during fit_transform (first, second) = {counts:?}, expected (1, 1)",
        );

        // Control: the one-pass path must return exactly what the two-call path
        // returns.
        let mut control =
            counting_pipeline(Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        control.fit(df.clone()).unwrap();
        let expected = control.transform(df.clone()).unwrap();
        assert!(
            got.equals_missing(&expected),
            "fit_transform output differs from fit + transform",
        );

        // The trait default stays available and stays equivalent for generic
        // callers.
        let mut generic =
            counting_pipeline(Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let generic_out =
            <Pipeline as FitTransform<DataFrame>>::fit_transform(&mut generic, df).unwrap();
        assert!(
            generic_out.equals_missing(&expected),
            "FitTransform default output differs from fit + transform",
        );
    }
}
