//! A [`Pipeline`](super::Pipeline) that can be fitted on batches.
//!
//! [`StreamingPipeline`] chains steps that implement
//! [`FitPartial`], so a dataset larger than memory
//! can be fitted through a whole chain of transformers by reading it in
//! chunks. Transforming works like a `Pipeline`, and
//! [`transform_batches`](crate::traits::TransformStreaming::transform_batches)
//! streams the output batch by batch.

use super::{
    DataFrameTransformer, StepTransform, ensure_non_empty_rows, ensure_step_output_for,
    feature_names_out_steps, wrap_step_error_for,
};
use crate::traits::{Error, FeatureNamesOut, FitPartial, Result, Transform};
use polars::prelude::DataFrame;
use std::collections::HashSet;

const OWNER: &str = "StreamingPipeline";

/// A pipeline step that is a [`DataFrameTransformer`] and can also be fitted
/// batch by batch with [`FitPartial<DataFrame>`].
///
/// Automatically implemented for every type that satisfies both. It is a
/// separate trait so that [`DataFrameTransformer`], and with it every existing
/// `Pipeline`, stays unchanged.
pub trait StreamingTransformer: DataFrameTransformer + FitPartial<DataFrame> {}
impl<T> StreamingTransformer for T where T: DataFrameTransformer + FitPartial<DataFrame> {}

/// Sequential pipeline fitted on batches instead of one frame.
///
/// Every step implements [`FitPartial`] (see [`StreamingTransformer`]). Use
/// [`fit_batches`](StreamingPipeline::fit_batches) to fit on a source of
/// batches and `transform` (or
/// [`transform_batches`](crate::traits::TransformStreaming::transform_batches),
/// available for every transformer) afterwards. The fitted parameters match
/// those of an eager [`Pipeline`](super::Pipeline) fitted on the concatenated
/// batches, up to the floating-point rounding documented in
/// [`traits::streaming`](crate::traits::streaming). Steps that estimate
/// quantiles (with the `quantiles` feature) keep their documented
/// approximation error on top of that, so their parameters can differ from an
/// eager fit by more than rounding, even for a single batch.
///
/// Supervised steps (`TargetEncoder`, `LeaveOneOutEncoder`) take
/// `(features, target)` batches, so they implement `FitPartial` for that pair
/// and are not `StreamingTransformer`s.
///
/// # One pass per step
///
/// Step `k` is fitted on the output of the already fitted steps `0..k`, which
/// only exists once those steps are finalized. A single sweep over the data
/// cannot do that, so `fit_batches` reads the source **once per step**: pass
/// `k` pushes every batch through the finalized steps `0..k` with
/// [`transform_batch`](Transform::transform_batch), feeds the result to step
/// `k`'s `partial_fit`, then calls its `finalize_fit`. A pipeline of `n` steps
/// reads the data `n` times, and only one batch (plus the running statistics)
/// is held in memory at a time. The first pass needs no
/// transforming at all, and the last step is never applied to the data.
///
/// The source must therefore yield the same batches every time it is called.
/// A pass that yields a different schema is rejected by the step's normal
/// schema-mismatch error; different rows with the same schema are not
/// detected and produce a pipeline fitted on inconsistent data.
///
/// # Errors and state
///
/// A failed [`fit_batches`] (or [`resume_fit_batches`]) leaves the pipeline
/// unfitted, whether the source, a transform or a step failed, so `transform`
/// returns [`Error::NotFitted`] until a fit finishes every step. Steps that
/// had already finalized before the failure are kept, and the failing step's
/// partial statistics are dropped, so [`resume_fit_batches`] can continue from
/// that step without refitting earlier ones. Calling [`fit_batches`] again
/// discards every step and starts from scratch. Batches with no rows are
/// skipped.
///
/// [`fit_batches`]: StreamingPipeline::fit_batches
/// [`resume_fit_batches`]: StreamingPipeline::resume_fit_batches
///
/// # Validation
///
/// [`StreamingPipeline::new`] rejects an empty step list and duplicate step
/// names. `transform` rejects a frame with 0 rows, like
/// [`Pipeline`](super::Pipeline).
///
/// # Example
///
/// ```rust
/// use featrs::prelude::*;
/// use polars::prelude::*;
///
/// let batches = vec![
///     df!("x" => [1.0, 2.0], "y" => [10.0, 20.0])?,
///     df!("x" => [3.0, 4.0], "y" => [30.0, 40.0])?,
/// ];
///
/// let mut pipeline = StreamingPipeline::new(vec![
///     ("standard".into(), Box::new(StandardScaler::new())),
///     ("minmax".into(), Box::new(MinMaxScaler::new())),
/// ])?;
/// // The closure is called once per step; it may read a file chunk by chunk
/// // and yield an `Err` for an IO failure.
/// pipeline.fit_batches(|| batches.clone().into_iter().map(Ok))?;
///
/// let out = pipeline.transform(df!("x" => [2.5], "y" => [25.0])?)?;
/// assert_eq!(out.height(), 1);
///
/// let streamed = pipeline
///     .transform_batches(batches)
///     .collect::<featrs::traits::Result<Vec<DataFrame>>>()?;
/// assert_eq!(streamed.len(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct StreamingPipeline {
    steps: Vec<(String, Box<dyn StreamingTransformer>)>,
    /// Number of leading steps (`0..fitted_steps`) whose `finalize_fit` has
    /// completed for the current fit. The pipeline is fitted when
    /// `fitted_steps == steps.len()`.
    fitted_steps: usize,
}

impl StreamingPipeline {
    /// Create a pipeline from `(name, transformer)` steps.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if `steps` is empty or two steps share a name.
    pub fn new(steps: Vec<(String, Box<dyn StreamingTransformer>)>) -> Result<Self> {
        if steps.is_empty() {
            return Err(Error::InvalidInput(
                "StreamingPipeline::new: at least one step is required. \
                 Provide a non-empty Vec of (name, transformer) pairs."
                    .into(),
            ));
        }
        let mut seen = HashSet::new();
        for (name, _) in &steps {
            if !seen.insert(name.as_str()) {
                return Err(Error::InvalidInput(format!(
                    "StreamingPipeline::new: duplicate step name '{name}'. \
                     Step names must be unique."
                )));
            }
        }
        Ok(Self {
            steps,
            fitted_steps: 0,
        })
    }

    /// Returns a reference to the pipeline steps.
    pub fn steps(&self) -> &[(String, Box<dyn StreamingTransformer>)] {
        &self.steps
    }

    fn is_fitted(&self) -> bool {
        self.fitted_steps == self.steps.len()
    }

    /// Fit every step on the batches `source` yields, one pass per step.
    ///
    /// `source` is called once per step and must return the same batches each
    /// time; see the [type documentation](StreamingPipeline#one-pass-per-step)
    /// for why. Each item is a `Result` so a source reading a file chunk by
    /// chunk can report an IO or parse error, which `fit_batches` returns
    /// unchanged. Batches with no rows are skipped.
    ///
    /// Any previous fit (including steps finished before an earlier failure)
    /// is discarded first. A failure leaves the pipeline unfitted, drops the
    /// failing step's partial statistics, and keeps earlier finalized steps so
    /// [`resume_fit_batches`](Self::resume_fit_batches) can continue from the
    /// failing step.
    ///
    /// # Errors
    ///
    /// The source's error, or the failing step's [`partial_fit`] /
    /// `finalize_fit` / `transform_batch` error prefixed with the step index and
    /// name. A step whose pass saw no batch with rows (an empty source, for
    /// instance) reports [`Error::InvalidInput`] from `finalize_fit`.
    ///
    /// [`partial_fit`]: FitPartial::partial_fit
    pub fn fit_batches<F, I>(&mut self, source: F) -> Result<()>
    where
        F: FnMut() -> I,
        I: IntoIterator<Item = Result<DataFrame>>,
    {
        self.fitted_steps = 0;
        for (_, step) in &mut self.steps {
            step.reset_partial_fit();
        }
        self.fit_from(source)
    }

    /// Continue fitting from the first step without a finished fit.
    ///
    /// After a failed [`fit_batches`](Self::fit_batches) or
    /// `resume_fit_batches` call, steps that had already finalized are kept
    /// and `source` is called once per remaining step. If no steps have
    /// finished yet, this fits from step 0 like `fit_batches`. If the
    /// pipeline is already fitted, this makes no calls to `source` and returns
    /// `Ok(())`; call [`fit_batches`](Self::fit_batches) to refit from
    /// scratch.
    ///
    /// `source` must yield the same batches that were passed to the earlier
    /// steps; see the [type documentation](StreamingPipeline#one-pass-per-step).
    /// A failure drops the failing step's partial statistics while keeping any
    /// steps finalized before it, so `resume_fit_batches` can be retried again.
    ///
    /// # Errors
    ///
    /// Same as [`fit_batches`](Self::fit_batches).
    ///
    /// # Example
    ///
    /// ```rust
    /// use featrs::prelude::*;
    /// use polars::prelude::*;
    /// use std::cell::Cell;
    ///
    /// let batches = vec![
    ///     df!("x" => [1.0, 2.0])?,
    ///     df!("x" => [3.0, 4.0])?,
    /// ];
    ///
    /// let mut pipeline = StreamingPipeline::new(vec![
    ///     ("standard".into(), Box::new(StandardScaler::new())),
    ///     ("minmax".into(), Box::new(MinMaxScaler::new())),
    /// ])?;
    ///
    /// // Fail partway through the second step's pass.
    /// let pass = Cell::new(0);
    /// let err = pipeline.fit_batches(|| {
    ///     pass.set(pass.get() + 1);
    ///     let fail = pass.get() == 2;
    ///     batches.clone().into_iter().enumerate().map(move |(i, b)| {
    ///         if fail && i == 1 {
    ///             Err(Error::Computation("transient read error".into()))
    ///         } else {
    ///             Ok(b)
    ///         }
    ///     })
    /// });
    /// assert!(err.is_err());
    ///
    /// // Resume from step 1 with only one pass over the source.
    /// let resume_passes = Cell::new(0);
    /// pipeline.resume_fit_batches(|| {
    ///     resume_passes.set(resume_passes.get() + 1);
    ///     batches.clone().into_iter().map(Ok)
    /// })?;
    /// assert_eq!(resume_passes.get(), 1);
    /// assert_eq!(pipeline.transform(df!("x" => [2.5])?)?.height(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn resume_fit_batches<F, I>(&mut self, source: F) -> Result<()>
    where
        F: FnMut() -> I,
        I: IntoIterator<Item = Result<DataFrame>>,
    {
        if self.fitted_steps == 0 {
            return self.fit_batches(source);
        }
        self.fit_from(source)
    }

    fn fit_from<F, I>(&mut self, mut source: F) -> Result<()>
    where
        F: FnMut() -> I,
        I: IntoIterator<Item = Result<DataFrame>>,
    {
        while self.fitted_steps < self.steps.len() {
            self.fit_step(self.fitted_steps, &mut source)?;
            self.fitted_steps += 1;
        }
        Ok(())
    }

    fn fit_step<F, I>(&mut self, k: usize, source: &mut F) -> Result<()>
    where
        F: FnMut() -> I,
        I: IntoIterator<Item = Result<DataFrame>>,
    {
        let (done, rest) = self.steps.split_at_mut(k);
        let (name, step) = &mut rest[0];
        step.reset_partial_fit();
        let result = (|| {
            for batch in source() {
                let mut x = batch?;
                if x.height() == 0 {
                    continue;
                }
                for (i, (done_name, done_step)) in done.iter().enumerate() {
                    let in_rows = x.height();
                    x = done_step
                        .transform_batch(x)
                        .map_err(|e| wrap_step_error_for(OWNER, e, i, done_name, "transform"))?;
                    ensure_step_output_for(OWNER, in_rows, &x, i, done_name, "transform")?;
                }
                step.partial_fit(x)
                    .map_err(|e| wrap_step_error_for(OWNER, e, k, name, "partial_fit"))?;
            }
            step.finalize_fit()
                .map_err(|e| wrap_step_error_for(OWNER, e, k, name, "finalize_fit"))
        })();
        if result.is_err() {
            step.reset_partial_fit();
        }
        result
    }

    fn transform_with(&self, x: DataFrame, run: StepTransform) -> Result<DataFrame> {
        if !self.is_fitted() {
            return Err(Error::NotFitted(
                "StreamingPipeline has not been fitted. \
                 Call .fit_batches(source) before .transform()."
                    .into(),
            ));
        }
        ensure_non_empty_rows(&x, "StreamingPipeline.transform")?;
        let mut x_curr = x;
        for (i, (name, transformer)) in self.steps.iter().enumerate() {
            let in_rows = x_curr.height();
            let out = run(&**transformer, x_curr)
                .map_err(|e| wrap_step_error_for(OWNER, e, i, name, "transform"))?;
            ensure_step_output_for(OWNER, in_rows, &out, i, name, "transform")?;
            x_curr = out;
        }
        Ok(x_curr)
    }
}

impl Transform<DataFrame> for StreamingPipeline {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        self.transform_with(x, |step, x| step.transform(x))
    }

    /// Apply each step's batch transform in order.
    fn transform_batch(&self, x: DataFrame) -> Result<DataFrame> {
        self.transform_with(x, |step, x| step.transform_batch(x))
    }
}

impl FeatureNamesOut for StreamingPipeline {
    /// Thread the input names through every step's output plan, in order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        if !self.is_fitted() {
            return Err(Error::NotFitted(
                "StreamingPipeline has not been fitted. \
                 Call .fit_batches(source) before .feature_names_out()."
                    .into(),
            ));
        }
        feature_names_out_steps(
            OWNER,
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
    use crate::feature_selection::VarianceThreshold;
    use crate::pipeline::{CachedPipeline, Pipeline};
    use crate::preprocessing::binarizer::Binarizer;
    use crate::preprocessing::max_abs_scaler::MaxAbsScaler;
    use crate::preprocessing::scaler::{MinMaxScaler, StandardScaler};
    use crate::traits::{Fit, TransformStreaming};
    use polars::prelude::*;
    use std::cell::Cell;

    /// 40 rows of three varying columns and one near-constant column `c`, which
    /// `VarianceThreshold(1e-3)` drops.
    fn full_frame() -> DataFrame {
        let n = 40usize;
        let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin() * 5.0 + 3.0).collect();
        let b: Vec<f64> = (0..n).map(|i| (i * i) as f64 * 0.1 - 20.0).collect();
        let d: Vec<f64> = (0..n).map(|i| ((i % 7) as f64) - 2.5).collect();
        let c: Vec<f64> = (0..n).map(|i| 1.0 + (i % 2) as f64 * 1e-3).collect();
        df!("a" => a, "b" => b, "c" => c, "d" => d).unwrap()
    }

    fn chunks(df: &DataFrame, size: usize) -> Vec<DataFrame> {
        (0..df.height())
            .step_by(size)
            .map(|off| df.slice(off as i64, size))
            .collect()
    }

    type Steps = Vec<(String, Box<dyn StreamingTransformer>)>;
    type EagerSteps = Vec<(String, Box<dyn DataFrameTransformer>)>;

    /// The same four-step chain built twice: streaming and eager.
    fn chain(order: &[&str]) -> (Steps, EagerSteps) {
        fn streaming(kind: &str) -> Box<dyn StreamingTransformer> {
            match kind {
                "standard" => Box::new(StandardScaler::new()),
                "minmax" => Box::new(MinMaxScaler::new()),
                "maxabs" => Box::new(MaxAbsScaler::new()),
                "variance" => Box::new(VarianceThreshold::new(1e-3)),
                _ => unreachable!(),
            }
        }
        fn eager(kind: &str) -> Box<dyn DataFrameTransformer> {
            match kind {
                "standard" => Box::new(StandardScaler::new()),
                "minmax" => Box::new(MinMaxScaler::new()),
                "maxabs" => Box::new(MaxAbsScaler::new()),
                "variance" => Box::new(VarianceThreshold::new(1e-3)),
                _ => unreachable!(),
            }
        }
        (
            order
                .iter()
                .map(|k| (k.to_string(), streaming(k)))
                .collect(),
            order.iter().map(|k| (k.to_string(), eager(k))).collect(),
        )
    }

    fn assert_frames_close(a: &DataFrame, b: &DataFrame) {
        assert_eq!(a.get_column_names(), b.get_column_names());
        assert_eq!(a.height(), b.height());
        for col in a.columns() {
            let other = b.column(col.name()).unwrap();
            let x = col.f64().unwrap();
            let y = other.f64().unwrap();
            for (u, v) in x.iter().zip(y.iter()) {
                let (u, v) = (u.unwrap(), v.unwrap());
                assert!(
                    (u - v).abs() <= 1e-12 * (1.0 + u.abs()),
                    "column {}: {u} vs {v}",
                    col.name()
                );
            }
        }
    }

    fn ok_source(batches: Vec<DataFrame>) -> impl FnMut() -> Vec<Result<DataFrame>> {
        move || batches.iter().cloned().map(Ok).collect()
    }

    struct CachedBinarizer {
        inner: CachedPipeline,
        sample: Option<DataFrame>,
    }

    impl CachedBinarizer {
        fn new() -> Self {
            let inner =
                Pipeline::new(vec![("binary".into(), Box::new(Binarizer::new(0.0)))]).unwrap();
            Self {
                inner: CachedPipeline::new(inner),
                sample: None,
            }
        }
    }

    impl Fit<DataFrame> for CachedBinarizer {
        type Output = ();

        fn fit(&mut self, x: DataFrame) -> Result<()> {
            self.inner.fit(x)
        }
    }

    impl Transform<DataFrame> for CachedBinarizer {
        type Output = DataFrame;

        fn transform(&self, x: DataFrame) -> Result<DataFrame> {
            self.inner.transform(x)
        }

        fn transform_batch(&self, x: DataFrame) -> Result<DataFrame> {
            self.inner.transform_batch(x)
        }
    }

    impl FeatureNamesOut for CachedBinarizer {
        fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
            self.inner.feature_names_out(input_columns)
        }
    }

    impl FitPartial<DataFrame> for CachedBinarizer {
        fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
            // Binarizer has a fixed threshold. A sample is enough to fit it.
            self.sample = Some(x);
            Ok(())
        }

        fn finalize_fit(&mut self) -> Result<()> {
            let sample = self
                .sample
                .take()
                .ok_or_else(|| Error::InvalidInput("expected a batch to fit".into()))?;
            self.fit(sample)
        }

        fn reset_partial_fit(&mut self) {
            *self = Self::new();
        }
    }

    fn binarizer_batches() -> Vec<DataFrame> {
        vec![df!("x" => [-1.0]).unwrap(), df!("x" => [1.0]).unwrap()]
    }

    fn binarizer_then_standard() -> StreamingPipeline {
        StreamingPipeline::new(vec![
            ("cached".into(), Box::new(CachedBinarizer::new())),
            ("standard".into(), Box::new(StandardScaler::new())),
        ])
        .unwrap()
    }

    fn streamed_x(pipeline: &StreamingPipeline, batches: Vec<DataFrame>) -> Vec<f64> {
        pipeline
            .transform_batches(batches)
            .map(|batch| {
                batch
                    .unwrap()
                    .column("x")
                    .unwrap()
                    .f64()
                    .unwrap()
                    .get(0)
                    .unwrap()
            })
            .collect()
    }

    #[test]
    fn transform_batches_bypasses_child_cache() {
        let mut pipeline =
            StreamingPipeline::new(vec![("cached".into(), Box::new(CachedBinarizer::new()))])
                .unwrap();
        let batches = binarizer_batches();
        pipeline.fit_batches(ok_source(batches.clone())).unwrap();

        // Plain transform keeps using the cache for equally shaped frames.
        let first = pipeline.transform(batches[0].clone()).unwrap();
        assert!(first.equals_missing(&df!("x" => [0.0]).unwrap()));
        let second = pipeline.transform(batches[1].clone()).unwrap();
        assert!(second.equals_missing(&first));

        assert_eq!(streamed_x(&pipeline, batches), [0.0, 1.0]);
    }

    #[test]
    fn fit_batches_bypasses_child_cache_during_replay() {
        let mut pipeline = binarizer_then_standard();
        let batches = binarizer_batches();

        // Replaying the first batch's cached result gives the scaler zero variance.
        pipeline.fit_batches(ok_source(batches.clone())).unwrap();
        assert_eq!(streamed_x(&pipeline, batches), [-1.0, 1.0]);
    }

    #[test]
    fn resume_fit_batches_bypasses_child_cache_during_replay() {
        let mut pipeline = binarizer_then_standard();
        let batches = binarizer_batches();
        let mut passes = 0;
        let err = pipeline
            .fit_batches(|| {
                passes += 1;
                if passes == 1 {
                    batches.iter().cloned().map(Ok).collect()
                } else {
                    vec![
                        Ok(batches[0].clone()),
                        Err(Error::Computation("read failed".into())),
                    ]
                }
            })
            .unwrap_err();
        assert!(matches!(&err, Error::Computation(msg) if msg == "read failed"));
        assert!(matches!(
            pipeline.transform_batch(batches[0].clone()),
            Err(Error::NotFitted(_))
        ));

        // The first step kept its fit, so its cache can be populated before resuming.
        let first = pipeline.steps()[0].1.transform(batches[0].clone()).unwrap();
        assert!(first.equals_missing(&df!("x" => [0.0]).unwrap()));

        let mut resume_passes = 0;
        pipeline
            .resume_fit_batches(|| {
                resume_passes += 1;
                batches.iter().cloned().map(Ok).collect::<Vec<_>>()
            })
            .unwrap();
        assert_eq!(resume_passes, 1);
        assert_eq!(streamed_x(&pipeline, batches), [-1.0, 1.0]);
    }

    #[test]
    fn matches_eager_pipeline_in_several_orders() {
        let full = full_frame();
        let orders: [&[&str]; 4] = [
            &["standard", "minmax", "maxabs", "variance"],
            &["variance", "standard", "maxabs", "minmax"],
            &["minmax", "variance", "standard"],
            &["maxabs", "standard", "variance", "minmax"],
        ];
        for order in orders {
            for size in [1, 7, 16, 40] {
                let (s, e) = chain(order);
                let mut streaming = StreamingPipeline::new(s).unwrap();
                streaming
                    .fit_batches(ok_source(chunks(&full, size)))
                    .unwrap();
                let mut eager = Pipeline::new(e).unwrap();
                eager.fit(full.clone()).unwrap();
                assert_frames_close(
                    &streaming.transform(full.clone()).unwrap(),
                    &eager.transform(full.clone()).unwrap(),
                );
            }
        }
    }

    #[test]
    fn empty_batches_are_skipped() {
        let full = full_frame();
        let mut batches = chunks(&full, 10);
        batches.insert(0, full.head(Some(0)));
        batches.insert(3, full.head(Some(0)));
        batches.push(full.head(Some(0)));
        let (s, e) = chain(&["standard", "variance", "minmax"]);
        let mut streaming = StreamingPipeline::new(s).unwrap();
        streaming.fit_batches(ok_source(batches)).unwrap();
        let mut eager = Pipeline::new(e).unwrap();
        eager.fit(full.clone()).unwrap();
        assert_frames_close(
            &streaming.transform(full.clone()).unwrap(),
            &eager.transform(full).unwrap(),
        );
    }

    #[test]
    fn source_is_called_once_per_step() {
        let full = full_frame();
        let (s, _) = chain(&["standard", "variance", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        let calls = Cell::new(0);
        let batches = chunks(&full, 10);
        pipeline
            .fit_batches(|| {
                calls.set(calls.get() + 1);
                batches.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn empty_source_is_invalid_input() {
        let (s, _) = chain(&["standard"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        let err = pipeline.fit_batches(ok_source(vec![])).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert!(matches!(
            pipeline.transform(full_frame()),
            Err(Error::NotFitted(_))
        ));
    }

    #[test]
    fn failing_source_propagates_and_leaves_unfitted() {
        let full = full_frame();
        let (s, _) = chain(&["standard", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        pipeline.fit_batches(ok_source(chunks(&full, 10))).unwrap();
        assert!(pipeline.transform(full.clone()).is_ok());

        // First pass succeeds, the second pass fails mid-way.
        let pass = Cell::new(0);
        let batches = chunks(&full, 10);
        let err = pipeline
            .fit_batches(|| {
                pass.set(pass.get() + 1);
                let fail = pass.get() == 2;
                batches.clone().into_iter().enumerate().map(move |(i, b)| {
                    if fail && i == 2 {
                        Err(Error::Computation("disk on fire".into()))
                    } else {
                        Ok(b)
                    }
                })
            })
            .unwrap_err();
        assert!(
            matches!(&err, Error::Computation(m) if m == "disk on fire"),
            "{err:?}"
        );
        assert!(matches!(pipeline.transform(full), Err(Error::NotFitted(_))));
    }

    #[test]
    fn failed_refit_resets_fitted() {
        let full = full_frame();
        let (s, _) = chain(&["standard", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        pipeline.fit_batches(ok_source(chunks(&full, 10))).unwrap();
        // A batch with no Float64 column is rejected by the first step.
        let bad = df!("x" => [1_i64, 2, 3]).unwrap();
        assert!(pipeline.fit_batches(ok_source(vec![bad])).is_err());
        assert!(matches!(pipeline.transform(full), Err(Error::NotFitted(_))));
    }

    #[test]
    fn schema_change_on_second_pass_is_rejected() {
        let full = full_frame();
        let (s, _) = chain(&["standard", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        let pass = Cell::new(0);
        let err = pipeline
            .fit_batches(|| {
                pass.set(pass.get() + 1);
                let batch = if pass.get() == 1 {
                    full.clone()
                } else {
                    full.select(["a", "b"]).unwrap()
                };
                std::iter::once(Ok(batch))
            })
            .unwrap_err();
        assert!(matches!(&err, Error::InvalidInput(_)), "{err:?}");
        assert!(
            err.to_string().contains("step 0 ('standard')"),
            "step not named: {err}"
        );
        assert!(matches!(pipeline.transform(full), Err(Error::NotFitted(_))));
    }

    #[test]
    fn transform_before_fit_is_not_fitted() {
        let (s, _) = chain(&["standard"]);
        let pipeline = StreamingPipeline::new(s).unwrap();
        assert!(matches!(
            pipeline.transform(full_frame()),
            Err(Error::NotFitted(_))
        ));
        assert!(matches!(
            pipeline.feature_names_out(&["a".to_string()]),
            Err(Error::NotFitted(_))
        ));
    }

    #[test]
    fn transform_rejects_zero_rows() {
        let full = full_frame();
        let (s, _) = chain(&["standard"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        pipeline.fit_batches(ok_source(vec![full.clone()])).unwrap();
        assert!(matches!(
            pipeline.transform(full.head(Some(0))),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn new_validates_steps() {
        assert!(matches!(
            StreamingPipeline::new(vec![]),
            Err(Error::InvalidInput(_))
        ));
        let dup: Steps = vec![
            ("s".into(), Box::new(StandardScaler::new())),
            ("s".into(), Box::new(MinMaxScaler::new())),
        ];
        let err = StreamingPipeline::new(dup).err().unwrap();
        assert!(err.to_string().contains("duplicate step name 's'"), "{err}");
    }

    #[test]
    fn steps_lists_names_in_order() {
        let (s, _) = chain(&["standard", "minmax"]);
        let pipeline = StreamingPipeline::new(s).unwrap();
        let names: Vec<&str> = pipeline.steps().iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["standard", "minmax"]);
    }

    #[test]
    fn feature_names_out_follows_dropped_columns() {
        let full = full_frame();
        let (s, _) = chain(&["variance", "standard"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        pipeline.fit_batches(ok_source(chunks(&full, 9))).unwrap();
        let input: Vec<String> = full
            .get_column_names()
            .iter()
            .map(|n| n.to_string())
            .collect();
        let names = pipeline.feature_names_out(&input).unwrap();
        let out = pipeline.transform(full).unwrap();
        let actual: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|n| n.to_string())
            .collect();
        assert_eq!(names, actual);
        assert_eq!(names, ["a", "b", "d"]);
    }

    #[test]
    fn transform_batches_concatenation_equals_transform() {
        let full = full_frame();
        let (s, _) = chain(&["standard", "variance", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        pipeline.fit_batches(ok_source(chunks(&full, 6))).unwrap();
        let pieces = pipeline
            .transform_batches(chunks(&full, 13))
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let mut joined = pieces[0].clone();
        for p in &pieces[1..] {
            joined.vstack_mut(p).unwrap();
        }
        assert_frames_close(&joined, &pipeline.transform(full).unwrap());
    }

    #[test]
    fn resume_fit_batches_continues_from_failed_step_and_matches_uninterrupted() {
        let full = full_frame();
        let batches = chunks(&full, 10);
        let (s1, _) = chain(&["standard", "variance", "minmax"]);
        let mut baseline = StreamingPipeline::new(s1).unwrap();
        baseline.fit_batches(ok_source(batches.clone())).unwrap();
        let expected = baseline.transform(full.clone()).unwrap();

        let (s2, _) = chain(&["standard", "variance", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s2).unwrap();

        // Fail on the last batch of step 2 (3rd pass) after earlier batches ran.
        let passes = Cell::new(0);
        let last = batches.len() - 1;
        let err = pipeline
            .fit_batches(|| {
                passes.set(passes.get() + 1);
                let fail = passes.get() == 3;
                batches.clone().into_iter().enumerate().map(move |(i, b)| {
                    if fail && i == last {
                        Err(Error::Computation("connection dropped".into()))
                    } else {
                        Ok(b)
                    }
                })
            })
            .unwrap_err();
        assert!(
            matches!(&err, Error::Computation(m) if m == "connection dropped"),
            "{err:?}"
        );
        assert_eq!(passes.get(), 3);
        assert!(matches!(
            pipeline.transform(full.clone()),
            Err(Error::NotFitted(_))
        ));
        assert!(matches!(
            pipeline.feature_names_out(&["a".to_string()]),
            Err(Error::NotFitted(_))
        ));

        // Resume runs only step 2 (1 pass) and produces identical output.
        let resume_passes = Cell::new(0);
        pipeline
            .resume_fit_batches(|| {
                resume_passes.set(resume_passes.get() + 1);
                batches.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(resume_passes.get(), 1);
        assert!(pipeline.transform(full).unwrap().equals_missing(&expected));
    }

    #[test]
    fn resume_fit_batches_handles_repeated_failures_across_steps() {
        let full = full_frame();
        let batches = chunks(&full, 8);
        let (s1, _) = chain(&["standard", "variance", "minmax", "maxabs"]);
        let mut baseline = StreamingPipeline::new(s1).unwrap();
        baseline.fit_batches(ok_source(batches.clone())).unwrap();
        let expected = baseline.transform(full.clone()).unwrap();

        let (s2, _) = chain(&["standard", "variance", "minmax", "maxabs"]);
        let mut pipeline = StreamingPipeline::new(s2).unwrap();

        // Fail on step 1 during fit_batches.
        let p = Cell::new(0);
        assert!(
            pipeline
                .fit_batches(|| {
                    p.set(p.get() + 1);
                    let fail = p.get() == 2;
                    batches.clone().into_iter().enumerate().map(move |(i, b)| {
                        if fail && i == 2 {
                            Err(Error::Computation("blip 1".into()))
                        } else {
                            Ok(b)
                        }
                    })
                })
                .is_err()
        );
        assert_eq!(p.get(), 2);

        // Fail on step 1 again during resume_fit_batches.
        let p = Cell::new(0);
        assert!(
            pipeline
                .resume_fit_batches(|| {
                    p.set(p.get() + 1);
                    batches.clone().into_iter().enumerate().map(|(i, b)| {
                        if i == 1 {
                            Err(Error::Computation("blip 2".into()))
                        } else {
                            Ok(b)
                        }
                    })
                })
                .is_err()
        );
        assert_eq!(p.get(), 1);

        // Step 1 finishes, then step 2 fails.
        let p = Cell::new(0);
        assert!(
            pipeline
                .resume_fit_batches(|| {
                    p.set(p.get() + 1);
                    let fail = p.get() == 2;
                    batches.clone().into_iter().enumerate().map(move |(i, b)| {
                        if fail && i == 3 {
                            Err(Error::Computation("blip 3".into()))
                        } else {
                            Ok(b)
                        }
                    })
                })
                .is_err()
        );
        assert_eq!(p.get(), 2);

        // Final resume finishes steps 2 and 3 (2 passes).
        let p = Cell::new(0);
        pipeline
            .resume_fit_batches(|| {
                p.set(p.get() + 1);
                batches.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(p.get(), 2);
        assert!(pipeline.transform(full).unwrap().equals_missing(&expected));
    }

    #[test]
    fn resume_fit_batches_on_fresh_and_already_fitted_pipeline() {
        let full = full_frame();
        let batches = chunks(&full, 10);
        let (s1, _) = chain(&["standard", "variance", "minmax"]);
        let mut baseline = StreamingPipeline::new(s1).unwrap();
        baseline.fit_batches(ok_source(batches.clone())).unwrap();
        let expected = baseline.transform(full.clone()).unwrap();

        // Fresh pipeline: resume_fit_batches fits all 3 steps.
        let (s2, _) = chain(&["standard", "variance", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s2).unwrap();
        let passes = Cell::new(0);
        pipeline
            .resume_fit_batches(|| {
                passes.set(passes.get() + 1);
                batches.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(passes.get(), 3);
        assert!(
            pipeline
                .transform(full.clone())
                .unwrap()
                .equals_missing(&expected)
        );

        // Already fitted: resume_fit_batches makes 0 passes and keeps the fit.
        let extra_passes = Cell::new(0);
        pipeline
            .resume_fit_batches(|| {
                extra_passes.set(extra_passes.get() + 1);
                batches.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(extra_passes.get(), 0);
        assert!(pipeline.transform(full).unwrap().equals_missing(&expected));
    }

    #[test]
    fn fit_batches_starts_from_scratch_after_partial_failure() {
        let full = full_frame();
        let shifted = df!(
            "a" => full.column("a").unwrap().f64().unwrap().apply(|v| v.map(|x| x * 3.0 + 100.0)),
            "b" => full.column("b").unwrap().f64().unwrap().apply(|v| v.map(|x| x * 2.0 - 50.0)),
            "c" => full.column("c").unwrap().f64().unwrap().clone(),
            "d" => full.column("d").unwrap().f64().unwrap().apply(|v| v.map(|x| x - 7.0)),
        )
        .unwrap();
        let batches_a = chunks(&full, 10);
        let batches_b = chunks(&shifted, 10);

        let (s1, _) = chain(&["standard", "variance", "minmax"]);
        let mut baseline_b = StreamingPipeline::new(s1).unwrap();
        baseline_b
            .fit_batches(ok_source(batches_b.clone()))
            .unwrap();
        let expected_b = baseline_b.transform(shifted.clone()).unwrap();

        let (s2, _) = chain(&["standard", "variance", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s2).unwrap();

        // Fail on step 2 with dataset A (steps 0 and 1 finished on A).
        let p = Cell::new(0);
        assert!(
            pipeline
                .fit_batches(|| {
                    p.set(p.get() + 1);
                    let fail = p.get() == 3;
                    batches_a
                        .clone()
                        .into_iter()
                        .enumerate()
                        .map(move |(i, b)| {
                            if fail && i == 1 {
                                Err(Error::Computation("boom".into()))
                            } else {
                                Ok(b)
                            }
                        })
                })
                .is_err()
        );
        assert_eq!(p.get(), 3);

        // fit_batches starts from scratch (3 passes) on dataset B, discarding steps 0 and 1.
        let p = Cell::new(0);
        pipeline
            .fit_batches(|| {
                p.set(p.get() + 1);
                batches_b.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(p.get(), 3);
        assert!(
            pipeline
                .transform(shifted.clone())
                .unwrap()
                .equals_missing(&expected_b)
        );

        // A new fit_batches that fails at step 1 discards the old full fit and
        // lets resume_fit_batches finish on the new dataset.
        let p = Cell::new(0);
        assert!(
            pipeline
                .fit_batches(|| {
                    p.set(p.get() + 1);
                    let fail = p.get() == 2;
                    batches_a
                        .clone()
                        .into_iter()
                        .enumerate()
                        .map(move |(i, b)| {
                            if fail && i == 0 {
                                Err(Error::Computation("boom 2".into()))
                            } else {
                                Ok(b)
                            }
                        })
                })
                .is_err()
        );
        assert_eq!(p.get(), 2);
        // Step 2 must not hold stale fitted state from dataset B.
        assert!(matches!(
            pipeline.steps()[2].1.transform(shifted),
            Err(Error::NotFitted(_))
        ));

        let (s3, _) = chain(&["standard", "variance", "minmax"]);
        let mut baseline_a = StreamingPipeline::new(s3).unwrap();
        baseline_a
            .fit_batches(ok_source(batches_a.clone()))
            .unwrap();
        let expected_a = baseline_a.transform(full.clone()).unwrap();

        let p = Cell::new(0);
        pipeline
            .resume_fit_batches(|| {
                p.set(p.get() + 1);
                batches_a.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(p.get(), 2);
        assert!(
            pipeline
                .transform(full)
                .unwrap()
                .equals_missing(&expected_a)
        );
    }

    #[test]
    fn failed_step_drops_partial_statistics_before_resume() {
        let full = full_frame();
        let batches = chunks(&full, 10);
        let (s, _) = chain(&["standard", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();

        // Step 0 succeeds; step 1 sees 2 batches then fails.
        let p = Cell::new(0);
        assert!(
            pipeline
                .fit_batches(|| {
                    p.set(p.get() + 1);
                    let fail = p.get() == 2;
                    batches.clone().into_iter().enumerate().map(move |(i, b)| {
                        if fail && i == 2 {
                            Err(Error::Computation("io error".into()))
                        } else {
                            Ok(b)
                        }
                    })
                })
                .is_err()
        );

        // Immediately after failure (before any retry), step 1 must hold no
        // partial statistics, so calling `finalize_fit` directly fails with
        // "no batch with rows".
        let err = pipeline.steps[1].1.finalize_fit().unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert!(
            err.to_string().contains("no batch with rows"),
            "unexpected error: {err}"
        );

        // Resuming on the healthy source still finishes cleanly.
        pipeline
            .resume_fit_batches(ok_source(batches.clone()))
            .unwrap();
        let (s2, _) = chain(&["standard", "minmax"]);
        let mut baseline = StreamingPipeline::new(s2).unwrap();
        baseline.fit_batches(ok_source(batches)).unwrap();
        assert!(
            pipeline
                .transform(full.clone())
                .unwrap()
                .equals_missing(&baseline.transform(full).unwrap())
        );
    }

    #[test]
    fn resume_fit_batches_does_not_refit_earlier_steps_and_resets_prefitted_fresh_steps() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Default)]
        struct Counts {
            partial: AtomicUsize,
            finalize: AtomicUsize,
            reset: AtomicUsize,
        }

        impl Counts {
            fn snapshot(&self) -> (usize, usize, usize) {
                (
                    self.partial.load(Ordering::Relaxed),
                    self.finalize.load(Ordering::Relaxed),
                    self.reset.load(Ordering::Relaxed),
                )
            }
        }

        struct CountingStep {
            inner: StandardScaler,
            counts: Arc<Counts>,
        }

        impl Fit<DataFrame> for CountingStep {
            type Output = ();
            fn fit(&mut self, x: DataFrame) -> Result<()> {
                self.inner.fit(x)
            }
        }

        impl Transform<DataFrame> for CountingStep {
            type Output = DataFrame;
            fn transform(&self, x: DataFrame) -> Result<DataFrame> {
                self.inner.transform(x)
            }
        }

        impl FeatureNamesOut for CountingStep {
            fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
                self.inner.feature_names_out(input_columns)
            }
        }

        impl FitPartial<DataFrame> for CountingStep {
            fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
                self.counts.partial.fetch_add(1, Ordering::Relaxed);
                self.inner.partial_fit(x)
            }
            fn finalize_fit(&mut self) -> Result<()> {
                self.counts.finalize.fetch_add(1, Ordering::Relaxed);
                self.inner.finalize_fit()
            }
            fn reset_partial_fit(&mut self) {
                self.counts.reset.fetch_add(1, Ordering::Relaxed);
                self.inner.reset_partial_fit();
            }
        }

        let full = full_frame();
        let batches = chunks(&full, 10);

        // Pre-fit a step before passing it into `new`; a fresh `resume_fit_batches`
        // that fails on step 0 must clear that pre-fitted trailing step too.
        let mut prefitted = StandardScaler::new();
        prefitted.fit(full.clone()).unwrap();
        let mut fresh = StreamingPipeline::new(vec![
            ("s0".into(), Box::new(StandardScaler::new())),
            ("s1".into(), Box::new(prefitted)),
        ])
        .unwrap();
        assert!(fresh.resume_fit_batches(ok_source(vec![])).is_err());
        assert!(matches!(
            fresh.steps()[1].1.transform(full),
            Err(Error::NotFitted(_))
        ));

        let c0 = Arc::new(Counts::default());
        let c1 = Arc::new(Counts::default());
        let c2 = Arc::new(Counts::default());
        let mut pipeline = StreamingPipeline::new(vec![
            (
                "s0".into(),
                Box::new(CountingStep {
                    inner: StandardScaler::new(),
                    counts: Arc::clone(&c0),
                }),
            ),
            (
                "s1".into(),
                Box::new(CountingStep {
                    inner: StandardScaler::new(),
                    counts: Arc::clone(&c1),
                }),
            ),
            (
                "s2".into(),
                Box::new(CountingStep {
                    inner: StandardScaler::new(),
                    counts: Arc::clone(&c2),
                }),
            ),
        ])
        .unwrap();

        // Fail on step 2 after steps 0 and 1 finalized.
        let p = Cell::new(0);
        assert!(
            pipeline
                .fit_batches(|| {
                    p.set(p.get() + 1);
                    let fail = p.get() == 3;
                    batches.clone().into_iter().enumerate().map(move |(i, b)| {
                        if fail && i == 1 {
                            Err(Error::Computation("transient".into()))
                        } else {
                            Ok(b)
                        }
                    })
                })
                .is_err()
        );
        let s0_before = c0.snapshot();
        let s1_before = c1.snapshot();

        pipeline.resume_fit_batches(ok_source(batches)).unwrap();

        // Earlier steps received zero additional fit/reset calls during resume.
        assert_eq!(c0.snapshot(), s0_before);
        assert_eq!(c1.snapshot(), s1_before);
        assert_eq!(c2.finalize.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn resume_fit_batches_recovers_after_transform_partial_fit_and_finalize_errors() {
        let full = full_frame();
        let batches = chunks(&full, 10);
        let (s1, _) = chain(&["standard", "minmax"]);
        let mut baseline = StreamingPipeline::new(s1).unwrap();
        baseline.fit_batches(ok_source(batches.clone())).unwrap();
        let expected = baseline.transform(full.clone()).unwrap();

        // 1. Upstream transform error on step 1 (missing column on pass 2).
        let (s, _) = chain(&["standard", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        let p = Cell::new(0);
        let err = pipeline
            .fit_batches(|| {
                p.set(p.get() + 1);
                if p.get() == 1 {
                    batches.clone().into_iter().map(Ok).collect::<Vec<_>>()
                } else {
                    vec![Ok(full.select(["a", "b"]).unwrap())]
                }
            })
            .unwrap_err();
        assert!(err.to_string().contains("step 0 ('standard')"), "{err}");
        let r = Cell::new(0);
        pipeline
            .resume_fit_batches(|| {
                r.set(r.get() + 1);
                batches.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(r.get(), 1);
        assert!(
            pipeline
                .transform(full.clone())
                .unwrap()
                .equals_missing(&expected)
        );

        // 2. partial_fit error on step 0 (wrong dtype), then resume from step 0.
        let (s, _) = chain(&["standard", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        let bad = df!("x" => [1_i64, 2, 3]).unwrap();
        let err = pipeline.fit_batches(ok_source(vec![bad])).unwrap_err();
        assert!(err.to_string().contains("partial_fit"), "{err}");
        let r = Cell::new(0);
        pipeline
            .resume_fit_batches(|| {
                r.set(r.get() + 1);
                batches.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(r.get(), 2);
        assert!(
            pipeline
                .transform(full.clone())
                .unwrap()
                .equals_missing(&expected)
        );

        // 3. finalize_fit error on step 1 (empty pass 2), then resume only step 1.
        let (s, _) = chain(&["standard", "minmax"]);
        let mut pipeline = StreamingPipeline::new(s).unwrap();
        let p = Cell::new(0);
        let err = pipeline
            .fit_batches(|| {
                p.set(p.get() + 1);
                if p.get() == 1 {
                    batches.clone().into_iter().map(Ok).collect::<Vec<_>>()
                } else {
                    vec![]
                }
            })
            .unwrap_err();
        assert!(err.to_string().contains("finalize_fit"), "{err}");
        let r = Cell::new(0);
        pipeline
            .resume_fit_batches(|| {
                r.set(r.get() + 1);
                batches.clone().into_iter().map(Ok)
            })
            .unwrap();
        assert_eq!(r.get(), 1);
        assert!(pipeline.transform(full).unwrap().equals_missing(&expected));
    }
}
