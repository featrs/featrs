//! A [`Pipeline`](super::Pipeline) that can be fitted on batches.
//!
//! [`StreamingPipeline`] chains steps that implement
//! [`FitPartial`], so a dataset larger than memory
//! can be fitted through a whole chain of transformers by reading it in
//! chunks. Transforming works like a `Pipeline`, and
//! [`transform_batches`](crate::traits::TransformStreaming::transform_batches)
//! streams the output batch by batch.

use super::{
    DataFrameTransformer, ensure_non_empty_rows, ensure_step_output_for, wrap_step_error_for,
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
/// `k` pushes every batch through the finalized steps `0..k`, feeds the result
/// to step `k`'s `partial_fit`, then calls its `finalize_fit`. A pipeline of
/// `n` steps reads the data `n` times, and only one batch (plus the running
/// statistics) is held in memory at a time. The first pass needs no
/// transforming at all, and the last step is never applied to the data.
///
/// The source must therefore yield the same batches every time it is called.
/// A pass that yields a different schema is rejected by the step's normal
/// schema-mismatch error; different rows with the same schema are not
/// detected and produce a pipeline fitted on inconsistent data.
///
/// # Errors and state
///
/// A failed `fit_batches` leaves the pipeline unfitted, whether the source,
/// a transform or a step failed, so `transform` returns
/// [`Error::NotFitted`] until a later fit succeeds. Batches with no rows are
/// skipped.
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
    fitted: bool,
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
            fitted: false,
        })
    }

    /// Returns a reference to the pipeline steps.
    pub fn steps(&self) -> &[(String, Box<dyn StreamingTransformer>)] {
        &self.steps
    }

    /// Fit every step on the batches `source` yields, one pass per step.
    ///
    /// `source` is called once per step and must return the same batches each
    /// time; see the [type documentation](StreamingPipeline#one-pass-per-step)
    /// for why. Each item is a `Result` so a source reading a file chunk by
    /// chunk can report an IO or parse error, which `fit_batches` returns
    /// unchanged. Batches with no rows are skipped.
    ///
    /// Any previous fit is discarded first, and a failure leaves the pipeline
    /// unfitted.
    ///
    /// # Errors
    ///
    /// The source's error, or the failing step's [`partial_fit`] /
    /// `finalize_fit` / `transform` error prefixed with the step index and
    /// name. A step whose pass saw no batch with rows (an empty source, for
    /// instance) reports [`Error::InvalidInput`] from `finalize_fit`.
    ///
    /// [`partial_fit`]: FitPartial::partial_fit
    pub fn fit_batches<F, I>(&mut self, mut source: F) -> Result<()>
    where
        F: FnMut() -> I,
        I: IntoIterator<Item = Result<DataFrame>>,
    {
        self.fitted = false;
        for k in 0..self.steps.len() {
            let (done, rest) = self.steps.split_at_mut(k);
            let (name, step) = &mut rest[0];
            step.reset_partial_fit();
            for batch in source() {
                let mut x = batch?;
                if x.height() == 0 {
                    continue;
                }
                for (i, (done_name, done_step)) in done.iter().enumerate() {
                    let in_rows = x.height();
                    x = done_step
                        .transform(x)
                        .map_err(|e| wrap_step_error_for(OWNER, e, i, done_name, "transform"))?;
                    ensure_step_output_for(OWNER, in_rows, &x, i, done_name, "transform")?;
                }
                step.partial_fit(x)
                    .map_err(|e| wrap_step_error_for(OWNER, e, k, name, "partial_fit"))?;
            }
            step.finalize_fit()
                .map_err(|e| wrap_step_error_for(OWNER, e, k, name, "finalize_fit"))?;
        }
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for StreamingPipeline {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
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
            let out = transformer
                .transform(x_curr)
                .map_err(|e| wrap_step_error_for(OWNER, e, i, name, "transform"))?;
            ensure_step_output_for(OWNER, in_rows, &out, i, name, "transform")?;
            x_curr = out;
        }
        Ok(x_curr)
    }
}

impl FeatureNamesOut for StreamingPipeline {
    /// Thread the input names through every step's output plan, in order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "StreamingPipeline has not been fitted. \
                 Call .fit_batches(source) before .feature_names_out()."
                    .into(),
            ));
        }
        let mut names = input_columns.to_vec();
        for (i, (name, transformer)) in self.steps.iter().enumerate() {
            names = transformer
                .feature_names_out(&names)
                .map_err(|e| wrap_step_error_for(OWNER, e, i, name, "feature_names_out"))?;
            if names.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "{OWNER}: step {i} ('{name}') failed during feature_names_out: returned 0 columns."
                )));
            }
        }
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_selection::VarianceThreshold;
    use crate::pipeline::Pipeline;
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
    fn single_batch() {
        let full = full_frame();
        let (s, e) = chain(&["standard", "variance", "minmax"]);
        let mut streaming = StreamingPipeline::new(s).unwrap();
        streaming
            .fit_batches(ok_source(vec![full.clone()]))
            .unwrap();
        let mut eager = Pipeline::new(e).unwrap();
        eager.fit(full.clone()).unwrap();
        assert_frames_close(
            &streaming.transform(full.clone()).unwrap(),
            &eager.transform(full).unwrap(),
        );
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
}
