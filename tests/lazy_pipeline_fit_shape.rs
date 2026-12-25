//! Regression tests for #418: `LazyPipeline::fit` must validate each
//! intermediate eager transform the way `Pipeline::fit` does.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use featrs::pipeline::{LazyPipeline, Pipeline};
use featrs::traits::{Error, FeatureNamesOut, Fit, FitLazy, Result, Transform, TransformLazy};
use polars::prelude::{Column, DataFrame, IntoLazy, LazyFrame, NamedFrom, Series};

fn frame() -> DataFrame {
    DataFrame::new(
        3,
        vec![
            Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0])),
            Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0])),
        ],
    )
    .unwrap()
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Keep,
    DropRows,
    DropColumns,
}

/// Pass-through step whose `transform` shape can be switched after fitting,
/// so a refit can fail on a pipeline that was fitted before.
struct Reshape {
    shape: Shape,
    broken: Arc<AtomicBool>,
}

impl Reshape {
    fn new(shape: Shape) -> Self {
        Self {
            shape,
            broken: Arc::new(AtomicBool::new(shape != Shape::Keep)),
        }
    }

    fn active_shape(&self) -> Shape {
        if self.broken.load(Ordering::SeqCst) {
            self.shape
        } else {
            Shape::Keep
        }
    }
}

impl Fit<DataFrame> for Reshape {
    type Output = ();
    fn fit(&mut self, _x: DataFrame) -> Result<()> {
        Ok(())
    }
}

impl Transform<DataFrame> for Reshape {
    type Output = DataFrame;
    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        Ok(match self.active_shape() {
            Shape::Keep => x,
            Shape::DropRows => x.head(Some(1)),
            Shape::DropColumns => x.select(Vec::<&str>::new()).unwrap(),
        })
    }
}

impl TransformLazy for Reshape {
    type Output = LazyFrame;
    fn transform_lazy(&self, x: LazyFrame) -> Result<LazyFrame> {
        Ok(x)
    }
}

impl FeatureNamesOut for Reshape {
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        Ok(match self.active_shape() {
            Shape::DropColumns => Vec::new(),
            _ => input_columns.to_vec(),
        })
    }
}

fn lazy_pipeline(first: Reshape) -> LazyPipeline {
    LazyPipeline::new(vec![
        ("reshape".into(), Box::new(first)),
        ("keep".into(), Box::new(Reshape::new(Shape::Keep))),
    ])
    .unwrap()
}

fn eager_pipeline(first: Reshape) -> Pipeline {
    Pipeline::new(vec![
        ("reshape".into(), Box::new(first)),
        ("keep".into(), Box::new(Reshape::new(Shape::Keep))),
    ])
    .unwrap()
}

fn assert_not_fitted(p: &LazyPipeline) {
    assert!(matches!(
        p.transform_lazy(frame().lazy()),
        Err(Error::NotFitted(_))
    ));
}

#[test]
fn fit_rejects_intermediate_row_count_change() {
    let mut p = lazy_pipeline(Reshape::new(Shape::DropRows));
    let err = p.fit(frame()).unwrap_err().to_string();
    assert!(err.contains("LazyPipeline: step 0 ('reshape')"), "{err}");
    assert!(
        err.contains("returned 1 rows but the input has 3 rows"),
        "{err}"
    );
    assert_not_fitted(&p);
}

#[test]
fn fit_rejects_intermediate_zero_column_output() {
    let mut p = lazy_pipeline(Reshape::new(Shape::DropColumns));
    let err = p.fit(frame()).unwrap_err().to_string();
    assert!(err.contains("LazyPipeline: step 0 ('reshape')"), "{err}");
    assert!(err.contains("0 columns"), "{err}");
    assert_not_fitted(&p);
}

#[test]
fn fit_lazy_rejects_intermediate_shape_changes_naming_the_step() {
    let mut p = lazy_pipeline(Reshape::new(Shape::DropRows));
    let err = p.fit_lazy(frame().lazy()).unwrap_err().to_string();
    assert!(err.contains("LazyPipeline: step 0 ('reshape')"), "{err}");
    assert!(
        err.contains("returned 1 rows but the input has 3 rows"),
        "{err}"
    );
    assert_not_fitted(&p);

    let mut p = lazy_pipeline(Reshape::new(Shape::DropColumns));
    let err = p.fit_lazy(frame().lazy()).unwrap_err().to_string();
    assert!(err.contains("LazyPipeline: step 0 ('reshape')"), "{err}");
    assert!(err.contains("0 columns"), "{err}");
    assert_not_fitted(&p);
}

#[test]
fn failed_refit_leaves_a_fitted_lazy_pipeline_unfitted() {
    let first = Reshape::new(Shape::DropRows);
    let broken = Arc::clone(&first.broken);
    broken.store(false, Ordering::SeqCst);
    let mut p = lazy_pipeline(first);
    p.fit(frame()).unwrap();
    p.transform_lazy(frame().lazy()).unwrap().collect().unwrap();

    broken.store(true, Ordering::SeqCst);
    assert!(p.fit(frame()).is_err());
    assert_not_fitted(&p);
}

#[test]
fn eager_and_lazy_pipelines_reject_the_same_intermediate_shapes() {
    for shape in [Shape::DropRows, Shape::DropColumns] {
        let mut lazy = lazy_pipeline(Reshape::new(shape));
        let mut eager = eager_pipeline(Reshape::new(shape));
        let lazy_err = lazy.fit(frame()).unwrap_err().to_string();
        let eager_err = eager.fit(frame()).unwrap_err().to_string();
        assert!(
            eager_err.contains("Pipeline: step 0 ('reshape')"),
            "{eager_err}"
        );
        assert_eq!(
            lazy_err.replacen("LazyPipeline: step", "Pipeline: step", 1),
            eager_err,
            "lazy and eager pipelines report the shape error differently"
        );
    }
}

#[test]
fn valid_pipeline_still_fits_and_transforms_lazily() {
    let mut p = lazy_pipeline(Reshape::new(Shape::Keep));
    p.fit(frame()).unwrap();
    let out = p.transform_lazy(frame().lazy()).unwrap().collect().unwrap();
    assert_eq!(out.shape(), (3, 2));

    let mut p = lazy_pipeline(Reshape::new(Shape::Keep));
    p.fit_lazy(frame().lazy()).unwrap();
    let out = p.transform_lazy(frame().lazy()).unwrap().collect().unwrap();
    assert_eq!(out.shape(), (3, 2));
}

#[test]
fn feature_names_out_rejects_step_that_returns_no_columns() {
    // A single step is not transformed during fit, so fit succeeds and the
    // zero-column check is exercised by feature_names_out (#746).
    let input = vec!["a".to_string(), "b".to_string()];

    let mut lazy = LazyPipeline::new(vec![(
        "drop".into(),
        Box::new(Reshape::new(Shape::DropColumns)),
    )])
    .unwrap();
    lazy.fit(frame()).unwrap();
    let lazy_err = lazy.feature_names_out(&input).unwrap_err();
    assert!(
        matches!(&lazy_err, Error::InvalidInput(msg)
            if msg == "LazyPipeline: step 0 ('drop') failed during feature_names_out: returned 0 columns."),
        "expected InvalidInput naming the step, got {lazy_err:?}"
    );

    // The eager pipeline reports the same error, named for its own type.
    let mut eager = Pipeline::new(vec![(
        "drop".into(),
        Box::new(Reshape::new(Shape::DropColumns)),
    )])
    .unwrap();
    eager.fit(frame()).unwrap();
    let eager_err = eager.feature_names_out(&input).unwrap_err();
    assert_eq!(
        lazy_err
            .to_string()
            .replacen("LazyPipeline: step", "Pipeline: step", 1),
        eager_err.to_string()
    );
}
