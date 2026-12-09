//! Regression tests for #418: `LazyPipeline::fit` must validate each
//! intermediate eager transform the way `Pipeline::fit` does.

use featrs::pipeline::LazyPipeline;
use featrs::traits::{Error, FeatureNamesOut, Fit, FitLazy, Result, Transform, TransformLazy};
use polars::prelude::{Column, DataFrame, IntoLazy, NamedFrom, Series};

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

#[derive(Clone, Copy)]
enum Shape {
    Keep,
    DropRows,
    DropColumns,
}

/// Pass-through step that can change the frame shape in `transform`.
struct Reshape(Shape);

impl Fit<DataFrame> for Reshape {
    type Output = ();
    fn fit(&mut self, _x: DataFrame) -> Result<()> {
        Ok(())
    }
}

impl Transform<DataFrame> for Reshape {
    type Output = DataFrame;
    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        Ok(match self.0 {
            Shape::Keep => x,
            Shape::DropRows => x.head(Some(1)),
            Shape::DropColumns => x.select(Vec::<&str>::new()).unwrap(),
        })
    }
}

impl TransformLazy for Reshape {
    type Output = polars::prelude::LazyFrame;
    fn transform_lazy(&self, x: polars::prelude::LazyFrame) -> Result<polars::prelude::LazyFrame> {
        Ok(x)
    }
}

impl FeatureNamesOut for Reshape {
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        Ok(input_columns.to_vec())
    }
}

fn pipeline(first: Shape) -> LazyPipeline {
    LazyPipeline::new(vec![
        ("reshape".into(), Box::new(Reshape(first))),
        ("keep".into(), Box::new(Reshape(Shape::Keep))),
    ])
    .unwrap()
}

fn msg(e: Error) -> String {
    e.to_string()
}

#[test]
fn fit_rejects_intermediate_row_count_change() {
    let mut p = pipeline(Shape::DropRows);
    let err = msg(p.fit(frame()).unwrap_err());
    assert!(err.contains("step 0 ('reshape')"), "{err}");
    assert!(
        err.contains("returned 1 rows but the input has 3 rows"),
        "{err}"
    );
    // A failed fit leaves the pipeline unfitted.
    assert!(matches!(
        p.transform_lazy(frame().lazy()),
        Err(Error::NotFitted(_))
    ));
}

#[test]
fn fit_rejects_intermediate_zero_column_output() {
    let mut p = pipeline(Shape::DropColumns);
    let err = msg(p.fit(frame()).unwrap_err());
    assert!(err.contains("step 0 ('reshape')"), "{err}");
    assert!(err.contains("0 columns"), "{err}");
    assert!(matches!(
        p.transform_lazy(frame().lazy()),
        Err(Error::NotFitted(_))
    ));
}

#[test]
fn fit_lazy_rejects_intermediate_shape_changes() {
    let mut p = pipeline(Shape::DropRows);
    assert!(p.fit_lazy(frame().lazy()).is_err());
    let mut p = pipeline(Shape::DropColumns);
    assert!(p.fit_lazy(frame().lazy()).is_err());
}

#[test]
fn valid_pipeline_still_fits_and_transforms_lazily() {
    let mut p = pipeline(Shape::Keep);
    p.fit(frame()).unwrap();
    let out = p.transform_lazy(frame().lazy()).unwrap().collect().unwrap();
    assert_eq!(out.shape(), (3, 2));

    let mut p = pipeline(Shape::Keep);
    p.fit_lazy(frame().lazy()).unwrap();
    let out = p.transform_lazy(frame().lazy()).unwrap().collect().unwrap();
    assert_eq!(out.shape(), (3, 2));
}
