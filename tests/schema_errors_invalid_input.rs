//! Regression test for issue #283: schema errors raised by shared helpers and
//! column removers must surface as `Error::InvalidInput`, not `Computation`.

use featrs::preprocessing::constant_column_remover::ConstantColumnRemover;
use featrs::preprocessing::interaction_features::InteractionFeatures;
use featrs::traits::{Error, Fit, Transform};
use polars::prelude::*;

/// A non-`Float64` column fed to `InteractionFeatures` and a missing fitted
/// column given to `ConstantColumnRemover` are both wrong-schema errors.
#[test]
fn test_schema_errors_are_invalid_input() {
    let float_frame = DataFrame::new(
        2,
        vec![
            Column::from(Series::new("a".into(), &[1.0_f64, 2.0])),
            Column::from(Series::new("b".into(), &[3.0_f64, 4.0])),
        ],
    )
    .unwrap();
    let mut interactions = InteractionFeatures::new();
    interactions.fit(float_frame).unwrap();
    let int_frame = DataFrame::new(
        2,
        vec![
            Column::from(Series::new("a".into(), &[1_i64, 2])),
            Column::from(Series::new("b".into(), &[3.0_f64, 4.0])),
        ],
    )
    .unwrap();
    let error = interactions.transform(int_frame).unwrap_err();
    assert!(matches!(error, Error::InvalidInput(_)), "{error}");

    let string_frame =
        DataFrame::new(2, vec![Column::from(Series::new("a".into(), &["x", "y"]))]).unwrap();
    let mut remover = ConstantColumnRemover::new();
    remover.fit(string_frame.clone()).unwrap();
    let other =
        DataFrame::new(2, vec![Column::from(Series::new("c".into(), &["x", "y"]))]).unwrap();
    let error = remover.transform(other).unwrap_err();
    assert!(matches!(error, Error::InvalidInput(_)), "{error}");
}
