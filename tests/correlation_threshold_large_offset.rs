//! Regression test for `CorrelationThreshold` with a large common offset.
//!
//! Scaling each raw value before centering rounds away small differences
//! between large values, which can hide a perfect correlation.

use featrs::feature_selection::CorrelationThreshold;
use featrs::traits::{Fit, Transform};
use polars::prelude::*;

#[test]
fn test_large_offset_small_differences_removed() {
    // a = 1e16 + b exactly, so Pearson(a, b) = 1. Scaling a by its maximum
    // before centering rounds the 2-unit steps away, so the measured
    // correlation falls below 0.999 and the duplicate survives. Centering
    // first keeps the differences and the duplicate is removed.
    let a = Column::from(Series::new(
        "a".into(),
        &[1e16, 1e16 + 2.0, 1e16 + 4.0, 1e16 + 6.0],
    ));
    let b = Column::from(Series::new("b".into(), &[0.0_f64, 2.0, 4.0, 6.0]));
    let df = DataFrame::new(4, vec![a, b]).unwrap();
    let mut ct = CorrelationThreshold::new().threshold(0.999);
    ct.fit(df.clone()).unwrap();
    let out = ct.transform(df).unwrap();
    assert_eq!(out.width(), 1);
    assert_eq!(out.get_column_names()[0].as_str(), "a");
}
