//! Regression tests for issue #220: `Lagger` and `Difference` must reject
//! non-positive periods at fit, because a negative shift reads future rows.

use featrs::time_series::diff::Difference;
use featrs::time_series::lag::Lagger;
use featrs::traits::{Error, Fit};
use polars::prelude::*;

fn sample_frame() -> DataFrame {
    let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 4.0]));
    DataFrame::new(3, vec![col]).unwrap()
}

#[test]
fn test_lagger_non_positive_period_rejected() {
    let df = sample_frame();
    for period in [-1_i64, 0] {
        let mut lagger = Lagger::new(&["x"], &[1, period]);
        let payload = match lagger.fit(df.clone()) {
            Err(Error::InvalidInput(msg)) => msg,
            other => panic!("period {period} should be rejected at fit, got {other:?}"),
        };
        assert!(
            payload.contains("must be at least 1"),
            "error should explain the period must be at least 1, got: {payload}"
        );
    }
}

#[test]
fn test_difference_non_positive_period_rejected() {
    let df = sample_frame();
    for period in [-1_i64, 0] {
        for mut diff in [
            Difference::diff(&["x"], period),
            Difference::pct_change(&["x"], period),
        ] {
            let payload = match diff.fit(df.clone()) {
                Err(Error::InvalidInput(msg)) => msg,
                other => panic!("period {period} should be rejected at fit, got {other:?}"),
            };
            assert!(
                payload.contains("must be at least 1"),
                "error should explain the period must be at least 1, got: {payload}"
            );
        }
    }
}
