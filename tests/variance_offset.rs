//! Regression test for `VarianceThreshold` with a large common offset.
//!
//! Two observations one unit apart have a population variance of 0.25. A huge
//! but exactly representable offset added to both must not erase that spread:
//! the one-pass `E[x^2] - E[x]^2` form cancels it away and can report zero.

use featrs::prelude::{Fit, Transform, VarianceThreshold};
use polars::prelude::*;

#[test]
fn variance_offset() {
    let offset = 4503599627370496.0_f64;
    for pair in [[offset, offset + 1.0], [offset + 1.0, offset]] {
        let x = DataFrame::new(
            2,
            vec![
                Column::from(Series::new("a".into(), &pair)),
                Column::from(Series::new("b".into(), &[0.0_f64, 2.0])),
            ],
        )
        .unwrap();
        let mut s = VarianceThreshold::new(0.4);
        s.fit(x.clone()).unwrap();
        let out = s.transform(x).unwrap();
        assert_eq!(out.get_column_names(), ["b"], "pair {pair:?}");
    }
}

#[test]
fn variance_offset_below_quarter_keeps_feature() {
    let offset = 4503599627370496.0_f64;
    for pair in [[offset, offset + 1.0], [offset + 1.0, offset]] {
        let x = DataFrame::new(2, vec![Column::from(Series::new("a".into(), &pair))]).unwrap();
        let mut s = VarianceThreshold::new(0.24);
        s.fit(x.clone()).unwrap();
        let out = s.transform(x).unwrap();
        assert_eq!(out.get_column_names(), ["a"], "pair {pair:?}");
    }
}
