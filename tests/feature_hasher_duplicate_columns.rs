//! Regression test for issue #263: a repeated column name in the
//! `FeatureHasher` selection must not be hashed twice.

use featrs::preprocessing::feature_hasher::FeatureHasher;
use featrs::traits::{Fit, Transform};
use polars::prelude::*;

/// Repeating a column name must not hash that column again: the output
/// for `["text", "text"]` equals the output for `["text"]` (issue #263).
#[test]
fn test_duplicate_column_selection_hashed_once() {
    let c = Column::from(Series::new("text".into(), &["red"]));
    let df = DataFrame::new(1, vec![c]).unwrap();
    let total = |columns: &[&str]| {
        let mut fh = FeatureHasher::new(columns, 64);
        fh.fit(df.clone()).unwrap();
        let out = fh.transform(df.clone()).unwrap();
        (0..64)
            .map(|i| {
                out.column(format!("hashed_{i}").as_str())
                    .unwrap()
                    .f64()
                    .unwrap()
                    .get(0)
                    .unwrap_or(0.0)
                    .abs()
            })
            .sum::<f64>()
    };

    assert_eq!(total(&["text"]), 1.0);
    assert_eq!(
        total(&["text", "text"]),
        1.0,
        "duplicate column selection was hashed twice"
    );
}
