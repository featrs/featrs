//! Regression test for issue #654: winsorizer clip bounds must be the exact
//! data points when the quantile index is an integer.

use featrs::prelude::*;
use polars::prelude::*;

#[test]
fn test_quantile_bounds_are_exact_on_integer_index() {
    // On 0..=100 (n = 101) the index is q * 100, which is an integer for
    // q = 0.29 and q = 0.57. The clip bounds must be the exact data points.
    let df = df!("x" => (0..=100).map(|v| v as f64).collect::<Vec<_>>()).unwrap();
    let mut w = Winsorizer::new().quantiles(0.29, 0.57);
    w.fit(df.clone()).unwrap();
    let out = w.transform(df).unwrap();
    let ca = out.column("x").unwrap().f64().unwrap();
    assert_eq!(ca.get(0), Some(29.0));
    assert_eq!(ca.get(100), Some(57.0));
    assert_eq!(ca.get(50), Some(50.0)); // interior untouched
}
