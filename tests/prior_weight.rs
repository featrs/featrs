use featrs::prelude::{FitSupervised, LeaveOneOutEncoder, Transform};
use polars::prelude::*;
#[test]
fn prior_weight() {
    let x = df!("city" => ["a","a","b"]).unwrap();
    let y = df!("y"=>[0.0_f64,0.0,2e18]).unwrap();
    for alpha in [1.0_f64, 1e-17] {
        let mut enc = LeaveOneOutEncoder::new().alpha(alpha);
        enc.fit(x.clone(), y.clone()).unwrap();
        let train = enc.transform(x.clone()).unwrap();
        let first = train.column("city").unwrap().f64().unwrap().get(0).unwrap();
        let expected = alpha * 1e18 / (1.0 + alpha);
        eprintln!(
            "alpha={}, first={}, expected={}, ratio={}",
            alpha,
            first,
            expected,
            first / expected
        );
        assert!(
            (first / expected - 1.0).abs() < 1e-12,
            "{first} vs {expected}"
        );
    }
}
