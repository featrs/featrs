use featrs::prelude::{FitSupervised, LeaveOneOutEncoder, Transform};
use polars::prelude::*;

fn assert_close(got: f64, expected: f64, context: &str) {
    let tolerance = 1e-12 * expected.abs().max(1.0);
    assert!(
        (got - expected).abs() <= tolerance,
        "{context}: got {got}, expected {expected}"
    );
}

#[test]
fn prior_weight() {
    let x = df!("city" => ["a", "a", "b"]).unwrap();
    let y = df!("y" => [0.0_f64, 0.0, 2e18]).unwrap();

    // Full-sample statistics used by `transform_unseen` for category "a":
    // both targets are 0, and the global mean is 2e18 / 3.
    let global_mean = 2e18 / 3.0;

    for alpha in [1.0_f64, 1e-17, 0.0] {
        let mut enc = LeaveOneOutEncoder::new().alpha(alpha);
        enc.fit(x.clone(), y.clone()).unwrap();

        // Training row 0 sees the other "a" target (0) and the leave-one-out
        // prior (1e18). The prior's weight is alpha / (1 + alpha); deriving it
        // by subtraction would round to zero for a tiny positive alpha.
        let train = enc.transform(x.clone()).unwrap();
        let first = train.column("city").unwrap().f64().unwrap().get(0).unwrap();
        assert_close(
            first,
            alpha / (1.0 + alpha) * 1e18,
            &format!("training alpha={alpha}"),
        );

        // The full-sample mapping for category "a" has n = 2 and mean = 0, so
        // it is `alpha / (2 + alpha)` of the global mean. This is the other
        // site where the prior weight was derived by subtraction.
        let unseen = df!("city" => ["a"]).unwrap();
        let mapped = enc.transform_unseen(unseen).unwrap();
        let full = mapped
            .column("city")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        assert_close(
            full,
            alpha / (2.0 + alpha) * global_mean,
            &format!("full-sample alpha={alpha}"),
        );
    }
}
