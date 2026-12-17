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

#[test]
fn equal_extreme_targets_stay_finite() {
    // With n = 1 and alpha = 1e-16, `n + alpha` rounds to 1, so the weights
    // round to (1.0, 1e-16): their sum exceeds 1 and the positive prior
    // contribution pushes the blend past f64::MAX. Both targets are finite,
    // so fit, training transform and unseen transform must stay finite.
    let x = df!("city" => ["a", "b"]).unwrap();
    let y = df!("y" => [f64::MAX, f64::MAX]).unwrap();
    for alpha in [0.0_f64, 1e-16, 1.0] {
        let mut enc = LeaveOneOutEncoder::new().alpha(alpha);
        enc.fit(x.clone(), y.clone()).unwrap();

        let train = enc.transform(x.clone()).unwrap();
        let train_vals: Vec<Option<f64>> = train
            .column("city")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .collect();
        assert_eq!(
            train_vals,
            vec![Some(f64::MAX); 2],
            "training alpha={alpha}"
        );

        let unseen = enc.transform_unseen(x.clone()).unwrap();
        let unseen_vals: Vec<Option<f64>> = unseen
            .column("city")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .collect();
        assert_eq!(unseen_vals, vec![Some(f64::MAX); 2], "unseen alpha={alpha}");
    }

    // Two rows in one category exercise the leave-one-out blend as well.
    let x = df!("city" => ["a", "a"]).unwrap();
    for alpha in [0.0_f64, 1e-16, 1.0] {
        let mut enc = LeaveOneOutEncoder::new().alpha(alpha);
        enc.fit(x.clone(), y.clone()).unwrap();
        let train = enc.transform(x.clone()).unwrap();
        let vals: Vec<Option<f64>> = train
            .column("city")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .collect();
        assert_eq!(vals, vec![Some(f64::MAX); 2], "loo blend alpha={alpha}");
    }
}

#[test]
fn equal_large_targets_stay_within_input_range() {
    // Same regression for the negative extreme and for large finite values
    // below `f64::MAX`: there the rounded weights (1.0, 1e-16) produce a
    // finite result slightly *past* the equal inputs (e.g. 1e308 becomes
    // 1.0000000000000002e308, and -f64::MAX becomes -inf). The exact blend
    // of two equal finite inputs is that input, in fit, in the training
    // leave-one-out transform, and in `transform_unseen` (seen or unseen).
    let vals_of = |df: &DataFrame| -> Vec<Option<f64>> {
        df.column("city").unwrap().f64().unwrap().iter().collect()
    };
    for v in [f64::MAX, -f64::MAX, 1e308, -1e308] {
        let y = df!("y" => [v, v]).unwrap();
        for cats in [["a", "b"], ["a", "a"]] {
            let x = df!("city" => cats).unwrap();
            for alpha in [0.0_f64, 1e-16, 1.0] {
                let mut enc = LeaveOneOutEncoder::new().alpha(alpha);
                enc.fit(x.clone(), y.clone()).unwrap();
                assert_eq!(
                    vals_of(&enc.transform(x.clone()).unwrap()),
                    vec![Some(v); 2],
                    "training v={v} cats={cats:?} alpha={alpha}"
                );
                assert_eq!(
                    vals_of(&enc.transform_unseen(x.clone()).unwrap()),
                    vec![Some(v); 2],
                    "unseen v={v} cats={cats:?} alpha={alpha}"
                );
                let new = df!("city" => ["zzz"]).unwrap();
                assert_eq!(
                    vals_of(&enc.transform_unseen(new).unwrap()),
                    vec![Some(v)],
                    "unseen-category v={v} cats={cats:?} alpha={alpha}"
                );
            }
        }
    }
}
