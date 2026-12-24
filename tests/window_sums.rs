//! Regression tests for unit contributions lost by rolling and expanding sums.
//!
//! Large values that cancel leave a residual of `1.0`. A sum that adds in
//! sequence rounds that residual away while the running total is still large,
//! so the last result loses a whole unit. The tests below pin the residual and
//! the window edges: full window, partial window, single element, and the
//! expanding prefixes that share the accumulator.

use featrs::prelude::{
    ExpandingAggregator, ExpandingFn, Fit, RollingAggregator, RollingFn, Transform,
};
use polars::prelude::*;

fn rolling(vals: &[f64], window: usize) -> Vec<Option<f64>> {
    let frame = df!("x" => vals).unwrap();
    let mut aggregator = RollingAggregator::new(&["x"], window, RollingFn::Sum);
    aggregator.fit(frame.clone()).unwrap();
    let out = aggregator.transform(frame).unwrap();
    out.column(&format!("x_sum_{window}"))
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .collect()
}

fn expanding(vals: &[f64], function: ExpandingFn) -> Vec<Option<f64>> {
    let frame = df!("x" => vals).unwrap();
    let mut aggregator = ExpandingAggregator::new(&["x"], function);
    aggregator.fit(frame.clone()).unwrap();
    let out = aggregator.transform(frame).unwrap();
    let name = match function {
        ExpandingFn::Sum => "x_expanding_sum",
        ExpandingFn::Mean => "x_expanding_mean",
        ExpandingFn::Min => "x_expanding_min",
        ExpandingFn::Max => "x_expanding_max",
        ExpandingFn::Std => "x_expanding_std",
    };
    out.column(name).unwrap().f64().unwrap().iter().collect()
}

#[test]
fn window_sums() {
    for vals in [[1e16_f64, -1e16, 1.0], [1e16, 1.0, -1e16]] {
        let x = df!("x" => vals).unwrap();
        let mut r = RollingAggregator::new(&["x"], 3, RollingFn::Sum);
        let mut e = ExpandingAggregator::new(&["x"], ExpandingFn::Sum);
        r.fit(x.clone()).unwrap();
        e.fit(x.clone()).unwrap();
        let mut m = ExpandingAggregator::new(&["x"], ExpandingFn::Mean);
        m.fit(x.clone()).unwrap();
        let c = m.transform(x.clone()).unwrap();
        let a = r.transform(x.clone()).unwrap();
        let b = e.transform(x).unwrap();
        let rolling = a.column("x_sum_3").unwrap().f64().unwrap().get(2);
        let expanding = b.column("x_expanding_sum").unwrap().f64().unwrap().get(2);
        let mean = c.column("x_expanding_mean").unwrap().f64().unwrap().get(2);
        assert_eq!(
            [rolling, expanding, mean],
            [Some(1.0), Some(1.0), Some(1.0 / 3.0)]
        );
    }
}

#[test]
fn rolling_sum_full_window_keeps_the_residual_in_every_order() {
    // Every ordering holds the same three values, so every full window sums to 1.0.
    for order in [
        [1e16, 1.0, -1e16],
        [1e16, -1e16, 1.0],
        [1.0, 1e16, -1e16],
        [-1e16, 1.0, 1e16],
        [-1e16, 1e16, 1.0],
        [1.0, -1e16, 1e16],
    ] {
        assert_eq!(
            rolling(&order, 3),
            vec![None, None, Some(1.0)],
            "order: {order:?}"
        );
    }
}

#[test]
fn rolling_sum_covers_each_row_once_at_both_edges() {
    // Window 2 over four rows: the first row enters one window (not two) and the
    // last row enters the final window (not zero). Hand sums: 30, 50, 70.
    assert_eq!(
        rolling(&[10.0, 20.0, 30.0, 40.0], 2),
        vec![None, Some(30.0), Some(50.0), Some(70.0)]
    );
    // Window 3 over four rows: hand sums are 60 and 90.
    assert_eq!(
        rolling(&[10.0, 20.0, 30.0, 40.0], 3),
        vec![None, None, Some(60.0), Some(90.0)]
    );
    // The trailing edge of a window that cancels keeps its own contribution:
    // the exact total is -1e16 + 1, which rounds to -1e16 (a tie, and 1e16 has
    // the even significand).
    assert_eq!(
        rolling(&[1e16, -1e16, 1.0], 2),
        vec![None, Some(0.0), Some(-1e16)]
    );
}

#[test]
fn rolling_sum_partial_and_single_row_windows_stay_null() {
    // Fewer rows than the window: not enough observations, so no value at all.
    assert_eq!(rolling(&[1e16, -1e16], 4), vec![None, None]);
    assert_eq!(rolling(&[1e16, -1e16], 3), vec![None, None]);
    // One row cannot fill the smallest permitted window.
    assert_eq!(rolling(&[1e16], 2), vec![None]);
    // A window of 2 that ends on the last row keeps that row's contribution.
    assert_eq!(rolling(&[1e16, -1e16], 2), vec![None, Some(0.0)]);
}

#[test]
fn expanding_sum_keeps_the_residual_in_every_order() {
    assert_eq!(
        expanding(&[1e16, -1e16, 1.0], ExpandingFn::Sum),
        vec![Some(1e16), Some(0.0), Some(1.0)]
    );
    assert_eq!(
        expanding(&[1e16, 1.0, -1e16], ExpandingFn::Sum),
        vec![Some(1e16), Some(1e16), Some(1.0)]
    );
    assert_eq!(
        expanding(&[1.0, 1e16, -1e16], ExpandingFn::Sum),
        vec![Some(1.0), Some(1e16), Some(1.0)]
    );
}

#[test]
fn expanding_mean_keeps_the_residual_in_every_order() {
    assert_eq!(
        expanding(&[1e16, -1e16, 1.0], ExpandingFn::Mean),
        vec![Some(1e16), Some(0.0), Some(1.0 / 3.0)]
    );
    assert_eq!(
        expanding(&[1e16, 1.0, -1e16], ExpandingFn::Mean),
        vec![Some(1e16), Some(5e15), Some(1.0 / 3.0)]
    );
}

#[test]
fn expanding_sum_matches_the_full_window_sum() {
    // The expanding prefix and the window that spans the whole series hold the
    // same observations, so their final values must agree on both orderings.
    for order in [[1e16, 1.0, -1e16], [1e16, -1e16, 1.0]] {
        assert_eq!(
            expanding(&order, ExpandingFn::Sum)
                .last()
                .copied()
                .flatten(),
            rolling(&order, order.len()).last().copied().flatten(),
            "order: {order:?}"
        );
    }
}

#[test]
fn expanding_sum_and_mean_preserve_nulls_and_min_periods() {
    let frame = df!("x" => [Some(1e16_f64), None, Some(1.0), Some(-1e16), Some(4.0)]).unwrap();

    let mut sum = ExpandingAggregator::new(&["x"], ExpandingFn::Sum).min_periods(2);
    sum.fit(frame.clone()).unwrap();
    let out = sum.transform(frame.clone()).unwrap();
    let values: Vec<Option<f64>> = out
        .column("x_expanding_sum")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .collect();
    // Row 0 is below min_periods, row 1 is null, rows 2..=4 accumulate.
    assert_eq!(values, vec![None, None, Some(1e16), Some(1.0), Some(5.0)]);

    let mut mean = ExpandingAggregator::new(&["x"], ExpandingFn::Mean).min_periods(2);
    mean.fit(frame.clone()).unwrap();
    let out = mean.transform(frame).unwrap();
    let values: Vec<Option<f64>> = out
        .column("x_expanding_mean")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(values[0], None);
    assert_eq!(values[1], None);
    assert_eq!(values[2], Some(1e16 / 2.0));
    assert_eq!(values[3], Some(1.0 / 3.0));
    assert_eq!(values[4], Some(1.25));
}

fn last(values: Vec<Option<f64>>) -> f64 {
    values.last().copied().flatten().unwrap()
}

#[test]
fn sums_and_means_are_exact_across_scales() {
    const M: f64 = f64::MAX;
    let tiny = f64::from_bits(1);
    let huge = 2f64.powi(900);
    let half = 2f64.powi(1023).next_down();
    for (values, sum) in [
        // Rescaling the overflowing total must not lose the small value.
        (vec![M, M, 1e-16, -M, -M], 1e-16),
        (vec![tiny, M, M, -M, -M], tiny),
        (vec![M, M, -M, -M, tiny], tiny),
        // One correction term is not enough for three magnitudes.
        (vec![1e100, 1e50, 1.0, -1e50, -1e100], 1.0),
        (vec![M, 1e100, 1.0, -1e100, -M], 1.0),
        // Two halves that are not huge cancel a value that is.
        (vec![huge, tiny, -huge / 2.0, -huge / 2.0], tiny),
        // The small value decides whether the total rounds to MAX or overflows.
        (vec![half, half.next_up(), -1e-300], M),
    ] {
        assert_eq!(last(rolling(&values, values.len())), sum, "{values:?}");
        assert_eq!(
            last(expanding(&values, ExpandingFn::Sum)),
            sum,
            "{values:?}"
        );
        let mean = sum / values.len() as f64;
        assert_eq!(
            last(expanding(&values, ExpandingFn::Mean)),
            mean,
            "{values:?}"
        );
    }
}

#[test]
fn an_infinity_after_an_overflowing_prefix_gives_the_same_sum_in_both() {
    // The finite values never reach infinity on their own, so there is no
    // `inf - inf` and the result is the infinity in the data.
    let values = [f64::MAX, f64::MAX, f64::NEG_INFINITY];
    assert_eq!(last(rolling(&values, 3)), f64::NEG_INFINITY);
    assert_eq!(
        last(expanding(&values, ExpandingFn::Sum)),
        f64::NEG_INFINITY
    );

    let values = [f64::INFINITY, 1.0, f64::NEG_INFINITY];
    assert!(last(rolling(&values, 3)).is_nan());
    assert!(last(expanding(&values, ExpandingFn::Sum)).is_nan());
    assert!(last(expanding(&values, ExpandingFn::Mean)).is_nan());
    let same = [f64::INFINITY, f64::INFINITY, 1.0];
    assert_eq!(last(expanding(&same, ExpandingFn::Mean)), f64::INFINITY);
}

#[test]
fn rolling_sum_of_negative_zeros_keeps_the_sign() {
    let sum = last(rolling(&[-0.0, -0.0], 2));
    assert!(sum == 0.0 && sum.is_sign_negative());
}
