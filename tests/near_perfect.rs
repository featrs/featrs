//! Regression test for gh-502: an imperfect predictor must not score infinity.
//!
//! `FRegression` used to derive the F-value from `1 - r²`. A residual small
//! enough to round the squared correlation to one made the imperfect column
//! score positive infinity, tying the exact predictor and leaving
//! `SelectKBest` to break the tie by input-column order.

use featrs::prelude::{FRegression, FitSupervised, SelectKBest, Transform};
use polars::prelude::*;

fn frame(near: &[f64], exact: &[f64], near_first: bool) -> DataFrame {
    let near = Column::from(Series::new("near".into(), near));
    let exact = Column::from(Series::new("exact".into(), exact));
    let columns = if near_first {
        vec![near, exact]
    } else {
        vec![exact, near]
    };
    DataFrame::new(columns[0].len(), columns).unwrap()
}

#[test]
fn near_perfect() {
    let y = df!("y" => [0.0_f64, 1.0, 2.0, 3.0]).unwrap();
    for noise in [0.1_f64, 1e-9] {
        for near_first in [true, false] {
            let near = [0.0_f64, 1.0 + noise, 2.0, 3.0];
            let exact = [0.0_f64, 1.0, 2.0, 3.0];
            let x = frame(&near, &exact, near_first);

            let mut selector = SelectKBest::new(1, Box::new(FRegression::new()));
            selector.fit(x.clone(), y.clone()).unwrap();

            let scores = selector.scores().unwrap();
            let near_score = scores.iter().find(|(name, _)| name == "near").unwrap().1;
            let exact_score = scores.iter().find(|(name, _)| name == "exact").unwrap().1;
            assert!(
                near_score.is_finite(),
                "noise={noise} near_first={near_first} scores={scores:?}"
            );
            assert_eq!(exact_score, f64::INFINITY, "{scores:?}");

            let selected = selector.transform(x).unwrap();
            assert_eq!(
                selected.get_column_names()[0].as_str(),
                "exact",
                "noise={noise} near_first={near_first} scores={scores:?}"
            );
        }
    }
}

#[test]
fn perfect_and_bad_predictors_keep_their_scores() {
    let y = df!("y" => [0.0_f64, 1.0, 2.0, 3.0]).unwrap();
    let perfect = df!("x" => [0.0_f64, 1.0, 2.0, 3.0]).unwrap();
    let bad = df!("x" => [5.0_f64, 0.0, 5.0, 0.0]).unwrap();

    let score = |x: DataFrame| {
        let mut selector = SelectKBest::new(1, Box::new(FRegression::new()));
        selector.fit(x, y.clone()).unwrap();
        selector.scores().unwrap()[0].1
    };

    assert_eq!(score(perfect), f64::INFINITY);
    approx::assert_relative_eq!(score(bad), 0.5, epsilon = 1e-12);
}

/// The scores of `near` and `exact`, and the column picked with `k = 1`, for
/// both column orders.
fn exact_wins(near: &[f64], exact: &[f64], target: &[f64]) {
    let y = df!("y" => target).unwrap();
    for near_first in [true, false] {
        let x = frame(near, exact, near_first);
        let mut selector = SelectKBest::new(1, Box::new(FRegression::new()));
        selector.fit(x.clone(), y.clone()).unwrap();
        for (name, score) in selector.scores().unwrap() {
            if name == "exact" {
                assert_eq!(*score, f64::INFINITY);
            } else {
                assert!(score.is_finite() && *score > 1e18, "near scored {score}");
            }
        }
        let selected = selector.transform(x).unwrap();
        assert_eq!(selected.get_column_names()[0].as_str(), "exact");
    }
}

#[test]
fn one_bit_of_noise_loses_to_the_exact_feature() {
    let target = [0.0, 1.0, 2.0];
    exact_wins(&[0.0, 1.0 + f64::EPSILON, 2.0], &target, &target);
    // At other scales and offsets too, including where products of the raw
    // values overflow or underflow.
    for scale in [2f64.powi(-600), 2f64.powi(600)] {
        let near = [0.0, (1.0 + f64::EPSILON) * scale, 2.0 * scale];
        exact_wins(&near, &target.map(|v| v * scale), &target);
    }
    let shifted = [1e15, 1e15 + 1.0, 1e15 + 2.0];
    exact_wins(&[0.0, 1.0 + f64::EPSILON, 2.0], &shifted, &target);
}

#[test]
fn an_exact_feature_with_many_rows_scores_infinity() {
    // The mean of many rows is rounded, which leaves small residuals even for
    // an exact fit.
    let target: Vec<f64> = (0..10_007).map(|i| f64::from(i) * 0.5 - 7.0).collect();
    let exact: Vec<f64> = target.iter().map(|v| v * -4.0 + 3.0).collect();
    let mut near = exact.clone();
    near[5_000] += 1e-7;
    exact_wins(&near, &exact, &target);
}
