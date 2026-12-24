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
