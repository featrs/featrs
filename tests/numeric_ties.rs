use featrs::feature_selection::select_kbest::ScoreFunction;
use featrs::prelude::{FitSupervised, SelectKBest, Transform};
use polars::prelude::*;

struct Scores(f64, bool);

impl ScoreFunction for Scores {
    fn score(&self, _: &DataFrame, _: &Column) -> featrs::traits::Result<Vec<(String, f64)>> {
        let mut scores = vec![("first".into(), self.0), ("second".into(), self.0.abs())];
        if self.1 {
            scores.reverse();
        }
        Ok(scores)
    }
}

#[test]
fn numeric_ties() {
    let x = df!("first" => [0.0_f64, 1.0], "second" => [2.0_f64, 3.0]).unwrap();
    let y = df!("y" => [0.0_f64, 1.0]).unwrap();
    let mut winners = Vec::new();
    for (score, rev) in [(1.0, false), (1.0, true), (-0.0, false)] {
        let mut s = SelectKBest::new(1, Box::new(Scores(score, rev)));
        s.fit(x.clone(), y.clone()).unwrap();
        let out = s.transform(x.clone()).unwrap();
        winners.push(out.get_column_names()[0].to_string());
    }
    assert_eq!(winners, ["first"; 3]);
}
