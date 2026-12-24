//! Batched fitting (`FitPartial`) of `SimpleImputer`, `TargetEncoder` and
//! `LeaveOneOutEncoder` gives the parameters `fit` computes on the
//! concatenated batches (issue #80).

use featrs::prelude::*;
use featrs::preprocessing::imputer::{SimpleImputer, Strategy};
use polars::prelude::*;

fn concat(frames: &[DataFrame]) -> DataFrame {
    let mut whole = frames[0].clone();
    for frame in &frames[1..] {
        whole.vstack_mut(frame).unwrap();
    }
    whole
}

fn f64_bits(df: &DataFrame, name: &str) -> Vec<Option<u64>> {
    df.column(name)
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .map(|v| v.map(f64::to_bits))
        .collect()
}

fn f64_values(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
    df.column(name).unwrap().f64().unwrap().iter().collect()
}

/// The error category and message of a result, with the name of the
/// failing method normalised so `fit` and `finalize_fit` can be compared.
fn error_of<T>(result: featrs::traits::Result<T>) -> (&'static str, String) {
    let (kind, message) = error_parts(result);
    (kind, message.replace(".finalize_fit:", ".fit:"))
}

fn error_parts<T>(result: featrs::traits::Result<T>) -> (&'static str, String) {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(featrs::traits::Error::InvalidInput(m)) => ("InvalidInput", m),
        Err(featrs::traits::Error::Computation(m)) => ("Computation", m),
        Err(featrs::traits::Error::NotFitted(m)) => ("NotFitted", m),
    }
}

// ---------------------------------------------------------------------------
// SimpleImputer
// ---------------------------------------------------------------------------

/// `a` has nulls and `NaN`s, `b` has none, `c` is mostly missing.
fn imputer_frame(rows: usize) -> DataFrame {
    let a: Vec<Option<f64>> = (0..rows)
        .map(|i| match i % 7 {
            2 => None,
            5 => Some(f64::NAN),
            _ => Some(((i * 31) % 13) as f64 * 0.5 - 2.0),
        })
        .collect();
    let b: Vec<f64> = (0..rows).map(|i| (i % 4) as f64).collect();
    let c: Vec<Option<f64>> = (0..rows)
        .map(|i| (i % 5 == 0).then_some(((i * 17) % 11) as f64))
        .collect();
    let label: Vec<String> = (0..rows).map(|i| format!("l{}", i % 3)).collect();
    df!("a" => a, "b" => b, "c" => c, "label" => label).unwrap()
}

fn split(df: &DataFrame, sizes: &[i64]) -> Vec<DataFrame> {
    let mut offset = 0;
    sizes
        .iter()
        .map(|&len| {
            let part = df.slice(offset, len as usize);
            offset += len;
            part
        })
        .collect()
}

fn fit_batches_of(strategy: Strategy, batches: &[DataFrame]) -> SimpleImputer {
    let mut imp = SimpleImputer::new(strategy);
    imp.fit_batches(batches.iter().cloned()).unwrap();
    imp
}

fn assert_same_transform(streamed: &SimpleImputer, eager: &SimpleImputer, frame: &DataFrame) {
    let got = streamed.transform(frame.clone()).unwrap();
    let want = eager.transform(frame.clone()).unwrap();
    for name in ["a", "b", "c"] {
        assert_eq!(f64_bits(&got, name), f64_bits(&want, name), "{name}");
    }
}

#[test]
fn imputer_streamed_fit_equals_fit_on_the_concatenation() {
    let whole = imputer_frame(100);
    let batches = split(&whole, &[17, 1, 40, 42]);
    for strategy in [
        Strategy::Mean,
        Strategy::MostFrequent,
        Strategy::Constant(-1.5),
    ] {
        let mut eager = SimpleImputer::new(strategy);
        eager.fit(whole.clone()).unwrap();
        let streamed = fit_batches_of(strategy, &batches);
        assert_same_transform(&streamed, &eager, &whole);

        // A permutation of the batches: the values are multiples of 0.5, so
        // every sum is exact and the order cannot matter.
        let mut shuffled = batches.clone();
        shuffled.reverse();
        shuffled.swap(0, 2);
        let streamed = fit_batches_of(strategy, &shuffled);
        assert_same_transform(&streamed, &eager, &whole);
    }
}

#[test]
fn imputer_mean_is_the_sequential_sum_of_fit_on_arbitrary_values() {
    // Values whose sum rounds: in row order the running sum is the sum `fit`
    // computes, bit for bit.
    let values: Vec<Option<f64>> = (0..500)
        .map(|i| (i % 9 != 4).then_some((i as f64 * 0.1).sin() * 1e3 + 0.1))
        .collect();
    let whole = df!("x" => values).unwrap();
    let mut eager = SimpleImputer::mean();
    eager.fit(whole.clone()).unwrap();
    let streamed = fit_batches_of(Strategy::Mean, &split(&whole, &[3, 100, 0, 250, 147]));
    let probe = df!("x" => [None::<f64>]).unwrap();
    assert_eq!(
        f64_bits(&streamed.transform(probe.clone()).unwrap(), "x"),
        f64_bits(&eager.transform(probe).unwrap(), "x")
    );
}

#[test]
fn imputer_columns_without_missing_cells_are_filled_later() {
    // `b` never has a missing cell at fit, and still gets a fill value (#202).
    let whole = imputer_frame(40);
    let probe = df!("a" => [None::<f64>], "b" => [None::<f64>], "c" => [None::<f64>]).unwrap();
    for strategy in [Strategy::Mean, Strategy::MostFrequent] {
        let streamed = fit_batches_of(strategy, &split(&whole, &[10, 30]));
        let mut eager = SimpleImputer::new(strategy);
        eager.fit(whole.clone()).unwrap();
        assert_same_transform(&streamed, &eager, &probe);
        let filled = streamed.transform(probe.clone()).unwrap();
        assert_eq!(filled.column("b").unwrap().null_count(), 0);
    }
}

#[test]
fn imputer_a_complete_column_with_an_infinite_mean_defers_the_error() {
    let whole = df!("x" => [1.0, f64::INFINITY, 2.0]).unwrap();
    let mut eager = SimpleImputer::mean();
    eager.fit(whole.clone()).unwrap();
    let streamed = fit_batches_of(Strategy::Mean, &split(&whole, &[1, 2]));
    let probe = df!("x" => [None::<f64>]).unwrap();
    for imputer in [&eager, &streamed] {
        let same = imputer.transform(whole.clone()).unwrap();
        assert_eq!(f64_bits(&same, "x"), f64_bits(&whole, "x"));
        assert!(imputer.feature_names_out(&["y".into()]).is_err());
    }
    assert_eq!(
        error_of(streamed.transform(probe.clone()).map(|_| ())),
        error_of(eager.transform(probe).map(|_| ()))
    );
}

#[test]
fn imputer_a_column_missing_only_in_a_later_batch_is_filled() {
    let first = df!("x" => [1.0, 2.0]).unwrap();
    let second = df!("x" => [Some(3.0), None]).unwrap();
    let whole = concat(&[first.clone(), second.clone()]);
    let mut eager = SimpleImputer::mean();
    eager.fit(whole).unwrap();
    let streamed = fit_batches_of(Strategy::Mean, &[first, second]);
    let probe = df!("x" => [None::<f64>]).unwrap();
    assert_eq!(
        f64_values(&streamed.transform(probe.clone()).unwrap(), "x"),
        f64_values(&eager.transform(probe).unwrap(), "x")
    );
}

#[test]
fn imputer_most_frequent_ties_and_signed_zeros_match_fit() {
    let cases: Vec<Vec<Option<f64>>> = vec![
        // A tie on the smallest value.
        vec![Some(2.0), Some(1.0), Some(2.0), Some(1.0), None],
        // A tie among negatives.
        vec![Some(-1.0), Some(-5.0), Some(-1.0), Some(-5.0), None],
        // Both zeros share a count, and a +0.0 makes the fill +0.0.
        vec![
            Some(-0.0),
            Some(-0.0),
            Some(0.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(0.0),
            None,
        ],
        // Only -0.0 observed: the fill keeps the sign.
        vec![Some(-0.0), Some(-0.0), Some(-0.0), None],
        // Merged zero ties 1.0.
        vec![Some(-0.0), Some(0.0), Some(1.0), Some(1.0), None],
        // Infinities are values, not missing.
        vec![
            Some(f64::INFINITY),
            Some(f64::INFINITY),
            Some(1.0),
            Some(f64::NAN),
            None,
        ],
    ];
    for values in cases {
        let whole = df!("x" => values.clone()).unwrap();
        let mut eager = SimpleImputer::most_frequent();
        eager.fit(whole.clone()).unwrap();
        for sizes in [
            vec![1, values.len() as i64 - 1],
            vec![2, 0, values.len() as i64 - 2],
        ] {
            let streamed = fit_batches_of(Strategy::MostFrequent, &split(&whole, &sizes));
            let probe = df!("x" => [None::<f64>]).unwrap();
            assert_eq!(
                f64_bits(&streamed.transform(probe.clone()).unwrap(), "x"),
                f64_bits(&eager.transform(probe).unwrap(), "x"),
                "{values:?} split {sizes:?}"
            );
        }
    }
}

#[test]
fn imputer_mean_of_negative_zero_keeps_its_sign() {
    let whole = df!("x" => [Some(-0.0), None]).unwrap();
    let mut eager = SimpleImputer::mean();
    eager.fit(whole.clone()).unwrap();
    let streamed = fit_batches_of(Strategy::Mean, &split(&whole, &[1, 1]));
    let probe = df!("x" => [None::<f64>]).unwrap();
    assert_eq!(
        f64_bits(&streamed.transform(probe.clone()).unwrap(), "x"),
        f64_bits(&eager.transform(probe).unwrap(), "x")
    );
}

#[test]
fn imputer_finalize_errors_match_fit() {
    let frames = [
        // All null.
        df!("x" => [None::<f64>, None]).unwrap(),
        // All NaN.
        df!("x" => [f64::NAN, f64::NAN]).unwrap(),
        // Null and NaN.
        df!("x" => [Some(f64::NAN), None]).unwrap(),
        // The mean overflows.
        df!("x" => [Some(1.7e308), Some(1.7e308), None]).unwrap(),
        // An infinity makes the mean infinite.
        df!("x" => [Some(1.0), Some(f64::INFINITY), None]).unwrap(),
        // Opposite infinities make the mean NaN.
        df!("x" => [Some(f64::NEG_INFINITY), Some(f64::INFINITY), None]).unwrap(),
    ];
    for strategy in [Strategy::Mean, Strategy::MostFrequent] {
        for whole in &frames {
            let mut eager = SimpleImputer::new(strategy);
            let want = eager.fit(whole.clone());
            let streamed = {
                let mut imp = SimpleImputer::new(strategy);
                let sizes = [1, whole.height() as i64 - 1];
                imp.fit_batches(split(whole, &sizes))
            };
            match (want, streamed) {
                (Ok(()), Ok(())) => {}
                (want, got) => assert_eq!(error_of(got), error_of(want), "{strategy:?}"),
            }
        }
    }
}

#[test]
fn imputer_constant_fills_an_all_missing_column() {
    let whole = df!("x" => [None::<f64>, None]).unwrap();
    let mut eager = SimpleImputer::constant(7.0);
    eager.fit(whole.clone()).unwrap();
    let streamed = fit_batches_of(Strategy::Constant(7.0), &split(&whole, &[1, 1]));
    assert_eq!(
        f64_values(&streamed.transform(whole.clone()).unwrap(), "x"),
        f64_values(&eager.transform(whole).unwrap(), "x")
    );
}

#[test]
fn imputer_empty_batches_are_skipped() {
    let whole = imputer_frame(30);
    let mut eager = SimpleImputer::mean();
    eager.fit(whole.clone()).unwrap();

    let mut imp = SimpleImputer::mean();
    // An empty frame, and an empty frame of the same schema, before and
    // between batches.
    imp.partial_fit(DataFrame::empty()).unwrap();
    imp.partial_fit(whole.head(Some(0))).unwrap();
    imp.partial_fit(whole.slice(0, 10)).unwrap();
    imp.partial_fit(DataFrame::empty()).unwrap();
    imp.partial_fit(whole.slice(10, 20)).unwrap();
    imp.finalize_fit().unwrap();
    assert_same_transform(&imp, &eager, &whole);
}

#[test]
fn imputer_a_differing_batch_is_rejected_without_changing_the_fit() {
    let whole = imputer_frame(30);
    let mut eager = SimpleImputer::mean();
    eager.fit(whole.clone()).unwrap();

    let mut imp = SimpleImputer::mean();
    imp.partial_fit(whole.slice(0, 15)).unwrap();
    let mut retyped = whole.slice(15, 5);
    retyped
        .with_column(Column::new("a".into(), [1_i64; 5]))
        .unwrap();
    let mut extra = whole.slice(15, 5);
    extra
        .with_column(Column::new("extra".into(), [1.0_f64; 5]))
        .unwrap();
    let bad = [whole.slice(15, 5).drop("a").unwrap(), retyped, extra];
    for batch in bad {
        let (kind, _) = error_of(imp.partial_fit(batch));
        assert_eq!(kind, "InvalidInput");
    }
    imp.partial_fit(whole.slice(15, 15)).unwrap();
    imp.finalize_fit().unwrap();
    assert_same_transform(&imp, &eager, &whole);

    // The first batch must hold a Float64 column.
    let mut imp = SimpleImputer::mean();
    let strings = df!("s" => ["a"]).unwrap();
    let (kind, message) = error_of(imp.partial_fit(strings));
    assert_eq!(kind, "InvalidInput");
    assert!(message.contains("no Float64 columns"), "{message}");
    assert_eq!(error_of(imp.finalize_fit()).0, "InvalidInput");
}

#[test]
fn imputer_finalize_without_rows_is_an_error() {
    let mut imp = SimpleImputer::mean();
    let (kind, message) = error_of(imp.finalize_fit());
    assert_eq!(kind, "InvalidInput");
    assert!(message.contains("no batch with rows"), "{message}");
    imp.partial_fit(DataFrame::empty()).unwrap();
    assert_eq!(error_of(imp.finalize_fit()).0, "InvalidInput");
}

#[test]
fn imputer_fit_state_follows_the_batches() {
    let whole = imputer_frame(30);
    let mut imp = SimpleImputer::mean();
    imp.fit(whole.clone()).unwrap();
    // A new batch drops the fitted parameters.
    imp.partial_fit(whole.slice(0, 10)).unwrap();
    assert_eq!(error_of(imp.transform(whole.clone())).0, "NotFitted");
    // A failed finalize keeps the batches: an all-null column that gets a
    // value in a later batch is fitted then.
    let mut imp = SimpleImputer::mean();
    imp.partial_fit(df!("x" => [None::<f64>, None]).unwrap())
        .unwrap();
    assert_eq!(error_of(imp.finalize_fit()).0, "Computation");
    assert_eq!(error_of(imp.transform(whole.clone())).0, "NotFitted");
    imp.partial_fit(df!("x" => [4.0]).unwrap()).unwrap();
    imp.finalize_fit().unwrap();
    let out = imp.transform(df!("x" => [None::<f64>]).unwrap()).unwrap();
    assert_eq!(f64_values(&out, "x"), [Some(4.0)]);
    // More batches continue from the ones seen; a reset starts over.
    imp.partial_fit(df!("x" => [None::<f64>, Some(8.0)]).unwrap())
        .unwrap();
    imp.finalize_fit().unwrap();
    let out = imp.transform(df!("x" => [None::<f64>]).unwrap()).unwrap();
    assert_eq!(f64_values(&out, "x"), [Some(6.0)]);
    imp.reset_partial_fit();
    assert_eq!(error_of(imp.finalize_fit()).0, "InvalidInput");
    // `fit` also drops the batches.
    imp.partial_fit(df!("x" => [None::<f64>, Some(100.0)]).unwrap())
        .unwrap();
    imp.fit(df!("x" => [None::<f64>, Some(2.0)]).unwrap())
        .unwrap();
    assert_eq!(error_of(imp.finalize_fit()).0, "InvalidInput");
}

#[cfg(feature = "quantiles")]
mod median {
    use super::*;

    fn fill_of(imp: &SimpleImputer) -> f64 {
        let out = imp.transform(df!("x" => [None::<f64>]).unwrap()).unwrap();
        f64_values(&out, "x")[0].unwrap()
    }

    #[test]
    fn small_inputs_give_the_exact_median() {
        for values in [
            vec![Some(1.0), Some(3.0), Some(2.0), None],
            vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0), None],
            vec![Some(5.0), Some(f64::NAN), None],
            vec![Some(-3.0), Some(7.0), Some(7.0), Some(7.0), Some(0.5), None],
        ] {
            let whole = df!("x" => values.clone()).unwrap();
            let mut eager = SimpleImputer::median();
            eager.fit(whole.clone()).unwrap();
            let mut streamed = SimpleImputer::median();
            streamed
                .fit_batches(split(&whole, &[1, values.len() as i64 - 1]))
                .unwrap();
            assert_eq!(fill_of(&streamed), fill_of(&eager), "{values:?}");
        }
    }

    #[test]
    fn large_inputs_are_close_to_the_median() {
        let values: Vec<Option<f64>> = (0..20_000)
            .map(|i| (i % 10 != 3).then_some(((i * 7_919) % 20_011) as f64))
            .collect();
        let whole = df!("x" => values).unwrap();
        let mut eager = SimpleImputer::median();
        eager.fit(whole.clone()).unwrap();
        let mut streamed = SimpleImputer::median();
        streamed
            .fit_batches(split(&whole, &[5_000, 5_000, 5_000, 5_000]))
            .unwrap();
        let (got, want) = (fill_of(&streamed), fill_of(&eager));
        // The values span 20011, so one percent of the rank is 200.
        assert!((got - want).abs() < 200.0, "{got} vs {want}");
    }

    #[test]
    fn infinities_count_by_rank() {
        // The middle values are finite, so the median is finite.
        let values = [
            Some(f64::NEG_INFINITY),
            Some(1.0),
            Some(2.0),
            Some(3.0),
            Some(4.0),
            Some(5.0),
            None,
        ];
        let whole = df!("x" => values).unwrap();
        let mut eager = SimpleImputer::median();
        eager.fit(whole.clone()).unwrap();
        let mut streamed = SimpleImputer::median();
        streamed.fit_batches(split(&whole, &[3, 4])).unwrap();
        assert!((fill_of(&streamed) - fill_of(&eager)).abs() < 0.5);

        // An infinite middle value is rejected, as `fit` rejects it.
        let whole =
            df!("x" => [Some(f64::INFINITY), Some(f64::INFINITY), Some(1.0), None]).unwrap();
        let want = SimpleImputer::median().fit(whole.clone());
        let mut streamed = SimpleImputer::median();
        let got = streamed.fit_batches(split(&whole, &[2, 2]));
        assert_eq!(error_of(got), error_of(want));
    }

    #[test]
    fn all_missing_columns_are_rejected_as_fit_rejects_them() {
        let whole = df!("x" => [None::<f64>, Some(f64::NAN)]).unwrap();
        let want = SimpleImputer::median().fit(whole.clone());
        let mut streamed = SimpleImputer::median();
        let got = streamed.fit_batches(split(&whole, &[1, 1]));
        assert_eq!(error_of(got), error_of(want));
    }
}

#[cfg(not(feature = "quantiles"))]
#[test]
fn imputer_median_needs_the_quantiles_feature() {
    let mut imp = SimpleImputer::median();
    let (kind, message) = error_of(imp.partial_fit(df!("x" => [Some(1.0), None]).unwrap()));
    assert_eq!(kind, "InvalidInput");
    assert!(message.contains("quantiles"), "{message}");
    assert_eq!(error_of(imp.finalize_fit()).0, "InvalidInput");
}

// ---------------------------------------------------------------------------
// TargetEncoder and LeaveOneOutEncoder
// ---------------------------------------------------------------------------

/// Two String columns with nulls, and targets with nulls, `NaN` and `Inf`.
fn supervised_rows(rows: usize) -> (DataFrame, DataFrame) {
    let c1: Vec<Option<String>> = (0..rows)
        .map(|i| (i % 11 != 4).then(|| format!("a{}", (i * 5) % 7)))
        .collect();
    let c2: Vec<Option<String>> = (0..rows)
        .map(|i| (i % 13 != 6).then(|| format!("b{}", (i * 3) % 5)))
        .collect();
    let num: Vec<f64> = (0..rows).map(|i| i as f64).collect();
    let y: Vec<Option<f64>> = (0..rows)
        .map(|i| match i % 17 {
            3 => None,
            8 => Some(f64::NAN),
            12 => Some(f64::INFINITY),
            _ => Some(((i * 31) % 23) as f64 * 0.25),
        })
        .collect();
    (
        df!("c1" => c1, "num" => num, "c2" => c2).unwrap(),
        df!("y" => y).unwrap(),
    )
}

fn split_supervised(x: &DataFrame, y: &DataFrame, sizes: &[i64]) -> Vec<(DataFrame, DataFrame)> {
    split(x, sizes).into_iter().zip(split(y, sizes)).collect()
}

/// A frame with every category of `supervised_rows`, an unseen one and nulls.
fn probe() -> DataFrame {
    let c1: Vec<Option<String>> = (0..9)
        .map(|i| {
            (i != 7).then(|| {
                if i == 8 {
                    "unseen".to_owned()
                } else {
                    format!("a{i}")
                }
            })
        })
        .collect();
    let c2: Vec<Option<String>> = (0..9)
        .map(|i| {
            (i != 2).then(|| {
                if i == 8 {
                    "unseen".to_owned()
                } else {
                    format!("b{}", i % 5)
                }
            })
        })
        .collect();
    df!("c1" => c1, "num" => [0.0; 9], "c2" => c2).unwrap()
}

fn assert_same_encoding(got: &DataFrame, want: &DataFrame, rel: f64) {
    for name in ["c1", "c2"] {
        for (g, w) in f64_values(got, name)
            .into_iter()
            .zip(f64_values(want, name))
        {
            match (g, w) {
                (Some(g), Some(w)) if rel == 0.0 => assert_eq!(g.to_bits(), w.to_bits(), "{name}"),
                (Some(g), Some(w)) => {
                    assert!(
                        (g - w).abs() <= rel * w.abs().max(1.0),
                        "{name}: {g} vs {w}"
                    )
                }
                (g, w) => assert_eq!(g, w, "{name}"),
            }
        }
    }
    assert!(
        got.column("num")
            .unwrap()
            .equals(want.column("num").unwrap())
    );
}

fn target_encoder(alpha: f64) -> TargetEncoder {
    TargetEncoder::new().alpha(alpha)
}

fn loo_encoder(alpha: f64) -> LeaveOneOutEncoder {
    LeaveOneOutEncoder::new().alpha(alpha)
}

#[test]
fn target_encoder_streamed_fit_equals_fit_on_the_concatenation() {
    let (x, y) = supervised_rows(200);
    let batches = split_supervised(&x, &y, &[33, 1, 100, 66]);
    for alpha in [0.0, 1.0, 7.5] {
        let mut eager = target_encoder(alpha);
        eager.fit(x.clone(), y.clone()).unwrap();
        let want = eager.transform(probe()).unwrap();

        let mut streamed = target_encoder(alpha);
        streamed.fit_batches(batches.clone()).unwrap();
        assert_same_encoding(&streamed.transform(probe()).unwrap(), &want, 0.0);

        // Another order of the batches gives the same sums up to rounding.
        let mut shuffled = batches.clone();
        shuffled.reverse();
        let mut streamed = target_encoder(alpha);
        streamed.fit_batches(shuffled).unwrap();
        assert_same_encoding(&streamed.transform(probe()).unwrap(), &want, 1e-12);
    }
}

#[test]
fn target_encoder_large_targets_match_fit() {
    let n = 40;
    let cat: Vec<String> = (0..n).map(|i| format!("k{}", i % 3)).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| match i % 4 {
            0 => f64::MAX,
            1 => -f64::MAX,
            2 => f64::MAX / 3.0,
            _ => 1e-300,
        })
        .collect();
    let x = df!("c1" => cat, "c2" => ["z"; 40]).unwrap();
    let y = df!("y" => y).unwrap();
    let probe = df!("c1" => ["k0", "k1", "k2", "new"], "c2" => ["z", "z", "q", "z"]).unwrap();
    for alpha in [0.0, 2.0] {
        let mut eager = target_encoder(alpha);
        eager.fit(x.clone(), y.clone()).unwrap();
        let want = eager.transform(probe.clone()).unwrap();
        let mut streamed = target_encoder(alpha);
        streamed
            .fit_batches(split_supervised(&x, &y, &[7, 13, 20]))
            .unwrap();
        let got = streamed.transform(probe.clone()).unwrap();
        for name in ["c1", "c2"] {
            for (g, w) in f64_values(&got, name)
                .into_iter()
                .zip(f64_values(&want, name))
            {
                let (g, w) = (g.unwrap(), w.unwrap());
                assert!(g.is_finite());
                assert!((g - w).abs() <= 1e-12 * w.abs().max(1e-300), "{g} vs {w}");
            }
        }
    }
}

#[test]
fn target_encoder_edge_cases_match_fit() {
    // Null and non-finite targets, a category seen only with unusable
    // targets, and a null category.
    let x = df!("c1" => [Some("a"), Some("a"), None, Some("b"), Some("c"), Some("c"), Some("d")])
        .unwrap();
    let y = df!("y" => [Some(1.0), None, Some(5.0), Some(f64::NAN), Some(4.0), Some(f64::NEG_INFINITY), Some(2.0)])
        .unwrap();
    for alpha in [0.0, 1.0] {
        let mut eager = target_encoder(alpha);
        eager.fit(x.clone(), y.clone()).unwrap();
        let mut streamed = target_encoder(alpha);
        streamed
            .fit_batches(split_supervised(&x, &y, &[2, 3, 2]))
            .unwrap();
        let probe =
            df!("c1" => [Some("a"), Some("b"), Some("c"), Some("d"), None, Some("e")]).unwrap();
        let want = eager.transform(probe.clone()).unwrap();
        let got = streamed.transform(probe).unwrap();
        assert_eq!(f64_bits(&got, "c1"), f64_bits(&want, "c1"), "alpha {alpha}");
    }
}

#[test]
fn target_encoder_finalize_errors_match_fit() {
    let cases: Vec<(DataFrame, DataFrame)> = vec![
        // No usable target.
        (
            df!("c" => ["a", "b"]).unwrap(),
            df!("y" => [None::<f64>, Some(f64::NAN)]).unwrap(),
        ),
        // No category with a usable target.
        (
            df!("c" => [Some("a"), None]).unwrap(),
            df!("y" => [None::<f64>, Some(1.0)]).unwrap(),
        ),
    ];
    for (x, y) in cases {
        let want = target_encoder(1.0).fit(x.clone(), y.clone());
        let mut streamed = target_encoder(1.0);
        let got = streamed.fit_batches(split_supervised(&x, &y, &[1, 1]));
        assert_eq!(error_of(got), error_of(want));
    }
}

/// The checks that `TargetEncoder` and `LeaveOneOutEncoder` share.
macro_rules! supervised_batch_tests {
    ($mod_name:ident, $make:ident) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn empty_batches_are_skipped() {
                let (x, y) = supervised_rows(60);
                let mut enc = $make(1.0);
                enc.partial_fit((DataFrame::empty(), DataFrame::empty()))
                    .unwrap();
                enc.partial_fit((x.head(Some(0)), y.head(Some(0)))).unwrap();
                enc.partial_fit((x.slice(0, 25), y.slice(0, 25))).unwrap();
                enc.partial_fit((DataFrame::empty(), DataFrame::empty()))
                    .unwrap();
                enc.partial_fit((x.slice(25, 35), y.slice(25, 35))).unwrap();
                enc.finalize_fit().unwrap();
                let mut eager = $make(1.0);
                eager.fit(x, y).unwrap();
                let got = enc.transform_probe();
                assert_eq!(got, eager.transform_probe());
            }

            #[test]
            fn differing_batches_are_rejected_without_changing_the_fit() {
                let (x, y) = supervised_rows(60);
                let mut enc = $make(1.0);
                enc.partial_fit((x.slice(0, 30), y.slice(0, 30))).unwrap();
                let (bx, by) = (x.slice(30, 5), y.slice(30, 5));
                let mut retyped = bx.clone();
                retyped
                    .with_column(Column::new("c2".into(), [1_i64; 5]))
                    .unwrap();
                let mut extra = bx.clone();
                extra
                    .with_column(Column::new("extra".into(), ["s"; 5]))
                    .unwrap();
                let two_targets = by.clone().hstack(&[Column::new("y2".into(), [1.0; 5])]).unwrap();
                let bad: Vec<(DataFrame, DataFrame)> = vec![
                    // A tracked column is missing.
                    (bx.drop("c2").unwrap(), by.clone()),
                    // A tracked column has another dtype.
                    (retyped, by.clone()),
                    // An untracked String column.
                    (extra, by.clone()),
                    // A target with two columns, with other rows, and not Float64.
                    (bx.clone(), two_targets),
                    (bx.clone(), by.head(Some(4))),
                    (
                        bx.clone(),
                        df!("y" => ["a", "b", "c", "d", "e"]).unwrap(),
                    ),
                    // Rows in the features, none in the target.
                    (bx.clone(), by.head(Some(0))),
                ];
                for batch in bad {
                    assert_eq!(error_of(enc.partial_fit(batch)).0, "InvalidInput");
                }
                enc.partial_fit((x.slice(30, 30), y.slice(30, 30))).unwrap();
                enc.finalize_fit().unwrap();
                let mut eager = $make(1.0);
                eager.fit(x, y).unwrap();
                assert_eq!(enc.transform_probe(), eager.transform_probe());
            }

            #[test]
            fn first_batch_without_string_columns_is_rejected() {
                let mut enc = $make(1.0);
                let batch = (df!("n" => [1.0, 2.0]).unwrap(), df!("y" => [1.0, 2.0]).unwrap());
                let (kind, message) = error_of(enc.partial_fit(batch));
                assert_eq!(kind, "InvalidInput");
                assert!(message.contains("no String columns"), "{message}");
                assert_eq!(error_of(enc.finalize_fit()).0, "InvalidInput");
            }

            #[test]
            fn finalize_without_rows_is_an_error() {
                let mut enc = $make(1.0);
                let (kind, message) = error_of(enc.finalize_fit());
                assert_eq!(kind, "InvalidInput");
                assert!(message.contains("no batch with rows"), "{message}");
                enc.partial_fit((DataFrame::empty(), DataFrame::empty()))
                    .unwrap();
                assert_eq!(error_of(enc.finalize_fit()).0, "InvalidInput");
            }

            #[test]
            fn invalid_alpha_is_rejected() {
                let (x, y) = supervised_rows(10);
                for alpha in [-1.0, f64::NAN, f64::INFINITY] {
                    let mut enc = $make(alpha);
                    let got = error_of(enc.partial_fit((x.clone(), y.clone())));
                    let want = error_of($make(alpha).fit(x.clone(), y.clone()));
                    assert_eq!(got, want);
                    assert_eq!(error_of(enc.finalize_fit()), want);
                }
            }

            #[test]
            fn unusable_targets_fail_like_fit_and_keep_the_batches() {
                let (x, _) = supervised_rows(10);
                let nulls = df!("y" => vec![None::<f64>; 10]).unwrap();
                let want = error_of($make(1.0).fit(x.clone(), nulls.clone()));
                let mut enc = $make(1.0);
                enc.partial_fit((x.clone(), nulls)).unwrap();
                let got = error_of(enc.finalize_fit());
                assert_eq!(got.0, want.0);
                // More batches rescue the fit.
                let (x2, y2) = supervised_rows(40);
                enc.partial_fit((x2.clone(), y2.clone())).unwrap();
                enc.finalize_fit().unwrap();
                assert!(!enc.is_unfitted());
            }

            #[test]
            fn fit_state_follows_the_batches() {
                let (x, y) = supervised_rows(40);
                let mut enc = $make(1.0);
                enc.fit(x.clone(), y.clone()).unwrap();
                // A new batch drops the fitted parameters.
                enc.partial_fit((x.clone(), y.clone())).unwrap();
                assert!(enc.is_unfitted());
                enc.finalize_fit().unwrap();
                assert!(!enc.is_unfitted());
                // A reset drops everything.
                enc.reset_partial_fit();
                assert!(enc.is_unfitted());
                assert_eq!(error_of(enc.finalize_fit()).0, "InvalidInput");
                // `fit` drops the batches.
                enc.partial_fit((x.clone(), y.clone())).unwrap();
                enc.fit(x.slice(0, 5), y.slice(0, 5)).unwrap();
                assert_eq!(error_of(enc.finalize_fit()).0, "InvalidInput");
            }

            #[test]
            fn alpha_set_mid_stream_keeps_the_batches() {
                let (x, y) = supervised_rows(40);
                let mut enc = $make(1.0);
                enc.partial_fit((x.slice(0, 20), y.slice(0, 20))).unwrap();
                let mut enc = enc.alpha(3.0);
                enc.partial_fit((x.slice(20, 20), y.slice(20, 20))).unwrap();
                enc.finalize_fit().unwrap();
                let mut eager = $make(3.0);
                eager.fit(x, y).unwrap();
                assert_eq!(enc.transform_probe(), eager.transform_probe());
                // Setting alpha after the fit clears it.
                let enc = enc.alpha(2.0);
                assert!(enc.is_unfitted());
            }
        }
    };
}

/// What the shared tests need of an encoder: a deterministic probe encoding
/// that does not depend on whether `fit` or `partial_fit` produced it.
trait Probe {
    fn transform_probe(&self) -> Vec<Vec<Option<u64>>>;
    fn is_unfitted(&self) -> bool;
}

impl Probe for TargetEncoder {
    fn transform_probe(&self) -> Vec<Vec<Option<u64>>> {
        let out = self.transform(probe()).unwrap();
        ["c1", "c2"].map(|name| f64_bits(&out, name)).to_vec()
    }
    fn is_unfitted(&self) -> bool {
        self.transform(probe()).is_err()
    }
}

impl Probe for LeaveOneOutEncoder {
    fn transform_probe(&self) -> Vec<Vec<Option<u64>>> {
        let out = self.transform_unseen(probe()).unwrap();
        ["c1", "c2"].map(|name| f64_bits(&out, name)).to_vec()
    }
    fn is_unfitted(&self) -> bool {
        self.transform_unseen(probe()).is_err()
    }
}

supervised_batch_tests!(target_encoder_batches, target_encoder);
supervised_batch_tests!(loo_encoder_batches, loo_encoder);

#[test]
fn loo_streamed_fit_equals_fit_on_the_concatenation() {
    let (x, y) = supervised_rows(200);
    let batches = split_supervised(&x, &y, &[33, 1, 100, 66]);
    for alpha in [0.0, 1.0, 7.5] {
        let mut eager = loo_encoder(alpha);
        eager.fit(x.clone(), y.clone()).unwrap();
        let want = eager.transform_unseen(probe()).unwrap();

        let mut streamed = loo_encoder(alpha);
        streamed.fit_batches(batches.clone()).unwrap();
        assert_same_encoding(&streamed.transform_unseen(probe()).unwrap(), &want, 0.0);

        let mut shuffled = batches.clone();
        shuffled.reverse();
        let mut streamed = loo_encoder(alpha);
        streamed.fit_batches(shuffled).unwrap();
        assert_same_encoding(&streamed.transform_unseen(probe()).unwrap(), &want, 1e-12);
    }
}

#[test]
fn loo_extreme_targets_match_fit() {
    // Opposite-sign extremes cancel in the running mean without overflow.
    let x = df!("c" => ["a", "a", "b", "b", "a", "c"]).unwrap();
    let y = df!("y" => [f64::MAX, -f64::MAX, f64::MAX, f64::MAX, 1.0, -f64::MAX]).unwrap();
    let probe = df!("c" => ["a", "b", "c", "d"]).unwrap();
    for alpha in [0.0, 3.0] {
        let mut eager = loo_encoder(alpha);
        eager.fit(x.clone(), y.clone()).unwrap();
        let mut streamed = loo_encoder(alpha);
        streamed
            .fit_batches(split_supervised(&x, &y, &[1, 2, 3]))
            .unwrap();
        assert_eq!(
            f64_bits(&streamed.transform_unseen(probe.clone()).unwrap(), "c"),
            f64_bits(&eager.transform_unseen(probe.clone()).unwrap(), "c")
        );
    }
}

#[test]
fn loo_edge_cases_match_fit() {
    // A column with no usable target still has an (empty) encoding, and so
    // does a singleton category.
    let x =
        df!("c1" => [Some("a"), Some("a"), None, Some("b")], "c2" => ["x", "y", "z", "w"]).unwrap();
    let y = df!("y" => [Some(1.0), Some(f64::NAN), Some(5.0), None]).unwrap();
    let probe =
        df!("c1" => [Some("a"), Some("b"), None, Some("q")], "c2" => ["x", "y", "w", "q"]).unwrap();
    for alpha in [0.0, 2.0] {
        let mut eager = loo_encoder(alpha);
        eager.fit(x.clone(), y.clone()).unwrap();
        let mut streamed = loo_encoder(alpha);
        streamed
            .fit_batches(split_supervised(&x, &y, &[1, 1, 2]))
            .unwrap();
        let (got, want) = (
            streamed.transform_unseen(probe.clone()).unwrap(),
            eager.transform_unseen(probe.clone()).unwrap(),
        );
        for name in ["c1", "c2"] {
            assert_eq!(f64_bits(&got, name), f64_bits(&want, name), "{name}");
        }
    }
    // No usable target: the error `fit` returns.
    let x = df!("c" => ["a", "b"]).unwrap();
    let y = df!("y" => [None::<f64>, Some(f64::INFINITY)]).unwrap();
    let want = loo_encoder(0.0).fit(x.clone(), y.clone());
    let mut streamed = loo_encoder(0.0);
    let got = streamed.fit_batches(split_supervised(&x, &y, &[1, 1]));
    assert_eq!(error_of(got), error_of(want));
}

#[test]
fn loo_transform_after_a_streamed_fit_points_to_transform_unseen() {
    let (x, y) = supervised_rows(30);
    let mut enc = loo_encoder(0.0);
    enc.fit_batches(split_supervised(&x, &y, &[10, 20]))
        .unwrap();
    let (kind, message) = error_of(enc.transform(x.clone()));
    assert_eq!(kind, "InvalidInput");
    assert!(message.contains("transform_unseen"), "{message}");
    // Output names are those of the input columns, and a required column
    // must be present.
    let names: Vec<String> = ["c1", "num", "c2"].map(String::from).to_vec();
    assert_eq!(enc.feature_names_out(&names).unwrap(), names);
    let missing: Vec<String> = ["c1", "num"].map(String::from).to_vec();
    assert!(enc.feature_names_out(&missing).is_err());
}
