//! Batched fitting (`FitPartial`) and batched transforming
//! (`TransformStreaming`) agree with `fit` and `transform` on the
//! concatenated batches (issue #80).

use std::cell::Cell;

use featrs::prelude::*;
use polars::prelude::*;

/// Deterministic values with nulls, `NaN`, `±Inf`, a large offset and a
/// non-`Float64` column, split into `n_batches` frames.
fn batches(rows: usize, n_batches: usize) -> Vec<DataFrame> {
    let a: Vec<Option<f64>> = (0..rows)
        .map(|i| match i % 37 {
            3 => None,
            11 => Some(f64::NAN),
            _ => Some(((i * 7_919) % 1_009) as f64 * 0.37 - 150.0),
        })
        .collect();
    let b: Vec<f64> = (0..rows)
        .map(|i| match i % 101 {
            50 => f64::INFINITY,
            51 => f64::NEG_INFINITY,
            _ => 1e9 + ((i * 31) % 17) as f64,
        })
        .collect();
    let label: Vec<String> = (0..rows).map(|i| format!("l{}", i % 5)).collect();
    let whole = df!("a" => a, "b" => b, "label" => label).unwrap();
    let size = rows.div_ceil(n_batches);
    (0..n_batches)
        .map(|k| whole.slice((k * size) as i64, size))
        .collect()
}

fn concat(frames: &[DataFrame]) -> DataFrame {
    let mut whole = frames[0].clone();
    for frame in &frames[1..] {
        whole.vstack_mut(frame).unwrap();
    }
    whole
}

fn values(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
    df.column(name).unwrap().f64().unwrap().iter().collect()
}

/// Every value of `got` equals `want` within `rel`, with nulls, `NaN` and
/// infinities in the same places.
fn assert_close(got: &DataFrame, want: &DataFrame, rel: f64) {
    assert_eq!(got.get_column_names(), want.get_column_names());
    for column in want.columns() {
        let name = column.name().as_str();
        if column.dtype() != &DataType::Float64 {
            assert!(got.column(name).unwrap().equals_missing(column), "{name}");
            continue;
        }
        for (i, (g, w)) in values(got, name)
            .into_iter()
            .zip(values(want, name))
            .enumerate()
        {
            match (g, w) {
                (Some(g), Some(w)) if w.is_finite() => {
                    assert!(
                        (g - w).abs() <= rel * w.abs().max(1.0),
                        "{name}[{i}]: {g} vs {w}"
                    );
                }
                (Some(g), Some(w)) => assert!(
                    g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                    "{name}[{i}]: {g} vs {w}"
                ),
                (g, w) => assert_eq!(g, w, "{name}[{i}]"),
            }
        }
    }
}

/// Fit eagerly on the concatenation and in batches, then compare the
/// transforms of the concatenated frame.
fn check_matches_eager<T>(make: impl Fn() -> T, rel: f64)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let parts = batches(10_000, 100);
    let whole = concat(&parts);

    let mut eager = make();
    eager.fit(whole.clone()).unwrap();
    let mut batched = make();
    batched.fit_batches(parts).unwrap();
    assert_close(
        &batched.transform(whole.clone()).unwrap(),
        &eager.transform(whole.clone()).unwrap(),
        rel,
    );

    // One batch is the eager fit.
    let mut single = make();
    single.fit_batches([whole.clone()]).unwrap();
    assert_close(
        &single.transform(whole.clone()).unwrap(),
        &eager.transform(whole).unwrap(),
        rel,
    );
}

#[test]
fn standard_scaler_matches_eager_fit() {
    check_matches_eager(StandardScaler::new, 1e-9);
    check_matches_eager(|| StandardScaler::new().with_mean(false), 1e-9);
    check_matches_eager(|| StandardScaler::new().with_std(false), 1e-9);
}

#[test]
fn min_max_scaler_matches_eager_fit_exactly() {
    check_matches_eager(MinMaxScaler::new, 0.0);
    check_matches_eager(|| MinMaxScaler::new().feature_range((-3.0, 5.0)), 0.0);
}

#[test]
fn max_abs_scaler_matches_eager_fit_exactly() {
    check_matches_eager(MaxAbsScaler::new, 0.0);
}

#[test]
fn variance_threshold_matches_eager_selection() {
    let parts = batches(10_000, 100);
    let whole = concat(&parts);
    for threshold in [0.0, 20.0, 1e4] {
        let mut eager = VarianceThreshold::new(threshold);
        let mut batched = VarianceThreshold::new(threshold);
        let eager_result = eager.fit(whole.clone());
        let batched_result = batched.fit_batches(parts.clone());
        assert_eq!(eager_result.is_ok(), batched_result.is_ok(), "{threshold}");
        if eager_result.is_ok() {
            assert_eq!(
                batched.transform(whole.clone()).unwrap().get_column_names(),
                eager.transform(whole.clone()).unwrap().get_column_names(),
                "{threshold}"
            );
        }
    }
}

/// A spread of one on top of 2^52 keeps its variance of 0.25 across batches,
/// so the column is dropped at threshold 0.4 as `fit` drops it (#510).
#[test]
fn variance_threshold_large_offset_across_batches() {
    let offset = 4_503_599_627_370_496.0_f64;
    let mut vt = VarianceThreshold::new(0.4);
    vt.partial_fit(df!("a" => [offset], "b" => [0.0]).unwrap())
        .unwrap();
    vt.partial_fit(df!("a" => [offset + 1.0], "b" => [2.0]).unwrap())
        .unwrap();
    vt.finalize_fit().unwrap();
    let out = vt
        .transform(df!("a" => [offset], "b" => [0.0]).unwrap())
        .unwrap();
    assert_eq!(out.get_column_names(), ["b"]);
}

#[test]
fn empty_batches_are_skipped() {
    let parts = batches(1_000, 4);
    let empty = parts[0].clear();
    let mut with_empty = StandardScaler::new();
    with_empty
        .fit_batches([
            empty.clone(),
            parts[0].clone(),
            empty.clone(),
            parts[1].clone(),
        ])
        .unwrap();
    let mut without = StandardScaler::new();
    without
        .fit_batches([parts[0].clone(), parts[1].clone()])
        .unwrap();
    let probe = parts[2].clone();
    assert_close(
        &with_empty.transform(probe.clone()).unwrap(),
        &without.transform(probe).unwrap(),
        0.0,
    );

    // A stream of only empty batches has nothing to fit.
    let mut scaler = MinMaxScaler::new();
    let err = scaler.fit_batches([empty.clone(), empty]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
}

#[test]
fn finalize_without_batches_is_an_error() {
    fn check<T: FitPartial<DataFrame>>(mut t: T) {
        let err = t.finalize_fit().unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(err.to_string().contains("no batch with rows"), "got: {err}");
    }
    check(StandardScaler::new());
    check(MinMaxScaler::new());
    check(MaxAbsScaler::new());
    check(VarianceThreshold::new(0.0));
}

/// The transformer is not fitted between `partial_fit` and `finalize_fit`,
/// and more batches after `finalize_fit` continue the same fit.
#[test]
fn partial_fit_after_finalize_continues_the_fit() {
    let parts = batches(3_000, 3);
    let probe = parts[0].clone();
    let mut scaler = StandardScaler::new();

    scaler.partial_fit(parts[0].clone()).unwrap();
    assert!(matches!(
        scaler.transform(probe.clone()),
        Err(Error::NotFitted(_))
    ));
    scaler.finalize_fit().unwrap();
    scaler.transform(probe.clone()).unwrap();

    scaler.partial_fit(parts[1].clone()).unwrap();
    assert!(matches!(
        scaler.transform(probe.clone()),
        Err(Error::NotFitted(_))
    ));
    scaler.partial_fit(parts[2].clone()).unwrap();
    scaler.finalize_fit().unwrap();

    let mut all = StandardScaler::new();
    all.fit_batches(parts).unwrap();
    assert_close(
        &scaler.transform(probe.clone()).unwrap(),
        &all.transform(probe).unwrap(),
        0.0,
    );
}

/// Changing `with_mean` or `with_std` between batches clears a finished fit
/// but keeps the batches, like `MinMaxScaler::feature_range`, and the next
/// `finalize_fit` uses the new setting.
#[test]
fn standard_scaler_settings_mid_stream_keep_the_batches() {
    let parts = batches(3_000, 3);
    let whole = concat(&parts);
    let probe = parts[0].clone();

    let mut scaler = StandardScaler::new();
    scaler.partial_fit(parts[0].clone()).unwrap();
    scaler.finalize_fit().unwrap();
    let mut scaler = scaler.with_std(false);
    assert!(matches!(
        scaler.transform(probe.clone()),
        Err(Error::NotFitted(_))
    ));
    scaler.partial_fit(parts[1].clone()).unwrap();
    let mut scaler = scaler.with_mean(false).with_std(true);
    scaler.partial_fit(parts[2].clone()).unwrap();
    scaler.finalize_fit().unwrap();

    let mut eager = StandardScaler::new().with_mean(false);
    eager.fit(whole).unwrap();
    assert_close(
        &scaler.transform(probe.clone()).unwrap(),
        &eager.transform(probe).unwrap(),
        1e-9,
    );
}

/// `fit_batches`, `fit` and `reset_partial_fit` each start a new fit.
#[test]
fn fits_start_over() {
    let parts = batches(2_000, 2);
    let probe = parts[1].clone();
    let mut only_second = MinMaxScaler::new();
    only_second.fit_batches([parts[1].clone()]).unwrap();
    let want = only_second.transform(probe.clone()).unwrap();

    let mut scaler = MinMaxScaler::new();
    scaler.partial_fit(parts[0].clone()).unwrap();
    scaler.fit_batches([parts[1].clone()]).unwrap();
    assert_close(&scaler.transform(probe.clone()).unwrap(), &want, 0.0);

    scaler.partial_fit(parts[0].clone()).unwrap();
    scaler.reset_partial_fit();
    assert!(matches!(
        scaler.transform(probe.clone()),
        Err(Error::NotFitted(_))
    ));
    scaler.partial_fit(parts[1].clone()).unwrap();
    scaler.finalize_fit().unwrap();
    assert_close(&scaler.transform(probe.clone()).unwrap(), &want, 0.0);

    // An eager fit drops the batched statistics.
    let mut standard = StandardScaler::new();
    standard.partial_fit(parts[0].clone()).unwrap();
    standard.fit(parts[1].clone()).unwrap();
    standard.partial_fit(parts[1].clone()).unwrap();
    standard.finalize_fit().unwrap();
    let mut second = StandardScaler::new();
    second.fit(parts[1].clone()).unwrap();
    assert_close(
        &standard.transform(probe.clone()).unwrap(),
        &second.transform(probe).unwrap(),
        1e-9,
    );
}

/// A batch whose `Float64` columns differ from the first batch is rejected
/// and changes nothing.
#[test]
fn mismatched_batches_are_rejected_without_changes() {
    let first = df!("a" => [1.0, 2.0], "b" => [3.0, 5.0]).unwrap();
    let bad = [
        (df!("a" => [9.0]).unwrap(), "missing"),
        (
            df!("a" => [9.0], "b" => [9_i64]).unwrap(),
            "expected Float64",
        ),
        (
            df!("a" => [9.0], "b" => [9.0], "c" => [9.0]).unwrap(),
            "not in the first batch",
        ),
    ];

    fn check<T>(mut t: T, first: &DataFrame, bad: &[(DataFrame, &str)])
    where
        T: FitPartial<DataFrame> + Transform<DataFrame, Output = DataFrame>,
    {
        t.partial_fit(first.clone()).unwrap();
        t.finalize_fit().unwrap();
        let before = t.transform(first.clone()).unwrap();
        for (batch, needle) in bad {
            let err = t.partial_fit(batch.clone()).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
            assert!(err.to_string().contains(needle), "got: {err}");
        }
        // Still fitted, on the first batch only.
        assert!(before.equals_missing(&t.transform(first.clone()).unwrap()));
        t.finalize_fit().unwrap();
        assert!(before.equals_missing(&t.transform(first.clone()).unwrap()));
    }
    check(StandardScaler::new(), &first, &bad);
    check(MinMaxScaler::new(), &first, &bad);
    check(MaxAbsScaler::new(), &first, &bad);
    check(VarianceThreshold::new(0.0), &first, &bad);
}

#[test]
fn first_batch_without_float_columns_is_rejected() {
    let mut scaler = StandardScaler::new();
    let err = scaler
        .partial_fit(df!("label" => ["a"]).unwrap())
        .unwrap_err();
    assert!(err.to_string().contains("no Float64 columns"), "got: {err}");
    // Nothing was fixed: a Float64 batch can still start the fit.
    scaler.partial_fit(df!("x" => [1.0, 3.0]).unwrap()).unwrap();
    scaler.finalize_fit().unwrap();
}

/// `finalize_fit` reports the errors `fit` reports, and keeps the running
/// statistics so more batches can fix them.
#[test]
fn finalize_errors_match_fit_and_keep_the_statistics() {
    let constant = df!("x" => [2.0, 2.0]).unwrap();
    let mut eager = StandardScaler::new();
    let eager_err = eager.fit(constant.clone()).unwrap_err();
    let mut batched = StandardScaler::new();
    batched.partial_fit(constant.clone()).unwrap();
    let batched_err = batched.finalize_fit().unwrap_err();
    assert_eq!(eager_err.to_string(), batched_err.to_string());

    batched.partial_fit(df!("x" => [4.0]).unwrap()).unwrap();
    batched.finalize_fit().unwrap();

    let mut eager = MinMaxScaler::new();
    let eager_err = eager.fit(constant.clone()).unwrap_err();
    let mut batched = MinMaxScaler::new();
    batched.partial_fit(constant).unwrap();
    assert_eq!(
        batched.finalize_fit().unwrap_err().to_string(),
        eager_err.to_string()
    );

    // An unusable range fails before any data is read.
    let mut bad_range = MinMaxScaler::new().feature_range((1.0, 0.0));
    let err = bad_range
        .partial_fit(df!("x" => [1.0, 2.0]).unwrap())
        .unwrap_err();
    assert!(err.to_string().contains("feature_range"), "got: {err}");
}

/// `±Inf` enters the min-max extrema as in `fit` (#183).
#[test]
fn min_max_infinite_values_match_eager() {
    let parts = vec![
        df!("x" => [1.0, f64::INFINITY]).unwrap(),
        df!("x" => [f64::NAN, 3.0]).unwrap(),
    ];
    let whole = concat(&parts);
    let mut eager = MinMaxScaler::new();
    eager.fit(whole.clone()).unwrap();
    let mut batched = MinMaxScaler::new();
    batched.fit_batches(parts).unwrap();
    assert_close(
        &batched.transform(whole.clone()).unwrap(),
        &eager.transform(whole).unwrap(),
        0.0,
    );
}

/// The streamed outputs concatenate to the transform of the concatenated
/// input, and each batch is transformed only when the iterator reaches it.
#[test]
fn transform_batches_is_lazy_and_matches_transform() {
    let parts = batches(4_000, 8);
    let whole = concat(&parts);
    let mut scaler = StandardScaler::new();
    scaler.fit(whole.clone()).unwrap();

    let pulled = Cell::new(0);
    let source = parts
        .iter()
        .cloned()
        .inspect(|_| pulled.set(pulled.get() + 1));
    let mut stream = scaler.transform_batches(source);
    assert_eq!(pulled.get(), 0, "nothing is read before the first next()");
    let first = stream.next().unwrap().unwrap();
    assert_eq!(pulled.get(), 1);

    let mut out = vec![first];
    out.extend(stream.map(|batch| batch.unwrap()));
    assert_close(&concat(&out), &scaler.transform(whole).unwrap(), 0.0);

    // A pipeline streams the same way.
    let mut pipeline = Pipeline::new(vec![
        (
            "standard".to_owned(),
            Box::new(StandardScaler::new()) as Box<dyn DataFrameTransformer>,
        ),
        ("min_max".to_owned(), Box::new(MinMaxScaler::new())),
    ])
    .unwrap();
    pipeline.fit(concat(&parts)).unwrap();
    let streamed: Vec<DataFrame> = pipeline
        .transform_batches(parts.clone())
        .collect::<featrs::traits::Result<_>>()
        .unwrap();
    assert_close(
        &concat(&streamed),
        &pipeline.transform(concat(&parts)).unwrap(),
        0.0,
    );

    // An unfitted transformer yields its error per batch.
    let unfitted = MaxAbsScaler::new();
    let mut errors = unfitted.transform_batches(parts);
    assert!(matches!(errors.next(), Some(Err(Error::NotFitted(_)))));
}

proptest::proptest! {
    /// Any split into batches fits the scalers as the concatenation does.
    #[test]
    fn prop_any_split_matches_eager(
        values in proptest::collection::vec(-1e6f64..1e6, 2..300),
        cuts in proptest::collection::vec(0usize..300, 0..6),
    ) {
        let n = values.len();
        let mut cuts: Vec<usize> = cuts.into_iter().map(|c| c % (n + 1)).collect();
        cuts.extend([0, n]);
        cuts.sort_unstable();
        let parts: Vec<DataFrame> = cuts
            .windows(2)
            .map(|w| df!("x" => &values[w[0]..w[1]]).unwrap())
            .collect();
        let whole = df!("x" => &values).unwrap();
        proptest::prop_assume!(values.iter().any(|v| *v != values[0]));

        let mut eager = StandardScaler::new();
        eager.fit(whole.clone()).unwrap();
        let mut batched = StandardScaler::new();
        batched.fit_batches(parts.clone()).unwrap();
        let got = batched.transform(whole.clone()).unwrap();
        let want = eager.transform(whole.clone()).unwrap();
        for (g, w) in values_of(&got).iter().zip(values_of(&want)) {
            proptest::prop_assert!((g - w).abs() <= 1e-9 * w.abs().max(1.0));
        }

        let mut eager = MinMaxScaler::new();
        eager.fit(whole.clone()).unwrap();
        let mut batched = MinMaxScaler::new();
        batched.fit_batches(parts).unwrap();
        proptest::prop_assert!(
            batched.transform(whole.clone()).unwrap().equals_missing(&eager.transform(whole).unwrap())
        );
    }
}

fn values_of(df: &DataFrame) -> Vec<f64> {
    df.column("x")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect()
}

/// With non-`Float64` columns present, `finalize_fit` and `fit` report the
/// same error when no column meets the threshold, and both count only the
/// `Float64` columns they considered.
#[test]
fn variance_threshold_nothing_selected_error_matches_fit() {
    let frame = df!("x" => [1.0, 1.0], "label" => ["a", "b"], "n" => [1_i64, 2]).unwrap();
    let mut eager = VarianceThreshold::new(1.0);
    let eager_err = eager.fit(frame.clone()).unwrap_err();
    let mut batched = VarianceThreshold::new(1.0);
    batched.partial_fit(frame).unwrap();
    let batched_err = batched.finalize_fit().unwrap_err();
    assert_eq!(batched_err.to_string(), eager_err.to_string());
    assert!(
        eager_err.to_string().contains("out of 1 f64 columns"),
        "got: {eager_err}"
    );
}

/// A rejected batch leaves nothing for `finalize_fit` to fit on (issue #789).
#[test]
fn failed_fit_batches_drops_the_earlier_batches() {
    let parts = batches(2_000, 2);
    let bad = df!("y" => [1.0, 2.0]).unwrap();
    let mut scaler = StandardScaler::new();
    assert!(scaler.fit_batches([parts[0].clone(), bad]).is_err());
    assert!(scaler.finalize_fit().is_err());
}
