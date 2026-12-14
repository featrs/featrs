//! Batched fitting (`FitPartial`) of the quantile-based transformers:
//! `RobustScaler`, `Winsorizer`, `OutlierClipper`, `KBinsDiscretizer` and
//! `QuantileTransformer` (issue #80).
//!
//! Quantiles come from a t-digest, so they are approximate. The tests state
//! the tolerance as a *rank* error: the streamed estimate of the `q`-quantile
//! must lie between the exact `q - TOL` and `q + TOL` quantiles of the data.
//! The parts that need no quantile (the `KBinsDiscretizer` uniform strategy,
//! the `OutlierClipper` z-score rule, the extremes) are checked for exact
//! equality, or equality up to rounding, with `fit`, and run without the
//! `quantiles` feature too.

use featrs::prelude::*;
use polars::prelude::*;

/// The rank error the digest stays within on the 20,000-value datasets here.
/// The measured worst case is about 0.0055; the documentation says "about one
/// percent".
#[cfg(feature = "quantiles")]
const TOL: f64 = 0.01;

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

#[cfg(feature = "quantiles")]
fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
}

#[cfg(feature = "quantiles")]
#[derive(Clone, Copy, Debug)]
enum Dist {
    Uniform,
    /// `exp(6 u)`: values from 1 to 400 with a long right tail.
    Skewed,
}

#[cfg(feature = "quantiles")]
fn sample(dist: Dist, n: usize, seed: u64) -> Vec<f64> {
    let mut seed = seed;
    (0..n)
        .map(|_| {
            let u = lcg(&mut seed);
            match dist {
                Dist::Uniform => u * 1000.0,
                Dist::Skewed => (u * 6.0).exp(),
            }
        })
        .collect()
}

#[cfg(feature = "quantiles")]
#[derive(Clone, Copy, Debug)]
enum Order {
    Same,
    Reversed,
    Shuffled,
}

/// `values` as column `x`, with a string column `label`, cut into
/// `n_batches` frames in the given batch order.
#[cfg(feature = "quantiles")]
fn batches(values: &[f64], n_batches: usize, order: Order) -> Vec<DataFrame> {
    let size = values.len().div_ceil(n_batches);
    let mut frames: Vec<DataFrame> = values.chunks(size).map(frame).collect();
    match order {
        Order::Same => {}
        Order::Reversed => frames.reverse(),
        Order::Shuffled => {
            let mut seed = 5;
            for i in (1..frames.len()).rev() {
                frames.swap(i, (lcg(&mut seed) * (i + 1) as f64) as usize);
            }
        }
    }
    frames
}

#[cfg(feature = "quantiles")]
fn frame(values: &[f64]) -> DataFrame {
    let label: Vec<String> = (0..values.len()).map(|i| format!("l{}", i % 3)).collect();
    df!("x" => values, "label" => label).unwrap()
}

fn concat(frames: &[DataFrame]) -> DataFrame {
    let mut whole = frames[0].clone();
    for frame in &frames[1..] {
        whole.vstack_mut(frame).unwrap();
    }
    whole
}

fn column(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
    df.column(name).unwrap().f64().unwrap().iter().collect()
}

/// Whether two frames hold the same values, `NaN` equal to `NaN`.
fn same(a: &DataFrame, b: &DataFrame) -> bool {
    a.equals_missing(b)
}

// ---------------------------------------------------------------------------
// Rank tolerance
// ---------------------------------------------------------------------------

/// Linear-interpolated quantile of a sorted slice, the rule `fit` uses.
#[cfg(feature = "quantiles")]
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[cfg(feature = "quantiles")]
fn sorted(values: &[f64]) -> Vec<f64> {
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    s
}

/// The range of values whose rank is within `TOL` of `q`.
#[cfg(feature = "quantiles")]
fn rank_band(sorted: &[f64], q: f64) -> (f64, f64) {
    (quantile(sorted, q - TOL), quantile(sorted, q + TOL))
}

#[cfg(feature = "quantiles")]
fn assert_in_band(got: f64, sorted: &[f64], q: f64, what: &str) {
    let (lo, hi) = rank_band(sorted, q);
    assert!(
        (lo..=hi).contains(&got),
        "{what}: {got} is outside the rank band [{lo}, {hi}] of q = {q}"
    );
}

/// Every dataset, batch count and batch order the accuracy tests cover.
#[cfg(feature = "quantiles")]
fn cases() -> Vec<(Dist, usize, Order)> {
    let mut cases = Vec::new();
    for dist in [Dist::Uniform, Dist::Skewed] {
        // One batch behaves like `fit`; 100 batches of 200 rows stream.
        cases.push((dist, 1, Order::Same));
        for order in [Order::Same, Order::Reversed, Order::Shuffled] {
            cases.push((dist, 100, order));
        }
    }
    cases
}

#[cfg(feature = "quantiles")]
const N: usize = 20_000;

// ---------------------------------------------------------------------------
// Fitted parameters, read back through public methods
// ---------------------------------------------------------------------------

/// The `(lo, hi)` a clipping transformer learned: far-out probes clip to it.
#[cfg(feature = "quantiles")]
fn clip_bounds<T: Transform<DataFrame, Output = DataFrame>>(t: &T) -> (f64, f64) {
    let out = t
        .transform(df!("x" => [-1e308, 1e308], "label" => ["a", "b"]).unwrap())
        .unwrap();
    let x = column(&out, "x");
    (x[0].unwrap(), x[1].unwrap())
}

/// The `(center, scale)` of a `RobustScaler`.
#[cfg(feature = "quantiles")]
fn robust_params(t: &RobustScaler) -> (f64, f64) {
    let out = t
        .inverse_transform(df!("x" => [0.0, 1.0], "label" => ["a", "b"]).unwrap())
        .unwrap();
    let x = column(&out, "x");
    let center = x[0].unwrap();
    (center, x[1].unwrap() - center)
}

// ---------------------------------------------------------------------------
// Accuracy of the quantile-derived parameters
// ---------------------------------------------------------------------------

#[cfg(feature = "quantiles")]
#[test]
fn robust_scaler_median_and_iqr_are_within_the_rank_tolerance() {
    for (dist, n_batches, order) in cases() {
        let values = sample(dist, N, 11);
        let s = sorted(&values);
        let mut t = RobustScaler::new();
        t.fit_batches(batches(&values, n_batches, order)).unwrap();
        let (center, scale) = robust_params(&t);
        let what = format!("{dist:?} {n_batches} batches {order:?}");

        assert_in_band(center, &s, 0.5, &format!("median, {what}"));
        // The IQR is `q3 - q1`, so it lies between the extreme differences of
        // the two rank bands.
        let (q1_lo, q1_hi) = rank_band(&s, 0.25);
        let (q3_lo, q3_hi) = rank_band(&s, 0.75);
        assert!(
            (q3_lo - q1_hi..=q3_hi - q1_lo).contains(&scale),
            "IQR, {what}: {scale} outside [{}, {}]",
            q3_lo - q1_hi,
            q3_hi - q1_lo
        );

        // The disabled halves are the identity, as in `fit`.
        let mut no_center = RobustScaler::new().with_centering(false);
        no_center
            .fit_batches(batches(&values, n_batches, order))
            .unwrap();
        assert_eq!(robust_params(&no_center).0, 0.0);
        let mut no_scale = RobustScaler::new().with_scaling(false);
        no_scale
            .fit_batches(batches(&values, n_batches, order))
            .unwrap();
        assert_eq!(robust_params(&no_scale).1, 1.0);
    }
}

#[cfg(feature = "quantiles")]
#[test]
fn winsorizer_bounds_are_within_the_rank_tolerance() {
    for (dist, n_batches, order) in cases() {
        let values = sample(dist, N, 12);
        let s = sorted(&values);
        for (lower, upper) in [(0.05, 0.95), (0.25, 0.75), (0.01, 0.99), (0.0, 0.5)] {
            let mut t = Winsorizer::new().quantiles(lower, upper);
            t.fit_batches(batches(&values, n_batches, order)).unwrap();
            let (lo, hi) = clip_bounds(&t);
            let what = format!("{dist:?} {n_batches} batches {order:?}");
            if lower == 0.0 {
                assert_eq!(lo, s[0], "exact minimum, {what}");
            } else {
                assert_in_band(lo, &s, lower, &format!("lower {lower}, {what}"));
            }
            assert_in_band(hi, &s, upper, &format!("upper {upper}, {what}"));
        }
    }
}

/// The extreme quantiles are the exact minimum and maximum, however the
/// values arrive, and the non-finite values and nulls do not count.
#[cfg(feature = "quantiles")]
#[test]
fn winsorizer_zero_and_one_quantiles_are_the_exact_extremes() {
    let mut seed = 3;
    let values: Vec<f64> = (0..5_000).map(|_| lcg(&mut seed) * 2.0 - 1.0).collect();
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut messy: Vec<Option<f64>> = values.iter().copied().map(Some).collect();
    messy.extend([None, Some(f64::NAN), Some(f64::INFINITY), Some(-1e300)]);
    messy[7] = Some(f64::NEG_INFINITY);
    let parts: Vec<DataFrame> = messy
        .chunks(1_000)
        .map(|c| df!("x" => c.to_vec()).unwrap())
        .collect();
    let mut t = Winsorizer::new().quantiles(0.0, 1.0);
    t.fit_batches(parts.clone()).unwrap();
    let (lo, hi) = clip_bounds(&t);
    // The finite `-1e300` is the minimum.
    assert_eq!((lo, hi), (-1e300, max));

    let mut eager = Winsorizer::new().quantiles(0.0, 1.0);
    eager.fit(concat(&parts)).unwrap();
    assert_eq!(clip_bounds(&eager), (lo, hi));
}

#[cfg(feature = "quantiles")]
#[test]
fn outlier_clipper_iqr_bounds_are_within_the_rank_tolerance() {
    for (dist, n_batches, order) in cases() {
        let values = sample(dist, N, 13);
        let s = sorted(&values);
        let (q1_lo, q1_hi) = rank_band(&s, 0.25);
        let (q3_lo, q3_hi) = rank_band(&s, 0.75);
        for k in [0.5, 1.5, 3.0] {
            let mut t = OutlierClipper::new().method(ClipMethod::IQR { k });
            t.fit_batches(batches(&values, n_batches, order)).unwrap();
            let (lo, hi) = clip_bounds(&t);
            // `lo = q1 - k (q3 - q1)` rises with `q1` and falls with `q3`;
            // `hi = q3 + k (q3 - q1)` the other way around.
            let lo_range = ((1.0 + k) * q1_lo - k * q3_hi, (1.0 + k) * q1_hi - k * q3_lo);
            let hi_range = ((1.0 + k) * q3_lo - k * q1_hi, (1.0 + k) * q3_hi - k * q1_lo);
            let what = format!("{dist:?} {n_batches} batches {order:?} k = {k}");
            assert!(
                (lo_range.0..=lo_range.1).contains(&lo),
                "lo, {what}: {lo} outside {lo_range:?}"
            );
            assert!(
                (hi_range.0..=hi_range.1).contains(&hi),
                "hi, {what}: {hi} outside {hi_range:?}"
            );
        }
    }
}

/// Every interior edge is within the rank tolerance, so each bin holds about
/// `1 / n_bins` of the rows and the cumulative counts stay within it.
#[cfg(feature = "quantiles")]
#[test]
fn kbins_quantile_edges_are_within_the_rank_tolerance() {
    for (dist, n_batches, order) in cases() {
        let values = sample(dist, N, 14);
        let whole = frame(&values);
        for n_bins in [2, 5, 10, 20] {
            let mut t = KBinsDiscretizer::new()
                .n_bins(n_bins)
                .strategy(BinStrategy::Quantile);
            t.fit_batches(batches(&values, n_batches, order)).unwrap();
            assert_eq!(t.effective_bins("x"), Some(n_bins));
            let bins: Vec<f64> = column(&t.transform(whole.clone()).unwrap(), "x")
                .into_iter()
                .map(Option::unwrap)
                .collect();
            let mut cumulative = vec![0usize; n_bins];
            for b in &bins {
                cumulative[*b as usize] += 1;
            }
            // The minimum and maximum are in the first and last bins.
            assert!(cumulative[0] > 0 && cumulative[n_bins - 1] > 0);
            let mut seen = 0;
            for (j, count) in cumulative.iter().enumerate().take(n_bins - 1) {
                seen += count;
                let rank = seen as f64 / N as f64;
                let want = (j + 1) as f64 / n_bins as f64;
                assert!(
                    (rank - want).abs() <= TOL,
                    "{dist:?} {n_batches} batches {order:?} {n_bins} bins: edge {j} has rank \
                     {rank}, want {want} within {TOL}"
                );
            }
        }
    }
}

/// A transformed value is a rank on the reference grid, so it is within the
/// rank tolerance of the exact rank; the extremes map to exactly 0 and 1.
#[cfg(feature = "quantiles")]
#[test]
fn quantile_transformer_ranks_are_within_the_rank_tolerance() {
    for (dist, n_batches, order) in cases() {
        let values = sample(dist, N, 15);
        let whole = frame(&values);
        let mut eager = QuantileTransformer::new();
        eager.fit(whole.clone()).unwrap();
        let want = column(&eager.transform(whole.clone()).unwrap(), "x");
        let mut t = QuantileTransformer::new();
        t.fit_batches(batches(&values, n_batches, order)).unwrap();
        let got = column(&t.transform(whole.clone()).unwrap(), "x");
        let errors: Vec<f64> = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g.unwrap() - w.unwrap()).abs())
            .collect();
        assert!(
            errors.iter().all(|e| e.is_finite()),
            "{dist:?} {n_batches} batches {order:?}: a rank is not finite"
        );
        let worst = errors.iter().copied().fold(0.0, f64::max);
        assert!(
            worst <= TOL,
            "{dist:?} {n_batches} batches {order:?}: worst rank difference {worst}"
        );

        let s = sorted(&values);
        let probe = df!("x" => [s[0], s[N - 1], s[0] - 1.0, s[N - 1] + 1.0]).unwrap();
        let ranks = column(&t.transform(probe).unwrap(), "x");
        assert_eq!(ranks, [Some(0.0), Some(1.0), Some(0.0), Some(1.0)]);
    }
}

#[cfg(feature = "quantiles")]
#[test]
fn quantile_transformer_normal_output_and_inverse_follow_the_grid() {
    let values = sample(Dist::Skewed, N, 16);
    let whole = frame(&values);
    let mut t = QuantileTransformer::new().output_distribution(OutputDistribution::Normal);
    t.fit_batches(batches(&values, 100, Order::Shuffled))
        .unwrap();
    let out = t.transform(whole.clone()).unwrap();
    let z = column(&out, "x");
    assert!(z.iter().all(|v| v.unwrap().is_finite()));
    let back = column(&t.inverse_transform(out).unwrap(), "x");
    let s = sorted(&values);
    // Inverting the transform returns each value to within the rank error.
    for (v, b) in values.iter().zip(&back).step_by(97) {
        let rank_of = |x: f64| s.partition_point(|&y| y <= x) as f64 / N as f64;
        assert!(
            (rank_of(*v) - rank_of(b.unwrap())).abs() <= 2.0 * TOL,
            "{v}"
        );
    }
}

// ---------------------------------------------------------------------------
// Exact parts, with and without the `quantiles` feature
// ---------------------------------------------------------------------------

/// Deterministic values with nulls, `NaN`, `±Inf` and a large offset, split
/// into `n_batches` frames, and a string column.
fn messy_batches(rows: usize, n_batches: usize) -> Vec<DataFrame> {
    let a: Vec<Option<f64>> = (0..rows)
        .map(|i| match i % 37 {
            3 => None,
            11 => Some(f64::NAN),
            19 => Some(f64::INFINITY),
            _ => Some(((i * 7_919) % 1_009) as f64 * 0.37 - 150.0),
        })
        .collect();
    let b: Vec<f64> = (0..rows)
        .map(|i| 1e9 + ((i * 31) % 17) as f64 + i as f64 * 1e-3)
        .collect();
    let label: Vec<String> = (0..rows).map(|i| format!("l{}", i % 5)).collect();
    let whole = df!("a" => a, "b" => b, "label" => label).unwrap();
    let size = rows.div_ceil(n_batches);
    (0..n_batches)
        .map(|k| whole.slice((k * size) as i64, size))
        .collect()
}

#[test]
fn kbins_uniform_matches_fit_exactly() {
    let parts = messy_batches(10_000, 100);
    let whole = concat(&parts);
    for encode in [
        EncodeMode::Ordinal,
        EncodeMode::OneHot,
        EncodeMode::OneHotDropFirst,
    ] {
        for n_bins in [2, 3, 7, 10] {
            let make = || KBinsDiscretizer::new().n_bins(n_bins).encode(encode);
            let mut eager = make();
            eager.fit(whole.clone()).unwrap();
            let mut streamed = make();
            streamed.fit_batches(parts.clone()).unwrap();
            for name in ["a", "b"] {
                assert_eq!(streamed.effective_bins(name), eager.effective_bins(name));
            }
            // The edges are the same bits, so the transforms are identical.
            assert!(
                same(
                    &streamed.transform(whole.clone()).unwrap(),
                    &eager.transform(whole.clone()).unwrap()
                ),
                "{encode:?} {n_bins}"
            );
        }
    }
}

#[test]
fn kbins_uniform_keeps_fits_edge_cases() {
    // A constant column is one bin; a negative zero and a zero are one value.
    let constant = df!("x" => [2.0, 2.0], "y" => [-0.0, 0.0]).unwrap();
    let mut eager = KBinsDiscretizer::new().n_bins(4);
    eager.fit(constant.clone()).unwrap();
    let mut streamed = KBinsDiscretizer::new().n_bins(4);
    streamed.fit_batches([constant.clone()]).unwrap();
    assert_eq!(streamed.effective_bins("x"), Some(1));
    assert_eq!(streamed.effective_bins("y"), Some(1));
    assert!(same(
        &streamed.transform(constant.clone()).unwrap(),
        &eager.transform(constant.clone()).unwrap()
    ));

    // `OneHotDropFirst` rejects a column that collapses to one bin.
    let mut eager = KBinsDiscretizer::new().encode(EncodeMode::OneHotDropFirst);
    let want = eager.fit(constant.clone()).unwrap_err();
    let mut streamed = KBinsDiscretizer::new().encode(EncodeMode::OneHotDropFirst);
    streamed.partial_fit(constant.clone()).unwrap();
    let got = streamed.finalize_fit().unwrap_err();
    assert!(matches!(got, Error::InvalidInput(_)), "got: {got}");
    assert!(got.to_string().contains("collapses to a single bin"));
    assert!(want.to_string().contains("collapses to a single bin"));
    // The running statistics survive: another batch spreads the column.
    streamed
        .partial_fit(df!("x" => [9.0], "y" => [1.0]).unwrap())
        .unwrap();
    streamed.finalize_fit().unwrap();

    // A span that overflows still gets finite edges.
    let wide = df!("x" => [-f64::MAX, f64::MAX]).unwrap();
    let mut eager = KBinsDiscretizer::new().n_bins(2);
    eager.fit(wide.clone()).unwrap();
    let mut streamed = KBinsDiscretizer::new().n_bins(2);
    streamed.fit_batches([wide.clone()]).unwrap();
    assert!(same(
        &streamed.transform(wide.clone()).unwrap(),
        &eager.transform(wide).unwrap()
    ));

    // An all-null column errors as `fit` does.
    let nulls = df!("x" => [None::<f64>, None]).unwrap();
    let want = KBinsDiscretizer::new().fit(nulls.clone()).unwrap_err();
    let mut streamed = KBinsDiscretizer::new();
    streamed.partial_fit(nulls).unwrap();
    let got = streamed.finalize_fit().unwrap_err();
    assert!(matches!(got, Error::Computation(_)), "got: {got}");
    assert!(got.to_string().contains("has no non-null, finite values"));
    assert!(want.to_string().contains("has no non-null, finite values"));
}

#[test]
fn kbins_settings_are_validated_before_any_batch_is_read() {
    let batch = df!("x" => [1.0, 2.0, 3.0]).unwrap();
    for (n_bins, needle) in [(1, "at least 2"), (70_000, "at most 65536")] {
        let mut t = KBinsDiscretizer::new().n_bins(n_bins);
        let err = t.partial_fit(batch.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(err.to_string().contains(needle), "got: {err}");
        // Nothing was read.
        let err = t.finalize_fit().unwrap_err();
        assert!(err.to_string().contains("no batch with rows"), "got: {err}");
    }
    // An empty batch is skipped before the check, as for every transformer.
    KBinsDiscretizer::new()
        .n_bins(1)
        .partial_fit(batch.clear())
        .unwrap();
}

#[test]
fn kbins_kmeans_is_rejected_naming_the_strategy() {
    let mut t = KBinsDiscretizer::new().strategy(BinStrategy::KMeans);
    let err = t
        .partial_fit(df!("x" => [1.0, 2.0, 3.0]).unwrap())
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
    assert!(err.to_string().contains("KMeans"), "got: {err}");
    let err = t
        .fit_batches([df!("x" => [1.0, 2.0, 3.0]).unwrap()])
        .unwrap_err();
    assert!(err.to_string().contains("KMeans"), "got: {err}");
    // Eager `fit` still works.
    t.fit(df!("x" => [1.0, 2.0, 3.0, 4.0]).unwrap()).unwrap();
}

#[test]
fn kbins_one_hot_name_collisions_are_rejected_as_in_fit() {
    let batch = df!("x" => [1.0, 2.0, 3.0], "x_bin_0" => [9_i64, 8, 7]).unwrap();
    let mut eager = KBinsDiscretizer::new().encode(EncodeMode::OneHot);
    let want = eager.fit(batch.clone()).unwrap_err();
    let mut streamed = KBinsDiscretizer::new().encode(EncodeMode::OneHot);
    streamed.partial_fit(batch).unwrap();
    let got = streamed.finalize_fit().unwrap_err();
    assert!(matches!(got, Error::InvalidInput(_)), "got: {got}");
    for err in [&got, &want] {
        assert!(err.to_string().contains("collides"), "got: {err}");
        assert!(err.to_string().contains("x_bin_0"), "got: {err}");
    }
}

#[test]
fn kbins_settings_between_batches() {
    let parts = messy_batches(3_000, 3);
    let whole = concat(&parts);

    // `n_bins` and `encode` keep the batches and apply at the next finalize.
    let mut t = KBinsDiscretizer::new().n_bins(3);
    t.partial_fit(parts[0].clone()).unwrap();
    t.finalize_fit().unwrap();
    let mut t = t.n_bins(6).encode(EncodeMode::OneHot);
    t.partial_fit(parts[1].clone()).unwrap();
    t.partial_fit(parts[2].clone()).unwrap();
    t.finalize_fit().unwrap();
    let mut want = KBinsDiscretizer::new().n_bins(6).encode(EncodeMode::OneHot);
    want.fit(whole.clone()).unwrap();
    assert!(same(
        &t.transform(whole.clone()).unwrap(),
        &want.transform(whole.clone()).unwrap()
    ));

    // A strategy that needs other statistics drops the batches.
    let mut t = KBinsDiscretizer::new();
    t.partial_fit(parts[0].clone()).unwrap();
    let mut t = t.strategy(BinStrategy::Quantile);
    let err = t.finalize_fit().unwrap_err();
    assert!(err.to_string().contains("no batch with rows"), "got: {err}");
}

/// The z-score rule needs only the mean and standard deviation.
#[test]
fn outlier_clipper_zscore_matches_fit() {
    let parts = messy_batches(10_000, 100);
    let whole = concat(&parts);
    for k in [0.5, 1.0, 3.0] {
        let make = || OutlierClipper::new().method(ClipMethod::ZScore { k });
        let mut eager = make();
        eager.fit(whole.clone()).unwrap();
        let mut streamed = make();
        streamed.fit_batches(parts.clone()).unwrap();
        let want = eager.transform(whole.clone()).unwrap();
        let got = streamed.transform(whole.clone()).unwrap();
        for name in ["a", "b"] {
            for (g, w) in column(&got, name).into_iter().zip(column(&want, name)) {
                match (g, w) {
                    (Some(g), Some(w)) if g.is_finite() && w.is_finite() => {
                        assert!((g - w).abs() <= 1e-9 * w.abs().max(1.0), "{name} {g} {w}");
                    }
                    // Nulls, `NaN` and infinities stay where they are.
                    (g, w) => assert!(
                        g == w || g.is_some_and(f64::is_nan) && w.is_some_and(f64::is_nan),
                        "{name} {g:?} {w:?}"
                    ),
                }
            }
        }
    }
}

#[test]
fn outlier_clipper_zscore_keeps_fits_edge_cases() {
    let method = ClipMethod::ZScore { k: 1.0 };
    // Constant columns, including one far from zero, and `[0, 0, 0, 0, 1000]`
    // (non-constant, so clipped), pass or clip exactly as in `fit`.
    let frame = df!(
        "constant" => [3.3; 5],
        "offset" => [1e9 + 0.1; 5],
        "spike" => [0.0, 0.0, 0.0, 0.0, 1000.0],
        "zero" => [-0.0, 0.0, 0.0, 0.0, 0.0]
    )
    .unwrap();
    let probe = df!(
        "constant" => [-1e9, 1e9],
        "offset" => [-1e9, 1e12],
        "spike" => [-1e9, 1e9],
        "zero" => [-1e9, 1e9]
    )
    .unwrap();
    let mut eager = OutlierClipper::new().method(method);
    eager.fit(frame.clone()).unwrap();
    let mut streamed = OutlierClipper::new().method(method);
    streamed.fit_batches([frame.clone()]).unwrap();
    let want = eager.transform(probe.clone()).unwrap();
    let got = streamed.transform(probe.clone()).unwrap();
    for name in ["constant", "offset", "zero"] {
        assert_eq!(column(&got, name), column(&want, name), "{name}");
        assert_eq!(column(&got, name), column(&probe, name), "{name}");
    }
    let (g, w) = (column(&got, "spike"), column(&want, "spike"));
    for (g, w) in g.iter().zip(&w) {
        assert!((g.unwrap() - w.unwrap()).abs() <= 1e-9 * w.unwrap().abs());
    }

    // A spread near 1e154: `fit`'s sum of squares overflows and passes the
    // column through, the running variance does not.
    let wide = df!("x" => [0.0, 2e154]).unwrap();
    let mut eager = OutlierClipper::new().method(method);
    eager.fit(wide.clone()).unwrap();
    let mut streamed = OutlierClipper::new().method(method);
    streamed.fit_batches([wide]).unwrap();
    let far = df!("x" => [-1e300, 1e300]).unwrap();
    assert_eq!(
        column(&eager.transform(far.clone()).unwrap(), "x"),
        [Some(-1e300), Some(1e300)]
    );
    let clipped = column(&streamed.transform(far).unwrap(), "x");
    assert!(clipped[0].unwrap() > -1e155 && clipped[1].unwrap() < 3e154);

    // An all-NaN column is an error as in `fit`.
    let nan = df!("x" => [f64::NAN, f64::NAN]).unwrap();
    let want = OutlierClipper::new().method(method).fit(nan.clone());
    let mut streamed = OutlierClipper::new().method(method);
    streamed.partial_fit(nan).unwrap();
    assert_eq!(
        streamed.finalize_fit().unwrap_err().to_string(),
        want.unwrap_err().to_string()
    );
}

#[test]
fn outlier_clipper_rejects_what_a_stream_cannot_fit() {
    let batch = df!("x" => [1.0, 2.0, 3.0, 4.0, 50.0]).unwrap();

    let mut mad = OutlierClipper::new().method(ClipMethod::MAD { k: 3.0 });
    let err = mad.partial_fit(batch.clone()).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
    assert!(err.to_string().contains("MAD"), "got: {err}");
    assert!(
        mad.finalize_fit()
            .unwrap_err()
            .to_string()
            .contains("no batch with rows")
    );

    #[cfg(not(feature = "quantiles"))]
    {
        let err = OutlierClipper::new()
            .partial_fit(batch.clone())
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(err.to_string().contains("quantiles"), "got: {err}");
        assert!(err.to_string().contains("IQR"), "got: {err}");
    }

    // `k` is validated before any batch is read, as in `fit`.
    for k in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut t = OutlierClipper::new().method(ClipMethod::ZScore { k });
        let err = t.partial_fit(batch.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(err.to_string().contains("invalid multiplier"), "got: {err}");
    }
}

#[test]
fn outlier_clipper_explicit_columns_track_only_those() {
    let mut t = OutlierClipper::new()
        .columns(&["a"])
        .method(ClipMethod::ZScore { k: 1.0 });
    // Other columns, even Float64 ones that differ between batches, are
    // ignored.
    t.partial_fit(df!("a" => [1.0, 2.0], "b" => [1.0, 2.0]).unwrap())
        .unwrap();
    t.partial_fit(df!("a" => [3.0, 4.0], "c" => ["x", "y"]).unwrap())
        .unwrap();
    t.partial_fit(df!("a" => [3.0, 4.0]).unwrap()).unwrap();
    t.finalize_fit().unwrap();
    // `b` passes through unclipped.
    let out = t
        .transform(df!("a" => [-1e9], "b" => [-1e9]).unwrap())
        .unwrap();
    assert_eq!(column(&out, "b"), [Some(-1e9)]);
    assert!(column(&out, "a")[0].unwrap() > -10.0);

    // The listed column must be there and `Float64` in every batch.
    let err = t.partial_fit(df!("b" => [1.0]).unwrap()).unwrap_err();
    assert!(err.to_string().contains("'a' not found"), "got: {err}");
    let err = t.partial_fit(df!("a" => [1_i64]).unwrap()).unwrap_err();
    assert!(err.to_string().contains("expected Float64"), "got: {err}");
    t.finalize_fit().unwrap();

    // An empty list is an error, and a new list drops the batches.
    let err = OutlierClipper::new()
        .columns(&[])
        .method(ClipMethod::ZScore { k: 1.0 })
        .partial_fit(df!("a" => [1.0]).unwrap())
        .unwrap_err();
    assert!(err.to_string().contains("no columns to clip"), "got: {err}");
    let mut t = t.columns(&["a", "a"]);
    assert!(matches!(
        t.transform(df!("a" => [1.0]).unwrap()),
        Err(Error::NotFitted(_))
    ));
    let err = t.finalize_fit().unwrap_err();
    assert!(err.to_string().contains("no batch with rows"), "got: {err}");
    // A repeated column is tracked once.
    t.partial_fit(df!("a" => [1.0, 2.0, 9.0]).unwrap()).unwrap();
    t.finalize_fit().unwrap();
}

#[test]
fn outlier_clipper_method_between_batches() {
    let parts = messy_batches(3_000, 3);
    let whole = concat(&parts);
    // Another `k` keeps the batches.
    let mut t = OutlierClipper::new().method(ClipMethod::ZScore { k: 3.0 });
    t.partial_fit(parts[0].clone()).unwrap();
    t.finalize_fit().unwrap();
    let mut t = t.method(ClipMethod::ZScore { k: 1.0 });
    t.partial_fit(parts[1].clone()).unwrap();
    t.partial_fit(parts[2].clone()).unwrap();
    t.finalize_fit().unwrap();
    let mut want = OutlierClipper::new().method(ClipMethod::ZScore { k: 1.0 });
    want.fit_batches(parts.clone()).unwrap();
    assert!(same(
        &t.transform(whole.clone()).unwrap(),
        &want.transform(whole).unwrap()
    ));

    // Another kind of statistics drops them, and a fit that is not fitted
    // yet.
    let mut t = t.method(ClipMethod::IQR { k: 1.5 });
    assert!(matches!(
        t.transform(parts[0].clone()),
        Err(Error::NotFitted(_))
    ));
    let err = t.finalize_fit().unwrap_err();
    assert!(err.to_string().contains("no batch with rows"), "got: {err}");
}

// ---------------------------------------------------------------------------
// The contract of `FitPartial`, for every transformer
// ---------------------------------------------------------------------------

/// Two frames with two spread-out `Float64` columns and a string column, for
/// the contract tests.
fn contract_batches() -> Vec<DataFrame> {
    let rows = 60;
    (0..3)
        .map(|k| {
            let a: Vec<f64> = (0..rows)
                .map(|i| ((i * 7 + k * 13) % 41) as f64 + 0.5 * k as f64)
                .collect();
            let b: Vec<f64> = (0..rows)
                .map(|i| (((i * 11 + k * 5) % 53) as f64).powi(2))
                .collect();
            let label: Vec<String> = (0..rows).map(|i| format!("l{}", i % 4)).collect();
            df!("a" => a, "b" => b, "label" => label).unwrap()
        })
        .collect()
}

/// Batches, the probe frame and the reference output of a fit on all batches.
fn contract_setup<T>(make: &impl Fn() -> T) -> (Vec<DataFrame>, DataFrame, DataFrame)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let parts = contract_batches();
    let probe = concat(&parts);
    let reference = contract_fitted(make, &parts, &probe);
    (parts, probe, reference)
}

/// Transform the probe with a transformer fitted on `batches`.
fn contract_fitted<T>(make: &impl Fn() -> T, batches: &[DataFrame], probe: &DataFrame) -> DataFrame
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let mut t = make();
    t.fit_batches(batches.to_vec()).unwrap();
    t.transform(probe.clone()).unwrap()
}

fn contract_empty_batches<T>(make: &impl Fn() -> T)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let (parts, probe, reference) = contract_setup(make);
    // Empty batches are skipped, wherever they are.
    let empty = parts[0].clear();
    let mut with_empty = make();
    with_empty
        .fit_batches([
            empty.clone(),
            parts[0].clone(),
            empty.clone(),
            parts[1].clone(),
            parts[2].clone(),
            empty.clone(),
        ])
        .unwrap();
    assert!(same(
        &with_empty.transform(probe.clone()).unwrap(),
        &reference
    ));
    // Also an empty batch with no columns at all.
    let mut with_blank = make();
    with_blank.partial_fit(DataFrame::empty()).unwrap();
    // A stream of only empty batches has nothing to fit.
    let mut t = make();
    let err = t.fit_batches([empty.clone(), empty]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
    assert!(err.to_string().contains("no batch with rows"), "got: {err}");
}

fn contract_finalize_without_batches<T>(make: &impl Fn() -> T)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let (_, probe, _) = contract_setup(make);
    // Finalize with no batch at all is an error, and the transformer is not
    // fitted.
    let mut t = make();
    let err = t.finalize_fit().unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
    assert!(err.to_string().contains("no batch with rows"), "got: {err}");
    assert!(matches!(
        t.transform(probe.clone()),
        Err(Error::NotFitted(_))
    ));
}

fn contract_schema_mismatch<T>(make: &impl Fn() -> T)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let (parts, probe, reference) = contract_setup(make);
    // A batch whose Float64 columns differ from the first is rejected
    // without changing anything, mid-stream and after `finalize_fit`.
    let a: Vec<f64> = column(&parts[0], "a").into_iter().flatten().collect();
    let b: Vec<f64> = column(&parts[0], "b").into_iter().flatten().collect();
    let b_int: Vec<i64> = b.iter().map(|v| *v as i64).collect();
    let bad = [
        (df!("a" => &a).unwrap(), "missing"),
        (df!("a" => &a, "b" => &b_int).unwrap(), "expected Float64"),
        (
            df!("a" => &a, "b" => &b, "c" => &a).unwrap(),
            "not in the first batch",
        ),
    ];
    let mut t = make();
    t.partial_fit(parts[0].clone()).unwrap();
    for (batch, needle) in &bad {
        let err = t.partial_fit(batch.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(err.to_string().contains(needle), "got: {err}");
    }
    t.partial_fit(parts[1].clone()).unwrap();
    t.partial_fit(parts[2].clone()).unwrap();
    t.finalize_fit().unwrap();
    // The rejected batches added nothing: the fit equals one without them.
    assert!(same(&t.transform(probe.clone()).unwrap(), &reference));
    for (batch, _) in &bad {
        assert!(t.partial_fit(batch.clone()).is_err());
        // A rejected batch does not unfit the transformer either.
        assert!(same(&t.transform(probe.clone()).unwrap(), &reference));
    }
    t.finalize_fit().unwrap();
    assert!(same(&t.transform(probe.clone()).unwrap(), &reference));
}

fn contract_first_batch_fixes_columns<T>(make: &impl Fn() -> T)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let (parts, probe, reference) = contract_setup(make);
    // The first batch fixes the columns: one without Float64 columns is
    // rejected and a later Float64 batch can still start the fit.
    let mut t = make();
    let err = t.partial_fit(df!("label" => ["a"]).unwrap()).unwrap_err();
    assert!(err.to_string().contains("no Float64 columns"), "got: {err}");
    let err = t.finalize_fit().unwrap_err();
    assert!(err.to_string().contains("no batch with rows"), "got: {err}");
    for part in &parts {
        t.partial_fit(part.clone()).unwrap();
    }
    t.finalize_fit().unwrap();
    assert!(same(&t.transform(probe.clone()).unwrap(), &reference));
}

fn contract_resume<T>(make: &impl Fn() -> T)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let (parts, probe, reference) = contract_setup(make);
    // Resuming: not fitted between `partial_fit` and `finalize_fit`, and a
    // later `finalize_fit` covers every batch seen so far.
    let mut t = make();
    t.partial_fit(parts[0].clone()).unwrap();
    assert!(matches!(
        t.transform(probe.clone()),
        Err(Error::NotFitted(_))
    ));
    t.finalize_fit().unwrap();
    let first_only = t.transform(probe.clone()).unwrap();
    assert!(same(
        &first_only,
        &contract_fitted(make, &parts[..1], &probe)
    ));
    t.partial_fit(parts[1].clone()).unwrap();
    assert!(matches!(
        t.transform(probe.clone()),
        Err(Error::NotFitted(_))
    ));
    t.partial_fit(parts[2].clone()).unwrap();
    t.finalize_fit().unwrap();
    assert!(same(&t.transform(probe.clone()).unwrap(), &reference));
}

fn contract_restart<T>(make: &impl Fn() -> T)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let (parts, probe, _) = contract_setup(make);
    // `reset_partial_fit`, `fit_batches` and `fit` each start over.
    let only_last = contract_fitted(make, &parts[2..], &probe);
    let mut t = make();
    t.partial_fit(parts[0].clone()).unwrap();
    t.reset_partial_fit();
    assert!(matches!(
        t.transform(probe.clone()),
        Err(Error::NotFitted(_))
    ));
    let err = t.finalize_fit().unwrap_err();
    assert!(err.to_string().contains("no batch with rows"), "got: {err}");
    t.partial_fit(parts[2].clone()).unwrap();
    t.finalize_fit().unwrap();
    assert!(same(&t.transform(probe.clone()).unwrap(), &only_last));

    t.partial_fit(parts[0].clone()).unwrap();
    t.fit_batches([parts[2].clone()]).unwrap();
    assert!(same(&t.transform(probe.clone()).unwrap(), &only_last));

    // An eager `fit` drops the batches seen before it.
    let mut t = make();
    t.partial_fit(parts[0].clone()).unwrap();
    t.fit(parts[2].clone()).unwrap();
    t.partial_fit(parts[2].clone()).unwrap();
    t.finalize_fit().unwrap();
    assert!(same(&t.transform(probe.clone()).unwrap(), &only_last));
}

fn contract_single_batch<T>(make: &impl Fn() -> T, exact_single_batch: bool)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    let (parts, probe, _) = contract_setup(make);
    let only_last = contract_fitted(make, &parts[2..], &probe);
    // One batch is `fit`: exactly where no quantile is estimated.
    let mut eager = make();
    eager.fit(parts[2].clone()).unwrap();
    let want = eager.transform(probe.clone()).unwrap();
    if exact_single_batch {
        assert!(same(&only_last, &want));
    }
}

/// Run the whole contract on one transformer. `exact_single_batch` is whether
/// a batched fit on one batch matches `fit` exactly, which only the
/// transformers without quantile estimates satisfy; the others are compared on
/// larger data in the accuracy tests above.
fn check_contract<T>(make: impl Fn() -> T, exact_single_batch: bool)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FitPartial<DataFrame>,
{
    contract_empty_batches(&make);
    contract_finalize_without_batches(&make);
    contract_schema_mismatch(&make);
    contract_first_batch_fixes_columns(&make);
    contract_resume(&make);
    contract_restart(&make);
    contract_single_batch(&make, exact_single_batch);
}

#[test]
fn kbins_uniform_follows_the_contract() {
    check_contract(|| KBinsDiscretizer::new().n_bins(4), true);
    check_contract(
        || KBinsDiscretizer::new().n_bins(4).encode(EncodeMode::OneHot),
        true,
    );
}

#[test]
fn outlier_clipper_zscore_follows_the_contract() {
    // The running mean and variance differ from `fit` by rounding, so the
    // single-batch comparison is left to `outlier_clipper_zscore_matches_fit`.
    check_contract(
        || OutlierClipper::new().method(ClipMethod::ZScore { k: 1.0 }),
        false,
    );
}

#[cfg(feature = "quantiles")]
mod gated_contract {
    use super::*;

    #[test]
    fn robust_scaler_follows_the_contract() {
        check_contract(RobustScaler::new, false);
        check_contract(|| RobustScaler::new().with_centering(false), false);
    }

    #[test]
    fn winsorizer_follows_the_contract() {
        check_contract(Winsorizer::new, false);
        // The exact extremes make this one exact.
        check_contract(|| Winsorizer::new().quantiles(0.0, 1.0), true);
    }

    #[test]
    fn outlier_clipper_iqr_follows_the_contract() {
        check_contract(OutlierClipper::new, false);
    }

    #[test]
    fn kbins_quantile_follows_the_contract() {
        check_contract(
            || {
                KBinsDiscretizer::new()
                    .n_bins(4)
                    .strategy(BinStrategy::Quantile)
            },
            false,
        );
        check_contract(
            || {
                KBinsDiscretizer::new()
                    .n_bins(3)
                    .strategy(BinStrategy::Quantile)
                    .encode(EncodeMode::OneHotDropFirst)
            },
            false,
        );
    }

    #[test]
    fn quantile_transformer_follows_the_contract() {
        check_contract(QuantileTransformer::new, false);
        check_contract(
            || QuantileTransformer::new().output_distribution(OutputDistribution::Normal),
            false,
        );
    }
}

// ---------------------------------------------------------------------------
// `fit`'s rules on the streamed path (quantile transformers)
// ---------------------------------------------------------------------------

/// Fit `fit` and a batched fit on the same invalid or degenerate input and
/// require the same error text, ignoring which method names itself.
#[cfg(feature = "quantiles")]
fn assert_same_error<T>(make: impl Fn() -> T, batch: DataFrame)
where
    T: Fit<DataFrame, Output = ()> + FitPartial<DataFrame>,
{
    let want = make().fit(batch.clone()).unwrap_err();
    let mut streamed = make();
    let got = streamed
        .partial_fit(batch)
        .and_then(|()| streamed.finalize_fit())
        .unwrap_err();
    assert_eq!(
        std::mem::discriminant(&want),
        std::mem::discriminant(&got),
        "{want} vs {got}"
    );
    let strip = |e: &Error| {
        e.to_string()
            .replace("partial_fit", "fit")
            .replace("finalize_fit", "fit")
    };
    assert_eq!(strip(&got), strip(&want));
}

#[cfg(feature = "quantiles")]
#[test]
fn non_finite_and_degenerate_columns_are_rejected_as_in_fit() {
    let nan = df!("x" => [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]).unwrap();
    let nulls = df!("x" => [None::<f64>, None]).unwrap();
    let constant = df!("x" => [4.0, 4.0, 4.0]).unwrap();
    for batch in [nan, nulls] {
        assert_same_error(RobustScaler::new, batch.clone());
        assert_same_error(Winsorizer::new, batch.clone());
        assert_same_error(OutlierClipper::new, batch.clone());
        assert_same_error(
            || KBinsDiscretizer::new().strategy(BinStrategy::Quantile),
            batch.clone(),
        );
        assert_same_error(QuantileTransformer::new, batch);
    }
    // Zero IQR: rejected by the robust scaler, with the same message.
    assert_same_error(RobustScaler::new, constant.clone());
    assert_same_error(
        || RobustScaler::new().with_scaling(false),
        df!("x" => [f64::NAN]).unwrap(),
    );

    // The rest pass a constant column through, or give it one bin.
    let probe = df!("x" => [-1e9, 4.0, 1e9]).unwrap();
    macro_rules! same_output {
        ($make:expr) => {{
            let mut eager = $make;
            eager.fit(constant.clone()).unwrap();
            let mut streamed = $make;
            streamed.fit_batches([constant.clone()]).unwrap();
            assert!(same(
                &streamed.transform(probe.clone()).unwrap(),
                &eager.transform(probe.clone()).unwrap()
            ));
        }};
    }
    same_output!(Winsorizer::new());
    same_output!(OutlierClipper::new());
    same_output!(KBinsDiscretizer::new().strategy(BinStrategy::Quantile));
    same_output!(QuantileTransformer::new());
    same_output!(QuantileTransformer::new().output_distribution(OutputDistribution::Normal));
}

#[cfg(feature = "quantiles")]
#[test]
fn settings_are_validated_before_any_batch_is_read() {
    let batch = df!("x" => [1.0, 2.0, 3.0, 4.0]).unwrap();
    for (lower, upper) in [
        (0.5, 0.5),
        (0.9, 0.1),
        (-0.1, 0.9),
        (0.1, 1.1),
        (f64::NAN, 0.9),
    ] {
        let mut t = Winsorizer::new().quantiles(lower, upper);
        let err = t.partial_fit(batch.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(err.to_string().contains("invalid quantiles"), "got: {err}");
        let err = t.finalize_fit().unwrap_err();
        assert!(err.to_string().contains("no batch with rows"), "got: {err}");
    }
    let mut t = QuantileTransformer::new().n_quantiles(0);
    let err = t.partial_fit(batch.clone()).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
    assert!(err.to_string().contains("n_quantiles"), "got: {err}");

    // Quantiles changed between `partial_fit` and `finalize_fit` are checked
    // again, and a valid change applies without losing the batches.
    let mut t = Winsorizer::new();
    t.partial_fit(batch.clone()).unwrap();
    let mut t = t.quantiles(0.9, 0.1);
    let err = t.finalize_fit().unwrap_err();
    assert!(err.to_string().contains("invalid quantiles"), "got: {err}");
    let mut t = t.quantiles(0.0, 1.0);
    t.finalize_fit().unwrap();
    let out = t.transform(df!("x" => [-9.0, 9.0]).unwrap()).unwrap();
    assert_eq!(column(&out, "x"), [Some(1.0), Some(4.0)]);
}

#[cfg(feature = "quantiles")]
#[test]
fn winsorizer_explicit_columns_track_only_those() {
    let mut t = Winsorizer::new().columns(&["a"]).quantiles(0.0, 1.0);
    t.partial_fit(df!("a" => [1.0, 5.0], "b" => [1.0, 2.0]).unwrap())
        .unwrap();
    // Other columns may change dtype, appear or vanish.
    t.partial_fit(df!("a" => [2.0, 3.0], "b" => ["x", "y"]).unwrap())
        .unwrap();
    t.partial_fit(df!("a" => [2.0], "c" => [1.5]).unwrap())
        .unwrap();
    t.finalize_fit().unwrap();
    let out = t
        .transform(df!("a" => [-9.0, 9.0], "b" => [-9.0, 9.0]).unwrap())
        .unwrap();
    assert_eq!(column(&out, "a"), [Some(1.0), Some(5.0)]);
    assert_eq!(column(&out, "b"), [Some(-9.0), Some(9.0)]);

    // The listed column must be there and `Float64` in every batch, and the
    // first batch must hold it.
    let err = t.partial_fit(df!("b" => [1.0]).unwrap()).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
    assert!(err.to_string().contains("'a' not found"), "got: {err}");
    let err = t.partial_fit(df!("a" => ["x"]).unwrap()).unwrap_err();
    assert!(err.to_string().contains("expected Float64"), "got: {err}");
    let mut fresh = Winsorizer::new().columns(&["a"]);
    assert!(fresh.partial_fit(df!("b" => [1.0]).unwrap()).is_err());
    assert!(
        fresh
            .finalize_fit()
            .unwrap_err()
            .to_string()
            .contains("no batch with rows")
    );
    // The rejected batches changed nothing.
    t.finalize_fit().unwrap();
    let again = t
        .transform(df!("a" => [-9.0, 9.0], "b" => [-9.0, 9.0]).unwrap())
        .unwrap();
    assert!(same(&again, &out));

    // An empty list is an error, as in `fit`.
    let err = Winsorizer::new()
        .columns(&[])
        .partial_fit(df!("a" => [1.0]).unwrap())
        .unwrap_err();
    assert!(
        err.to_string().contains("no columns to winsorize"),
        "got: {err}"
    );

    // New columns drop the batches and the fit.
    let mut t = t.columns(&["b"]);
    assert!(matches!(
        t.transform(df!("a" => [1.0], "b" => [1.0]).unwrap()),
        Err(Error::NotFitted(_))
    ));
    assert!(t.finalize_fit().is_err());
}

#[cfg(feature = "quantiles")]
#[test]
fn robust_scaler_settings_mid_stream_keep_the_batches() {
    let values = sample(Dist::Uniform, 3_000, 21);
    let parts = batches(&values, 3, Order::Same);
    let mut t = RobustScaler::new();
    t.partial_fit(parts[0].clone()).unwrap();
    t.finalize_fit().unwrap();
    let mut t = t.with_centering(false);
    assert!(matches!(
        t.transform(parts[0].clone()),
        Err(Error::NotFitted(_))
    ));
    t.partial_fit(parts[1].clone()).unwrap();
    let mut t = t.with_scaling(false).with_scaling(true);
    t.partial_fit(parts[2].clone()).unwrap();
    t.finalize_fit().unwrap();

    let mut want = RobustScaler::new().with_centering(false);
    want.fit_batches(parts).unwrap();
    assert_eq!(robust_params(&t), robust_params(&want));
    assert_eq!(robust_params(&t).0, 0.0);
}

#[cfg(feature = "quantiles")]
#[test]
fn quantile_transformer_grid_size_counts_every_row() {
    // `fit` caps `n_quantiles` at the number of rows, nulls and NaN included:
    // four rows give a four-point grid over the two finite values, where the
    // two finite rows alone give the two-point grid `[min, max]`.
    let padded = df!("x" => [Some(1.0), None, Some(f64::NAN), Some(5.0)]).unwrap();
    let bare = df!("x" => [1.0, 5.0]).unwrap();
    let probe = df!("x" => [1.0, 2.0, 3.0, 5.0]).unwrap();
    let ranks = |batches: Vec<DataFrame>| {
        let mut t = QuantileTransformer::new();
        t.fit_batches(batches).unwrap();
        column(&t.transform(probe.clone()).unwrap(), "x")
    };
    let mut eager = QuantileTransformer::new();
    eager.fit(padded.clone()).unwrap();
    let eager_padded = column(&eager.transform(probe.clone()).unwrap(), "x");
    let got = ranks(vec![padded.clone()]);
    let two_points = ranks(vec![bare]);
    assert_eq!(two_points[1], Some(0.25));
    assert_ne!(got[1], two_points[1], "{got:?}");
    // The digest places values at rank midpoints (see the docs), so the grid
    // differs from `fit`'s by up to half a sample in rank.
    for (g, w) in got.iter().zip(&eager_padded) {
        assert!(
            (g.unwrap() - w.unwrap()).abs() <= 0.25,
            "{got:?} vs {eager_padded:?}"
        );
    }

    // Rows add up across batches: four rows of which two are finite.
    let split = ranks(vec![
        df!("x" => [Some(1.0), None]).unwrap(),
        df!("x" => [Some(f64::NAN), Some(5.0)]).unwrap(),
    ]);
    assert_eq!(split, got);

    // A smaller `n_quantiles` is used as it is, and one gives a single
    // reference, a degenerate grid, as in `fit`.
    let big = frame(&sample(Dist::Uniform, 500, 22));
    let mut one = QuantileTransformer::new().n_quantiles(1);
    one.fit_batches([big.clone()]).unwrap();
    let mut eager_one = QuantileTransformer::new().n_quantiles(1);
    eager_one.fit(big.clone()).unwrap();
    assert!(same(
        &one.transform(big.clone()).unwrap(),
        &eager_one.transform(big.clone()).unwrap()
    ));
    let mut five = QuantileTransformer::new().n_quantiles(5);
    five.fit_batches([big.clone()]).unwrap();
    let ranks = column(&five.transform(big).unwrap(), "x");
    let on_grid = ranks
        .iter()
        .filter(|r| [0.0, 0.25, 0.5, 0.75, 1.0].contains(&r.unwrap()))
        .count();
    assert!(on_grid <= 5 && ranks.iter().any(|r| r.unwrap() == 0.0));
    // On skewed data a two-point grid would put the ranks on a straight line
    // between the extremes, far from the five-point grid of `fit`.
    let skewed = frame(&sample(Dist::Skewed, 2_000, 24));
    let mut five = QuantileTransformer::new().n_quantiles(5);
    five.fit_batches([skewed.clone()]).unwrap();
    let mut eager_five = QuantileTransformer::new().n_quantiles(5);
    eager_five.fit(skewed.clone()).unwrap();
    let got = column(&five.transform(skewed.clone()).unwrap(), "x");
    let want = column(&eager_five.transform(skewed).unwrap(), "x");
    for (g, w) in got.iter().zip(&want) {
        let diff = (g.unwrap() - w.unwrap()).abs();
        assert!(diff <= 0.05, "five-point grid off by {diff}");
    }
}

#[cfg(feature = "quantiles")]
#[test]
fn quantile_transformer_n_quantiles_between_batches() {
    let values = sample(Dist::Uniform, 2_000, 23);
    let parts = batches(&values, 4, Order::Same);
    let mut t = QuantileTransformer::new().n_quantiles(10);
    t.partial_fit(parts[0].clone()).unwrap();
    t.finalize_fit().unwrap();
    let mut t = t.n_quantiles(50);
    assert!(matches!(
        t.transform(parts[0].clone()),
        Err(Error::NotFitted(_))
    ));
    for part in &parts[1..] {
        t.partial_fit(part.clone()).unwrap();
    }
    t.finalize_fit().unwrap();
    let mut want = QuantileTransformer::new().n_quantiles(50);
    want.fit_batches(parts.clone()).unwrap();
    assert!(same(
        &t.transform(parts[0].clone()).unwrap(),
        &want.transform(parts[0].clone()).unwrap()
    ));
}

/// Heavily tied values collapse repeated edges, so some bins are unreachable
/// in `fit`; the streamed path collapses them the same way and leaves no gap
/// in the ordinal indices.
#[cfg(feature = "quantiles")]
#[test]
fn kbins_quantile_collapses_duplicate_edges() {
    let mut seed = 31;
    let mut values: Vec<f64> = vec![0.0; 7_000];
    values.extend((0..3_000).map(|_| 1.0 + lcg(&mut seed) * 9.0));
    let mut shuffle = 5;
    for i in (1..values.len()).rev() {
        values.swap(i, (lcg(&mut shuffle) * (i + 1) as f64) as usize);
    }
    let whole = frame(&values);

    let make = || {
        KBinsDiscretizer::new()
            .n_bins(10)
            .strategy(BinStrategy::Quantile)
    };
    let mut eager = make();
    eager.fit(whole.clone()).unwrap();
    let mut streamed = make();
    streamed
        .fit_batches(batches(&values, 50, Order::Same))
        .unwrap();
    let effective = streamed.effective_bins("x").unwrap();
    let want = eager.effective_bins("x").unwrap();
    assert!(effective < 10, "ties collapse edges: {effective}");
    assert!(effective.abs_diff(want) <= 1, "{effective} vs {want}");

    // Every ordinal index below the bin count is used: no unreachable bin.
    let bins = column(&streamed.transform(whole.clone()).unwrap(), "x");
    let mut used = vec![false; effective];
    for b in bins {
        used[b.unwrap() as usize] = true;
    }
    assert!(used.iter().all(|u| *u), "{used:?}");

    // One-hot output has one column per effective bin, and the first bin
    // (all the zeros) is dropped by `OneHotDropFirst`.
    let mut drop_first = make().encode(EncodeMode::OneHotDropFirst);
    drop_first
        .fit_batches(batches(&values, 50, Order::Same))
        .unwrap();
    let out = drop_first.transform(whole).unwrap();
    let names = out.get_column_names();
    let bin_columns = names.iter().filter(|n| n.starts_with("x_bin_")).count();
    assert_eq!(bin_columns, effective - 1);
}

/// With more bins than the digest has centroids the edges lose resolution
/// but stay valid: ascending, within the data range, and every value lands
/// in a bin.
#[cfg(feature = "quantiles")]
#[test]
fn kbins_quantile_with_many_bins_stays_valid() {
    let values = sample(Dist::Skewed, 5_000, 41);
    let whole = frame(&values);
    for n_bins in [100, 500, 2_000] {
        let mut t = KBinsDiscretizer::new()
            .n_bins(n_bins)
            .strategy(BinStrategy::Quantile);
        t.fit_batches(batches(&values, 10, Order::Same)).unwrap();
        let effective = t.effective_bins("x").unwrap();
        assert!((2..=n_bins).contains(&effective));
        let bins = column(&t.transform(whole.clone()).unwrap(), "x");
        assert!(bins.iter().all(|b| (b.unwrap() as usize) < effective));
    }
}

#[cfg(feature = "quantiles")]
#[test]
fn nulls_nan_and_infinities_are_left_out_of_the_quantiles() {
    // The same finite values with and without the bad ones in between.
    let values = sample(Dist::Uniform, 2_000, 51);
    let clean = batches(&values, 4, Order::Same);
    let dirty: Vec<DataFrame> = values
        .chunks(500)
        .map(|c| {
            let mut v: Vec<Option<f64>> = c.iter().copied().map(Some).collect();
            v.insert(3, None);
            v.insert(100, Some(f64::NAN));
            v.insert(200, Some(f64::INFINITY));
            v.insert(300, Some(f64::NEG_INFINITY));
            df!("x" => v).unwrap()
        })
        .collect();
    let probe = df!("x" => [-1e15, 100.0, 500.0, 900.0, 1e15]).unwrap();

    macro_rules! check {
        ($make:expr) => {{
            let mut a = $make;
            a.fit_batches(
                clean
                    .iter()
                    .map(|f| f.select(["x"]).unwrap())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let mut b = $make;
            b.fit_batches(dirty.clone()).unwrap();
            assert!(same(
                &a.transform(probe.clone()).unwrap(),
                &b.transform(probe.clone()).unwrap()
            ));
        }};
    }
    check!(RobustScaler::new());
    check!(Winsorizer::new());
    check!(OutlierClipper::new());
    check!(KBinsDiscretizer::new().strategy(BinStrategy::Quantile));
}

/// Above half of the values tied, `fit` finds a zero IQR; the streamed IQR
/// can be a tiny positive number, as documented on the `RobustScaler` impl.
#[cfg(feature = "quantiles")]
#[test]
fn robust_scaler_with_just_over_half_tied_values_can_differ_from_fit() {
    let n = 20_000;
    let tied = (n as f64 * 0.505) as usize;
    let mut seed = 3;
    let mut values = vec![5.0; tied];
    values.extend((0..n - tied).map(|_| lcg(&mut seed) * 10.0));
    let mut shuffle = 5;
    for i in (1..values.len()).rev() {
        values.swap(i, (lcg(&mut shuffle) * (i + 1) as f64) as usize);
    }
    let err = RobustScaler::new().fit(frame(&values)).unwrap_err();
    assert!(err.to_string().contains("zero IQR"), "got: {err}");

    let mut t = RobustScaler::new();
    t.fit_batches(batches(&values, 100, Order::Same)).unwrap();
    let (center, scale) = robust_params(&t);
    assert!((center - 5.0).abs() < 1e-3 && scale > 0.0 && scale < 1e-3);
}
