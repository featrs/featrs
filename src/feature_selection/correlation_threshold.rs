//! Correlation-based feature selection.
//!
//! Provides [`CorrelationThreshold`], which removes features that are highly
//! correlated with other features. For each group of mutually correlated
//! columns above a configurable threshold, only the first (in input order) is
//! kept, reducing multicollinearity and redundant features.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{fitted_state, subset_names};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{f64_column, require_f64_columns};
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::cmp::Ordering;
use std::sync::OnceLock;

/// Method used to measure pairwise feature correlation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CorrelationMethod {
    /// Pearson product-moment correlation coefficient (linear correlation).
    Pearson,
    /// Spearman's rank correlation (rank-transform each column, then Pearson).
    Spearman,
}

/// Remove features that are highly correlated with other features.
///
/// Starting from the first `Float64` column, each feature that has an absolute
/// correlation greater than or equal to `threshold` with any already-selected
/// column is dropped. This keeps a single representative from each group of
/// mutually correlated columns, in input order.
///
/// Only `Float64` columns are considered; columns of other dtypes are silently
/// dropped from the output.
///
/// Correlations are computed over rows where both values are present and
/// finite; null and non-finite (`NaN`/`±Inf`) values are skipped pairwise. When
/// a correlation is undefined (e.g. a constant column produces a zero standard
/// deviation), it is treated as `0.0`, so the column is retained whenever the
/// threshold is greater than `0.0`; at a threshold of exactly `0.0` such a
/// column is dropped like any other (`0.0 >= 0.0`). A pair of columns with
/// fewer than three complete rows is treated the same way: two points always
/// give a correlation of exactly `±1`, whatever their values, so that estimate
/// says nothing about the columns.
///
/// Changing a setting after fitting requires a new fit.
///
/// With the `parallel` cargo feature, `fit` compares the columns on the rayon
/// pool when the frame is large. The selected columns are the same either way.
///
/// # Example
///
/// ```rust
/// use featrs::feature_selection::CorrelationThreshold;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
/// let b = Column::from(Series::new("b".into(), &[2.0_f64, 4.0, 6.0]));
/// let df = DataFrame::new(3, vec![a, b])?;
///
/// let mut ct = CorrelationThreshold::new(); // threshold 0.9, Pearson
/// ct.fit(df.clone())?;
/// let kept = ct.transform(df)?;
/// assert_eq!(kept.width(), 1);
/// assert_eq!(kept.get_column_names()[0].as_str(), "a");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CorrelationThreshold {
    fitted: bool,
    threshold: f64,
    method: CorrelationMethod,
    selected_columns: Option<Vec<String>>,
}

impl CorrelationThreshold {
    fn reset_fit(&mut self) {
        self.fitted = false;
        self.selected_columns = None;
    }

    /// Create a new `CorrelationThreshold` transformer.
    ///
    /// Defaults to a `threshold` of `0.9` and the [`Pearson`](CorrelationMethod::Pearson)
    /// correlation method. Features with an absolute correlation greater than
    /// or equal to `threshold` with an already-selected feature are dropped.
    pub fn new() -> Self {
        Self {
            fitted: false,
            threshold: 0.9,
            method: CorrelationMethod::Pearson,
            selected_columns: None,
        }
    }

    /// Set the absolute-correlation threshold.
    ///
    /// A valid threshold is in the inclusive range `[0.0, 1.0]`. A threshold
    /// of `1.0` removes only perfectly correlated columns; `0.0` removes all
    /// but the first column. Values outside this range are rejected at fit time.
    pub fn threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self.reset_fit();
        self
    }

    /// Set the correlation method used to measure feature similarity.
    pub fn method(mut self, method: CorrelationMethod) -> Self {
        self.method = method;
        self.reset_fit();
        self
    }
}

impl Default for CorrelationThreshold {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for CorrelationThreshold {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.reset_fit();

        super::require_non_empty(&x, "CorrelationThreshold")?;
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(Error::InvalidInput(format!(
                "CorrelationThreshold: threshold must be in [0.0, 1.0], got {}.",
                self.threshold
            )));
        }

        let names = require_f64_columns(&x, "CorrelationThreshold")?;

        let mut features = Vec::with_capacity(names.len());
        for name in &names {
            let ca = f64_column(&x, name, "CorrelationThreshold", "fit")?;
            features.push(Feature::new(ca));
        }

        // Greedily select: the first remaining column is kept and removes every
        // later column correlated (|r| >= threshold) with it. Each column is
        // thus tested against the kept columns in input order, up to its first
        // hit, and earlier columns win ties.
        let mut selected: Vec<String> = Vec::new();
        let mut remaining: Vec<usize> = (0..features.len()).collect();
        while let Some((&kept, later)) = remaining.split_first() {
            selected.push(names[kept].clone());
            let survives =
                |i: &usize| !features[*i].correlated(&features[kept], self.method, self.threshold);
            #[cfg(feature = "parallel")]
            if later.len().saturating_mul(x.height()) >= MIN_PARALLEL_VALUES {
                remaining = later.par_iter().copied().filter(survives).collect();
                continue;
            }
            remaining = later.iter().copied().filter(survives).collect();
        }

        if selected.is_empty() {
            return Err(Error::Computation(
                "CorrelationThreshold: no columns survived correlation filtering.".into(),
            ));
        }

        self.selected_columns = Some(selected);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for CorrelationThreshold {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let cols = fitted_state(
            self.fitted,
            self.selected_columns.as_ref(),
            "CorrelationThreshold",
            "transform",
        )?;
        if cols.is_empty() {
            return Err(Error::Computation(
                "CorrelationThreshold: no columns were selected.".into(),
            ));
        }
        super::take_columns(&x, cols)
    }
}

/// Fewest complete pairs from which `correlation` measures a correlation.
///
/// Two points always lie on a line, so their Pearson and Spearman correlations
/// are exactly `±1` and carry no information about the columns.
const MIN_COMPLETE_PAIRS: usize = 3;

/// The fewest values (columns times rows) compared on the rayon pool.
#[cfg(feature = "parallel")]
const MIN_PARALLEL_VALUES: usize = 1 << 16;

/// One `Float64` column during `fit`.
///
/// `missing` and `centred` together hold at most one value per row, so the
/// features of a frame take no more memory than its `Float64` columns.
struct Feature<'a> {
    values: &'a Float64Chunked,
    /// Rows whose value is null or not finite.
    missing: Vec<IdxSize>,
    /// The other rows' values (or ranks), centred on first use. `None` when
    /// their correlation is undefined.
    centred: OnceLock<Option<Centred>>,
}

impl<'a> Feature<'a> {
    fn new(values: &'a Float64Chunked) -> Self {
        let missing = (0..)
            .zip(values.iter())
            .filter(|(_, v)| !v.is_some_and(f64::is_finite))
            .map(|(row, _)| row)
            .collect();
        Self {
            values,
            missing,
            centred: OnceLock::new(),
        }
    }

    /// The values on the rows that neither `self` nor `other` misses.
    fn complete_with(&self, other: &Self) -> Vec<f64> {
        let mut complete = vec![true; self.values.len()];
        for &row in self.missing.iter().chain(&other.missing) {
            complete[row as usize] = false;
        }
        // Write every value and step past the complete ones only: a branch per
        // row would be mispredicted all the time on null-heavy columns.
        let mut out = vec![0.0; complete.len() + 1];
        let mut len = 0;
        self.values
            .downcast_iter()
            .flat_map(|chunk| chunk.values().iter())
            .zip(&complete)
            .for_each(|(&v, &keep)| {
                out[len] = v;
                len += usize::from(keep);
            });
        out.truncate(len);
        out
    }

    /// The values (or their ranks) on the rows that neither `self` nor `other`
    /// misses, centred. `None` when their correlation is undefined.
    fn centred_with(&self, other: &Self, method: CorrelationMethod) -> Option<Centred> {
        let values = self.complete_with(other);
        if values.len() < MIN_COMPLETE_PAIRS {
            return None;
        }
        match method {
            CorrelationMethod::Pearson => Centred::new(&values),
            CorrelationMethod::Spearman => Centred::new(&ranks_of(&values)),
        }
    }

    /// `centred_with(self)`, computed once.
    fn centred(&self, method: CorrelationMethod) -> Option<&Centred> {
        let centre = || self.centred_with(self, method);
        self.centred.get_or_init(centre).as_ref()
    }

    /// Whether `correlation(self, other).abs() >= threshold`, for a threshold
    /// in `[0, 1]`.
    ///
    /// Two columns that miss the same rows have all their other rows in common,
    /// whichever pair they are in, so each is centred (or ranked) only once and
    /// a pair costs one dot product. `dot` adds in a different order than
    /// `Centred::pearson`, so its result only decides when it is too far from
    /// the threshold for the order to matter.
    ///
    /// How far that is, with `n` rows, centred columns `a` and `b`, and
    /// `u = EPSILON / 2`:
    ///
    /// - Summed in any order, the computed `a·b` is within
    ///   `γ Σ|aᵢbᵢ| <= γ‖a‖‖b‖` of the exact one, where `γ = nu / (1 - nu)`. The
    ///   two orders thus differ by at most `2γ‖a‖‖b‖`. Both are divided by the
    ///   same computed `‖a‖‖b‖`, which is exact to a relative `γ + 3u`, and each
    ///   division adds at most `u`. The two `r` differ by about
    ///   `(n + 1) EPSILON`, and by less than `2n EPSILON` for any `n` that fits
    ///   in memory. Underflow adds nothing visible: a centred column spans at
    ///   least `1`, so `‖a‖‖b‖ >= 1/2` up to rounding.
    /// - `Centred::pearson` then moves an `|r|` within `4n EPSILON` of `1` to
    ///   `1`, which can only lift it to the threshold from that close to it.
    ///
    /// Together that is under `6n EPSILON`. `slack` is `8n EPSILON`, and the
    /// spare `2n EPSILON` covers rounding `r + slack` and `r - slack`.
    fn correlated(&self, other: &Self, method: CorrelationMethod, threshold: f64) -> bool {
        if self.missing != other.missing {
            return correlation(self, other, method).abs() >= threshold;
        }
        let (Some(a), Some(b)) = (self.centred(method), other.centred(method)) else {
            return 0.0 >= threshold;
        };
        let slack = 8.0 * a.values.len() as f64 * f64::EPSILON;
        let r = (dot(&a.values, &b.values) / (a.norm * b.norm)).abs();
        if r + slack < threshold {
            false
        } else if r - slack >= threshold {
            true
        } else {
            a.pearson(b).abs() >= threshold
        }
    }
}

/// Dot product summed in eight interleaved lanes, which the compiler can
/// vectorize. Rounds differently than a sum in row order.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a, a_tail), (b, b_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut lanes = [0.0; 8];
    for (x, y) in a.iter().zip(b) {
        for lane in 0..8 {
            lanes[lane] += x[lane] * y[lane];
        }
    }
    let tail: f64 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f64>() + tail
}

/// Compute the correlation between two columns following the selected method.
///
/// Rows where either value is null or not finite are excluded first (pairwise
/// complete observations). Returns `0.0` when fewer than `MIN_COMPLETE_PAIRS`
/// (three) complete pairs exist or when the correlation is undefined over the
/// complete pairs (zero variance), so an undefined correlation never falsely drops a
/// feature. Two pairs are not enough: any two points give exactly `±1` for both
/// methods, whatever their values.
///
/// For [`Spearman`](CorrelationMethod::Spearman), ranks are computed from the
/// aligned complete pairs of *both* columns, so a value missing from one
/// column does not affect the ranking of the other.
fn correlation(a: &Feature, b: &Feature, method: CorrelationMethod) -> f64 {
    match (a.centred_with(b, method), b.centred_with(a, method)) {
        (Some(a), Some(b)) => a.pearson(&b),
        _ => 0.0,
    }
}

/// A non-constant vector of finite values, centred and scaled, with its
/// Euclidean norm.
///
/// The computation is centered before it is scaled: each vector is shifted by
/// its first element and its deviations are divided by their maximum absolute
/// value (see `centered_scaled`). Scaling the raw values first would round
/// away small differences between large values (e.g. `1e16 + 2` vs `1e16`),
/// so a perfectly correlated pair could measure below the threshold. Pearson
/// correlation is invariant to shifting and positive scaling of each variable,
/// so the result is unchanged, and the intermediate values stay bounded, so
/// extreme finite inputs (e.g. `1e308`) do not overflow to `NaN`.
struct Centred {
    values: Vec<f64>,
    norm: f64,
}

impl Centred {
    /// Returns `None` when `v` is constant (zero variance).
    fn new(v: &[f64]) -> Option<Self> {
        let values = centered_scaled(v)?;
        let variance: f64 = values.iter().map(|x| x * x).sum();
        let norm = variance.sqrt();
        Some(Self { values, norm })
    }

    /// The Pearson correlation with an aligned vector of the same length.
    fn pearson(&self, other: &Self) -> f64 {
        let pairs = self.values.iter().zip(&other.values);
        let cov: f64 = pairs.map(|(x, y)| x * y).sum();
        let denom = self.norm * other.norm;
        if denom == 0.0 {
            return 0.0;
        }
        let r = cov / denom;
        // Clamp to the valid correlation range and snap near-perfect values to
        // exactly ±1. Floating-point noise can otherwise leave a perfectly
        // correlated pair at 0.9999999999999998, which would wrongly survive a
        // `threshold = 1.0` filter (the issue contract requires it to be removed).
        // Only a gap within the rounding error of the length-n sums counts as
        // noise, so a genuinely imperfect pair such as `[0, 1, 2]` vs
        // `[0, 1.000001, 2]` (gap ~1.7e-13) keeps its value (issue #656).
        let r = r.clamp(-1.0, 1.0);
        let tolerance = (4.0 * self.values.len() as f64 * f64::EPSILON).min(1e-12);
        if (1.0 - r.abs()) < tolerance {
            r.signum()
        } else {
            r
        }
    }
}

/// Center a non-empty vector on its first element and scale it to `[-1, 1]`.
///
/// Values larger than `1` in magnitude are first multiplied by a power of two
/// that brings them into `[-1, 1]`, so the differences cannot overflow even for
/// values near `f64::MAX`. Power-of-two scaling is exact, so it does not round
/// away small differences, and values at or below `1` are left unscaled so that
/// tiny subnormal inputs do not underflow. The result has mean zero, which is
/// what Pearson needs. Returns `None` for a constant vector.
fn centered_scaled(v: &[f64]) -> Option<Vec<f64>> {
    let max_abs = v.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    // Split the power of two in half: `2f64.powi(-1024)` alone would overflow
    // to `inf` and reciprocate to 0.
    let (f1, f2) = if max_abs > 1.0 {
        let k = max_abs.log2().ceil() as i32;
        (2f64.powi(-(k / 2)), 2f64.powi(-(k - k / 2)))
    } else {
        (1.0, 1.0)
    };
    let scale = |x: f64| x * f1 * f2;
    let origin = scale(v[0]);
    let mut dev: Vec<f64> = v.iter().map(|&x| scale(x) - origin).collect();
    let scale = dev.iter().fold(0.0_f64, |m, &d| m.max(d.abs()));
    if scale == 0.0 {
        return None;
    }
    dev.iter_mut().for_each(|d| *d /= scale);
    let mean = dev.iter().sum::<f64>() / dev.len() as f64;
    dev.iter_mut().for_each(|d| *d -= mean);
    Some(dev)
}

/// Rank-transform a value vector using average ranks for ties.
///
/// Ranks are `1`-based; tied values all receive the average of the ranks they
/// span. This is the standard tie handling used by Spearman's rank correlation.
fn ranks_of(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut out: Vec<f64> = vec![0.0; n];
    let mut present: Vec<(usize, f64)> = values.iter().copied().enumerate().collect();
    // Ties share one rank, so their order does not matter: an unstable sort gives
    // the same ranks without the buffer of a stable one.
    present.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let mut i = 0;
    while i < present.len() {
        let mut j = i;
        // `==` ties -0.0 with 0.0 (adjacent after the sort); total_cmp keeps NaNs grouped.
        while j + 1 < present.len() && {
            let (next, first) = (present[j + 1].1, present[i].1);
            next == first || next.total_cmp(&first) == Ordering::Equal
        } {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            out[present[k].0] = avg;
        }
        i = j + 1;
    }
    out
}

impl FeatureNamesOut for CorrelationThreshold {
    /// The learned column subset, in selection order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        subset_names(
            self.fitted,
            "CorrelationThreshold",
            self.selected_columns.as_deref(),
            input_columns,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(cols: Vec<Column>) -> DataFrame {
        let h = cols[0].len();
        DataFrame::new(h, cols).unwrap()
    }

    fn f64_col(name: &str, vals: &[f64]) -> Column {
        Column::from(Series::new(name.into(), vals))
    }

    #[test]
    fn test_reconfiguration_requires_refit() {
        let features = frame(vec![
            f64_col("a", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
            f64_col("b", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1000.0]),
        ]);
        let names = vec!["a".into(), "b".into()];
        let builders: [fn(CorrelationThreshold) -> CorrelationThreshold; 2] = [
            |selector| selector.threshold(0.0),
            |selector| selector.method(CorrelationMethod::Spearman),
        ];
        for reconfigure in builders {
            let mut selector = CorrelationThreshold::new();
            selector.fit(features.clone()).unwrap();
            assert_eq!(selector.feature_names_out(&names).unwrap(), ["a", "b"]);

            let mut selector = reconfigure(selector);
            assert!(matches!(
                selector.transform(features.clone()),
                Err(Error::NotFitted(_))
            ));
            assert!(matches!(
                selector.feature_names_out(&names),
                Err(Error::NotFitted(_))
            ));

            selector.fit(features.clone()).unwrap();
            assert_eq!(
                selector
                    .transform(features.clone())
                    .unwrap()
                    .get_column_names(),
                &["a"]
            );
            assert_eq!(selector.feature_names_out(&names).unwrap(), ["a"]);
        }
    }

    #[test]
    fn test_perfect_positive_correlated_removed() {
        let df = frame(vec![
            f64_col("a", &[1.0, 2.0, 3.0]),
            f64_col("b", &[2.0, 4.0, 6.0]),
        ]);
        let mut ct = CorrelationThreshold::new();
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_perfect_negative_correlated_removed() {
        let df = frame(vec![
            f64_col("a", &[1.0, 2.0, 3.0]),
            f64_col("b", &[3.0, 2.0, 1.0]),
        ]);
        let mut ct = CorrelationThreshold::new(); // threshold 0.9
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_uncorrelated_columns_kept() {
        // Pearson correlation ≈ 0.452 < 0.9 → both columns survive.
        let df = frame(vec![
            f64_col("a", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            f64_col("b", &[6.0, 1.0, 5.0, 2.0, 4.0, 3.0, 8.0, 7.0]),
        ]);
        let mut ct = CorrelationThreshold::new();
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 2);
    }

    #[test]
    fn test_threshold_one_snaps_noisy_perfect_correlation() {
        // [1,2,3] vs [2,4,6] computes a Pearson correlation of
        // 0.9999999999999998 (gap ~2.2e-16) due to floating-point noise, not
        // exactly 1.0. The ±1 snap must still drop the redundant column at
        // `threshold = 1.0`, per the issue contract.
        let df = frame(vec![
            f64_col("a", &[1.0, 2.0, 3.0]),
            f64_col("b", &[2.0, 4.0, 6.0]),
        ]);
        let mut ct = CorrelationThreshold::new().threshold(1.0);
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_threshold_one_keeps_an_imperfect_correlation() {
        // The true correlation is ~0.999999999999833: close to 1, but well
        // above rounding noise for three rows, so `threshold = 1.0` keeps both.
        let df = frame(vec![
            f64_col("a", &[0.0, 1.0, 2.0]),
            f64_col("b", &[0.0, 1.000001, 2.0]),
        ]);
        let mut ct = CorrelationThreshold::new().threshold(1.0);
        ct.fit(df.clone()).unwrap();
        assert_eq!(ct.transform(df).unwrap().width(), 2);
    }

    #[test]
    fn test_large_finite_values_no_overflow() {
        // Identical 1e308-scale columns are perfectly correlated. The naive
        // covariance formula overflows to inf/NaN here, and a NaN correlation
        // (NaN >= threshold is false) would wrongly retain the duplicate. The
        // overflow-safe computation must still drop it.
        let df = frame(vec![
            f64_col("a", &[1.0e308, 1.25e308, 1.5e308]),
            f64_col("b", &[1.0e308, 1.25e308, 1.5e308]),
        ]);
        let mut ct = CorrelationThreshold::new(); // threshold 0.9, Pearson
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_opposite_sign_large_values_no_overflow() {
        // Centering these opposite-sign values first would compute
        // 1e308 - (-1e308) = inf, so `centered_scaled` scales them down before
        // it subtracts. Identical columns are perfectly correlated, so the
        // duplicate must still be dropped.
        let df = frame(vec![
            f64_col("a", &[-1.0e308, 0.5e308, 1.0e308]),
            f64_col("b", &[-1.0e308, 0.5e308, 1.0e308]),
        ]);
        let mut ct = CorrelationThreshold::new(); // threshold 0.9, Pearson
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_spearman_catches_monotonic_where_pearson_does_not() {
        // x = 1..=10, y = [1..9, 1000]. Linear correlation is low (≈0.529),
        // but the relationship is perfectly monotonically increasing, so
        // Spearman = 1.0. Pearson therefore keeps both features; Spearman
        // drops the second one at a 0.9 threshold.
        let df = frame(vec![
            f64_col("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
            f64_col("y", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1000.0]),
        ]);

        let mut pear = CorrelationThreshold::new().threshold(0.9);
        pear.fit(df.clone()).unwrap();
        assert_eq!(pear.transform(df.clone()).unwrap().width(), 2);

        let mut spear = CorrelationThreshold::new()
            .threshold(0.9)
            .method(CorrelationMethod::Spearman);
        spear.fit(df.clone()).unwrap();
        assert_eq!(spear.transform(df).unwrap().width(), 1);
    }

    #[test]
    fn test_spearman_handles_ties() {
        // Ties in x ([1,1,2,2,3,3]) and y ([1,1,4,4,9,9]) rank-perfectly, so
        // Spearman = 1.0 → removed at threshold 0.9.
        let df = frame(vec![
            f64_col("a", &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]),
            f64_col("b", &[1.0, 1.0, 4.0, 4.0, 9.0, 9.0]),
        ]);
        let mut ct = CorrelationThreshold::new()
            .threshold(0.9)
            .method(CorrelationMethod::Spearman);
        ct.fit(df.clone()).unwrap();
        assert_eq!(ct.transform(df).unwrap().width(), 1);
    }

    #[test]
    fn test_spearman_ranks_signed_zeros_as_ties() {
        assert_eq!(ranks_of(&[-0.0, 0.0, 1.0, -0.0]), vec![2.0, 2.0, 4.0, 2.0]);
        // Issue #426: `a` is numerically constant, so its correlation is undefined
        // and both columns are kept.
        let df = frame(vec![
            f64_col("a", &[-0.0, 0.0, -0.0, 0.0]),
            f64_col("b", &[1.0, 2.0, 1.0, 2.0]),
        ]);
        let mut ct = CorrelationThreshold::new().method(CorrelationMethod::Spearman);
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.get_column_names(), vec!["a", "b"]);
    }

    #[test]
    fn test_spearman_ranks_pairwise_complete_rows() {
        // `a` is present in all 10 rows; `b` is present only at rows 1,2,3,9,10
        // (0-indexed 0,1,2,8,9). Over the five complete pairs both columns are
        // monotonically ordered, so pairwise Spearman = 1.0 and `b` is dropped
        // at threshold 0.9. Ranking each full column first (the previous buggy
        // approach) would correlate a's ranks [1,2,3,9,10] with b's [1,2,3,4,5]
        // (≈0.756) and wrongly keep `b`.
        let a = Column::from(Series::new(
            "a".into(),
            &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        ));
        let b = Column::from(Series::new(
            "b".into(),
            &[
                Some(1.0_f64),
                Some(2.0),
                Some(3.0),
                None,
                None,
                None,
                None,
                None,
                Some(9.0),
                Some(10.0),
            ],
        ));
        let df = DataFrame::new(10, vec![a, b]).unwrap();
        let mut ct = CorrelationThreshold::new()
            .threshold(0.9)
            .method(CorrelationMethod::Spearman);
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_two_complete_pairs_keep_both_columns() {
        // Issue #250: the only complete pairs are (1, 10) and (2, -5). Any two
        // points give a correlation of exactly ±1 for both methods, so the
        // estimate says nothing about the columns and must not drop `b`.
        let a = Column::from(Series::new(
            "a".into(),
            &[Some(1.0_f64), Some(2.0), None, Some(9.0), None],
        ));
        let b = Column::from(Series::new(
            "b".into(),
            &[Some(10.0_f64), Some(-5.0), Some(3.0), None, None],
        ));
        let df = DataFrame::new(5, vec![a, b]).unwrap();
        for method in [CorrelationMethod::Pearson, CorrelationMethod::Spearman] {
            let mut ct = CorrelationThreshold::new().method(method);
            ct.fit(df.clone()).unwrap();
            let out = ct.transform(df.clone()).unwrap();
            assert_eq!(out.get_column_names(), &["a", "b"], "{method:?}");
        }
    }

    #[test]
    fn test_min_complete_pairs_boundary() {
        let column = |v: [Option<f64>; 3]| Float64Chunked::new("".into(), &v);
        let two = column([Some(1.0), Some(2.0), None]);
        let three = column([Some(1.0), Some(2.0), Some(3.0)]);
        let other = column([Some(10.0), Some(-5.0), Some(-20.0)]);
        for method in [CorrelationMethod::Pearson, CorrelationMethod::Spearman] {
            let correlation = |a, b| correlation(&Feature::new(a), &Feature::new(b), method);
            assert_eq!(correlation(&two, &other), 0.0, "{method:?}");
            // Three complete pairs are enough to measure a correlation.
            assert_eq!(correlation(&three, &other), -1.0, "{method:?}");
        }
    }

    #[test]
    fn test_threshold_zero_keeps_only_first() {
        let df = frame(vec![
            f64_col("a", &[1.0, 2.0, 3.0]),
            f64_col("b", &[2.0, 4.0, 6.0]),
            f64_col("c", &[3.0, 6.0, 9.0]),
        ]);
        let mut ct = CorrelationThreshold::new().threshold(0.0);
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_nulls_are_skipped_pairwise() {
        // Complete rows (1,2),(2,4),(3,6) are perfectly correlated → 'b' removed.
        let a = Column::from(Series::new(
            "a".into(),
            &[Some(1.0_f64), None, Some(2.0), Some(3.0)],
        ));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, 2.0, 4.0, 6.0]));
        let df = DataFrame::new(4, vec![a, b]).unwrap();
        let mut ct = CorrelationThreshold::new();
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
    }

    #[test]
    fn test_single_column_all_kept() {
        let df = frame(vec![f64_col("only", &[1.0, 2.0, 3.0])]);
        let mut ct = CorrelationThreshold::new();
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "only");
    }

    #[test]
    fn test_non_f64_columns_dropped() {
        let a = Column::from(Series::new("f".into(), &[1.0_f64, 2.0, 3.0]));
        let i = Column::from(Series::new("i".into(), &[1_i64, 2, 3]));
        let df = DataFrame::new(3, vec![a, i]).unwrap();
        let mut ct = CorrelationThreshold::new();
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "f");
    }

    #[test]
    fn test_transform_before_fit_errors() {
        let df = frame(vec![f64_col("a", &[1.0, 2.0, 3.0])]);
        let ct = CorrelationThreshold::new();
        let err = ct.transform(df).unwrap_err();
        assert!(err.to_string().contains("not been fitted"));
    }

    #[test]
    fn test_empty_input_errors() {
        let mut ct = CorrelationThreshold::new();
        let err = ct.fit(DataFrame::new(0, Vec::<Column>::new()).unwrap());
        assert!(err.is_err());
        assert!(err.unwrap_err().to_string().contains("0 columns"));
    }

    #[test]
    fn test_zero_rows_errors() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0]));
        let a_empty = a.slice(0, 0);
        let df = DataFrame::new(0, vec![a_empty]).unwrap();
        let mut ct = CorrelationThreshold::new();
        let err = ct.fit(df);
        assert!(err.is_err());
        assert!(err.unwrap_err().to_string().contains("0 rows"));
    }

    #[test]
    fn test_out_of_range_threshold_rejected() {
        let df = frame(vec![f64_col("a", &[1.0, 2.0, 3.0])]);
        let mut ct = CorrelationThreshold::new().threshold(1.5);
        let err = ct.fit(df).unwrap_err();
        assert!(err.to_string().contains("[0.0, 1.0]"));
    }

    #[test]
    fn test_constant_column_kept() {
        // Constant columns yield undefined (0/0) correlation → treated as 0,
        // so both are kept.
        let df = frame(vec![
            f64_col("c1", &[2.0, 2.0, 2.0]),
            f64_col("c2", &[5.0, 5.0, 5.0]),
        ]);
        let mut ct = CorrelationThreshold::new();
        ct.fit(df.clone()).unwrap();
        let out = ct.transform(df).unwrap();
        assert_eq!(out.width(), 2);
    }

    proptest::proptest! {
        /// The shortcuts in `Feature::correlated` decide every pair as
        /// `correlation` does, also when `|r|` is a few ulps from the threshold
        /// or next to the snap to 1.
        #[test]
        fn prop_correlated_matches_correlation(
            rows in proptest::collection::vec((-1.0f64..1.0, -1.0f64..1.0, 0..8), 3..400),
            noise in proptest::sample::select(vec![0.0, 1e-7, 0.3, 3.0]),
            offset in proptest::sample::select(vec![0.0, 1e9]),
            same_nulls: bool,
            ulps in -3i64..=3,
        ) {
            // About one row in eight is null.
            let a: Float64Chunked = rows.iter().map(|&(x, _, k)| (k > 0).then_some(x)).collect();
            let b: Float64Chunked = rows
                .iter()
                .zip(rows.iter().rev())
                .map(|(&(x, e, k), &(_, _, other))| {
                    let k = if same_nulls { k } else { other };
                    (k > 0).then_some(offset - 2.0 * (x + noise * e))
                })
                .collect();
            let (a, b) = (Feature::new(&a), Feature::new(&b));
            for method in [CorrelationMethod::Pearson, CorrelationMethod::Spearman] {
                let r = correlation(&a, &b, method).abs();
                let near = f64::from_bits(r.to_bits().saturating_add_signed(ulps)).min(1.0);
                for threshold in [near, r, 0.9, 1.0] {
                    // `centred` is cached per method, so each needs new features.
                    let (a, b) = (Feature::new(a.values), Feature::new(b.values));
                    proptest::prop_assert_eq!(
                        a.correlated(&b, method, threshold),
                        r >= threshold,
                        "{:?} r={:e} threshold={:e}", method, r, threshold
                    );
                }
            }
        }
    }
}
