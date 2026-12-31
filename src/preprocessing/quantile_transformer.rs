//! Quantile transformation: map each feature to a uniform or normal distribution
//! by ranking values against a fitted quantile reference grid.
use crate::traits::output_names::{ensure_required_present, fitted_state, identity_names};
use crate::util::{f64_column, replace_column, replace_f64_column, require_f64_columns};
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};
use std::cmp::Ordering;
use std::hint::select_unpredictable;

#[cfg(feature = "quantiles")]
use crate::streaming::online_stats::PerColumnOnlineStatistics;
#[cfg(feature = "quantiles")]
use crate::streaming::partial_fit::require_started;
use crate::traits::FeatureNamesOut;
use crate::traits::inverse::{HasInverse, InverseTransform};
#[cfg(feature = "quantiles")]
use crate::traits::streaming::FitPartial;
use crate::traits::{Error, Fit, Result, Transform};

/// The target distribution for [`QuantileTransformer`] output.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OutputDistribution {
    /// Values are mapped to ranks in `[0, 1]`, producing a uniform distribution.
    Uniform,
    /// Values are mapped through the probit function, producing a standard normal distribution.
    Normal,
}

/// Per-column quantile reference values learned during `fit`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct QuantileRef {
    name: String,
    references: Vec<f64>,
}

/// Transform features using quantile information.
///
/// For each column, the transformer computes an evenly-spaced grid of quantile
/// reference values from the training data.  During `transform` each value is
/// mapped to its rank on this grid, optionally passing it through the probit
/// function (inverse normal CDF) to produce a standard-normal output.
///
/// With the `parallel` cargo feature, `transform` splits the rows of a long
/// column over the rayon thread pool. The result is identical.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::quantile_transformer::QuantileTransformer;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0, 4.0, 5.0]));
/// let df = DataFrame::new(5, vec![col])?;
///
/// let mut qt = QuantileTransformer::new();
/// qt.fit(df.clone())?;
/// let out = qt.transform(df)?;
/// assert_eq!(out.height(), 5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantileTransformer {
    fitted: bool,
    n_quantiles: usize,
    output_distribution: OutputDistribution,
    references: Option<Vec<QuantileRef>>,
    /// Running statistics of a batched fit ([`FitPartial`]).
    #[cfg(feature = "quantiles")]
    #[cfg_attr(feature = "serde", serde(skip))]
    partial: Option<QuantilePartial>,
}

/// The running statistics of a batched fit, and the rows they cover.
#[cfg(feature = "quantiles")]
struct QuantilePartial {
    stats: PerColumnOnlineStatistics,
    /// Rows of every batch seen, which `fit` reads as `n_samples`.
    rows: usize,
}

impl QuantileTransformer {
    /// Create a new `QuantileTransformer` with uniform output and
    /// `n_quantiles = 1000`.
    pub fn new() -> Self {
        Self {
            fitted: false,
            n_quantiles: 1000,
            output_distribution: OutputDistribution::Uniform,
            references: None,
            #[cfg(feature = "quantiles")]
            partial: None,
        }
    }

    /// Reject an `n_quantiles` that `fit` and a batched fit cannot use. `who`
    /// names the caller in the error.
    fn check_n_quantiles(&self, who: &str) -> Result<()> {
        if self.n_quantiles == 0 {
            return Err(Error::InvalidInput(format!(
                "{who}: n_quantiles must be positive, got 0. \
                 Set a positive value via .n_quantiles()."
            )));
        }
        Ok(())
    }

    /// Set the number of quantile reference points (default: `1000`).
    ///
    /// The actual number used during `fit` is `min(n_quantiles, n_samples)`.
    /// More quantiles give a finer-grained approximation of the distribution.
    ///
    /// Calling this after `fit` clears the fitted state, so the transformer
    /// must be refit before `transform` or `inverse_transform`. A batched fit
    /// in progress keeps its batches, and the next `finalize_fit` uses the new
    /// value.
    pub fn n_quantiles(mut self, n: usize) -> Self {
        self.n_quantiles = n;
        self.fitted = false;
        self.references = None;
        self
    }

    /// Set the output distribution (default: [`OutputDistribution::Uniform`]).
    pub fn output_distribution(mut self, d: OutputDistribution) -> Self {
        self.output_distribution = d;
        self
    }

    /// The fitted quantiles of each transformed column, in fit order, or
    /// `None` before `fit`. Every column has `min(n_quantiles, n_samples)`
    /// ascending values, at evenly spaced ranks.
    pub fn quantiles(&self) -> Option<Vec<(&str, &[f64])>> {
        let refs = self.references.as_ref()?;
        Some(
            refs.iter()
                .map(|r| (r.name.as_str(), r.references.as_slice()))
                .collect(),
        )
    }
}

impl Default for QuantileTransformer {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for QuantileTransformer {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        self.references = None;
        #[cfg(feature = "quantiles")]
        {
            self.partial = None;
        }

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "QuantileTransformer.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }

        self.check_n_quantiles("QuantileTransformer.fit")?;

        let col_names = require_f64_columns(&x, "QuantileTransformer")?;
        let n_quantiles = self.n_quantiles.min(x.height());

        let mut refs = Vec::with_capacity(col_names.len());

        for name in &col_names {
            let ca = f64_column(&x, name, "QuantileTransformer", "fit")?;

            let mut vals: Vec<f64> = ca.iter().flatten().filter(|v| v.is_finite()).collect();

            if vals.is_empty() {
                return Err(Error::Computation(format!(
                    "QuantileTransformer: column '{}' has no non-null, finite values. \
                     Cannot compute quantiles for an all-null or all-NaN column. \
                     Impute first or drop the column.",
                    name
                )));
            }

            vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));

            let references = compute_quantile_references(&vals, n_quantiles);

            refs.push(QuantileRef {
                name: name.clone(),
                references,
            });
        }

        self.references = Some(refs);
        self.fitted = true;

        Ok(())
    }
}

/// Batched fit: the reference grid of each column comes from a
/// [t-digest](crate::streaming::online_stats::OnlineStatistics::new_with_quantiles),
/// so it is approximate. The error is smallest near the tails. On the
/// uniform and skewed samples in the tests (20,000 values in 100 batches) the
/// references stayed within about 1% of the exact rank, but that is a
/// measurement, not a bound: heavily tied data can put a single reference or
/// transformed value off by more, a few percentage points in one probe. The
/// first and last
/// references are the exact minimum and maximum. Every other rule of `fit`
/// applies: `n_quantiles` is validated before any batch is read, the grid has
/// `min(n_quantiles, n_samples)` points where `n_samples` counts the rows of
/// every batch (nulls and `NaN` included), a column with all values equal gets
/// a degenerate grid, and a column with no finite value is an error.
/// Differences from `fit`:
///
/// * The references depend on the order of the batches.
/// * They differ from `fit` even for one batch: the digest places each value at the middle of
///   its rank interval where `fit` interpolates between order statistics, so on a column of up
///   to about fifty values a reference can be off by up to `0.5 / n` in rank for `n` values (the
///   quartiles of `1..=5` are `1.75` and `4.25`, where `fit` gives `2` and `4`). From about a
///   hundred values the digest compresses and the error is the one stated above.
/// * The digest keeps about 100 centroids, so a grid denser than that
///   interpolates between centroids and adds no resolution.
/// * Memory is bounded (about 100 centroids and a buffer of 500 values per
///   column), whatever the number of rows.
///
/// Available with the `quantiles` cargo feature.
///
/// ```rust
/// use featrs::prelude::*;
/// use polars::prelude::*;
///
/// let mut qt = QuantileTransformer::new();
/// qt.partial_fit(df!("x" => [1.0, 2.0, 3.0])?)?;
/// qt.partial_fit(df!("x" => [4.0, 5.0])?)?;
/// qt.finalize_fit()?;
/// let out = qt.transform(df!("x" => [1.0, 5.0, 9.0])?)?;
/// let x = out.column("x")?.f64()?;
/// // The minimum and maximum are exact references; larger values clip to 1.
/// assert_eq!((x.get(0), x.get(1), x.get(2)), (Some(0.0), Some(1.0), Some(1.0)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg(feature = "quantiles")]
impl FitPartial<DataFrame> for QuantileTransformer {
    fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
        const WHO: &str = "QuantileTransformer.partial_fit";
        if x.height() == 0 {
            return Ok(());
        }
        self.check_n_quantiles(WHO)?;
        let partial = self.partial.get_or_insert_with(|| QuantilePartial {
            stats: PerColumnOnlineStatistics::new_with_quantiles(),
            rows: 0,
        });
        partial.stats.add_batch(&x, WHO)?;
        partial.rows = partial.rows.saturating_add(x.height());
        self.fitted = false;
        self.references = None;
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        const WHO: &str = "QuantileTransformer.finalize_fit";
        self.fitted = false;
        self.references = None;
        let stats = require_started(
            self.partial.as_ref().map(|p| &p.stats),
            "QuantileTransformer",
        )?;
        self.check_n_quantiles(WHO)?;
        let rows = self.partial.as_ref().map_or(0, |p| p.rows);
        let n_quantiles = self.n_quantiles.min(rows);
        let qs: Vec<f64> = if n_quantiles == 1 {
            vec![0.5]
        } else {
            (0..n_quantiles)
                .map(|i| i as f64 / (n_quantiles - 1) as f64)
                .collect()
        };

        let refs = stats
            .iter()
            .map(|(name, col)| {
                let Some(mut references) = col.quantiles(&qs) else {
                    return Err(Error::Computation(format!(
                        "QuantileTransformer: column '{name}' has no non-null, finite values. \
                         Cannot compute quantiles for an all-null or all-NaN column. \
                         Impute first or drop the column."
                    )));
                };
                // The outer references are the exact extremes, as in `fit`.
                if n_quantiles > 1 {
                    references[0] = col.min();
                    references[n_quantiles - 1] = col.max();
                }
                Ok(QuantileRef {
                    name: name.to_owned(),
                    references,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        self.references = Some(refs);
        self.fitted = true;
        Ok(())
    }

    fn reset_partial_fit(&mut self) {
        self.fitted = false;
        self.references = None;
        self.partial = None;
    }
}

impl Transform<DataFrame> for QuantileTransformer {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<Self::Output> {
        let refs = fitted_state(
            self.fitted,
            self.references.as_ref(),
            "QuantileTransformer",
            "transform",
        )?;

        let mut out = x;

        let normal = match self.output_distribution {
            OutputDistribution::Normal => Some(Normal::standard()),
            OutputDistribution::Uniform => None,
        };

        for qr in refs {
            let n_q = qr.references.len();
            let references = &qr.references;

            if n_q == 0 {
                continue;
            }

            let min_ref = references[0];
            let max_ref = references[n_q - 1];

            let finish = |rank: f64| match normal {
                Some(ref dist) => {
                    let clipped = rank.clamp(PROBIT_EPSILON, 1.0 - PROBIT_EPSILON);
                    dist.inverse_cdf(clipped)
                }
                None => rank,
            };
            let (who, op) = ("QuantileTransformer", "transform");
            let ca = f64_column(&out, &qr.name, who, op)?;
            // Building the table costs about as much as ranking `n_q` values does
            // without it.
            let table = (ca.len() >= 2 * n_q)
                .then(|| RankTable::new(references))
                .flatten();
            if let Some(table) = table {
                let mapped = ca.apply_kernel(&|arr| {
                    let values = table.map(arr.values(), finish);
                    Box::new(arr.clone().with_values(values.into()))
                });
                replace_column(&mut out, &qr.name, who, op, mapped)?;
                continue;
            }
            replace_f64_column(&mut out, &qr.name, who, op, |v| {
                if v.is_nan() {
                    return f64::NAN;
                }
                finish(map_value_to_rank(v, min_ref, max_ref, references, n_q))
            })?;
        }

        Ok(out)
    }
}

/// Map a rank in `[0, 1]` back to a value by interpolating the quantile
/// reference grid in reverse.
///
/// Inverse of [`map_value_to_rank`]: rank `0` maps to the first reference,
/// rank `1` to the last, and intermediate ranks interpolate linearly between
/// neighbouring references. A degenerate grid (all references equal) maps
/// every rank to that value.
fn map_rank_to_value(rank: f64, references: &[f64], n_q: usize) -> f64 {
    if n_q <= 1 {
        return references.first().copied().unwrap_or(f64::NAN);
    }
    let pos = rank.clamp(0.0, 1.0) * (n_q - 1) as f64;
    let lo = pos.floor() as usize;
    if lo + 1 >= n_q {
        return references[n_q - 1];
    }
    let lower = references[lo];
    let upper = references[lo + 1];
    if is_degenerate(lower, upper) {
        // The weighted terms can underflow even when both endpoints are equal.
        return lower;
    }
    let frac = pos - lo as f64;
    lower * (1.0 - frac) + upper * frac
}

impl InverseTransform<DataFrame> for QuantileTransformer {
    type Output = DataFrame;

    /// Undo the quantile transform by interpolating the stored reference grid.
    ///
    /// For [`OutputDistribution::Uniform`] the input is read as a rank in
    /// `[0, 1]`; for [`OutputDistribution::Normal`] it is first mapped back to
    /// a rank through the standard-normal CDF. Ranks outside `[0, 1]` are
    /// clamped, and the result is precision-limited by the reference grid: the
    /// inverse is exact only at the reference points and piecewise-linear
    /// between them.
    fn inverse_transform(&self, x: DataFrame) -> Result<Self::Output> {
        let refs = self.references.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "QuantileTransformer has not been fitted. \
                 Call .fit(dataframe) before .inverse_transform()."
                    .into(),
            )
        })?;

        let normal = match self.output_distribution {
            OutputDistribution::Normal => Some(Normal::standard()),
            OutputDistribution::Uniform => None,
        };

        let mut out = x;

        for qr in refs {
            let n_q = qr.references.len();
            let references = &qr.references;

            if n_q == 0 {
                continue;
            }

            replace_f64_column(
                &mut out,
                &qr.name,
                "QuantileTransformer",
                "inverse_transform",
                |v| {
                    if v.is_nan() {
                        return f64::NAN;
                    }
                    let rank = match normal {
                        Some(ref dist) => dist.cdf(v),
                        None => v,
                    };
                    map_rank_to_value(rank, references, n_q)
                },
            )?;
        }

        Ok(out)
    }
}

impl HasInverse for QuantileTransformer {}

/// Small epsilon used to clamp uniform ranks before applying probit
/// (inverse normal CDF). `inverse_cdf(0)` = `-inf` and `inverse_cdf(1)` = `+inf`,
/// so we avoid the asymptotes.
const PROBIT_EPSILON: f64 = 1e-15;

/// Compute `n_quantiles` evenly-spaced quantile references from a sorted slice,
/// in ascending order.
///
/// Uses linear interpolation between adjacent values (matching scikit-learn's
/// `np.percentile(..., interpolation='linear')`).
fn compute_quantile_references(sorted: &[f64], n_quantiles: usize) -> Vec<f64> {
    if n_quantiles == 0 {
        return Vec::new();
    }
    if n_quantiles == 1 {
        return vec![percentile_at(sorted, 0.5)];
    }
    let mut refs = Vec::with_capacity(n_quantiles);
    let mut largest = f64::NEG_INFINITY;
    for i in 0..n_quantiles {
        let q = i as f64 / (n_quantiles - 1) as f64;
        // Between the same two values, rounding can put a later quantile a step
        // below an earlier one.
        let quantile = percentile_at(sorted, q);
        if quantile > largest {
            largest = quantile;
        }
        refs.push(largest);
    }
    refs
}

/// Compute the `q`-quantile (0 ≤ q ≤ 1) from a sorted slice using linear interpolation.
///
/// The result lies between the two values around the quantile, so between two
/// equal values it is that value. Rounding alone would not ensure that, and the
/// references inside a run of ties have to be equal for the run to be found
/// (#786).
fn percentile_at(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        let between = sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
        between.clamp(sorted[lo], sorted[hi])
    }
}

/// Whether the span `[lo, hi]` carries no spread at all.
///
/// No epsilon can express this: one small enough for `1e-300..5e-300` is below a
/// single representable step at `1e16`. Equal endpoints are the only exact test,
/// and `-0.0 == 0.0` keeps an all-zero column degenerate.
fn is_degenerate(lo: f64, hi: f64) -> bool {
    lo == hi
}

/// Map a single value `v` to its rank in `[0, 1]` using the quantile reference grid.
///
/// - A degenerate grid (no usable spread) maps every value to `0.5`.
/// - Values below `min_ref` map to `0.0`.
/// - Values above `max_ref` map to `1.0`.
/// - Values between adjacent references get a linearly interpolated rank.
/// - A value equal to a run of tied references gets the middle rank of the run.
fn map_value_to_rank(v: f64, min_ref: f64, max_ref: f64, references: &[f64], n_q: usize) -> f64 {
    if is_degenerate(min_ref, max_ref) {
        return 0.5;
    }
    if v <= min_ref {
        return 0.0;
    }
    if v >= max_ref {
        return 1.0;
    }

    let lo = match references.binary_search_by(|r| r.partial_cmp(&v).unwrap_or(Ordering::Equal)) {
        Ok(_) => {
            // Tied training values repeat a reference. Use the middle of the
            // run, so the result does not depend on which duplicate the
            // search lands on (issue #201).
            // Two binary searches: a long run of ties costs no more than a short one.
            let first = references.partition_point(|r| *r < v);
            let last = references.partition_point(|r| *r <= v) - 1;
            return (first + last) as f64 / 2.0 / (n_q - 1) as f64;
        }
        Err(i) => {
            if i == 0 {
                return 0.0;
            }
            if i >= n_q {
                return 1.0;
            }
            i - 1
        }
    };

    if lo + 1 >= n_q {
        return 1.0;
    }
    interpolate_rank(v, lo, references)
}

/// The rank of `v` between `references[lo]` and the next reference.
fn interpolate_rank(v: f64, lo: usize, references: &[f64]) -> f64 {
    let r_lo = references[lo];
    let r_hi = references[lo + 1];

    // The search in `map_value_to_rank` puts `v` strictly between the two
    // references, so they are always distinct here and only the grid as a whole
    // can be degenerate.
    let span = r_hi - r_lo;
    let t = if span.is_infinite() {
        // Halving before subtraction keeps both differences representable.
        (v * 0.5 - r_lo * 0.5) / (r_hi * 0.5 - r_lo * 0.5)
    } else {
        (v - r_lo) / span
    };
    (lo as f64 + t) / (references.len() - 1) as f64
}

/// A reference grid prepared for ranking many values, with the same result as
/// [`map_value_to_rank`].
///
/// A grid fitted before #786 was fixed, and saved since, can have tied references
/// out of order by one rounding step, and what a binary search finds in such a
/// grid depends on its path. The path
/// depends only on how the value compares with each reference, so the search
/// runs once for each distinct reference and for each gap between two of them.
struct RankTable<'a> {
    references: &'a [f64],
    /// The distinct references, ascending.
    distinct: Vec<f64>,
    /// The rank of each distinct reference.
    ranks: Vec<f64>,
    /// The index of the reference to interpolate from, for the values just
    /// below each distinct reference.
    lower: Vec<usize>,
}

impl<'a> RankTable<'a> {
    /// `None` for a grid without spread. A non-finite reference, which only a
    /// deserialized grid can have, is left to [`map_value_to_rank`] too.
    fn new(references: &'a [f64]) -> Option<Self> {
        let n_q = references.len();
        let (min, max) = (references[0], references[n_q - 1]);
        if min >= max || !references.iter().all(|r| r.is_finite()) {
            return None;
        }
        let mut distinct = references.to_vec();
        distinct.sort_unstable_by(f64::total_cmp);
        distinct.dedup();
        let ranks = distinct
            .iter()
            .map(|&v| map_value_to_rank(v, min, max, references, n_q))
            .collect();
        let lower = distinct
            .iter()
            .map(|&above| {
                let order = |r: &f64| match *r < above {
                    true => Ordering::Less,
                    false => Ordering::Greater,
                };
                let found = references.binary_search_by(order);
                found.unwrap_or_else(|i| i).saturating_sub(1)
            })
            .collect();
        Some(Self {
            references,
            distinct,
            ranks,
            lower,
        })
    }

    /// `finish` of the rank of each value, and `NaN` for each `NaN`.
    fn map(&self, values: &[f64], finish: impl Fn(f64) -> f64 + Sync) -> Vec<f64> {
        let mut out = vec![0.0; values.len()];
        #[cfg(feature = "parallel")]
        if values.len() >= 2 * MIN_TASK_ROWS {
            out.par_chunks_mut(MIN_TASK_ROWS)
                .zip(values.par_chunks(MIN_TASK_ROWS))
                .for_each(|(out, values)| self.map_into(values, out, &finish));
            return out;
        }
        self.map_into(values, &mut out, &finish);
        out
    }

    /// Search for a block of values in step. The processor overlaps the
    /// searches, where a search for one value waits on each comparison.
    fn map_into(&self, values: &[f64], out: &mut [f64], finish: &impl Fn(f64) -> f64) {
        const BLOCK: usize = 32;
        for (values, out) in values.chunks(BLOCK).zip(out.chunks_mut(BLOCK)) {
            let mut starts = [0; BLOCK];
            let mut len = self.distinct.len();
            while len > 1 {
                let half = len / 2;
                for (start, v) in starts.iter_mut().zip(values) {
                    let next = *start + half;
                    *start = select_unpredictable(self.distinct[next - 1] < *v, next, *start);
                }
                len -= half;
            }
            for ((out, &v), &start) in out.iter_mut().zip(values).zip(&starts) {
                *out = if v.is_nan() {
                    f64::NAN
                } else {
                    finish(self.rank(v, start))
                };
            }
        }
    }

    /// The rank of `v`. If `v` lies between the first and the last reference,
    /// `i` is its first distinct reference that is not below it.
    fn rank(&self, v: f64, i: usize) -> f64 {
        if v <= self.references[0] {
            return 0.0;
        }
        if v >= self.references[self.references.len() - 1] {
            return 1.0;
        }
        if self.distinct[i] == v {
            self.ranks[i]
        } else {
            interpolate_rank(v, self.lower[i], self.references)
        }
    }
}

/// The rows of each task of [`RankTable::map`].
#[cfg(feature = "parallel")]
const MIN_TASK_ROWS: usize = 1 << 14;

impl FeatureNamesOut for QuantileTransformer {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let names = identity_names(self.fitted, "QuantileTransformer", input_columns)?;
        if let Some(references) = &self.references {
            let required: Vec<String> = references.iter().map(|r| r.name.clone()).collect();
            ensure_required_present(input_columns, &required, "QuantileTransformer")?;
        }
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    proptest::proptest! {
        /// The table gives the rank that a search for each value gives, bit
        /// for bit, also on a grid whose references are out of order by a step.
        #[test]
        fn prop_rank_table_matches_a_search_per_value(
            mut picks in proptest::collection::vec((0usize..6, -2i64..3), 2..80),
            others in proptest::collection::vec(-2.0f64..2.0, 0..70),
        ) {
            picks.sort_by_key(|&(i, _)| i);
            let values = [-1.0f64, -0.0, 0.0, 0.07, 0.91, 1.5];
            let nudged = picks.iter().map(|&(i, steps)| match values[i] {
                0.0 => values[i],
                v => f64::from_bits((v.to_bits() as i64 + steps) as u64),
            });
            let references: Vec<f64> = nudged.collect();
            let (min, max) = (references[0], references[references.len() - 1]);

            let mut probe = others;
            probe.extend([f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);
            probe.extend(references.iter().flat_map(|&r| [r, r.next_down(), r.next_up()]));
            let Some(table) = RankTable::new(&references) else {
                proptest::prop_assert!(min >= max);
                return Ok(());
            };
            for (&v, rank) in probe.iter().zip(table.map(&probe, |rank| rank)) {
                let expected = match v.is_nan() {
                    true => f64::NAN,
                    false => map_value_to_rank(v, min, max, &references, references.len()),
                };
                proptest::prop_assert_eq!(rank.to_bits(), expected.to_bits(), "{}", v);
            }
        }
    }

    /// The column is long enough for a table, and for the rayon pool with
    /// `--features parallel`. Its parts are too short for either.
    #[test]
    fn test_a_long_column_gets_the_ranks_of_its_parts() {
        // Interpolating between the many ties at 0.91 can round away from it.
        let cell = |i: usize| match i % 5 {
            0 => (i * 7919 % 100_003) as f64 / 1e5,
            _ => 0.91,
        };
        let long = make_single_col(&(0..100_000).map(cell).collect::<Vec<_>>());
        for output in [OutputDistribution::Uniform, OutputDistribution::Normal] {
            let mut qt = QuantileTransformer::new().output_distribution(output);
            qt.fit(long.clone()).unwrap();
            let grid = &qt.references.as_ref().unwrap()[0].references;
            assert!(grid.is_sorted());
            let whole = column_values(&qt.transform(long.clone()).unwrap(), "x");
            for start in (0..100_000).step_by(1000) {
                let part = qt.transform(long.slice(start as i64, 1000)).unwrap();
                assert_eq!(column_values(&part, "x"), whole[start..start + 1000]);
            }
        }
    }

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0, 4.0, 5.0]));
        let b = Column::from(Series::new("b".into(), &[10.0f64, 20.0, 30.0, 40.0, 50.0]));
        DataFrame::new(5, vec![a, b]).unwrap()
    }

    #[test]
    fn quantile_transformer_reports_its_fitted_quantiles() {
        let mut qt = QuantileTransformer::new().n_quantiles(3);
        assert!(qt.quantiles().is_none());
        qt.fit(make_test_df()).unwrap();
        let expected: [(&str, &[f64]); 2] = [("a", &[1.0, 3.0, 5.0]), ("b", &[10.0, 30.0, 50.0])];
        assert_eq!(qt.quantiles().unwrap(), expected);
    }

    proptest::proptest! {
        /// #786: a value that fills a run of references gets its middle rank.
        #[test]
        fn prop_references_ascend_and_ties_stay_equal(
            common in -1e3f64..1e3,
            ties in 1usize..400,
            others in proptest::collection::vec(-1e3f64..1e3, 1..100),
            n_quantiles in 2usize..300,
        ) {
            let mut sorted = others;
            sorted.extend(std::iter::repeat_n(common, ties));
            sorted.sort_by(f64::total_cmp);
            let references = compute_quantile_references(&sorted, n_quantiles);
            proptest::prop_assert!(references.is_sorted());

            // The references whose two neighbours are both `common`.
            let first = sorted.partition_point(|v| *v < common) as f64;
            let last = sorted.partition_point(|v| *v <= common) as f64 - 1.0;
            for (i, reference) in references.iter().enumerate() {
                let q = i as f64 / (n_quantiles - 1) as f64;
                let at = q * (sorted.len() - 1) as f64;
                if first <= at && at <= last {
                    proptest::prop_assert_eq!(*reference, common);
                }
            }
        }
    }

    #[test]
    fn test_a_dominant_value_gets_the_same_rank_for_every_grid() {
        // 80% of the rows are 0.91, above 0.18 of the rows (#786).
        let cell = |i: usize| match i % 5 {
            0 => (i / 5) as f64 / 2000.0,
            _ => 0.91,
        };
        let df = make_single_col(&(0..10_000).map(cell).collect::<Vec<_>>());
        for n_quantiles in (100..=1000).step_by(100) {
            let mut qt = QuantileTransformer::new().n_quantiles(n_quantiles);
            qt.fit(df.clone()).unwrap();
            let out = qt.transform(make_single_col(&[0.91; 3])).unwrap();
            let rank = column_values(&out, "x")[0];
            assert!((rank - 0.582).abs() < 0.01, "{n_quantiles}: {rank}");
        }
    }

    #[test]
    fn test_a_tied_reference_maps_to_the_middle_of_its_run() {
        let refs = [0.0, 1.0, 1.0, 1.0, 2.0];
        let rank = |v| map_value_to_rank(v, 0.0, 2.0, &refs, refs.len());
        assert_eq!(rank(1.0), 0.5);
        // Either side of the run interpolates to its first and last knot.
        assert!((rank(1.0 - 1e-12) - 0.25).abs() < 1e-9);
        assert!((rank(1.0 + 1e-12) - 0.75).abs() < 1e-9);
        // A run that reaches the top still has the bounds of the grid.
        let refs = [0.0, 1.0, 2.0, 2.0];
        assert_eq!(map_value_to_rank(1.0, 0.0, 2.0, &refs, 4), 1.0 / 3.0);
        assert_eq!(map_value_to_rank(2.0, 0.0, 2.0, &refs, 4), 1.0);
    }

    #[test]
    fn test_uniform_output() {
        let mut qt = QuantileTransformer::new();
        let df = make_test_df();
        qt.fit(df.clone()).unwrap();
        let out = qt.transform(df).unwrap();

        let vals: Vec<f64> = out
            .column("a")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();

        assert_eq!(vals.len(), 5);
        assert_relative_eq!(vals[0], 0.0, epsilon = 1e-6);
        assert_relative_eq!(vals[1], 0.25, epsilon = 1e-6);
        assert_relative_eq!(vals[2], 0.5, epsilon = 1e-6);
        assert_relative_eq!(vals[3], 0.75, epsilon = 1e-6);
        assert_relative_eq!(vals[4], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_interpolation_with_overflowing_reference_span() {
        let max = f64::MAX;
        let fit = df!("x" => [-max, max]).unwrap();
        let probe = [-max, -max * 0.5, 0.0, max * 0.5, max];
        let mut qt = QuantileTransformer::new();
        qt.fit(fit).unwrap();

        let transformed = qt.transform(df!("x" => probe).unwrap()).unwrap();
        for (rank, expected) in column_values(&transformed, "x")
            .into_iter()
            .zip([0.0, 0.25, 0.5, 0.75, 1.0])
        {
            assert_relative_eq!(rank, expected, epsilon = f64::EPSILON);
        }

        let inverted = qt.inverse_transform(transformed).unwrap();
        for (value, expected) in column_values(&inverted, "x").into_iter().zip(probe) {
            assert_relative_eq!(value / max, expected / max, epsilon = f64::EPSILON);
        }
    }

    #[test]
    fn test_normal_output() {
        let mut qt = QuantileTransformer::new().output_distribution(OutputDistribution::Normal);
        let df = make_test_df();
        qt.fit(df.clone()).unwrap();
        let out = qt.transform(df).unwrap();

        let vals: Vec<f64> = out
            .column("a")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();

        assert_eq!(vals.len(), 5);
        // Values should be finite (no -inf/+inf from probit)
        for v in &vals {
            assert!(v.is_finite());
        }
        // Order should be preserved
        for i in 1..vals.len() {
            assert!(vals[i - 1] <= vals[i], "order must be preserved");
        }
    }

    #[test]
    fn test_not_fitted() {
        let qt = QuantileTransformer::new();
        let df = make_test_df();
        let result = qt.transform(df);
        assert!(result.is_err());
    }

    #[test]
    fn test_null_preservation() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(5.0)]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut qt = QuantileTransformer::new().n_quantiles(3);
        qt.fit(df.clone()).unwrap();
        let out = qt.transform(df).unwrap();
        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        assert!(
            vals[1].is_none(),
            "null input must stay null through transform"
        );
    }

    #[test]
    fn test_nan_preservation() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, f64::NAN, 5.0]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut qt = QuantileTransformer::new().n_quantiles(3);
        qt.fit(df.clone()).unwrap();
        let out = qt.transform(df).unwrap();
        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        assert!(vals[1].unwrap().is_nan(), "NaN input must map to NaN");
    }

    #[test]
    fn test_out_of_range_clipping() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0]));
        let df_fit = DataFrame::new(3, vec![x]).unwrap();
        let mut qt = QuantileTransformer::new();
        qt.fit(df_fit).unwrap();

        let x_new = Column::from(Series::new("x".into(), &[-10.0f64, 100.0]));
        let df_transform = DataFrame::new(2, vec![x_new]).unwrap();
        let out = qt.transform(df_transform).unwrap();
        let vals: Vec<f64> = out
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();

        assert_relative_eq!(vals[0], 0.0, epsilon = 1e-6);
        assert_relative_eq!(vals[1], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_small_dataset() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0]));
        let df = DataFrame::new(2, vec![x]).unwrap();
        let mut qt = QuantileTransformer::new().n_quantiles(1000);
        qt.fit(df.clone()).unwrap();

        let out = qt.transform(df).unwrap();
        let vals: Vec<f64> = out
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();

        assert_eq!(vals.len(), 2);
        assert_relative_eq!(vals[0], 0.0, epsilon = 1e-6);
        assert_relative_eq!(vals[1], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_constant_column() {
        let x = Column::from(Series::new("x".into(), &[5.0f64, 5.0, 5.0]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut qt = QuantileTransformer::new().n_quantiles(3);
        qt.fit(df.clone()).unwrap();
        let out = qt.transform(df).unwrap();
        let vals: Vec<f64> = out
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();

        // All identical values should map to the same rank
        for v in &vals {
            assert_relative_eq!(*v, 0.5, epsilon = 1e-6);
        }
    }

    fn make_single_col(values: &[f64]) -> DataFrame {
        let col = Column::from(Series::new("x".into(), values));
        DataFrame::new(values.len(), vec![col]).unwrap()
    }

    #[test]
    fn test_small_magnitude_column_not_collapsed() {
        // Genuine spread far below the absolute `f64::EPSILON` threshold must
        // still be ranked, not treated as a constant column.
        let vals = [1e-300, 2e-300, 3e-300, 4e-300, 5e-300];
        let df = make_single_col(&vals);
        let mut qt = QuantileTransformer::new().n_quantiles(5);
        qt.fit(df.clone()).unwrap();
        let out = qt.transform(df).unwrap();
        let got = column_values(&out, "x");
        let want = [0.0, 0.25, 0.5, 0.75, 1.0];
        for (g, w) in got.iter().zip(want.iter()) {
            assert_relative_eq!(*g, *w, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_large_magnitude_adjacent_values_stay_distinct() {
        // One representable step apart at `1e16`. Exact endpoint comparison keeps
        // these distinct; a magnitude-relative threshold (`EPSILON * 1e16` is
        // about `2.22`, above the gap of `2.0`) would fold them into `0.5` and
        // silently flatten the column.
        let lo = 1e16f64;
        let hi = lo + 2.0;
        assert_ne!(lo, hi);
        let df = make_single_col(&[lo, hi]);
        let mut qt = QuantileTransformer::new().n_quantiles(2);
        qt.fit(df.clone()).unwrap();
        let got = column_values(&qt.transform(df).unwrap(), "x");
        assert_relative_eq!(got[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(got[1], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_zero_only_column_stays_degenerate() {
        // All-zero, including a signed zero: `-0.0 == 0.0`, so the endpoints
        // are still equal and the column keeps the documented mid-value.
        let df = make_single_col(&[-0.0, 0.0, 0.0]);
        let mut qt = QuantileTransformer::new().n_quantiles(3);
        qt.fit(df.clone()).unwrap();
        let got = column_values(&qt.transform(df).unwrap(), "x");
        for v in &got {
            assert_relative_eq!(*v, 0.5, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_empty_input_error() {
        let df = DataFrame::new(0, Vec::<Column>::new()).unwrap();
        let mut qt = QuantileTransformer::new();
        let result = qt.fit(df);
        assert!(result.is_err());
    }

    #[test]
    fn test_all_null_column_error() {
        let x = Column::from(Series::new("x".into(), &[None::<f64>, None, None]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut qt = QuantileTransformer::new();
        let result = qt.fit(df);
        assert!(result.is_err());
    }

    #[test]
    fn test_n_quantiles_parameter() {
        // Use an irregularly-spaced dataset where n_quantiles matters.
        let x = Column::from(Series::new(
            "x".into(),
            &[1.0f64, 2.0, 4.0, 8.0, 16.0, 32.0],
        ));
        let df = DataFrame::new(6, vec![x]).unwrap();

        let mut qt_small = QuantileTransformer::new().n_quantiles(3);
        qt_small.fit(df.clone()).unwrap();
        let out_small = qt_small.transform(df.clone()).unwrap();
        let vals_small: Vec<f64> = out_small
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();

        let mut qt_large = QuantileTransformer::new().n_quantiles(6);
        qt_large.fit(df.clone()).unwrap();
        let out_large = qt_large.transform(df).unwrap();
        let vals_large: Vec<f64> = out_large
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();

        // With 3 quantiles (refs at q=0, 0.5, 1), value 4.0 interpolates
        // between ref[0]=1.0 and ref[1]=6.0 → rank = (0 + 0.6) / 2 = 0.3
        assert_relative_eq!(vals_small[2], 0.3, epsilon = 1e-6);
        // With 6 quantiles (refs at every sample), value 4.0 maps exactly
        // to rank 2/5 = 0.4, which is strictly larger.
        assert_relative_eq!(vals_large[2], 0.4, epsilon = 1e-6);
        assert!(vals_small[2] < vals_large[2]);
    }

    fn column_values(df: &DataFrame, name: &str) -> Vec<f64> {
        df.column(name)
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect()
    }

    #[test]
    fn test_inverse_roundtrip_uniform() {
        let vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let col = Column::from(Series::new("x".into(), &vals));
        let df = DataFrame::new(vals.len(), vec![col]).unwrap();

        let mut qt = QuantileTransformer::new();
        qt.fit(df.clone()).unwrap();
        let transformed = qt.transform(df.clone()).unwrap();
        let restored = qt.inverse_transform(transformed).unwrap();

        let want = column_values(&df, "x");
        let got = column_values(&restored, "x");
        for (w, g) in want.iter().zip(&got) {
            assert_relative_eq!(*w, *g, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_inverse_roundtrip_constant_subnormal() {
        let value = f64::from_bits(1);
        let mut qt = QuantileTransformer::new();
        qt.fit(df!("x" => [value, value]).unwrap()).unwrap();

        let transformed = qt.transform(df!("x" => [value]).unwrap()).unwrap();
        assert_eq!(column_values(&transformed, "x"), vec![0.5]);

        let restored = qt.inverse_transform(transformed).unwrap();
        assert_eq!(column_values(&restored, "x"), vec![value]);
    }

    #[test]
    fn test_inverse_roundtrip_normal() {
        let vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let col = Column::from(Series::new("x".into(), &vals));
        let df = DataFrame::new(vals.len(), vec![col]).unwrap();

        let mut qt = QuantileTransformer::new().output_distribution(OutputDistribution::Normal);
        qt.fit(df.clone()).unwrap();
        let transformed = qt.transform(df.clone()).unwrap();
        let restored = qt.inverse_transform(transformed).unwrap();

        let want = column_values(&df, "x");
        let got = column_values(&restored, "x");
        for (w, g) in want.iter().zip(&got) {
            assert_relative_eq!(*w, *g, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_inverse_clamps_ranks_outside_unit_interval() {
        let vals = [1.0, 2.0, 3.0];
        let col = Column::from(Series::new("x".into(), &vals));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut qt = QuantileTransformer::new();
        qt.fit(df).unwrap();

        let out = Column::from(Series::new("x".into(), &[-5.0f64, 5.0]));
        let ranks = DataFrame::new(2, vec![out]).unwrap();
        let restored = qt.inverse_transform(ranks).unwrap();

        let got = column_values(&restored, "x");
        assert_relative_eq!(got[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(got[1], 3.0, epsilon = 1e-12);
    }

    #[test]
    fn test_inverse_before_fit_is_not_fitted() {
        let col = Column::from(Series::new("x".into(), &[0.5f64]));
        let df = DataFrame::new(1, vec![col]).unwrap();

        let err = QuantileTransformer::new()
            .inverse_transform(df)
            .unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "error: {err}");
    }

    #[test]
    fn test_reports_invertible() {
        assert!(QuantileTransformer::new().is_invertible());
    }

    /// Regression for #311: `n_quantiles` after `fit` used to keep the old
    /// reference grid.
    #[test]
    fn test_n_quantiles_after_fit_clears_fitted_state() {
        let df = make_test_df();
        let mut qt = QuantileTransformer::new().n_quantiles(5);
        qt.fit(df.clone()).unwrap();
        let mut qt = qt.n_quantiles(2);
        let err = qt.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        let err = qt.inverse_transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        let err = qt
            .feature_names_out(&["a".to_string(), "b".to_string()])
            .unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");

        qt.fit(df.clone()).unwrap();
        let mut fresh = QuantileTransformer::new().n_quantiles(2);
        fresh.fit(df.clone()).unwrap();
        assert!(
            qt.transform(df.clone())
                .unwrap()
                .equals(&fresh.transform(df).unwrap())
        );
    }

    /// Regression for #311: repeated `n_quantiles` calls after `fit` keep the
    /// transformer unfitted, and a refit that fails leaves it unfitted too.
    #[test]
    fn test_n_quantiles_after_fit_stays_unfitted_until_refit_succeeds() {
        let df = make_test_df();
        let mut qt = QuantileTransformer::new().n_quantiles(5);
        qt.fit(df.clone()).unwrap();
        let mut qt = qt.n_quantiles(3).n_quantiles(0);
        let err = qt.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        let err = qt.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let err = qt.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        let err = qt.inverse_transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
    }
}
