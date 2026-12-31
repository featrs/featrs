//! Running statistics that never hold the data.
//!
//! [`OnlineStatistics`] accumulates the count, mean, variance, minimum and
//! maximum of a stream of `f64` values in O(1) memory, one value or one batch
//! at a time, and two accumulators over disjoint data can be merged.
//! [`PerColumnOnlineStatistics`] keeps one accumulator per `Float64` column of
//! a stream of `DataFrame` batches.
//!
//! With the `quantiles` cargo feature,
//! `OnlineStatistics::new_with_quantiles` also keeps a
//! [t-digest](https://github.com/tdunning/t-digest) for approximate quantiles.
//!
//! # Values that are left out
//!
//! Only finite values enter the statistics, which matches how the eager
//! transformers fit. `NaN` and `±Inf` are counted by
//! [`OnlineStatistics::non_finite_count`] and otherwise skipped, so one bad
//! value cannot turn the mean or variance into `NaN`. Nulls in a `Series` are
//! skipped and not counted.
//!
//! # Numerical behaviour
//!
//! The mean and the sum of squared deviations use Welford's update, and
//! [`OnlineStatistics::merge`] uses the pairwise update of Chan, Golub and
//! LeVeque, so no sum of squares is ever formed. Two further steps keep the
//! state finite and precise:
//!
//! * Every value is taken relative to an origin, at first the first finite
//!   value seen. A large common offset therefore cancels exactly, and a spread
//!   of `1.0` on top of `2^52` keeps its variance of `0.25`. Once the values
//!   cancel and the origin is more than twice both the mean and the next value
//!   (`1e16`, `-1e16`, then `1.0`), [`add`](OnlineStatistics::add) and
//!   [`merge`](OnlineStatistics::merge) move the origin to the mean, so the
//!   small value is not rounded away.
//! * Values are accumulated at a quarter of their offset from the origin, so
//!   no intermediate overflows even when the values span the whole
//!   `f64` range. Scaling by a power of two is exact for every value of at
//!   least about `1e-307` in magnitude, so nothing is lost on ordinary data.
//!
//! # Limits of the range
//!
//! The accumulator stores a sixteenth of `n` times the variance, the sum of
//! the squared quarter-deviations, so it covers a bounded range of spreads:
//!
//! * The variance is reported as infinite once `n * variance` exceeds about
//!   `16 * f64::MAX`, and its standard deviation with it. That is earlier than
//!   a variance above `f64::MAX` for a large `n`: a hundred values alternating
//!   between `-1e154` and `1e154` have a representable variance of `1e308`, and
//!   still report infinity. `[-1e200, 1e200]` is infinite for any `n`.
//! * A spread whose squared quarter-deviations are below the smallest normal
//!   `f64` (deviations under about `1e-154`) underflows, and the variance and
//!   standard deviation read `0.0`. `[1e-200, 2e-200, 3e-200]` is one example.
//!   The in-memory transformers have the same limit, so this is not a
//!   regression against them.
//! * A value below about `1e-307` loses its low bits when it is quartered, so
//!   a subnormal mean is approximate.
//!
//! The mean, minimum and maximum stay exact in all three cases, except for the
//! subnormal mean. The minimum and maximum of a zero and a negative zero keep
//! whichever was added first, on every platform.

use super::batch_columns::{BatchColumns, batch_column, for_each_task};
use crate::traits::{Error, Result};
use polars::prelude::*;
#[cfg(feature = "quantiles")]
use tdigest::TDigest;

/// `f64::min` leaves the sign of a tie between `0.0` and `-0.0` to the
/// platform. Return `a` when the two compare equal, so the first value keeps
/// its sign.
#[inline]
fn min_keep_first(a: f64, b: f64) -> f64 {
    if a <= b || b.is_nan() { a } else { b }
}

/// `f64::max` leaves the sign of a tie between `0.0` and `-0.0` to the
/// platform. Return `a` when the two compare equal, so the first value keeps
/// its sign.
#[inline]
fn max_keep_first(a: f64, b: f64) -> f64 {
    if a >= b || b.is_nan() { a } else { b }
}

/// Running count, mean, variance, minimum and maximum of a stream of values.
///
/// See the [module documentation](self) for which values are counted and how
/// the statistics stay accurate.
///
/// # Example
///
/// ```rust
/// use featrs::streaming::online_stats::OnlineStatistics;
///
/// let mut left = OnlineStatistics::new();
/// left.extend(&[1.0, 2.0, f64::NAN]);
/// let mut right = OnlineStatistics::new();
/// right.extend(&[3.0, 4.0]);
///
/// left.merge(&right)?;
/// assert_eq!(left.count(), 4);
/// assert_eq!(left.non_finite_count(), 1);
/// assert_eq!(left.mean(), 2.5);
/// assert_eq!(left.population_variance(), 1.25);
/// assert_eq!((left.min(), left.max()), (1.0, 4.0));
/// # Ok::<(), featrs::traits::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct OnlineStatistics {
    /// Finite values added.
    count: u64,
    /// `NaN` and `±Inf` values seen and skipped.
    non_finite: u64,
    /// Every value is accumulated relative to this: the first finite value,
    /// or the mean once the values have cancelled (see the module docs).
    origin: f64,
    /// Running mean of `(x - origin) / 4`.
    quarter_mean: f64,
    /// Sum of squared deviations of `(x - origin) / 4` from `quarter_mean`.
    quarter_m2: f64,
    min: f64,
    max: f64,
    #[cfg(feature = "quantiles")]
    digest: Option<TDigest>,
}

impl Default for OnlineStatistics {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineStatistics {
    /// Create an empty accumulator without quantile support.
    pub fn new() -> Self {
        Self {
            count: 0,
            non_finite: 0,
            origin: 0.0,
            quarter_mean: 0.0,
            quarter_m2: 0.0,
            min: f64::NAN,
            max: f64::NAN,
            #[cfg(feature = "quantiles")]
            digest: None,
        }
    }

    /// Create an empty accumulator that also estimates quantiles.
    ///
    /// The t-digest holds at most 100 centroids plus a buffer of 500 values,
    /// so memory stays bounded however many values arrive. Quantile estimates
    /// are approximate: the error is smallest near the tails, and typically
    /// within about one percent of the rank in the middle of the distribution.
    #[cfg(feature = "quantiles")]
    pub fn new_with_quantiles() -> Self {
        Self {
            digest: Some(TDigest::default()),
            ..Self::new()
        }
    }

    /// Whether this accumulator keeps a t-digest, which reads every value.
    fn has_digest(&self) -> bool {
        #[cfg(feature = "quantiles")]
        return self.digest.is_some();
        #[cfg(not(feature = "quantiles"))]
        false
    }

    /// Add one value. `NaN` and `±Inf` are counted by
    /// [`non_finite_count`](Self::non_finite_count) and otherwise skipped.
    pub fn add(&mut self, x: f64) {
        if !x.is_finite() {
            self.non_finite += 1;
            return;
        }
        if self.count == 0 {
            self.origin = x;
            self.min = x;
            self.max = x;
        } else {
            self.min = min_keep_first(self.min, x);
            self.max = max_keep_first(self.max, x);
        }
        self.count += 1;
        (self.origin, self.quarter_mean) = rebased(self.origin, self.quarter_mean, x);

        // Both terms are at most `f64::MAX / 4` in magnitude, so `y`, the
        // deltas and the mean below stay finite.
        let y = x * 0.25 - self.origin * 0.25;
        welford(
            &mut self.quarter_mean,
            &mut self.quarter_m2,
            self.count as f64,
            y,
        );

        #[cfg(feature = "quantiles")]
        if let Some(digest) = self.digest.as_mut() {
            digest.push(x);
        }
    }

    /// Add every value of a slice, as [`add`](Self::add) does.
    pub fn extend(&mut self, xs: &[f64]) {
        for &x in xs {
            self.add(x);
        }
    }

    /// Add every non-null value of a `Float64` series. Nulls are skipped and
    /// not counted.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if the series is not `Float64`.
    pub fn extend_series(&mut self, s: &Series) -> Result<()> {
        let ca = s.f64().map_err(|_| {
            Error::InvalidInput(format!(
                "OnlineStatistics.extend_series: series '{}' has dtype {}; expected Float64.",
                s.name(),
                s.dtype()
            ))
        })?;
        self.extend_chunked(ca);
        Ok(())
    }

    /// Add every non-null value of a column.
    fn extend_chunked(&mut self, ca: &Float64Chunked) {
        for arr in ca.downcast_iter() {
            if arr.validity().is_none_or(|valid| valid.unset_bits() == 0) {
                self.extend(arr.values().as_slice());
            } else {
                for &x in arr.iter().flatten() {
                    self.add(x);
                }
            }
        }
    }

    /// Merge the statistics of `other`, accumulated over different values,
    /// into `self`. The result matches adding both streams to one
    /// accumulator, up to rounding.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if only one of the two estimates quantiles, or
    /// if the merged finite or non-finite count would overflow `u64`; `self`
    /// is left unchanged.
    pub fn merge(&mut self, other: &OnlineStatistics) -> Result<()> {
        #[cfg(feature = "quantiles")]
        if self.digest.is_some() != other.digest.is_some() {
            return Err(Error::InvalidInput(
                "OnlineStatistics.merge: only one of the two accumulators estimates \
                 quantiles. Create both with new_with_quantiles(), or both with new()."
                    .into(),
            ));
        }

        let non_finite = self
            .non_finite
            .checked_add(other.non_finite)
            .ok_or_else(|| {
                Error::InvalidInput(
                    "OnlineStatistics.merge: non-finite count would overflow u64.".into(),
                )
            })?;
        let count = self.count.checked_add(other.count).ok_or_else(|| {
            Error::InvalidInput("OnlineStatistics.merge: finite count would overflow u64.".into())
        })?;

        self.non_finite = non_finite;
        if other.count > 0 {
            if self.count == 0 {
                self.count = count;
                self.origin = other.origin;
                self.quarter_mean = other.quarter_mean;
                self.quarter_m2 = other.quarter_m2;
                self.min = other.min;
                self.max = other.max;
            } else {
                self.merge_moments(other);
            }
        }

        #[cfg(feature = "quantiles")]
        if let (Some(mine), Some(theirs)) = (self.digest.as_mut(), other.digest.as_ref()) {
            let mut mine_flushed = std::mem::take(mine);
            mine_flushed.flush();
            let mut theirs = theirs.clone();
            theirs.flush();
            *mine = TDigest::merge_digests(vec![mine_flushed, theirs]);
        }
        Ok(())
    }

    /// Chan et al.'s pairwise update, with `other` re-based onto this
    /// accumulator's origin. Both counts are non-zero.
    fn merge_moments(&mut self, other: &OnlineStatistics) {
        let n_self = self.count as f64;
        let n_other = other.count as f64;
        let total = self.count + other.count;
        let n = total as f64;

        let near = self.mean().abs().max(other.mean().abs());
        (self.origin, self.quarter_mean) = rebased(self.origin, self.quarter_mean, near);
        let (other_origin, other_quarter_mean) = rebased(other.origin, other.quarter_mean, near);
        // `other`'s mean of `(x - self.origin) / 4`. Like every quarter mean
        // it is at most `f64::MAX / 2` in magnitude, so `delta` is finite.
        let other_mean = other_quarter_mean + (other_origin * 0.25 - self.origin * 0.25);
        let delta = other_mean - self.quarter_mean;

        self.quarter_mean += delta * (n_other / n);
        // `delta^2 * n_self * n_other / n`, ordered so that an overflow means
        // the result itself is not representable.
        self.quarter_m2 += other.quarter_m2 + (delta * (n_self / n)) * delta * n_other;
        self.count = total;
        self.min = min_keep_first(self.min, other.min);
        self.max = max_keep_first(self.max, other.max);
    }

    /// Number of finite values added.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Number of `NaN` and `±Inf` values seen and skipped.
    pub fn non_finite_count(&self) -> u64 {
        self.non_finite
    }

    /// Mean of the finite values, or `NaN` before any was added.
    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            return f64::NAN;
        }
        // Both terms are a quarter of a finite value, so their sum is a
        // quarter of the mean and cannot overflow.
        (self.origin * 0.25 + self.quarter_mean) * 4.0
    }

    /// Sample variance (`n - 1` denominator), or `NaN` with fewer than two
    /// finite values.
    pub fn variance(&self) -> f64 {
        self.variance_with_ddof(1)
    }

    /// Population variance (`n` denominator), or `NaN` before any finite value
    /// was added. This is the variance the scalers and `VarianceThreshold`
    /// use.
    pub fn population_variance(&self) -> f64 {
        self.variance_with_ddof(0)
    }

    /// Sample standard deviation, the square root of
    /// [`variance`](Self::variance).
    pub fn std(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Population standard deviation, the square root of
    /// [`population_variance`](Self::population_variance).
    pub fn population_std(&self) -> f64 {
        self.population_variance().sqrt()
    }

    fn variance_with_ddof(&self, ddof: u64) -> f64 {
        match self.count.checked_sub(ddof) {
            Some(denom) if denom > 0 && self.count > 0 => {
                // Divide first: `quarter_m2 / denom` is a sixteenth of the
                // variance, so this step overflows only for a variance above
                // `f64::MAX`. `quarter_m2` itself can already be infinite
                // for a large `n` (see "Limits of the range").
                (self.quarter_m2 / denom as f64) * 16.0
            }
            _ => f64::NAN,
        }
    }

    /// Smallest finite value, or `NaN` before any was added.
    pub fn min(&self) -> f64 {
        self.min
    }

    /// Largest finite value, or `NaN` before any was added.
    pub fn max(&self) -> f64 {
        self.max
    }

    /// Estimated `q`-quantile of the finite values, with `q` in `[0, 1]`.
    ///
    /// Returns `Ok(None)` when this accumulator does not estimate quantiles
    /// (it was created with [`new`](Self::new)) or no finite value was added.
    /// `q = 0` and `q = 1` return the exact minimum and maximum.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if `q` is `NaN` or outside `[0, 1]`.
    #[cfg(feature = "quantiles")]
    pub fn quantile(&self, q: f64) -> Result<Option<f64>> {
        if !(0.0..=1.0).contains(&q) {
            return Err(Error::InvalidInput(format!(
                "OnlineStatistics.quantile: q must be in [0, 1], got {q}."
            )));
        }
        let Some(digest) = self.digest.as_ref() else {
            return Ok(None);
        };
        // The digest buffers recent values; estimate from a flushed copy so
        // that reading a quantile does not need `&mut self`.
        let mut digest = digest.clone();
        digest.flush();
        Ok(digest.estimate_quantile(q))
    }

    /// Estimated quantiles for every `q` of `qs`, from one flushed copy of
    /// the digest. Each `q` must be in `[0, 1]`. `None` when this accumulator
    /// does not estimate quantiles or no finite value was added. The
    /// estimates are finite, within `[min, max]`, and non-decreasing in `q`,
    /// with `q = 0` and `q = 1` exactly the minimum and maximum.
    #[cfg(feature = "quantiles")]
    pub(crate) fn quantiles(&self, qs: &[f64]) -> Option<Vec<f64>> {
        let mut digest = self.digest.as_ref()?.clone();
        digest.flush();
        digest
            .quantiles(qs)
            .into_iter()
            .zip(qs)
            .map(|(estimate, &q)| {
                // The digest interpolates between centroids, which can
                // overflow for values near `f64::MAX` of opposite signs;
                // fall back to the weighted form of the extremes.
                estimate.map(|e| {
                    if e.is_finite() {
                        e.clamp(self.min, self.max)
                    } else {
                        self.min * (1.0 - q) + self.max * q
                    }
                })
            })
            .collect()
    }
}

/// One [`OnlineStatistics`] per `Float64` column of a stream of `DataFrame`
/// batches.
///
/// The first batch fixes the tracked columns: every `Float64` column of that
/// batch, in its order. Every later batch must hold the same `Float64`
/// columns. Columns of other dtypes are ignored.
///
/// # Example
///
/// ```rust
/// use featrs::streaming::online_stats::PerColumnOnlineStatistics;
/// use polars::prelude::*;
///
/// let mut stats = PerColumnOnlineStatistics::new();
/// stats.add_dataframe(&df!("x" => [1.0, 2.0], "label" => ["a", "b"])?)?;
/// stats.add_dataframe(&df!("x" => [3.0, 4.0], "label" => ["c", "d"])?)?;
///
/// let x = stats.column_stats("x").unwrap();
/// assert_eq!((x.count(), x.mean()), (4, 2.5));
/// assert!(stats.column_stats("label").is_none());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct PerColumnOnlineStatistics {
    /// Fixed by the first batch; `None` until then.
    columns: Option<BatchColumns>,
    /// One accumulator per tracked column, in the same order.
    stats: Vec<OnlineStatistics>,
    #[cfg(feature = "quantiles")]
    quantiles: bool,
}

impl PerColumnOnlineStatistics {
    /// Create an empty set of per-column accumulators without quantile
    /// support.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty set of per-column accumulators that also estimate
    /// quantiles. See [`OnlineStatistics::new_with_quantiles`].
    #[cfg(feature = "quantiles")]
    pub fn new_with_quantiles() -> Self {
        Self {
            quantiles: true,
            ..Self::default()
        }
    }

    fn empty_stats(&self) -> OnlineStatistics {
        #[cfg(feature = "quantiles")]
        if self.quantiles {
            return OnlineStatistics::new_with_quantiles();
        }
        OnlineStatistics::new()
    }

    /// Add every `Float64` column of a batch to its accumulator.
    ///
    /// With the `parallel` cargo feature, the columns of a large batch are
    /// spread over the rayon thread pool. The result is identical.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if the first batch has no `Float64` column, or
    /// if a later batch is missing a tracked column, holds it with another
    /// dtype, or holds a `Float64` column that is not tracked. A rejected
    /// batch adds nothing.
    pub fn add_dataframe(&mut self, df: &DataFrame) -> Result<()> {
        self.add_batch(df, "PerColumnOnlineStatistics.add_dataframe")
    }

    /// [`add_dataframe`](Self::add_dataframe), with `who` naming the caller in
    /// error messages.
    pub(crate) fn add_batch(&mut self, df: &DataFrame, who: &str) -> Result<()> {
        match &self.columns {
            Some(columns) => columns.check(df, who)?,
            None => {
                let columns = BatchColumns::from_first_batch(df, who)?;
                self.stats = columns.names().iter().map(|_| self.empty_stats()).collect();
                self.columns = Some(columns);
            }
        }
        let names = self.columns.as_ref().map_or(&[][..], BatchColumns::names);
        let columns = names.iter().zip(&mut self.stats);
        let rows = df.height();
        let cells = rows.saturating_mul(names.len());
        if rows < MIN_LANE_ROWS || names.len() < MIN_LANE_COLUMNS {
            return for_each_task(columns, cells, |(name, stats)| {
                stats.extend_chunked(batch_column(df, name, who)?);
                Ok(())
            });
        }

        // One accumulator spends its time waiting for the previous value's
        // division. Columns do not depend on each other, so the plain ones are
        // added several at a time.
        let mut side_by_side = Vec::with_capacity(names.len());
        let mut one_by_one = Vec::new();
        for (name, stats) in columns {
            let ca = batch_column(df, name, who)?;
            if ca.null_count() == 0 && ca.chunks().len() == 1 && !stats.has_digest() {
                side_by_side.push((stats, ca.downcast_as_array().values().as_slice()));
            } else {
                one_by_one.push((stats, ca));
            }
        }
        for_each_task(side_by_side.chunks_mut(LANES), cells, |group| {
            extend_group(group);
            Ok(())
        })?;
        for_each_task(one_by_one.into_iter(), cells, |(stats, ca)| {
            stats.extend_chunked(ca);
            Ok(())
        })
    }

    /// Whether a first batch has fixed the tracked columns.
    pub(crate) fn is_started(&self) -> bool {
        self.columns.is_some()
    }

    /// The accumulator of a tracked column, or `None` if the column is not
    /// tracked.
    pub fn column_stats(&self, name: &str) -> Option<&OnlineStatistics> {
        self.iter()
            .find(|(tracked, _)| *tracked == name)
            .map(|(_, stats)| stats)
    }

    /// Tracked column names and their accumulators, in the order of the first
    /// batch.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &OnlineStatistics)> {
        let names = self.columns.as_ref().map_or(&[][..], BatchColumns::names);
        names.iter().map(String::as_str).zip(&self.stats)
    }
}

/// Welford's update of a running mean and sum of squared deviations with `y`,
/// the `count`-th value.
#[inline(always)]
fn welford(mean: &mut f64, m2: &mut f64, count: f64, y: f64) {
    let delta = y - *mean;
    *mean += delta / count;
    *m2 += delta * (y - *mean);
}

/// Whether the origin, given as a quarter of it, is more than twice both the
/// mean and `near`.
#[inline(always)]
fn is_stale(quarter_origin: f64, quarter_mean: f64, near: f64) -> bool {
    let mean_quarter = quarter_origin + quarter_mean;
    let quarter_origin = quarter_origin.abs();
    // `&` and two comparisons compile to better SIMD code than `max`.
    (quarter_origin > 2.0 * mean_quarter.abs()) & (quarter_origin > 2.0 * (near.abs() * 0.25))
}

/// Move `origin` to the mean when it is more than twice both the mean and
/// `near`, the value about to be combined. Such a value is rounded away by
/// `x / 4 - origin / 4`: after `1e16, -1e16`, a later `1.0` was lost (issue
/// #655). Otherwise both are returned unchanged.
fn rebased(origin: f64, quarter_mean: f64, near: f64) -> (f64, f64) {
    let mean_quarter = origin * 0.25 + quarter_mean;
    let new_origin = mean_quarter * 4.0;
    if !is_stale(origin * 0.25, quarter_mean, near) || !new_origin.is_finite() {
        return (origin, quarter_mean);
    }
    // `mean_quarter - origin / 4` is close to `quarter_mean`, so the
    // subtraction keeps what the rounded mean left out.
    (new_origin, quarter_mean - (mean_quarter - origin * 0.25))
}

/// Accumulators updated side by side in [`Lanes`].
const LANES: usize = 8;

/// The fewest columns, and rows, for which [`Lanes`] beats one column at a
/// time.
const MIN_LANE_COLUMNS: usize = 3;
const MIN_LANE_ROWS: usize = 16;

/// Add up to [`LANES`] columns of one length to their accumulators, exactly as
/// [`OnlineStatistics::add`] adds each value.
fn extend_group(group: &mut [(&mut OnlineStatistics, &[f64])]) {
    if group.len() < MIN_LANE_COLUMNS {
        for (stats, values) in group {
            stats.extend(values);
        }
        return;
    }
    let rows = group[0].1.len();
    // A short group repeats its columns. The repeats are computed, not stored.
    let columns: [&[f64]; LANES] = std::array::from_fn(|l| &group[l % group.len()].1[..rows]);
    let mut row = 0;
    while row < rows {
        if group.iter().all(|(stats, _)| stats.count > 0) {
            let mut lanes = Lanes::load(group);
            let start = row;
            while row < rows && lanes.add(std::array::from_fn(|l| columns[l][row])) {
                row += 1;
            }
            lanes.store(group, (row - start) as u64);
        }
        // A first value, or one that moves an origin. Moves are few: each one
        // at least halves the origin.
        if row < rows {
            for (stats, values) in group.iter_mut() {
                stats.add(values[row]);
            }
            row += 1;
        }
    }
}

/// The fields of [`LANES`] accumulators as arrays, which the compiler can turn
/// into SIMD code. Every accumulator already holds a finite value.
struct Lanes {
    /// Exact: a column holds far fewer than `2^53` values.
    count: [f64; LANES],
    quarter_origin: [f64; LANES],
    quarter_mean: [f64; LANES],
    quarter_m2: [f64; LANES],
    min: [f64; LANES],
    max: [f64; LANES],
}

impl Lanes {
    /// The accumulators of `group`, repeated to fill the lanes.
    fn load(group: &[(&mut OnlineStatistics, &[f64])]) -> Self {
        let field = |get: fn(&OnlineStatistics) -> f64| {
            std::array::from_fn(|l| get(&*group[l % group.len()].0))
        };
        Self {
            count: field(|s| s.count as f64),
            quarter_origin: field(|s| s.origin * 0.25),
            quarter_mean: field(|s| s.quarter_mean),
            quarter_m2: field(|s| s.quarter_m2),
            min: field(|s| s.min),
            max: field(|s| s.max),
        }
    }

    /// Write the state back after `rows` rows. The origins have not moved.
    fn store(&self, group: &mut [(&mut OnlineStatistics, &[f64])], rows: u64) {
        for (l, (stats, _)) in group.iter_mut().enumerate() {
            let count = self.count[l] as u64;
            stats.non_finite += rows - (count - stats.count);
            stats.count = count;
            stats.quarter_mean = self.quarter_mean[l];
            stats.quarter_m2 = self.quarter_m2[l];
            stats.min = self.min[l];
            stats.max = self.max[l];
        }
    }

    /// Add one value to each lane as [`OnlineStatistics::add`] does, or change
    /// nothing and return `false` when a lane has to move its origin first.
    #[inline(always)]
    fn add(&mut self, row: [f64; LANES]) -> bool {
        let mut stale = false;
        for (l, &x) in row.iter().enumerate() {
            stale |= is_stale(self.quarter_origin[l], self.quarter_mean[l], x);
        }
        if stale {
            return false;
        }
        for (l, &x) in row.iter().enumerate() {
            // A value equal to the mean, the minimum or the maximum changes
            // none of them, so it stands in for a skipped one.
            let or = |neutral: f64, value: f64| if x.is_finite() { value } else { neutral };
            self.count[l] += or(0.0, 1.0);
            let y = or(self.quarter_mean[l], x * 0.25 - self.quarter_origin[l]);
            welford(
                &mut self.quarter_mean[l],
                &mut self.quarter_m2[l],
                self.count[l],
                y,
            );
            // The same calls as in `add`, so that a tie of both zeros keeps the
            // same one.
            self.min[l] = min_keep_first(self.min[l], or(self.min[l], x));
            self.max[l] = max_keep_first(self.max[l], or(self.max[l], x));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Two-pass reference statistics over the finite values, computed on
    /// their exact offsets from the first value so that a large common
    /// offset does not cost the reference its precision.
    fn two_pass(xs: &[f64]) -> (f64, f64) {
        let finite: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
        let n = finite.len() as f64;
        let x0 = finite[0];
        let d: Vec<f64> = finite.iter().map(|x| x - x0).collect();
        let mean_d = d.iter().sum::<f64>() / n;
        let ss = d.iter().map(|v| (v - mean_d).powi(2)).sum::<f64>();
        (x0 + mean_d, ss / n)
    }

    fn stats_of(xs: &[f64]) -> OnlineStatistics {
        let mut s = OnlineStatistics::new();
        s.extend(xs);
        s
    }

    #[test]
    fn test_empty_accumulator() {
        let s = OnlineStatistics::new();
        assert_eq!(s.count(), 0);
        for v in [
            s.mean(),
            s.variance(),
            s.population_variance(),
            s.std(),
            s.min(),
            s.max(),
        ] {
            assert!(v.is_nan());
        }
    }

    #[test]
    fn test_single_value() {
        let s = stats_of(&[7.5]);
        assert_eq!((s.count(), s.mean(), s.min(), s.max()), (1, 7.5, 7.5, 7.5));
        assert_eq!(s.population_variance(), 0.0);
        assert!(s.variance().is_nan(), "sample variance needs two values");
        assert!(s.std().is_nan());
    }

    /// A tie between `0.0` and `-0.0` keeps the sign of the value added
    /// first, whichever order the two arrive in.
    #[test]
    fn test_tied_zeros_keep_the_first_value() {
        for (xs, negative) in [([0.0, -0.0], false), ([-0.0, 0.0], true)] {
            let s = stats_of(&xs);
            assert_eq!(s.min(), 0.0);
            assert_eq!(s.max(), 0.0);
            assert_eq!(s.min().is_sign_negative(), negative, "min for {xs:?}");
            assert_eq!(s.max().is_sign_negative(), negative, "max for {xs:?}");
        }
    }

    /// Merging two accumulators applies the same rule: the left side was
    /// added first, so its zero keeps its sign on a tie.
    #[test]
    fn test_tied_zeros_in_merge_keep_the_left_side() {
        let mut left = stats_of(&[0.0]);
        left.merge(&stats_of(&[-0.0])).unwrap();
        assert_eq!((left.min(), left.max()), (0.0, 0.0));
        assert!(!left.min().is_sign_negative());
        assert!(!left.max().is_sign_negative());

        let mut right = stats_of(&[-0.0]);
        right.merge(&stats_of(&[0.0])).unwrap();
        assert_eq!((right.min(), right.max()), (-0.0, -0.0));
        assert!(right.min().is_sign_negative());
        assert!(right.max().is_sign_negative());
    }

    #[test]
    fn test_matches_two_pass_reference() {
        let xs: Vec<f64> = (0..1_000)
            .map(|i| ((i * 7_919) % 1_009) as f64 * 0.37 - 150.0)
            .collect();
        let s = stats_of(&xs);
        let (mean, var) = two_pass(&xs);
        assert_relative_eq!(s.mean(), mean, max_relative = 1e-12);
        assert_relative_eq!(s.population_variance(), var, max_relative = 1e-12);
        assert_relative_eq!(s.variance(), var * 1_000.0 / 999.0, max_relative = 1e-12);
        assert_relative_eq!(
            s.std(),
            (var * 1_000.0 / 999.0).sqrt(),
            max_relative = 1e-12
        );
        assert_eq!(s.min(), xs.iter().copied().fold(f64::INFINITY, f64::min));
        assert_eq!(
            s.max(),
            xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        );
    }

    /// `NaN` and `±Inf` are counted and skipped, never poisoning the moments.
    #[test]
    fn test_non_finite_values_are_counted_and_skipped() {
        let s = stats_of(&[1.0, f64::NAN, 3.0, f64::INFINITY, 5.0, f64::NEG_INFINITY]);
        assert_eq!((s.count(), s.non_finite_count()), (3, 3));
        assert_eq!(s.mean(), 3.0);
        assert_relative_eq!(s.population_variance(), 8.0 / 3.0, max_relative = 1e-15);
        assert_eq!((s.min(), s.max()), (1.0, 5.0));

        let only_nan = stats_of(&[f64::NAN]);
        assert_eq!((only_nan.count(), only_nan.non_finite_count()), (0, 1));
        assert!(only_nan.mean().is_nan());
    }

    /// Splitting the data and merging gives the same result as one pass, in
    /// either merge direction and with empty sides.
    #[test]
    fn test_merge_matches_single_pass() {
        let xs: Vec<f64> = (0..500).map(|i| (i as f64).sin() * 1e3 + 42.0).collect();
        let whole = stats_of(&xs);
        for split in [0, 1, 137, 499, 500] {
            let (a, b) = xs.split_at(split);
            for (first, second) in [(a, b), (b, a)] {
                let mut merged = stats_of(first);
                merged.merge(&stats_of(second)).unwrap();
                assert_eq!(merged.count(), whole.count(), "split {split}");
                assert_relative_eq!(merged.mean(), whole.mean(), max_relative = 1e-12);
                assert_relative_eq!(
                    merged.population_variance(),
                    whole.population_variance(),
                    max_relative = 1e-12
                );
                assert_eq!((merged.min(), merged.max()), (whole.min(), whole.max()));
            }
        }
    }

    #[test]
    fn test_values_after_cancelling_large_values_are_kept() {
        // The origin stayed at 1e16 and 1.0 - 1e16 rounded the 1.0 away (issue #655).
        let third = 1.0 / 3.0;
        let mut seq = OnlineStatistics::new();
        seq.extend(&[1e16, -1e16, 1.0]);
        assert_relative_eq!(seq.mean(), third, epsilon = 1e-15);

        let mut cancelled = OnlineStatistics::new();
        cancelled.extend(&[1e16, -1e16]);
        let mut one = OnlineStatistics::new();
        one.add(1.0);

        let mut a = cancelled.clone();
        a.merge(&one).unwrap();
        assert_eq!(a.count(), 3);
        assert_relative_eq!(a.mean(), third, epsilon = 1e-15);

        let mut b = one.clone();
        b.merge(&cancelled).unwrap();
        assert_relative_eq!(b.mean(), third, epsilon = 1e-15);
        // Variance needs no rebasing: 2e32 / 3 either way.
        assert_relative_eq!(a.population_variance(), 2e32 / 3.0, max_relative = 1e-15);
        assert_relative_eq!(b.population_variance(), 2e32 / 3.0, max_relative = 1e-15);
        assert_relative_eq!(seq.population_variance(), 2e32 / 3.0, max_relative = 1e-15);
    }

    #[test]
    fn test_merge_adds_non_finite_counts() {
        let mut a = stats_of(&[f64::NAN, 1.0]);
        a.merge(&stats_of(&[f64::INFINITY])).unwrap();
        assert_eq!((a.count(), a.non_finite_count()), (1, 2));
    }

    /// A small spread on a large common offset keeps its variance: the
    /// offset cancels exactly against the first value (the shape of #510).
    #[test]
    fn test_large_common_offset_keeps_small_variance() {
        let offset = 4_503_599_627_370_496.0; // 2^52
        let s = stats_of(&[offset, offset + 1.0]);
        assert_eq!(s.population_variance(), 0.25);
        assert_eq!(s.mean(), offset + 0.5);

        let mut merged = stats_of(&[offset]);
        merged.merge(&stats_of(&[offset + 1.0])).unwrap();
        assert_eq!(merged.population_variance(), 0.25);
    }

    /// Values spanning the whole `f64` range keep a finite mean, and a
    /// variance too large for `f64` is reported as infinite.
    #[test]
    fn test_huge_magnitudes_do_not_overflow_the_state() {
        let s = stats_of(&[-f64::MAX, f64::MAX]);
        assert_eq!(s.mean(), 0.0);
        assert_eq!(s.population_variance(), f64::INFINITY);

        let s = stats_of(&[f64::MAX, f64::MAX, f64::MAX]);
        assert_eq!(s.mean(), f64::MAX);
        assert_eq!(s.population_variance(), 0.0);

        let s = stats_of(&[-1e200, 1e200]);
        assert_eq!(s.mean(), 0.0);
        assert_eq!(s.population_variance(), f64::INFINITY);
        // Below the overflow the spread is exact.
        let s = stats_of(&[-1e150, 1e150]);
        assert_relative_eq!(s.population_std(), 1e150, max_relative = 1e-15);

        let mut merged = stats_of(&[-f64::MAX]);
        merged.merge(&stats_of(&[f64::MAX])).unwrap();
        assert_eq!(merged.mean(), 0.0);
    }

    /// Spreads well inside the range keep their relative precision.
    #[test]
    fn test_small_spread_keeps_precision() {
        let xs = [1e-100, 2e-100, 3e-100];
        let s = stats_of(&xs);
        assert_relative_eq!(s.mean(), 2e-100, max_relative = 1e-15);
        let std = s.population_std();
        assert!(std > 0.0, "std underflowed to {std}");
        assert_relative_eq!(
            std,
            (2.0_f64 / 3.0).sqrt() * 1e-100,
            max_relative = 1e-12,
            epsilon = 0.0
        );
    }

    /// Below about `1e-154` the squared deviations underflow: the variance
    /// reads zero, the mean stays exact. This documents the limit in the
    /// module docs, so a change to it has to update them.
    #[test]
    fn test_spread_below_the_squared_range_reads_zero() {
        let s = stats_of(&[1e-200, 2e-200, 3e-200]);
        assert_relative_eq!(s.mean(), 2e-200, max_relative = 1e-15);
        assert_eq!(s.population_variance(), 0.0);
        assert_eq!(s.population_std(), 0.0);
    }

    /// For a large `n` the stored sum of squares overflows before the variance
    /// does: this variance is `1e308`, below `f64::MAX`, and reads infinite.
    #[test]
    fn test_variance_is_infinite_when_n_times_variance_overflows() {
        let xs: Vec<f64> = (0..100)
            .map(|i| if i % 2 == 0 { 1e154 } else { -1e154 })
            .collect();
        let s = stats_of(&xs);
        assert_eq!(s.mean(), 0.0);
        assert!(s.population_variance().is_infinite());
        // A smaller `n` of the same values stays finite.
        let small = stats_of(&xs[..4]);
        assert_relative_eq!(small.population_variance(), 1e308, max_relative = 1e-12);
    }

    #[test]
    fn test_large_count_mean() {
        let mut s = OnlineStatistics::new();
        for i in 0..1_000_000u32 {
            s.add(f64::from(i % 10));
        }
        assert_eq!(s.count(), 1_000_000);
        assert_relative_eq!(s.mean(), 4.5, max_relative = 1e-12);
        assert_relative_eq!(s.population_variance(), 8.25, max_relative = 1e-12);
    }

    #[test]
    fn test_extend_series_skips_nulls_and_rejects_other_dtypes() {
        let mut s = OnlineStatistics::new();
        s.extend_series(&Series::new("x".into(), &[Some(1.0), None, Some(3.0)]))
            .unwrap();
        assert_eq!((s.count(), s.non_finite_count(), s.mean()), (2, 0, 2.0));

        let err = s
            .extend_series(&Series::new("n".into(), &[1_i64, 2]))
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(err.to_string().contains("expected Float64"), "got: {err}");
        assert_eq!(s.count(), 2, "a rejected series adds nothing");
    }

    fn frame(x: &[f64], y: &[f64]) -> DataFrame {
        df!("x" => x, "y" => y, "label" => vec!["a"; x.len()]).unwrap()
    }

    #[test]
    fn test_per_column_matches_concatenated_data() {
        let mut stats = PerColumnOnlineStatistics::new();
        stats
            .add_dataframe(&frame(&[1.0, 2.0], &[10.0, f64::NAN]))
            .unwrap();
        stats.add_dataframe(&frame(&[3.0], &[30.0])).unwrap();

        let names: Vec<&str> = stats.iter().map(|(name, _)| name).collect();
        assert_eq!(names, ["x", "y"]);
        let x = stats.column_stats("x").unwrap();
        assert_eq!((x.count(), x.mean()), (3, 2.0));
        let y = stats.column_stats("y").unwrap();
        assert_eq!((y.count(), y.non_finite_count(), y.mean()), (2, 1, 20.0));
        assert!(stats.column_stats("label").is_none());
    }

    #[test]
    fn test_per_column_rejects_mismatched_batches_without_changes() {
        let mut stats = PerColumnOnlineStatistics::new();
        stats.add_dataframe(&frame(&[1.0], &[2.0])).unwrap();

        let missing = df!("x" => [5.0]).unwrap();
        let retyped = df!("x" => [5.0], "y" => [5_i64]).unwrap();
        let extra = df!("x" => [5.0], "y" => [5.0], "z" => [5.0]).unwrap();
        for (batch, needle) in [
            (missing, "missing"),
            (retyped, "expected Float64"),
            (extra, "not in the first batch"),
        ] {
            let err = stats.add_dataframe(&batch).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
            assert!(err.to_string().contains(needle), "got: {err}");
        }
        assert_eq!(stats.column_stats("x").unwrap().count(), 1);
    }

    #[test]
    fn test_per_column_first_batch_needs_a_float_column() {
        let mut stats = PerColumnOnlineStatistics::new();
        let err = stats
            .add_dataframe(&df!("label" => ["a"]).unwrap())
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        // Nothing was fixed, so a later Float64 batch starts tracking.
        stats.add_dataframe(&df!("x" => [1.0]).unwrap()).unwrap();
        assert_eq!(stats.column_stats("x").unwrap().count(), 1);
    }

    /// Finite and other values that take every path of `add`: ties of both
    /// zeros, subnormals, overflow, and origins at and past the point where
    /// they move.
    const HARD_VALUES: [f64; 16] = [
        0.0,
        -0.0,
        1.0,
        -2.5,
        4.0,
        8.0,
        -8.0,
        1e16,
        -1e16,
        f64::MAX,
        f64::MIN,
        1.5e-323,
        -4e-323,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    /// Add `batches`, each a list of columns, and compare every accumulator
    /// bit for bit with one that got its values one at a time.
    fn assert_matches_add(batches: &[Vec<Column>]) {
        let mut stats = PerColumnOnlineStatistics::new();
        let mut expected = vec![OnlineStatistics::new(); batches[0].len()];
        for columns in batches {
            for (expected, column) in expected.iter_mut().zip(columns) {
                for x in column.f64().unwrap().iter().flatten() {
                    expected.add(x);
                }
            }
            let batch = DataFrame::new(columns[0].len(), columns.clone()).unwrap();
            stats.add_dataframe(&batch).unwrap();
            // `{:?}` shows every field and tells the zeros apart.
            let got: Vec<_> = stats.iter().map(|(_, s)| format!("{s:?}")).collect();
            let expected: Vec<_> = expected.iter().map(|s| format!("{s:?}")).collect();
            assert_eq!(got, expected);
        }
    }

    /// Large enough for the rayon pool with the `parallel` feature, with
    /// columns that have nulls or several chunks among the plain ones.
    #[test]
    fn test_large_batches_match_adding_each_value() {
        let batch = |seed: usize| -> Vec<Column> {
            (0..21)
                .map(|c| {
                    let value = |i: usize| ((i * 7_919 + c * 31 + seed) % 1_009) as f64 * 0.37;
                    let name = format!("c{c}");
                    let mut ca = Float64Chunked::from_vec("".into(), (0..500).map(value).collect());
                    ca.append(&Float64Chunked::from_iter_options(
                        "".into(),
                        (500..1_000).map(|i| (c % 9 != 4 || i % 7 != 0).then(|| value(i))),
                    ))
                    .unwrap();
                    let ca = if c % 9 == 2 {
                        ca
                    } else {
                        ca.rechunk().into_owned()
                    };
                    ca.with_name(name.as_str().into()).into_column()
                })
                .collect()
        };
        assert_matches_add(&[batch(0), batch(5)]);
    }

    /// Which of two tied zeros becomes the minimum or maximum must not depend
    /// on how the columns are added.
    #[test]
    fn test_tied_zeros_keep_the_sign_add_keeps() {
        for rows in MIN_LANE_ROWS..MIN_LANE_ROWS + 6 {
            let columns = (0..LANES)
                .map(|c| {
                    let zero = |i| if i % (c + 2) == 0 { -0.0 } else { 0.0 };
                    let zeros: Vec<f64> = (0..rows).map(zero).collect();
                    Column::new(format!("c{c}").into(), zeros)
                })
                .collect();
            assert_matches_add(&[columns]);
        }
    }

    proptest::proptest! {
        /// Columns added side by side end in the state `add` gives each alone.
        #[test]
        fn prop_batches_match_adding_each_value(
            width in 1usize..20,
            rows in proptest::collection::vec(1usize..60, 1..4),
            hard in 0.0f64..0.5,
            seed in proptest::prelude::any::<u64>(),
        ) {
            let mut state = seed | 1;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut value = |_| {
                let unit = (next() >> 11) as f64 / (1u64 << 53) as f64;
                if unit < hard {
                    HARD_VALUES[next() as usize % HARD_VALUES.len()]
                } else {
                    (unit - 0.5) * 1e3
                }
            };
            let batches: Vec<Vec<Column>> = rows
                .iter()
                .map(|&rows| {
                    (0..width)
                        .map(|c| {
                            let values: Vec<f64> = (0..rows).map(&mut value).collect();
                            Column::new(format!("c{c}").into(), values)
                        })
                        .collect()
                })
                .collect();
            assert_matches_add(&batches);
        }

        /// Any split into two merged halves agrees with the two-pass
        /// reference, across magnitudes.
        #[test]
        fn prop_merge_matches_two_pass(
            xs in proptest::collection::vec(-1e3f64..1e3, 2..200),
            split in 0usize..200,
            scale in proptest::sample::select(vec![1e-150, 1e-10, 1.0, 1e10, 1e100]),
            offset in proptest::sample::select(vec![0.0, 1e6, -1e12]),
        ) {
            let xs: Vec<f64> = xs.into_iter().map(|x| x * scale + offset).collect();
            let split = split.min(xs.len());
            let mut s = stats_of(&xs[..split]);
            s.merge(&stats_of(&xs[split..])).unwrap();
            let (mean, var) = two_pass(&xs);
            let spread = xs.iter().map(|x| (x - mean).abs()).fold(0.0, f64::max);
            proptest::prop_assert!((s.mean() - mean).abs() <= 1e-12 * (mean.abs() + spread));
            proptest::prop_assert!((s.population_variance() - var).abs() <= 1e-9 * var + f64::MIN_POSITIVE);
        }
    }

    #[test]
    fn test_merge_rejects_count_overflow_without_changes() {
        let mut s = OnlineStatistics::new();
        s.add(1.0);
        s.count = u64::MAX;
        let before = s.clone();
        let mut other = OnlineStatistics::new();
        other.add(2.0);
        other.add(f64::NAN);
        let err = s.merge(&other).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        assert_eq!(s.count, before.count);
        assert_eq!(s.non_finite, before.non_finite);
        assert_eq!(s.origin, before.origin);
        assert_eq!(s.quarter_mean, before.quarter_mean);
        assert_eq!(s.quarter_m2, before.quarter_m2);
        assert_eq!(s.min, before.min);
        assert_eq!(s.max, before.max);
    }

    #[test]
    fn test_merge_rejects_non_finite_overflow_without_changes() {
        let mut s = OnlineStatistics::new();
        s.add(1.0);
        s.non_finite = u64::MAX;
        let before = s.clone();
        let mut other = OnlineStatistics::new();
        other.add(f64::NAN);
        let err = s.merge(&other).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        assert_eq!(s.count, before.count);
        assert_eq!(s.non_finite, before.non_finite);
        assert_eq!(s.origin, before.origin);
        assert_eq!(s.quarter_mean, before.quarter_mean);
        assert_eq!(s.quarter_m2, before.quarter_m2);
        assert_eq!(s.min, before.min);
        assert_eq!(s.max, before.max);
    }

    #[cfg(feature = "quantiles")]
    mod quantiles {
        use super::*;

        #[test]
        fn test_quantiles_approximate_the_data() {
            let mut s = OnlineStatistics::new_with_quantiles();
            let xs: Vec<f64> = (0..10_001).map(|i| ((i * 7_919) % 10_001) as f64).collect();
            s.extend(&xs);
            assert_eq!(s.quantile(0.0).unwrap(), Some(0.0));
            assert_eq!(s.quantile(1.0).unwrap(), Some(10_000.0));
            for q in [0.01, 0.25, 0.5, 0.75, 0.99] {
                let got = s.quantile(q).unwrap().unwrap();
                assert!((got - q * 10_000.0).abs() <= 100.0, "q {q}: {got}");
            }
        }

        #[test]
        fn test_quantiles_after_merge() {
            let mut a = OnlineStatistics::new_with_quantiles();
            a.extend(&(0..5_000).map(f64::from).collect::<Vec<_>>());
            let mut b = OnlineStatistics::new_with_quantiles();
            b.extend(&(5_000..10_000).map(f64::from).collect::<Vec<_>>());
            a.merge(&b).unwrap();
            let median = a.quantile(0.5).unwrap().unwrap();
            assert!((median - 5_000.0).abs() <= 100.0, "median {median}");
        }

        #[test]
        fn test_quantile_edge_cases() {
            let plain = stats_of(&[1.0, 2.0]);
            assert_eq!(plain.quantile(0.5).unwrap(), None);
            let empty = OnlineStatistics::new_with_quantiles();
            assert_eq!(empty.quantile(0.5).unwrap(), None);
            for q in [-0.1, 1.1, f64::NAN] {
                assert!(matches!(empty.quantile(q), Err(Error::InvalidInput(_))));
            }
            let mut with_nan = OnlineStatistics::new_with_quantiles();
            with_nan.extend(&[f64::NAN, 3.0]);
            assert_eq!(with_nan.quantile(0.5).unwrap(), Some(3.0));
        }

        #[test]
        fn test_merge_rejects_mismatched_quantile_support() {
            let mut a = OnlineStatistics::new_with_quantiles();
            a.add(1.0);
            let err = a.merge(&stats_of(&[2.0])).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
            assert_eq!(a.count(), 1, "a rejected merge changes nothing");
        }

        #[test]
        fn test_per_column_quantiles() {
            let mut stats = PerColumnOnlineStatistics::new_with_quantiles();
            stats
                .add_dataframe(&df!("x" => [1.0, 2.0, 3.0]).unwrap())
                .unwrap();
            let median = stats.column_stats("x").unwrap().quantile(0.5).unwrap();
            assert_eq!(median, Some(2.0));
        }
    }
}
