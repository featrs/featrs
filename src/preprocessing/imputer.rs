//! Missing value imputation.
//!
//! [`SimpleImputer`] replaces missing values with a statistic computed from
//! the non-missing values in each column. Both `null` (`None`) and `NaN`
//! cells count as missing, matching the crate-wide convention; the fill
//! statistic is computed only from non-`NaN` values, and an all-`NaN` column
//! is rejected like an all-null one.

use crate::streaming::batch_columns::BatchColumns;
#[cfg(feature = "quantiles")]
use crate::streaming::online_stats::OnlineStatistics;
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_required_present, fitted_state, identity_names};
use crate::traits::streaming::FitPartial;
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{
    copy_sort_keys, f64_values, from_sort_key, map_columns, require_f64_columns, require_finite,
    select_with_next,
};
use polars::prelude::*;
use polars::series::IsSorted;
use std::collections::{BTreeSet, HashMap};

/// Strategy for computing imputation values.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Strategy {
    /// Replace missing values with the column mean.
    Mean,
    /// Replace missing values with the column median.
    Median,
    /// Replace missing values with the most frequent value in the column.
    /// Ties choose the smallest value according to [`f64::total_cmp`].
    MostFrequent,
    /// Replace missing values with a constant value.
    Constant(f64),
}

impl Strategy {
    /// Short strategy label used in error messages.
    fn label(&self) -> &'static str {
        match self {
            Strategy::Mean => "Mean",
            Strategy::Median => "Median",
            Strategy::MostFrequent => "MostFrequent",
            Strategy::Constant(_) => "Constant",
        }
    }
}

/// A Neumaier-compensated running sum.
///
/// A plain row-order sum loses small values when they are added next to
/// large ones: `1e16 + 1.0 - 1e16` rounds to `0.0` (issue #498). The
/// correction keeps the rounding error, so the small value survives. `fit`
/// and the batched fit both add their values through this type in row
/// order, so they give the same mean bit for bit.
///
/// A second sum of the values times `2^-64` (exact for all but the tiniest
/// values) gives the mean when the plain sum overflows although every value
/// is finite (#652).
#[derive(Debug, Clone, Copy)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
    scaled_sum: f64,
    scaled_correction: f64,
}

/// `2^-64`: the values are multiplied by it in [`CompensatedSum`]'s
/// overflow fallback.
const OVERFLOW_SCALE: f64 = 1.0 / 18_446_744_073_709_551_616.0;

/// Add `value` to a Neumaier sum and its correction.
fn neumaier_add(sum: &mut f64, correction: &mut f64, value: f64) {
    let next = *sum + value;
    *correction += if sum.abs() >= value.abs() {
        (*sum - next) + value
    } else {
        (value - next) + *sum
    };
    *sum = next;
}

impl CompensatedSum {
    /// An empty sum. It starts at `-0.0`, as the sum of an iterator of `f64`
    /// does, so that a column of `-0.0` keeps its sign.
    const fn new() -> Self {
        Self {
            sum: -0.0,
            correction: 0.0,
            scaled_sum: 0.0,
            scaled_correction: 0.0,
        }
    }

    fn add(&mut self, value: f64) {
        neumaier_add(&mut self.sum, &mut self.correction, value);
        neumaier_add(
            &mut self.scaled_sum,
            &mut self.scaled_correction,
            value * OVERFLOW_SCALE,
        );
    }

    /// The mean of the `count` values added so far.
    ///
    /// An infinite or `NaN` sum is returned as is, as a plain sum would give
    /// it, and a zero correction leaves the sign of a `-0.0` sum alone.
    /// `sum + correction` can overflow even when the mean is finite (sum `M`
    /// and correction `3t` for `[M, -M, M, t, t, t]` with `M = f64::MAX`), so
    /// an overflowing total divides each part by the count before adding.
    fn mean(&self, count: f64) -> f64 {
        let Self {
            sum,
            correction,
            scaled_sum,
            scaled_correction,
        } = *self;
        if sum.is_infinite() && scaled_sum.is_finite() {
            // The plain sum overflowed, though every value was finite.
            return (scaled_sum / count + scaled_correction / count) / OVERFLOW_SCALE;
        }
        if !sum.is_finite() || correction == 0.0 {
            return sum / count;
        }
        let total = sum + correction;
        if total.is_infinite() {
            sum / count + correction / count
        } else {
            total / count
        }
    }
}

/// Mean of a nonempty slice using Neumaier-compensated summation.
pub(crate) fn compensated_mean(values: &[f64]) -> f64 {
    let mut sum = CompensatedSum::new();
    for &value in values {
        sum.add(value);
    }
    sum.mean(values.len() as f64)
}

/// The sum and count of the non-null, non-`NaN` values of `ca`.
fn sum_present(ca: &Float64Chunked) -> (CompensatedSum, usize) {
    let mut sum = CompensatedSum::new();
    let mut count = 0;
    let mut add = |v: f64, valid: bool| {
        if valid && !v.is_nan() {
            sum.add(v);
            count += 1;
        }
    };
    for arr in ca.downcast_iter() {
        let values = arr.values().iter();
        match arr.validity() {
            None => values.for_each(|&v| add(v, true)),
            Some(bits) => values.zip(bits).for_each(|(&v, valid)| add(v, valid)),
        }
    }
    (sum, count)
}

/// Compute the median of a nonempty, sorted slice.
pub(crate) fn median_of_sorted(values: &[f64]) -> f64 {
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        let (a, b) = (values[mid - 1], values[mid]);
        let midpoint = (a + b) / 2.0;
        // `a + b` can overflow although both values and their midpoint are
        // finite (#652).
        if midpoint.is_infinite() && a.is_finite() && b.is_finite() {
            a / 2.0 + b / 2.0
        } else {
            midpoint
        }
    } else {
        values[mid]
    }
}

/// Impute missing values using basic statistics.
///
/// Only operates on [`Float64`](DataType::Float64) columns; other columns
/// pass through unchanged, and [`fit`](Fit::fit) rejects a frame with no
/// `Float64` column with [`Error::InvalidInput`]. A `NaN` cell counts as
/// missing: it is excluded from the fill statistic and filled like a `null`
/// cell.
///
/// Every `Float64` column gets a fill value at fit, whether or not it had a
/// missing value there, so a missing value that first appears at
/// [`Transform`] is filled too. `Transform` therefore needs every `Float64`
/// column of the fit frame.
///
/// A mean or median that is not finite, such as the mean of a column holding
/// `inf`, cannot fill anything. `fit` rejects it if the column has a missing
/// value. Otherwise `Transform` returns the column as it is, and fails only if
/// a missing value has appeared in it.
///
/// With the `parallel` cargo feature, `fit` and `transform` spread the columns
/// of a large frame over the rayon thread pool. The results are identical.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::imputer::SimpleImputer;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[Some(1.0_f64), None, Some(3.0)]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut imp = SimpleImputer::mean();
/// imp.fit(df.clone())?;
/// let filled = imp.transform(df)?;
/// assert_eq!(filled.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimpleImputer {
    fitted: bool,
    strategy: Strategy,
    fill_values: Option<HashMap<String, f64>>,
    /// The columns with no missing value at fit whose fill statistic is not
    /// finite.
    #[cfg_attr(feature = "serde", serde(default))]
    unfillable: BTreeSet<String>,
    /// Running statistics of a batched fit ([`FitPartial`]).
    #[cfg_attr(feature = "serde", serde(skip))]
    partial: Option<PartialFit>,
}

/// The running statistics of a batched fit.
struct PartialFit {
    columns: BatchColumns,
    /// One accumulator per tracked column, in the same order.
    stats: Vec<ColumnStats>,
}

/// What a batched fit keeps of one column.
struct ColumnStats {
    /// Whether any cell so far was null or `NaN`. A fill value that is not
    /// finite is only an error for a column that has one.
    has_missing: bool,
    values: ValueStats,
}

/// The statistic of the non-missing values a strategy needs.
enum ValueStats {
    /// `Constant` needs no statistic.
    None,
    /// The compensated running sum and count of the non-`NaN` values, added
    /// in row order as `fit` adds them.
    Mean { sum: CompensatedSum, count: u64 },
    /// The count of each value, keyed on the bits of the value with both
    /// zeros mapped to `+0.0`, and whether a `+0.0` was seen.
    MostFrequent {
        counts: ValueCounts,
        has_pos_zero: bool,
    },
    /// A t-digest of the finite values, and the number of infinite ones,
    /// which a digest does not take.
    #[cfg(feature = "quantiles")]
    Median {
        digest: OnlineStatistics,
        neg_inf: u64,
        pos_inf: u64,
    },
}

impl ValueStats {
    fn new(strategy: Strategy) -> Self {
        match strategy {
            Strategy::Constant(_) => Self::None,
            Strategy::Mean => Self::Mean {
                sum: CompensatedSum::new(),
                count: 0,
            },
            Strategy::MostFrequent => Self::MostFrequent {
                counts: ValueCounts::default(),
                has_pos_zero: false,
            },
            #[cfg(feature = "quantiles")]
            Strategy::Median => Self::Median {
                digest: OnlineStatistics::new_with_quantiles(),
                neg_inf: 0,
                pos_inf: 0,
            },
            // `partial_fit` rejects `Median` without the feature before it
            // builds any statistics.
            #[cfg(not(feature = "quantiles"))]
            Strategy::Median => Self::None,
        }
    }

    /// Add a non-missing (non-null, non-`NaN`) value.
    fn add(&mut self, v: f64) {
        match self {
            Self::None => {}
            Self::Mean { sum, count } => {
                sum.add(v);
                *count += 1;
            }
            Self::MostFrequent {
                counts,
                has_pos_zero,
            } => {
                let (key, pos_zero) = mode_key(v);
                *has_pos_zero |= pos_zero;
                *counts.entry(key).or_default() += 1;
            }
            #[cfg(feature = "quantiles")]
            Self::Median {
                digest,
                neg_inf,
                pos_inf,
            } => {
                if v == f64::INFINITY {
                    *pos_inf += 1;
                } else if v == f64::NEG_INFINITY {
                    *neg_inf += 1;
                } else {
                    digest.add(v);
                }
            }
        }
    }
}

/// The count of each [`mode_key`], hashed with Polars' fast seeded hasher.
type ValueCounts = HashMap<u64, u64, PlRandomState>;

/// The frequency key of a value, with `-0.0` and `+0.0` sharing one count
/// (issue #438), and whether the value is `+0.0`.
fn mode_key(v: f64) -> (u64, bool) {
    let pos_zero = v == 0.0 && v.is_sign_positive();
    let key = if v == 0.0 { 0.0f64 } else { v };
    (key.to_bits(), pos_zero)
}

/// The most frequent value of a nonempty count map, the smallest by
/// [`f64::total_cmp`] on a tie. A zero keeps the sign it was observed with:
/// `-0.0` only if no `+0.0` was.
fn mode_of(counts: &ValueCounts, has_pos_zero: bool) -> Option<f64> {
    let (&max_key, _) = counts
        .iter()
        .min_by(|(a_bits, a_count), (b_bits, b_count)| {
            b_count
                .cmp(a_count)
                .then_with(|| f64::from_bits(**a_bits).total_cmp(&f64::from_bits(**b_bits)))
        })?;
    // The count merges both signs, but the fill keeps the observed
    // sign: when every observed zero is -0.0, the fill stays -0.0 so
    // sign-sensitive consumers see the same result as before the merge.
    Some(if max_key == 0.0f64.to_bits() && !has_pos_zero {
        -0.0f64
    } else {
        f64::from_bits(max_key)
    })
}

/// The median of the values with the given sort keys, or `None` for no values.
fn median_of_keys(keys: &mut [i64]) -> Option<f64> {
    let (lower, next) = select_with_next(keys, keys.len().checked_sub(1)? / 2);
    Some(match next {
        Some(upper) if keys.len().is_multiple_of(2) => median_of_sorted(&[lower, upper]),
        _ => lower,
    })
}

/// The most frequent value of the ones with the given sort keys, as
/// [`mode_of`] picks it, or `None` for no values.
///
/// Counting in a hash map is fastest while it is small and its values repeat.
/// With more distinct values, sorting and measuring the runs is.
fn mode_of_keys(keys: &mut [i64]) -> Option<f64> {
    let max_distinct = (keys.len() / 16).min(1 << 16);
    let mut counts = ValueCounts::default();
    let mut has_pos_zero = false;
    for &key in &*keys {
        let (key, pos_zero) = mode_key(from_sort_key(key));
        has_pos_zero |= pos_zero;
        *counts.entry(key).or_default() += 1;
        if counts.len() > max_distinct {
            return longest_run(keys);
        }
    }
    mode_of(&counts, has_pos_zero)
}

/// [`mode_of_keys`] by sorting. Both zeros are one run, which ends in `+0.0`
/// if there is one, and the first of the longest runs has the smallest value.
fn longest_run(keys: &mut [i64]) -> Option<f64> {
    keys.sort_unstable();
    let mut longest: &[i64] = &[];
    for run in keys.chunk_by(|&a, &b| from_sort_key(a) == from_sort_key(b)) {
        if run.len() > longest.len() {
            longest = run;
        }
    }
    longest.last().map(|&key| from_sort_key(key))
}

/// `ca` as one chunk, with `fill` in its null and `NaN` cells.
///
/// A column with nothing missing shares its buffer with the result. It is
/// still rechunked, since Polars sums chunk by chunk and a later step would
/// round differently, and it loses its sorted flag, which only a copy without
/// one would match.
fn fill_missing(ca: &Float64Chunked, fill: f64) -> Float64Chunked {
    let has_nan = ca
        .downcast_iter()
        .any(|arr| arr.values().iter().fold(false, |any, v| any | v.is_nan()));
    if ca.null_count() == 0 && !has_nan {
        return ca.rechunk().with_sorted_flag(IsSorted::Not);
    }
    let mut filled: Vec<f64> = Vec::with_capacity(ca.len());
    for arr in ca.downcast_iter() {
        let start = filled.len();
        let values = arr.values().iter();
        filled.extend(values.map(|&v| if v.is_nan() { fill } else { v }));
        if let Some(validity) = arr.validity().filter(|bits| bits.unset_bits() > 0) {
            for (cell, valid) in filled[start..].iter_mut().zip(validity) {
                // Indexing instead of branching: nulls are unpredictable.
                *cell = [fill, *cell][usize::from(valid)];
            }
        }
    }
    Float64Chunked::from_vec(ca.name().clone(), filled)
}

impl SimpleImputer {
    /// Create a new `SimpleImputer` with the given strategy.
    pub fn new(strategy: Strategy) -> Self {
        Self {
            fitted: false,
            strategy,
            fill_values: None,
            unfillable: BTreeSet::new(),
            partial: None,
        }
    }

    /// Impute using the column mean.
    pub fn mean() -> Self {
        Self::new(Strategy::Mean)
    }

    /// Impute using the column median.
    pub fn median() -> Self {
        Self::new(Strategy::Median)
    }

    /// Impute using the most frequent (mode) value.
    pub fn most_frequent() -> Self {
        Self::new(Strategy::MostFrequent)
    }

    /// Impute with a constant value.
    pub fn constant(value: f64) -> Self {
        Self::new(Strategy::Constant(value))
    }

    /// The fitted fill value of each column, sorted by column name, or `None`
    /// before `fit`. A column whose `Mean` or `Median` is not finite (and that
    /// had no missing value at fit) has no fill value and is not listed.
    pub fn statistics(&self) -> Option<Vec<(&str, f64)>> {
        let mut pairs: Vec<(&str, f64)> = self
            .fill_values
            .as_ref()?
            .iter()
            .map(|(name, fill)| (name.as_str(), *fill))
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(b.0));
        Some(pairs)
    }

    /// The error for a column with no non-missing value, for the statistic
    /// `what` (`"mean"`, `"median"` or `"mode"`).
    fn all_missing_error(&self, column: &str, what: &str) -> Error {
        Error::Computation(format!(
            "SimpleImputer({}): column '{}' has no non-missing values. \
             Cannot compute the {what} of an all-null or all-NaN column. \
             Use Strategy::Constant instead.",
            self.strategy.label(),
            column
        ))
    }

    /// Store the fitted fill values, given as column name, whether the column
    /// has a missing cell, and fill value.
    ///
    /// A non-finite `Mean` or `Median` would write `inf` or `NaN` into every
    /// null, so it is rejected for a column with a missing cell (issue #287)
    /// and recorded as unfillable for any other. A ±inf in the column always
    /// makes the Mean non-finite, and the Median only when it is one of the
    /// middle values. `MostFrequent` and `Constant` fills are used as they are.
    fn set_fills(&mut self, fills: Vec<(String, bool, f64)>) -> Result<()> {
        let statistic = match self.strategy {
            Strategy::Mean => Some("mean"),
            Strategy::Median => Some("median"),
            Strategy::MostFrequent | Strategy::Constant(_) => None,
        };
        let mut fill_values = HashMap::new();
        let mut unfillable = BTreeSet::new();
        for (name, has_missing, fill) in fills {
            if let Some(statistic) = statistic {
                let finite = require_finite(
                    fill,
                    &format!("SimpleImputer({})", self.strategy.label()),
                    &format!("column '{name}' {statistic}"),
                );
                match finite {
                    Err(error) if has_missing => return Err(error),
                    Err(_) => {
                        unfillable.insert(name);
                        continue;
                    }
                    Ok(_) => {}
                }
            }
            fill_values.insert(name, fill);
        }
        self.fill_values = Some(fill_values);
        self.unfillable = unfillable;
        self.fitted = true;
        Ok(())
    }
}

impl Fit<DataFrame> for SimpleImputer {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        self.fill_values = None;
        self.unfillable.clear();
        self.partial = None;

        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "SimpleImputer.fit received a DataFrame with 0 rows. \
                 Provide data with at least 1 row."
                    .into(),
            ));
        }
        // A frame with no Float64 column has nothing this imputer can fill, so
        // reject it like `AutoImputer` instead of fitting an empty plan that
        // leaves every null in place (issue #302).
        require_f64_columns(&x, "SimpleImputer")?;
        let columns: Vec<_> = x.columns().iter().filter_map(f64_values).collect();
        let fills = map_columns(&columns, |ca, keys| self.column_fill(ca, keys))?;

        self.set_fills(fills)
    }
}

impl SimpleImputer {
    /// The name of a column, whether it has a missing cell, and its fill value.
    ///
    /// `NaN` counts as missing, matching the crate convention used by the
    /// scalers: statistic inputs exclude `NaN`, so an all-`NaN` column is
    /// rejected like an all-null one instead of producing a `NaN` fill
    /// statistic that silently keeps the column broken.
    fn column_fill(&self, ca: &Float64Chunked, keys: &mut Vec<i64>) -> Result<(String, bool, f64)> {
        let (count, fill, what) = match self.strategy {
            Strategy::Constant(v) => (ca.len(), Some(v), "constant"),
            Strategy::Mean => {
                let (sum, count) = sum_present(ca);
                (count, (count > 0).then(|| sum.mean(count as f64)), "mean")
            }
            Strategy::Median => {
                copy_sort_keys(ca, |v| !v.is_nan(), keys);
                (keys.len(), median_of_keys(keys), "median")
            }
            Strategy::MostFrequent => {
                copy_sort_keys(ca, |v| !v.is_nan(), keys);
                (keys.len(), mode_of_keys(keys), "mode")
            }
        };
        let fill = fill.ok_or_else(|| self.all_missing_error(ca.name(), what))?;
        Ok((ca.name().to_string(), count < ca.len(), fill))
    }

    /// The fill value of a column from its running statistics.
    fn partial_fill(&self, name: &str, stats: &ColumnStats) -> Result<f64> {
        let fill = match &stats.values {
            ValueStats::None => match self.strategy {
                Strategy::Constant(v) => v,
                _ => return Err(Self::median_needs_quantiles("finalize_fit")),
            },
            ValueStats::Mean { sum, count } => {
                if *count == 0 {
                    return Err(self.all_missing_error(name, "mean"));
                }
                sum.mean(*count as f64)
            }
            ValueStats::MostFrequent {
                counts,
                has_pos_zero,
            } => mode_of(counts, *has_pos_zero)
                .ok_or_else(|| self.all_missing_error(name, "mode"))?,
            #[cfg(feature = "quantiles")]
            ValueStats::Median {
                digest,
                neg_inf,
                pos_inf,
            } => {
                let finite = digest.count();
                let total = neg_inf + finite + pos_inf;
                if total == 0 {
                    return Err(self.all_missing_error(name, "median"));
                }
                // The 0-based ranks of the middle values of the sorted
                // non-missing values. A middle value that is infinite makes
                // the median non-finite, as in `fit`.
                let (lower, upper) = ((total - 1) / 2, total / 2);
                if lower < *neg_inf || upper >= neg_inf + finite {
                    return Ok(f64::INFINITY);
                }
                // The rank of the median among the finite values, as a
                // fraction of their count.
                let rank = (total - 1) as f64 / 2.0 - *neg_inf as f64;
                let q = ((rank + 0.5) / finite as f64).clamp(0.0, 1.0);
                digest
                    .quantile(q)?
                    .ok_or_else(|| self.all_missing_error(name, "median"))?
            }
        };
        Ok(fill)
    }

    fn median_needs_quantiles(who: &str) -> Error {
        Error::InvalidInput(format!(
            "SimpleImputer.{who}: Strategy::Median needs the `quantiles` cargo feature to \
             fit in batches, which estimates the median with a t-digest. Enable the feature, \
             or use `fit` on the whole frame."
        ))
    }
}

/// Batched fit: running statistics per column give the fill values of `fit`
/// on the concatenated batches, with the same checks.
///
/// * `Constant` needs no statistic.
/// * `Mean` keeps a compensated running sum and count per column, in
///   O(columns) memory. The sum adds the values in the order of the rows, as
///   `fit` does, so
///   batches fed in that order give the same fill bit for bit, and other
///   orders give it up to rounding.
/// * `MostFrequent` keeps one count per distinct value of every column, keyed
///   on the bits of the value, so its memory grows with the number of
///   distinct values, not with the number of rows. The fill is exact: ties,
///   `-0.0` and `+0.0` sharing a count, and a mode of only `-0.0` keeping its
///   sign all follow `fit`.
/// * `Median` needs the `quantiles` cargo feature, and without it
///   `partial_fit` returns [`Error::InvalidInput`]. It estimates the median
///   with a t-digest in bounded memory per column, so the fill is
///   **approximate**, where `fit` computes the exact median. It is exact
///   on small inputs, and otherwise typically within about one percent of
///   the rank. A `+Inf` or `-Inf` value is counted by rank, as
///   `fit` counts it, and the median is rejected when it falls on an
///   infinite value.
///
/// Missing cells (null or `NaN`) are excluded from every statistic, an
/// all-missing column is rejected, a column with no missing cell gets a fill
/// value too, and a `Mean` or `Median` fill that is not finite is rejected if
/// the column has a missing cell, all as `fit` does. The first batch with rows fixes the `Float64` columns. The
/// result can differ from `fit` in these ways:
///
/// * `Median` is approximate, as above.
/// * `partial_fit` rejects a batch whose `Float64` columns differ from the
///   first batch's, where `fit` has only one frame to look at.
///
/// ```rust
/// use featrs::prelude::*;
/// use polars::prelude::*;
///
/// let mut imp = SimpleImputer::mean();
/// imp.partial_fit(df!("x" => [Some(1.0), None])?)?;
/// imp.partial_fit(df!("x" => [Some(3.0), Some(5.0)])?)?;
/// imp.finalize_fit()?;
///
/// let out = imp.transform(df!("x" => [None::<f64>])?)?;
/// assert_eq!(out.column("x")?.f64()?.get(0), Some(3.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
impl FitPartial<DataFrame> for SimpleImputer {
    fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
        const WHO: &str = "SimpleImputer.partial_fit";
        #[cfg(not(feature = "quantiles"))]
        if self.strategy == Strategy::Median {
            return Err(Self::median_needs_quantiles("partial_fit"));
        }
        if x.height() == 0 {
            return Ok(());
        }
        let strategy = self.strategy;
        let state = match self.partial.as_mut() {
            Some(state) => {
                state.columns.check(&x, WHO)?;
                state
            }
            None => {
                let columns = BatchColumns::from_first_batch(&x, WHO)?;
                let stats = columns
                    .names()
                    .iter()
                    .map(|_| ColumnStats {
                        has_missing: false,
                        values: ValueStats::new(strategy),
                    })
                    .collect();
                self.partial.insert(PartialFit { columns, stats })
            }
        };
        // Select before updating: a rejected batch must leave the statistics
        // untouched.
        let selected = state
            .columns
            .names()
            .iter()
            .map(|name| {
                x.column(name)
                    .and_then(|column| column.as_materialized_series().f64())
                    .map_err(|e| {
                        Error::InvalidInput(format!("{WHO}: column '{name}' not found. {e}"))
                    })
            })
            .collect::<Result<Vec<_>>>()?;

        for (ca, stats) in selected.iter().zip(&mut state.stats) {
            for value in ca.iter() {
                match value {
                    // `NaN` counts as missing, like null.
                    None => stats.has_missing = true,
                    Some(v) if v.is_nan() => stats.has_missing = true,
                    Some(v) => stats.values.add(v),
                }
            }
        }
        self.fitted = false;
        self.fill_values = None;
        self.unfillable.clear();
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        self.fitted = false;
        self.fill_values = None;
        self.unfillable.clear();
        #[cfg(not(feature = "quantiles"))]
        if self.strategy == Strategy::Median {
            return Err(Self::median_needs_quantiles("finalize_fit"));
        }
        let state = self.partial.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "SimpleImputer.finalize_fit: no batch with rows was passed to partial_fit.".into(),
            )
        })?;
        let mut fills = Vec::new();
        for (name, stats) in state.columns.names().iter().zip(&state.stats) {
            let fill = self.partial_fill(name, stats)?;
            fills.push((name.clone(), stats.has_missing, fill));
        }
        self.set_fills(fills)
    }

    fn reset_partial_fit(&mut self) {
        self.fitted = false;
        self.fill_values = None;
        self.unfillable.clear();
        self.partial = None;
    }
}

impl Transform<DataFrame> for SimpleImputer {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let fill_values = fitted_state(
            self.fitted,
            self.fill_values.as_ref(),
            "SimpleImputer",
            "transform",
        )?;
        let float_column = |name: &str| {
            let s = x.column(name).map_err(|e| {
                Error::InvalidInput(format!(
                    "SimpleImputer.transform: column '{}' not found. \
                     The imputer was fitted on columns: {:?}. {}",
                    name,
                    fill_values
                        .keys()
                        .chain(&self.unfillable)
                        .collect::<Vec<_>>(),
                    e
                ))
            })?;
            s.f64().map_err(|e| {
                Error::InvalidInput(format!(
                    "SimpleImputer.transform: column '{}' has dtype {}; expected Float64. {}",
                    name,
                    s.dtype(),
                    e
                ))
            })
        };

        for name in &self.unfillable {
            let ca = float_column(name)?;
            if ca.iter().any(|v| v.is_none_or(f64::is_nan)) {
                return Err(Error::Computation(format!(
                    "SimpleImputer({}): column '{name}' has missing values, but its fitted \
                     fill value is not finite. Use Strategy::Constant instead.",
                    self.strategy.label(),
                )));
            }
        }

        let mut columns = Vec::with_capacity(fill_values.len());
        for name in fill_values.keys() {
            columns.push(float_column(name)?);
        }
        let filled = map_columns(&columns, |ca, _| {
            Ok(fill_missing(ca, fill_values[ca.name().as_str()]))
        })?;
        let mut out = x.clone();
        for (name, filled) in fill_values.keys().zip(filled) {
            out.replace(name.as_str(), filled.into_series().into())
                .map_err(|e| {
                    Error::Computation(format!(
                        "SimpleImputer.transform: failed to replace column '{}'. {}",
                        name, e
                    ))
                })?;
        }

        Ok(out)
    }
}

impl FeatureNamesOut for SimpleImputer {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let names = identity_names(self.fitted, "SimpleImputer", input_columns)?;
        if let Some(fill_values) = &self.fill_values {
            let required: Vec<String> = fill_values
                .keys()
                .chain(&self.unfillable)
                .cloned()
                .collect();
            ensure_required_present(input_columns, &required, "SimpleImputer")?;
        }
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    proptest::proptest! {
        #[test]
        fn prop_no_nulls_after_imputation(df in crate::property_test_support::any_dataframe(1usize..5, 1usize..30)) {
            let mut imputer = SimpleImputer::constant(0.0);
            imputer.fit(df.clone()).unwrap();
            let out = imputer.transform(df).unwrap();
            for col in out.columns() {
                proptest::prop_assert_eq!(col.null_count(), 0);
            }
        }

        /// The mean is the one of the non-missing values alone, and the median
        /// and the mode are the ones a stable sort of them gives, bit for bit. The few distinct values tie
        /// often, and long columns of them are counted instead of sorted.
        #[test]
        fn prop_statistics_match_a_full_sort(
            cells in proptest::collection::vec(tricky_cell(), 1..60),
            repeats in 1usize..12,
            split in 0usize..200,
        ) {
            let cells = cells.repeat(repeats);
            let ca = in_two_chunks(&cells, split);
            let mut sorted: Vec<f64> = cells.into_iter().flatten().filter(|v| !v.is_nan()).collect();
            sorted.sort_by(f64::total_cmp);
            let median = (!sorted.is_empty()).then(|| median_of_sorted(&sorted));
            let count = |v: f64| sorted.iter().filter(|&&w| w == v).count();
            let mode = sorted
                .iter()
                .rev()
                .max_by_key(|&&v| count(v))
                .map(|&v| sorted.iter().rfind(|&&w| w == v).copied().unwrap());

            let present: Vec<f64> = ca.iter().flatten().filter(|v| !v.is_nan()).collect();
            let (sum, count) = sum_present(&ca);
            proptest::prop_assert_eq!(count, present.len());
            if count > 0 {
                let mean = sum.mean(count as f64);
                proptest::prop_assert_eq!(mean.to_bits(), compensated_mean(&present).to_bits());
            }

            let mut keys = Vec::new();
            copy_sort_keys(&ca, |v| !v.is_nan(), &mut keys);
            let bits = |v: Option<f64>| v.map(f64::to_bits);
            proptest::prop_assert_eq!(bits(median_of_keys(&mut keys)), bits(median));
            proptest::prop_assert_eq!(bits(mode_of_keys(&mut keys)), bits(mode));
            proptest::prop_assert_eq!(bits(longest_run(&mut keys)), bits(mode));
        }

        /// A fill changes the null and `NaN` cells and nothing else.
        #[test]
        fn prop_fill_missing_matches_a_fill_by_row(
            cells in proptest::collection::vec(tricky_cell(), 1..200),
            split in 0usize..200,
        ) {
            let filled = fill_missing(&in_two_chunks(&cells, split), -0.0);
            let expected = cells.iter().map(|v| v.filter(|v| !v.is_nan()).unwrap_or(-0.0).to_bits());
            proptest::prop_assert_eq!(filled.chunks().len(), 1);
            proptest::prop_assert!(filled.iter().map(|v| v.unwrap().to_bits()).eq(expected));
        }
    }

    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::Strategy as _;

    /// A null, a `NaN`, or one of a few values that tie, order by sign only,
    /// or overflow when added.
    fn tricky_cell() -> impl proptest::strategy::Strategy<Value = Option<f64>> {
        proptest::sample::select(vec![
            None,
            Some(f64::NAN),
            Some(-0.0),
            Some(0.0),
            Some(1.0),
            Some(-1.0),
            Some(f64::MAX),
            Some(f64::MIN),
            Some(f64::INFINITY),
            Some(5e-324),
        ])
        .prop_flat_map(|cell| {
            let other = proptest::num::f64::NORMAL.prop_map(Some);
            proptest::prop_oneof![9 => proptest::strategy::Just(cell), 1 => other]
        })
    }

    /// `cells` as a column of two chunks, the first of up to `split` rows.
    fn in_two_chunks(cells: &[Option<f64>], split: usize) -> Float64Chunked {
        let (head, tail) = cells.split_at(split.min(cells.len()));
        let mut ca: Float64Chunked = head.iter().copied().collect();
        ca.append(&tail.iter().copied().collect()).unwrap();
        ca
    }

    /// A column with nothing missing shares its values, but not its chunks or
    /// its sorted flag: a scaler after the imputer rounds by chunk.
    #[test]
    fn transform_returns_a_complete_column_as_one_plain_chunk() {
        let mut x = Column::new("x".into(), [1.0f64, 2.0, 3.0]);
        let mut imp = SimpleImputer::mean();
        imp.fit(x.clone().into_frame()).unwrap();
        x.set_sorted_flag(IsSorted::Ascending);
        let one = x.clone().into_frame();
        let mut two = one.clone();
        two.vstack_mut(&one).unwrap();
        for df in [one.clone(), two] {
            let out = imp.transform(df).unwrap();
            let out = out.column("x").unwrap().as_materialized_series();
            assert_eq!(out.n_chunks(), 1);
            assert_eq!(out.is_sorted_flag(), IsSorted::Not);
        }
        let values = |df: &DataFrame| {
            let ca = df.column("x").unwrap().f64().unwrap();
            ca.cont_slice().unwrap().as_ptr()
        };
        assert_eq!(values(&imp.transform(one.clone()).unwrap()), values(&one));
    }

    /// Large enough for the rayon pool with `--features parallel`.
    #[test]
    fn fit_reports_the_first_all_missing_column() {
        let rows = 20_000;
        let columns = (0..8).map(|c| {
            let cell = if c % 3 == 2 { None } else { Some(c as f64) };
            Column::new(format!("c{c}").into(), vec![cell; rows])
        });
        let df = DataFrame::new(rows, columns.collect()).unwrap();
        for mut imp in [SimpleImputer::median(), SimpleImputer::mean()] {
            let error = imp.fit(df.clone()).unwrap_err().to_string();
            assert!(error.contains("column 'c2'"), "{error}");
        }
    }

    #[test]
    fn simple_imputer_reports_its_fitted_fill_values() {
        let mut imp = SimpleImputer::mean();
        assert!(imp.statistics().is_none());
        imp.fit(make_test_df()).unwrap();
        assert_eq!(imp.statistics().unwrap(), vec![("x", 2.0), ("y", 15.0)]);
    }

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let b = Column::from(Series::new("y".into(), &[Some(10.0f64), Some(20.0), None]));
        DataFrame::new(3, vec![a, b]).unwrap()
    }

    #[test]
    fn test_imputer_mean() {
        let mut imp = SimpleImputer::mean();
        let df = make_test_df();

        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();

        let x_vals: Vec<f64> = result
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(x_vals[1], 2.0, epsilon = 1e-6);

        let y_vals: Vec<f64> = result
            .column("y")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(y_vals[2], 15.0, epsilon = 1e-6);
    }

    /// Regression test for issue #202: a column with no missing values at fit
    /// time must still get a fill value, so a null that appears in it later is
    /// imputed instead of passing through.
    #[test]
    fn test_imputer_fills_null_in_column_complete_at_fit() {
        let mut imp = SimpleImputer::mean();
        let col = Column::from(Series::new(
            "x".into(),
            &[Some(1.0f64), Some(2.0), Some(3.0)],
        ));
        imp.fit(DataFrame::new(3, vec![col]).unwrap()).unwrap();

        let later = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let result = imp
            .transform(DataFrame::new(3, vec![later]).unwrap())
            .unwrap();

        let vals: Vec<f64> = result["x"].f64().unwrap().iter().flatten().collect();
        assert_relative_eq!(vals[1], 2.0, epsilon = 1e-6);
    }

    /// A column that was complete at fit time and holds a non-finite value
    /// has no finite fill statistic. That must not fail `fit`: the column
    /// needs no fill unless a missing value appears in it later.
    #[test]
    fn test_imputer_complete_column_with_infinite_value_defers_the_error() {
        let a = Column::from(Series::new("a".into(), &[Some(1.0f64), None, Some(3.0)]));
        let b = Column::from(Series::new(
            "b".into(),
            &[Some(1.0f64), Some(f64::INFINITY), Some(3.0)],
        ));
        let mut imp = SimpleImputer::mean();
        imp.fit(DataFrame::new(3, vec![a, b]).unwrap()).unwrap();

        // Without a missing value in `b`, the column is left as it is.
        let a = Column::from(Series::new("a".into(), &[Some(1.0f64), None, Some(3.0)]));
        let b = Column::from(Series::new(
            "b".into(),
            &[Some(1.0f64), Some(f64::INFINITY), Some(3.0)],
        ));
        let result = imp
            .transform(DataFrame::new(3, vec![a, b]).unwrap())
            .unwrap();
        let a_vals: Vec<f64> = result["a"].f64().unwrap().iter().flatten().collect();
        assert_relative_eq!(a_vals[1], 2.0, epsilon = 1e-6);
        assert!(result["b"].f64().unwrap().get(1).unwrap().is_infinite());

        // A missing value in `b` cannot be filled with a finite mean.
        let a = Column::from(Series::new(
            "a".into(),
            &[Some(1.0f64), Some(2.0), Some(3.0)],
        ));
        let b = Column::from(Series::new("b".into(), &[Some(1.0f64), None, Some(3.0)]));
        let err = imp
            .transform(DataFrame::new(3, vec![a, b]).unwrap())
            .unwrap_err();
        assert!(err.to_string().contains("SimpleImputer(Mean)"), "got {err}");
        assert!(err.to_string().contains("'b'"), "got {err}");
    }

    /// `transform` needs an unfillable column, so the schema must too (#465).
    #[test]
    fn test_imputer_unfillable_column_is_required_by_schema_and_transform() {
        let mut imp = SimpleImputer::mean();
        imp.fit(df!("a" => [Some(1.0), None], "b" => [1.0, f64::INFINITY]).unwrap())
            .unwrap();
        let only_a = df!("a" => [1.0]).unwrap();
        let error = imp.transform(only_a).unwrap_err().to_string();
        assert!(error.contains("'b' not found"), "{error}");
        assert!(error.contains(r#"["a", "b"]"#), "{error}");
        assert!(imp.feature_names_out(&["a".into()]).is_err());
        let both = ["a".to_string(), "b".to_string()];
        assert_eq!(imp.feature_names_out(&both).unwrap(), both);
    }

    #[test]
    fn test_imputer_constant() {
        let mut imp = SimpleImputer::constant(0.0);
        let df = make_test_df();

        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();

        let x_vals: Vec<f64> = result
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(x_vals[1], 0.0, epsilon = 1e-6);
    }

    /// Regression: the Median path sorted with `partial_cmp().unwrap()`, which
    /// panicked when a NaN was present. `total_cmp` sorts NaN deterministically.
    #[test]
    fn test_imputer_median_with_nan_does_not_panic() {
        // Column `x` has a NaN among the non-null values; the median sort must
        // not panic.
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(1.0f64), Some(f64::NAN), None, Some(3.0)],
        ));
        let df = DataFrame::new(4, vec![x]).unwrap();
        let mut imp = SimpleImputer::median();
        imp.fit(df.clone()).unwrap();
        let _ = imp.transform(df).unwrap();
    }

    #[test]
    fn test_imputer_median_value() {
        // Non-null values [1.0, 3.0] → median = 2.0; the null at index 2 is
        // imputed with 2.0.
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), Some(3.0), None]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut imp = SimpleImputer::median();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();

        let vals: Vec<f64> = result
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[2], 2.0, epsilon = 1e-6);
    }

    #[test]
    fn test_imputer_most_frequent_value() {
        // Non-null values [1.0, 2.0, 2.0] → mode = 2.0; the null is imputed
        // with 2.0.
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(1.0f64), Some(2.0), Some(2.0), None],
        ));
        let df = DataFrame::new(4, vec![x]).unwrap();
        let mut imp = SimpleImputer::most_frequent();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();

        let vals: Vec<f64> = result
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[3], 2.0, epsilon = 1e-6);
    }

    #[test]
    fn test_imputer_most_frequent_negative_ties() {
        let negative = Column::from(Series::new(
            "negative".into(),
            &[Some(-1.0), Some(-5.0), Some(-1.0), Some(-5.0), None],
        ));
        let mixed = Column::from(Series::new(
            "mixed".into(),
            &[Some(2.0), Some(-1.0), Some(2.0), Some(-1.0), None],
        ));
        let df = DataFrame::new(5, vec![negative, mixed]).unwrap();
        let mut imputer = SimpleImputer::most_frequent();
        imputer.fit(df.clone()).unwrap();

        let filled = imputer.transform(df).unwrap();
        let fills =
            ["negative", "mixed"].map(|name| filled.column(name).unwrap().f64().unwrap().get(4));
        assert_eq!(fills, [Some(-5.0), Some(-1.0)]);
    }

    #[test]
    fn test_imputer_most_frequent_ties() {
        // Tied frequencies: 1.0 appears 2×, 2.0 appears 2×, two nulls.
        // On ties, the smallest value (1.0) must be chosen deterministically.
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(1.0f64), Some(1.0), Some(2.0), Some(2.0), None, None],
        ));
        let df = DataFrame::new(6, vec![x]).unwrap();
        let mut imp = SimpleImputer::most_frequent();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df.clone()).unwrap();
        let vals: Vec<f64> = result
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals[4], 1.0);
        assert_eq!(vals[5], 1.0);
        // Run twice to confirm reproducibility
        let result2 = imp.transform(df).unwrap();
        let vals2: Vec<f64> = result2
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals, vals2);
    }

    #[test]
    fn test_imputer_most_frequent_signed_zero() {
        // -0.0 and +0.0 are numerically equal and must share one frequency
        // count (issue #438). Zero appears 4x and 1.0 appears 3x, so the
        // null fills with zero, not 1.0.
        let x = Column::from(Series::new(
            "x".into(),
            &[
                Some(-0.0f64),
                Some(-0.0),
                Some(0.0),
                Some(0.0),
                Some(1.0),
                Some(1.0),
                Some(1.0),
                None,
            ],
        ));
        let df = DataFrame::new(8, vec![x]).unwrap();
        let mut imp = SimpleImputer::most_frequent();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();
        let vals: Vec<f64> = result
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals[7], 0.0);
        assert!(vals[7].is_sign_positive(), "got {:e}", vals[7]);
    }

    #[test]
    fn test_imputer_most_frequent_signed_zero_tie() {
        // Merged zero (2x, once signed each way) ties 1.0 (2x); the tie
        // must resolve deterministically to the smallest value, zero.
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(-0.0f64), Some(0.0), Some(1.0), Some(1.0), None],
        ));
        let df = DataFrame::new(5, vec![x]).unwrap();
        let mut imp = SimpleImputer::most_frequent();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();
        let vals: Vec<f64> = result
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals[4], 0.0);
    }

    #[test]
    fn test_imputer_most_frequent_all_negative_zero() {
        // When every observed zero is -0.0, the fill must stay -0.0:
        // the count merges the signs, but the fill keeps the observed
        // sign so sign-sensitive consumers see the same result as before.
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(-0.0f64), Some(-0.0), Some(-0.0), None],
        ));
        let df = DataFrame::new(4, vec![x]).unwrap();
        let mut imp = SimpleImputer::most_frequent();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();
        let vals: Vec<f64> = result
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals[3], 0.0);
        assert!(vals[3].is_sign_negative(), "got {:e}", vals[3]);
    }

    #[test]
    fn test_imputer_all_null_column_error() {
        let x = Column::from(Series::new("x".into(), &[None::<f64>, None, None]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut imp = SimpleImputer::mean();
        let fit_result = imp.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-null or all-NaN column with Mean must error"
        );
    }

    #[test]
    fn test_imputer_no_float64_columns_error() {
        // Issue #302: a frame with no Float64 column used to fit as a no-op
        // and leave its nulls in place. It is rejected like in AutoImputer.
        let n = Column::from(Series::new("n".into(), &[Some(1_i64), None]));
        let df = DataFrame::new(2, vec![n]).unwrap();
        let mut imp = SimpleImputer::mean();
        let err = imp.fit(df.clone()).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "a frame with no Float64 column must be InvalidInput, got {err}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("SimpleImputer") && msg.contains("no Float64 columns"),
            "error should name SimpleImputer and the missing Float64 input, got {msg}"
        );
        assert!(
            matches!(imp.transform(df), Err(Error::NotFitted(_))),
            "a rejected fit must leave the imputer unfitted"
        );
    }

    #[test]
    fn test_imputer_not_fitted() {
        let imp = SimpleImputer::mean();
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), None]));
        let df = DataFrame::new(2, vec![x]).unwrap();
        assert!(imp.transform(df).is_err());
    }

    #[test]
    fn test_imputer_mean_nan_counts_as_missing() {
        // NaN counts as missing (see #194): the mean statistic comes from the
        // non-NaN values only, and both the NaN and the null cells are filled.
        // [1.0, NaN, null, 3.0] -> mean 2.0 -> [1.0, 2.0, 2.0, 3.0].
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(1.0f64), Some(f64::NAN), None, Some(3.0)],
        ));
        let df = DataFrame::new(4, vec![x]).unwrap();

        let mut imp = SimpleImputer::mean();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();
        let got: Vec<Option<f64>> = result.column("x").unwrap().f64().unwrap().iter().collect();
        assert!(
            got.iter().all(|v| v.is_some_and(|x| x.is_finite())),
            "expected no missing cells left, got {got:?}"
        );
        assert_relative_eq!(got[0].unwrap(), 1.0);
        assert_relative_eq!(got[1].unwrap(), 2.0, epsilon = 1e-9);
        assert_relative_eq!(got[2].unwrap(), 2.0, epsilon = 1e-9);
        assert_relative_eq!(got[3].unwrap(), 3.0);
    }

    #[test]
    fn test_imputer_mean_cancellation_order_independent() {
        // Regression for #498: the three values sum to one, but in row order
        // `1e16 + 1.0` rounds back to `1e16`, so a plain sum yields 0.0 for
        // the second order. The compensated mean must stay close to one
        // third in either order and leave the observed values untouched.
        for vals in [[1e16_f64, -1e16, 1.0], [1e16, 1.0, -1e16]] {
            let x = Column::from(Series::new(
                "x".into(),
                &[Some(vals[0]), Some(vals[1]), Some(vals[2]), None],
            ));
            let df = DataFrame::new(4, vec![x]).unwrap();
            let mut imp = SimpleImputer::mean();
            imp.fit(df.clone()).unwrap();
            let result = imp.transform(df).unwrap();
            let got: Vec<Option<f64>> = result.column("x").unwrap().f64().unwrap().iter().collect();
            assert_relative_eq!(got[3].unwrap(), 1.0 / 3.0, epsilon = 1e-15);
            assert_eq!(&got[..3], &[Some(vals[0]), Some(vals[1]), Some(vals[2])]);
        }
    }

    #[test]
    fn test_imputer_mean_compensated_total_overflow_fits() {
        // `M + 3t` overflows before division even though the mean is
        // finite: the compensated sum is `M` and the correction is `3t`,
        // so `sum + correction` is `inf` and fit would reject the column.
        // The components must be divided by the count before combining.
        let m = f64::MAX;
        let t = 2.0_f64.powi(969);
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(m), Some(-m), Some(m), Some(t), Some(t), Some(t), None],
        ));
        let df = DataFrame::new(7, vec![x]).unwrap();
        let mut imp = SimpleImputer::mean();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();
        let got: Vec<Option<f64>> = result.column("x").unwrap().f64().unwrap().iter().collect();
        let fill = got[6].unwrap();
        assert!(fill.is_finite(), "expected finite fill, got {fill}");
        // True mean is (M + 3t) / 6; dividing the components first gives
        // M / 6 + t / 2, within a few ulps of it.
        assert_relative_eq!(fill, m / 6.0 + t / 2.0, max_relative = 1e-12);
        assert_eq!(
            &got[..6],
            &[Some(m), Some(-m), Some(m), Some(t), Some(t), Some(t)]
        );
    }

    #[test]
    fn test_imputer_mean_of_negative_zero_keeps_its_sign() {
        let x = Column::from(Series::new("x".into(), &[Some(-0.0_f64), Some(-0.0), None]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut imp = SimpleImputer::mean();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();
        let fill = result.column("x").unwrap().f64().unwrap().get(2).unwrap();
        assert_eq!(fill.to_bits(), (-0.0_f64).to_bits(), "got {fill:?}");
    }

    #[test]
    fn test_imputer_most_frequent_nan_counts_as_missing() {
        // Mode ignores NaN: [NaN, NaN, 2.0, null] -> mode 2.0 -> [2.0; 4],
        // not the former [NaN, NaN, 2.0, NaN].
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(f64::NAN), Some(f64::NAN), Some(2.0f64), None],
        ));
        let df = DataFrame::new(4, vec![x]).unwrap();

        let mut imp = SimpleImputer::most_frequent();
        imp.fit(df.clone()).unwrap();
        let result = imp.transform(df).unwrap();
        let got: Vec<Option<f64>> = result.column("x").unwrap().f64().unwrap().iter().collect();
        for v in &got {
            assert_relative_eq!(v.unwrap(), 2.0);
        }
    }

    #[test]
    fn test_imputer_all_nan_column_error() {
        // An all-NaN column is rejected like an all-null one instead of
        // silently passing every cell through unchanged.
        let x = Column::from(Series::new("x".into(), &[Some(f64::NAN), Some(f64::NAN)]));
        let df = DataFrame::new(2, vec![x]).unwrap();
        let mut imp = SimpleImputer::mean();
        let err = imp.fit(df).unwrap_err();
        assert!(matches!(err, Error::Computation(_)), "got {err}");
        assert!(err.to_string().contains("non-missing"), "got {err}");
    }

    /// Regression for #287: a Mean or even-length Median of finite values
    /// near the top of the f64 range can overflow to +inf. Fit must reject
    /// that non-finite statistic instead of writing inf into every null cell.
    /// A column whose mean and median are infinite: finite values can no
    /// longer overflow either statistic (#652).
    fn overflowing_frame() -> DataFrame {
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(f64::INFINITY), Some(f64::INFINITY), None],
        ));
        DataFrame::new(3, vec![x]).unwrap()
    }

    /// #652: finite values whose sum overflows still have a representable
    /// mean and median, which fill the missing cell.
    #[test]
    fn test_imputer_large_finite_values_fit() {
        for (values, want) in [
            ([Some(1e308_f64), Some(1.5e308), None], 1.25e308),
            ([Some(1.7e308_f64), Some(1.7e308), None], 1.7e308),
        ] {
            let df = df!("x" => values).unwrap();
            for mut imp in [SimpleImputer::mean(), SimpleImputer::median()] {
                imp.fit(df.clone()).unwrap();
                let out = imp.transform(df.clone()).unwrap();
                assert_eq!(out.column("x").unwrap().f64().unwrap().get(2), Some(want));
            }
        }
    }

    #[test]
    fn test_strategy_label() {
        assert_eq!(Strategy::Mean.label(), "Mean");
        assert_eq!(Strategy::Median.label(), "Median");
        assert_eq!(Strategy::MostFrequent.label(), "MostFrequent");
        assert_eq!(Strategy::Constant(0.0).label(), "Constant");
    }

    #[test]
    fn test_imputer_overflow_error() {
        for mut imp in [SimpleImputer::mean(), SimpleImputer::median()] {
            let label = imp.strategy.label();
            let stat = label.to_ascii_lowercase();
            let expected_name = format!("SimpleImputer({label})");
            let err = imp.fit(overflowing_frame()).unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput(_)),
                "{label} overflow must be InvalidInput, got {err}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("overflow"),
                "error should mention overflow, got {msg}"
            );
            assert!(
                msg.contains(&expected_name),
                "error should name {expected_name}, got {msg}"
            );
            assert!(
                msg.contains(&stat),
                "error should mention {stat}, got {msg}"
            );
        }
    }
}
