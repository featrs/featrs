//! Leave-one-out supervised target encoding.
//!
//! [`LeaveOneOutEncoder`] is a variant of [`TargetEncoder`](
//! crate::preprocessing::encoder_target::TargetEncoder) that replaces
//! categorical string values with a supervised target's mean, but for each
//! *training* row the statistics are computed from all **other** rows that
//! share its category (`leave-one-out` cross-fitting). Excluding the row's own
//! target value prevents target leakage into the training features, which
//! dramatically reduces overfitting compared to plain target encoding.

use crate::streaming::string_columns::{StringColumns, target_values};
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_required_present, identity_names};
use crate::traits::streaming::FitPartial;
use crate::traits::{Error, FitSupervised, Result, Transform};
use polars::prelude::*;
use std::collections::HashMap;

/// Encode categorical string values with a leave-one-out smoothed target mean.
///
/// For every String column of the feature data, each row's category is
/// replaced by the mean of the target over the **other** training rows that
/// belong to that category. For a row whose OWN target is usable (non-null
/// and finite), that value is excluded from the statistic:
///
/// ```text
/// loo = (category_sum - y_i) / (category_n - 1)
/// ```
///
/// optionally smoothed toward a prior, the mean of the usable targets of every
/// **other** training row:
///
/// ```text
/// prior_i = (global_sum - y_i) / (global_n - 1)
/// loo = ((category_sum - y_i) + alpha * prior_i) / ((category_n - 1) + alpha)
/// ```
///
/// A row whose own target is null or non-finite never contributed to
/// `category_sum`/`category_n` in the first place (such rows are skipped when
/// the category statistics are accumulated), so there is no own value to
/// subtract and the denominator is not decremented. Its leave-one-out set is
/// exactly the `category_n` **other** usable rows, its prior is the full
/// `global_mean`, and the smoothed encoding is:
///
/// ```text
/// loo = (category_sum + alpha * global_mean) / (category_n + alpha)
/// ```
///
/// Both cases compute the means of the other rows the same way, so a training
/// row's encoding is identical whether its own target is usable, null or NaN.
///
/// In every formula `category_sum` and `category_n` count only *usable*
/// target rows (non-null and finite) within the row's category.
///
/// Because the row's own target is excluded from both its category statistic
/// and its prior, a training row's encoding does not depend on its own target
/// at all, so LOO encoding does **not** leak the target into the training
/// features (unlike
/// [`TargetEncoder`](crate::preprocessing::encoder_target::TargetEncoder)).
///
/// # Behaviour
///
/// - [`fit`](FitSupervised::fit) is supervised: it takes the feature data and
///   a single-column `Float64` target. Every `String` column is encoded in
///   place as `Float64` (even a column with no usable target rows — its
///   non-null values become their prior); non-string columns pass through
///   unchanged at their original position/dtype.
/// - [`transform`](Transform::transform) accepts only the **exact training
///   frame** (the frame passed to [`fit`](FitSupervised::fit), or that frame
///   with its columns reordered — matched by column name, value-for-value
///   including nulls, with rows in the original order). It returns the per-row
///   leave-one-out encodings. Any
///   **other** frame — a row subset, new rows, or a different column set —
///   returns [`Error::InvalidInput`] instead of silently falling back to
///   full-sample means, which would leak each row's own target into the
///   training features. For genuinely new data, call
///   [`transform_unseen`](LeaveOneOutEncoder::transform_unseen), which applies
///   the full-sample per-category means explicitly.
/// - A category with exactly one usable training row is a *singleton*: leaving
///   its single row out leaves `0 / 0`. In the training (leave-one-out) path
///   that row is therefore encoded as its prior, the mean of the other usable
///   targets. If the row holds the **only** usable target in the frame, every
///   prior would be its own label, so its training encoding is null; in the
///   unseen-data path ([`transform_unseen`](LeaveOneOutEncoder::transform_unseen))
///   it is encoded with the smoothed full-sample mean (see `alpha`).
/// - [`transform_unseen`](LeaveOneOutEncoder::transform_unseen) smooths toward
///   the full-sample global target mean, and categories seen there but not
///   during fit are encoded as that mean.
/// - Null category values are preserved as null. Rows whose target value is
///   null or non-finite are excluded from the category statistics and from the
///   global mean; such a row is encoded from the remaining usable rows of its
///   category (equivalent to the full-sample mean if no others contribute).
/// - `alpha` must be finite and non-negative; `fit` returns
///   [`Error::InvalidInput`] otherwise.
/// - All statistics are accumulated with exact Shewchuk floating-point
///   expansions in power-of-two scaled units, so very large target values
///   (e.g. `f64::MAX`) cannot overflow a raw sum and small residuals survive
///   arbitrary levels of cancellation regardless of row order. This includes mixed-sign extremes such as `[f64::MAX, -f64::MAX]`
///   (whose mean is `0.0`), which are accepted instead of being rejected as
///   non-finite. The scale depends only on the row count, so a row's own value
///   — including a null or non-finite one — never changes the units used to
///   encode it.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::encoder_loo::LeaveOneOutEncoder;
/// use featrs::traits::{FitSupervised, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let cat = Column::from(Series::new("cat".into(), &["a", "a"]));
/// let x = DataFrame::new(2, vec![cat])?;
/// let target = Column::from(Series::new("y".into(), &[0.0_f64, 10.0]));
/// let y = DataFrame::new(2, vec![target])?;
///
/// let mut enc = LeaveOneOutEncoder::new();
/// enc.fit(x.clone(), y)?;
/// // Each training row is encoded with the *other* row's target (leave-one-out).
/// let enc_train = enc.transform(x)?;
/// let vals: Vec<f64> = enc_train.column("cat")?.f64()?.iter().flatten().collect();
/// assert_eq!(vals, vec![10.0, 0.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct LeaveOneOutEncoder {
    fitted: bool,
    /// Smoothing strength. `0.0` disables smoothing (default).
    alpha: f64,
    /// Names of the fitted String columns, in fit order.
    column_names: Option<Vec<String>>,
    /// Full-sample per-category means, one entry per fitted column, used at
    /// transform time for data that is not the training frame.
    encodings: Option<Vec<HashMap<String, f64>>>,
    /// Global target mean over all usable (finite) rows.
    global_mean: Option<f64>,
    /// The feature frame passed to `fit`, used to detect when `transform` is
    /// applied to the training data (so the per-row LOO encodings are used).
    /// Matched by column name in any order with rows in the original order, so a
    /// column reorder of the training frame is still detected as training data.
    training_source: Option<DataFrame>,
    /// The training frame with fitted columns replaced by their per-row
    /// leave-one-out `Float64` encodings.
    training_loo: Option<DataFrame>,
    /// Running statistics of a batched fit ([`FitPartial`]).
    partial: Option<PartialFit>,
}

/// The running target statistics of a batched fit: a running mean and count
/// of the usable targets, `(mean, n)`, as `fit` accumulates them.
struct PartialFit {
    columns: StringColumns,
    /// The usable targets of every row.
    global: (f64, u64),
    /// One map per tracked column, in the same order: the usable targets of
    /// each category.
    stats: Vec<HashMap<String, (f64, u64)>>,
}

impl PartialFit {
    fn new(columns: StringColumns) -> Self {
        let stats = columns.names().iter().map(|_| HashMap::new()).collect();
        Self {
            columns,
            global: (0.0, 0),
            stats,
        }
    }
}

/// Add a usable target to a running `(mean, n)`.
fn push_running_mean((mean, n): &mut (f64, u64), value: f64) {
    *n += 1;
    *mean += scaled_difference(value, *mean, *n as f64);
}

impl LeaveOneOutEncoder {
    /// Create a new `LeaveOneOutEncoder` with smoothing `alpha = 0.0`.
    ///
    /// The encoder must be fitted with [`fit`](FitSupervised::fit), which
    /// takes both the feature data and a single-column `Float64` target.
    pub fn new() -> Self {
        Self {
            fitted: false,
            alpha: 0.0,
            column_names: None,
            encodings: None,
            global_mean: None,
            training_source: None,
            training_loo: None,
            partial: None,
        }
    }

    /// Set the smoothing strength (default: `0.0`).
    ///
    /// `alpha` must be finite and non-negative. Larger values pull every
    /// encoding closer to the prior (see the type docs); `0.0` disables smoothing
    /// (pure per-category leave-one-out means). Invalid values are rejected at
    /// [`fit`](FitSupervised::fit) time with [`Error::InvalidInput`].
    ///
    /// Calling this after `fit` clears the fitted state, so the encoder must
    /// be refit before `transform`. A batched fit in progress keeps its
    /// batches, and the next `finalize_fit` uses the new setting.
    pub fn alpha(mut self, a: f64) -> Self {
        self.alpha = a;
        self.clear_fitted();
        self
    }

    /// Drop the fitted parameters but keep a batched fit in progress. Its
    /// running statistics do not depend on `alpha`.
    fn clear_fitted(&mut self) {
        self.fitted = false;
        self.column_names = None;
        self.encodings = None;
        self.global_mean = None;
        self.training_source = None;
        self.training_loo = None;
    }

    fn check_alpha(&self) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(Error::InvalidInput(format!(
                "LeaveOneOutEncoder: invalid smoothing alpha {}. \
                 Alpha must be finite and >= 0.",
                self.alpha
            )));
        }
        Ok(())
    }

    /// The finite global target mean, or the error `fit` and `finalize_fit`
    /// return for a target with no usable value or a non-finite mean. `who`
    /// names the caller in error messages.
    fn checked_global_mean(who: &str, mean: f64, n: u64) -> Result<f64> {
        if n == 0 {
            return Err(Error::InvalidInput(format!(
                "{who}: target column contains no non-null, non-NaN values. \
                 Provide a target with at least one usable value."
            )));
        }
        if !mean.is_finite() {
            return Err(Error::InvalidInput(format!(
                "{who}: target values accumulate to a non-finite global mean. \
                 Scale the target values before fitting."
            )));
        }
        Ok(mean)
    }

    /// The full-sample encoding of every category of one column, smoothed
    /// toward the global mean. `who` names the caller in error messages.
    fn category_mapping(
        &self,
        who: &str,
        name: &str,
        stats: &HashMap<String, (f64, u64)>,
        global_mean: f64,
    ) -> Result<HashMap<String, f64>> {
        stats
            .iter()
            .map(|(c, (mean, n))| {
                // encoded = (n * mean + alpha * global_mean) / (n + alpha),
                // expressed as a convex combination so it cannot overflow
                // for finite inputs.
                let w = *n as f64 / (*n as f64 + self.alpha);
                let encoded = w * mean + (1.0 - w) * global_mean;
                if encoded.is_finite() {
                    Ok((c.clone(), encoded))
                } else {
                    Err(Error::InvalidInput(format!(
                        "{who}: column '{name}' would encode to a \
                         non-finite value for category '{c}' (n = {n}). Target values \
                         or alpha are too large; scale the target or reduce alpha."
                    )))
                }
            })
            .collect()
    }

    /// Encode data with the full-sample per-category target means, opting in
    /// explicitly to encoding rows that were not present during fit.
    ///
    /// [`transform`](Transform::transform) rejects any frame that is not the
    /// exact training frame with [`Error::InvalidInput`], because leave-one-out
    /// is only defined for the rows seen during fit and silently returning
    /// full-sample means would leak each row's own target into the training
    /// features. `transform_unseen` is the explicit escape hatch for genuinely
    /// new (unseen) data: every category is replaced by its full-sample mean
    /// (including the row's own category contribution), categories not seen
    /// during fit are replaced by the global target mean, and null category
    /// values are preserved as null.
    ///
    /// The encoder must be fitted first; otherwise [`Error::NotFitted`] is
    /// returned.
    ///
    /// # Example
    ///
    /// ```rust
    /// use featrs::preprocessing::encoder_loo::LeaveOneOutEncoder;
    /// use featrs::traits::FitSupervised;
    /// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
    ///
    /// let cat = Column::from(Series::new("cat".into(), &["a", "a"]));
    /// let x = DataFrame::new(2, vec![cat])?;
    /// let target = Column::from(Series::new("y".into(), &[0.0_f64, 10.0]));
    /// let y = DataFrame::new(2, vec![target])?;
    ///
    /// let mut enc = LeaveOneOutEncoder::new();
    /// enc.fit(x, y)?;
    /// let new = DataFrame::new(2, vec![Column::from(Series::new(
    ///     "cat".into(),
    ///     &["a", "zzz"],
    /// ))])?;
    /// // Known and unseen categories both resolve to the full-sample mean (5.0).
    /// let vals: Vec<f64> = enc
    ///     .transform_unseen(new)?
    ///     .column("cat")?
    ///     .f64()?
    ///     .iter()
    ///     .flatten()
    ///     .collect();
    /// assert_eq!(vals, vec![5.0, 5.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn transform_unseen(&self, x: DataFrame) -> Result<DataFrame> {
        let (names, encodings, global_mean) =
            match (&self.column_names, &self.encodings, self.global_mean) {
                (Some(n), Some(e), Some(g)) => (n, e, g),
                _ => {
                    return Err(Error::NotFitted(
                        "LeaveOneOutEncoder has not been fitted. \
                         Call .fit(x, y) before .transform_unseen()."
                            .into(),
                    ));
                }
            };

        // Full-sample per-category means: leave-one-out is impossible for rows
        // that were not present during fit. Include each row's own category
        // contribution (this is the explicit opt-in path for new data).
        let mut out = x;
        for (name, mapping) in names.iter().zip(encodings.iter()) {
            let s = out.column(name.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "LeaveOneOutEncoder.transform_unseen: column '{name}' not found. \
                     The encoder was fitted on columns: {:?}. {}",
                    names.iter().collect::<Vec<_>>(),
                    e
                ))
            })?;
            let ca = s.as_materialized_series().str().map_err(|e| {
                Error::InvalidInput(format!(
                    "LeaveOneOutEncoder.transform_unseen: column '{name}' has dtype {}; \
                     expected String. {}",
                    s.dtype(),
                    e
                ))
            })?;

            let encoded: ChunkedArray<Float64Type> = ca
                .iter()
                .map(|opt| opt.map(|v| mapping.get(v).copied().unwrap_or(global_mean)))
                .collect();
            let mut series = encoded.into_series();
            series.rename(name.as_str().into());
            out.replace(name.as_str(), Column::from(series))
                .map_err(|e| {
                    Error::Computation(format!(
                        "LeaveOneOutEncoder.transform_unseen: failed to replace column \
                     '{name}'. {}",
                        e
                    ))
                })?;
        }

        Ok(out)
    }
}

impl Default for LeaveOneOutEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute `(a - b) / n` for finite `a` and `b` without overflowing.
fn scaled_difference(a: f64, b: f64, n: f64) -> f64 {
    let direct = (a - b) / n;
    if direct.is_finite() {
        direct
    } else {
        a / n - b / n
    }
}

/// Exact adaptive floating-point expansion accumulator (Shewchuk / Python `math.fsum`).
/// Maintains non-overlapping error-free `TwoSum` partials so small residuals survive
/// arbitrary levels of cancellation (e.g. `[1e300, 1e100, 1.0, -1e100, -1e300]`)
/// independently of input order.
#[derive(Clone, Default)]
struct ExactSum {
    partials: Vec<f64>,
}

impl ExactSum {
    fn add(&mut self, mut x: f64) {
        let mut i = 0;
        for j in 0..self.partials.len() {
            let mut y = self.partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                self.partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        self.partials.truncate(i);
        if x != 0.0 {
            self.partials.push(x);
        }
    }

    fn merge(&mut self, other: &ExactSum) {
        for &p in &other.partials {
            self.add(p);
        }
    }

    /// Combine both expansions before dividing, including when the quotient
    /// would underflow in scaled units. Keep very large numerators scaled so
    /// that restoring their original units cannot overflow before division.
    fn mean(&self, tiny: &Self, scale: f64, n: u64) -> f64 {
        let large = self
            .partials
            .last()
            .is_some_and(|x| x.abs() > (f64::MAX / 2.0) / scale);
        if tiny.partials.is_empty() {
            let sum = self.total();
            let mean = if large {
                (sum / n as f64) * scale
            } else {
                (sum * scale) / n as f64
            };
            return mean.clamp(-f64::MAX, f64::MAX);
        }
        let mut combined = if large { self.clone() } else { tiny.clone() };
        if large {
            for &part in &tiny.partials {
                combined.add(part / scale);
            }
        } else {
            for &part in &self.partials {
                combined.add(part * scale);
            }
        }
        let mean = combined.total() / n as f64;
        let mean = if large { mean * scale } else { mean };
        mean.clamp(-f64::MAX, f64::MAX)
    }

    fn total(&self) -> f64 {
        let mut n = self.partials.len();
        let mut hi = 0.0_f64;
        if n > 0 {
            n -= 1;
            hi = self.partials[n];
            while n > 0 {
                n -= 1;
                let x = hi;
                let y = self.partials[n];
                hi = x + y;
                let lo = y - (hi - x);
                if lo != 0.0 {
                    if n > 0 {
                        let next = self.partials[n - 1];
                        if (lo < 0.0 && next < 0.0) || (lo > 0.0 && next > 0.0) {
                            let y2 = lo * 2.0;
                            let x2 = hi + y2;
                            if y2 == x2 - hi {
                                hi = x2;
                            }
                        }
                    }
                    break;
                }
            }
        }
        hi
    }
}

/// Mean of usable (non-null, finite) values using an exact Shewchuk expansion
/// with power-of-two scaling. This preserves small residuals across arbitrary
/// levels of cancellation and does not depend on row order.
fn compensated_mean(values: &[Option<f64>]) -> (f64, u64) {
    let scale = 2.0 * values.len().max(1).next_power_of_two() as f64;
    let mut sum = ExactSum::default();
    let mut tiny_sum = ExactSum::default();
    let mut n = 0u64;
    for v in values.iter().flatten().filter(|v| v.is_finite()) {
        if v.abs() < f64::MIN_POSITIVE * scale {
            tiny_sum.add(*v);
        } else {
            sum.add(*v / scale);
        }
        n += 1;
    }
    if n == 0 {
        return (0.0, 0);
    }
    (sum.mean(&tiny_sum, scale, n), n)
}

/// For each row, the mean and count of the usable (finite, non-null) targets of
/// the OTHER rows with the same key. Exact expansion sums of the rows before and
/// after the row are combined, so the row's own target never enters the result
/// (subtracting it from a full sum would let an extreme own value cancel the
/// others away) and small residuals survive arbitrary levels of cancellation.
/// Rows with a null key get `(0.0, 0)`.
fn means_of_others(keys: &[Option<&str>], ys: &[Option<f64>]) -> Vec<(f64, u64)> {
    // Sum in power-of-two units set by the row count alone, as TargetEncoder does, so no
    // sum of finite targets can overflow and no target value or nullness changes the
    // units. Targets that would round in those units are summed unscaled instead.
    let scale = 2.0 * ys.len().max(1).next_power_of_two() as f64;
    let running = |order: &mut dyn Iterator<Item = usize>| {
        // Exact scaled sum, exact unscaled tiny sum, and count.
        let mut state: HashMap<&str, (ExactSum, ExactSum, u64)> = HashMap::new();
        let mut out: Vec<(ExactSum, ExactSum, u64)> =
            vec![(ExactSum::default(), ExactSum::default(), 0u64); ys.len()];
        for i in order {
            let Some(key) = keys[i] else { continue };
            let entry = state
                .entry(key)
                .or_insert_with(|| (ExactSum::default(), ExactSum::default(), 0));
            out[i] = entry.clone();
            if let Some(v) = ys[i].filter(|v| v.is_finite()) {
                if v.abs() < f64::MIN_POSITIVE * scale {
                    entry.1.add(v);
                } else {
                    entry.0.add(v / scale);
                }
                entry.2 += 1;
            }
        }
        out
    };
    let before = running(&mut (0..ys.len()));
    let after = running(&mut (0..ys.len()).rev());
    before
        .into_iter()
        .zip(after)
        .map(|((mut s_b, mut t_b, n_b), (s_a, t_a, n_a))| {
            let n = n_b + n_a;
            if n == 0 {
                return (0.0, 0);
            }
            s_b.merge(&s_a);
            t_b.merge(&t_a);
            (s_b.mean(&t_b, scale, n), n)
        })
        .collect()
}

impl FitSupervised<DataFrame, DataFrame> for LeaveOneOutEncoder {
    type Output = ();

    fn fit(&mut self, x: DataFrame, y: DataFrame) -> Result<()> {
        // Reset any previously learned state so a failed re-fit cannot leave
        // stale mappings behind.
        self.clear_fitted();
        self.partial = None;

        self.check_alpha()?;

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "LeaveOneOutEncoder.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }

        if y.width() != 1 {
            return Err(Error::InvalidInput(format!(
                "LeaveOneOutEncoder.fit: target must have exactly 1 column but got {} columns. \
                 Select a single target column.",
                y.width()
            )));
        }

        if y.height() != x.height() {
            return Err(Error::InvalidInput(format!(
                "LeaveOneOutEncoder.fit: feature rows ({}) and target rows ({}) don't match.",
                x.height(),
                y.height()
            )));
        }

        let y_col = &y.columns()[0];
        let y_ca = y_col.as_materialized_series().f64().map_err(|e| {
            Error::InvalidInput(format!(
                "LeaveOneOutEncoder.fit: target column '{}' has dtype {}; expected Float64. {}",
                y_col.name(),
                y_col.dtype(),
                e
            ))
        })?;

        // Global target mean over all usable (non-null, finite) rows.
        // Use a compensated (Neumaier) sum with power-of-two scaling so
        // extreme/cancelling targets (e.g. [1e16, -1e16, 1.0]) do not lose the
        // small residual and the result does not depend on row order.
        let y_vals: Vec<Option<f64>> = y_ca.iter().collect();
        let (global_mean, global_n) = compensated_mean(&y_vals);
        let global_mean =
            Self::checked_global_mean("LeaveOneOutEncoder.fit", global_mean, global_n)?;

        // Per-row prior for the training encodings: the mean of the OTHER usable
        // targets. `None` marks the only usable target, for which no prior free
        // of it exists. Rows without a usable target take the same calculation
        // (their mean of others is the mean of every usable target), so a row's
        // prior never depends on whether its own target is usable.
        let priors: Vec<Option<f64>> = means_of_others(&vec![Some(""); y_vals.len()], &y_vals)
            .into_iter()
            .map(|(mean, n)| (n > 0).then_some(mean))
            .collect();

        let mut names = Vec::new();
        let mut encodings = Vec::new();
        let mut loo_columns = Vec::new();

        for col in x.columns() {
            // Non-string columns are ignored; only String columns are encoded.
            if col.dtype() != &DataType::String {
                continue;
            }
            let name = col.name().to_string();
            let ca = col.as_materialized_series().str().map_err(|e| {
                Error::InvalidInput(format!(
                    "LeaveOneOutEncoder.fit: column '{}' has dtype {}; expected String. {}",
                    name,
                    col.dtype(),
                    e
                ))
            })?;

            // Per-category compensated means over usable (finite, non-null)
            // target rows. Compensated sums preserve small residuals when
            // large targets cancel and keep the result independent of row
            // order.
            let keys: Vec<Option<&str>> = ca.iter().collect();
            let mut cat_sums: HashMap<String, (ExactSum, ExactSum, u64)> = HashMap::new();
            let scale = 2.0 * y_vals.len().max(1).next_power_of_two() as f64;
            for (opt_cat, opt_y) in keys.iter().zip(y_vals.iter()) {
                let (Some(cat), Some(v)) = (opt_cat, opt_y) else {
                    continue;
                };
                if !v.is_finite() {
                    continue;
                }
                let entry = cat_sums
                    .entry((*cat).to_string())
                    .or_insert_with(|| (ExactSum::default(), ExactSum::default(), 0u64));
                if v.abs() < f64::MIN_POSITIVE * scale {
                    entry.1.add(*v);
                } else {
                    entry.0.add(*v / scale);
                }
                entry.2 += 1;
            }

            // Full-sample per-category means, used at transform time for data
            // that is not the training frame (new rows cannot be leak-free).
            // A String column with no usable (finite, non-null) target rows
            // still gets registered with an empty mapping so its output is
            // consistently `Float64` (non-null values -> global mean).
            let stats: HashMap<String, (f64, u64)> = cat_sums
                .iter()
                .map(|(c, (sum, tiny_sum, n))| (c.clone(), (sum.mean(tiny_sum, scale, *n), *n)))
                .collect();
            let mapping =
                self.category_mapping("LeaveOneOutEncoder.fit", &name, &stats, global_mean)?;

            // Per-row leave-one-out encodings for the training data: exclude
            // each row's own target value (if usable) from its category's
            // statistic AND from the global prior it is smoothed toward or
            // falls back to. A singleton category (n == 1) leaves 0 / 0, so the
            // row falls back to that leave-one-out global prior.
            let keys: Vec<Option<&str>> = ca.iter().collect();
            let others = means_of_others(&keys, &y_vals);
            let loo: ChunkedArray<Float64Type> = ca
                .iter()
                .zip(priors.iter().zip(others.iter()))
                .map(|(opt_cat, (prior, &(base, n_excl)))| {
                    opt_cat?;
                    // When this row holds the only usable target, no prior free of
                    // it exists: the training encoding is null.
                    let prior = (*prior)?;
                    // `base` and `n_excl`: mean and count of the other usable rows of
                    // this category, by the same calculation whether or not the
                    // row's own target is usable.
                    if n_excl >= 1 {
                        // Smooth toward the prior via a convex combination (see
                        // the mapping above).
                        let w = n_excl as f64 / (n_excl as f64 + self.alpha);
                        let loo = w * base + (1.0 - w) * prior;
                        // The true leave-one-out mean of finite targets lies
                        // within [-f64::MAX, f64::MAX]. A non-finite result
                        // can only come from rounding past that bound, so
                        // clamp it instead of collapsing the row to the prior.
                        if loo.is_nan() {
                            Some(prior)
                        } else {
                            Some(loo.clamp(-f64::MAX, f64::MAX))
                        }
                    } else {
                        Some(prior)
                    }
                })
                .collect();
            let mut loo_series = loo.into_series();
            loo_series.rename(name.as_str().into());
            loo_columns.push(Column::from(loo_series));

            names.push(name);
            encodings.push(mapping);
        }

        if names.is_empty() {
            return Err(Error::InvalidInput(
                "LeaveOneOutEncoder.fit: no String columns found to encode. \
                 LeaveOneOutEncoder operates on String columns of the feature data."
                    .into(),
            ));
        }

        // Stash the leave-one-out-encoded training frame (the training data
        // with each fitted column replaced by its Float64 LOO encodings).
        let mut training_loo = x.clone();
        for (name, loo_col) in names.iter().zip(loo_columns.iter()) {
            training_loo
                .replace(name.as_str(), loo_col.clone())
                .map_err(|e| {
                    Error::Computation(format!(
                        "LeaveOneOutEncoder.fit: failed to replace column '{}'. {}",
                        name, e
                    ))
                })?;
        }

        self.column_names = Some(names);
        self.encodings = Some(encodings);
        self.global_mean = Some(global_mean);
        self.training_source = Some(x);
        self.training_loo = Some(training_loo);
        self.fitted = true;
        Ok(())
    }
}

/// Batched fit on `(features, target)` batches: the running mean and count of
/// the usable targets of each category, and of the whole target, are the
/// statistics `fit` accumulates over the concatenated batches, with the same
/// smoothing, the same handling of null categories, null and non-finite
/// targets, and the same checks. Fed the batches in the order of the rows, the
/// running means are the same sequence of updates as `fit`'s, so the
/// full-sample encodings match bit for bit. Fed in another order they match up
/// to rounding.
///
/// The memory is one entry per distinct category of every `String` column,
/// plus a fixed amount per column.
///
/// The result differs from `fit` in these ways:
///
/// * A batched fit does not keep the rows, so it has no training frame and
///   no per-row leave-one-out encodings.
///   [`transform`](Transform::transform) returns [`Error::InvalidInput`], and
///   [`transform_unseen`](LeaveOneOutEncoder::transform_unseen) encodes with
///   the full-sample category means, the same as after `fit`.
/// * An invalid `alpha`, and a target that is not a single `Float64` column
///   with one row per feature row, are rejected by `partial_fit` instead of
///   `finalize_fit`, and so are batches that differ from the first.
///
/// The first batch with rows fixes the `String` columns, which every later
/// batch must hold. The target may be named differently in each batch.
///
/// ```rust
/// use featrs::prelude::*;
/// use polars::prelude::*;
///
/// let mut enc = LeaveOneOutEncoder::new();
/// enc.partial_fit((df!("cat" => ["a", "b"])?, df!("y" => [1.0, 0.0])?))?;
/// enc.partial_fit((df!("cat" => ["a", "b"])?, df!("y" => [3.0, 2.0])?))?;
/// enc.finalize_fit()?;
///
/// let out = enc.transform_unseen(df!("cat" => ["a", "b", "new"])?)?;
/// let encoded: Vec<_> = out.column("cat")?.f64()?.into_no_null_iter().collect();
/// assert_eq!(encoded, [2.0, 1.0, 1.5]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
impl FitPartial<(DataFrame, DataFrame)> for LeaveOneOutEncoder {
    fn partial_fit(&mut self, (x, y): (DataFrame, DataFrame)) -> Result<()> {
        const WHO: &str = "LeaveOneOutEncoder.partial_fit";
        self.check_alpha()?;
        if x.height() == 0 && y.height() == 0 {
            return Ok(());
        }
        let targets = target_values(&y, x.height(), WHO)?;
        let state = match self.partial.as_mut() {
            Some(state) => state,
            None => self
                .partial
                .insert(PartialFit::new(StringColumns::from_first_batch(&x, WHO)?)),
        };
        // Select before updating: a rejected batch must leave the statistics
        // untouched.
        let selected = state.columns.select(&x, WHO)?;

        for value in targets.iter().flatten().filter(|v| v.is_finite()) {
            push_running_mean(&mut state.global, value);
        }
        for (ca, stats) in selected.iter().zip(&mut state.stats) {
            for (cat, value) in ca.iter().zip(targets.iter()) {
                let (Some(cat), Some(value)) = (cat, value) else {
                    continue;
                };
                if !value.is_finite() {
                    continue;
                }
                match stats.get_mut(cat) {
                    Some(category) => push_running_mean(category, value),
                    None => push_running_mean(stats.entry(cat.to_owned()).or_default(), value),
                }
            }
        }
        self.clear_fitted();
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        const WHO: &str = "LeaveOneOutEncoder.finalize_fit";
        self.clear_fitted();
        self.check_alpha()?;
        let state = self.partial.as_ref().ok_or_else(|| {
            Error::InvalidInput(format!(
                "{WHO}: no batch with rows was passed to partial_fit."
            ))
        })?;
        let global_mean = Self::checked_global_mean(WHO, state.global.0, state.global.1)?;
        let names = state.columns.names();
        let encodings = names
            .iter()
            .zip(&state.stats)
            .map(|(name, stats)| self.category_mapping(WHO, name, stats, global_mean))
            .collect::<Result<Vec<_>>>()?;
        self.column_names = Some(names.to_vec());
        self.encodings = Some(encodings);
        self.global_mean = Some(global_mean);
        self.fitted = true;
        Ok(())
    }

    fn reset_partial_fit(&mut self) {
        self.clear_fitted();
        self.partial = None;
    }
}

impl Transform<DataFrame> for LeaveOneOutEncoder {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "LeaveOneOutEncoder has not been fitted. \
                 Call .fit(x, y) before .transform()."
                    .into(),
            ));
        }
        if self.training_source.is_none() {
            // Only a batched fit leaves a fitted encoder without its rows.
            return Err(Error::InvalidInput(
                "LeaveOneOutEncoder.transform: the encoder was fitted in batches, so the \
                 training rows were not kept and there are no leave-one-out encodings. \
                 Call .transform_unseen(x) to encode with full-sample per-category means."
                    .into(),
            ));
        }
        let (names, training_source, training_loo) = match (
            &self.column_names,
            &self.training_source,
            &self.training_loo,
        ) {
            (Some(n), Some(s), Some(l)) => (n, s, l),
            _ => {
                return Err(Error::NotFitted(
                    "LeaveOneOutEncoder has not been fitted. \
                         Call .fit(x, y) before .transform()."
                        .into(),
                ));
            }
        };

        // The per-row leave-one-out encodings are only meaningful for the exact
        // training frame. Detect it by matching every training column by name,
        // value-for-value including nulls, in any order — so a column reorder of
        // the training frame still counts as training data.
        let is_training_frame = x.width() == training_source.width()
            && training_source.columns().iter().all(|sc| {
                x.column(sc.name())
                    .map(|xc| xc.equals_missing(sc))
                    .unwrap_or(false)
            });

        if !is_training_frame {
            // Reject anything that is not the training frame rather than
            // silently returning full-sample means. For a row subset of the
            // training frame — or genuinely new rows — those means would include
            // each row's own target value and leak it into the training
            // features. New data must opt in explicitly via `transform_unseen`.
            return Err(Error::InvalidInput(format!(
                "LeaveOneOutEncoder.transform requires the exact training frame \
                 (its columns may be reordered). Got a frame with {} columns x {} \
                 rows but the training frame has {} columns x {} rows. Leave-one-out \
                 is only defined for the rows present during fit, so a row subset or \
                 new data cannot be encoded without leaking each row's own target. \
                 Call .transform_unseen(x) to encode new data with full-sample \
                 per-category means.",
                x.width(),
                x.height(),
                training_source.width(),
                training_source.height()
            )));
        }

        let mut out = x;
        for name in names {
            let loo_col = training_loo.column(name.as_str()).map_err(|e| {
                Error::Computation(format!(
                    "LeaveOneOutEncoder.transform: missing stored encoding for column \
                     '{}'. {}\n        This is an internal inconsistency: the encoder was fitted \
                     successfully but has no leave-one-out column for a fitted name.",
                    name, e
                ))
            })?;
            out.replace(name.as_str(), loo_col.clone()).map_err(|e| {
                Error::Computation(format!(
                    "LeaveOneOutEncoder.transform: failed to replace column '{}'. {}",
                    name, e
                ))
            })?;
        }
        Ok(out)
    }
}

impl FeatureNamesOut for LeaveOneOutEncoder {
    /// Output names are the input names: `transform` rewrites columns in place.
    ///
    /// `transform` only accepts the exact training frame (columns may be
    /// reordered, but names alone cannot validate rows or values), so a
    /// different column set is an [`Error::InvalidInput`].
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let names = identity_names(self.fitted, "LeaveOneOutEncoder", input_columns)?;
        let Some(training_source) = self.training_source.as_ref() else {
            // A batched fit keeps no training frame. Its encoder rewrites the
            // fitted columns of any frame that holds them, in `transform_unseen`.
            if let Some(column_names) = &self.column_names {
                ensure_required_present(input_columns, column_names, "LeaveOneOutEncoder")?;
            }
            return Ok(names);
        };
        let trained: Vec<String> = training_source
            .get_column_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        let same_set = input_columns.len() == trained.len()
            && trained.iter().all(|name| input_columns.contains(name));
        if !same_set {
            return Err(Error::InvalidInput(
                "LeaveOneOutEncoder.feature_names_out: input columns differ from the \
                 training frame columns. transform only accepts the exact training frame \
                 (reordered columns are allowed, but names alone cannot validate rows \
                 or values)."
                    .into(),
            ));
        }
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_leave_one_out_excludes_own_target() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a"]));
        let x = DataFrame::new(2, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[0.0_f64, 10.0]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // Each row gets the *other* row's target (no self-leak).
        assert_relative_eq!(vals[0], 10.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 0.0, epsilon = 1e-12);
        assert_eq!(result.column("cat").unwrap().dtype(), &DataType::Float64);
    }

    #[test]
    fn test_two_category_clear_target_difference() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "b", "b"]));
        let x = DataFrame::new(4, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[0.0_f64, 0.0, 10.0, 10.0]));
        let y = DataFrame::new(4, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 0.0, epsilon = 1e-12);
        assert_relative_eq!(vals[2], 10.0, epsilon = 1e-12);
        assert_relative_eq!(vals[3], 10.0, epsilon = 1e-12);
    }

    #[test]
    fn test_alpha_smoothing_on_leave_one_out() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a"]));
        let x = DataFrame::new(2, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[0.0_f64, 10.0]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new().alpha(2.0);
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // The prior leaves the row out too: row0's prior is 10 and row1's is 0.
        // row0: (10 - 0 + 2*10) / (1 + 2) = 10; row1: (10 - 10 + 2*0) / 3 = 0.
        assert_relative_eq!(vals[0], 10.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_null_and_finite_own_targets_share_the_prior_under_cancellation() {
        // The other targets 1e300, -1e300 and 10 sum to exactly 10, so row 0's leave-one-out
        // value is 10 / 3 whether its own target is finite, null or NaN, both when row 0 is a
        // singleton (falls back to the prior) and when all rows share its category.
        for cats in [["a", "b", "c", "d"], ["a"; 4]] {
            let encode = |own: Option<f64>| {
                let x = DataFrame::new(4, vec![Column::from(Series::new("cat".into(), &cats))])
                    .unwrap();
                let ys = [own, Some(1e300), Some(-1e300), Some(10.0)];
                let y =
                    DataFrame::new(4, vec![Column::from(Series::new("y".into(), &ys))]).unwrap();
                let mut enc = LeaveOneOutEncoder::new();
                enc.fit(x.clone(), y).unwrap();
                let out = enc.transform(x).unwrap();
                out.column("cat").unwrap().f64().unwrap().get(0).unwrap()
            };
            for own in [Some(0.0), None, Some(f64::NAN)] {
                assert_relative_eq!(
                    encode(own),
                    10.0 / 3.0,
                    epsilon = 0.0,
                    max_relative = f64::EPSILON
                );
            }
        }
    }

    #[test]
    fn test_large_targets_elsewhere_do_not_round_away_small_ones() {
        fn encode(cats: &[&str], ys: &[Option<f64>]) -> Vec<f64> {
            let n = cats.len();
            let x = DataFrame::new(n, vec![Column::from(Series::new("cat".into(), cats))]).unwrap();
            let y = DataFrame::new(n, vec![Column::from(Series::new("y".into(), ys))]).unwrap();
            let mut enc = LeaveOneOutEncoder::new();
            enc.fit(x.clone(), y).unwrap();
            let out = enc.transform(x).unwrap();
            out.column("cat")
                .unwrap()
                .f64()
                .unwrap()
                .iter()
                .map(Option::unwrap)
                .collect()
        }
        let close = |got: f64, expected: f64| {
            assert_relative_eq!(got, expected, epsilon = 0.0, max_relative = f64::EPSILON);
        };
        for cats in [["a", "b", "c", "d"], ["a"; 4]] {
            // A huge own target must not change the scale the other rows are summed in.
            for own in [Some(0.0), None, Some(1e308), Some(f64::MAX)] {
                let ys = [own, Some(1e-16), Some(1e-16), Some(1e-16)];
                close(encode(&cats, &ys)[0], 1e-16);
            }
            // Nor may whether the own target is usable.
            for own in [None, Some(0.0)] {
                let ys = [
                    own,
                    Some(0.16 * f64::MAX),
                    Some(-0.16 * f64::MAX),
                    Some(1e-17),
                ];
                close(encode(&cats, &ys)[0], 1e-17 / 3.0);
            }
        }
        // A huge target in another category leaves this one alone.
        let ys = [Some(1e-16), Some(1e-16), Some(1e-16), Some(f64::MAX)];
        for v in &encode(&["a", "a", "a", "b"], &ys)[..3] {
            close(*v, 1e-16);
        }
    }

    #[test]
    fn test_a_row_encoding_ignores_its_own_target() {
        // Issue #430: changing only row i's target, to another finite value, NaN
        // or null, must not change row i's training encoding, singleton or not.
        let encode = |cats: &[&str], ys: &[Option<f64>], alpha: f64| -> Vec<Option<f64>> {
            let n = cats.len();
            let x = DataFrame::new(n, vec![Column::from(Series::new("cat".into(), cats))]).unwrap();
            let y = DataFrame::new(n, vec![Column::from(Series::new("y".into(), ys))]).unwrap();
            let mut enc = LeaveOneOutEncoder::new().alpha(alpha);
            enc.fit(x.clone(), y).unwrap();
            let out = enc.transform(x).unwrap();
            out.column("cat").unwrap().f64().unwrap().iter().collect()
        };
        let cases: [(&[&str], [f64; 4], f64); 3] = [
            (&["a", "b", "b", "c"], [0.0, 10.0, 20.0, 40.0], 0.0),
            (&["a", "a", "b", "b"], [0.0, 10.0, 20.0, 30.0], 2.0),
            (&["a", "a", "a", "b"], [1e308, -1e308, 5.0, 7.0], 1.5),
        ];
        for (cats, base, alpha) in cases {
            let ys: Vec<Option<f64>> = base.iter().copied().map(Some).collect();
            let reference = encode(cats, &ys, alpha);
            for i in 0..cats.len() {
                for own in [Some(100.0), Some(-1e300), Some(f64::NAN), None] {
                    let mut changed = ys.clone();
                    changed[i] = own;
                    let got = encode(cats, &changed, alpha)[i].unwrap();
                    assert_relative_eq!(got, reference[i].unwrap(), max_relative = 1e-12);
                }
            }
        }
        // The issue's examples, now independent of the first row's target.
        let ab = |y0| encode(&["a", "b"], &[Some(y0), Some(10.0)], 0.0)[0];
        assert_eq!((ab(0.0), ab(100.0)), (Some(10.0), Some(10.0)));
        let aab = |y0| encode(&["a", "a", "b"], &[Some(y0), Some(10.0), Some(20.0)], 2.0)[0];
        assert_relative_eq!(aab(0.0).unwrap(), 40.0 / 3.0, epsilon = 1e-12);
        assert_relative_eq!(aab(100.0).unwrap(), 40.0 / 3.0, epsilon = 1e-12);
    }

    #[test]
    fn test_only_usable_target_has_no_leave_one_out_prior() {
        let cat = Column::from(Series::new("cat".into(), &["a"]));
        let x = DataFrame::new(1, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[5.0_f64]));
        let y = DataFrame::new(1, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x.clone()).unwrap();

        // The row holds the only usable target, so every prior would be its own
        // label: the training encoding is null. Unseen data still gets the mean.
        assert_eq!(result.column("cat").unwrap().f64().unwrap().get(0), None);
        let unseen = enc.transform_unseen(x).unwrap();
        assert_eq!(
            unseen.column("cat").unwrap().f64().unwrap().get(0),
            Some(5.0)
        );
    }

    #[test]
    fn test_unseen_data_uses_full_sample_mean_not_loo() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a"]));
        let x = DataFrame::new(2, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[0.0_f64, 10.0]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x, y).unwrap();

        let new_cat = Column::from(Series::new("cat".into(), &["a", "zzz"]));
        let new_data = DataFrame::new(2, vec![new_cat]).unwrap();
        let result = enc.transform_unseen(new_data).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // "a" full-sample mean = 5.0; unseen "zzz" -> global_mean = 5.0.
        assert_relative_eq!(vals[0], 5.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 5.0, epsilon = 1e-12);
    }

    #[test]
    fn test_unseen_category_falls_back_to_global_mean() {
        let cat = Column::from(Series::new("cat".into(), &["a", "b"]));
        let x = DataFrame::new(2, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64, 0.0]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x, y).unwrap();

        let unseen = Column::from(Series::new("cat".into(), &["a", "zzz"]));
        let df = DataFrame::new(2, vec![unseen]).unwrap();
        let result = enc.transform_unseen(df).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // "a" full-sample mean = 1.0; unseen -> global_mean = 0.5.
        assert_relative_eq!(vals[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn test_null_category_values_preserved() {
        let cat = Column::from(Series::new("cat".into(), &[Some("a"), None, Some("a")]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let target = Column::from(Series::new(
            "y".into(),
            &[Some(1.0f64), Some(1.0), Some(0.0)],
        ));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let cat_vals: Vec<Option<f64>> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .collect();
        // global = 2/3; row0 "a" target 1 -> (1 - 1) / 1 = 0; row2 "a" target 0 -> 1 / 1 = 1.
        assert_relative_eq!(cat_vals[0].unwrap(), 0.0, epsilon = 1e-12);
        assert!(cat_vals[1].is_none(), "null category must stay null");
        assert_relative_eq!(cat_vals[2].unwrap(), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_null_target_rows_excluded() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "b"]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[Some(1.0f64), None, Some(0.0)]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // Usable targets (1, 0). "a": only row0 usable -> singleton -> the mean
        // of the other usable targets, 0.0.
        // row1 (null target, "a") not counted -> encoded from row0 -> 1.0.
        // "b": singleton -> the other usable target, 1.0.
        assert_relative_eq!(vals[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 1.0, epsilon = 1e-12);
        assert_relative_eq!(vals[2], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_null_target_row_matches_documented_denominator() {
        // A category ("a") mixing usable and null targets, plus a second
        // category, so the global mean differs from category "a"'s mean.
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "a", "b", "b"]));
        let x = DataFrame::new(5, vec![cat]).unwrap();
        let target = Column::from(Series::new(
            "y".into(),
            &[Some(1.0f64), None, Some(2.0), Some(5.0), Some(5.0)],
        ));
        let y = DataFrame::new(5, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new().alpha(2.0);
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // "a": usable {1, 2} -> sum=3, n=2, category_mean=1.5.
        // "b": usable {5, 5} -> sum=10, n=2, category_mean=5.0.
        // global_mean = (1+2+5+5)/4 = 3.25. alpha = 2.0.
        // row1 (cat "a", null target): never counted in category "a", so the
        //   LOO set is the n=2 OTHER usable rows and the smoothed denominator
        //   is (n + alpha) = 4, NOT (n - 1 + alpha) = 3:
        //   (category_sum + alpha * global_mean) / (n + alpha)
        //   = (3 + 2*3.25) / 4 = 9.5/4 = 19/8 = 2.375.
        assert_relative_eq!(vals[1], 19.0 / 8.0, epsilon = 1e-12);
        // The usable-target rows still follow the classic (n-1+alpha) form.
        // row0: prior (2+5+5)/3 = 4; ((3-1) + 2*4) / (1+2) = 10/3.
        assert_relative_eq!(vals[0], 10.0 / 3.0, epsilon = 1e-12);
        // row2: prior (1+5+5)/3 = 11/3; ((3-2) + 2*11/3) / (1+2) = 25/9.
        assert_relative_eq!(vals[2], 25.0 / 9.0, epsilon = 1e-12);
        // rows 3,4: prior (1+2+5)/3 = 8/3; ((10-5) + 2*8/3) / (1+2) = 31/9.
        assert_relative_eq!(vals[3], 31.0 / 9.0, epsilon = 1e-12);
        assert_relative_eq!(vals[4], 31.0 / 9.0, epsilon = 1e-12);
    }

    #[test]
    fn test_all_null_target_category() {
        // Category "q" has a null target on every row, so it has no usable
        // target rows at all. Such a category must fall back to the global
        // mean (its denominator would be 0) without panicking.
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "q", "q", "b"]));
        let x = DataFrame::new(5, vec![cat]).unwrap();
        let target = Column::from(Series::new(
            "y".into(),
            &[Some(1.0f64), Some(3.0), None, None, Some(8.0)],
        ));
        let y = DataFrame::new(5, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new().alpha(1.0);
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // global = (1+3+8)/3 = 4.0. "a": sum=4 n=2 mean=2.0; "b": sum=8 n=1 mean=8.0.
        // rows 2,3 ("q", null target): n=0 -> global-mean fallback (no panic).
        assert_relative_eq!(vals[2], 4.0, epsilon = 1e-12);
        assert_relative_eq!(vals[3], 4.0, epsilon = 1e-12);
        // row0 ("a", target 1): prior (3+8)/2 = 5.5; ((4-1) + 1*5.5) / (1+1) = 4.25.
        assert_relative_eq!(vals[0], 4.25, epsilon = 1e-12);
        // row1 ("a", target 3): prior (1+8)/2 = 4.5; ((4-3) + 1*4.5) / (1+1) = 2.75.
        assert_relative_eq!(vals[1], 2.75, epsilon = 1e-12);
        // row4 ("b", singleton): n-1 = 0 -> the prior without row4, (1+3)/2 = 2.
        assert_relative_eq!(vals[4], 2.0, epsilon = 1e-12);
    }

    #[test]
    fn test_non_finite_target_values_excluded() {
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "a"]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64, f64::NAN, 1.0]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // global = 1.0.
        // "a": sum=2, n=2. row0(target 1) -> (2-1)/1 = 1; row2(target 1) -> 1.
        // "b": NaN target not counted -> n=0 -> falls back to global = 1.0.
        assert_relative_eq!(vals[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 1.0, epsilon = 1e-12);
        assert_relative_eq!(vals[2], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_encodes_all_string_columns_keeps_non_string() {
        let c1 = Column::from(Series::new("c1".into(), &["a", "b", "a"]));
        let c2 = Column::from(Series::new("c2".into(), &["x", "x", "y"]));
        let num = Column::from(Series::new("num".into(), &[10.0f64, 20.0, 30.0]));
        let x = DataFrame::new(3, vec![c1, c2, num]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64, 0.0, 1.0]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        assert_eq!(result.width(), 3);
        assert_eq!(result.column("c1").unwrap().dtype(), &DataType::Float64);
        assert_eq!(result.column("c2").unwrap().dtype(), &DataType::Float64);
        assert_eq!(result.column("num").unwrap().dtype(), &DataType::Float64);

        let c1_vals: Vec<f64> = result
            .column("c1")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let c2_vals: Vec<f64> = result
            .column("c2")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // c1 "a": sum=2,n=2. row0(1)-> (2-1)/1=1; row2(1)->1.
        // c1 "b": singleton -> mean of the other targets (1, 1) = 1.
        // c2 "x": sum=1,n=2. row0(1)->(1-1)/1=0; row1(0)->(1-0)/1=1.
        // c2 "y": singleton -> mean of the other targets (1, 0) = 0.5.
        assert_relative_eq!(c1_vals[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(c1_vals[1], 1.0, epsilon = 1e-12);
        assert_relative_eq!(c1_vals[2], 1.0, epsilon = 1e-12);
        assert_relative_eq!(c2_vals[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(c2_vals[1], 1.0, epsilon = 1e-12);
        assert_relative_eq!(c2_vals[2], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn test_transform_before_fit_returns_not_fitted() {
        let enc = LeaveOneOutEncoder::new();
        let cat = Column::from(Series::new("cat".into(), &["a"]));
        let x = DataFrame::new(1, vec![cat]).unwrap();
        match enc.transform(x) {
            Err(Error::NotFitted(_)) => {}
            other => panic!("expected NotFitted, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn test_fit_empty_input_returns_invalid_input() {
        let mut enc = LeaveOneOutEncoder::new();
        let x = DataFrame::new(0, Vec::<Column>::new()).unwrap();
        let y = DataFrame::new(0, Vec::<Column>::new()).unwrap();
        match enc.fit(x, y) {
            Err(Error::InvalidInput(_)) => {}
            other => panic!("expected InvalidInput, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn test_fit_invalid_alpha_rejected() {
        let cat = Column::from(Series::new("cat".into(), &["a"]));
        let x = DataFrame::new(1, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64]));
        let y = DataFrame::new(1, vec![target]).unwrap();

        let mut neg = LeaveOneOutEncoder::new().alpha(-1.0);
        match neg.fit(x.clone(), y.clone()) {
            Err(Error::InvalidInput(_)) => {}
            other => panic!(
                "expected InvalidInput for negative alpha, got {:?}",
                other.map(|_| ())
            ),
        }

        let mut nan = LeaveOneOutEncoder::new().alpha(f64::NAN);
        match nan.fit(x, y) {
            Err(Error::InvalidInput(_)) => {}
            other => panic!(
                "expected InvalidInput for NaN alpha, got {:?}",
                other.map(|_| ())
            ),
        }
    }

    #[test]
    fn test_fit_requires_single_float_column_target() {
        let cat = Column::from(Series::new("cat".into(), &["a"]));
        let x = DataFrame::new(1, vec![cat]).unwrap();

        // Multi-column target.
        let t1 = Column::from(Series::new("y1".into(), &[1.0f64]));
        let t2 = Column::from(Series::new("y2".into(), &[2.0f64]));
        let y2 = DataFrame::new(1, vec![t1, t2]).unwrap();
        let mut enc = LeaveOneOutEncoder::new();
        match enc.fit(x.clone(), y2) {
            Err(Error::InvalidInput(_)) => {}
            other => panic!(
                "expected InvalidInput for multi-column target, got {:?}",
                other.map(|_| ())
            ),
        }

        // Non-f64 target.
        let t = Column::from(Series::new("y".into(), &["a"]));
        let ys = DataFrame::new(1, vec![t]).unwrap();
        let mut enc = LeaveOneOutEncoder::new();
        match enc.fit(x, ys) {
            Err(Error::InvalidInput(_)) => {}
            other => panic!(
                "expected InvalidInput for non-f64 target, got {:?}",
                other.map(|_| ())
            ),
        }
    }

    #[test]
    fn test_refit_overwrites_prior_state() {
        let c1 = Column::from(Series::new("cat".into(), &["a", "b"]));
        let x1 = DataFrame::new(2, vec![c1]).unwrap();
        let t1 = Column::from(Series::new("y".into(), &[1.0f64, 0.0]));
        let y1 = DataFrame::new(2, vec![t1]).unwrap();

        let c2 = Column::from(Series::new("cat".into(), &["q", "q"]));
        let x2 = DataFrame::new(2, vec![c2]).unwrap();
        let t2 = Column::from(Series::new("y".into(), &[2.0f64, 8.0]));
        let y2 = DataFrame::new(2, vec![t2]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x1, y1).unwrap();
        enc.fit(x2.clone(), y2).unwrap();
        let result = enc.transform(x2).unwrap();

        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[0], 8.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 2.0, epsilon = 1e-12);
    }

    #[test]
    fn test_string_column_with_no_usable_targets_is_still_encoded() {
        // cat_b has no usable target rows at all, but must still become Float64.
        let cat_a = Column::from(Series::new("cat_a".into(), &["a", "b"]));
        let cat_b = Column::from(Series::new("cat_b".into(), &["p", "q"]));
        let x = DataFrame::new(2, vec![cat_a, cat_b]).unwrap();
        let target = Column::from(Series::new("y".into(), &[Some(5.0f64), None]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        assert_eq!(result.column("cat_a").unwrap().dtype(), &DataType::Float64);
        assert_eq!(result.column("cat_b").unwrap().dtype(), &DataType::Float64);
        // Row 0 holds the only usable target, so it has no leave-one-out prior and
        // is null in both columns. Row 1 (null target) gets the full mean, 5.
        let b_vals: Vec<Option<f64>> = result
            .column("cat_b")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .collect();
        assert_eq!(b_vals[0], None);
        assert_relative_eq!(b_vals[1].unwrap(), 5.0, epsilon = 1e-12);
    }

    #[test]
    fn test_large_target_values_do_not_overflow() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a"]));
        let x = DataFrame::new(2, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[f64::MAX, f64::MAX]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x, y).unwrap(); // true mean is f64::MAX (finite); must not return InvalidInput.

        let new_cat = Column::from(Series::new("cat".into(), &["a", "a"]));
        let new_data = DataFrame::new(2, vec![new_cat]).unwrap();
        let result = enc.transform_unseen(new_data).unwrap();
        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert!(vals[0].is_finite());
        assert!(vals[1].is_finite());
    }

    #[test]
    fn test_scaled_difference_matches_direct_form_and_survives_overflow() {
        // Ordinary operands take the direct path bit-for-bit.
        assert_eq!(scaled_difference(10.0, 4.0, 2.0), (10.0 - 4.0) / 2.0);
        assert_eq!(scaled_difference(-1.5, 2.5, 4.0), (-1.5 - 2.5) / 4.0);
        // Opposite-sign extremes overflow in `a - b` but not after scaling.
        assert_eq!(scaled_difference(f64::MAX, -f64::MAX, 2.0), f64::MAX);
        assert_eq!(scaled_difference(-f64::MAX, f64::MAX, 2.0), -f64::MAX);
        assert_eq!(scaled_difference(-f64::MAX, f64::MAX, 4.0), -f64::MAX / 2.0);
    }

    #[test]
    fn test_mixed_sign_extreme_targets_do_not_overflow() {
        // `f64::MAX - (-f64::MAX)` overflows to infinity, so a naive running
        // mean (`mean += (v - mean) / n`) rejects this frame even though its
        // true mean (0.0) and every leave-one-out mean are representable.
        let cat = Column::from(Series::new("cat".into(), &["a", "a"]));
        let x = DataFrame::new(2, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[f64::MAX, -f64::MAX]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();

        // Each training row is encoded with the *other* row's target.
        let result = enc.transform(x).unwrap();
        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals, vec![-f64::MAX, f64::MAX]);

        // Full-sample mean of "a" and the global mean are both exactly 0.0.
        let new_cat = Column::from(Series::new("cat".into(), &["a", "zzz"]));
        let new_data = DataFrame::new(2, vec![new_cat]).unwrap();
        let unseen = enc.transform_unseen(new_data).unwrap();
        let unseen_vals: Vec<f64> = unseen
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(unseen_vals, vec![0.0, 0.0]);
    }

    #[test]
    fn test_mixed_sign_extreme_leave_one_out_base_does_not_overflow() {
        // The leave-one-out base `mean + (mean - y_i) / n_excl` has the same
        // hazard: with targets [MAX, -MAX, -MAX, 0] the category mean is
        // -MAX/4, so `mean - MAX` overflows for row 0. A non-finite base would
        // silently collapse that row to the global mean (-MAX/4) instead of
        // its true leave-one-out value (-MAX - MAX + 0) / 3 = -2MAX/3.
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "a", "a"]));
        let x = DataFrame::new(4, vec![cat]).unwrap();
        let target = Column::from(Series::new(
            "y".into(),
            &[f64::MAX, -f64::MAX, -f64::MAX, 0.0],
        ));
        let y = DataFrame::new(4, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();
        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // Tolerances are relative to f64::MAX: the running mean carries a few
        // ulps of rounding error at this magnitude.
        let tol = f64::MAX * 1e-12;
        // row 0 leaves {-MAX, -MAX, 0} -> -2MAX/3.
        assert_relative_eq!(vals[0], -f64::MAX / 3.0 * 2.0, epsilon = tol);
        // rows 1 and 2 leave {MAX, -MAX, 0} -> 0.0.
        assert_relative_eq!(vals[1], 0.0, epsilon = tol);
        assert_relative_eq!(vals[2], 0.0, epsilon = tol);
        // row 3 leaves {MAX, -MAX, -MAX} -> -MAX/3.
        assert_relative_eq!(vals[3], -f64::MAX / 3.0, epsilon = tol);
    }

    #[test]
    fn test_same_sign_extreme_leave_one_out_base_clamps_to_max() {
        // The running mean rounds the base slightly past MAX for the small
        // row, whose leave-one-out set is {MAX, MAX}. Clamping keeps MAX
        // instead of silently returning the global mean.
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "a"]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let target = Column::from(Series::new(
            "y".into(),
            &[f64::MAX, f64::MAX, 0.02 * f64::MAX],
        ));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();
        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let tol = f64::MAX * 1e-12;
        // rows 0 and 1 leave {MAX, 0.02MAX} -> 0.51MAX.
        assert_relative_eq!(vals[0], 0.51 * f64::MAX, epsilon = tol);
        assert_relative_eq!(vals[1], 0.51 * f64::MAX, epsilon = tol);
        assert_eq!(vals[2], f64::MAX);
    }

    #[test]
    fn test_same_sign_extreme_base_clamps_before_smoothing() {
        // With alpha = 1 the convex weight is 2/3. Clamping the base before
        // smoothing keeps the prior term; clamping only the smoothed result
        // would return MAX and discard it. Row 2's prior is the mean of the
        // other targets, (MAX + MAX + 0) / 3.
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "a", "b"]));
        let x = DataFrame::new(4, vec![cat]).unwrap();
        let target = Column::from(Series::new(
            "y".into(),
            &[f64::MAX, f64::MAX, 0.02 * f64::MAX, 0.0],
        ));
        let y = DataFrame::new(4, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new().alpha(1.0);
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();
        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let expected = (2.0 / 3.0) * f64::MAX + (1.0 / 3.0) * (f64::MAX / 3.0 * 2.0);
        assert_relative_eq!(vals[2], expected, epsilon = f64::MAX * 1e-12);
    }

    #[test]
    fn test_row_subset_of_fit_frame_is_rejected() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "b"]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[0.0_f64, 10.0, 5.0]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();

        // A row subset of the training frame must not fall back to full-sample
        // means (which would leak each row's own target); it errors instead.
        let subset = x.slice(0, 2);
        match enc.transform(subset) {
            Err(Error::InvalidInput(_)) => {}
            other => panic!(
                "expected InvalidInput for a row subset, got {:?}",
                other.map(|_| ())
            ),
        }
    }

    #[test]
    fn test_reordered_columns_same_values_as_training_frame() {
        let c1 = Column::from(Series::new("c1".into(), &["a", "b", "a"]));
        let c2 = Column::from(Series::new("c2".into(), &["x", "x", "y"]));
        let x = DataFrame::new(3, vec![c1, c2]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64, 0.0, 1.0]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x.clone(), y).unwrap();

        let baseline = enc.transform(x.clone()).unwrap();

        // Reorder the columns (same data, different layout): the per-row LOO
        // encodings must be identical to the fit-frame transform.
        let reordered = DataFrame::new(
            3,
            vec![
                x.column("c2").unwrap().clone(),
                x.column("c1").unwrap().clone(),
            ],
        )
        .unwrap();
        let result = enc.transform(reordered).unwrap();

        let names = result.get_column_names();
        assert_eq!(names.len(), 2);
        assert_eq!(names[0].as_str(), "c2");
        assert_eq!(names[1].as_str(), "c1");

        let base_c1: Vec<f64> = baseline
            .column("c1")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let got_c1: Vec<f64> = result
            .column("c1")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let base_c2: Vec<f64> = baseline
            .column("c2")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let got_c2: Vec<f64> = result
            .column("c2")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // The stored LOO columns are copied verbatim, so values are identical.
        assert_eq!(base_c1, got_c1);
        assert_eq!(base_c2, got_c2);
    }

    #[test]
    fn test_single_row_known_category_via_unseen() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a"]));
        let x = DataFrame::new(2, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[0.0_f64, 10.0]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x, y).unwrap();

        // A single row of a known category resolves to its full-sample mean.
        let single =
            DataFrame::new(1, vec![Column::from(Series::new("cat".into(), &["a"]))]).unwrap();
        let result = enc.transform_unseen(single).unwrap();
        let vals: Vec<f64> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[0], 5.0, epsilon = 1e-12);
    }

    #[test]
    fn test_transform_unseen_preserves_null_categories() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a"]));
        let x = DataFrame::new(2, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[0.0_f64, 10.0]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = LeaveOneOutEncoder::new();
        enc.fit(x, y).unwrap();

        let unseen = DataFrame::new(
            2,
            vec![Column::from(Series::new("cat".into(), &[Some("a"), None]))],
        )
        .unwrap();
        let result = enc.transform_unseen(unseen).unwrap();
        let vals: Vec<Option<f64>> = result
            .column("cat")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .collect();
        assert_relative_eq!(vals[0].unwrap(), 5.0, epsilon = 1e-12);
        assert!(
            vals[1].is_none(),
            "null category must stay null in unseen data"
        );
    }

    #[test]
    fn test_transform_unseen_before_fit_returns_not_fitted() {
        let enc = LeaveOneOutEncoder::new();
        let cat = Column::from(Series::new("cat".into(), &["a"]));
        let x = DataFrame::new(1, vec![cat]).unwrap();
        match enc.transform_unseen(x) {
            Err(Error::NotFitted(_)) => {}
            other => panic!("expected NotFitted, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn test_null_padding_preserves_subnormal_means() {
        let a = 8.0 * f64::MIN_POSITIVE;
        let b = -f64::from_bits(a.to_bits() - 1);
        let expected = f64::from_bits(1);
        for len in [4, 5] {
            let mut values = vec![Some(a), Some(b), Some(0.0)];
            values.resize(len, None);
            assert_eq!(compensated_mean(&values), (expected, 3));
            let keys = vec![Some("a"); len];
            assert_eq!(means_of_others(&keys, &values)[3], (expected, 3));

            let x = DataFrame::new(
                len,
                vec![Column::from(Series::new("cat".into(), vec!["a"; len]))],
            )
            .unwrap();
            let y =
                DataFrame::new(len, vec![Column::from(Series::new("y".into(), values))]).unwrap();
            let mut enc = LeaveOneOutEncoder::new().alpha(0.0);
            enc.fit(x, y).unwrap();
            let unseen = DataFrame::new(
                2,
                vec![Column::from(Series::new("cat".into(), &["a", "unknown"]))],
            )
            .unwrap();
            let out = enc.transform_unseen(unseen).unwrap();
            let encoded = out.column("cat").unwrap().f64().unwrap();
            assert_eq!(encoded.get(0), Some(expected));
            assert_eq!(encoded.get(1), Some(expected));
        }
    }

    #[test]
    fn test_unseen_mean_stable_under_target_reordering() {
        // Regression for issue #504: extreme cancelling targets must not make
        // the full-sample mean depend on row order.
        let x = DataFrame::new(
            3,
            vec![Column::from(Series::new("city".into(), &["a", "a", "a"]))],
        )
        .unwrap();
        let new = DataFrame::new(
            2,
            vec![Column::from(Series::new("city".into(), &["a", "b"]))],
        )
        .unwrap();
        for values in [[1e16_f64, -1e16, 1.0], [1e16, 1.0, -1e16]] {
            let mut enc = LeaveOneOutEncoder::new();
            enc.fit(
                x.clone(),
                DataFrame::new(3, vec![Column::from(Series::new("y".into(), &values))]).unwrap(),
            )
            .unwrap();
            let out = enc.transform_unseen(new.clone()).unwrap();
            let v = out.column("city").unwrap().f64().unwrap();
            assert_relative_eq!(v.get(0).unwrap(), 1.0 / 3.0, epsilon = 1e-9);
            assert_relative_eq!(v.get(1).unwrap(), 1.0 / 3.0, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_transform_unseen_order_invariant_across_multilevel_cancellation() {
        fn permutations(values: Vec<f64>) -> Vec<Vec<f64>> {
            fn permute(values: &mut Vec<f64>, start: usize, out: &mut Vec<Vec<f64>>) {
                if start == values.len() {
                    out.push(values.clone());
                    return;
                }
                for i in start..values.len() {
                    values.swap(start, i);
                    permute(values, start + 1, out);
                    values.swap(start, i);
                }
            }
            let mut out = Vec::new();
            permute(&mut values.clone(), 0, &mut out);
            out
        }
        fn encode_unseen(targets: &[f64]) -> Vec<f64> {
            let x = DataFrame::new(
                targets.len(),
                vec![Column::from(Series::new(
                    "cat".into(),
                    vec!["a"; targets.len()],
                ))],
            )
            .unwrap();
            let y = DataFrame::new(
                targets.len(),
                vec![Column::from(Series::new("y".into(), targets))],
            )
            .unwrap();
            let mut enc = LeaveOneOutEncoder::new().alpha(0.0);
            enc.fit(x, y).unwrap();
            let unseen = DataFrame::new(
                2,
                vec![Column::from(Series::new("cat".into(), &["a", "unknown"]))],
            )
            .unwrap();
            enc.transform_unseen(unseen)
                .unwrap()
                .column("cat")
                .unwrap()
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect()
        }

        // Every permutation of the maintainer's two levels of cancellation
        // (`1e300` with `1e100`, then either with `1.0`): the `1.0` residual
        // must survive in `transform_unseen` for both the known category
        // "a" and an unknown category (the global mean) regardless of the
        // training row order, and in the leave-one-out training path below.
        for targets in permutations(vec![1e300_f64, 1e100, 1.0, -1e100, -1e300]) {
            assert_eq!(
                encode_unseen(&targets),
                vec![0.2, 0.2],
                "transform_unseen must preserve the unit for {targets:?}"
            );

            let x = DataFrame::new(
                targets.len(),
                vec![Column::from(Series::new(
                    "cat".into(),
                    vec!["a"; targets.len()],
                ))],
            )
            .unwrap();
            let y = DataFrame::new(
                targets.len(),
                vec![Column::from(Series::new("y".into(), targets.as_slice()))],
            )
            .unwrap();
            let mut enc = LeaveOneOutEncoder::new().alpha(0.0);
            enc.fit(x.clone(), y).unwrap();
            let loo: Vec<f64> = enc
                .transform(x)
                .unwrap()
                .column("cat")
                .unwrap()
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect();
            for (own, got) in targets.iter().zip(&loo) {
                // The other four targets sum to `1.0 - own`.
                assert_relative_eq!(*got, (1.0 - own) / 4.0, epsilon = 0.0, max_relative = 1e-12);
            }
        }

        // The negative unit and a third level of cancellation behave the same.
        for (targets, expected) in [
            (
                vec![-1e300_f64, -1e100, -1.0, 1e100, 1e300],
                vec![-0.2, -0.2],
            ),
            (
                vec![-1e300_f64, 1e300, -1e100, 1e100, -1.0],
                vec![-0.2, -0.2],
            ),
            (
                vec![1e300_f64, 1e200, 1e100, 1.0, -1e100, -1e200, -1e300],
                vec![1.0 / 7.0, 1.0 / 7.0],
            ),
            (
                vec![1e300_f64, -1e300, 1e200, -1e200, 1e100, -1e100, 1.0],
                vec![1.0 / 7.0, 1.0 / 7.0],
            ),
        ] {
            assert_eq!(encode_unseen(&targets), expected, "order {targets:?}");
        }
    }
}
