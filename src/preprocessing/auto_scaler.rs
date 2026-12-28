//! Automatic per-column scaling strategy selection.
//!
//! [`AutoScaler`] inspects the statistical shape of every `Float64` column at
//! fit time and delegates each column to the scaler that best matches it,
//! instead of making the caller choose between [`StandardScaler`],
//! [`MinMaxScaler`], [`RobustScaler`], [`MaxAbsScaler`] and
//! [`PowerTransformer`] by hand.
//!
//! Columns of other dtypes, and `Float64` columns with no usable value, are
//! passed through unchanged.
//!
//! [`StandardScaler`]: crate::preprocessing::scaler::StandardScaler
//! [`MinMaxScaler`]: crate::preprocessing::scaler::MinMaxScaler
//! [`RobustScaler`]: crate::preprocessing::scaler::RobustScaler
//! [`MaxAbsScaler`]: crate::preprocessing::max_abs_scaler::MaxAbsScaler
//! [`PowerTransformer`]: crate::preprocessing::power_transformer::PowerTransformer

use crate::traits::output_names::fitted_state;
use crate::util::{
    copy_sort_keys, f64_column, from_sort_key, has_finite_value, interpolate_ranks, joined_names,
    map_columns, require_f64_columns,
};
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::max_abs_scaler::MaxAbsScaler;
use super::power_transformer::PowerTransformer;
use super::scaler::{MinMaxScaler, RobustScaler, StandardScaler};
use crate::pipeline::DataFrameTransformer;
use crate::pipeline::column_transformer::{ColumnTransformer, Remainder};
use crate::traits::FeatureNamesOut;
use crate::traits::{Error, Fit, Result, Transform};

/// Fraction of exact zeros above which a column counts as sparse.
const SPARSE_ZERO_FRACTION: f64 = 0.5;
/// `max(|x - median|) / IQR` above which the column counts as outlier-heavy.
const OUTLIER_SEVERITY: f64 = 10.0;
/// `|skewness|` above which the column counts as skewed.
const SKEW_THRESHOLD: f64 = 1.0;
/// Non-excess (raw) kurtosis below which the distribution counts as
/// flat/bounded. Gaussian data has raw kurtosis 3.0 and a uniform distribution
/// 1.8, so 2.0 separates the thin-tailed shapes.
const FLAT_KURTOSIS: f64 = 2.0;

/// Fewest cells worth trying a delegate on over the rayon pool.
#[cfg(feature = "parallel")]
const MIN_PARALLEL_CELLS: usize = 1024;
/// The cells of the columns resolved at once, unless one alone has more. A
/// delegate holds a few numbers of scratch space per cell while it fits.
#[cfg(feature = "parallel")]
const MAX_CELLS_AT_ONCE: usize = 1 << 26;

/// Scaling strategy applied to a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalingStrategy {
    /// Pick a strategy per column from the column's own statistics.
    Auto,
    /// [`StandardScaler`].
    Standard,
    /// [`MinMaxScaler`].
    MinMax,
    /// [`RobustScaler`].
    Robust,
    /// [`MaxAbsScaler`].
    MaxAbs,
    /// [`PowerTransformer`].
    Power,
}

/// Automatically chooses a scaling strategy per `Float64` column.
///
/// At fit time every `Float64` column is inspected and handed to the scaler
/// that matches its distribution. Columns delegated to the same scaler are
/// scaled together; all other columns (non-`Float64`, and `Float64` columns
/// with no finite value) pass through untouched.
///
/// With the `parallel` cargo feature, `fit` inspects the columns of a large
/// frame on the rayon thread pool. The result is identical.
///
/// # Output layout
///
/// Delegation runs through a [`ColumnTransformer`] with
/// [`Remainder::Passthrough`], so output columns come out **grouped by the
/// scaler that was chosen, with the pass-through remainder last** — not in the
/// input order. Column names are preserved, so select by name rather than by
/// position when the order matters.
///
/// # Fallback
///
/// A delegate the heuristic picked can still reject the column: a right-skewed
/// column can select [`PowerTransformer`] when the power transform collapses it
/// to a constant, rounding can leave [`RobustScaler`] with a zero IQR, and
/// dividing by a tiny IQR can overflow on far outliers.
/// Such columns are re-delegated to [`RobustScaler`] (from Power), and to
/// [`StandardScaler`] if it has no usable IQR either, rather than failing the
/// whole `fit`.
/// [`AutoScaler::chosen_name`] and [`AutoScaler::column_types`] report the
/// scalers actually applied.
///
/// The fallback applies to the heuristic only. A strategy forced through
/// [`AutoScaler::strategy`] is used as-is, so a delegate that rejects a column
/// surfaces its own error rather than being silently swapped out.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::auto_scaler::AutoScaler;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut scaler = AutoScaler::new();
/// scaler.fit(df.clone())?;
/// let scaled = scaler.transform(df)?;
/// assert_eq!(scaled.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct AutoScaler {
    fitted: bool,
    strategy: ScalingStrategy,
    chosen: Option<Box<dyn DataFrameTransformer>>,
    chosen_name: Option<String>,
    column_types: Option<Vec<(String, ScalingStrategy)>>,
}

impl AutoScaler {
    /// Create a new `AutoScaler` with the heuristic (`ScalingStrategy::Auto`).
    pub fn new() -> Self {
        Self {
            fitted: false,
            strategy: ScalingStrategy::Auto,
            chosen: None,
            chosen_name: None,
            column_types: None,
        }
    }

    /// Force one strategy for every `Float64` column instead of using the
    /// heuristic (default: [`ScalingStrategy::Auto`]).
    ///
    /// The strategy is passed to the delegate as-is: it is not re-checked
    /// against the column's distribution, so forcing a scaler that rejects the
    /// data (e.g. a constant column under `MinMax`) surfaces that scaler's own
    /// `fit` error.
    ///
    /// Changing the strategy after `fit` requires a re-`fit`: the fitted plan is
    /// cleared here so a stale selection cannot be reused.
    pub fn strategy(mut self, s: ScalingStrategy) -> Self {
        self.strategy = s;
        self.fitted = false;
        self.chosen = None;
        self.chosen_name = None;
        self.column_types = None;
        self
    }

    /// The strategy chosen for each scaled column, in the frame order the
    /// columns were inspected. The strategies are the ones actually applied,
    /// so a `Power` column the transform rejected shows its fallback here.
    /// Columns the heuristic left alone (non-`Float64`, and `Float64` with no
    /// finite value) are not listed.
    pub fn column_types(&self) -> Option<&[(String, ScalingStrategy)]> {
        self.column_types.as_deref()
    }

    /// Name of the scaler(s) selected during `fit`, e.g. `"StandardScaler"` or
    /// `"StandardScaler+RobustScaler"` for a mixed selection.
    pub fn chosen_name(&self) -> Option<&str> {
        self.chosen_name.as_deref()
    }
}

impl Default for AutoScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for AutoScaler {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset first so a failed re-fit cannot leave a stale plan usable by a
        // later transform.
        self.fitted = false;
        self.chosen = None;
        self.chosen_name = None;
        self.column_types = None;

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "AutoScaler.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }

        let col_names = require_f64_columns(&x, "AutoScaler")?;

        let columns = col_names
            .iter()
            .map(|name| f64_column(&x, name, "AutoScaler", "fit"))
            .collect::<Result<Vec<_>>>()?;

        // `None` for a Float64 column with no finite value (all-null or
        // NaN/Inf-only). No delegate can scale it, so it is left out and
        // passes through unchanged.
        let strategies = map_columns(&columns, |ca, keys| {
            Ok(if self.strategy == ScalingStrategy::Auto {
                choose_strategy(ca, keys)
            } else {
                has_finite_value(ca).then_some(self.strategy)
            })
        })?;
        // The columns that get a scaler, in frame order.
        let chosen: Vec<(&Float64Chunked, ScalingStrategy)> = columns
            .into_iter()
            .zip(strategies)
            .filter_map(|(ca, strategy)| Some((ca, strategy?)))
            .collect();

        // A heuristic choice can still be rejected by its scaler, so those
        // that can be are resolved column by column, and healthy siblings keep
        // theirs.
        //
        // A forced `ScalingStrategy` is left alone: the caller asked for that
        // scaler on every column, so the delegate's own rejection is reported
        // rather than silently overridden.
        let delegates = if self.strategy == ScalingStrategy::Auto {
            resolve_delegates(&chosen)
        } else {
            chosen.iter().map(|&(_, s)| Delegate::Unfitted(s)).collect()
        };
        let applied: Vec<(String, ScalingStrategy)> = chosen
            .iter()
            .zip(&delegates)
            .map(|((ca, _), delegate)| (ca.name().to_string(), delegate.strategy()))
            .collect();

        // Delegation goes through `ColumnTransformer`: one scaler per strategy
        // subset, and `Remainder::Passthrough` keeps the columns this scaler
        // left alone (non-Float64, and Float64 with no finite value). Output
        // columns therefore come out grouped by scaler, with the remainder
        // last.
        let composite = fit_plan(&applied, delegates, &x)?;

        self.chosen_name = joined_names(applied.iter().map(|(_, s)| strategy_name(*s)));
        self.column_types = Some(applied);
        self.chosen = Some(Box::new(composite));
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for AutoScaler {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let chosen = fitted_state(self.fitted, self.chosen.as_ref(), "AutoScaler", "transform")?;
        chosen.transform(x)
    }
}

/// Pick a strategy from the statistics of the column's non-null, finite values,
/// or `None` when it has none. `keys` is scratch space.
///
/// The checks are ordered most-specific-first: sparse columns keep their zeros
/// under a max-abs scale, constant columns go to the only delegate that
/// tolerates zero variance, heavy-tailed outliers go to the IQR-based scaler,
/// skewed columns are normalized by the power transform, and flat low-kurtosis
/// ranges are mapped linearly to `[0, 1]`. Everything else — including
/// near-Gaussian and thin-tailed data — falls back to the z-score scaler.
///
/// Like the scalers themselves, the checks are exact rather than compared with a
/// fixed threshold, so the units of the data do not change the choice: a column
/// is constant when its minimum equals its maximum, and the outlier test is
/// skipped only when the IQR is zero. A column containing a `±Inf` never selects `MinMax`,
/// whose fitted range collapses on it.
fn choose_strategy(ca: &Float64Chunked, keys: &mut Vec<i64>) -> Option<ScalingStrategy> {
    copy_sort_keys(ca, f64::is_finite, keys);
    let first = from_sort_key(*keys.first()?);
    let vals = || keys.iter().map(|&key| from_sort_key(key));
    let n = keys.len() as f64;

    let zeros = vals().filter(|v| *v == 0.0).count() as f64;
    if zeros / n > SPARSE_ZERO_FRACTION {
        return Some(ScalingStrategy::MaxAbs);
    }

    // Not the variance: rounding can leave a constant column with a small
    // nonzero one.
    if vals().all(|v| v == first) {
        return Some(ScalingStrategy::MaxAbs);
    }

    // The sums run in row order, since another order rounds differently.
    let mean = vals().sum::<f64>() / n;
    let variance = vals().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    if variance == 0.0 || !variance.is_finite() {
        // Magnitudes small or large enough to underflow or overflow the second
        // moment make the moment-based tests meaningless (skew and kurtosis
        // come out `NaN`), and `StandardScaler` rejects such a column. MaxAbs
        // only divides by `max|x|`, which stays finite and nonzero here, so it
        // is the one scale-safe choice.
        return Some(ScalingStrategy::MaxAbs);
    }

    // Standardize before raising to powers so the moments stay finite when
    // raw third and fourth powers would overflow.
    let std_dev = variance.sqrt();
    let (mut skew, mut kurtosis) = (0.0, 0.0);
    for v in vals() {
        let z = (v - mean) / std_dev;
        skew += z.powi(3);
        kurtosis += z.powi(4);
    }
    skew /= n;
    kurtosis /= n;

    // Last, because the selection reorders the values.
    if outlier_severity(keys).is_some_and(|severity| severity > OUTLIER_SEVERITY) {
        return Some(ScalingStrategy::Robust);
    }
    if skew.is_finite() && skew.abs() > SKEW_THRESHOLD {
        return Some(ScalingStrategy::Power);
    }
    // `MinMaxScaler` derives its min/max from non-NaN values only, so a single
    // `±Inf` makes its fitted range collapse and every value map to NaN or 0.
    // No other delegate has that weakness. A plain `NaN` is harmless here.
    let has_infinite = || {
        ca.downcast_iter()
            .any(|arr| arr.non_null_values_iter().any(f64::is_infinite))
    };
    if kurtosis.is_finite() && kurtosis < FLAT_KURTOSIS && !has_infinite() {
        return Some(ScalingStrategy::MinMax);
    }
    Some(ScalingStrategy::Standard)
}

/// `max(|x - median|) / IQR` of the nonempty values with the given sort keys,
/// or `None` when the IQR is zero. Reorders `keys`.
fn outlier_severity(keys: &mut [i64]) -> Option<f64> {
    let last = (keys.len() - 1) as f64;
    let [q1, median, q3] = interpolate_ranks(keys, [0.25 * last, 0.5 * last, 0.75 * last]);
    let iqr = q3 - q1;
    if iqr > 0.0 {
        // Rounding keeps the order, so an extreme value is the farthest.
        let farthest = [keys.iter().min(), keys.iter().max()]
            .into_iter()
            .flatten()
            .map(|&key| (from_sort_key(key) - median).abs())
            .fold(0.0, f64::max);
        Some(farthest / iqr)
    } else {
        None
    }
}

/// Human-readable name of a strategy, matching the scaler type it selects.
fn strategy_name(s: ScalingStrategy) -> &'static str {
    match s {
        ScalingStrategy::Auto => "Auto",
        ScalingStrategy::Standard => "StandardScaler",
        ScalingStrategy::MinMax => "MinMaxScaler",
        ScalingStrategy::Robust => "RobustScaler",
        ScalingStrategy::MaxAbs => "MaxAbsScaler",
        ScalingStrategy::Power => "PowerTransformer",
    }
}

/// Instantiate the scaler for a concrete strategy. `Auto` has no scaler of its
/// own — it is resolved per column before this is called.
fn make_scaler(s: ScalingStrategy) -> Option<Box<dyn DataFrameTransformer>> {
    match s {
        ScalingStrategy::Auto => None,
        ScalingStrategy::Standard => Some(Box::new(StandardScaler::new())),
        ScalingStrategy::MinMax => Some(Box::new(MinMaxScaler::new())),
        ScalingStrategy::Robust => Some(Box::new(RobustScaler::new())),
        ScalingStrategy::MaxAbs => Some(Box::new(MaxAbsScaler::new())),
        ScalingStrategy::Power => Some(Box::new(PowerTransformer::new())),
    }
}

/// The scaler a column is delegated to.
enum Delegate {
    /// Fitted together with the other columns of the same strategy.
    Unfitted(ScalingStrategy),
    /// Fitted on this column alone, to know that it accepts the column.
    Robust(RobustScaler),
    /// As `Robust`.
    Power(PowerTransformer),
}

impl Delegate {
    fn strategy(&self) -> ScalingStrategy {
        match self {
            Self::Unfitted(strategy) => *strategy,
            Self::Robust(_) => ScalingStrategy::Robust,
            Self::Power(_) => ScalingStrategy::Power,
        }
    }
}

/// [`resolve_delegate`] for each column.
fn resolve_delegates(chosen: &[(&Float64Chunked, ScalingStrategy)]) -> Vec<Delegate> {
    #[cfg(feature = "parallel")]
    {
        let rows = chosen.first().map_or(0, |(ca, _)| ca.len()).max(1);
        let tried = chosen
            .iter()
            .filter(|(_, s)| matches!(s, ScalingStrategy::Robust | ScalingStrategy::Power))
            .count();
        if tried > 1 && rows.saturating_mul(tried) >= MIN_PARALLEL_CELLS {
            return chosen
                .chunks((MAX_CELLS_AT_ONCE / rows).max(1))
                .flat_map(|group| {
                    let group = group.par_iter();
                    group
                        .map(|&(ca, strategy)| resolve_delegate(ca, strategy))
                        .collect::<Vec<_>>()
                })
                .collect();
        }
    }
    chosen
        .iter()
        .map(|&(ca, strategy)| resolve_delegate(ca, strategy))
        .collect()
}

/// The scaler for a column the heuristic chose `strategy` for, or its fallback.
///
/// A column can be rejected by a Power transform that cannot be standardized,
/// or by Robust when the IQR rounds to zero in `RobustScaler`'s own quantiles
/// or is so small that the outliers overflow. Power falls back to Robust, and
/// Robust to Standard.
fn resolve_delegate(ca: &Float64Chunked, strategy: ScalingStrategy) -> Delegate {
    if strategy == ScalingStrategy::Power {
        if let Some(scaler) = fit_alone(PowerTransformer::new(), ca) {
            return Delegate::Power(scaler);
        }
    } else if strategy != ScalingStrategy::Robust {
        return Delegate::Unfitted(strategy);
    }
    match fit_alone(RobustScaler::new(), ca) {
        Some(scaler) => Delegate::Robust(scaler),
        None => Delegate::Unfitted(ScalingStrategy::Standard),
    }
}

/// `scaler` fitted on the column `ca`, if it can both fit and transform it.
fn fit_alone<T: DataFrameTransformer>(mut scaler: T, ca: &Float64Chunked) -> Option<T> {
    let column = DataFrame::new(ca.len(), vec![ca.clone().into_column()]).ok()?;
    scaler.fit(column.clone()).ok()?;
    scaler.transform(column).ok()?;
    Some(scaler)
}

/// A scaler that is already fitted on the columns [`fit_plan`] gives it.
struct Fitted<T>(T);

impl<T> Fit<DataFrame> for Fitted<T> {
    type Output = ();

    fn fit(&mut self, _: DataFrame) -> Result<()> {
        Ok(())
    }
}

impl<T: DataFrameTransformer> Transform<DataFrame> for Fitted<T> {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        self.0.transform(x)
    }

    fn transform_batch(&self, x: DataFrame) -> Result<DataFrame> {
        self.0.transform_batch(x)
    }
}

impl<T: FeatureNamesOut> FeatureNamesOut for Fitted<T> {
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        self.0.feature_names_out(input_columns)
    }
}

/// Group a per-column plan by strategy, build the delegating
/// [`ColumnTransformer`], and fit it.
///
/// One scaler per distinct strategy, each bound to the columns that chose it,
/// plus [`Remainder::Passthrough`] for the columns `AutoScaler` leaves alone.
/// The `delegates` of the plan that are already fitted are not fitted again.
fn fit_plan(
    plan: &[(String, ScalingStrategy)],
    delegates: Vec<Delegate>,
    x: &DataFrame,
) -> Result<ColumnTransformer> {
    let mut robust = None;
    let mut power = None;
    for delegate in delegates {
        match delegate {
            Delegate::Unfitted(_) => {}
            Delegate::Robust(s) => robust.get_or_insert_with(RobustScaler::new).absorb(s),
            Delegate::Power(s) => power.get_or_insert_with(PowerTransformer::new).absorb(s),
        }
    }

    let mut entries: Vec<(String, Box<dyn DataFrameTransformer>, Vec<String>)> = Vec::new();
    for (name, strat) in plan {
        if let Some((_, _, cols)) = entries
            .iter_mut()
            .find(|(n, _, _)| n.as_str() == strategy_name(*strat))
        {
            cols.push(name.clone());
            continue;
        }
        let fitted: Option<Box<dyn DataFrameTransformer>> = match strat {
            ScalingStrategy::Robust => robust.take().map(|s| Box::new(Fitted(s)) as _),
            ScalingStrategy::Power => power.take().map(|s| Box::new(Fitted(s)) as _),
            _ => None,
        };
        if let Some(scaler) = fitted.or_else(|| make_scaler(*strat)) {
            entries.push((
                strategy_name(*strat).to_string(),
                scaler,
                vec![name.clone()],
            ));
        }
    }
    let mut composite = ColumnTransformer::new(entries, Remainder::Passthrough);
    composite.fit(x.clone())?;
    Ok(composite)
}

impl FeatureNamesOut for AutoScaler {
    /// Delegate to the fitted composite, which preserves the fitted column names.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let chosen = fitted_state(
            self.fitted,
            self.chosen.as_ref(),
            "AutoScaler",
            "feature_names_out",
        )?;
        chosen.feature_names_out(input_columns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn one_col(name: &str, vals: &[f64]) -> DataFrame {
        let col = Column::from(Series::new(name.into(), vals));
        DataFrame::new(vals.len(), vec![col]).unwrap()
    }

    /// The heuristic as first written, with a full sort for the quartiles.
    fn reference_strategy(ca: &Float64Chunked) -> Option<ScalingStrategy> {
        let vals: Vec<f64> = ca.iter().flatten().filter(|v| v.is_finite()).collect();
        let n = vals.len() as f64;
        if vals.is_empty() {
            return None;
        }
        let zeros = vals.iter().filter(|v| **v == 0.0).count() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let variance = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        if zeros / n > SPARSE_ZERO_FRACTION
            || vals.iter().all(|v| *v == vals[0])
            || variance == 0.0
            || !variance.is_finite()
        {
            return Some(ScalingStrategy::MaxAbs);
        }
        let mut sorted = vals.clone();
        sorted.sort_by(f64::total_cmp);
        let at = |p| crate::preprocessing::scaler::percentile_sorted(&sorted, p);
        let iqr = at(75.0) - at(25.0);
        let distances = vals.iter().map(|v| (v - at(50.0)).abs());
        if iqr > 0.0 && distances.fold(0.0, f64::max) / iqr > OUTLIER_SEVERITY {
            return Some(ScalingStrategy::Robust);
        }
        let moment = |power| {
            let terms = vals
                .iter()
                .map(|v| ((v - mean) / variance.sqrt()).powi(power));
            terms.sum::<f64>() / n
        };
        let has_infinite = ca.iter().flatten().any(f64::is_infinite);
        Some(if moment(3).abs() > SKEW_THRESHOLD {
            ScalingStrategy::Power
        } else if moment(4) < FLAT_KURTOSIS && !has_infinite {
            ScalingStrategy::MinMax
        } else {
            ScalingStrategy::Standard
        })
    }

    proptest::proptest! {
        /// The powers spread the values over every strategy. `ulps` puts the
        /// largest value of a fixed column around an outlier severity of 10.
        #[test]
        fn prop_strategy_matches_a_full_sort(
            picks in proptest::collection::vec((0usize..40, -1.0f64..1.0), 1..80),
            power in 0i32..8,
            split in 0usize..80,
            ulps in proptest::option::of(-2i64..3),
        ) {
            let special = [f64::NAN, f64::INFINITY, -0.0, 0.0, 1.0, -1.0];
            let mut cells: Vec<Option<f64>> = picks.iter().map(|&(i, v)| match i {
                0 => None,
                i => Some(special.get(i - 1).copied().unwrap_or(v.powi(power))),
            }).collect();
            if let Some(ulps) = ulps {
                // Quartiles 1 and 3, median 2.
                cells = [1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0].map(Some).to_vec();
                cells[7] = Some(f64::from_bits((22.0f64.to_bits() as i64 + ulps) as u64));
            }
            let (head, tail) = cells.split_at(split.min(cells.len()));
            let mut ca: Float64Chunked = head.iter().copied().collect();
            ca.append(&tail.iter().copied().collect()).unwrap();
            proptest::prop_assert_eq!(
                choose_strategy(&ca, &mut Vec::new()),
                reference_strategy(&ca)
            );
        }
    }

    /// The sums must run in row order. Another order rounds differently, which
    /// shows only on columns whose skewness is within rounding of its limit.
    #[test]
    fn test_strategy_at_the_skewness_limit_uses_row_order() {
        for n in 20..100_u32 {
            let column = |spread: f64| {
                let cells = (0..n).map(|i| (spread * f64::from(i * 7919 % 101) / 101.0).exp());
                Float64Chunked::from_vec("x".into(), cells.collect())
            };
            let is_power =
                |spread| reference_strategy(&column(spread)) == Some(ScalingStrategy::Power);
            let (mut below, mut above) = (0.1, 4.0);
            assert!(!is_power(below) && is_power(above), "{n} rows");
            for _ in 0..60 {
                let middle = below + (above - below) / 2.0;
                if is_power(middle) {
                    above = middle;
                } else {
                    below = middle;
                }
            }
            for spread in [below.next_down(), below, above, above.next_up()] {
                let ca = column(spread);
                let found = choose_strategy(&ca, &mut Vec::new());
                assert_eq!(found, reference_strategy(&ca), "{n} rows, {spread}");
            }
        }
    }

    /// The columns are resolved one by one, but transform as if one delegate
    /// had been fitted on all the columns that share a strategy.
    #[test]
    fn test_resolved_columns_transform_as_one_group() {
        let rows = 600;
        let columns = (0..12).map(|c| {
            let cells = (0..rows).map(|i| {
                let v = f64::from((i * 37 + c * 11) % 101) / 101.0 - 0.5;
                match c % 3 {
                    0 if i % 200 == 5 => 1e3 + f64::from(c),
                    1 => (4.0 * v + f64::from(c) / 10.0).exp(),
                    _ => v,
                }
            });
            Column::new(format!("x{c}").into(), cells.collect::<Vec<f64>>())
        });
        let df = DataFrame::new(rows as usize, columns.collect()).unwrap();
        let mut auto = AutoScaler::new();
        auto.fit(df.clone()).unwrap();
        let out = auto.transform(df.clone()).unwrap();
        for (c, delegate, scaler) in [
            (0, ScalingStrategy::Robust, "RobustScaler"),
            (1, ScalingStrategy::Power, "PowerTransformer"),
            (2, ScalingStrategy::MinMax, "MinMaxScaler"),
        ] {
            let names: Vec<String> = (c..12).step_by(3).map(|c| format!("x{c}")).collect();
            let types = auto.column_types().unwrap();
            for name in &names {
                assert!(types.contains(&(name.clone(), delegate)), "{name} {scaler}");
            }
            let mut group = make_scaler(delegate).unwrap();
            let subset = df.select(&names).unwrap();
            group.fit(subset.clone()).unwrap();
            let expected = group.transform(subset).unwrap();
            for name in &names {
                let bits = |df| f64_vals(df, name).into_iter().map(f64::to_bits);
                assert!(bits(&out).eq(bits(&expected)), "{name} {scaler}");
            }
        }
    }

    fn f64_vals(df: &DataFrame, name: &str) -> Vec<f64> {
        df.column(name)
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect()
    }

    #[test]
    fn test_zeros_column_chooses_max_abs() {
        let df = one_col("x", &[0.0, 0.0, 0.0, 0.0, 1.0]);
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("MaxAbsScaler"));
        let out = s.transform(df).unwrap();
        // MaxAbsScaler passes an all-but-one-zero column through by its max abs
        // value: zeros stay zero.
        assert_eq!(f64_vals(&out, "x")[0], 0.0);
    }

    #[test]
    fn test_all_zero_column_chooses_max_abs() {
        let df = one_col("x", &[0.0, 0.0, 0.0]);
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("MaxAbsScaler"));
        let out = s.transform(df).unwrap();
        assert_eq!(f64_vals(&out, "x"), vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_constant_column_chooses_max_abs() {
        let df = one_col("x", &[5.0, 5.0, 5.0, 5.0]);
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        // MaxAbs is the only delegate the heuristic can hand a zero-variance
        // column to.
        assert_eq!(s.chosen_name(), Some("MaxAbsScaler"));
        s.transform(df).unwrap();
    }

    #[test]
    fn test_outliers_choose_robust() {
        let df = one_col("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 100.0]);
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("RobustScaler"));
        let out = s.transform(df).unwrap();
        // (100 - median 3.5) / IQR 2.5
        assert_relative_eq!(f64_vals(&out, "x")[5], 38.6);
    }

    #[test]
    fn test_iqr_rounding_to_zero_falls_back_to_standard() {
        // The IQR is one rounding step here, and zero in `RobustScaler`.
        let df = one_col(
            "x",
            &[
                0.29999999999999993,
                0.29999999999999993,
                0.3,
                0.3,
                0.3,
                0.3,
                0.3,
                0.30000000000009996,
            ],
        );
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("StandardScaler"));
        s.transform(df).unwrap();
    }

    #[test]
    fn test_robust_overflow_falls_back_to_standard() {
        // RobustScaler accepts the tiny IQR, but the outliers divided by it
        // overflow.
        let df = one_col(
            "x",
            &[
                -1e150, -3e-200, -2e-200, -1e-200, 1e-200, 2e-200, 3e-200, 1e150,
            ],
        );
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("StandardScaler"));
        s.transform(df).unwrap();
    }

    #[test]
    fn test_skewed_column_chooses_power() {
        let df = one_col("x", &[0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]);
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("PowerTransformer"));
        s.transform(df).unwrap();
    }

    #[test]
    fn test_normal_like_chooses_standard() {
        let df = one_col(
            "x",
            &[
                -1.8, -1.2, -0.9, -0.6, -0.3, -0.1, 0.0, 0.1, 0.3, 0.6, 0.9, 1.2, 1.8,
            ],
        );
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("StandardScaler"));
        let out = s.transform(df).unwrap();
        // Z-scored: mean 0.
        let vals = f64_vals(&out, "x");
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        assert_relative_eq!(mean, 0.0, epsilon = 1e-9);
    }

    #[test]
    fn test_bounded_flat_chooses_minmax() {
        let df = one_col(
            "x",
            &[0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
        );
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("MinMaxScaler"));
        let out = s.transform(df).unwrap();
        let vals = f64_vals(&out, "x");
        assert_relative_eq!(vals[0], 0.0);
        assert_relative_eq!(vals[9], 1.0);
    }

    #[test]
    fn test_flat_distribution_keeps_minmax_after_rescaling() {
        for magnitude in [1.0, 1e100] {
            let df = one_col("x", &[-magnitude, magnitude, -magnitude, magnitude]);
            let mut scaler = AutoScaler::new();
            scaler.fit(df.clone()).unwrap();
            assert_eq!(
                scaler.column_types().unwrap()[0].1,
                ScalingStrategy::MinMax,
                "strategy changed for magnitude {magnitude:e}"
            );
            let out = scaler.transform(df).unwrap();
            assert_eq!(f64_vals(&out, "x"), vec![0.0, 1.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn test_non_negative_flat_chooses_minmax() {
        // Skew-free non-negative data with thin tails (kurtosis < 2) maps
        // linearly onto [0, 1].
        let df = one_col(
            "x",
            &[
                0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 3.2, 3.5, 3.7, 3.9,
            ],
        );
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        let out = s.transform(df).unwrap();
        let vals = f64_vals(&out, "x");
        assert_eq!(s.chosen_name(), Some("MinMaxScaler"));
        assert_relative_eq!(vals[0], 0.0);
        assert_relative_eq!(vals[12], 1.0);
    }

    #[test]
    fn test_mixed_strategies_build_composite() {
        let a = Column::from(Series::new(
            "a".into(),
            &[-1.8f64, -1.2, -0.9, -0.6, -0.3, -0.1],
        ));
        let b = Column::from(Series::new(
            "b".into(),
            &[1.0f64, 2.0, 3.0, 4.0, 5.0, 100.0],
        ));
        let df = DataFrame::new(6, vec![a, b]).unwrap();
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        let types = s.column_types().unwrap();
        assert_eq!(types[0].1, ScalingStrategy::Standard);
        assert_eq!(types[1].1, ScalingStrategy::Robust);
        assert_eq!(s.chosen_name(), Some("StandardScaler+RobustScaler"));
        let out = s.transform(df).unwrap();
        assert_eq!(out.width(), 2);
        assert_relative_eq!(f64_vals(&out, "b")[5], 38.6);
    }

    #[test]
    fn test_strategy_override_forces_selection() {
        let df = one_col("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 100.0]);
        let mut s = AutoScaler::new().strategy(ScalingStrategy::MinMax);
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("MinMaxScaler"));
        let out = s.transform(df).unwrap();
        assert_relative_eq!(f64_vals(&out, "x")[5], 1.0);
    }

    #[test]
    fn test_transform_before_fit_errors() {
        let df = one_col("x", &[1.0, 2.0, 3.0]);
        let s = AutoScaler::new();
        assert!(matches!(s.transform(df), Err(Error::NotFitted(_))));
    }

    #[test]
    fn test_empty_input_errors() {
        let df = DataFrame::empty();
        let mut s = AutoScaler::new();
        assert!(matches!(s.fit(df), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn test_no_f64_columns_errors() {
        let col = Column::from(Series::new("s".into(), &["a", "b"]));
        let df = DataFrame::new(2, vec![col]).unwrap();
        let mut s = AutoScaler::new();
        assert!(matches!(s.fit(df), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn test_all_null_column_passes_through() {
        let col = Column::from(Series::new("x".into(), &[None::<f64>, None, None]));
        let df = DataFrame::new(3, vec![col]).unwrap();
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), None);
        let out = s.transform(df).unwrap();
        assert_eq!(out.column("x").unwrap().null_count(), 3);
    }

    #[test]
    fn test_non_f64_columns_passed_through() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0]));
        let s = Column::from(Series::new("s".into(), &["a", "b", "c"]));
        let df = DataFrame::new(3, vec![x, s]).unwrap();
        let mut scaler = AutoScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        assert_eq!(out.width(), 2);
        assert_eq!(out.column("s").unwrap().dtype(), &DataType::String);
    }

    #[test]
    fn test_output_grouped_by_scaler_with_remainder_last() {
        // Input order is std, outlier-heavy, std, pass-through. Both standard
        // columns group together ahead of the robust one, so the output is
        // reordered (["a", "c", "b", "s"]) rather than following the input.
        let a = Column::from(Series::new(
            "a".into(),
            &[-1.8f64, -1.2, -0.9, -0.6, -0.3, -0.1],
        ));
        let b = Column::from(Series::new(
            "b".into(),
            &[1.0f64, 2.0, 3.0, 4.0, 5.0, 100.0],
        ));
        let c = Column::from(Series::new("c".into(), &[1.0f64, 2.0, 2.5, 3.0, 3.5, 4.0]));
        let s = Column::from(Series::new("s".into(), &["x", "y", "z", "x", "y", "z"]));
        let df = DataFrame::new(6, vec![a, b, c, s]).unwrap();
        let mut scaler = AutoScaler::new();
        scaler.fit(df.clone()).unwrap();
        assert_eq!(scaler.chosen_name(), Some("StandardScaler+RobustScaler"));
        let out = scaler.transform(df).unwrap();
        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|n| n.to_string())
            .collect();
        assert_eq!(names, vec!["a", "c", "b", "s"]);
    }

    #[test]
    fn test_non_finite_column_avoids_minmax() {
        // The finite subset [1, 2, 3] looks flat enough for MinMaxScaler, but
        // MinMax would derive max = +Inf and emit NaN for every row, so a
        // column carrying a non-finite value falls through to StandardScaler.
        let df = one_col("x", &[1.0, 2.0, 3.0, f64::INFINITY]);
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("StandardScaler"));
        let out = s.transform(df).unwrap();
        // MinMaxScaler would have derived max = +Inf and emitted NaN for every
        // row; the z-score scaler keeps the finite rows finite.
        let vals = f64_vals(&out, "x");
        assert!(vals[..3].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_all_infinite_column_passes_through() {
        let col = Column::from(Series::new(
            "x".into(),
            &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN],
        ));
        let df = DataFrame::new(3, vec![col]).unwrap();
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), None);
        let out = s.transform(df).unwrap();
        assert_eq!(out.height(), 3);
        assert_eq!(out.width(), 1);
    }

    #[test]
    fn test_nan_column_with_finite_values_scales() {
        // NaN is dropped from the statistics; a normal-like column with one
        // NaN still z-scores. NaN is a float value, not a null, so it is
        // carried through the scaling arithmetic unchanged.
        let col = Column::from(Series::new(
            "x".into(),
            &[
                -1.8f64,
                -1.2,
                -0.9,
                -0.6,
                -0.3,
                -0.1,
                0.1,
                0.3,
                0.6,
                0.9,
                1.2,
                1.8,
                f64::NAN,
            ],
        ));
        let df = DataFrame::new(13, vec![col]).unwrap();
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("StandardScaler"));
        let out = s.transform(df).unwrap();
        assert_eq!(out.height(), 13);
        // NaN is a float value, not a null, so it survives as a non-finite entry.
        let vals = f64_vals(&out, "x");
        assert_eq!(vals.len(), 13);
        assert_eq!(vals.iter().filter(|v| v.is_finite()).count(), 12);
    }

    #[test]
    fn test_strategy_change_after_fit_requires_refit() {
        let df = one_col("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 100.0]);
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        let mut s = s.strategy(ScalingStrategy::MinMax);
        assert!(matches!(s.transform(df.clone()), Err(Error::NotFitted(_))));
        s.fit(df).unwrap();
        assert_eq!(s.chosen_name(), Some("MinMaxScaler"));
    }

    #[test]
    fn test_power_rejected_column_falls_back() {
        // Near-constant data with one high value is right-skewed enough for the
        // power transform, which then collapses the column to a constant and
        // rejects it. `fit` must re-delegate instead of failing. The column's
        // IQR is zero too, so the IQR-based fallback is rejected as well and
        // the z-score scaler takes it.
        let df = one_col("x", &[1000.0, 1000.0, 1000.0, 1000.0, 1262.0]);
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("StandardScaler"));
        let out = s.transform(df).unwrap();
        assert_eq!(out.height(), 5);
        assert!(f64_vals(&out, "x").iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_skewed_column_falls_back_when_power_statistics_overflow() {
        let mut scaler = AutoScaler::new();
        for magnitude in [1.0, 1e100] {
            let df = one_col(
                "x",
                &[-magnitude, -magnitude, -magnitude, -magnitude, magnitude],
            );
            scaler.fit(df.clone()).unwrap();
            assert_eq!(
                scaler.chosen_name(),
                Some("PowerTransformer"),
                "magnitude {magnitude:e}"
            );
            let out = scaler.transform(df).unwrap();
            assert!(f64_vals(&out, "x").iter().all(|v| v.is_finite()));
        }

        let large = one_col("x", &[-1e150, -1e150, -1e150, -1e150, 1e150]);
        scaler.fit(large.clone()).unwrap();
        let out = scaler.transform(large).unwrap();
        assert_eq!(scaler.chosen_name(), Some("StandardScaler"));
        let values = f64_vals(&out, "x");
        let expected = [-0.5, -0.5, -0.5, -0.5, 2.0];
        assert_eq!(values.len(), expected.len());
        for (value, expected) in values.into_iter().zip(expected) {
            assert_relative_eq!(value, expected, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_failed_refit_leaves_scaler_unfitted() {
        let good = one_col("x", &[1.0, 2.0, 3.0]);
        let mut s = AutoScaler::new();
        s.fit(good.clone()).unwrap();
        assert!(s.fit(DataFrame::empty()).is_err());
        assert!(matches!(s.transform(good), Err(Error::NotFitted(_))));
        assert_eq!(s.chosen_name(), None);
    }

    #[test]
    fn test_small_finite_column_chooses_minmax() {
        // Counterfactual for the non-finite guard: the same finite values that
        // go to MinMaxScaler when the column carries no Inf.
        let df = one_col("x", &[1.0, 2.0, 3.0]);
        let mut s = AutoScaler::new();
        s.fit(df).unwrap();
        assert_eq!(s.chosen_name(), Some("MinMaxScaler"));
    }

    #[test]
    fn test_choice_does_not_depend_on_the_units() {
        let normal: Vec<f64> = vec![
            -2.0, -1.3, -0.9, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.9, 1.3, 2.0,
        ];
        let mut outlier = normal.clone();
        outlier.push(500.0);
        let skewed = vec![1.0, 1.1, 1.3, 1.6, 2.0, 2.7, 3.8, 5.5, 8.0, 12.0];
        let flat: Vec<f64> = (1..=20).map(f64::from).collect();
        let constant = vec![3.0; 7];
        for (vals, expected) in [
            (normal, ScalingStrategy::Standard),
            (outlier, ScalingStrategy::Robust),
            (skewed, ScalingStrategy::Power),
            (flat, ScalingStrategy::MinMax),
            (constant, ScalingStrategy::MaxAbs),
        ] {
            for scale in [1e-100, 1e-13, 1e-6, 1.0, 1e6, 1e13, 1e100] {
                let scaled: Vec<f64> = vals.iter().map(|v| v * scale).collect();
                assert_eq!(
                    choose_strategy(&Float64Chunked::from_vec("x".into(), scaled), &mut vec![]),
                    Some(expected),
                    "scale {scale:e}, data {vals:?}"
                );
            }
        }
    }

    #[test]
    fn test_underflowing_variance_chooses_max_abs() {
        let df = one_col("x", &[1e-300, 2e-300, 3e-300]);
        let mut s = AutoScaler::new();
        s.fit(df).unwrap();
        assert_eq!(s.chosen_name(), Some("MaxAbsScaler"));
    }

    #[test]
    fn test_huge_magnitudes_stay_finite() {
        // The second moment overflows to Inf, which would make skew/kurtosis
        // NaN and silently fall through to StandardScaler's std = Inf.
        let df = one_col("x", &[1e307, 1.5e307, 1.7e307]);
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("MaxAbsScaler"));
        let out = s.transform(df).unwrap();
        assert!(f64_vals(&out, "x").iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_rejected_power_column_does_not_demote_healthy_sibling() {
        // One collapsing column makes PowerTransformer reject its group, but
        // only that column may leave `Power`: the healthy skewed column keeps
        // the transform it was chosen for.
        let a = Column::from(Series::new(
            "a".into(),
            &[0.5f64, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0],
        ));
        let b = Column::from(Series::new(
            "b".into(),
            &[
                1000.0f64, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1262.0,
            ],
        ));
        let df = DataFrame::new(10, vec![a, b]).unwrap();
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        let types = s.column_types().unwrap();
        assert_eq!(types[0], ("a".to_string(), ScalingStrategy::Power));
        assert_ne!(types[1].1, ScalingStrategy::Power);
        s.transform(df).unwrap();
    }

    #[test]
    fn test_forced_power_rejection_is_reported_not_overridden() {
        // An explicit strategy is the caller's call: a delegate that rejects the
        // column must surface its error instead of being swapped out.
        let df = one_col("x", &[1000.0, 1000.0, 1000.0, 1000.0, 1262.0]);
        let mut s = AutoScaler::new().strategy(ScalingStrategy::Power);
        assert!(s.fit(df).is_err());
    }

    #[test]
    fn test_nan_does_not_block_minmax() {
        // Only `±Inf` collapses MinMaxScaler's fitted range; MinMaxScaler skips
        // NaN, so a flat bounded column keeps its MinMax selection with a NaN
        // present.
        let col = Column::from(Series::new(
            "x".into(),
            &[
                0.0f64,
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
                f64::NAN,
            ],
        ));
        let df = DataFrame::new(11, vec![col]).unwrap();
        let mut s = AutoScaler::new();
        s.fit(df.clone()).unwrap();
        assert_eq!(s.chosen_name(), Some("MinMaxScaler"));
        s.transform(df).unwrap();
    }
}
