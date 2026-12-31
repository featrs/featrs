//! Supervised target encoding.
//!
//! [`TargetEncoder`] replaces categorical string values with the smoothed
//! mean of a supervised target variable, following scikit-learn's
//! `TargetEncoder` design. It is the only encoder in this crate that
//! implements [`FitSupervised`] (it needs the target `y` at fit time).
//!
//! With the `parallel` cargo feature, large frames are fitted one column per
//! task on the rayon thread pool. The output is the same.

use crate::streaming::string_columns::{StringColumns, target_values};
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_consistent, ensure_required_present, identity_names};
use crate::traits::streaming::FitPartial;
use crate::traits::{Error, FitSupervised, Result, Transform};
use crate::util::ColumnMap;
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use std::collections::HashMap;
use std::sync::Arc;

/// Encode categorical string values with the smoothed mean of a target.
///
/// For each fitted String column, every category is replaced by
///
/// ```text
/// encoded = (n * cat_mean + alpha * global_mean) / (n + alpha)
/// ```
///
/// where `n` is the number of training rows of that category, `cat_mean` is
/// its mean target value, `global_mean` is the mean of the whole target, and
/// `alpha` is the smoothing strength (default `1.0`). Higher `alpha` pulls
/// the encoding toward the global mean, which regularizes high-cardinality
/// categories and mitigates target leakage.
///
/// Note that the statistics are **not cross-fitted** (unlike scikit-learn's
/// `TargetEncoder.fit_transform`, which encodes training rows with
/// out-of-fold statistics): every encoding here is computed from the full
/// fit data, so transforming the same frame you fitted on still exposes
/// target information in the features. Fit on a training split only and
/// apply `transform` to validation or test folds.
///
/// # Behaviour
///
/// - Only `String` columns are encoded; non-string columns pass through the
///   output unchanged. The encoded columns keep their names and positions
///   but become `Float64`. String columns that were all-null or had no
///   usable target rows at fit time are skipped and pass through un-encoded,
///   as do String columns that only appear at transform time.
/// - Every fitted column must be present and `String`-typed in the transform
///   input; otherwise [`transform`](Transform::transform) returns
///   [`Error::InvalidInput`].
/// - Categories seen at [`transform`](Transform::transform) time but not
///   during [`fit`](FitSupervised::fit) are encoded as `global_mean`.
/// - Null category values are preserved as null.
/// - Rows whose target value is null or non-finite are excluded from the
///   category statistics and from `global_mean`, so a category observed only
///   with a null target falls back to `global_mean`. With alpha `0.0` (pure
///   category means) such categories are simply absent from the mapping and
///   consequently encode as `global_mean`.
/// - `alpha` must be finite and non-negative; `fit` returns
///   [`Error::InvalidInput`] otherwise.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::encoder_target::TargetEncoder;
/// use featrs::traits::{FitSupervised, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let cat = Column::from(Series::new("cat".into(), &["a", "b", "a"]));
/// let x = DataFrame::new(3, vec![cat])?;
/// let target = Column::from(Series::new("y".into(), &[1.0_f64, 0.0, 1.0]));
/// let y = DataFrame::new(3, vec![target])?;
///
/// let mut enc = TargetEncoder::new().alpha(1.0);
/// enc.fit(x.clone(), y)?;
/// let encoded = enc.transform(x)?;
/// assert_eq!(encoded.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TargetEncoder {
    fitted: bool,
    alpha: f64,
    column_names: Option<Vec<String>>,
    encodings: Option<Vec<CategoryMeans>>,
    global_mean: Option<f64>,
    /// Running statistics of a batched fit ([`FitPartial`]).
    #[cfg_attr(feature = "serde", serde(skip))]
    partial: Option<PartialFit>,
}

/// The running target statistics of a batched fit.
struct PartialFit {
    columns: StringColumns,
    /// The usable targets of every row.
    global: TargetStats,
    /// One entry per tracked column, in the same order.
    stats: Vec<CategoryStats>,
}

impl PartialFit {
    fn new(columns: StringColumns) -> Self {
        let names = columns.names().iter();
        let stats = names.map(|_| CategoryStats::default()).collect();
        Self {
            columns,
            global: TargetStats::default(),
            stats,
        }
    }
}

/// The categories of a column, each with its position in a list of statistics
/// or means. Uses Polars' string hasher, which is several times faster than
/// the standard one.
type CategoryIndex = PlHashMap<String, usize>;

/// The usable targets of each category of a column.
#[derive(Default)]
struct CategoryStats {
    /// Shared with the [`CategoryMeans`] of the last `finalize_fit`, so that
    /// finalizing does not copy every category.
    index: Arc<CategoryIndex>,
    stats: Vec<TargetStats>,
}

impl CategoryStats {
    /// Add the rows that hold a category and a usable target.
    fn add(&mut self, categories: &StringChunked, targets: &Float64Chunked, scale: f64) {
        // Copies the categories if fitted means still share them, so that
        // those never see a later batch. `partial_fit` drops them first.
        let index = Arc::make_mut(&mut self.index);
        for (category, target) in categories.iter().zip(targets.iter()) {
            let (Some(category), Some(target)) = (category, target) else {
                continue;
            };
            if !target.is_finite() {
                continue;
            }
            let position = *index.entry_ref(category).or_insert_with(|| {
                self.stats.push(TargetStats::default());
                self.stats.len() - 1
            });
            self.stats[position].push(target, scale);
        }
    }
}

/// The fitted encoding of each category of a column. Serialized as a map from
/// category to encoding.
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(from = "HashMap<String, f64, PlRandomState>"))]
struct CategoryMeans {
    index: Arc<CategoryIndex>,
    means: Vec<f64>,
}

impl CategoryMeans {
    fn get(&self, category: &str) -> Option<f64> {
        self.index.get(category).map(|&i| self.means[i])
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for CategoryMeans {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_map(self.index.iter().map(|(c, &i)| (c, self.means[i])))
    }
}

#[cfg(feature = "serde")]
impl From<HashMap<String, f64, PlRandomState>> for CategoryMeans {
    fn from(encodings: HashMap<String, f64, PlRandomState>) -> Self {
        let mut means = Vec::with_capacity(encodings.len());
        let index = encodings
            .into_iter()
            .enumerate()
            .map(|(i, (category, mean))| {
                means.push(mean);
                (category, i)
            })
            .collect();
        Self {
            index: Arc::new(index),
            means,
        }
    }
}

/// Below this many cells, handing the columns to rayon costs more than it saves.
#[cfg(feature = "parallel")]
const MIN_PARALLEL_CELLS: usize = 1 << 15;

/// Add the rows of each of `columns` to the statistics at the same position.
///
/// With the `parallel` feature, large batches run on the rayon pool. Each
/// column still adds its targets in row order, so the sums are the same.
fn add_rows(
    columns: &[&StringChunked],
    stats: &mut [CategoryStats],
    targets: &Float64Chunked,
    scale: f64,
) {
    #[cfg(feature = "parallel")]
    if columns.len() > 1 && columns.len().saturating_mul(targets.len()) >= MIN_PARALLEL_CELLS {
        let pairs = columns.par_iter().zip(stats);
        pairs.for_each(|(column, stats)| stats.add(column, targets, scale));
        return;
    }
    for (column, stats) in columns.iter().zip(stats) {
        stats.add(column, targets, scale);
    }
}

/// The non-null, finite targets, in row order.
fn usable_targets(targets: &Float64Chunked) -> impl Iterator<Item = f64> + '_ {
    targets.iter().flatten().filter(|v| v.is_finite())
}

/// The fitted column names, their category encodings, and the global mean.
type Encodings = (Vec<String>, Vec<CategoryMeans>, f64);

/// The unit the running sums of a batched fit are scaled by when a target is
/// too large to add without overflow. `fit` scales by twice the number of
/// rows rounded up to a power of two, which a stream cannot know, so a batched
/// fit scales by `2^64`: enough headroom for any row count.
const PARTIAL_SCALE: f64 = 18_446_744_073_709_551_616.0;

impl TargetEncoder {
    /// The columns `fit` encoded: skipped columns are left out.
    pub(crate) fn fitted_columns(&self) -> &[String] {
        self.column_names.as_deref().unwrap_or(&[])
    }

    /// The fitted mean of every usable target, `None` before `fit`.
    pub(crate) fn global_mean(&self) -> Option<f64> {
        self.global_mean
    }

    /// Create a new `TargetEncoder` with smoothing `alpha = 1.0`.
    ///
    /// The encoder must be fitted with [`fit`](FitSupervised::fit), which
    /// takes both the feature data and a single-column `Float64` target.
    pub fn new() -> Self {
        Self {
            fitted: false,
            alpha: 1.0,
            column_names: None,
            encodings: None,
            global_mean: None,
            partial: None,
        }
    }

    /// Set the smoothing strength (default: `1.0`).
    ///
    /// `alpha` must be finite and non-negative. Larger values pull every
    /// encoding closer to the global target mean; `0.0` disables smoothing
    /// (pure per-category means). Invalid values are rejected at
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
    }

    fn check_alpha(&self) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(Error::InvalidInput(format!(
                "TargetEncoder: invalid smoothing alpha {}. \
                 Alpha must be finite and >= 0.",
                self.alpha
            )));
        }
        Ok(())
    }

    /// Turn the global and per-category target statistics into the fitted
    /// parameters. `fit` reads them from the frame and `finalize_fit` from
    /// running statistics, so both apply the same checks. `who` names the
    /// caller in error messages.
    fn smoothed_encodings<'a>(
        &self,
        who: &str,
        scale: f64,
        global: &TargetStats,
        columns: impl Iterator<Item = (&'a str, &'a CategoryStats)>,
    ) -> Result<Encodings> {
        if global.count == 0 {
            return Err(Error::InvalidInput(format!(
                "{who}: target column contains no non-null, non-NaN values. \
                 Provide a target with at least one usable value."
            )));
        }
        let global_mean = global.mean(scale);

        let mut names = Vec::new();
        let mut encodings = Vec::new();
        for (name, CategoryStats { index, stats }) in columns {
            // Skip columns with no observed (non-null, usable-target) category.
            if stats.is_empty() {
                continue;
            }
            let means = stats
                .iter()
                .map(|stats| stats.smoothed_mean(scale, self.alpha, global_mean))
                .collect();
            names.push(name.to_owned());
            encodings.push(CategoryMeans {
                index: Arc::clone(index),
                means,
            });
        }

        if names.is_empty() {
            return Err(Error::InvalidInput(format!(
                "{who}: no string columns with usable categories found. \
                 TargetEncoder operates on String columns with at least one non-null \
                 value paired with a usable target row."
            )));
        }
        Ok((names, encodings, global_mean))
    }
}

impl Default for TargetEncoder {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Default)]
struct TargetStats {
    count: usize,
    sum: f64,
    correction: f64,
    tiny_sum: f64,
    scaled: bool,
}

impl TargetStats {
    fn push(&mut self, value: f64, scale: f64) {
        self.count += 1;
        // With scale 1 no target can overflow the sum, so only the compensation is needed.
        if scale != 1.0 && !self.scaled && value.abs() >= f64::MAX / scale {
            self.sum = scale_target(self.sum, scale, &mut self.tiny_sum);
            self.correction = scale_target(self.correction, scale, &mut self.tiny_sum);
            self.scaled = true;
        }
        let value = if self.scaled {
            scale_target(value, scale, &mut self.tiny_sum)
        } else {
            value
        };
        let next = self.sum + value;
        // Retain small terms when large ones cancel, before and after any switch to scaled units.
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    fn total(&self, scale: f64) -> f64 {
        if self.scaled {
            (self.sum + self.correction) * scale + self.tiny_sum
        } else {
            self.sum + self.correction
        }
    }

    fn mean(&self, scale: f64) -> f64 {
        let count = self.count as f64;
        let total = self.total(scale);
        if total.is_finite() {
            return total / count;
        }
        let mean = ((self.sum + self.correction) / count) * scale;
        mean.clamp(-f64::MAX, f64::MAX)
    }

    fn smoothed_mean(&self, scale: f64, alpha: f64, global_mean: f64) -> f64 {
        if alpha == 0.0 {
            return self.mean(scale);
        }
        let count = self.count as f64;
        let weight = count + alpha;
        let numerator = self.total(scale) + alpha * global_mean;
        if numerator.is_finite() {
            return numerator / weight;
        }
        // Apply each weight separately so neither the raw products nor their
        // sum need to be representable.
        let category = weighted_part(self.mean(scale), count, weight);
        let global = weighted_part(global_mean, alpha, weight);
        (category + global).clamp(-f64::MAX, f64::MAX)
    }
}

fn scale_target(value: f64, scale: f64, tiny_sum: &mut f64) -> f64 {
    // Keep values that would round in scaled units in their original units.
    if value.abs() < f64::MIN_POSITIVE * scale {
        *tiny_sum += value;
        0.0
    } else {
        value / scale
    }
}

fn weighted_part(mean: f64, weight: f64, total_weight: f64) -> f64 {
    let numerator = mean * weight;
    if numerator.is_finite() {
        numerator / total_weight
    } else {
        mean * (weight / total_weight)
    }
}

impl FitSupervised<DataFrame, DataFrame> for TargetEncoder {
    type Output = ();

    fn fit(&mut self, x: DataFrame, y: DataFrame) -> Result<()> {
        // Reset any previously learned state so a failed re-fit cannot leave
        // stale mappings behind.
        self.clear_fitted();
        self.partial = None;

        self.check_alpha()?;

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "TargetEncoder.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }

        let y_ca = target_values(&y, x.height(), "TargetEncoder.fit")?;

        // Leave headroom for at most one term per row. Power-of-two scaling
        // preserves the significand when the result stays normal.
        let scale = 2.0 * y_ca.len().next_power_of_two() as f64;
        let large_target = f64::MAX / scale;
        let has_large_target = usable_targets(y_ca).any(|v| v.abs() >= large_target);
        let scale = if has_large_target { scale } else { 1.0 };

        let mut global = TargetStats::default();
        for value in usable_targets(y_ca) {
            global.push(value, scale);
        }

        // Non-string columns are ignored; only String columns are encoded.
        let columns: Vec<_> = x
            .columns()
            .iter()
            .filter_map(crate::util::str_values)
            .collect();
        let mut stats: Vec<_> = columns.iter().map(|_| CategoryStats::default()).collect();
        add_rows(&columns, &mut stats, y_ca, scale);

        let (names, encodings, global_mean) = self.smoothed_encodings(
            "TargetEncoder.fit",
            scale,
            &global,
            columns.iter().map(|ca| ca.name().as_str()).zip(&stats),
        )?;

        self.column_names = Some(names);
        self.encodings = Some(encodings);
        self.global_mean = Some(global_mean);
        self.fitted = true;
        Ok(())
    }
}

/// Batched fit on `(features, target)` batches: the running sum and count of
/// the usable targets of each category, and of the whole target, give the
/// parameters `fit` computes on the concatenated batches, with the same
/// smoothing, the same handling of null categories, null and non-finite
/// targets, and the same checks. Fed the batches in the order of the rows, the
/// sums are the same sequence of additions as `fit`'s, so the parameters match
/// bit for bit. Fed in another order they match up to rounding.
///
/// The memory is one entry per distinct category of every `String` column,
/// plus a fixed amount per column.
///
/// The result can differ from `fit` in these cases:
///
/// * `fit` scales its running sums by twice the row count, rounded up to a
///   power of two, once a target is large enough to overflow them. A stream
///   does not know the row count and scales by `2^64`. The two agree up to the
///   last bit of rounding, and only for targets of magnitude above about
///   `1e289`; smaller targets sum identically.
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
/// let mut enc = TargetEncoder::new().alpha(0.0);
/// enc.partial_fit((df!("cat" => ["a", "b"])?, df!("y" => [1.0, 0.0])?))?;
/// enc.partial_fit((df!("cat" => ["a", "b"])?, df!("y" => [3.0, 2.0])?))?;
/// enc.finalize_fit()?;
///
/// let out = enc.transform(df!("cat" => ["a", "b", "new"])?)?;
/// let encoded: Vec<_> = out.column("cat")?.f64()?.into_no_null_iter().collect();
/// assert_eq!(encoded, [2.0, 1.0, 1.5]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
impl FitPartial<(DataFrame, DataFrame)> for TargetEncoder {
    fn partial_fit(&mut self, (x, y): (DataFrame, DataFrame)) -> Result<()> {
        const WHO: &str = "TargetEncoder.partial_fit";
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

        // The fitted encodings share the category index. Drop them now, or the
        // update would copy it.
        self.encodings = None;

        for value in usable_targets(targets) {
            state.global.push(value, PARTIAL_SCALE);
        }
        add_rows(&selected, &mut state.stats, targets, PARTIAL_SCALE);
        self.clear_fitted();
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        const WHO: &str = "TargetEncoder.finalize_fit";
        self.clear_fitted();
        self.check_alpha()?;
        let state = self.partial.as_ref().ok_or_else(|| {
            Error::InvalidInput(format!(
                "{WHO}: no batch with rows was passed to partial_fit."
            ))
        })?;
        let columns = state.columns.names().iter().map(String::as_str);
        let (names, encodings, global_mean) =
            self.smoothed_encodings(WHO, PARTIAL_SCALE, &state.global, columns.zip(&state.stats))?;
        self.column_names = Some(names);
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

impl Transform<DataFrame> for TargetEncoder {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let (names, encodings, global_mean) =
            match (&self.column_names, &self.encodings, self.global_mean) {
                (Some(n), Some(e), Some(g)) if self.fitted => (n, e, g),
                _ => {
                    return Err(Error::NotFitted(
                        "TargetEncoder has not been fitted. \
                         Call .fit(x, y) before .transform()."
                            .into(),
                    ));
                }
            };

        ensure_consistent(names.len() == encodings.len(), "TargetEncoder")?;

        let mut out = ColumnMap::new(x);
        for (name, mapping) in names.iter().zip(encodings.iter()) {
            let encoded = {
                let s = out.column(name.as_str()).map_err(|e| {
                    Error::InvalidInput(format!(
                        "TargetEncoder.transform: column '{}' not found. \
                         The encoder was fitted on columns: {:?}. {}",
                        name,
                        names.iter().collect::<Vec<_>>(),
                        e
                    ))
                })?;
                let ca = s.as_materialized_series().str().map_err(|e| {
                    Error::InvalidInput(format!(
                        "TargetEncoder.transform: column '{}' has dtype {}; expected String. {}",
                        name,
                        s.dtype(),
                        e
                    ))
                })?;

                let encoded: ChunkedArray<Float64Type> = ca
                    .iter()
                    .map(|opt| opt.map(|v| mapping.get(v).unwrap_or(global_mean)))
                    .collect();
                let mut series = encoded.into_series();
                series.rename(name.as_str().into());
                Column::from(series)
            };
            out.replace(name.as_str(), encoded).map_err(|e| {
                Error::Computation(format!(
                    "TargetEncoder.transform: failed to replace column '{}'. {}",
                    name, e
                ))
            })?;
        }

        out.finish()
    }
}

impl FeatureNamesOut for TargetEncoder {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let names = identity_names(self.fitted, "TargetEncoder", input_columns)?;
        if let Some(column_names) = &self.column_names {
            ensure_required_present(input_columns, column_names, "TargetEncoder")?;
        }
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn make_data() -> (DataFrame, DataFrame) {
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "a"]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64, 0.0, 1.0]));
        let y = DataFrame::new(3, vec![target]).unwrap();
        (x, y)
    }

    #[test]
    fn test_smoothed_encoding() {
        let (x, y) = make_data();
        let mut enc = TargetEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let ca = result.column("cat").unwrap().f64().unwrap();
        let vals: Vec<f64> = ca.iter().flatten().collect();
        // global_mean = 2/3; "a": (2 + 2/3) / 3 = 8/9; "b": (0 + 2/3) / 2 = 1/3
        assert_relative_eq!(vals[0], 8.0 / 9.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 1.0 / 3.0, epsilon = 1e-12);
        assert_relative_eq!(vals[2], 8.0 / 9.0, epsilon = 1e-12);
        assert_eq!(result.column("cat").unwrap().dtype(), &DataType::Float64);
    }

    #[test]
    fn test_pure_category_means_with_alpha_zero() {
        let (x, y) = make_data();
        let mut enc = TargetEncoder::new().alpha(0.0);
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let ca = result.column("cat").unwrap().f64().unwrap();
        let vals: Vec<f64> = ca.iter().flatten().collect();
        assert_relative_eq!(vals[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 0.0, epsilon = 1e-12);
        assert_relative_eq!(vals[2], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_unseen_category_falls_back_to_global_mean() {
        let (x, y) = make_data();
        let mut enc = TargetEncoder::new();
        enc.fit(x, y).unwrap();

        let unseen = Column::from(Series::new("cat".into(), &["a", "zzz"]));
        let df = DataFrame::new(2, vec![unseen]).unwrap();
        let result = enc.transform(df).unwrap();

        let ca = result.column("cat").unwrap().f64().unwrap();
        let vals: Vec<f64> = ca.iter().flatten().collect();
        assert_relative_eq!(vals[0], 8.0 / 9.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 2.0 / 3.0, epsilon = 1e-12);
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

        let mut enc = TargetEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let ca = result.column("cat").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        // global_mean = 2/3; "a": (1 + 2/3) / 3 = 5/9
        assert_relative_eq!(vals[0].unwrap(), 5.0 / 9.0, epsilon = 1e-12);
        assert!(vals[1].is_none(), "null category must stay null");
        assert_relative_eq!(vals[2].unwrap(), 5.0 / 9.0, epsilon = 1e-12);
    }

    #[test]
    fn test_null_target_rows_excluded() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "b"]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[Some(1.0f64), None, Some(0.0)]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = TargetEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let ca = result.column("cat").unwrap().f64().unwrap();
        let vals: Vec<f64> = ca.iter().flatten().collect();
        // global_mean = 0.5; "a": (1 + 0.5) / 2 = 0.75; "b": (0 + 0.5) / 2 = 0.25
        assert_relative_eq!(vals[0], 0.75, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 0.75, epsilon = 1e-12);
        assert_relative_eq!(vals[2], 0.25, epsilon = 1e-12);
    }

    #[test]
    fn test_non_finite_target_values_excluded() {
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "a"]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64, f64::NAN, 1.0]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = TargetEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        let ca = result.column("cat").unwrap().f64().unwrap();
        let vals: Vec<f64> = ca.iter().flatten().collect();
        // global_mean = 1.0; "a": (2 + 1.0) / 3 = 1.0; "b" never usable -> global_mean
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

        let mut enc = TargetEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        assert_eq!(result.width(), 3);
        assert_eq!(result.column("c1").unwrap().dtype(), &DataType::Float64);
        assert_eq!(result.column("c2").unwrap().dtype(), &DataType::Float64);
        assert_eq!(result.column("num").unwrap().dtype(), &DataType::Float64);

        // c1: "a" 8/9, "b" 1/3; c2: "x" (1 + 2/3)/3 = 5/9, "y" (1 + 2/3)/2 = 5/6
        let c1_vals: Vec<f64> = result
            .column("c1")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(c1_vals[0], 8.0 / 9.0, epsilon = 1e-12);
        assert_relative_eq!(c1_vals[1], 1.0 / 3.0, epsilon = 1e-12);
        assert_relative_eq!(c1_vals[2], 8.0 / 9.0, epsilon = 1e-12);

        let c2_vals: Vec<f64> = result
            .column("c2")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(c2_vals[0], 5.0 / 9.0, epsilon = 1e-12);
        assert_relative_eq!(c2_vals[1], 5.0 / 9.0, epsilon = 1e-12);
        assert_relative_eq!(c2_vals[2], 5.0 / 6.0, epsilon = 1e-12);

        let num_vals: Vec<f64> = result
            .column("num")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(num_vals, vec![10.0, 20.0, 30.0]);
    }

    #[test]
    fn test_transform_before_fit_is_not_fitted() {
        let (x, _y) = make_data();
        let enc = TargetEncoder::new();
        let err = enc.transform(x).unwrap_err();
        assert!(
            matches!(err, Error::NotFitted(_)),
            "expected NotFitted, got {err:?}"
        );
    }

    #[test]
    fn test_empty_input_rejected() {
        let empty = Column::from(Series::new("cat".into(), Vec::<&str>::new()));
        let x = DataFrame::new(0, vec![empty]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64]));
        let y = DataFrame::new(1, vec![target]).unwrap();

        let mut enc = TargetEncoder::new();
        let err = enc.fit(x, y).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_multi_column_target_rejected() {
        let (x, _y) = make_data();
        let t1 = Column::from(Series::new("y1".into(), &[1.0f64, 0.0, 1.0]));
        let t2 = Column::from(Series::new("y2".into(), &[1.0f64, 1.0, 1.0]));
        let y = DataFrame::new(3, vec![t1, t2]).unwrap();

        let mut enc = TargetEncoder::new();
        let err = enc.fit(x, y).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_row_count_mismatch_rejected() {
        let (x, _y) = make_data();
        let target = Column::from(Series::new("y".into(), &[1.0_f64, 0.0]));
        let y = DataFrame::new(2, vec![target]).unwrap();

        let mut enc = TargetEncoder::new();
        let err = enc.fit(x, y).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_non_f64_target_rejected() {
        let (x, _y) = make_data();
        let target = Column::from(Series::new("y".into(), &[1i64, 0, 1]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = TargetEncoder::new();
        let err = enc.fit(x, y).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_negative_alpha_rejected() {
        let (x, y) = make_data();
        let mut enc = TargetEncoder::new().alpha(-1.0);
        let err = enc.fit(x, y).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_non_finite_alpha_rejected() {
        let (x, y) = make_data();
        let mut enc = TargetEncoder::new().alpha(f64::NAN);
        let err = enc.fit(x, y).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_no_string_columns_rejected() {
        let num = Column::from(Series::new("num".into(), &[1.0f64, 2.0, 3.0]));
        let x = DataFrame::new(3, vec![num]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64, 0.0, 1.0]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = TargetEncoder::new();
        let err = enc.fit(x, y).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_all_null_target_rejected() {
        let (x, _y) = make_data();
        let target = Column::from(Series::new("y".into(), &[None::<f64>, None, None]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = TargetEncoder::new();
        let err = enc.fit(x, y).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_failed_refit_resets_state() {
        let (x, y) = make_data();
        let mut enc = TargetEncoder::new();
        enc.fit(x.clone(), y).unwrap();

        // A failed re-fit must not leave the encoder fitted.
        let target = Column::from(Series::new("y".into(), &[1i64, 0, 1]));
        let bad_y = DataFrame::new(3, vec![target]).unwrap();
        assert!(enc.fit(make_data().0, bad_y).is_err());

        let err = enc.transform(x).unwrap_err();
        assert!(
            matches!(err, Error::NotFitted(_)),
            "failed re-fit must reset fitted=false, got {err:?}"
        );
    }

    #[test]
    fn test_successful_refit_updates_encodings() {
        let (x1, y1) = make_data();
        let mut enc = TargetEncoder::new();
        enc.fit(x1, y1).unwrap();

        // Refit on different data: "cat" all "a" with y all 0.0.
        let cat2 = Column::from(Series::new("cat".into(), &["a", "a", "a"]));
        let x2 = DataFrame::new(3, vec![cat2]).unwrap();
        let target2 = Column::from(Series::new("y".into(), &[0.0_f64, 0.0, 0.0]));
        let y2 = DataFrame::new(3, vec![target2]).unwrap();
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
        for v in &vals {
            assert_relative_eq!(*v, 0.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_missing_fitted_column_at_transform_rejected() {
        let (x, y) = make_data();
        let mut enc = TargetEncoder::new();
        enc.fit(x, y).unwrap();

        let other = Column::from(Series::new("other".into(), &["a", "b"]));
        let df = DataFrame::new(2, vec![other]).unwrap();
        let err = enc.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_wrong_dtype_at_transform_rejected() {
        let (x, y) = make_data();
        let mut enc = TargetEncoder::new();
        enc.fit(x, y).unwrap();

        let cat = Column::from(Series::new("cat".into(), &[1i64, 2, 3]));
        let df = DataFrame::new(3, vec![cat]).unwrap();
        let err = enc.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_all_null_string_column_skipped_when_others_usable() {
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "a"]));
        let nulls = Column::from(Series::new("nulls".into(), &[None::<&str>, None, None]));
        let x = DataFrame::new(3, vec![cat, nulls]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1.0_f64, 0.0, 1.0]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = TargetEncoder::new();
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();

        assert_eq!(result.width(), 2);
        assert_eq!(result.column("cat").unwrap().dtype(), &DataType::Float64);
        assert_eq!(
            result.column("nulls").unwrap().dtype(),
            &DataType::String,
            "skipped all-null column must pass through un-encoded"
        );
    }

    #[test]
    fn test_large_finite_alpha() {
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "a"]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let target = Column::from(Series::new("y".into(), &[1e200_f64, 0.0, 1e200]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = TargetEncoder::new().alpha(f64::MAX);
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();
        let ca = result.column("cat").unwrap().f64().unwrap();

        for value in ca.iter().flatten() {
            assert_relative_eq!(value, 2e200 / 3.0);
        }
    }

    #[test]
    fn test_large_finite_global_mean() {
        let x = DataFrame::new(
            2,
            vec![Column::from(Series::new("cat".into(), &["a", "b"]))],
        )
        .unwrap();
        let target = Column::from(Series::new("y".into(), &[f64::MAX, f64::MAX]));
        let y = DataFrame::new(2, vec![target]).unwrap();
        let unseen = DataFrame::new(
            2,
            vec![Column::from(Series::new("cat".into(), &["a", "unseen"]))],
        )
        .unwrap();

        let mut enc = TargetEncoder::new();
        enc.fit(x, y).unwrap();
        let result = enc.transform(unseen).unwrap();
        let ca = result.column("cat").unwrap().f64().unwrap();
        assert_eq!(ca.get(0), Some(f64::MAX));
        assert_eq!(ca.get(1), Some(f64::MAX));
    }

    #[test]
    fn test_large_finite_category_means_with_finite_global_sum() {
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "a", "b"]));
        let x = DataFrame::new(4, vec![cat]).unwrap();
        let target = Column::from(Series::new(
            "y".into(),
            &[f64::MAX, -f64::MAX, f64::MAX, -f64::MAX],
        ));
        let y = DataFrame::new(4, vec![target]).unwrap();

        let mut enc = TargetEncoder::new().alpha(0.0);
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();
        let ca = result.column("cat").unwrap().f64().unwrap();
        assert_eq!(ca.get(0), Some(f64::MAX));
        assert_eq!(ca.get(1), Some(-f64::MAX));
    }

    #[test]
    fn test_large_finite_targets_with_cancellation() {
        let cat = Column::from(Series::new("cat".into(), &["a"; 5]));
        let x = DataFrame::new(5, vec![cat]).unwrap();
        let max = f64::MAX;

        let residual = 1e-100;
        for values in [
            [max, max, residual, -max, -max],
            [max, -max, max, residual, -max],
            [1e300, residual, -1e300, max, -max],
        ] {
            let target = Column::from(Series::new("y".into(), &values));
            let y = DataFrame::new(5, vec![target]).unwrap();
            let mut enc = TargetEncoder::new();
            enc.fit(x.clone(), y).unwrap();
            let result = enc.transform(x.clone()).unwrap();
            let ca = result.column("cat").unwrap().f64().unwrap();
            assert_relative_eq!(ca.get(0).unwrap(), residual / 5.0, epsilon = 0.0);
        }
    }

    /// Fit on `cats`/`targets`, then encode `query`.
    fn encode(cats: &[&str], targets: &[f64], alpha: f64, query: &[&str]) -> Vec<f64> {
        let x = DataFrame::new(
            cats.len(),
            vec![Column::from(Series::new("cat".into(), cats))],
        )
        .unwrap();
        let y = DataFrame::new(
            targets.len(),
            vec![Column::from(Series::new("y".into(), targets))],
        )
        .unwrap();
        let q = DataFrame::new(
            query.len(),
            vec![Column::from(Series::new("cat".into(), query))],
        )
        .unwrap();
        let mut enc = TargetEncoder::new().alpha(alpha);
        enc.fit(x, y).unwrap();
        let result = enc.transform(q).unwrap();
        let ca = result.column("cat").unwrap().f64().unwrap();
        ca.iter().map(Option::unwrap).collect()
    }

    const CANCELLING_ORDERS: [[f64; 3]; 4] = [
        [1e16, 1.0, -1e16],
        [1e16, -1e16, 1.0],
        [1.0, 1e16, -1e16],
        [-1e16, 1.0, 1e16],
    ];

    #[test]
    fn test_category_mean_keeps_the_residual_when_targets_cancel() {
        // Each order sums to exactly 1.0 (issue #420).
        for order in CANCELLING_ORDERS {
            let mean = encode(&["a"; 3], &order, 0.0, &["a"])[0];
            assert_relative_eq!(mean, 1.0 / 3.0, epsilon = 0.0, max_relative = f64::EPSILON);
        }
    }

    #[test]
    fn test_smoothed_and_global_means_keep_the_residual_when_targets_cancel() {
        for order in CANCELLING_ORDERS {
            let mut targets = order.to_vec();
            targets.push(0.0);
            // global = 1/4; "a" = (1 + 1/4) / (3 + 1); "b" = (0 + 1/4) / (1 + 1)
            let encoded = encode(&["a", "a", "a", "b"], &targets, 1.0, &["a", "b", "unseen"]);
            for (value, expected) in encoded.into_iter().zip([0.3125, 0.125, 0.25]) {
                assert_relative_eq!(value, expected, epsilon = 0.0, max_relative = f64::EPSILON);
            }
        }
    }

    #[test]
    fn test_unscaled_category_keeps_its_residual_when_another_triggers_scaling() {
        for order in CANCELLING_ORDERS {
            let mut targets = order.to_vec();
            targets.push(f64::MAX);
            let encoded = encode(&["a", "a", "a", "b"], &targets, 0.0, &["a", "b"]);
            assert_relative_eq!(
                encoded[0],
                1.0 / 3.0,
                epsilon = 0.0,
                max_relative = f64::EPSILON
            );
            assert_eq!(encoded[1], f64::MAX);
        }
    }

    #[test]
    fn test_large_finite_targets_with_subnormal_residual() {
        let cat = Column::from(Series::new("cat".into(), &["a"; 5]));
        let x = DataFrame::new(5, vec![cat]).unwrap();
        let max = f64::MAX;
        let tiny = f64::from_bits(1);
        let target = Column::from(Series::new("y".into(), &[max, -max, tiny, tiny, tiny]));
        let y = DataFrame::new(5, vec![target]).unwrap();

        let mut enc = TargetEncoder::new().alpha(5.0);
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();
        assert_eq!(
            result.column("cat").unwrap().f64().unwrap().get(0),
            Some(tiny)
        );
    }

    #[test]
    fn test_large_finite_target_preserves_small_categories_and_alpha() {
        let cat = Column::from(Series::new("cat".into(), &["a", "a", "b"]));
        let x = DataFrame::new(3, vec![cat]).unwrap();
        let tiny = f64::from_bits(1);
        let target = Column::from(Series::new("y".into(), &[tiny, tiny, f64::MAX]));
        let y = DataFrame::new(3, vec![target]).unwrap();

        let mut enc = TargetEncoder::new().alpha(0.0);
        enc.fit(x.clone(), y.clone()).unwrap();
        let result = enc.transform(x.clone()).unwrap();
        let ca = result.column("cat").unwrap().f64().unwrap();
        assert_eq!(ca.get(0), Some(tiny));

        let mut enc = TargetEncoder::new().alpha(tiny);
        enc.fit(x.clone(), y).unwrap();
        let result = enc.transform(x).unwrap();
        let ca = result.column("cat").unwrap().f64().unwrap();
        assert_relative_eq!(
            ca.get(0).unwrap(),
            (tiny * (f64::MAX / 3.0)) / 2.0,
            epsilon = 0.0
        );
    }

    fn frames(rows: &[(Option<u8>, Option<f64>)]) -> (DataFrame, DataFrame) {
        let categories: Vec<_> = rows.iter().map(|r| r.0.map(|c| format!("c{c}"))).collect();
        let targets: Vec<_> = rows.iter().map(|r| r.1).collect();
        (
            df!("cat" => categories).unwrap(),
            df!("y" => targets).unwrap(),
        )
    }

    /// The encodings computed with one map lookup per row and one map per
    /// fit, by bits. `None` without a usable row.
    fn reference(
        rows: &[(Option<u8>, Option<f64>)],
        alpha: f64,
        scale: f64,
        query: &[Option<u8>],
    ) -> Option<Vec<Option<u64>>> {
        let mut global = TargetStats::default();
        let mut stats: std::collections::HashMap<u8, TargetStats> = Default::default();
        for &(category, target) in rows {
            let Some(target) = target.filter(|t| t.is_finite()) else {
                continue;
            };
            global.push(target, scale);
            if let Some(category) = category {
                stats.entry(category).or_default().push(target, scale);
            }
        }
        if stats.is_empty() {
            return None;
        }
        let global = global.mean(scale);
        let encode = |c: &u8| {
            let stats = stats.get(c);
            stats.map_or(global, |s| s.smoothed_mean(scale, alpha, global))
        };
        let encoded = query.iter().map(|c| c.as_ref().map(encode));
        Some(encoded.map(|v| v.map(f64::to_bits)).collect())
    }

    fn encoded_bits(enc: &TargetEncoder, query: &[Option<u8>]) -> Option<Vec<Option<u64>>> {
        let rows: Vec<_> = query.iter().map(|&c| (c, None)).collect();
        let out = enc.transform(frames(&rows).0).ok()?;
        let ca = out.column("cat").unwrap().f64().unwrap();
        Some(ca.iter().map(|v| v.map(f64::to_bits)).collect())
    }

    proptest::proptest! {
        /// Finalizing after every batch, and a rejected batch in between,
        /// give the encodings of the rows seen so far.
        #[test]
        fn prop_finalize_after_each_batch_matches_reference(
            batches in proptest::collection::vec(
                proptest::collection::vec(
                    (
                        proptest::option::weighted(0.9, 0u8..12),
                        proptest::option::weighted(0.9, proptest::sample::select(vec![
                            0.0, -0.0, 1.0, 0.1, -3.7, 1e16, -1e16, 1e-300, 5e-324, 1e300,
                            -1e300, f64::MAX, -f64::MAX, f64::NAN, f64::INFINITY,
                        ])),
                    ),
                    1..20,
                ),
                1..6,
            ),
            alpha in proptest::sample::select(vec![0.0, 5e-324, 0.5, 1.0, 1e16, 1e300, f64::MAX]),
        ) {
            // Category 12 is never seen.
            let query: Vec<_> = (0..13).map(Some).chain([None]).collect();
            let mut enc = TargetEncoder::new().alpha(alpha);
            let mut seen = Vec::new();
            for batch in &batches {
                enc.partial_fit(frames(batch)).unwrap();
                proptest::prop_assert!(encoded_bits(&enc, &query).is_none());
                seen.extend_from_slice(batch);

                let expected = reference(&seen, alpha, PARTIAL_SCALE, &query);
                proptest::prop_assert_eq!(enc.finalize_fit().is_ok(), expected.is_some());
                proptest::prop_assert_eq!(&encoded_bits(&enc, &query), &expected);

                let (_, y) = frames(batch);
                let x = df!("other" => vec!["a"; batch.len()]).unwrap();
                proptest::prop_assert!(enc.partial_fit((x, y)).is_err());
                proptest::prop_assert_eq!(encoded_bits(&enc, &query), expected);
            }

            let (x, y) = frames(&seen);
            let fit_scale = 2.0 * seen.len().next_power_of_two() as f64;
            let large = |t: f64| t.is_finite() && t.abs() >= f64::MAX / fit_scale;
            let scaled = seen.iter().any(|r| r.1.is_some_and(large));
            let expected = reference(&seen, alpha, if scaled { fit_scale } else { 1.0 }, &query);
            proptest::prop_assert_eq!(enc.fit(x, y).is_ok(), expected.is_some());
            proptest::prop_assert_eq!(encoded_bits(&enc, &query), expected);
        }
    }

    /// Finalizing after every batch must not cost a copy of every category.
    #[test]
    fn test_finalize_and_next_batch_do_not_copy_the_categories() {
        let index = |enc: &TargetEncoder| {
            let state = enc.partial.as_ref().unwrap();
            Arc::as_ptr(&state.stats[0].index)
        };
        let mut enc = TargetEncoder::new();
        enc.partial_fit(make_data()).unwrap();
        let first = index(&enc);
        for _ in 0..3 {
            enc.finalize_fit().unwrap();
            assert_eq!(
                Arc::as_ptr(&enc.encodings.as_ref().unwrap()[0].index),
                first
            );
            enc.partial_fit(make_data()).unwrap();
            assert_eq!(index(&enc), first);
        }
    }

    /// The state is a plain map per column, whatever the encoder keeps in memory.
    #[cfg(feature = "serde")]
    #[test]
    fn test_serialized_encodings_are_one_map_per_column() {
        let saved = serde_json::json!({
            "fitted": true,
            "alpha": 0.0,
            "column_names": ["cat"],
            "encodings": [{"a": 1.0, "b": 0.0}],
            "global_mean": 2.0 / 3.0,
        });
        let (x, y) = make_data();
        let mut enc = TargetEncoder::new().alpha(0.0);
        enc.fit(x.clone(), y).unwrap();
        assert_eq!(serde_json::to_value(&enc).unwrap(), saved);

        let loaded: TargetEncoder = serde_json::from_value(saved).unwrap();
        let expected = enc.transform(x.clone()).unwrap();
        assert!(loaded.transform(x).unwrap().equals_missing(&expected));
    }

    /// Large enough for the rayon path. Each column keeps its own statistics.
    #[test]
    fn test_wide_frame_encodes_every_column_by_itself() {
        let rows = 5000;
        let column = |c: usize| {
            let values: Vec<String> = (0..rows).map(|i| (i % (c + 2)).to_string()).collect();
            Column::new(format!("c{c}").into(), values)
        };
        let x = DataFrame::new(rows, (0..8).map(column).collect()).unwrap();
        let y = df!("y" => (0..rows).map(|i| (i as f64).sin()).collect::<Vec<_>>()).unwrap();

        let mut enc = TargetEncoder::new();
        enc.fit(x.clone(), y.clone()).unwrap();
        let whole = enc.transform(x.clone()).unwrap();
        for c in x.columns() {
            let one = DataFrame::new(rows, vec![c.clone()]).unwrap();
            enc.fit(one.clone(), y.clone()).unwrap();
            let alone = enc.transform(one).unwrap();
            assert_eq!(whole.column(c.name()).unwrap(), &alone.columns()[0]);
        }
    }
}
