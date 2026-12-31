//! Select top-k features using statistical tests.
//!
//! Provides [`SelectKBest`] and two scoring functions: [`FClassif`]
//! (ANOVA F-value between each feature and a classification target) and
//! [`FRegression`] (F-value for the linear relation to a continuous target).

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{fitted_state_by, subset_names};
use crate::traits::{Error, FitSupervised, Result, Transform};
use crate::util::{add_exact, f64_values};
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Scoring function for [`SelectKBest`].
///
/// Implementors compute a score for each feature column indicating
/// how relevant it is for predicting the target. Higher scores are better.
pub trait ScoreFunction: Send + Sync {
    /// Score each feature in `x` against the target `y`.
    ///
    /// Returns a list of `(column_name, score)` pairs for numeric columns.
    /// Scores may be positive infinity when a feature separates the target
    /// perfectly. Equal scores retain their input-column order in [`SelectKBest`].
    fn score(&self, x: &DataFrame, y: &Column) -> Result<Vec<(String, f64)>>;

    /// The stable name this scorer is serialized under, or `None` if it
    /// cannot be serialized.
    ///
    /// With the `serde` feature, [`SelectKBest`] and
    /// [`SelectPercentile`](crate::feature_selection::SelectPercentile) store
    /// their score function by this name. The built-in scorers return
    /// `"f_classif"` ([`FClassif`]) and `"f_regression"` ([`FRegression`]);
    /// only those names deserialize. A custom scorer keeps the default `None`,
    /// and serializing a selector that holds one returns an error.
    fn serde_name(&self) -> Option<&'static str> {
        None
    }
}

/// [`ScoreFunction::serde_name`] of [`FClassif`].
const F_CLASSIF_NAME: &str = "f_classif";

/// [`ScoreFunction::serde_name`] of [`FRegression`].
const F_REGRESSION_NAME: &str = "f_regression";

/// Serialize a boxed [`ScoreFunction`] by its
/// [`serde_name`](ScoreFunction::serde_name), and deserialize a built-in
/// scorer from that name.
#[cfg(feature = "serde")]
pub(crate) mod score_fn_serde {
    use super::{F_CLASSIF_NAME, F_REGRESSION_NAME, FClassif, FRegression, ScoreFunction};
    use serde::{Deserialize, Deserializer, Serializer};

    /// Write the scorer's name, or fail for a scorer without one.
    // `serde(with)` passes a reference to the field itself.
    #[allow(clippy::borrowed_box)]
    pub(crate) fn serialize<S: Serializer>(
        score_fn: &Box<dyn ScoreFunction>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match score_fn.serde_name() {
            Some(name) => serializer.serialize_str(name),
            None => Err(serde::ser::Error::custom(
                "cannot serialize a custom ScoreFunction: only the built-in \
                 FClassif and FRegression scorers are serializable. Override \
                 ScoreFunction::serde_name only for a scorer this crate can \
                 rebuild, or refit the selector after loading.",
            )),
        }
    }

    /// Rebuild a built-in scorer from its name.
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Box<dyn ScoreFunction>, D::Error> {
        let name = String::deserialize(deserializer)?;
        match name.as_str() {
            F_CLASSIF_NAME => Ok(Box::new(FClassif::new())),
            F_REGRESSION_NAME => Ok(Box::new(FRegression::new())),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &[F_CLASSIF_NAME, F_REGRESSION_NAME],
            )),
        }
    }
}

/// ANOVA F-value scoring function.
///
/// Computes the F-statistic between each feature and the target labels:
///
/// ```text
/// F = (SS_between / df_between) / (SS_within / df_within)
/// ```
///
/// Where `SS_between` is the between-group sum of squares and `SS_within`
/// is the within-group sum of squares. Higher F-values indicate stronger
/// class separation. With positive residual degrees of freedom, a feature
/// with zero within-class variance and non-zero between-class variance scores
/// positive infinity. A constant feature scores zero. Rows with a null, `NaN` or
/// infinite feature value, or a null target, are excluded per column, and the
/// degrees of freedom are computed from the remaining observations. A feature with no usable values,
/// or with fewer than two observed target classes, is rejected. If each
/// observed class has just one row, the F-statistic is undefined and the
/// feature scores zero. Deviations outside the finite `f64` range are rejected
/// with [`Error::InvalidInput`]; center or scale the feature before scoring.
///
/// Requires the target column to be [`Float64`](DataType::Float64), or
/// `String` or `Categorical` class names, which are scored as class indices.
/// Each distinct label value is its own class, compared exactly (`-0.0` and `0.0`
/// are one class), so labels that differ only by rounding are separate
/// classes. A `NaN` or infinite label is rejected with
/// [`Error::InvalidInput`].
pub struct FClassif;

impl FClassif {
    /// Create a new `FClassif` scorer.
    pub fn new() -> Self {
        Self
    }
}

impl Default for FClassif {
    fn default() -> Self {
        Self::new()
    }
}

impl ScoreFunction for FClassif {
    fn serde_name(&self) -> Option<&'static str> {
        Some(F_CLASSIF_NAME)
    }

    fn score(&self, x: &DataFrame, y: &Column) -> Result<Vec<(String, f64)>> {
        let y = &super::class_indices(y, "FClassif")?;
        let y_ca = y.as_materialized_series().f64().map_err(|_| {
            Error::InvalidInput(format!(
                "FClassif: target column '{}' has dtype {}; expected Float64 or class \
                     names (String or Categorical) for the ANOVA F-test.",
                y.name(),
                y.dtype()
            ))
        })?;
        let y_vals: Vec<Option<f64>> = y_ca.iter().collect();
        // A NaN label never equals itself, so it cannot name a class, and an
        // infinite label is not a class index either.
        if let Some(bad) = y_ca.iter().flatten().find(|v| !v.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "FClassif: target column '{}' contains the non-finite value {bad}. \
                 Class labels must be finite; drop or relabel those rows first.",
                y.name()
            )));
        }
        let mut classes: Vec<f64> = y_ca.iter().flatten().collect();
        classes.sort_by(|a, b| a.total_cmp(b));
        classes.dedup();

        if classes.len() < 2 {
            return Err(Error::InvalidInput(format!(
                "FClassif: target has only {} unique class(es); need at least 2 \
                 to compute ANOVA F-statistic.",
                classes.len()
            )));
        }

        if y_vals.len() != x.height() {
            return Err(Error::InvalidInput(format!(
                "FClassif: feature rows ({}) and target rows ({}) don't match.",
                x.height(),
                y_vals.len()
            )));
        }

        let groups = ClassGroups::new(&y_vals, &classes);
        score_columns(x, |name, ca| match f_from_groups(ca, &y_vals, &groups) {
            Some(score) => Ok(score),
            None => f_from_labels(name, ca, &y_vals),
        })
    }
}

/// The fewest feature cells [`score_columns`] spreads over the rayon pool.
#[cfg(feature = "parallel")]
const MIN_PARALLEL_CELLS: usize = 64 * 1024;

/// Score every `Float64` column of `x`, in column order.
///
/// With the `parallel` feature, large frames are scored on the rayon pool. The
/// first error in column order is returned either way.
fn score_columns(
    x: &DataFrame,
    score: impl Fn(&str, &Float64Chunked) -> Result<f64> + Sync,
) -> Result<Vec<(String, f64)>> {
    let score_one = |col: &Column| {
        let ca = f64_values(col)?;
        Some(score(col.name(), ca).map(|score| (col.name().to_string(), score)))
    };
    #[cfg(feature = "parallel")]
    if x.width() > 1 && x.height().saturating_mul(x.width()) >= MIN_PARALLEL_CELLS {
        // Collecting straight into a `Result` would return any column's error.
        let scores: Vec<_> = x.columns().par_iter().filter_map(score_one).collect();
        return scores.into_iter().collect();
    }
    x.columns().iter().filter_map(score_one).collect()
}

/// The target's rows grouped by class, computed once per fit.
struct ClassGroups {
    /// Rows with a non-null target: by ascending class, then in row order.
    rows: Vec<IdxSize>,
    /// The end of each class in `rows`.
    ends: Vec<usize>,
}

impl ClassGroups {
    /// Group the rows of `y_vals` by the sorted distinct labels `classes`.
    fn new(y_vals: &[Option<f64>], classes: &[f64]) -> Self {
        // Labels are finite, so `partition_point` finds the row's own class;
        // -0.0 and 0.0 share one, as `dedup` merged them.
        let class_rows = || {
            y_vals.iter().zip(0..).filter_map(|(y, row)| {
                y.map(|y| (classes.partition_point(|&class| class < y), row))
            })
        };
        let mut ends = vec![0; classes.len()];
        for (class, _) in class_rows() {
            ends[class] += 1;
        }
        let mut n_rows = 0;
        // Each entry starts as its class's first slot, and filling the slots
        // moves it to the class's end.
        for end in &mut ends {
            n_rows += std::mem::replace(end, n_rows);
        }
        let mut rows = vec![0; n_rows];
        for (class, row) in class_rows() {
            rows[ends[class]] = row;
            ends[class] += 1;
        }
        Self { rows, ends }
    }
}

/// The score [`f_from_labels`] computes, from the target's shared `groups`.
///
/// Every sum adds the same terms in the same order, so the score has the same
/// bits. `None` means the column must go through [`f_from_labels`]: it has an
/// error to report, or a non-finite value, whose row is left out there.
fn f_from_groups(ca: &Float64Chunked, y_vals: &[Option<f64>], groups: &ClassGroups) -> Option<f64> {
    let ca = ca.rechunk();
    let array = ca.downcast_as_array();
    let values = array.values().as_slice();
    let nulls = array.validity().filter(|v| v.unset_bits() > 0);

    let mut observed = array
        .iter()
        .zip(y_vals)
        .filter_map(|(x, y)| y.and(x.copied()))
        .peekable();
    let feature_origin = *observed.peek()?;
    let feature_sum = observed.map(|value| value - feature_origin).sum::<f64>();
    // A NaN or an infinity anywhere in the column makes this sum non-finite.
    if !feature_sum.is_finite() {
        return None;
    }

    let mut grouped: Vec<f64> = Vec::with_capacity(groups.rows.len());
    let mut ends = Vec::with_capacity(groups.ends.len());
    let mut start = 0;
    for &end in &groups.ends {
        let rows = groups.rows[start..end].iter().map(|&row| row as usize);
        let before = grouped.len();
        match nulls {
            None => grouped.extend(rows.map(|row| values[row])),
            Some(valid) => grouped.extend(
                rows.filter(|&row| valid.get_bit(row))
                    .map(|row| values[row]),
            ),
        }
        if grouped.len() > before {
            ends.push(grouped.len());
        }
        start = end;
    }
    if ends.len() < 2 {
        return None;
    }
    let df_within = grouped.len() - ends.len();
    if df_within == 0 {
        return Some(0.0);
    }
    let feature_mean_offset = feature_sum / grouped.len() as f64;

    // Replace each value by its deviation from its group's mean.
    let mut group_means = Vec::with_capacity(ends.len());
    let mut rest = grouped.as_mut_slice();
    let mut start = 0;
    for &end in &ends {
        let (group, others) = rest.split_at_mut(end - start);
        let group_origin = group[0];
        let group_mean_offset =
            group.iter().map(|value| value - group_origin).sum::<f64>() / group.len() as f64;
        if !group_mean_offset.is_finite() {
            return None;
        }
        for value in group.iter_mut() {
            *value = (*value - group_origin) - group_mean_offset;
        }
        let group_to_feature_mean =
            (group_origin - feature_origin) + group_mean_offset - feature_mean_offset;
        group_means.push((group.len() as f64, group_to_feature_mean));
        rest = others;
        start = end;
    }

    let scale = group_means
        .iter()
        .fold(max_abs(&grouped), |scale, (_, mean)| scale.max(mean.abs()));
    if !scale.is_finite() {
        return None;
    }
    if scale == 0.0 {
        return Some(0.0);
    }
    let mut ss_between = 0.0;
    for (len, group_to_feature_mean) in group_means {
        ss_between += len * (group_to_feature_mean / scale).powi(2);
    }
    let mut ss_within = 0.0;
    for dev in grouped {
        ss_within += (dev / scale).powi(2);
    }
    Some(f_ratio(ss_between, ends.len() - 1, ss_within, df_within))
}

/// The largest magnitude in `values`, which hold no `NaN`.
///
/// The order of the comparisons cannot change the result, so four run at once.
fn max_abs(values: &[f64]) -> f64 {
    let mut lanes = [0.0f64; 4];
    let (chunks, rest) = values.as_chunks::<4>();
    for chunk in chunks {
        for (max, value) in lanes.iter_mut().zip(chunk) {
            *max = max.max(value.abs());
        }
    }
    lanes
        .iter()
        .chain(rest)
        .fold(0.0, |max, value| max.max(value.abs()))
}

/// The ratio of the between-class to the within-class mean square.
fn f_ratio(ss_between: f64, df_between: usize, ss_within: f64, df_within: usize) -> f64 {
    if ss_within == 0.0 {
        if ss_between > 0.0 { f64::INFINITY } else { 0.0 }
    } else {
        (ss_between / df_between as f64) / (ss_within / df_within as f64)
    }
}

/// The ANOVA F-value of one column, regrouping the target for it.
///
/// [`f_from_groups`] is the faster equivalent for ordinary columns.
fn f_from_labels(name: &str, ca: &Float64Chunked, y_vals: &[Option<f64>]) -> Result<f64> {
    let observed: Vec<(f64, f64)> = ca
        .iter()
        .zip(y_vals)
        .filter_map(|(xv, &yv)| match (xv, yv) {
            (Some(value), Some(target)) if value.is_finite() => Some((value, target)),
            _ => None,
        })
        .collect();
    if observed.is_empty() {
        return Err(Error::InvalidInput(format!(
            "FClassif: column '{name}' has no finite values on rows with a target. \
             Impute or drop it first."
        )));
    }

    let mut observed_classes: Vec<f64> = observed.iter().map(|(_, target)| *target).collect();
    observed_classes.sort_by(|a, b| a.total_cmp(b));
    observed_classes.dedup();
    if observed_classes.len() < 2 {
        return Err(Error::InvalidInput(format!(
            "FClassif: column '{name}' has only one target class after excluding \
             rows with a null, NaN or infinite value. Impute or drop it first."
        )));
    }
    let df_within = observed.len() - observed_classes.len();
    if df_within == 0 {
        return Ok(0.0);
    }

    let feature_origin = observed[0].0;
    let feature_mean_offset = observed
        .iter()
        .map(|(value, _)| value - feature_origin)
        .sum::<f64>()
        / observed.len() as f64;

    // Pass 1: collect per-group deviations in origin-shifted space.
    // Squaring these directly overflows at large-but-finite feature
    // magnitudes (gh-268: a 1e200-scale feature scores NaN while
    // noise scores 0.0, so SelectKBest keeps the noise), so pass 2
    // derives a common scale from the deviations and squares the
    // scaled values. The F ratio is invariant under a common
    // rescale of both sums of squares.
    // Partition rows by exact label, the same equality that built
    // `observed_classes`, so every row lands in exactly one group and
    // the group count matches the class count used for the degrees of
    // freedom. Labels are finite, so `partition_point` finds the
    // row's own class; -0.0 and 0.0 share one, as `dedup` merged them.
    let mut group_values = vec![Vec::new(); observed_classes.len()];
    for &(value, target) in &observed {
        let index = observed_classes.partition_point(|&class| class < target);
        group_values[index].push(value);
    }
    let mut groups: Vec<(f64, Vec<f64>)> = Vec::with_capacity(observed_classes.len());
    for group_vals in group_values {
        let group_origin = group_vals[0];
        let g_n = group_vals.len() as f64;
        let group_mean_offset = group_vals
            .iter()
            .map(|value| value - group_origin)
            .sum::<f64>()
            / g_n;
        let group_to_feature_mean =
            (group_origin - feature_origin) + group_mean_offset - feature_mean_offset;
        let devs: Vec<f64> = group_vals
            .iter()
            .map(|&v| (v - group_origin) - group_mean_offset)
            .collect();
        groups.push((group_to_feature_mean, devs));
    }

    let mut scale = 0.0f64;
    for (group_to_feature_mean, devs) in &groups {
        scale = scale.max(group_to_feature_mean.abs());
        for &dev in devs {
            scale = scale.max(dev.abs());
        }
    }

    // Centering happens before the scale is derived. If a finite
    // input still produces a non-finite deviation, the scaled sums
    // below would collapse to NaN and the branch at the end would
    // report a silent 0.0. Reject it instead, as gh-268 permits.
    if !scale.is_finite() {
        return Err(Error::InvalidInput(format!(
            "FClassif: column '{name}' has deviations outside the finite f64 range. \
             Center or scale the column before scoring."
        )));
    }

    let mut ss_between = 0.0;
    let mut ss_within = 0.0;
    for (group_to_feature_mean, devs) in &groups {
        if scale > 0.0 {
            ss_between += (devs.len() as f64) * (group_to_feature_mean / scale).powi(2);
            for &dev in devs {
                ss_within += (dev / scale).powi(2);
            }
        }
    }

    Ok(f_ratio(
        ss_between,
        observed_classes.len() - 1,
        ss_within,
        df_within,
    ))
}

/// The squared correlation from which [`FRegression`] scores a feature by its
/// residuals instead of by `1 - r²`.
const NEAR_PERFECT_R_SQUARED: f64 = 1.0 - 1e-6;

/// `a - b` as a rounded difference and its exact rounding error.
fn exact_difference(a: f64, b: f64) -> (f64, f64) {
    let difference = a - b;
    let b_part = a - difference;
    let a_part = difference + b_part;
    (difference, (a - a_part) + (b_part - b))
}

/// `a * b` as a rounded product and its exact rounding error.
fn exact_product(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    (product, a.mul_add(b, -product))
}

/// Whether every `(feature, target)` pair lies exactly on one line.
///
/// Compares the slopes from the first point without any rounding, so a
/// feature that is off by one bit is told apart from an exact one (gh-502).
/// The caller has checked that the feature varies and that differences
/// between its values, and between target values, are finite.
fn exactly_linear(points: &[(f64, f64)]) -> bool {
    // A power of two at most twice as small as the largest magnitude. Dividing
    // by it is exact, and keeps the products below in range.
    let unit = |max: f64| f64::from_bits(max.to_bits() & 0x7ff0_0000_0000_0000);
    let (max_x, max_y) = points.iter().fold((0.0_f64, 0.0_f64), |(x, y), p| {
        (x.max(p.0.abs()), y.max(p.1.abs()))
    });
    let unit_x = unit(max_x).max(f64::MIN_POSITIVE);
    let unit_y = unit(max_y).max(f64::MIN_POSITIVE);
    let Some(&(x0, y0)) = points.first() else {
        return true;
    };
    let from_first = |&(x, y): &(f64, f64)| {
        (
            exact_difference(x / unit_x, x0 / unit_x),
            exact_difference(y / unit_y, y0 / unit_y),
        )
    };
    let Some((dx, dy)) = points
        .iter()
        .max_by(|a, b| (a.0 - x0).abs().total_cmp(&(b.0 - x0).abs()))
        .map(from_first)
    else {
        return true;
    };

    points.iter().all(|point| {
        let (px, py) = from_first(point);
        // px * dy == py * dx, as sums of exact products.
        if px.1 == 0.0 && py.1 == 0.0 && dx.1 == 0.0 && dy.1 == 0.0 {
            return exact_product(px.0, dy.0) == exact_product(py.0, dx.0);
        }
        let mut difference = Vec::with_capacity(16);
        for (a, b, sign) in [(px, dy, 1.0), (py, dx, -1.0)] {
            for (p, q) in [(a.0, b.0), (a.0, b.1), (a.1, b.0), (a.1, b.1)] {
                let (product, error) = exact_product(p, q);
                add_exact(&mut difference, sign * product);
                add_exact(&mut difference, sign * error);
            }
        }
        difference.is_empty()
    })
}

/// F-value from regression scoring function.
///
/// Computes the F-statistic for the significance of the linear relationship
/// between each feature and a continuous target:
///
/// ```text
/// F = r² / (1 - r²) * (n - 2)
/// ```
///
/// Where `r` is the Pearson correlation between the feature and the target and
/// `n` is the number of usable observations. Higher F-values indicate a
/// stronger linear relationship. A feature whose values lie exactly on a line
/// with the target scores positive infinity; any other feature stays finite,
/// even when its squared correlation rounds to one. A constant feature, a
/// constant target, and any feature with fewer than three usable observations
/// score zero. Rows with a null or non-finite feature or target value are
/// excluded per column, and `n` is the number of remaining observations. Deviations outside the
/// finite `f64` range are rejected with [`Error::InvalidInput`]; center or
/// scale the feature and target before scoring.
///
/// Requires the target column to be [`Float64`](DataType::Float64).
pub struct FRegression;

impl FRegression {
    /// Create a new `FRegression` scorer.
    pub fn new() -> Self {
        Self
    }
}

impl Default for FRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl ScoreFunction for FRegression {
    fn serde_name(&self) -> Option<&'static str> {
        Some(F_REGRESSION_NAME)
    }

    fn score(&self, x: &DataFrame, y: &Column) -> Result<Vec<(String, f64)>> {
        let y_ca = y.as_materialized_series().f64().map_err(|_| {
            Error::InvalidInput(format!(
                "FRegression: target column '{}' has dtype {}; expected Float64. \
                     The target must be numeric (continuous) for the regression F-test.",
                y.name(),
                y.dtype()
            ))
        })?;
        let y_vals: Vec<Option<f64>> = y_ca.iter().collect();

        if y_vals.len() != x.height() {
            return Err(Error::InvalidInput(format!(
                "FRegression: feature rows ({}) and target rows ({}) don't match.",
                x.height(),
                y_vals.len()
            )));
        }

        score_columns(x, |name, ca| {
            let observed: Vec<(f64, f64)> = ca
                .iter()
                .zip(&y_vals)
                .filter_map(|(xv, &yv)| match (xv, yv) {
                    (Some(value), Some(target)) if value.is_finite() && target.is_finite() => {
                        Some((value, target))
                    }
                    _ => None,
                })
                .collect();

            let n = observed.len() as f64;
            if n < 3.0 {
                // Fewer than three usable rows leaves no degrees of freedom.
                return Ok(0.0);
            }

            let (feature_origin, target_origin) = observed[0];
            let feature_mean_offset = observed
                .iter()
                .map(|(value, _)| value - feature_origin)
                .sum::<f64>()
                / n;
            let target_mean_offset = observed
                .iter()
                .map(|(_, target)| target - target_origin)
                .sum::<f64>()
                / n;

            // Collect deviations first, then scale feature and target
            // deviations by their own maxima before squaring (gh-268): at
            // 1e200 magnitudes the raw squares overflow and r² becomes NaN.
            // r² is invariant under independent rescales of the two
            // deviation vectors, so the F-statistic is unchanged.
            let feature_devs: Vec<f64> = observed
                .iter()
                .map(|&(value, _)| (value - feature_origin) - feature_mean_offset)
                .collect();
            let target_devs: Vec<f64> = observed
                .iter()
                .map(|&(_, target)| (target - target_origin) - target_mean_offset)
                .collect();

            let mut feature_scale = 0.0f64;
            let mut target_scale = 0.0f64;
            for (&feature_dev, &target_dev) in feature_devs.iter().zip(&target_devs) {
                feature_scale = feature_scale.max(feature_dev.abs());
                target_scale = target_scale.max(target_dev.abs());
            }

            // Centering happens before the scales are derived. A finite input
            // can still produce a non-finite deviation, and the squares below
            // would become NaN. Reject it instead, as gh-268 permits.
            if !feature_scale.is_finite() || !target_scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "FRegression: column '{name}' has deviations outside the finite f64 range. \
                     Center or scale the feature and target before scoring."
                )));
            }

            let mut ss_feature = 0.0;
            let mut ss_target = 0.0;
            let mut ss_cross = 0.0;
            for (&feature_dev, &target_dev) in feature_devs.iter().zip(&target_devs) {
                if feature_scale > 0.0 && target_scale > 0.0 {
                    let fs = feature_dev / feature_scale;
                    let ts = target_dev / target_scale;
                    ss_feature += fs * fs;
                    ss_target += ts * ts;
                    ss_cross += fs * ts;
                }
            }

            let f_stat = if ss_feature == 0.0 || ss_target == 0.0 {
                // A constant feature or a constant target has no defined
                // correlation, so there is no evidence of a linear relation.
                0.0
            } else {
                let r_squared = (ss_cross * ss_cross) / (ss_feature * ss_target);
                if r_squared < NEAR_PERFECT_R_SQUARED {
                    r_squared / (1.0 - r_squared) * (n - 2.0)
                } else if exactly_linear(&observed) {
                    f64::INFINITY
                } else {
                    // `1 - r²` is mostly rounding error this close to one, and
                    // can be zero for an imperfect fit (gh-502). The residuals
                    // do not subtract two nearly equal sums.
                    let slope = ss_cross / ss_feature;
                    let residuals: Vec<f64> = feature_devs
                        .iter()
                        .zip(&target_devs)
                        .map(|(&feature_dev, &target_dev)| {
                            target_dev / target_scale - slope * (feature_dev / feature_scale)
                        })
                        .collect();
                    // The rounded means can leave a common offset.
                    let offset = residuals.iter().sum::<f64>() / n;
                    let ss_residual: f64 = residuals.iter().map(|r| (r - offset).powi(2)).sum();
                    // Residuals below the rounding of the deviations carry no
                    // information; the floor keeps the score finite.
                    let floor = n * f64::EPSILON * f64::EPSILON;
                    ss_cross * slope / ss_residual.max(floor) * (n - 2.0)
                }
            };

            Ok(f_stat)
        })
    }
}

/// Select the top `k` features according to a [`ScoreFunction`].
///
/// `SelectKBest` is supervised: it implements [`FitSupervised`] and requires a
/// target `y` at `fit` time. Only `Float64` feature columns are scored; columns
/// of other dtypes are silently skipped. The target `y` must be a single
/// column; further validation is delegated to the selected [`ScoreFunction`].
/// [`FClassif`] requires at least two
/// distinct classes and accepts `Float64`, `String`, or `Categorical` class
/// labels. [`FRegression`] accepts a continuous `Float64` target; a constant
/// target is also allowed and gives every feature a score of `0.0`. Custom
/// [`ScoreFunction`] implementations define their own target requirements.
///
/// # Example
///
/// ```rust
/// use featrs::feature_selection::SelectKBest;
/// use featrs::feature_selection::select_kbest::FClassif;
/// use featrs::traits::{FitSupervised, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let a = Column::from(Series::new("noise".into(), &[1.0_f64, 2.0, 3.0, 4.0]));
/// let b = Column::from(Series::new("signal".into(), &[0.0_f64, 1.0, 2.0, 10.0]));
/// let features = DataFrame::new(4, vec![a, b])?;
///
/// let target = Column::from(Series::new("y".into(), &[0.0_f64, 0.0, 1.0, 1.0]));
/// let y = DataFrame::new(4, vec![target])?;
///
/// let mut skb = SelectKBest::new(1, Box::new(FClassif::new()));
/// skb.fit(features.clone(), y.clone())?;
/// let selected = skb.transform(features)?;
/// assert_eq!(selected.width(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SelectKBest {
    fitted: bool,
    k: usize,
    #[cfg_attr(feature = "serde", serde(with = "score_fn_serde"))]
    score_fn: Box<dyn ScoreFunction>,
    selected_columns: Option<Vec<String>>,
    #[cfg_attr(
        feature = "serde",
        serde(default, with = "crate::util::serde_f64::opt_named")
    )]
    scores: Option<Vec<(String, f64)>>,
}

impl SelectKBest {
    /// Create a new `SelectKBest` transformer.
    ///
    /// * `k` — number of top features to keep
    /// * `score_fn` — scoring function (e.g. [`FClassif`])
    pub fn new(k: usize, score_fn: Box<dyn ScoreFunction>) -> Self {
        Self {
            fitted: false,
            k,
            score_fn,
            selected_columns: None,
            scores: None,
        }
    }

    /// Returns the scores for each feature from the last `fit`.
    ///
    /// Returns `None` if not fitted yet. The list is sorted highest-score first.
    pub fn scores(&self) -> Option<&[(String, f64)]> {
        self.scores.as_deref()
    }
}

impl FitSupervised<DataFrame, DataFrame> for SelectKBest {
    type Output = ();

    fn fit(&mut self, x: DataFrame, y: DataFrame) -> Result<()> {
        // Reset first so a failed re-fit cannot leave the previous selection
        // usable by transform.
        self.fitted = false;
        self.selected_columns = None;
        self.scores = None;
        if x.width() == 0 {
            return Err(Error::InvalidInput(
                "SelectKBest.fit received a DataFrame with 0 columns.".into(),
            ));
        }
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "SelectKBest.fit received a DataFrame with 0 rows. \
                 Provide at least one row."
                    .into(),
            ));
        }
        if self.k == 0 {
            return Err(Error::InvalidInput(
                "SelectKBest: k must be greater than 0, got 0. \n\
                 Choose k >= 1 to select at least one feature."
                    .into(),
            ));
        }
        super::require_single_target(&y, "SelectKBest")?;
        let y_col = &y.columns()[0];
        let mut scores = self.score_fn.score(&x, y_col)?;

        if scores.is_empty() {
            return Err(Error::InvalidInput(
                "SelectKBest: no f64 columns found to score. \
                 SelectKBest operates on Float64 columns only."
                    .into(),
            ));
        }

        // Ties keep the input-column order, whichever order the scorer
        // returned its pairs in; -0.0 and 0.0 are the same score.
        let mut positions = std::collections::HashMap::with_capacity(x.width());
        for (i, name) in x.get_column_names().iter().enumerate() {
            positions.entry(name.as_str()).or_insert(i);
        }
        let position_of = |name: &str| positions.get(name).copied().unwrap_or(usize::MAX);
        let normalized = |v: f64| if v == 0.0 { 0.0 } else { v };
        // NaN ranks after every number, -inf included (issue #226).
        scores.sort_by(|a, b| {
            a.1.is_nan()
                .cmp(&b.1.is_nan())
                .then_with(|| normalized(b.1).total_cmp(&normalized(a.1)))
                .then_with(|| position_of(&a.0).cmp(&position_of(&b.0)))
        });

        let k = self.k.min(scores.len());
        let top: Vec<String> = scores.iter().take(k).map(|(n, _)| n.clone()).collect();
        let selected = super::in_input_order(&x, &top);

        self.scores = Some(scores);
        self.selected_columns = Some(selected);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for SelectKBest {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let cols = fitted_state_by(
            self.fitted,
            self.selected_columns.as_ref(),
            "SelectKBest",
            "fit(dataframe, target)",
            "transform",
        )?;
        if cols.is_empty() {
            // Should not happen if fit succeeded, but handle gracefully
            return Err(Error::Computation(
                "SelectKBest: no columns were selected. \
                 This may mean the scoring function returned no valid scores."
                    .into(),
            ));
        }
        super::take_columns(&x, cols)
    }
}

impl FeatureNamesOut for SelectKBest {
    /// The learned column subset, in input column order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        subset_names(
            self.fitted,
            "SelectKBest",
            self.selected_columns.as_deref(),
            input_columns,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn make_features() -> DataFrame {
        let a = Column::from(Series::new(
            "noise".into(),
            &[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0],
        ));
        let b = Column::from(Series::new(
            "signal".into(),
            &[0.0f64, 1.0, 2.0, 10.0, 11.0, 12.0],
        ));
        DataFrame::new(6, vec![a, b]).unwrap()
    }

    fn make_target_col() -> Column {
        Column::from(Series::new(
            "target".into(),
            &[0.0f64, 0.0, 0.0, 1.0, 1.0, 1.0],
        ))
    }

    #[test]
    fn test_f_classif_large_magnitudes_do_not_overflow() {
        // gh-268: a perfectly separating feature at 1e200 scale used to score
        // NaN (the sums of squares overflowed) while an unrelated noise
        // feature scored 0.0, so SelectKBest kept the noise.
        let signal = Column::from(Series::new(
            "signal".into(),
            &[1e200f64, 2e200, 3e200, 4e200],
        ));
        let noise = Column::from(Series::new("noise".into(), &[5.0f64, 11.0, 7.0, 13.0]));
        let target = Column::from(Series::new("t".into(), &[0.0f64, 0.0, 1.0, 1.0]));
        let features = DataFrame::new(4, vec![noise, signal]).unwrap();
        let y = DataFrame::new(4, vec![target.clone()]).unwrap();

        let scores = FClassif.score(&features, &target).unwrap();
        let signal_score = scores.iter().find(|(name, _)| name == "signal").unwrap().1;
        let noise_score = scores.iter().find(|(name, _)| name == "noise").unwrap().1;
        assert!(signal_score.is_finite(), "signal scored {signal_score}");
        assert!(signal_score > noise_score);

        let mut selector = SelectKBest::new(1, Box::new(FClassif::new()));
        selector.fit(features.clone(), y).unwrap();
        assert_eq!(
            selector.transform(features).unwrap().get_column_names(),
            &["signal"]
        );
    }

    #[test]
    fn test_f_classif_scores_class_names_as_their_indices() {
        // gh-692: string and categorical labels score as the integer labels do,
        // whichever index each class gets; nulls are still excluded.
        let features = DataFrame::new(
            6,
            vec![
                Column::from(Series::new("a".into(), &[1.0f64, 2.0, 2.5, 7.0, 8.0, 3.0])),
                Column::from(Series::new("b".into(), &[4.0f64, 1.0, 3.0, 2.0, 6.0, 5.0])),
            ],
        )
        .unwrap();
        let numeric = Column::from(Series::new(
            "t".into(),
            &[
                Some(0.0f64),
                Some(0.0),
                Some(1.0),
                Some(2.0),
                Some(2.0),
                None,
            ],
        ));
        let expected = FClassif.score(&features, &numeric).unwrap();
        for labels in [
            [
                Some("cat"),
                Some("cat"),
                Some("dog"),
                Some("eel"),
                Some("eel"),
                None,
            ],
            [
                Some("eel"),
                Some("eel"),
                Some("dog"),
                Some("cat"),
                Some("cat"),
                None,
            ],
        ] {
            let names = Column::from(Series::new("t".into(), &labels));
            let categorical = names
                .cast(&DataType::from_categories(Categories::global()))
                .unwrap();
            for target in [names, categorical] {
                let scores = FClassif.score(&features, &target).unwrap();
                for ((name, got), (_, want)) in scores.iter().zip(&expected) {
                    assert_relative_eq!(*got, *want, max_relative = 1e-12);
                    assert!(name == "a" || name == "b");
                }
            }
        }
        let names = Column::from(Series::new("t".into(), &["x", "y", "x", "y", "x", "y"]));
        assert!(matches!(
            FRegression.score(&features, &names),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn test_f_regression_large_magnitudes_do_not_overflow() {
        // gh-268: the regression path squares feature and target deviations
        // independently, so both must be scaled before squaring.
        let linear = Column::from(Series::new(
            "linear".into(),
            &[1e200f64, 2e200, 3e200, 4e200],
        ));
        let noise = Column::from(Series::new("noise".into(), &[11.0f64, 5.0, 13.0, 7.0]));
        // A target that tracks the feature but is not perfectly linear, so
        // r² < 1 and the F-statistic is finite rather than the documented
        // positive-infinity for a perfect fit.
        let target = Column::from(Series::new("t".into(), &[1.0f64, 2.0, 3.5, 4.0]));
        let features = DataFrame::new(4, vec![noise, linear]).unwrap();

        let scores = FRegression.score(&features, &target).unwrap();
        let linear_score = scores.iter().find(|(name, _)| name == "linear").unwrap().1;
        let noise_score = scores.iter().find(|(name, _)| name == "noise").unwrap().1;
        assert!(linear_score.is_finite(), "linear scored {linear_score}");
        assert!(linear_score > noise_score);
    }

    #[test]
    fn test_f_classif_rejects_deviations_outside_finite_range() {
        // Centering overflows before the scale is derived, so the scaled sums
        // cannot recover. Reject the input instead of reporting a silent 0.0.
        let signal = Column::from(Series::new("signal".into(), &[0.0f64, 0.0, 1e308, 1e308]));
        let target = Column::from(Series::new("t".into(), &[0.0f64, 0.0, 1.0, 1.0]));
        let features = DataFrame::new(4, vec![signal]).unwrap();

        let err = FClassif.score(&features, &target).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("finite f64 range")),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_f_regression_rejects_deviations_outside_finite_range() {
        let linear = Column::from(Series::new(
            "linear".into(),
            &[0.0f64, 5e307, 1e308, 1.5e308],
        ));
        let target = Column::from(Series::new("t".into(), &[0.0f64, 1.0, 2.0, 3.0]));
        let features = DataFrame::new(4, vec![linear]).unwrap();

        let err = FRegression.score(&features, &target).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("finite f64 range")),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[test]
    fn test_f_classif_underflow_matches_ordinary_scale() {
        // The other half of gh-268: 1e-200 inputs used to score 0.0. The
        // rescale must give the same score as the ordinary-scale column.
        let tiny = Column::from(Series::new(
            "tiny".into(),
            &[1e-200f64, 1.1e-200, 3e-200, 3.1e-200],
        ));
        let normal = Column::from(Series::new("normal".into(), &[1.0f64, 1.1, 3.0, 3.1]));
        let target = Column::from(Series::new("t".into(), &[0.0f64, 0.0, 1.0, 1.0]));
        let f = FClassif::new();
        let tiny_score = f
            .score(&DataFrame::new(4, vec![tiny]).unwrap(), &target)
            .unwrap()[0]
            .1;
        let normal_score = f
            .score(&DataFrame::new(4, vec![normal]).unwrap(), &target)
            .unwrap()[0]
            .1;

        assert!(tiny_score.is_finite(), "tiny scored {tiny_score}");
        assert!(
            (tiny_score - normal_score).abs() / normal_score < 1e-12,
            "tiny={tiny_score} normal={normal_score}"
        );
    }

    #[test]
    fn test_select_kbest_f_classif() {
        let mut skb = SelectKBest::new(1, Box::new(FClassif::new()));
        let features = make_features();
        let y = DataFrame::new(6, vec![make_target_col()]).unwrap();

        skb.fit(features.clone(), y).unwrap();
        let result = skb.transform(features).unwrap();

        assert_eq!(result.width(), 1);
        assert_eq!(result.get_column_names()[0].as_str(), "signal");
    }

    proptest::proptest! {
        /// Scoring a column from the shared class groups gives the bits of
        /// regrouping the target for it, and is refused only for a non-finite
        /// value or an error.
        #[test]
        fn test_f_classif_shared_groups_match_regrouping(
            rows in proptest::collection::vec(
                (
                    proptest::option::weighted(0.8, -1e3..1e3_f64),
                    proptest::option::weighted(0.9, 0..6_u8),
                ),
                1..80,
            ),
            non_finite in proptest::option::weighted(0.2, (0..80_usize, 0..3_usize)),
        ) {
            let (mut values, targets): (Vec<Option<f64>>, Vec<Option<u8>>) =
                rows.into_iter().unzip();
            if let Some((row, kind)) = non_finite {
                let row = row % values.len();
                values[row] = Some([f64::NAN, f64::INFINITY, f64::NEG_INFINITY][kind]);
            }
            let y_vals: Vec<Option<f64>> = targets.iter().map(|y| y.map(f64::from)).collect();
            let mut classes: Vec<f64> = y_vals.iter().flatten().copied().collect();
            classes.sort_by(f64::total_cmp);
            classes.dedup();

            // Split the column in two chunks to cover the rechunked path.
            let (head, tail) = values.split_at(values.len() / 2);
            let mut ca = Float64Chunked::new("x".into(), head);
            ca.append(&Float64Chunked::new("x".into(), tail)).unwrap();

            let fast = f_from_groups(&ca, &y_vals, &ClassGroups::new(&y_vals, &classes));
            let reference = f_from_labels("x", &ca, &y_vals);
            let observed_non_finite = values
                .iter()
                .zip(&y_vals)
                .any(|(x, y)| y.is_some() && x.is_some_and(|x| !x.is_finite()));
            match fast {
                Some(score) => {
                    proptest::prop_assert!(!observed_non_finite);
                    proptest::prop_assert_eq!(score.to_bits(), reference.unwrap().to_bits());
                }
                None => proptest::prop_assert!(observed_non_finite || reference.is_err()),
            }
        }
    }

    /// The first failing column is reported, also when columns are scored in
    /// parallel, and later columns that fail sooner do not replace it.
    #[test]
    fn test_f_classif_reports_the_first_failing_column() {
        let n = 20_000;
        let ordinary = |name: &str| {
            let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
            Column::new(name.into(), values)
        };
        // Usable in class 0 only, which takes a full scan to notice.
        let one_class: Vec<Option<f64>> = (0..n).map(|i| (i % 2 == 0).then_some(1.0)).collect();
        let mut columns = vec![ordinary("a"), Column::new("one_class".into(), one_class)];
        for i in 0..16 {
            columns.push(Column::new(
                format!("empty{i}").into(),
                vec![None::<f64>; n],
            ));
        }
        let x = DataFrame::new(n, columns).unwrap();
        let labels: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();

        let err = FClassif
            .score(&x, &Column::new("y".into(), labels))
            .unwrap_err();
        assert!(err.to_string().contains("'one_class'"), "{err}");
    }

    #[test]
    fn test_f_classif_many_interleaved_classes() {
        let target: Vec<f64> = (0..32).map(|i| (i % 16) as f64).collect();
        let feature: Vec<f64> = (0..32)
            .map(|i| 2.0 * (i % 16) as f64 + 2.0 * (i / 16) as f64)
            .collect();
        let features =
            DataFrame::new(32, vec![Column::from(Series::new("x".into(), feature))]).unwrap();
        let target = Column::from(Series::new("y".into(), target));
        let score = FClassif.score(&features, &target).unwrap()[0].1;
        assert!((score - 272.0 / 3.0).abs() < 1e-10, "{score}");
    }

    /// #275: labels closer than any tolerance are still distinct classes, so
    /// each row joins exactly one group. With 5e-11 in place of 1.0 the groups
    /// are the same as in `test_f_classif_many_interleaved_classes`.
    #[test]
    fn test_f_classif_near_duplicate_labels_are_distinct_classes() {
        let target: Vec<f64> = (0..32)
            .map(|i| if i % 16 == 1 { 5e-11 } else { (i % 16) as f64 })
            .collect();
        let feature: Vec<f64> = (0..32)
            .map(|i| 2.0 * (i % 16) as f64 + 2.0 * (i / 16) as f64)
            .collect();
        let features =
            DataFrame::new(32, vec![Column::from(Series::new("x".into(), feature))]).unwrap();
        let target = Column::from(Series::new("y".into(), target));
        let score = FClassif.score(&features, &target).unwrap()[0].1;
        assert!((score - 272.0 / 3.0).abs() < 1e-10, "{score}");
    }

    /// #275: the issue's three-class repro scores the same whether the middle
    /// label sits within 1e-10 of another class or far from it.
    #[test]
    fn test_f_classif_few_near_duplicate_labels_match_separated_labels() {
        let x = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "f".into(),
                &[0.0f64, 1.0, 2.0, 3.0],
            ))],
        )
        .unwrap();
        let near = Column::from(Series::new("y".into(), &[0.0f64, 1e-11, 1.0, 1.0]));
        let apart = Column::from(Series::new("y".into(), &[0.0f64, 0.5, 1.0, 1.0]));
        let near = FClassif.score(&x, &near).unwrap()[0].1;
        let apart = FClassif.score(&x, &apart).unwrap()[0].1;
        assert_eq!(near, apart);
        assert!((apart - 4.5).abs() < 1e-12, "{apart}");
    }

    /// #269: a NaN or infinite label is rejected instead of panicking.
    #[test]
    fn test_f_classif_rejects_non_finite_targets() {
        let x = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "f".into(),
                &[0.0f64, 1.0, 2.0, 3.0],
            ))],
        )
        .unwrap();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let y = Column::from(Series::new("y".into(), &[0.0f64, 0.0, 1.0, bad]));
            match FClassif.score(&x, &y) {
                Err(Error::InvalidInput(msg)) => assert!(msg.contains("non-finite"), "{msg}"),
                other => panic!("expected InvalidInput for {bad}, got {other:?}"),
            }
        }
    }

    /// Signed zeros are one class: `dedup` merges them, and grouping must too.
    #[test]
    fn test_f_classif_signed_zero_labels_are_one_class() {
        let x = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "f".into(),
                &[0.0f64, 1.0, 2.0, 3.0],
            ))],
        )
        .unwrap();
        let mixed = Column::from(Series::new("y".into(), &[-0.0f64, 0.0, 1.0, 1.0]));
        let plain = Column::from(Series::new("y".into(), &[0.0f64, 0.0, 1.0, 1.0]));
        assert_eq!(
            FClassif.score(&x, &mixed).unwrap(),
            FClassif.score(&x, &plain).unwrap()
        );
    }

    #[test]
    fn test_f_classif_perfect_separator_scores_infinity() {
        let features = DataFrame::new(
            4,
            vec![
                Column::from(Series::new("constant".into(), &[5.0_f64; 4])),
                Column::from(Series::new("perfect".into(), &[0.0_f64, 0.0, 1.0, 1.0])),
            ],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0, 1.0]));

        let scores = FClassif::new().score(&features, &target).unwrap();

        assert_eq!(scores[0], ("constant".to_string(), 0.0));
        assert_eq!(scores[1].0, "perfect");
        assert_eq!(scores[1].1, f64::INFINITY);
    }

    #[test]
    fn test_f_classif_singleton_classes_score_zero() {
        for values in [&[0.0_f64, 1.0][..], &[0.0_f64, 1.0, 2.0][..]] {
            let feature = Column::from(Series::new("feature".into(), values));
            let target = Column::from(Series::new("target".into(), values));
            let features = DataFrame::new(values.len(), vec![feature]).unwrap();

            let scores = FClassif::new().score(&features, &target).unwrap();

            assert_eq!(scores, vec![("feature".to_string(), 0.0)]);
        }
    }

    #[test]
    fn test_f_classif_decimal_constant_scores_zero() {
        let features = DataFrame::new(
            3,
            vec![Column::from(Series::new(
                "constant".into(),
                &[0.1_f64, 0.1, 0.1],
            ))],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0]));

        let scores = FClassif::new().score(&features, &target).unwrap();

        assert_eq!(scores, vec![("constant".to_string(), 0.0)]);
    }

    #[test]
    fn test_f_classif_decimal_perfect_separator_scores_infinity() {
        let features = DataFrame::new(
            5,
            vec![Column::from(Series::new(
                "perfect".into(),
                &[0.1_f64, 0.1, 0.1, 0.2, 0.2],
            ))],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 0.0, 1.0, 1.0]));

        let scores = FClassif::new().score(&features, &target).unwrap();

        assert_eq!(scores, vec![("perfect".to_string(), f64::INFINITY)]);
    }

    #[test]
    fn test_f_classif_preserves_one_ulp_variance_at_large_scale() {
        let low = 1.0e9_f64;
        let low_next = f64::from_bits(low.to_bits() + 1);
        let high = low + 1_000.0;
        let high_next = f64::from_bits(high.to_bits() + 1);
        let features = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "varying".into(),
                &[low, low_next, high, high_next],
            ))],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0, 1.0]));

        let scores = FClassif::new().score(&features, &target).unwrap();

        assert!(scores[0].1.is_finite());
        assert!(scores[0].1 > 0.0);
    }

    #[test]
    fn test_f_classif_keeps_half_ulp_means_centered() {
        let base = 1.0e16_f64;
        let next = f64::from_bits(base.to_bits() + 1);
        let next_next = f64::from_bits(base.to_bits() + 2);
        let features = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "centered".into(),
                &[base, next, next, next_next],
            ))],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0, 1.0]));

        let scores = FClassif::new().score(&features, &target).unwrap();

        assert_eq!(scores, vec![("centered".to_string(), 2.0)]);
    }

    #[test]
    fn test_f_classif_partial_null_uses_observed_degrees_of_freedom() {
        let features = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "partial".into(),
                &[Some(0.0_f64), None, Some(2.0), Some(4.0)],
            ))],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0, 1.0]));

        let scores = FClassif::new().score(&features, &target).unwrap();

        assert_eq!(scores[0].0, "partial");
        assert!((scores[0].1 - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_f_classif_null_target_preserves_row_alignment() {
        let features = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "aligned".into(),
                &[0.0_f64, 1_000.0, 2.0, 4.0],
            ))],
        )
        .unwrap();
        let target = Column::from(Series::new(
            "target".into(),
            &[Some(0.0_f64), None, Some(1.0), Some(1.0)],
        ));

        let scores = FClassif::new().score(&features, &target).unwrap();

        assert_eq!(scores[0].0, "aligned");
        assert!((scores[0].1 - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_f_classif_validates_physical_target_row_count() {
        let features = DataFrame::new(
            3,
            vec![Column::from(Series::new(
                "feature".into(),
                &[0.0_f64, 1.0, 2.0],
            ))],
        )
        .unwrap();
        let target = Column::from(Series::new(
            "target".into(),
            &[Some(0.0_f64), None, Some(1.0), Some(1.0)],
        ));

        let error = FClassif::new().score(&features, &target).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("feature rows (3) and target rows (4) don't match")
        );
    }

    #[test]
    fn test_select_kbest_ranks_partial_null_feature_by_observed_rows() {
        let features = DataFrame::new(
            4,
            vec![
                Column::from(Series::new(
                    "partial".into(),
                    &[Some(0.0_f64), None, Some(2.0), Some(4.0)],
                )),
                Column::from(Series::new("complete".into(), &[0.0_f64, 2.0, 3.0, 5.0])),
            ],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0, 1.0]));
        let y = DataFrame::new(4, vec![target]).unwrap();
        let mut skb = SelectKBest::new(1, Box::new(FClassif::new()));

        skb.fit(features.clone(), y).unwrap();

        assert_eq!(skb.scores().unwrap()[0], ("complete".to_string(), 4.5));
        assert_eq!(
            skb.transform(features).unwrap().get_column_names(),
            &["complete"]
        );
    }

    #[test]
    fn test_select_kbest_ranks_singleton_classes_below_a_finite_score() {
        let partial = Column::from(Series::new(
            "partial".into(),
            &[Some(0.0_f64), None, Some(1.0), Some(2.0), None],
        ));
        let complete = Column::from(Series::new(
            "complete".into(),
            &[0.0_f64, 1.0, 2.0, 3.0, 4.0],
        ));
        let features = DataFrame::new(5, vec![partial, complete]).unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0, 2.0, 2.0]));
        let y = DataFrame::new(5, vec![target]).unwrap();
        let mut skb = SelectKBest::new(1, Box::new(FClassif::new()));

        skb.fit(features.clone(), y).unwrap();

        assert_eq!(
            skb.transform(features).unwrap().get_column_names(),
            &["complete"]
        );
        let scores = skb.scores().unwrap();
        assert!(scores[0].1.is_finite() && scores[0].1 > 0.0);
        assert_eq!(scores[1], ("partial".to_string(), 0.0));
    }

    #[test]
    fn test_f_classif_all_null_feature_errors() {
        let features = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "all_null".into(),
                &[None::<f64>; 4],
            ))],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0, 1.0]));

        let error = FClassif::new().score(&features, &target).unwrap_err();

        assert!(error.to_string().contains("no finite values"));
    }

    #[test]
    fn test_f_classif_feature_with_one_observed_class_errors() {
        let features = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "one_class".into(),
                &[Some(0.0_f64), Some(1.0), None, None],
            ))],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0, 1.0]));

        let error = FClassif::new().score(&features, &target).unwrap_err();

        assert!(error.to_string().contains("only one target class"));
    }

    #[test]
    fn test_score_selectors_emit_selected_columns_in_input_order() {
        // "perfect" scores highest but comes last, so a score-ordered output
        // would put it first (#687).
        let features = df!(
            "weak" => [0.0f64, 0.4, 0.2, 0.9, 1.0, 0.6],
            "flat" => [1.0f64, 2.0, 1.0, 2.0, 1.0, 2.0],
            "perfect" => [0.0f64, 0.0, 0.0, 1.0, 1.0, 1.0]
        )
        .unwrap();
        let y = DataFrame::new(6, vec![make_target_col()]).unwrap();
        let names = |df: DataFrame| -> Vec<String> {
            df.get_column_names()
                .iter()
                .map(|n| n.to_string())
                .collect()
        };

        let mut skb = SelectKBest::new(2, Box::new(FClassif::new()));
        skb.fit(features.clone(), y.clone()).unwrap();
        assert_eq!(skb.scores().unwrap()[0].0, "perfect");
        assert_eq!(
            names(skb.transform(features.clone()).unwrap()),
            ["weak", "perfect"]
        );

        let mut sp = crate::feature_selection::SelectPercentile::new().percentile(50.0);
        sp.fit(features.clone(), y.clone()).unwrap();
        assert_eq!(
            names(sp.transform(features.clone()).unwrap()),
            ["weak", "perfect"]
        );

        let mut mi = crate::feature_selection::MutualInformationSelector::new().k(2);
        mi.fit(features.clone(), y).unwrap();
        let top: Vec<&str> = mi.scores().unwrap()[..2]
            .iter()
            .map(|(n, _)| n.as_str())
            .collect();
        let expected: Vec<&str> = ["weak", "flat", "perfect"]
            .into_iter()
            .filter(|n| top.contains(n))
            .collect();
        assert_eq!(names(mi.transform(features).unwrap()), expected);
    }

    #[test]
    fn test_select_kbest_ranks_perfect_separator_first() {
        let features = DataFrame::new(
            6,
            vec![
                make_features().column("signal").unwrap().clone(),
                Column::from(Series::new(
                    "perfect".into(),
                    &[0.0_f64, 0.0, 0.0, 1.0, 1.0, 1.0],
                )),
            ],
        )
        .unwrap();
        let y = DataFrame::new(6, vec![make_target_col()]).unwrap();
        let mut skb = SelectKBest::new(1, Box::new(FClassif::new()));

        skb.fit(features.clone(), y).unwrap();

        assert_eq!(skb.scores().unwrap()[0].0, "perfect");
        let selected = skb.transform(features).unwrap();
        assert_eq!(selected.get_column_names(), &["perfect"]);
    }

    /// Scorer returning fixed scores, so ranking can be tested on any score.
    struct FixedScores(Vec<(&'static str, f64)>);

    impl ScoreFunction for FixedScores {
        fn score(&self, _x: &DataFrame, _y: &Column) -> Result<Vec<(String, f64)>> {
            Ok(self
                .0
                .iter()
                .map(|(name, score)| (name.to_string(), *score))
                .collect())
        }
    }

    #[test]
    fn test_select_kbest_ranks_nan_scores_after_every_number() {
        let x = DataFrame::new(
            4,
            vec![
                Column::from(Series::new("nan".into(), &[1.0_f64, 2.0, 3.0, 4.0])),
                Column::from(Series::new("neg_inf".into(), &[1.0_f64, 2.0, 3.0, 4.0])),
                Column::from(Series::new("low".into(), &[1.0_f64, 2.0, 3.0, 4.0])),
            ],
        )
        .unwrap();
        let y = DataFrame::new(4, vec![make_target_col().slice(0, 4)]).unwrap();
        let scores = vec![
            ("nan", f64::NAN),
            ("neg_inf", f64::NEG_INFINITY),
            ("low", -1.0),
        ];
        let mut skb = SelectKBest::new(2, Box::new(FixedScores(scores)));

        skb.fit(x.clone(), y).unwrap();

        let ranked: Vec<&str> = skb
            .scores()
            .unwrap()
            .iter()
            .map(|(n, _)| n.as_str())
            .collect();
        assert_eq!(ranked, ["low", "neg_inf", "nan"]);
        assert!(skb.scores().unwrap()[2].1.is_nan());
        assert_eq!(
            skb.transform(x).unwrap().get_column_names(),
            &["neg_inf", "low"]
        );
    }

    #[test]
    fn test_select_kbest_breaks_infinite_ties_by_input_order() {
        let features = DataFrame::new(
            4,
            vec![
                Column::from(Series::new("first".into(), &[0.0_f64, 0.0, 1.0, 1.0])),
                Column::from(Series::new("second".into(), &[2.0_f64, 2.0, 3.0, 3.0])),
            ],
        )
        .unwrap();
        let target = Column::from(Series::new("target".into(), &[0.0_f64, 0.0, 1.0, 1.0]));
        let y = DataFrame::new(4, vec![target]).unwrap();
        let mut skb = SelectKBest::new(2, Box::new(FClassif::new()));

        skb.fit(features, y).unwrap();

        let names: Vec<&str> = skb
            .scores()
            .unwrap()
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(names, ["first", "second"]);
    }

    /// #227: a failed re-fit leaves the selector unfitted, without scores.
    #[test]
    fn test_select_kbest_failed_refit_clears_state() {
        let mut sel = SelectKBest::new(1, Box::new(FClassif::new()));
        let target = DataFrame::new(6, vec![make_target_col()]).unwrap();
        sel.fit(make_features(), target).unwrap();

        let two_targets = DataFrame::new(
            6,
            vec![
                make_target_col(),
                make_target_col().with_name("other".into()),
            ],
        )
        .unwrap();
        assert!(sel.fit(make_features(), two_targets).is_err());
        assert!(sel.scores().is_none());
        assert!(matches!(
            sel.transform(make_features()).unwrap_err(),
            Error::NotFitted(_)
        ));
    }

    #[test]
    fn test_select_kbest_k_zero_rejected() {
        let mut skb = SelectKBest::new(0, Box::new(FClassif::new()));
        let features = make_features();
        let y = DataFrame::new(6, vec![make_target_col()]).unwrap();
        let result = skb.fit(features, y);
        assert!(result.is_err(), "k=0 should be rejected at fit time");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("k must be greater than 0"),
            "error message should mention k"
        );
    }

    #[test]
    fn test_select_kbest_zero_rows_rejected() {
        let mut skb = SelectKBest::new(1, Box::new(FRegression::new()));
        let features = make_features().slice(0, 0);
        let target = DataFrame::new(6, vec![make_target_col()])
            .unwrap()
            .slice(0, 0);

        let result = skb.fit(features, target);

        assert!(result.is_err(), "zero rows should be rejected at fit time");
        assert!(
            result.unwrap_err().to_string().contains("0 rows"),
            "error message should mention the zero row count"
        );
    }

    fn f_regression_scores(feature: Column, target: Column) -> Vec<(String, f64)> {
        let height = target.len();
        let x = DataFrame::new(height, vec![feature]).unwrap();
        FRegression::new().score(&x, &target).unwrap()
    }

    #[test]
    fn test_f_regression_perfect_linear_relation_scores_infinity() {
        let feature = Column::from(Series::new("linear".into(), &[0.0f64, 1.0, 2.0, 3.0, 4.0]));
        let target = Column::from(Series::new("target".into(), &[0.0f64, 1.0, 2.0, 3.0, 4.0]));

        let scores = f_regression_scores(feature, target);

        assert_eq!(scores, vec![("linear".to_string(), f64::INFINITY)]);
    }

    #[test]
    fn test_f_regression_near_perfect_stays_finite() {
        // gh-502: a 1e-9 residual rounds r² to exactly one, but the fit is
        // not exact. The score must stay finite and below the exact fit.
        let feature = Column::from(Series::new("near".into(), &[0.0f64, 1.0 + 1e-9, 2.0, 3.0]));
        let target = Column::from(Series::new("target".into(), &[0.0f64, 1.0, 2.0, 3.0]));

        let scores = f_regression_scores(feature, target);

        assert!(scores[0].1.is_finite(), "near scored {}", scores[0].1);
        assert!(scores[0].1 > 1e18, "near scored {}", scores[0].1);
    }

    #[test]
    fn test_f_regression_known_f_value() {
        // x = [0, 1, 2, 3], y = [0, 1, 1, 2] -> r² = 0.9, F = 0.9 / 0.1 * (4 - 2) = 18.
        let feature = Column::from(Series::new("feature".into(), &[0.0f64, 1.0, 2.0, 3.0]));
        let target = Column::from(Series::new("target".into(), &[0.0f64, 1.0, 1.0, 2.0]));

        let scores = f_regression_scores(feature, target);

        assert_eq!(scores[0].0, "feature");
        assert_relative_eq!(scores[0].1, 18.0, epsilon = 1e-9);
    }

    #[test]
    fn test_f_regression_excludes_non_finite_rows_pairwise() {
        let feature = Column::from(Series::new(
            "feature".into(),
            &[0.0, f64::NAN, 1.0, 9.0, 2.0, f64::INFINITY, 3.0, 9.0],
        ));
        let target = Column::from(Series::new(
            "target".into(),
            &[0.0, 9.0, 1.0, f64::NAN, 1.0, 9.0, 2.0, f64::NEG_INFINITY],
        ));

        let scores = f_regression_scores(feature, target);

        // The remaining pairs give r² = 0.9 and n = 4, so F = 18.
        assert_relative_eq!(scores[0].1, 18.0, epsilon = 1e-9);
    }

    #[test]
    fn test_f_regression_fewer_than_three_rows_scores_zero() {
        let feature = Column::from(Series::new(
            "sparse".into(),
            &[Some(1.0f64), None, Some(3.0)],
        ));
        let target = Column::from(Series::new("target".into(), &[1.0f64, 2.0, 3.0]));

        let scores = f_regression_scores(feature, target);

        assert_eq!(scores, vec![("sparse".to_string(), 0.0)]);
    }

    #[test]
    fn test_f_regression_excludes_null_rows_pairwise() {
        let feature = Column::from(Series::new(
            "partial".into(),
            &[Some(1.0f64), Some(2.0), None, Some(4.0), Some(5.0)],
        ));
        let target = Column::from(Series::new("target".into(), &[2.0f64, 4.0, 6.0, 8.0, 10.0]));

        let scores = f_regression_scores(feature, target);

        // The four usable rows are exactly linear.
        assert_eq!(scores, vec![("partial".to_string(), f64::INFINITY)]);
    }

    #[test]
    fn test_f_regression_excludes_null_target_rows() {
        let feature = Column::from(Series::new("linear".into(), &[1.0f64, 2.0, 3.0, 4.0, 5.0]));
        let target = Column::from(Series::new(
            "target".into(),
            &[Some(2.0f64), Some(4.0), None, Some(8.0), Some(10.0)],
        ));

        let scores = f_regression_scores(feature, target);

        // The four rows where both values are present are exactly linear.
        assert_eq!(scores, vec![("linear".to_string(), f64::INFINITY)]);
    }

    #[test]
    fn test_f_regression_three_rows_uses_one_degree_of_freedom() {
        // x = [0, 1, 2], y = [0, 1, 1] -> r² = 3/4, F = 0.75 / 0.25 * (3 - 2) = 3.
        let feature = Column::from(Series::new("feature".into(), &[0.0f64, 1.0, 2.0]));
        let target = Column::from(Series::new("target".into(), &[0.0f64, 1.0, 1.0]));

        let scores = f_regression_scores(feature, target);

        assert_eq!(scores[0].0, "feature");
        assert_relative_eq!(scores[0].1, 3.0, epsilon = 1e-9);
    }

    #[test]
    fn test_f_regression_constant_feature_scores_zero() {
        let feature = Column::from(Series::new("constant".into(), &[5.0f64; 4]));
        let target = Column::from(Series::new("target".into(), &[0.0f64, 1.0, 1.0, 2.0]));

        let scores = f_regression_scores(feature, target);

        assert_eq!(scores, vec![("constant".to_string(), 0.0)]);
    }

    #[test]
    fn test_f_regression_constant_target_scores_zero() {
        let feature = Column::from(Series::new("feature".into(), &[0.0f64, 1.0, 2.0, 3.0]));
        let target = Column::from(Series::new("target".into(), &[1.0f64; 4]));

        let scores = f_regression_scores(feature, target);

        assert_eq!(scores, vec![("feature".to_string(), 0.0)]);
    }

    #[test]
    fn test_f_regression_requires_float64_target() {
        let feature = Column::from(Series::new("feature".into(), &[0.0f64, 1.0, 2.0, 3.0]));
        let target = Column::from(Series::new("target".into(), &[0i64, 1, 1, 2]));

        let error = FRegression::new()
            .score(&DataFrame::new(4, vec![feature]).unwrap(), &target)
            .unwrap_err();

        assert!(
            error.to_string().contains("FRegression"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_f_regression_row_count_mismatch_errors() {
        let feature = Column::from(Series::new("feature".into(), &[0.0f64, 1.0, 2.0]));
        let target = Column::from(Series::new("target".into(), &[0.0f64, 1.0, 2.0, 3.0]));

        let error = FRegression::new()
            .score(&DataFrame::new(3, vec![feature]).unwrap(), &target)
            .unwrap_err();

        assert!(
            error
                .to_string()
                .contains("feature rows (3) and target rows (4) don't match"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_select_kbest_f_regression_picks_correlated_feature() {
        let linear = Column::from(Series::new(
            "linear".into(),
            &[0.0f64, 1.0, 2.0, 3.0, 4.0, 5.0],
        ));
        let noise = Column::from(Series::new(
            "noise".into(),
            &[5.0f64, 0.0, 5.0, 0.0, 5.0, 0.0],
        ));
        let features = DataFrame::new(6, vec![noise, linear]).unwrap();
        let target = Column::from(Series::new(
            "target".into(),
            &[0.0f64, 1.0, 2.0, 3.0, 4.0, 5.0],
        ));
        let mut skb = SelectKBest::new(1, Box::new(FRegression::new()));

        skb.fit(features.clone(), DataFrame::new(6, vec![target]).unwrap())
            .unwrap();

        assert_eq!(skb.scores().unwrap()[0].0, "linear");
        assert_eq!(
            skb.transform(features).unwrap().get_column_names(),
            &["linear"]
        );
    }
}
