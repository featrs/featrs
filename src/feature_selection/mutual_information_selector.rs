//! Mutual-information-based feature selection.
//!
//! [`MutualInformationSelector`] ranks the `Float64` features of a frame by an
//! estimate of their mutual information (MI) with a single target column and
//! keeps the top `k`. Unlike correlation, MI captures any dependency, not only
//! linear ones. It is the equivalent of scikit-learn's `mutual_info_classif` /
//! `mutual_info_regression` used with `SelectKBest`.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{fitted_state_by, subset_names};
use crate::traits::{Error, FitSupervised, Result, Transform};
use crate::util::{f64_column, require_f64_columns};
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use statrs::function::gamma::digamma;
use std::collections::{BinaryHeap, HashMap};

/// Whether the target of [`MutualInformationSelector`] is discrete or
/// continuous.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MITask {
    /// A discrete target (class labels), as with scikit-learn's
    /// `mutual_info_classif`.
    #[default]
    Classification,
    /// A continuous target, as with scikit-learn's `mutual_info_regression`.
    Regression,
}

/// Select the top `k` features by mutual information with the target.
///
/// `MutualInformationSelector` is supervised: it implements [`FitSupervised`]
/// and requires a target `y` at `fit` time. Only `Float64` feature columns are
/// scored; columns of other dtypes are silently skipped from the selection. The
/// target must be a single `Float64` column; with [`MITask::Classification`] it
/// may also hold `String` or `Categorical` class names.
///
/// # Estimator
///
/// Scores are estimated with the Kraskov-Stögbauer-Grassberger k-nearest
/// neighbour estimator (algorithm 1, *Estimating mutual information*, 2004)
/// using Chebyshev (max-norm) distances:
///
/// ```text
/// MI = ψ(k) + ψ(N) - <ψ(n_x + 1) + ψ(n_y + 1)>
/// ```
///
/// `k` is [`n_neighbors`](MutualInformationSelector::n_neighbors), `N` the
/// number of usable rows, `ψ` the digamma function, and `n_x` / `n_y` the number
/// of other rows closer to the row under consideration than its `k`-th nearest
/// neighbour in the joint feature/target space, measured in the feature space
/// and in the target space respectively. Pruning the marginal counts at the
/// joint neighbour's distance is what keeps the estimate insensitive to the
/// units each variable is measured in.
///
/// The feature — and, for [`MITask::Regression`], the target — is min-max
/// scaled to `[0, 1]` before the distances are taken. Mutual information is
/// invariant under rescaling either variable, but the max-norm distance is not,
/// so without scaling a feature whose values span wide units would dominate the
/// joint radius and flatten every score to zero.
///
/// The estimator is asymptotic, so estimates carry a finite-sample bias: with
/// few usable rows (in practice fewer than a few dozen) they are noisy, and an
/// independent feature can score slightly above zero. Negative estimates are
/// clamped to `0.0`, and a feature or target with a single distinct value is
/// scored exactly `0.0`. Features with many repeated values (a binary flag, for
/// instance) sit outside the estimator's assumption of continuous variables and
/// may be scored misleadingly.
///
/// # Target treatment
///
/// [`MITask::Regression`] treats the target as continuous and applies the
/// estimator above to both variables. [`MITask::Classification`] treats it as a
/// set of labels and scores the feature with the continuous/discrete estimator
/// of Ross (2014), the one scikit-learn's `mutual_info_classif` uses:
///
/// ```text
/// MI = ψ(N) + <ψ(k_i)> - <ψ(c_i)> - <ψ(m_i)>
/// ```
///
/// where `c_i` is the number of rows sharing row `i`'s label, `k_i` the smaller
/// of `n_neighbors` and `c_i - 1`, and `m_i` the number of rows of any label
/// within row `i`'s distance to its `k_i`-th same-label neighbour in the feature
/// space. Compared with running the continuous estimator on a jittered target,
/// this costs no arbitrary offset and does not depend on the order of the rows.
///
/// A row whose label occurs only once among a feature's usable rows has no
/// same-label neighbour and is dropped before that feature is scored, as in
/// scikit-learn: it is not counted in `N`, in any `m_i`, or in the range the
/// feature is scaled by, so adding or removing such rows never changes a score.
/// A feature left with fewer than two rows, or with a single label, is scored
/// `0.0`; when every label is unique, every feature scores `0.0`.
///
/// For [`MITask::Classification`], `n_neighbors` is clamped separately for
/// each class to `[1, class_size - 1]`, after singleton classes are excluded.
/// For [`MITask::Regression`], it is clamped per feature to
/// `[1, usable_rows - 1]`. The regression estimator counts marginal neighbours
/// using a strict distance comparison, excluding points tied at the joint
/// neighbour radius. Therefore, a neighbourhood of `usable_rows - 1` does not
/// necessarily produce a `0.0` score. For example, the paired feature and
/// target values `[(0, 0), (1, 1), (2, 2), (3, 3)]` score `1/3` when
/// `n_neighbors >= 3`. Large neighbourhoods can still make the estimate less
/// informative.
///
/// # Rows and columns
///
/// Only `Float64` feature columns are scored; columns of other dtypes are
/// silently skipped. Rows with a null or non-finite (`NaN`/`±Inf`) feature value
/// or target are excluded per feature column, so a column with missing values is
/// scored on the rows that remain. A column with fewer than two usable rows, or
/// with a single distinct value, is scored `0.0`. For [`MITask::Regression`]
/// the floor is three usable rows: the estimator scores any two distinct points
/// `ψ(2) - ψ(1) = 1` nat whatever their relationship to the target, so a column
/// with only two usable rows is scored `0.0` too.
///
/// Ties in the scores are broken by column name ascending, and a `k` larger than
/// the number of scored columns keeps every scored column.
///
/// # Cost
///
/// Each feature is sorted, and [`MITask::Regression`] also builds a k-d tree
/// over the feature/target points, so with a small `n_neighbors` fitting takes
/// roughly `O(rows × log(rows) × columns)` time. For regression the time also
/// grows with `n_neighbors`; once that is a sizeable share of the rows the
/// neighbours are found by brute force, in `O(rows²)` per feature.
///
/// With the `parallel` feature the columns are scored on the rayon thread
/// pool. The scores are identical to the sequential build.
///
/// Changing a setting after fitting requires a new fit.
///
/// # Example
///
/// ```rust
/// use featrs::feature_selection::mutual_information_selector::MutualInformationSelector;
/// use featrs::traits::{FitSupervised, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let signal = Column::from(Series::new(
///     "signal".into(),
///     &[0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
/// ));
/// let constant = Column::from(Series::new("constant".into(), &[5.0_f64; 12]));
/// let features = DataFrame::new(12, vec![signal, constant])?;
///
/// let target = Column::from(Series::new(
///     "y".into(),
///     &[0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
/// ));
/// let y = DataFrame::new(12, vec![target])?;
///
/// let mut mi = MutualInformationSelector::new().k(1);
/// mi.fit(features.clone(), y)?;
/// let selected = mi.transform(features)?;
/// assert_eq!(selected.get_column_names(), &["signal"]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MutualInformationSelector {
    fitted: bool,
    k: usize,
    task: MITask,
    n_neighbors: usize,
    selected_columns: Option<Vec<String>>,
    scores: Option<Vec<(String, f64)>>,
}

impl MutualInformationSelector {
    fn reset_fit(&mut self) {
        self.fitted = false;
        self.selected_columns = None;
        self.scores = None;
    }

    /// Create a new `MutualInformationSelector`.
    ///
    /// Defaults to `k = 10`, [`MITask::Classification`] and
    /// `n_neighbors = 3`.
    pub fn new() -> Self {
        Self {
            fitted: false,
            k: 10,
            task: MITask::Classification,
            n_neighbors: 3,
            selected_columns: None,
            scores: None,
        }
    }

    /// Set the number of top-scoring features to keep.
    ///
    /// A `k` of zero is rejected at `fit` time. A `k` larger than the number of
    /// scored columns keeps every scored column.
    pub fn k(mut self, k: usize) -> Self {
        self.k = k;
        self.reset_fit();
        self
    }

    /// Set whether the target is a discrete label ([`MITask::Classification`])
    /// or a continuous value ([`MITask::Regression`]).
    pub fn task(mut self, t: MITask) -> Self {
        self.task = t;
        self.reset_fit();
        self
    }

    /// Set the number of neighbors `k` used by the Kraskov estimator.
    pub fn n_neighbors(mut self, n: usize) -> Self {
        self.n_neighbors = n;
        self.reset_fit();
        self
    }

    /// Returns the mutual information score of each scored feature.
    ///
    /// Returns `None` if not fitted yet. The list is sorted highest score
    /// first, with ties broken by column name ascending.
    pub fn scores(&self) -> Option<&[(String, f64)]> {
        self.scores.as_deref()
    }
}

impl Default for MutualInformationSelector {
    fn default() -> Self {
        Self::new()
    }
}

impl FitSupervised<DataFrame, DataFrame> for MutualInformationSelector {
    type Output = ();

    fn fit(&mut self, x: DataFrame, y: DataFrame) -> Result<()> {
        self.reset_fit();

        super::require_non_empty(&x, "MutualInformationSelector")?;
        if self.k == 0 {
            return Err(Error::InvalidInput(
                "MutualInformationSelector: k must be greater than 0, got 0. \n\
                 Choose k >= 1 to select at least one feature."
                    .into(),
            ));
        }
        super::require_single_target(&y, "MutualInformationSelector")?;
        super::require_matching_rows(&x, &y, "MutualInformationSelector")?;

        let y_col = &y.columns()[0];
        let y_col = &match self.task {
            MITask::Classification => super::class_indices(y_col, "MutualInformationSelector.fit")?,
            MITask::Regression => y_col.clone(),
        };
        let y_ca = y_col.as_materialized_series().f64().map_err(|_| {
            Error::InvalidInput(format!(
                "MutualInformationSelector.fit: target column '{}' has dtype {}; \
                 expected Float64. The target must be numeric.",
                y_col.name(),
                y_col.dtype()
            ))
        })?;
        let target = Target::new(y_ca, self.task);

        let names = require_f64_columns(&x, "MutualInformationSelector")?;
        let mut columns = Vec::with_capacity(names.len());
        for name in names {
            let ca = f64_column(&x, &name, "MutualInformationSelector", "fit")?;
            columns.push((name, ca));
        }

        // Every digamma argument is a count of usable rows, so one table
        // serves all columns.
        let digammas: Vec<f64> = (0..=x.height()).map(|n| digamma(n as f64)).collect();
        let score = |(name, ca)| {
            let score = target.score(ca, self.n_neighbors, &digammas);
            (name, score)
        };
        #[cfg(feature = "parallel")]
        let mut scores: Vec<(String, f64)> = columns
            .into_par_iter()
            .with_min_len(MIN_TASK_ROWS.div_ceil(x.height()))
            .map(score)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let mut scores: Vec<(String, f64)> = columns.into_iter().map(score).collect();

        // Rank highest score first with ties broken by column name ascending.
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let k = self.k.min(scores.len());
        let top: Vec<String> = scores
            .iter()
            .take(k)
            .map(|(name, _)| name.clone())
            .collect();
        let selected = super::in_input_order(&x, &top);

        self.selected_columns = Some(selected);
        self.scores = Some(scores);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for MutualInformationSelector {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let cols = fitted_state_by(
            self.fitted,
            self.selected_columns.as_ref(),
            "MutualInformationSelector",
            "fit(dataframe, target)",
            "transform",
        )?;
        super::take_columns(&x, cols)
    }
}

/// The fewest rows one parallel task scores, over all of its columns.
#[cfg(feature = "parallel")]
const MIN_TASK_ROWS: usize = 1024;

/// The target, prepared once so that no column repeats the work.
///
/// Rows whose target is null or non-finite are `None`.
enum Target {
    /// [`MITask::Classification`]: the class of each row, numbered from 0.
    Classes {
        ids: Vec<Option<usize>>,
        n_classes: usize,
    },
    /// [`MITask::Regression`]: the value of each row, and the usable rows in
    /// ascending order of value.
    Continuous {
        values: Vec<Option<f64>>,
        ascending: Vec<usize>,
    },
}

impl Target {
    fn new(target: &Float64Chunked, task: MITask) -> Self {
        let values = target.iter().map(|value| value.filter(|v| v.is_finite()));
        match task {
            MITask::Classification => {
                let mut classes = HashMap::new();
                let ids = values
                    .map(|label| {
                        let next = classes.len();
                        label.map(|label| *classes.entry(label_key(label)).or_insert(next))
                    })
                    .collect();
                Self::Classes {
                    ids,
                    n_classes: classes.len(),
                }
            }
            MITask::Regression => {
                let values: Vec<Option<f64>> = values.collect();
                let mut order: Vec<(f64, usize)> = values
                    .iter()
                    .enumerate()
                    .filter_map(|(row, value)| value.map(|value| (value, row)))
                    .collect();
                sort_by_value(&mut order);
                Self::Continuous {
                    values,
                    ascending: order.into_iter().map(|(_, row)| row).collect(),
                }
            }
        }
    }

    /// Score one feature against the target, in nats, on the rows where both
    /// are usable.
    ///
    /// The feature (and, for regression, the target) is min-max scaled to
    /// `[0, 1]` first: mutual information is invariant under rescaling, but the
    /// estimator's max-norm distance is not, so without this a feature measured
    /// in wide units would dominate the joint radius and flatten every
    /// regression score to zero.
    ///
    /// A feature or target that never changes, and a feature with fewer than
    /// two usable rows (three for regression), is scored `0.0`.
    ///
    /// `digammas[n]` holds `ψ(n)` for every `n` up to the number of rows.
    fn score(&self, feature: &Float64Chunked, n_neighbors: usize, digammas: &[f64]) -> f64 {
        let feature = feature.iter().map(|value| value.filter(|v| v.is_finite()));
        match self {
            Self::Classes { ids, n_classes } => {
                let rows = feature.zip(ids).filter_map(|(x, &id)| x.zip(id)).collect();
                score_against_classes(rows, *n_classes, n_neighbors, digammas)
            }
            Self::Continuous { values, ascending } => {
                // `ascending` holds rows of the frame; a column with missing
                // values keeps only some, so map them to positions in `pairs`.
                let mut pairs = Vec::with_capacity(ascending.len());
                let mut position = vec![None; values.len()];
                for ((x, &y), position) in feature.zip(values).zip(&mut position) {
                    if let Some(pair) = x.zip(y) {
                        *position = Some(pairs.len());
                        pairs.push(pair);
                    }
                }
                let by_target: Vec<usize> =
                    ascending.iter().filter_map(|&row| position[row]).collect();
                drop(position);
                score_against_values(pairs, by_target, n_neighbors, digammas)
            }
        }
    }
}

/// The key two labels share exactly when they compare equal: usable labels
/// are finite, and adding `0.0` turns `-0.0` into `0.0`.
fn label_key(label: f64) -> u64 {
    (label + 0.0).to_bits()
}

/// Sort `(value, row)` entries by value.
fn sort_by_value(entries: &mut [(f64, usize)]) {
    entries.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
}

/// Maps `[lo, hi]` onto `[0, 1]` as `(v - lo) / (hi - lo)`.
///
/// Finite endpoints of opposite sign can have a span past `f64::MAX`, which
/// would send every value to 0. Then all three are first divided by the larger
/// endpoint magnitude, which keeps the span finite and the ranking intact. An
/// in-range span keeps the plain formula, so ordinary inputs score exactly as
/// before.
struct UnitScale {
    divisor: f64,
    lo: f64,
    span: f64,
}

impl UnitScale {
    fn new(lo: f64, hi: f64) -> Self {
        let span = hi - lo;
        if span.is_finite() {
            return Self {
                divisor: 1.0,
                lo,
                span,
            };
        }
        let divisor = lo.abs().max(hi.abs());
        let (lo, hi) = (lo / divisor, hi / divisor);
        Self {
            divisor,
            lo,
            span: hi - lo,
        }
    }

    fn apply(&self, v: f64) -> f64 {
        (v / self.divisor - self.lo) / self.span
    }
}

/// The scale that maps `values` onto `[0, 1]`, or `None` when they do not hold
/// two distinct values.
fn unit_scale(values: impl Iterator<Item = f64>) -> Option<UnitScale> {
    let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), value| {
        (lo.min(value), hi.max(value))
    });
    (lo < hi).then(|| UnitScale::new(lo, hi))
}

/// Mutual information estimate (in nats) between a continuous feature and a
/// discrete target, following Ross (2014):
///
/// ```text
/// MI = ψ(N) + <ψ(k_i)> - <ψ(c_i)> - <ψ(m_i)>
/// ```
///
/// over the rows whose label occurs more than once, where `c_i` counts the rows
/// sharing row `i`'s label, `k_i` is `n_neighbors` clamped to `c_i - 1`, and
/// `m_i` counts the rows of any label within row `i`'s distance to its `k_i`-th
/// same-label neighbour in the feature space. Only distances within one feature
/// are ever compared, so the score does not depend on the units the feature is
/// measured in, nor on the order of the rows.
///
/// `rows` holds the `(feature, class)` of each usable row. A row whose label
/// occurs only once has no same-label neighbour and cannot be scored. Those rows
/// are dropped first, so the range the feature is scaled by, `N` and every `m_i`
/// come from the same rows (as in scikit-learn).
fn score_against_classes(
    mut rows: Vec<(f64, usize)>,
    n_classes: usize,
    n_neighbors: usize,
    digammas: &[f64],
) -> f64 {
    let mut class_sizes = vec![0usize; n_classes];
    for &(_, class) in &rows {
        class_sizes[class] += 1;
    }
    rows.retain(|&(_, class)| class_sizes[class] >= 2);
    if class_sizes.iter().filter(|&&size| size >= 2).count() < 2 {
        // No rows left, or a constant target, which carries no information
        // about any feature.
        return 0.0;
    }
    let Some(unit) = unit_scale(rows.iter().map(|&(x, _)| x)) else {
        return 0.0;
    };

    let mut sorted: Vec<(f64, usize)> = rows
        .iter()
        .enumerate()
        .map(|(row, &(x, _))| (unit.apply(x), row))
        .collect();
    sort_by_value(&mut sorted);
    // Dealing the sorted rows out by class leaves each class sorted too.
    let mut by_class: Vec<Vec<f64>> = class_sizes
        .iter()
        .map(|&size| Vec::with_capacity(if size >= 2 { size } else { 0 }))
        .collect();
    let mut rank_in_class = vec![0usize; rows.len()];
    for &(x, row) in &sorted {
        let class = &mut by_class[rows[row].1];
        rank_in_class[row] = class.len();
        class.push(x);
    }

    let mut within = vec![0usize; rows.len()];
    for (rank, &(_, row)) in sorted.iter().enumerate() {
        let class = &by_class[rows[row].1];
        let k = n_neighbors.clamp(1, class.len() - 1);
        // The `<= radius` count must not pick up rows sitting exactly at the
        // k-th distance, so the radius is nudged one float below it.
        let radius = shrink(kth_distance(class, rank_in_class[row], k));
        // The row itself is within any radius.
        within[row] = 1 + count_around(&sorted, rank, |distance| distance <= radius);
    }

    // Summed in row order: another order would round differently.
    let mut k_sum = 0.0;
    let mut count_sum = 0.0;
    let mut m_sum = 0.0;
    for (&(_, class), &m) in rows.iter().zip(&within) {
        let size = class_sizes[class];
        k_sum += digammas[n_neighbors.clamp(1, size - 1)];
        count_sum += digammas[size];
        m_sum += digammas[m];
    }
    let mi = digammas[rows.len()] + (k_sum - count_sum - m_sum) / rows.len() as f64;
    mi.max(0.0)
}

/// The float immediately below `radius` (and `0.0` for a zero radius).
fn shrink(radius: f64) -> f64 {
    if radius > 0.0 {
        f64::from_bits(radius.to_bits() - 1)
    } else {
        0.0
    }
}

/// Distance from `sorted[at]` to its `k`-th nearest other value, for `k` in
/// `1..sorted.len()`.
///
/// The `k` nearest neighbours and the value itself fill a window of `k + 1`
/// consecutive values, so this is the smallest reach of any such window. As it
/// moves right its left reach shrinks and its right reach grows (rounding keeps
/// the order of differences), so the best window is next to where they cross.
fn kth_distance(sorted: &[f64], at: usize, k: usize) -> f64 {
    let left = |start: usize| (sorted[at] - sorted[start]).abs();
    let right = |start: usize| (sorted[at] - sorted[start + k]).abs();
    let first = at.saturating_sub(k);
    let last = at.min(sorted.len() - 1 - k);

    let (mut lo, mut hi) = (first, last);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if right(mid) >= left(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let reach = left(lo).max(right(lo));
    if lo > first {
        // Left of the crossing the left side reaches farther.
        reach.min(left(lo - 1))
    } else {
        reach
    }
}

/// How many entries other than `sorted[at]` are at an accepted distance from
/// it. `accept` must hold for every distance below one it holds for.
fn count_around(sorted: &[(f64, usize)], at: usize, accept: impl Fn(f64) -> bool) -> usize {
    let near = |other: usize| accept((sorted[at].0 - sorted[other].0).abs());
    leading(at, |i| near(at - 1 - i)) + leading(sorted.len() - at - 1, |i| near(at + 1 + i))
}

/// The number of leading indices in `0..len` that satisfy `holds`, which must
/// be true up to some index and false after it.
///
/// The search gallops from 0, so it costs the logarithm of the answer.
fn leading(len: usize, holds: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut step) = (0, 1);
    while step <= len - lo && holds(lo + step - 1) {
        lo += step;
        step *= 2;
    }
    let mut hi = len.min(lo + step - 1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if holds(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Kraskov-Stögbauer-Grassberger mutual information estimate (algorithm 1)
/// with Chebyshev (max-norm) distances, in nats.
///
/// `pairs` holds the `(feature, target)` of each usable row and `by_target` the
/// indices of `pairs` in ascending order of target. `n_neighbors` is clamped to
/// `[1, len - 1]`.
fn score_against_values(
    pairs: Vec<(f64, f64)>,
    by_target: Vec<usize>,
    n_neighbors: usize,
    digammas: &[f64],
) -> f64 {
    let n = pairs.len();
    // Two distinct points always look perfectly dependent to the Kraskov
    // estimator, which scores them `ψ(2) - ψ(1) = 1` nat whichever way they are
    // ordered, so a regression score needs a third row to mean anything.
    if n < 3 {
        return 0.0;
    }
    let (Some(x_unit), Some(y_unit)) = (
        unit_scale(pairs.iter().map(|&(x, _)| x)),
        unit_scale(pairs.iter().map(|&(_, y)| y)),
    ) else {
        // A constant feature carries no information about the target, and a
        // constant target carries none about any feature.
        return 0.0;
    };
    let k = n_neighbors.clamp(1, n - 1);

    let points: Vec<Point> = pairs
        .into_iter()
        .enumerate()
        .map(|(row, (x, y))| Point {
            x: x_unit.apply(x),
            y: y_unit.apply(y),
            row,
        })
        .collect();
    let mut by_x: Vec<(f64, usize)> = points.iter().map(|p| (p.x, p.row)).collect();
    sort_by_value(&mut by_x);
    // Scaling keeps the order, so the target needs no sort of its own.
    let by_y: Vec<(f64, usize)> = by_target
        .into_iter()
        .map(|row| (points[row].y, row))
        .collect();

    let radii = joint_radii(points, k);
    let closer_x = count_closer(&by_x, &radii);
    let closer_y = count_closer(&by_y, &radii);

    // Summed in row order: another order would round differently.
    let mut marginal_sum = 0.0;
    for (&n_x, &n_y) in closer_x.iter().zip(&closer_y) {
        marginal_sum += digammas[n_x + 1] + digammas[n_y + 1];
    }
    (digammas[k] + digammas[n] - marginal_sum / n as f64).max(0.0)
}

/// For each row, how many other rows lie closer than its radius in one
/// coordinate, given as `(value, row)` entries in ascending order.
fn count_closer(sorted: &[(f64, usize)], radii: &[f64]) -> Vec<usize> {
    let mut closer = vec![0; sorted.len()];
    for (at, &(_, row)) in sorted.iter().enumerate() {
        closer[row] = count_around(sorted, at, |distance| distance < radii[row]);
    }
    closer
}

/// One row in the joint feature/target space.
#[derive(Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
    row: usize,
}

impl Point {
    /// Chebyshev (max-norm) distance.
    fn distance(&self, other: &Point) -> f64 {
        (self.x - other.x).abs().max((self.y - other.y).abs())
    }
}

/// The distance from each row to its `k`-th nearest other row, by row.
/// `points` holds the rows in order.
fn joint_radii(points: Vec<Point>, k: usize) -> Vec<f64> {
    let n = points.len();
    if k > n / BRUTE_FORCE_SHARE {
        let mut distances = Vec::with_capacity(n);
        return points
            .iter()
            .map(|point| {
                distances.clear();
                distances.extend(points.iter().map(|other| point.distance(other)));
                // The row itself is the last one, so it is never counted.
                distances[point.row] = f64::INFINITY;
                *distances.select_nth_unstable_by(k - 1, f64::total_cmp).1
            })
            .collect();
    }

    let tree = PointTree::new(points);
    let mut radii = vec![0.0; n];
    let mut nearest = Nearest::new(k);
    for (at, point) in tree.points.iter().enumerate() {
        nearest.reset();
        tree.search(0, at, &mut nearest);
        radii[point.row] = nearest.radius;
    }
    radii
}

/// Once `k` exceeds one row in this many, the tree has too little to prune and
/// scanning every distance is faster.
const BRUTE_FORCE_SHARE: usize = 16;

/// The most points a leaf of [`PointTree`] holds.
const LEAF_POINTS: usize = 16;

/// A k-d tree for exact nearest-neighbour searches in the max norm.
///
/// Nodes are split at the median position, not at a value, so the depth stays
/// logarithmic even when many points coincide.
struct PointTree {
    /// Reordered so that every node covers a contiguous range.
    points: Vec<Point>,
    /// In depth-first order: a node's left child directly follows it.
    nodes: Vec<Node>,
}

struct Node {
    /// Smallest and largest `x` and `y` of the points in the node.
    x: (f64, f64),
    y: (f64, f64),
    /// The points the node covers.
    start: usize,
    end: usize,
    /// Index of the right child, or `None` for a leaf.
    right: Option<usize>,
}

impl PointTree {
    fn new(mut points: Vec<Point>) -> Self {
        let mut nodes = Vec::new();
        Self::build(&mut points, 0, &mut nodes);
        Self { points, nodes }
    }

    /// Append the subtree over `points`, the first of which has index `start`.
    fn build(points: &mut [Point], start: usize, nodes: &mut Vec<Node>) {
        let mut x = (f64::INFINITY, f64::NEG_INFINITY);
        let mut y = x;
        for p in points.iter() {
            x = (x.0.min(p.x), x.1.max(p.x));
            y = (y.0.min(p.y), y.1.max(p.y));
        }
        let node = nodes.len();
        nodes.push(Node {
            x,
            y,
            start,
            end: start + points.len(),
            right: None,
        });
        if points.len() <= LEAF_POINTS {
            return;
        }
        let middle = points.len() / 2;
        if x.1 - x.0 >= y.1 - y.0 {
            points.select_nth_unstable_by(middle, |a, b| a.x.total_cmp(&b.x));
        } else {
            points.select_nth_unstable_by(middle, |a, b| a.y.total_cmp(&b.y));
        }
        let (left, right) = points.split_at_mut(middle);
        Self::build(left, start, nodes);
        nodes[node].right = Some(nodes.len());
        Self::build(right, start + middle, nodes);
    }

    /// Offer `nearest` every point under `node` that can still be among the
    /// nearest to `points[at]`, which itself is left out.
    fn search(&self, node: usize, at: usize, nearest: &mut Nearest) {
        let point = &self.points[at];
        let Node {
            start, end, right, ..
        } = self.nodes[node];
        let Some(right) = right else {
            for (other, candidate) in (start..end).zip(&self.points[start..end]) {
                let distance = point.distance(candidate);
                if distance < nearest.radius && other != at {
                    nearest.insert(distance);
                }
            }
            return;
        };
        let left = node + 1;
        let (left_gap, right_gap) = (self.nodes[left].gap(point), self.nodes[right].gap(point));
        // Nearer half first. Boxes that share an edge can tie; then start with
        // the half that holds the point.
        let left_first = if left_gap == right_gap {
            at < self.nodes[right].start
        } else {
            left_gap < right_gap
        };
        let halves = if left_first {
            [(left, left_gap), (right, right_gap)]
        } else {
            [(right, right_gap), (left, left_gap)]
        };
        for (half, gap) in halves {
            // A half at exactly the radius cannot make it smaller.
            if gap < nearest.radius {
                self.search(half, at, nearest);
            }
        }
    }
}

impl Node {
    /// A lower bound on the distance from `point` to any point in the node.
    /// Rounding keeps the order of differences, so the bound also holds for
    /// the rounded distances.
    fn gap(&self, point: &Point) -> f64 {
        (self.x.0 - point.x)
            .max(point.x - self.x.1)
            .max(self.y.0 - point.y)
            .max(point.y - self.y.1)
            .max(0.0)
    }
}

/// The `k` smallest distances offered so far.
struct Nearest {
    k: usize,
    /// Largest on top, as bits: non-negative floats sort like their bits.
    distances: BinaryHeap<u64>,
    /// The `k`-th smallest distance, or infinity until there are `k`.
    radius: f64,
}

impl Nearest {
    fn new(k: usize) -> Self {
        Self {
            k,
            distances: BinaryHeap::with_capacity(k),
            radius: f64::INFINITY,
        }
    }

    fn reset(&mut self) {
        self.distances.clear();
        self.radius = f64::INFINITY;
    }

    /// Add a distance smaller than `radius`.
    fn insert(&mut self, distance: f64) {
        if self.distances.len() < self.k {
            self.distances.push(distance.to_bits());
        } else if let Some(mut largest) = self.distances.peek_mut() {
            *largest = distance.to_bits();
        }
        if self.distances.len() == self.k
            && let Some(&largest) = self.distances.peek()
        {
            self.radius = f64::from_bits(largest);
        }
    }
}

impl FeatureNamesOut for MutualInformationSelector {
    /// The learned column subset, in input column order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        subset_names(
            self.fitted,
            "MutualInformationSelector",
            self.selected_columns.as_deref(),
            input_columns,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Rows in the fixture frames: 20 rows of each class.
    const N: usize = 40;

    /// Deterministic uniform values in `[-1, 1)`, so tests that need unrelated
    /// ("noise") data stay reproducible without an RNG dependency.
    fn uniform(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    fn col(name: &str, values: &[f64]) -> Column {
        Column::from(Series::new(name.into(), values))
    }

    fn target_of(values: &[f64]) -> DataFrame {
        DataFrame::new(values.len(), vec![col("target", values)]).unwrap()
    }

    /// `[0, 0, ..., 1, 1, ...]` with `n / 2` rows of each class.
    fn classes(n: usize) -> Vec<f64> {
        (0..n).map(|i| if i < n / 2 { 0.0 } else { 1.0 }).collect()
    }

    /// A feature that determines the class: each class owns a band of the line,
    /// the bands sit far apart, and no two rows share a value inside a band.
    fn separating(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                if i < n / 2 {
                    i as f64
                } else {
                    100.0 + i as f64
                }
            })
            .collect()
    }

    /// `informative` determines the class, `unrelated` is drawn independently
    /// of it, and `constant` never changes. `order` picks the rows, so a test
    /// can hand the same data over in a different row order.
    fn classification_features_in_order(n: usize, order: &[usize]) -> (DataFrame, DataFrame) {
        let pick = |values: &[f64]| -> Vec<f64> { order.iter().map(|&i| values[i]).collect() };
        let constant = vec![5.0; n];
        let features = DataFrame::new(
            n,
            vec![
                col("informative", &pick(&separating(n))),
                col("unrelated", &pick(&uniform(n, 12_345))),
                col("constant", &constant),
            ],
        )
        .unwrap();
        (features, target_of(&pick(&classes(n))))
    }

    #[test]
    fn test_classification_scores_class_names_as_their_indices() {
        // gh-692: string labels give the scores of the integer labels; a
        // regression target must still be numeric.
        let (features, numeric) = classification_features(40);
        let names: Vec<&str> = classes(40)
            .iter()
            .map(|&c| if c == 0.0 { "no" } else { "yes" })
            .collect();
        let labels = DataFrame::new(40, vec![Column::new("target".into(), names)]).unwrap();
        let fit = |y: DataFrame| {
            let mut mi = MutualInformationSelector::new().k(1);
            mi.fit(features.clone(), y).unwrap();
            mi.scores().unwrap().to_vec()
        };
        assert_eq!(fit(labels.clone()), fit(numeric));
        let mut mi = MutualInformationSelector::new().task(MITask::Regression);
        assert!(matches!(
            mi.fit(features, labels),
            Err(Error::InvalidInput(_))
        ));
    }

    /// [`classification_features_in_order`] in the natural row order.
    fn classification_features(n: usize) -> (DataFrame, DataFrame) {
        classification_features_in_order(n, &(0..n).collect::<Vec<usize>>())
    }

    /// `linear` tracks the target with noise; `unrelated` is independent of it.
    /// `order` picks the rows, so a test can permute the frame.
    fn regression_frames_in_order(n: usize, order: &[usize]) -> (DataFrame, DataFrame) {
        let pick = |values: &[f64]| -> Vec<f64> { order.iter().map(|&i| values[i]).collect() };
        let x_linear: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let noise = uniform(n, 7);
        let target: Vec<f64> = x_linear
            .iter()
            .zip(&noise)
            .map(|(x, e)| x + 20.0 * e)
            .collect();
        let features = DataFrame::new(
            n,
            vec![
                col("unrelated", &pick(&uniform(n, 99))),
                col("linear", &pick(&x_linear)),
            ],
        )
        .unwrap();
        (features, target_of(&pick(&target)))
    }

    /// [`regression_frames_in_order`] in the natural row order.
    fn regression_frames(n: usize) -> (DataFrame, DataFrame) {
        regression_frames_in_order(n, &(0..n).collect::<Vec<usize>>())
    }

    /// A binary feature that repeats a binary target exactly, so the joint k-th
    /// neighbour distances collapse to zero.
    fn tie_heavy_frames() -> (DataFrame, DataFrame) {
        let labels = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let features = DataFrame::new(
            8,
            vec![
                col("signal", &labels),
                col("unrelated", &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]),
                col("constant", &[5.0; 8]),
            ],
        )
        .unwrap();
        (features, target_of(&labels))
    }

    fn fitted(
        mut mi: MutualInformationSelector,
        x: DataFrame,
        y: DataFrame,
    ) -> MutualInformationSelector {
        mi.fit(x, y).unwrap();
        mi
    }

    /// Score `(feature, target)` rows directly.
    fn score_feature(pairs: &[(f64, f64)], task: MITask, n_neighbors: usize) -> f64 {
        let (x, y): (Vec<f64>, Vec<f64>) = pairs.iter().copied().unzip();
        let digammas: Vec<f64> = (0..=x.len()).map(|n| digamma(n as f64)).collect();
        let target = Target::new(&Float64Chunked::from_vec("y".into(), y), task);
        let feature = Float64Chunked::from_vec("x".into(), x);
        target.score(&feature, n_neighbors, &digammas)
    }

    fn score_of(mi: &MutualInformationSelector, name: &str) -> f64 {
        mi.scores()
            .unwrap()
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no score for column '{name}'"))
            .1
    }

    fn selected(mi: &MutualInformationSelector, x: DataFrame) -> Vec<String> {
        mi.transform(x)
            .unwrap()
            .get_column_names()
            .iter()
            .map(|n| n.to_string())
            .collect()
    }

    /// #244: a finite feature whose range overflows `f64` scores like the
    /// same feature at an ordinary scale, instead of collapsing to one point
    /// and outranking the informative feature.
    #[test]
    fn test_overflowing_feature_range_is_scale_invariant() {
        let n = 40usize;
        let sign = |i: usize| if i.is_multiple_of(2) { -1.0 } else { 1.0 };
        let huge: Vec<f64> = (0..n).map(|i| sign(i) * 1.6e308).collect();
        let unit: Vec<f64> = (0..n).map(sign).collect();
        let dep: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let mut state = 7u64;
        let target: Vec<f64> = dep
            .iter()
            .map(|d| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                d + 20.0 * (((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0)
            })
            .collect();
        let col = |name: &str, v: &[f64]| Column::from(Series::new(name.into(), v));
        let x = DataFrame::new(
            n,
            vec![col("huge", &huge), col("unit", &unit), col("dep", &dep)],
        )
        .unwrap();
        let y = DataFrame::new(n, vec![col("target", &target)]).unwrap();
        let mut selector = MutualInformationSelector::new()
            .k(1)
            .task(MITask::Regression);
        selector.fit(x.clone(), y).unwrap();
        let scores: std::collections::HashMap<&str, f64> = selector
            .scores()
            .unwrap()
            .iter()
            .map(|(name, score)| (name.as_str(), *score))
            .collect();
        assert_eq!(scores["huge"], scores["unit"]);
        let selected = selector.transform(x).unwrap();
        assert_eq!(selected.get_column_names()[0].as_str(), "dep");
    }

    #[test]
    fn test_reconfiguration_requires_refit() {
        let (features, target) = classification_features(32);
        let names = features
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect::<Vec<_>>();
        let assert_refit =
            |reconfigure: fn(MutualInformationSelector) -> MutualInformationSelector, width| {
                let mut selector = MutualInformationSelector::new().k(1);
                selector.fit(features.clone(), target.clone()).unwrap();
                assert_eq!(selector.transform(features.clone()).unwrap().width(), 1);
                assert!(selector.scores().is_some());

                let mut selector = reconfigure(selector);
                assert!(matches!(
                    selector.transform(features.clone()),
                    Err(Error::NotFitted(_))
                ));
                assert!(matches!(
                    selector.feature_names_out(&names),
                    Err(Error::NotFitted(_))
                ));
                assert!(selector.scores().is_none());

                selector.fit(features.clone(), target.clone()).unwrap();
                assert_eq!(selector.transform(features.clone()).unwrap().width(), width);
                assert_eq!(selector.feature_names_out(&names).unwrap().len(), width);
                assert!(selector.scores().is_some());
            };
        assert_refit(|selector| selector.k(2), 2);
        assert_refit(|selector| selector.task(MITask::Regression), 1);
        assert_refit(|selector| selector.n_neighbors(2), 1);
    }

    #[test]
    fn test_classification_selects_the_determining_feature() {
        let (features, target) = classification_features(N);
        let mi = fitted(
            MutualInformationSelector::new().k(1),
            features.clone(),
            target,
        );

        assert_eq!(selected(&mi, features), ["informative"]);
    }

    #[test]
    fn test_classification_ranks_informative_above_unrelated() {
        let (features, target) = classification_features(N);
        let mi = fitted(MutualInformationSelector::new(), features, target);

        assert!(score_of(&mi, "informative") > score_of(&mi, "unrelated"));
        assert!(score_of(&mi, "informative") > score_of(&mi, "constant"));
        assert_eq!(score_of(&mi, "constant"), 0.0);
    }

    #[test]
    fn test_independent_feature_scores_far_below_the_informative_one() {
        let (features, target) = classification_features(N);
        let mi = fitted(MutualInformationSelector::new(), features, target);

        // The estimator's finite-sample bias keeps an unrelated feature above
        // zero; what must hold is that it stays far below a real dependency.
        let unrelated = score_of(&mi, "unrelated");
        assert!(
            unrelated >= 0.0 && unrelated < 0.25 * score_of(&mi, "informative"),
            "unrelated feature scored {unrelated}"
        );
    }

    #[test]
    fn test_scores_are_non_negative_and_sorted_descending() {
        let (features, target) = classification_features(N);
        let mi = fitted(MutualInformationSelector::new(), features, target);
        let scores = mi.scores().unwrap();

        assert_eq!(scores.len(), 3);
        for (name, score) in scores {
            assert!(*score >= 0.0, "{name} scored {score}");
            assert!(score.is_finite(), "{name} scored {score}");
        }
        for pair in scores.windows(2) {
            assert!(pair[0].1 >= pair[1].1, "{scores:?}");
        }
    }

    #[test]
    fn test_classification_estimate_is_close_to_the_true_mutual_information() {
        // A balanced binary target and a feature that determines it: the true
        // mutual information is `ln 2` nats. The estimator is finite-sample
        // biased, so this asserts the band around it that the struct documents
        // rather than the exact value.
        let n = 200;
        let features = DataFrame::new(
            n,
            vec![col("signal", &separating(n)), col("noise", &uniform(n, 42))],
        )
        .unwrap();
        let mi = fitted(
            MutualInformationSelector::new(),
            features,
            target_of(&classes(n)),
        );

        assert_relative_eq!(score_of(&mi, "signal"), 2.0_f64.ln(), epsilon = 0.5);
        assert!(score_of(&mi, "signal") > 3.0 * score_of(&mi, "noise"));
    }

    #[test]
    fn test_scores_do_not_depend_on_row_order() {
        // Mutual information is a property of the joint distribution, not of
        // the order the rows arrive in; only float summation may differ.
        let reversed: Vec<usize> = (0..N).rev().collect();

        let (features, target) = classification_features(N);
        let straight = fitted(MutualInformationSelector::new(), features, target);
        let (features, target) = classification_features_in_order(N, &reversed);
        let shuffled = fitted(MutualInformationSelector::new(), features, target);
        for name in ["informative", "unrelated", "constant"] {
            assert_relative_eq!(
                score_of(&straight, name),
                score_of(&shuffled, name),
                epsilon = 1e-9
            );
        }

        let (features, target) = regression_frames(N);
        let straight = fitted(
            MutualInformationSelector::new().task(MITask::Regression),
            features,
            target,
        );
        let (features, target) = regression_frames_in_order(N, &reversed);
        let shuffled = fitted(
            MutualInformationSelector::new().task(MITask::Regression),
            features,
            target,
        );
        for name in ["linear", "unrelated"] {
            assert_relative_eq!(
                score_of(&straight, name),
                score_of(&shuffled, name),
                epsilon = 1e-9
            );
        }
    }

    #[test]
    fn test_regression_selects_the_linearly_related_feature() {
        let (features, target) = regression_frames(200);
        let mi = fitted(
            MutualInformationSelector::new()
                .k(1)
                .task(MITask::Regression),
            features.clone(),
            target,
        );

        assert_eq!(selected(&mi, features), ["linear"]);
        assert!(score_of(&mi, "linear") > 0.0);
        assert!(score_of(&mi, "linear") > 3.0 * score_of(&mi, "unrelated"));
    }

    #[test]
    fn test_regression_independent_feature_scores_near_zero() {
        let (features, target) = regression_frames(200);
        let mi = fitted(
            MutualInformationSelector::new().task(MITask::Regression),
            features,
            target,
        );

        assert!(
            score_of(&mi, "unrelated") < 0.1,
            "independent feature scored {}",
            score_of(&mi, "unrelated")
        );
    }

    #[test]
    fn test_task_builder_switches_the_target_treatment() {
        let (features, target) = tie_heavy_frames();
        let classification = fitted(
            MutualInformationSelector::new().task(MITask::Classification),
            features.clone(),
            target.clone(),
        );
        let regression = fitted(
            MutualInformationSelector::new().task(MITask::Regression),
            features,
            target,
        );

        assert!(score_of(&classification, "signal") > 0.0);
        assert_ne!(
            score_of(&classification, "signal"),
            score_of(&regression, "signal")
        );
    }

    #[test]
    fn test_n_neighbors_builder_changes_the_estimate() {
        // The estimate smooths downward as the neighbourhood grows; the
        // ranking must not change with it.
        let (features, target) = regression_frames(200);
        let one = fitted(
            MutualInformationSelector::new()
                .task(MITask::Regression)
                .n_neighbors(1),
            features.clone(),
            target.clone(),
        );
        let ten = fitted(
            MutualInformationSelector::new()
                .task(MITask::Regression)
                .n_neighbors(10),
            features,
            target,
        );

        assert!(score_of(&one, "linear") > 0.0);
        assert!(score_of(&ten, "linear") > 0.0);
        assert!(
            score_of(&one, "linear") > score_of(&ten, "linear") + 0.1,
            "k = 1 scored {}, k = 10 scored {}",
            score_of(&one, "linear"),
            score_of(&ten, "linear")
        );
        assert!(score_of(&one, "linear") > score_of(&one, "unrelated"));
        assert!(score_of(&ten, "linear") > score_of(&ten, "unrelated"));
    }

    #[test]
    fn test_n_neighbors_at_or_above_sample_count_is_clamped() {
        let (features, target) = classification_features(N);
        let mi = fitted(
            MutualInformationSelector::new().k(1).n_neighbors(999),
            features.clone(),
            target,
        );

        // Clamping to `rows - 1` is the documented behaviour; the resulting
        // neighbourhood is too wide to be informative, but it must not panic
        // and every score must stay a finite, non-negative number.
        let scores = mi.scores().unwrap();
        assert_eq!(scores.len(), 3);
        for (name, score) in scores {
            assert!(*score >= 0.0 && score.is_finite(), "{name} scored {score}");
        }
        assert_eq!(mi.transform(features).unwrap().width(), 1);
    }

    #[test]
    fn test_zero_n_neighbors_is_clamped_to_one() {
        let (features, target) = classification_features(N);
        let mi = fitted(
            MutualInformationSelector::new().n_neighbors(0),
            features,
            target,
        );

        assert!(score_of(&mi, "informative") > 0.0);
        assert!(score_of(&mi, "informative").is_finite());
    }

    #[test]
    fn test_k_larger_than_feature_count_keeps_every_feature() {
        let (features, target) = classification_features(N);
        let mi = fitted(
            MutualInformationSelector::new().k(10),
            features.clone(),
            target,
        );

        assert_eq!(mi.transform(features).unwrap().width(), 3);
    }

    #[test]
    fn test_k_keeps_exactly_k_columns() {
        let (features, target) = classification_features(N);
        let mi = fitted(
            MutualInformationSelector::new().k(2),
            features.clone(),
            target,
        );

        assert_eq!(mi.transform(features).unwrap().width(), 2);
    }

    #[test]
    fn test_k_zero_is_rejected() {
        let mut mi = MutualInformationSelector::new().k(0);
        let (features, target) = classification_features(N);

        let error = mi.fit(features, target).unwrap_err();

        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
        assert!(
            error.to_string().contains("k must be greater than 0"),
            "{error}"
        );
    }

    #[test]
    fn test_transform_before_fit_errors() {
        let (features, _) = classification_features(N);
        let mi = MutualInformationSelector::new();

        let error = mi.transform(features).unwrap_err();

        assert!(matches!(error, Error::NotFitted(_)), "{error}");
        assert!(mi.scores().is_none());
    }

    #[test]
    fn test_failed_refit_resets_state() {
        let (features, target) = classification_features(N);
        let mut mi = fitted(
            MutualInformationSelector::new().k(1),
            features.clone(),
            target.clone(),
        );
        assert!(mi.scores().is_some());

        mi.k = 0;
        assert!(mi.fit(features.clone(), target).is_err());

        assert!(mi.scores().is_none());
        assert!(matches!(
            mi.transform(features).unwrap_err(),
            Error::NotFitted(_)
        ));
    }

    #[test]
    fn test_zero_column_features_are_rejected() {
        let (_, target) = classification_features(N);
        let mut mi = MutualInformationSelector::new();

        let error = mi.fit(DataFrame::empty(), target).unwrap_err();

        assert!(error.to_string().contains("0 columns"), "{error}");
    }

    #[test]
    fn test_zero_row_features_are_rejected() {
        let (features, target) = classification_features(N);
        let mut mi = MutualInformationSelector::new();

        let error = mi.fit(features.slice(0, 0), target).unwrap_err();

        assert!(error.to_string().contains("0 rows"), "{error}");
    }

    #[test]
    fn test_multi_column_target_is_rejected() {
        let (features, _) = classification_features(N);
        let constant = vec![0.0; N];
        let y = DataFrame::new(N, vec![col("a", &classes(N)), col("b", &constant)]).unwrap();
        let mut mi = MutualInformationSelector::new();

        let error = mi.fit(features, y).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("target must have exactly 1 column but got 2"),
            "{error}"
        );
    }

    #[test]
    fn test_mismatched_target_rows_are_rejected() {
        let (features, _) = classification_features(N);
        let mut mi = MutualInformationSelector::new();

        let error = mi.fit(features, target_of(&classes(N - 1))).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("feature rows (40) and target rows (39) don't match"),
            "{error}"
        );
    }

    #[test]
    fn test_non_float64_target_is_rejected() {
        let (features, _) = classification_features(N);
        let labels: Vec<i64> = (0..N).map(|i| i64::from(i >= N / 2)).collect();
        let y = DataFrame::new(
            N,
            vec![Column::from(Series::new("target".into(), &labels[..]))],
        )
        .unwrap();
        let mut mi = MutualInformationSelector::new();

        let error = mi.fit(features, y).unwrap_err();

        assert!(
            error.to_string().contains("MutualInformationSelector"),
            "{error}"
        );
        assert!(error.to_string().contains("Float64"), "{error}");
    }

    #[test]
    fn test_no_float64_feature_columns_are_rejected() {
        let (_, target) = classification_features(N);
        let labels: Vec<String> = (0..N).map(|i| format!("row{i}")).collect();
        let features =
            DataFrame::new(N, vec![Column::from(Series::new("label".into(), labels))]).unwrap();
        let mut mi = MutualInformationSelector::new();

        let error = mi.fit(features, target).unwrap_err();

        assert!(
            error.to_string().contains("no Float64 columns found"),
            "{error}"
        );
    }

    #[test]
    fn test_non_float64_feature_columns_are_skipped() {
        let (mut features, target) = classification_features(N);
        let labels: Vec<String> = (0..N).map(|i| format!("row{i}")).collect();
        let labels = Column::from(Series::new("label".into(), labels));
        features.with_column(labels).unwrap();
        let mi = fitted(MutualInformationSelector::new(), features.clone(), target);

        assert_eq!(mi.scores().unwrap().len(), 3);
        assert_eq!(selected(&mi, features)[0], "informative");
        assert!(mi.scores().unwrap().iter().all(|(name, _)| name != "label"));
    }

    #[test]
    fn test_ties_break_by_column_name() {
        let features = DataFrame::new(
            N,
            vec![col("b_dup", &separating(N)), col("a_dup", &separating(N))],
        )
        .unwrap();
        let mi = fitted(
            MutualInformationSelector::new().k(1),
            features.clone(),
            target_of(&classes(N)),
        );

        assert_eq!(score_of(&mi, "a_dup"), score_of(&mi, "b_dup"));
        assert_eq!(selected(&mi, features), ["a_dup"]);
    }

    #[test]
    fn test_null_and_nan_rows_are_excluded() {
        // Two rows of the separating feature are unusable: one null, one NaN.
        let values = separating(N);
        let dirty: Vec<Option<f64>> = values
            .iter()
            .enumerate()
            .map(|(i, v)| match i {
                3 => None,
                23 => Some(f64::NAN),
                _ => Some(*v),
            })
            .collect();
        let constant = vec![5.0; N];
        let features = DataFrame::new(
            N,
            vec![
                Column::from(Series::new("dirty".into(), &dirty[..])),
                col("unrelated", &uniform(N, 12_345)),
                col("constant", &constant),
            ],
        )
        .unwrap();
        let mi = fitted(
            MutualInformationSelector::new().k(1),
            features.clone(),
            target_of(&classes(N)),
        );

        // 38 usable rows remain and the feature still determines the class.
        assert!(score_of(&mi, "dirty") > 0.0);
        assert_eq!(selected(&mi, features), ["dirty"]);
    }

    #[test]
    fn test_regression_two_row_feature_scores_zero() {
        // Any two distinct points look perfectly dependent to the estimator,
        // whichever way they are ordered and whatever `n_neighbors` is.
        for pairs in [[(0.0, 0.0), (7.0, 39.0)], [(0.0, 39.0), (7.0, 0.0)]] {
            for n_neighbors in [1, 3] {
                assert_eq!(score_feature(&pairs, MITask::Regression, n_neighbors), 0.0);
            }
        }
        // Three rows are enough for the estimator to tell orderings apart.
        let monotone = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)];
        assert!(score_feature(&monotone, MITask::Regression, 3) > 0.0);
    }

    #[test]
    fn test_regression_two_row_feature_is_not_selected_over_real_signal() {
        let target: Vec<f64> = (0..N).map(|i| i as f64).collect();
        let mut sparse = vec![None; N];
        sparse[0] = Some(0.0);
        sparse[N - 1] = Some(7.0);
        let real: Vec<f64> = (0..N)
            .map(|i| i as f64 + if i % 2 == 0 { 0.0 } else { 40.0 })
            .collect();
        let features = DataFrame::new(
            N,
            vec![
                Column::from(Series::new("sparse".into(), &sparse[..])),
                col("real", &real),
            ],
        )
        .unwrap();
        let mi = fitted(
            MutualInformationSelector::new()
                .k(1)
                .task(MITask::Regression),
            features.clone(),
            target_of(&target),
        );

        assert_eq!(score_of(&mi, "sparse"), 0.0);
        assert!(score_of(&mi, "real") > 0.0);
        assert_eq!(selected(&mi, features), ["real"]);
    }

    /// `values` with `extra` spliced in at scattered row positions, so added
    /// rows are interleaved with the fixture's rows rather than appended.
    fn spliced(values: &[f64], extra: [f64; 4]) -> Vec<f64> {
        let mut out = values.to_vec();
        for (position, value) in [0, 11, 25, 43].into_iter().zip(extra) {
            out.insert(position, value);
        }
        out
    }

    #[test]
    fn test_singleton_labels_do_not_change_the_scores() {
        // Issue #423: four extra rows, each with a label seen nowhere else. Two
        // sit inside the informative feature's class bands (they would be
        // counted as neighbours) and two far outside every feature's range
        // (they would change the scaling, and with it which distances tie).
        let labels = spliced(&classes(N), [2.0, 3.0, 4.0, 5.0]);
        let informative = spliced(&separating(N), [-1000.3, 10.5, 7777.7, 130.5]);
        let unrelated = spliced(&uniform(N, 12_345), [-3.7, 0.0, 9.1, 0.75]);
        let constant = spliced(&[5.0; N], [5.0, 6.0, 5.0, -1.0]);

        for n_neighbors in [1, 2, 3, 999] {
            let selector = || MutualInformationSelector::new().n_neighbors(n_neighbors);
            let (features, target) = classification_features(N);
            let base = fitted(selector(), features, target);

            let features = DataFrame::new(
                N + 4,
                vec![
                    col("informative", &informative),
                    col("unrelated", &unrelated),
                    col("constant", &constant),
                ],
            )
            .unwrap();
            let with_singletons = fitted(selector(), features, target_of(&labels));

            // The rows that are scored are the same rows in the same order, so
            // the scores are identical, not merely close.
            for name in ["informative", "unrelated", "constant"] {
                assert_eq!(
                    score_of(&with_singletons, name),
                    score_of(&base, name),
                    "{name} with n_neighbors = {n_neighbors}"
                );
            }
            assert!(score_of(&with_singletons, "informative") > 0.5);
            assert_eq!(score_of(&with_singletons, "constant"), 0.0);
        }
    }

    #[test]
    fn test_singleton_labels_do_not_change_tied_scores() {
        // Repeated feature values give zero-radius neighbourhoods, where a
        // singleton-label row on the same value would be counted in `m_i`.
        let feature = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 2.0];
        let labels = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0];
        let mut feature_with = feature.to_vec();
        feature_with.extend([1.0, 2.0, 1.5, 40.0]);
        let mut labels_with = labels.to_vec();
        labels_with.extend([7.0, 8.0, 9.0, 10.0]);

        for n_neighbors in [1, 3, 99] {
            let selector = || MutualInformationSelector::new().n_neighbors(n_neighbors);
            let base = fitted(
                selector(),
                DataFrame::new(8, vec![col("f", &feature)]).unwrap(),
                target_of(&labels),
            );
            let with_singletons = fitted(
                selector(),
                DataFrame::new(12, vec![col("f", &feature_with)]).unwrap(),
                target_of(&labels_with),
            );
            assert_eq!(
                score_of(&with_singletons, "f"),
                score_of(&base, "f"),
                "n_neighbors = {n_neighbors}"
            );
        }
    }

    #[test]
    fn test_label_left_singleton_by_unusable_rows_is_dropped() {
        // Label 2 has three rows, but the feature is null in one and NaN in
        // another, so for this feature it is a singleton and row 6 is dropped.
        let dirty = [
            Some(1.0),
            Some(2.0),
            Some(3.0),
            Some(10.0),
            Some(11.0),
            Some(12.0),
            Some(2.5),
            None,
            Some(f64::NAN),
        ];
        let features =
            DataFrame::new(9, vec![Column::from(Series::new("f".into(), &dirty[..]))]).unwrap();
        let with_singleton = fitted(
            MutualInformationSelector::new(),
            features,
            target_of(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]),
        );
        let base = fitted(
            MutualInformationSelector::new(),
            DataFrame::new(6, vec![col("f", &[1.0, 2.0, 3.0, 10.0, 11.0, 12.0])]).unwrap(),
            target_of(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        );

        assert!(score_of(&base, "f") > 0.5);
        assert_eq!(score_of(&with_singleton, "f"), score_of(&base, "f"));
    }

    #[test]
    fn test_all_singleton_labels_score_zero() {
        let n = 6;
        let features = DataFrame::new(
            n,
            vec![
                col("a", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                col("b", &[6.0, 1.0, 5.0, 2.0, 4.0, 3.0]),
            ],
        )
        .unwrap();
        let mi = fitted(
            MutualInformationSelector::new().k(1),
            features,
            target_of(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        );

        assert_eq!(score_of(&mi, "a"), 0.0);
        assert_eq!(score_of(&mi, "b"), 0.0);
    }

    #[test]
    fn test_one_repeated_label_among_singletons_scores_zero() {
        // Once the two singleton rows are dropped the target has one label.
        let features =
            DataFrame::new(7, vec![col("f", &[1.0, 2.0, 3.0, 4.0, 5.0, 9.0, -3.0])]).unwrap();
        let mi = fitted(
            MutualInformationSelector::new(),
            features,
            target_of(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0]),
        );

        assert_eq!(score_of(&mi, "f"), 0.0);
    }

    #[test]
    fn test_signed_zero_labels_are_one_label() {
        // `-0.0 == 0.0`, so a `-0.0` row shares its label with the `0.0` rows
        // and is scored rather than dropped as a singleton.
        let feature = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 2.5];
        let mixed = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, -0.0];
        let plain = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let score = |labels: &[f64]| {
            let features = DataFrame::new(7, vec![col("f", &feature)]).unwrap();
            score_of(
                &fitted(
                    MutualInformationSelector::new(),
                    features,
                    target_of(labels),
                ),
                "f",
            )
        };

        assert!(score(&plain) > 0.5);
        assert_eq!(score(&mixed), score(&plain));
        let labels = Float64Chunked::from_vec("y".into(), vec![-0.0, 0.0]);
        assert!(matches!(
            Target::new(&labels, MITask::Classification),
            Target::Classes { ids, n_classes: 1 } if ids == [Some(0), Some(0)]
        ));
    }

    #[test]
    fn test_constant_inputs_score_zero_on_many_unique_labels() {
        // A constant feature, or a target with no repeated label, over many
        // rows: both score zero, and before singleton labels are counted.
        let n = 200_000;
        let labels: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let pairs: Vec<(f64, f64)> = labels.iter().map(|&y| (5.0, y)).collect();
        assert_eq!(score_feature(&pairs, MITask::Classification, 3), 0.0);

        let one_label: Vec<(f64, f64)> = labels.iter().map(|&x| (x, 1.0)).collect();
        assert_eq!(score_feature(&one_label, MITask::Classification, 3), 0.0);

        let unique: Vec<(f64, f64)> = labels.iter().map(|&y| (y.sin(), y)).collect();
        assert_eq!(score_feature(&unique, MITask::Classification, 3), 0.0);
    }

    #[test]
    fn test_all_null_feature_scores_zero_and_is_not_selected() {
        let (mut features, target) = classification_features(N);
        let empty = Column::from(Series::new("empty".into(), &[None::<f64>; N]));
        features.with_column(empty).unwrap();
        let mi = fitted(
            MutualInformationSelector::new().k(3),
            features.clone(),
            target,
        );

        assert_eq!(score_of(&mi, "empty"), 0.0);
        assert!(!selected(&mi, features).contains(&"empty".to_string()));
    }

    #[test]
    fn test_default_builder_values() {
        let mi = MutualInformationSelector::default();

        assert_eq!(mi.k, 10);
        assert_eq!(mi.task, MITask::Classification);
        assert_eq!(mi.n_neighbors, 3);
        assert!(!mi.fitted);
        assert!(mi.selected_columns.is_none());
    }

    #[test]
    fn test_mitask_default_is_classification() {
        assert_eq!(MITask::default(), MITask::Classification);
    }

    /// The definition of both estimators, computed from every pair of rows.
    fn score_by_all_pairs(pairs: &[(f64, f64)], task: MITask, n_neighbors: usize) -> f64 {
        let mut rows = pairs.to_vec();
        if task == MITask::Classification {
            rows.retain(|row| pairs.iter().filter(|other| other.1 == row.1).count() >= 2);
        }
        let min_rows = if task == MITask::Regression { 3 } else { 2 };
        let (Some(x_unit), Some(y_unit), true) = (
            unit_scale(rows.iter().map(|row| row.0)),
            unit_scale(rows.iter().map(|row| row.1)),
            rows.len() >= min_rows,
        ) else {
            return 0.0;
        };
        for row in &mut rows {
            *row = (x_unit.apply(row.0), y_unit.apply(row.1));
        }
        let psi = |count: usize| digamma(count as f64);
        let count = |i: usize, near: &dyn Fn((f64, f64)) -> bool| {
            let others = rows.iter().enumerate().filter(|&(j, _)| j != i);
            others.filter(|&(_, &row)| near(row)).count()
        };
        let kth = |mut distances: Vec<f64>| {
            distances.sort_by(f64::total_cmp);
            let k = n_neighbors.clamp(1, distances.len());
            (k, distances[k - 1])
        };
        let n = rows.len() as f64;
        let (mut k_sum, mut size_sum, mut near_sum) = (0.0, 0.0, 0.0);
        for (i, &(x, y)) in rows.iter().enumerate() {
            let others = rows.iter().enumerate().filter(|&(j, _)| j != i);
            if task == MITask::Classification {
                let same = others.filter(|(_, row)| row.1 == y);
                let (k, radius) = kth(same.map(|(_, row)| (x - row.0).abs()).collect());
                let radius = shrink(radius);
                k_sum += psi(k);
                size_sum += psi(count(i, &|row| row.1 == y) + 1);
                near_sum += psi(count(i, &|row| (x - row.0).abs() <= radius) + 1);
            } else {
                let distance = |row: &(f64, f64)| (x - row.0).abs().max((y - row.1).abs());
                let (k, radius) = kth(others.map(|(_, row)| distance(row)).collect());
                k_sum = psi(k);
                near_sum += psi(count(i, &|row| (x - row.0).abs() < radius) + 1)
                    + psi(count(i, &|row| (y - row.1).abs() < radius) + 1);
            }
        }
        let mi = match task {
            MITask::Classification => psi(rows.len()) + (k_sum - size_sum - near_sum) / n,
            MITask::Regression => k_sum + psi(rows.len()) - near_sum / n,
        };
        mi.max(0.0)
    }

    proptest::proptest! {
        /// The sorted searches and the k-d tree are shortcuts, so the scores
        /// must equal the all-pairs ones bit for bit, with and without ties and
        /// on both sides of the brute-force fallback.
        #[test]
        fn prop_scores_equal_all_pairs_scores(
            rows in proptest::collection::vec((-1.0..1.0_f64, -1.0..1.0_f64), 1..250),
            x_steps in proptest::sample::select(vec![1.0, 4.0, 30.0, 1e15]),
            y_steps in proptest::sample::select(vec![1.0, 4.0, 30.0, 1e15]),
            n_neighbors in proptest::sample::select(vec![0, 1, 3, 9, 40, 300]),
        ) {
            // Few steps give heavy ties, 1e15 practically none.
            let pairs: Vec<(f64, f64)> = rows
                .iter()
                .map(|(x, y)| ((x * x_steps).round(), (y * y_steps).round()))
                .collect();
            for task in [MITask::Classification, MITask::Regression] {
                proptest::prop_assert_eq!(
                    score_feature(&pairs, task, n_neighbors).to_bits(),
                    score_by_all_pairs(&pairs, task, n_neighbors).to_bits()
                );
            }
        }
    }
}
