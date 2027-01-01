//! Feature scaling and centering.
//!
//! Analogous to `sklearn.preprocessing.scaler`. Provides:
//! - [`StandardScaler`] — z-score normalization
//! - [`MinMaxScaler`] — min-max scaling to a range
//! - [`RobustScaler`] — scaling robust to outliers via IQR

use polars::prelude::*;

use crate::streaming::batch_columns::BatchColumns;
use crate::streaming::online_stats::PerColumnOnlineStatistics;
use crate::streaming::partial_fit::require_started;
use crate::traits::FeatureNamesOut;
use crate::traits::inverse::{HasInverse, InverseTransform};
#[cfg(feature = "lazy")]
use crate::traits::lazy::{
    LazyColumn, Magnitudes, collect_fit_frame, literal_column, replace_lazy_columns,
    require_lazy_f64_columns,
};
use crate::traits::output_names::{ensure_required_present, fitted_state, identity_names};
use crate::traits::schema::{RequiresSchema, SchemaSpec};
use crate::traits::streaming::FitPartial;
use crate::traits::{Error, Fit, Result, Transform};
#[cfg(feature = "lazy")]
use crate::traits::{FitLazy, TransformLazy};
#[cfg(feature = "lazy")]
use crate::util::check_no_overflow;
use crate::util::{
    copy_sort_keys, f64_column, finite_f64_values, from_sort_key, map_columns, not_finite_error,
    replace_f64_column, replace_f64_column_finite, require_f64_columns, require_finite,
    select_with_next,
};

/// Standardize features by removing the mean and scaling to unit variance.
///
/// For each column `x`, computes `(x - mean) / std` where `mean` and `std`
/// are learned from the training data.
///
/// With the `parallel` cargo feature, `fit` spreads the columns of a large
/// frame over the rayon thread pool. The result is identical.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::scaler::StandardScaler;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut scaler = StandardScaler::new();
/// scaler.fit(df.clone())?;
/// let scaled = scaler.transform(df)?;
/// assert_eq!(scaled.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StandardScaler {
    fitted: bool,
    params: Option<Vec<ScaleParam>>,
    with_mean: bool,
    with_std: bool,
    /// Running statistics of a batched fit ([`FitPartial`]).
    #[cfg_attr(feature = "serde", serde(skip))]
    partial: Option<PerColumnOnlineStatistics>,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct ScaleParam {
    name: String,
    mean: f64,
    std: f64,
}

impl StandardScaler {
    /// Drop the fitted state, and any batched fit in progress, so a failed
    /// fit cannot reuse stale parameters.
    fn reset_fit(&mut self) {
        self.clear_fitted();
        self.partial = None;
    }

    /// Drop the fitted parameters but keep a batched fit in progress. Its
    /// running statistics do not depend on `with_mean` or `with_std`.
    fn clear_fitted(&mut self) {
        self.fitted = false;
        self.params = None;
    }

    /// Create a new `StandardScaler`.
    ///
    /// Both centering and scaling are enabled by default.
    pub fn new() -> Self {
        Self {
            fitted: false,
            params: None,
            with_mean: true,
            with_std: true,
            partial: None,
        }
    }

    /// Whether to center the data by subtracting the mean (default: `true`).
    ///
    /// Calling this after `fit` clears the fitted state, so the scaler must be
    /// refit before `transform` or `inverse_transform`. A batched fit in
    /// progress keeps its batches, and the next `finalize_fit` uses the new
    /// setting.
    pub fn with_mean(mut self, value: bool) -> Self {
        self.with_mean = value;
        self.clear_fitted();
        self
    }

    /// Whether to scale the data to unit variance (default: `true`).
    ///
    /// Calling this after `fit` clears the fitted state, so the scaler must be
    /// refit before `transform` or `inverse_transform`. A batched fit in
    /// progress keeps its batches, and the next `finalize_fit` uses the new
    /// setting.
    pub fn with_std(mut self, value: bool) -> Self {
        self.with_std = value;
        self.clear_fitted();
        self
    }

    /// The fitted mean of each scaled column, in fit order.
    ///
    /// `None` before `fit` and when centering is off ([`with_mean`](Self::with_mean)).
    pub fn mean(&self) -> Option<Vec<(&str, f64)>> {
        if !self.with_mean {
            return None;
        }
        let params = self.params.as_ref()?;
        Some(params.iter().map(|p| (p.name.as_str(), p.mean)).collect())
    }

    /// The fitted population standard deviation of each scaled column, in
    /// fit order.
    ///
    /// `None` before `fit` and when scaling is off ([`with_std`](Self::with_std)).
    pub fn std(&self) -> Option<Vec<(&str, f64)>> {
        if !self.with_std {
            return None;
        }
        let params = self.params.as_ref()?;
        Some(params.iter().map(|p| (p.name.as_str(), p.std)).collect())
    }

    /// Each fitted column with the mean that `transform` subtracts and the
    /// standard deviation it divides by: 0 and 1 for a part that is off.
    #[cfg(feature = "onnx")]
    pub(crate) fn fitted_columns(
        &self,
        method: &str,
    ) -> Result<impl Iterator<Item = (&str, f64, f64)>> {
        let params = fitted_state(self.fitted, self.params.as_ref(), "StandardScaler", method)?;
        Ok(params.iter().map(|p| (p.name.as_str(), p.mean, p.std)))
    }

    /// Validate a column's finite-value mean and population variance and
    /// turn them into its fitted parameters. `fit` reads them with Polars
    /// kernels and `finalize_fit` from running statistics, so both apply the
    /// same checks. `var` is only called when scaling is enabled.
    ///
    /// `constant` says whether the finite values' minimum equals their
    /// maximum. That, not the size of the standard deviation, decides a
    /// zero-variance column: rounding can leave a constant column far from
    /// zero with a small nonzero deviation, while genuine spread can sit far
    /// below `f64::EPSILON`.
    fn param_from_stats(
        &self,
        name: &str,
        mean: Option<f64>,
        constant: bool,
        var: impl FnOnce() -> Option<f64>,
    ) -> Result<ScaleParam> {
        let no_values = || {
            Error::Computation(format!(
                "StandardScaler: column '{name}' has no non-null, finite values. \
                 Cannot scale an all-null or all-NaN column. Impute first or drop the column."
            ))
        };
        let fitted_mean = mean.ok_or_else(no_values)?;

        let (col_mean, col_std) = if self.with_mean || self.with_std {
            require_finite(
                fitted_mean,
                "StandardScaler",
                &format!("column '{name}' mean"),
            )?;
            let mean = if self.with_mean { fitted_mean } else { 0.0 };

            let std = if self.with_std {
                let var = var().ok_or_else(no_values)?;
                if !var.is_finite() || var < 0.0 {
                    return Err(not_finite_error(
                        "StandardScaler",
                        &format!("column '{name}' variance"),
                    ));
                }
                let s = require_finite(
                    var.sqrt(),
                    "StandardScaler",
                    &format!("column '{name}' standard deviation"),
                )?;
                if constant || s == 0.0 {
                    return Err(Error::Computation(format!(
                        "StandardScaler: column '{}' has zero variance. \
                         Try removing it with VarianceThreshold or setting with_std(false).",
                        name
                    )));
                }
                s
            } else {
                1.0
            };
            (mean, std)
        } else {
            (0.0, 1.0)
        };
        Ok(ScaleParam {
            name: name.to_owned(),
            mean: col_mean,
            std: col_std,
        })
    }
}

impl Default for StandardScaler {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether the finite values of `ca` are all equal, as when it has none.
/// Stops at the first one that differs.
fn is_constant(ca: &Float64Chunked) -> bool {
    let mut finite = ca
        .downcast_iter()
        .flat_map(|arr| arr.non_null_values_iter())
        .filter(|v| v.is_finite());
    finite.next().is_none_or(|first| finite.all(|v| v == first))
}

impl Fit<DataFrame> for StandardScaler {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.reset_fit();

        let n_cols = x.width();
        if x.height() == 0 || n_cols == 0 {
            return Err(Error::InvalidInput(
                "StandardScaler.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }

        let col_names = require_f64_columns(&x, "StandardScaler")?;

        let mut columns = Vec::with_capacity(col_names.len());
        let mut constant = None;
        for name in &col_names {
            let ca = f64_column(&x, name, "StandardScaler", "fit")?;
            columns.push(ca);
            if self.with_std && is_constant(ca) {
                // An error, so the columns after this one are not needed.
                constant = Some(ca.name());
                break;
            }
        }
        let params = crate::util::map_columns(&columns, |ca, _| {
            // Polars sums chunk by chunk, so the finite values keep the chunks.
            let finite = finite_f64_values(ca, "StandardScaler")?;
            let constant = constant == Some(ca.name());
            self.param_from_stats(ca.name(), finite.mean(), constant, || finite.var(0))
        })?;

        self.params = Some(params);
        self.fitted = true;

        Ok(())
    }
}

impl Transform<DataFrame> for StandardScaler {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<Self::Output> {
        let params = fitted_state(
            self.fitted,
            self.params.as_ref(),
            "StandardScaler",
            "transform",
        )?;
        let mut out = x;

        for p in params {
            let mean = p.mean;
            let std = p.std;
            replace_f64_column_finite(&mut out, &p.name, "StandardScaler", "transform", |v| {
                (v - mean) / std
            })?;
        }

        Ok(out)
    }
}

/// Batched fit: the running mean and population variance of each column's
/// finite values give the same parameters `fit` computes on the concatenated
/// batches, up to rounding, with the same checks. Rounding and overflow can
/// change an outcome at the edge:
///
/// * A spread near `1e154`, such as `[0.0, 2e154]`, gets a finite variance
///   here, where `fit`'s sum of squared deviations overflows.
/// * The running mean is centred on the first value seen, so when huge values
///   cancel (`2^55`, `-2^55`, `3.0`) a small mean can be lost, and the result
///   depends on the batch order.
///
/// ```rust
/// use featrs::prelude::*;
/// use polars::prelude::*;
///
/// let mut scaler = StandardScaler::new();
/// scaler.partial_fit(df!("x" => [1.0, 2.0])?)?;
/// scaler.partial_fit(df!("x" => [3.0, 4.0])?)?;
/// scaler.finalize_fit()?;
/// let out = scaler.transform(df!("x" => [2.5])?)?;
/// assert_eq!(out.column("x")?.f64()?.get(0), Some(0.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
impl FitPartial<DataFrame> for StandardScaler {
    fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
        if x.height() == 0 {
            return Ok(());
        }
        self.partial
            .get_or_insert_with(PerColumnOnlineStatistics::new)
            .add_batch(&x, "StandardScaler.partial_fit")?;
        self.clear_fitted();
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        self.clear_fitted();
        let stats = require_started(self.partial.as_ref(), "StandardScaler")?;
        let params = stats
            .iter()
            .map(|(name, col)| {
                let finite = col.count() > 0;
                let constant = col.min() == col.max();
                self.param_from_stats(name, finite.then(|| col.mean()), constant, || {
                    finite.then(|| col.population_variance())
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.params = Some(params);
        self.fitted = true;
        Ok(())
    }

    fn reset_partial_fit(&mut self) {
        self.reset_fit();
    }
}

#[cfg(feature = "lazy")]
impl FitLazy for StandardScaler {
    type Output = ();

    fn fit_lazy(&mut self, x: LazyFrame) -> Result<()> {
        self.reset_fit();
        let df = collect_fit_frame(x, "StandardScaler")?;
        self.fit(df)
    }
}

/// `f` applied to every value of column `name` in a lazy plan, failing the
/// collect where eager `transform` fails: on a finite value that `f` maps to
/// `±inf` (#650).
#[cfg(feature = "lazy")]
fn finite_map(
    name: &str,
    who: &'static str,
    bounds: &mut Magnitudes,
    f: impl Fn(f64) -> f64 + Copy + Send + Sync + 'static,
) -> LazyColumn {
    let can_fail = bounds.apply_monotonic(name, f);
    let owned = name.to_owned();
    let mapped = literal_column(name).map(
        move |c: Column| {
            let ca = c.f64()?;
            let mapped = ca.apply_values(f);
            check_no_overflow(ca, &mapped, &owned, who, "transform_lazy")
                .map_err(|e| PolarsError::ComputeError(e.to_string().into()))?;
            Ok(mapped.into_column())
        },
        |_, field| Ok(Field::new(field.name().clone(), DataType::Float64)),
    );
    LazyColumn {
        expr: mapped.alias(name),
        can_fail,
    }
}

#[cfg(feature = "lazy")]
impl TransformLazy for StandardScaler {
    type Output = LazyFrame;

    /// Append `(col - mean) / std` for every fitted column to the plan.
    /// Nulls stay null, and no data is collected. As with `transform`, a
    /// finite value that scales past `f64::MAX` is an error, raised when the
    /// plan is collected.
    ///
    /// # Errors
    ///
    /// Returns `Error::NotFitted` if called before fitting, and
    /// `Error::InvalidInput` if a fitted column is missing or is not `Float64`.
    fn transform_lazy(&self, x: LazyFrame) -> Result<LazyFrame> {
        let mut bounds = Magnitudes::of(&x);
        self.transform_lazy_bounded(x, &mut bounds)
    }

    fn transform_lazy_bounded(&self, x: LazyFrame, bounds: &mut Magnitudes) -> Result<LazyFrame> {
        let params = match &self.params {
            Some(params) if self.fitted => params,
            _ => {
                return Err(Error::NotFitted(
                    "StandardScaler has not been fitted. \
                     Call .fit(dataframe) or .fit_lazy(lazy_frame) before .transform_lazy()."
                        .into(),
                ));
            }
        };
        let mut out = x;
        require_lazy_f64_columns(
            &mut out,
            params.iter().map(|p| p.name.as_str()),
            "StandardScaler",
        )?;
        let mut columns = Vec::with_capacity(params.len());
        for p in params {
            let (mean, std) = (p.mean, p.std);
            columns.push(finite_map(&p.name, "StandardScaler", bounds, move |v| {
                (v - mean) / std
            }));
        }
        Ok(replace_lazy_columns(out, columns, bounds))
    }
}

impl InverseTransform<DataFrame> for StandardScaler {
    type Output = DataFrame;

    /// Undo the z-score transform: `x * std + mean` per column.
    ///
    /// Columns whose scaling was disabled at fit time store `std = 1`, and
    /// columns whose centering was disabled store `mean = 0`, so the same
    /// formula restores both configurations.
    fn inverse_transform(&self, x: DataFrame) -> Result<DataFrame> {
        let params = self.params.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "StandardScaler has not been fitted. \
                 Call .fit(dataframe) before .inverse_transform()."
                    .into(),
            )
        })?;
        let mut out = x;

        for p in params {
            let mean = p.mean;
            let std = p.std;
            replace_f64_column(
                &mut out,
                &p.name,
                "StandardScaler",
                "inverse_transform",
                |v| v * std + mean,
            )?;
        }

        Ok(out)
    }
}

impl HasInverse for StandardScaler {}

/// Scale features to a given range (default `[0, 1]`).
///
/// For each column `x`, computes `(x - min) / (max - min) * range + range_min`.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::scaler::MinMaxScaler;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut scaler = MinMaxScaler::new().feature_range((-1.0, 1.0));
/// scaler.fit(df.clone())?;
/// let scaled = scaler.transform(df)?;
/// assert_eq!(scaled.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MinMaxScaler {
    fitted: bool,
    params: Option<Vec<MinMaxParam>>,
    feature_range: (f64, f64),
    /// Running extrema of a batched fit ([`FitPartial`]).
    #[cfg_attr(feature = "serde", serde(skip))]
    partial: Option<MinMaxPartial>,
}

/// Per-column minimum and maximum over the batches of a batched fit,
/// ignoring `NaN` like the Polars kernels `fit` uses. `None` until a batch
/// holds a non-null, non-`NaN` value.
struct MinMaxPartial {
    columns: BatchColumns,
    extrema: Vec<Option<(f64, f64)>>,
}

/// A fitted column: its extrema and the feature range the scaler was fitted
/// with. The span and the range width are kept apart rather than folded into
/// one `width / span` scale, which can overflow or underflow even when both
/// are finite (#563).
///
/// `transform` normalises by the span first and applies the range width
/// second, and `inverse_transform` does the opposite. For a column with finite
/// extrema, the position `t = (v - min) / span` on finite training values is
/// in `[0, 1]`, exactly `0` at `min` and exactly `1` at `max`, and [`Lerp`]
/// keeps the result inside `[r_min, r_max]`: the column extrema map to the
/// range endpoints and back exactly, and every finite training value stays
/// finite.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MinMaxParam {
    name: String,
    min: f64,
    max: f64,
    r_min: f64,
    r_max: f64,
}

impl MinMaxParam {
    fn span(&self) -> f64 {
        self.max - self.min
    }

    fn width(&self) -> f64 {
        self.r_max - self.r_min
    }

    /// From a position in the column to the feature range.
    fn to_range(&self) -> Lerp {
        Lerp::new(self.r_min, self.r_max, self.width())
    }

    /// From a position in the feature range back to the column.
    fn to_column(&self) -> Lerp {
        Lerp::new(self.min, self.max, self.span())
    }
}

/// `lo + t * (hi - lo)` for `lo < hi`, following C++'s `std::lerp` (P0811):
/// exactly `lo` at `t = 0` and `hi` at `t = 1`, monotonic in `t`, and within
/// `[lo, hi]` for `t` in `[0, 1]`, so the endpoints never round past each
/// other or past `f64::MAX`. `±inf` and `NaN` in `t` come out as `±inf` and
/// `NaN`.
///
/// The naive `lo + t * width` is none of these: with `lo = 1.5 * 2^971` and
/// `hi = f64::MAX`, `width` rounds up by half an ulp and `lo + 1.0 * width`
/// is `+inf`. The form is chosen once per column, and `with_lerp!` runs
/// each one in its own branch-free loop:
///
/// - A range across zero uses `t * hi + (1 - t) * lo`. Both terms lie in
///   `[lo, hi]` for `t` in `[0, 1]`, and share the result's sign outside it,
///   so an extrapolated value overflows only when the result does.
/// - A one-sided range is anchored at the endpoint nearer zero, as
///   `lo + t * width` or `hi - (1 - t) * width`. When the far endpoint comes
///   back exactly from the anchor and `width`, rounding is monotonic, so the
///   properties above hold with no further work.
/// - Otherwise the width rounded the far endpoint off, and `Pinned` pins
///   the result to it at `t = 1` (or `0`) and where it lands on the wrong
///   side of it.
#[derive(Clone, Copy)]
enum Lerp {
    Across { lo: f64, hi: f64 },
    FromLo { lo: f64, width: f64 },
    FromHi { hi: f64, width: f64 },
    Pinned { lo: f64, hi: f64, width: f64 },
}

impl Lerp {
    /// `width` is `hi - lo` as the caller computed it.
    fn new(lo: f64, hi: f64, width: f64) -> Self {
        if lo < 0.0 && hi > 0.0 {
            Self::Across { lo, hi }
        } else if lo >= 0.0 && lo + width == hi {
            Self::FromLo { lo, width }
        } else if hi <= 0.0 && hi - width == lo {
            Self::FromHi { hi, width }
        } else {
            Self::Pinned { lo, hi, width }
        }
    }

    /// The `Pinned` form. Plain comparisons (no `f64::min` or `max`) leave a
    /// `NaN` as it is: from `t`, or from parameters fitted on `±inf` input
    /// (#183), which also land here.
    fn pinned(lo: f64, hi: f64, width: f64, t: f64) -> f64 {
        if lo >= 0.0 {
            let x = lo + t * width;
            let pin = (t == 1.0) | ((t < 1.0) & (x > hi)) | ((t > 1.0) & (x < hi));
            if pin { hi } else { x }
        } else {
            let x = hi - (1.0 - t) * width;
            let pin = (t == 0.0) | ((t > 0.0) & (x < lo)) | ((t < 0.0) & (x > lo));
            if pin { lo } else { x }
        }
    }
}

/// Bind `$f` to the per-value function of the [`Lerp`] `$lerp` and evaluate
/// `$body` with it, once per form, so the loop over a column's values has no
/// branch on the form and vectorizes.
macro_rules! with_lerp {
    ($lerp:expr, $f:ident => $body:expr) => {
        match $lerp {
            Lerp::Across { lo, hi } => {
                let $f = move |t: f64| t * hi + (1.0 - t) * lo;
                $body
            }
            Lerp::FromLo { lo, width } => {
                let $f = move |t: f64| lo + t * width;
                $body
            }
            Lerp::FromHi { hi, width } => {
                let $f = move |t: f64| hi - (1.0 - t) * width;
                $body
            }
            Lerp::Pinned { lo, hi, width } => {
                let $f = move |t: f64| Lerp::pinned(lo, hi, width, t);
                $body
            }
        }
    };
}

impl MinMaxScaler {
    /// Drop the fitted state, and any batched fit in progress, so a failed
    /// fit cannot reuse stale parameters.
    fn reset_fit(&mut self) {
        self.fitted = false;
        self.params = None;
        self.partial = None;
    }

    /// Create a new `MinMaxScaler` that scales to `[0, 1]`.
    pub fn new() -> Self {
        Self {
            fitted: false,
            params: None,
            feature_range: (0.0, 1.0),
            partial: None,
        }
    }

    /// Set the output feature range (default `(0.0, 1.0)`).
    ///
    /// The minimum must be smaller than the maximum and their difference
    /// must be finite; [`Fit::fit`] rejects any other range. A range set
    /// after `fit` is only used by the next `fit`: `transform` and
    /// `inverse_transform` keep the range the scaler was fitted with.
    pub fn feature_range(mut self, range: (f64, f64)) -> Self {
        self.feature_range = range;
        self
    }

    /// The fitted minimum and maximum of each scaled column, in fit order,
    /// or `None` before `fit`.
    pub fn data_min_max(&self) -> Option<Vec<(&str, f64, f64)>> {
        let params = self.params.as_ref()?;
        Some(
            params
                .iter()
                .map(|p| (p.name.as_str(), p.min, p.max))
                .collect(),
        )
    }

    /// The feature range the fitted parameters map to, or `None` before `fit`.
    ///
    /// A range set with [`feature_range`](Self::feature_range) after `fit`
    /// only takes effect at the next `fit`, so this can differ from it.
    pub fn fitted_feature_range(&self) -> Option<(f64, f64)> {
        let first = self.params.as_ref()?.first()?;
        Some((first.r_min, first.r_max))
    }

    /// Reject a feature range that `fit` and `finalize_fit` cannot use.
    fn check_feature_range(&self) -> Result<()> {
        let (r_min, r_max) = self.feature_range;
        // The NaN checks cover a range endpoint that is not a number, which no
        // comparison would reject. The width check rejects an infinite
        // endpoint, and a finite pair whose difference overflows: scaling by
        // that infinite width would map the column minimum to NaN (#499).
        let range_width = r_max - r_min;
        if r_min >= r_max || r_min.is_nan() || r_max.is_nan() || !range_width.is_finite() {
            return Err(Error::InvalidInput(format!(
                "MinMaxScaler: feature_range ({}, {}) is invalid. \
                 The minimum must be smaller than the maximum, and the \
                 difference between them must be finite.",
                r_min, r_max
            )));
        }
        Ok(())
    }

    /// Validate a column's minimum and maximum (`None` when it has no
    /// non-null, non-`NaN` value) and turn them into its fitted parameters,
    /// for the current, already checked, feature range. `fit` and
    /// `finalize_fit` share it, so both apply the same checks.
    fn param_from_extrema(&self, name: &str, extrema: Option<(f64, f64)>) -> Result<MinMaxParam> {
        let (r_min, r_max) = self.feature_range;
        let (col_min, col_max) = match extrema {
            Some(extrema) => extrema,
            None => {
                return Err(Error::Computation(format!(
                    "MinMaxScaler: column '{}' has no non-null, non-NaN values. \
                     Cannot scale an all-null or all-NaN column. Impute first or drop the column.",
                    name
                )));
            }
        };
        let span = col_max - col_min;

        // ±inf input values are left to the input policy in #183; only a
        // finite min and max whose difference overflows is rejected here.
        if col_min.is_finite() && col_max.is_finite() && !span.is_finite() {
            return Err(not_finite_error(
                "MinMaxScaler",
                &format!("column '{name}' span (max - min)"),
            ));
        }

        // Exact: a scale-free threshold cannot tell genuine spread at `1e-17`
        // from rounding. Any nonzero span works with any valid range, because
        // the span and the range width are applied one after the other (#563).
        if span == 0.0 {
            return Err(Error::Computation(format!(
                "MinMaxScaler: column '{}' is constant (all values = {}). \
                 Cannot scale a constant column. Remove it or use StandardScaler \
                 with with_std(false).",
                name, col_min
            )));
        }

        Ok(MinMaxParam {
            name: name.to_owned(),
            min: col_min,
            max: col_max,
            r_min,
            r_max,
        })
    }
}

impl Default for MinMaxScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for MinMaxScaler {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.reset_fit();

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "MinMaxScaler.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }
        let col_names = require_f64_columns(&x, "MinMaxScaler")?;
        self.check_feature_range()?;
        let mut params = Vec::new();

        for name in &col_names {
            let ca = f64_column(&x, name, "MinMaxScaler", "fit")?;
            params.push(self.param_from_extrema(name, polars_extrema(ca))?);
        }

        self.params = Some(params);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for MinMaxScaler {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let params = fitted_state(
            self.fitted,
            self.params.as_ref(),
            "MinMaxScaler",
            "transform",
        )?;
        let mut out = x;

        for p in params {
            let (min, span) = (p.min, p.span());
            with_lerp!(p.to_range(), lerp => replace_f64_column_finite(
                &mut out,
                &p.name,
                "MinMaxScaler",
                "transform",
                |v| lerp((v - min) / span),
            ))?;
        }

        Ok(out)
    }
}

/// Minimum and maximum of a column, ignoring `NaN` like the Polars kernels,
/// or `None` when it has no non-null, non-`NaN` value. `±Inf` counts, as in
/// `fit` (#183).
fn polars_extrema(ca: &Float64Chunked) -> Option<(f64, f64)> {
    match (ca.min(), ca.max()) {
        (Some(min), Some(max)) if !min.is_nan() && !max.is_nan() => Some((min, max)),
        _ => None,
    }
}

/// Batched fit: the minimum and maximum over every batch equal those of the
/// concatenated batches exactly, so the parameters match `fit` bit for bit.
impl FitPartial<DataFrame> for MinMaxScaler {
    fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
        const WHO: &str = "MinMaxScaler.partial_fit";
        if x.height() == 0 {
            return Ok(());
        }
        // Fail on an unusable range before reading any data.
        self.check_feature_range()?;
        // Read every column before updating any, so a rejected batch changes
        // nothing.
        let batch_extrema = |columns: &BatchColumns| {
            columns
                .names()
                .iter()
                .map(|name| {
                    let ca = x
                        .column(name)
                        .and_then(|c| c.f64())
                        .map_err(|e| Error::InvalidInput(format!("{WHO}: column '{name}'. {e}")))?;
                    Ok(polars_extrema(ca))
                })
                .collect::<Result<Vec<_>>>()
        };
        match &mut self.partial {
            Some(partial) => {
                partial.columns.check(&x, WHO)?;
                let batch = batch_extrema(&partial.columns)?;
                for (seen, new) in partial.extrema.iter_mut().zip(batch) {
                    if let Some((min, max)) = new {
                        *seen =
                            Some(seen.map_or((min, max), |(lo, hi)| (lo.min(min), hi.max(max))));
                    }
                }
            }
            None => {
                let columns = BatchColumns::from_first_batch(&x, WHO)?;
                let extrema = batch_extrema(&columns)?;
                self.partial = Some(MinMaxPartial { columns, extrema });
            }
        }
        self.fitted = false;
        self.params = None;
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        self.fitted = false;
        self.params = None;
        let partial = self.partial.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "MinMaxScaler.finalize_fit: no batch with rows was passed to partial_fit.".into(),
            )
        })?;
        self.check_feature_range()?;
        let params = partial
            .columns
            .names()
            .iter()
            .zip(&partial.extrema)
            .map(|(name, extrema)| self.param_from_extrema(name, *extrema))
            .collect::<Result<Vec<_>>>()?;
        self.params = Some(params);
        self.fitted = true;
        Ok(())
    }

    fn reset_partial_fit(&mut self) {
        self.reset_fit();
    }
}

#[cfg(feature = "lazy")]
impl FitLazy for MinMaxScaler {
    type Output = ();

    fn fit_lazy(&mut self, x: LazyFrame) -> Result<()> {
        self.reset_fit();
        let df = collect_fit_frame(x, "MinMaxScaler")?;
        self.fit(df)
    }
}

#[cfg(feature = "lazy")]
impl TransformLazy for MinMaxScaler {
    type Output = LazyFrame;

    /// Append the min-max scaling of every fitted column to the plan, using
    /// the same per-value function as the eager `transform`, so the results
    /// match bit for bit. Nulls stay null, and no data is collected. As with
    /// `transform`, a finite value that scales past `f64::MAX` is an error,
    /// raised when the plan is collected.
    ///
    /// # Errors
    ///
    /// Returns `Error::NotFitted` if called before fitting, and
    /// `Error::InvalidInput` if a fitted column is missing or is not `Float64`.
    fn transform_lazy(&self, x: LazyFrame) -> Result<LazyFrame> {
        let mut bounds = Magnitudes::of(&x);
        self.transform_lazy_bounded(x, &mut bounds)
    }

    fn transform_lazy_bounded(&self, x: LazyFrame, bounds: &mut Magnitudes) -> Result<LazyFrame> {
        let params = match &self.params {
            Some(params) if self.fitted => params,
            _ => {
                return Err(Error::NotFitted(
                    "MinMaxScaler has not been fitted. \
                     Call .fit(dataframe) or .fit_lazy(lazy_frame) before .transform_lazy()."
                        .into(),
                ));
            }
        };
        let mut out = x;
        require_lazy_f64_columns(
            &mut out,
            params.iter().map(|p| p.name.as_str()),
            "MinMaxScaler",
        )?;
        let mut columns = Vec::with_capacity(params.len());
        for p in params {
            let (min, span) = (p.min, p.span());
            columns.push(with_lerp!(p.to_range(), lerp => finite_map(
                &p.name,
                "MinMaxScaler",
                bounds,
                move |v| lerp((v - min) / span),
            )));
        }
        Ok(replace_lazy_columns(out, columns, bounds))
    }
}

impl InverseTransform<DataFrame> for MinMaxScaler {
    type Output = DataFrame;

    /// Undo the min-max scaling per column: divide `x - range_min` by the
    /// range width first, then apply the training span, `t * (max - min) +
    /// min`.
    ///
    /// For columns with finite extrema, the fitted range endpoints map back to
    /// the training min and max exactly. Values outside the fitted range
    /// extrapolate past the original training min/max instead of being clipped.
    fn inverse_transform(&self, x: DataFrame) -> Result<DataFrame> {
        let params = self.params.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "MinMaxScaler has not been fitted. \
                 Call .fit(dataframe) before .inverse_transform()."
                    .into(),
            )
        })?;
        let mut out = x;

        for p in params {
            let (r_min, width) = (p.r_min, p.width());
            with_lerp!(p.to_column(), lerp => replace_f64_column(
                &mut out,
                &p.name,
                "MinMaxScaler",
                "inverse_transform",
                |y| lerp((y - r_min) / width),
            ))?;
        }

        Ok(out)
    }
}

impl HasInverse for MinMaxScaler {}

/// Scale features using statistics robust to outliers.
///
/// For each column `x`, computes `(x - median) / IQR` using the
/// interquartile range, which is insensitive to outliers.
///
/// With the `parallel` cargo feature, `fit` spreads the columns of a large
/// frame over the rayon thread pool. The result is identical.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::scaler::RobustScaler;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut scaler = RobustScaler::new().with_centering(true);
/// scaler.fit(df.clone())?;
/// let scaled = scaler.transform(df)?;
/// assert_eq!(scaled.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RobustScaler {
    fitted: bool,
    params: Option<Vec<RobustParam>>,
    with_centering: bool,
    with_scaling: bool,
    /// Running statistics of a batched fit ([`FitPartial`]).
    #[cfg(feature = "quantiles")]
    #[cfg_attr(feature = "serde", serde(skip))]
    partial: Option<PerColumnOnlineStatistics>,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct RobustParam {
    name: String,
    center: f64,
    scale: f64,
}

impl RobustScaler {
    /// Drop the fitted state, and any batched fit in progress, so a failed
    /// fit cannot reuse stale parameters.
    fn reset_fit(&mut self) {
        self.clear_fitted();
        #[cfg(feature = "quantiles")]
        {
            self.partial = None;
        }
    }

    /// Drop the fitted parameters but keep a batched fit in progress. Its
    /// running statistics do not depend on `with_centering` or `with_scaling`.
    fn clear_fitted(&mut self) {
        self.fitted = false;
        self.params = None;
    }

    /// Create a new `RobustScaler` with centering and scaling enabled.
    pub fn new() -> Self {
        Self {
            fitted: false,
            params: None,
            with_centering: true,
            with_scaling: true,
            #[cfg(feature = "quantiles")]
            partial: None,
        }
    }

    /// Append the columns `other` was fitted on, as if this scaler had been
    /// fitted on them too. Both must have the same settings.
    pub(crate) fn absorb(&mut self, other: Self) {
        let params = other.params.unwrap_or_default();
        self.params.get_or_insert_default().extend(params);
        self.fitted = true;
    }

    /// Whether to center by subtracting the median (default: `true`).
    ///
    /// Calling this after `fit` clears the fitted state, so the scaler must be
    /// refit before `transform` or `inverse_transform`. A batched fit in
    /// progress keeps its batches, and the next `finalize_fit` uses the new
    /// setting.
    pub fn with_centering(mut self, value: bool) -> Self {
        self.with_centering = value;
        self.clear_fitted();
        self
    }

    /// Whether to scale by the IQR (default: `true`).
    ///
    /// Calling this after `fit` clears the fitted state, so the scaler must be
    /// refit before `transform` or `inverse_transform`. A batched fit in
    /// progress keeps its batches, and the next `finalize_fit` uses the new
    /// setting.
    pub fn with_scaling(mut self, value: bool) -> Self {
        self.with_scaling = value;
        self.clear_fitted();
        self
    }

    /// The fitted median of each scaled column, in fit order.
    ///
    /// `None` before `fit` and when centering is off
    /// ([`with_centering`](Self::with_centering)).
    pub fn center(&self) -> Option<Vec<(&str, f64)>> {
        if !self.with_centering {
            return None;
        }
        let params = self.params.as_ref()?;
        Some(params.iter().map(|p| (p.name.as_str(), p.center)).collect())
    }

    /// The fitted interquartile range of each scaled column, in fit order.
    ///
    /// `None` before `fit` and when scaling is off
    /// ([`with_scaling`](Self::with_scaling)).
    pub fn scale(&self) -> Option<Vec<(&str, f64)>> {
        if !self.with_scaling {
            return None;
        }
        let params = self.params.as_ref()?;
        Some(params.iter().map(|p| (p.name.as_str(), p.scale)).collect())
    }

    /// Validate a column's median and quartiles (`None` when it has no
    /// non-null, finite value) and turn them into its fitted parameters.
    /// `fit` reads them with Polars kernels and `finalize_fit` from a
    /// t-digest, so both apply the same checks.
    fn param_from_quartiles(
        &self,
        name: &str,
        quartiles: Option<(f64, f64, f64)>,
    ) -> Result<RobustParam> {
        let Some((median, q1, q3)) = quartiles else {
            return Err(Error::Computation(format!(
                "RobustScaler: column '{}' has no non-null, finite values. \
                 Cannot scale an all-null or all-NaN column. Impute first or drop the column.",
                name
            )));
        };

        let iqr = q3 - q1;

        if self.with_centering {
            require_finite(median, "RobustScaler", &format!("column '{name}' median"))?;
        }
        if self.with_scaling {
            require_finite(iqr, "RobustScaler", &format!("column '{name}' IQR"))?;
        }

        // Exact, as for `MinMaxScaler`: only a column whose middle half is
        // one value has a zero IQR.
        if self.with_scaling && iqr == 0.0 {
            return Err(Error::Computation(format!(
                "RobustScaler: column '{}' has zero IQR (Q1=Q3={}). \
                 All values are the same. Remove the column or use a different scaler.",
                name, median
            )));
        }

        Ok(RobustParam {
            name: name.to_owned(),
            center: if self.with_centering { median } else { 0.0 },
            scale: if self.with_scaling { iqr } else { 1.0 },
        })
    }
}

impl Default for RobustScaler {
    fn default() -> Self {
        Self::new()
    }
}

/// Linear-interpolated percentile of a sorted slice.
///
/// `p` is a percentage in `[0, 100]` (e.g. `25.0` for the first quartile).
/// Interpolates between the two nearest elements when the percentile falls
/// between them, per the `numpy.percentile` default (linear) method.
/// Returns `0.0` for an empty slice; for a single element the element
/// itself. Shared by `RobustScaler` and the quantile-based transformers
/// (e.g. `Winsorizer`).
pub(crate) fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let idx = (p / 100.0) * (n - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

/// Linear-interpolated quantile of a sorted slice, where `q` is a fraction
/// in `[0, 1]` (e.g. `0.25` for the first quartile). Same interpolation as
/// [`percentile_sorted`], but takes the quantile directly so callers do not
/// round-trip through a percentage. An index that is an integer up to
/// rounding error (`0.29 * 100` is `28.999999999999996`) returns that data
/// point exactly instead of interpolating a hair away from it. The tolerance
/// is relative, so a tiny positive index still interpolates.
#[cfg(test)]
pub(crate) fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let idx = q * (n - 1) as f64;
    let nearest = idx.round();
    if (idx - nearest).abs() <= 8.0 * f64::EPSILON * idx {
        return sorted[nearest as usize];
    }
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// The median, first and third quartile of the finite values of `ca`, bit for
/// bit as Polars' `median` and linear `quantile` give them, or `None` when it
/// has no finite value. `keys` is scratch space.
fn median_and_quartiles(
    ca: &Float64Chunked,
    keys: &mut Vec<i64>,
) -> Result<Option<(f64, f64, f64)>> {
    copy_sort_keys(ca, f64::is_finite, keys);
    if keys.is_empty() {
        return Ok(None);
    }
    let last = (keys.len() - 1) as f64;
    let mut start = 0;
    let [q1, mut median, q3] = [0.25, 0.5, 0.75].map(|q| {
        let index = last * q;
        let rank = index as usize;
        let (lower, next) = select_with_next(&mut keys[start..], rank - start);
        start = rank;
        match next {
            // The interpolation Polars uses. Another form rounds differently.
            Some(upper) if index > rank as f64 && lower != upper => {
                (index - rank as f64) * (upper - lower) + lower
            }
            _ => lower,
        }
    });
    if !(median.is_finite() && q1.is_finite() && q3.is_finite()) {
        // `upper - lower` overflows when the bounds have opposite signs near
        // f64::MAX. The weighted form keeps the products in range.
        keys.sort_unstable();
        let sorted: Vec<f64> = keys.iter().map(|&key| from_sort_key(key)).collect();
        return Ok(Some((
            percentile_sorted(&sorted, 50.0),
            percentile_sorted(&sorted, 25.0),
            percentile_sorted(&sorted, 75.0),
        )));
    }
    // Polars orders both zeros as equal, so when a column holds both, the sign
    // of a zero median depends on its algorithm. The signs of the quartiles
    // never matter: only their difference is used.
    let other_zero = |&key: &i64| {
        let v = from_sort_key(key);
        v == 0.0 && v.is_sign_negative() != median.is_sign_negative()
    };
    if median == 0.0 && keys.iter().any(other_zero) {
        median = finite_f64_values(ca, "RobustScaler")?
            .median()
            .unwrap_or(median);
    }
    Ok(Some((median, q1, q3)))
}

impl Fit<DataFrame> for RobustScaler {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.reset_fit();

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "RobustScaler.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }
        let col_names = require_f64_columns(&x, "RobustScaler")?;
        let mut columns = Vec::with_capacity(col_names.len());
        for name in &col_names {
            columns.push(f64_column(&x, name, "RobustScaler", "fit")?);
        }
        let params = map_columns(&columns, |ca, keys| {
            self.param_from_quartiles(ca.name(), median_and_quartiles(ca, keys)?)
        })?;

        self.params = Some(params);
        self.fitted = true;
        Ok(())
    }
}

/// Batched fit: the median and the quartiles come from a
/// [t-digest](crate::streaming::online_stats::OnlineStatistics::new_with_quantiles)
/// per column, so they are approximate and the fitted center and scale
/// differ from `fit`. Quantile estimates are approximate: the error is
/// smallest near the tails, and typically within about one percent of the
/// rank in the middle of the distribution, so the median and each quartile
/// are the value at a rank within about 1% of the exact one. Every other
/// rule of `fit` is applied to the estimates, with these differences:
///
/// * The center and scale depend on the order of the batches.
/// * They differ from `fit` even for one batch: the digest places each value at the middle of
///   its rank interval where `fit` interpolates between order statistics, so on a column of up
///   to about fifty values a quartile or the median can be off by up to `0.5 / n` in rank for
///   `n` values (the quartiles of `1..=5` are `1.75` and `4.25`, where `fit` gives `2` and `4`).
///   From about a hundred values the digest compresses and the error is the one stated above.
/// * A column with just over half of its values tied has an exact IQR of
///   zero, which `fit` rejects, and can have a tiny non-zero estimated IQR
///   (`7e-5` on `5.0` tied in 50.5% of 20,000 values spread over `[0, 10]`),
///   which this accepts.
/// * Memory is bounded (about 100 centroids and a buffer of 500 values per
///   column), whatever the number of rows.
///
/// Available with the `quantiles` cargo feature.
///
/// ```rust
/// use featrs::prelude::*;
/// use polars::prelude::*;
///
/// let mut scaler = RobustScaler::new();
/// scaler.partial_fit(df!("x" => [1.0, 2.0, 3.0])?)?;
/// scaler.partial_fit(df!("x" => [4.0, 5.0])?)?;
/// scaler.finalize_fit()?;
/// // The median of 1..=5 is 3, and the digest puts its quartiles at 1.75 and
/// // 4.25, so the scale is 2.5 (`fit` would find 2.0).
/// let out = scaler.transform(df!("x" => [5.0])?)?;
/// assert_eq!(out.column("x")?.f64()?.get(0), Some(0.8));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg(feature = "quantiles")]
impl FitPartial<DataFrame> for RobustScaler {
    fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
        if x.height() == 0 {
            return Ok(());
        }
        self.partial
            .get_or_insert_with(PerColumnOnlineStatistics::new_with_quantiles)
            .add_batch(&x, "RobustScaler.partial_fit")?;
        self.clear_fitted();
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        self.clear_fitted();
        let stats = require_started(self.partial.as_ref(), "RobustScaler")?;
        let params = stats
            .iter()
            .map(|(name, col)| {
                let quartiles = col
                    .quantiles(&[0.5, 0.25, 0.75])
                    .map(|q| (q[0], q[1], q[2]));
                self.param_from_quartiles(name, quartiles)
            })
            .collect::<Result<Vec<_>>>()?;
        self.params = Some(params);
        self.fitted = true;
        Ok(())
    }

    fn reset_partial_fit(&mut self) {
        self.reset_fit();
    }
}

impl Transform<DataFrame> for RobustScaler {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let params = fitted_state(
            self.fitted,
            self.params.as_ref(),
            "RobustScaler",
            "transform",
        )?;
        let mut out = x;

        for p in params {
            let center = p.center;
            let scale = p.scale;
            replace_f64_column_finite(&mut out, &p.name, "RobustScaler", "transform", |v| {
                (v - center) / scale
            })?;
        }

        Ok(out)
    }
}

impl InverseTransform<DataFrame> for RobustScaler {
    type Output = DataFrame;

    /// Undo the robust scaling: `x * scale + center` per column.
    ///
    /// Centering and scaling are stored as `center = 0` / `scale = 1` when
    /// they were disabled at fit time, so the same formula inverts every
    /// builder configuration.
    fn inverse_transform(&self, x: DataFrame) -> Result<DataFrame> {
        let params = self.params.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "RobustScaler has not been fitted. \
                 Call .fit(dataframe) before .inverse_transform()."
                    .into(),
            )
        })?;
        let mut out = x;

        for p in params {
            let center = p.center;
            let scale = p.scale;
            replace_f64_column(
                &mut out,
                &p.name,
                "RobustScaler",
                "inverse_transform",
                |v| v * scale + center,
            )?;
        }

        Ok(out)
    }
}

impl HasInverse for RobustScaler {}

/// The `Float64` columns learned at fit, or any one `Float64` column before it.
fn fitted_schema<P>(params: Option<&[P]>, name: impl Fn(&P) -> &String) -> SchemaSpec {
    match params {
        Some(params) => {
            SchemaSpec::from_names(params.iter().map(|p| (name(p).clone(), DataType::Float64)))
        }
        None => SchemaSpec::f64_columns(1),
    }
}

/// The input names, once every column learned at fit is among them.
fn fitted_names<P>(
    fitted: bool,
    params: Option<&[P]>,
    name: impl Fn(&P) -> &String,
    who: &str,
    input_columns: &[String],
) -> Result<Vec<String>> {
    let names = identity_names(fitted, who, input_columns)?;
    let required: Vec<String> = params
        .unwrap_or_default()
        .iter()
        .map(|p| name(p).clone())
        .collect();
    ensure_required_present(input_columns, &required, who)?;
    Ok(names)
}

/// `StandardScaler` normalizes the `Float64` columns it learned at fit.
impl RequiresSchema for StandardScaler {
    fn required_schema(&self) -> SchemaSpec {
        fitted_schema(self.params.as_deref(), |p| &p.name)
    }
}

/// `MinMaxScaler` scales the `Float64` columns it learned at fit.
impl RequiresSchema for MinMaxScaler {
    fn required_schema(&self) -> SchemaSpec {
        fitted_schema(self.params.as_deref(), |p| &p.name)
    }
}

/// `RobustScaler` scales the `Float64` columns it learned at fit.
impl RequiresSchema for RobustScaler {
    fn required_schema(&self) -> SchemaSpec {
        fitted_schema(self.params.as_deref(), |p| &p.name)
    }
}

impl FeatureNamesOut for StandardScaler {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        fitted_names(
            self.fitted,
            self.params.as_deref(),
            |p| &p.name,
            "StandardScaler",
            input_columns,
        )
    }
}

impl FeatureNamesOut for MinMaxScaler {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        fitted_names(
            self.fitted,
            self.params.as_deref(),
            |p| &p.name,
            "MinMaxScaler",
            input_columns,
        )
    }
}

impl FeatureNamesOut for RobustScaler {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        fitted_names(
            self.fitted,
            self.params.as_deref(),
            |p| &p.name,
            "RobustScaler",
            input_columns,
        )
    }
}

#[cfg(test)]
mod tests {
    proptest::proptest! {
        #[test]
        fn prop_scaler_invariants(values in proptest::collection::vec(-100.0f64..100.0, 2..30), low in -100.0f64..100.0, width in 0.1f64..100.0) {
            let min = values.iter().copied().fold(f64::INFINITY, f64::min);
            let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            proptest::prop_assume!(max - min > 0.1);
            let high = low + width;
            let df = DataFrame::new(values.len(), vec![Column::from(Series::new("x".into(), values))]).unwrap();
            let mut standard = StandardScaler::new();
            standard.fit(df.clone()).unwrap();
            let out = standard.transform(df.clone()).unwrap();
            let vals: Vec<f64> = out.column("x").unwrap().f64().unwrap().iter().flatten().collect();
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let std = (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64).sqrt();
            proptest::prop_assert!(mean.abs() < 1e-9 && (std - 1.0).abs() < 1e-9);
            let mut scaler = MinMaxScaler::new().feature_range((low, high));
            scaler.fit(df.clone()).unwrap();
            let scaled = scaler.transform(df).unwrap();
            for v in scaled.column("x").unwrap().f64().unwrap().iter().flatten() {
                proptest::prop_assert!(v >= low - 1e-9 && v <= high + 1e-9);
            }
        }

        /// The robust statistics are the ones Polars selects one by one, bit
        /// for bit, or the weighted percentiles when those overflow. The few
        /// distinct values bring ties, mixed zeros and overflowing bounds.
        #[test]
        fn prop_median_and_quartiles_match_polars(
            picks in proptest::collection::vec((0usize..12, -1e3f64..1e3), 1..80),
            split in 0usize..80,
        ) {
            let special = [f64::NAN, f64::INFINITY, -0.0, 0.0, -0.0, 0.0, 1.0, f64::MAX, f64::MIN];
            let cells = picks.iter().map(|&(i, v)| match i {
                0 => None,
                i => Some(special.get(i - 1).copied().unwrap_or(v)),
            });
            let cells: Vec<Option<f64>> = cells.collect();
            let (head, tail) = cells.split_at(split.min(cells.len()));
            let mut ca: Float64Chunked = head.iter().copied().collect();
            ca.append(&tail.iter().copied().collect()).unwrap();

            let finite = finite_f64_values(&ca, "test").unwrap();
            let quantile = |q| finite.quantile(q, QuantileMethod::Linear).unwrap();
            let expected = finite.median().map(|median| {
                let all = (median, quantile(0.25).unwrap(), quantile(0.75).unwrap());
                if all.0.is_finite() && all.1.is_finite() && all.2.is_finite() {
                    return all;
                }
                let mut sorted: Vec<f64> = finite.iter().flatten().collect();
                sorted.sort_by(f64::total_cmp);
                let at = |p| percentile_sorted(&sorted, p);
                (at(50.0), at(25.0), at(75.0))
            });
            // The sign of a zero quartile is free: only the range is used.
            let bits = |s: Option<(f64, f64, f64)>| {
                s.map(|(median, q1, q3)| [median, q1 + 0.0, q3 + 0.0].map(f64::to_bits))
            };
            let found = median_and_quartiles(&ca, &mut Vec::new()).unwrap();
            proptest::prop_assert_eq!(bits(found), bits(expected));
        }
    }

    use super::*;
    use approx::assert_relative_eq;

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 3.0, 5.0]));
        let b = Column::from(Series::new("b".into(), &[2.0f64, 4.0, 6.0]));
        DataFrame::new(3, vec![a, b]).unwrap()
    }

    #[test]
    fn test_standard_scaler_fit_transform() {
        let mut scaler = StandardScaler::new();
        let df = make_test_df();

        scaler.fit(df.clone()).unwrap();
        let result = scaler.transform(df).unwrap();

        let scaled_a = result.column("a").unwrap().f64().unwrap();
        let vals: Vec<f64> = scaled_a.iter().flatten().collect();

        assert_relative_eq!(vals[0], -1.22474487, epsilon = 1e-6);
        assert_relative_eq!(vals[1], 0.0, epsilon = 1e-6);
        assert_relative_eq!(vals[2], 1.22474487, epsilon = 1e-6);
    }

    #[test]
    fn test_min_max_scaler() {
        let mut scaler = MinMaxScaler::new();
        let df = make_test_df();

        scaler.fit(df.clone()).unwrap();
        let result = scaler.transform(df).unwrap();

        let vals: Vec<f64> = result
            .column("a")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[0], 0.0, epsilon = 1e-6);
        assert_relative_eq!(vals[1], 0.5, epsilon = 1e-6);
        assert_relative_eq!(vals[2], 1.0, epsilon = 1e-6);
    }

    /// Regression for #12: an all-null column must error at `fit` time instead
    /// of silently fitting with NaN parameters and propagating NaN on transform.
    #[test]
    fn test_min_max_scaler_all_null_column_error() {
        let x = Column::from(Series::new("x".into(), &[None::<f64>, None, None]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = MinMaxScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-null column must error, not silently fit NaN params"
        );
    }

    /// Regression for #12: an all-NaN column (real `f64::NAN` values, not
    /// Polars nulls) must also error instead of silently propagating NaN.
    #[test]
    fn test_min_max_scaler_all_nan_column_error() {
        let x = Column::from(Series::new("x".into(), &[f64::NAN, f64::NAN, f64::NAN]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = MinMaxScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-NaN column must error, not silently fit NaN params"
        );
    }

    /// Nulls mixed with valid values must keep working: the null position is
    /// preserved through transform, and valid values scale to the range ends.
    #[test]
    fn test_min_max_scaler_partial_null_ok() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(5.0)]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = MinMaxScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        assert!(
            vals[1].is_none(),
            "null input must stay null through transform"
        );
        assert_relative_eq!(vals[0].unwrap(), 0.0, epsilon = 1e-6);
        assert_relative_eq!(vals[2].unwrap(), 1.0, epsilon = 1e-6);
    }

    /// `f64::NAN` mixed with valid values must keep working: NaN is ignored for
    /// fit statistics, and the NaN position maps to NaN on transform.
    #[test]
    fn test_min_max_scaler_partial_nan_ok() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, f64::NAN, 5.0]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = MinMaxScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        assert_relative_eq!(vals[0].unwrap(), 0.0, epsilon = 1e-6);
        assert!(
            vals[1].unwrap().is_nan(),
            "NaN input must map to NaN through transform"
        );
        assert_relative_eq!(vals[2].unwrap(), 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_robust_scaler() {
        let mut scaler = RobustScaler::new();
        let df = make_test_df();

        scaler.fit(df.clone()).unwrap();
        let result = scaler.transform(df).unwrap();

        let vals: Vec<f64> = result
            .column("a")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[0], -1.0, epsilon = 1e-6);
        assert_relative_eq!(vals[1], 0.0, epsilon = 1e-6);
        assert_relative_eq!(vals[2], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_standard_scaler_not_fitted() {
        let scaler = StandardScaler::new();
        let df = make_test_df();
        let result = scaler.transform(df);
        assert!(result.is_err());
    }

    /// Regression for #35: an all-null column must error at `fit` time instead
    /// of silently fitting with NaN parameters.
    #[test]
    fn test_standard_scaler_all_null_column_error() {
        let x = Column::from(Series::new("x".into(), &[None::<f64>, None, None]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = StandardScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-null column must error, not silently fit NaN params"
        );
    }

    /// Regression for #35: an all-NaN column must error at `fit` time.
    #[test]
    fn test_standard_scaler_all_nan_column_error() {
        let x = Column::from(Series::new("x".into(), &[f64::NAN, f64::NAN, f64::NAN]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = StandardScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-NaN column must error, not silently fit NaN params"
        );
    }

    /// Nulls mixed with valid values must keep working: the null position is
    /// preserved through transform, and valid values scale correctly.
    #[test]
    fn test_standard_scaler_partial_null_ok() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(5.0)]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = StandardScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        assert!(
            vals[1].is_none(),
            "null input must stay null through transform"
        );
        assert_relative_eq!(vals[0].unwrap(), -1.0, epsilon = 1e-6);
        assert_relative_eq!(vals[2].unwrap(), 1.0, epsilon = 1e-6);
    }

    /// `f64::NAN` mixed with valid values must keep working: NaN is ignored for
    /// fit statistics, and the NaN position maps to NaN on transform.
    #[test]
    fn test_standard_scaler_partial_nan_ok() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, f64::NAN, 5.0]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = StandardScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        assert_relative_eq!(vals[0].unwrap(), -1.0, epsilon = 1e-6);
        assert!(
            vals[1].unwrap().is_nan(),
            "NaN input must map to NaN through transform"
        );
        assert_relative_eq!(vals[2].unwrap(), 1.0, epsilon = 1e-6);
    }

    /// Fit statistics come from the finite values only. The transform still
    /// applies the fitted formula to every non-null input, so infinities stay
    /// infinite and NaN stays NaN.
    #[test]
    fn test_standard_scaler_ignores_non_finite_at_fit() {
        let x = Column::from(Series::new(
            "x".into(),
            &[1.0f64, f64::INFINITY, 3.0, f64::NAN, 5.0, f64::NEG_INFINITY],
        ));
        let df = DataFrame::new(6, vec![x]).unwrap();
        let mut scaler = StandardScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();

        let std = (8.0f64 / 3.0).sqrt();
        assert_relative_eq!(vals[0].unwrap(), -2.0 / std, epsilon = 1e-12);
        assert!(vals[1].unwrap().is_infinite());
        assert_relative_eq!(vals[2].unwrap(), 0.0, epsilon = 1e-12);
        assert!(vals[3].unwrap().is_nan());
        assert_relative_eq!(vals[4].unwrap(), 2.0 / std, epsilon = 1e-12);
        assert!(vals[5].unwrap().is_infinite());
    }

    /// Regression for #35: an all-null column must error at `fit` time.
    #[test]
    fn test_robust_scaler_all_null_column_error() {
        let x = Column::from(Series::new("x".into(), &[None::<f64>, None, None]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = RobustScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-null column must error, not silently fit NaN params"
        );
    }

    /// Regression for #35: an all-NaN column must error at `fit` time.
    #[test]
    fn test_robust_scaler_all_nan_column_error() {
        let x = Column::from(Series::new("x".into(), &[f64::NAN, f64::NAN, f64::NAN]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = RobustScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-NaN column must error, not silently fit NaN params"
        );
    }

    /// `f64::NAN` mixed with valid values must keep working: NaN is ignored for
    /// fit statistics, and the NaN position maps to NaN on transform.
    #[test]
    fn test_robust_scaler_partial_nan_ok() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, f64::NAN, 5.0]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = RobustScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        assert_relative_eq!(vals[0].unwrap(), -1.0, epsilon = 1e-6);
        assert!(
            vals[1].unwrap().is_nan(),
            "NaN input must map to NaN through transform"
        );
        assert_relative_eq!(vals[2].unwrap(), 1.0, epsilon = 1e-6);
    }

    /// Median and IQR come from the finite values only. With [1, 3, 5] the
    /// median is 3 and the IQR is 2, so the finite values scale to [-1, 0, 1].
    #[test]
    fn test_robust_scaler_ignores_non_finite_at_fit() {
        let x = Column::from(Series::new(
            "x".into(),
            &[1.0f64, f64::NAN, 3.0, f64::INFINITY, 5.0],
        ));
        let df = DataFrame::new(5, vec![x]).unwrap();
        let mut scaler = RobustScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();

        assert_relative_eq!(vals[0].unwrap(), -1.0, epsilon = 1e-12);
        assert!(vals[1].unwrap().is_nan());
        assert_relative_eq!(vals[2].unwrap(), 0.0, epsilon = 1e-12);
        assert!(vals[3].unwrap().is_infinite());
        assert_relative_eq!(vals[4].unwrap(), 1.0, epsilon = 1e-12);
    }

    /// Regression for #181: extreme magnitude values (~1e300) must error
    /// on fit due to variance overflow, instead of silently producing
    /// infinite std which maps all features to +/-0.0 during transform.
    #[test]
    fn test_standard_scaler_extreme_magnitude_overflow_error() {
        let x = Column::from(Series::new(
            "x".into(),
            &[1e300_f64, 2e300, 3e300, 4e300, 5e300],
        ));
        let df = DataFrame::new(5, vec![x]).unwrap();
        let mut scaler = StandardScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "StandardScaler on 1e300 magnitude data must error on variance overflow"
        );
    }

    /// When both with_mean and with_std are disabled, StandardScaler is an identity
    /// operation and must not fail on extreme magnitude data where mean would overflow.
    #[test]
    fn test_standard_scaler_disabled_mean_and_std_extreme_magnitude_ok() {
        let x = Column::from(Series::new(
            "x".into(),
            &[1e300_f64, 2e300, 3e300, 4e300, 5e300],
        ));
        let df = DataFrame::new(5, vec![x]).unwrap();
        let mut scaler = StandardScaler::new().with_mean(false).with_std(false);
        assert!(scaler.fit(df.clone()).is_ok());
        let res = scaler.transform(df).unwrap();
        let vals: Vec<f64> = res
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        assert_eq!(vals, vec![1e300, 2e300, 3e300, 4e300, 5e300]);
    }

    /// RobustScaler on extreme magnitude data (~1e300) operates via median and IQR
    /// without squaring, so it scales stably without overflowing.
    #[test]
    fn test_robust_scaler_extreme_magnitude_scales_ok() {
        let x = Column::from(Series::new(
            "x".into(),
            &[1e300_f64, 2e300, 3e300, 4e300, 5e300],
        ));
        let df = DataFrame::new(5, vec![x]).unwrap();
        let mut scaler = RobustScaler::new();
        assert!(scaler.fit(df.clone()).is_ok());
        let res = scaler.transform(df).unwrap();
        let vals: Vec<f64> = res
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        assert_relative_eq!(vals[0], -1.0, epsilon = 1e-6);
        assert_relative_eq!(vals[1], -0.5, epsilon = 1e-6);
        assert_relative_eq!(vals[2], 0.0, epsilon = 1e-6);
        assert_relative_eq!(vals[3], 0.5, epsilon = 1e-6);
        assert_relative_eq!(vals[4], 1.0, epsilon = 1e-6);
    }

    /// Regression: linear interpolation that computes `upper - lower` first
    /// overflows for opposite-sign extreme values. The scaler keeps the
    /// weighted interpolation, so [-1e308, 1e308] fits with a finite median
    /// and IQR.
    #[test]
    fn test_robust_scaler_opposite_extreme_values_fit() {
        let x = Column::from(Series::new("x".into(), &[-1.0e308_f64, 1.0e308]));
        let df = DataFrame::new(2, vec![x]).unwrap();
        let mut scaler = RobustScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        let vals = column_values(&out, "x");

        assert_relative_eq!(vals[0], -1.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 1.0, epsilon = 1e-12);
    }

    /// RobustScaler must reject columns where IQR computation overflows f64.
    #[test]
    fn test_robust_scaler_iqr_overflow_error() {
        let x = Column::from(Series::new(
            "x".into(),
            &[-1.5e308_f64, -1.5e308, 1.5e308, 1.5e308],
        ));
        let df = DataFrame::new(4, vec![x]).unwrap();
        let mut scaler = RobustScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "RobustScaler on overflowing IQR data must error"
        );
    }

    /// MinMaxScaler must reject a finite column whose span overflows f64,
    /// instead of fitting a zero scale that flattens the feature (#286).    /// Regression test for issue #200: a feature range whose minimum is not
    /// smaller than its maximum cannot be scaled to and is rejected at fit.
    #[test]
    fn test_minmax_scaler_rejects_invalid_feature_range() {
        let col = Column::from(Series::new("x".into(), &[1.0f64, 3.0, 5.0]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        for range in [(0.0, 0.0), (1.0, 0.0), (f64::NAN, 1.0)] {
            let mut scaler = MinMaxScaler::new().feature_range(range);
            let err = scaler.fit(df.clone()).unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput(_)),
                "feature_range {:?} must be InvalidInput, got {err}",
                range
            );
            assert!(
                err.to_string().contains("feature_range"),
                "error should name feature_range, got {err}"
            );
            assert!(
                !scaler.fitted,
                "a rejected range must leave the scaler unfitted"
            );
        }
    }

    /// Regression test for issue #200: `transform` and `inverse_transform`
    /// must use the feature range of the fit, not one set afterwards.
    #[test]
    fn test_minmax_scaler_keeps_the_fitted_feature_range() {
        let col = Column::from(Series::new("x".into(), &[1.0f64, 3.0, 5.0]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut scaler = MinMaxScaler::new();
        scaler.fit(df.clone()).unwrap();
        let scaler = scaler.feature_range((-1.0, 1.0));

        let scaled = scaler.transform(df).unwrap();
        let vals: Vec<f64> = scaled["x"].f64().unwrap().iter().flatten().collect();
        for (got, want) in vals.iter().zip([0.0, 0.5, 1.0]) {
            assert_relative_eq!(*got, want, epsilon = 1e-9);
        }

        let restored = scaler.inverse_transform(scaled).unwrap();
        let vals: Vec<f64> = restored["x"].f64().unwrap().iter().flatten().collect();
        for (got, want) in vals.iter().zip([1.0, 3.0, 5.0]) {
            assert_relative_eq!(*got, want, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_minmax_scaler_span_overflow_error() {
        let x = Column::from(Series::new("x".into(), &[-1.5e308_f64, 0.0, 1.5e308]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut scaler = MinMaxScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            matches!(fit_result, Err(Error::InvalidInput(_))),
            "MinMaxScaler on a finite column whose span overflows must error"
        );
        assert!(
            !scaler.fitted,
            "a failed fit must leave the scaler unfitted"
        );
    }

    /// Regression for #499: a finite feature range whose width overflows f64
    /// used to store an infinite scale, mapping the column minimum to NaN and
    /// the remaining values to infinity. Such a range is now rejected at fit,
    /// while a wide but representable range maps the endpoints and midpoint to
    /// finite values.
    #[test]
    fn test_minmax_scaler_feature_range_overflow() {
        let x = Column::from(Series::new("x".into(), &[-1.0f64, 0.0, 1.0]));
        let df = DataFrame::new(3, vec![x]).unwrap();

        let bound = 1e307f64;
        let mut scaler = MinMaxScaler::new().feature_range((-bound, bound));
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df.clone()).unwrap();
        let vals = column_values(&out, "x");
        assert_eq!(vals.len(), 3);
        for (got, want) in vals.iter().zip([-bound, 0.0, bound]) {
            assert!(
                got.is_finite(),
                "feature_range (-{bound}, {bound}) produced non-finite {got}"
            );
            assert_relative_eq!(*got, want, max_relative = 1e-12);
        }

        for range in [
            (-1e308, 1e308),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
        ] {
            let mut scaler = MinMaxScaler::new().feature_range(range);
            let err = scaler.fit(df.clone()).unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput(_)),
                "feature_range {range:?} must be InvalidInput, got {err}"
            );
            assert!(
                err.to_string().contains("feature_range"),
                "error should name feature_range, got {err}"
            );
            assert!(
                !scaler.fitted,
                "a rejected range must leave the scaler unfitted"
            );
        }
    }

    /// Fit `MinMaxScaler::new().feature_range(range)` on `values` both eagerly
    /// and in two batches, check the batched parameters match bit for bit,
    /// and return the eager scaler.
    fn fit_min_max_both_ways(values: &[f64], range: (f64, f64)) -> MinMaxScaler {
        let mut eager = MinMaxScaler::new().feature_range(range);
        eager.fit(one_col(values)).unwrap();
        let mut batched = MinMaxScaler::new().feature_range(range);
        let (head, tail) = values.split_at(values.len() / 2);
        batched.partial_fit(one_col(head)).unwrap();
        batched.partial_fit(one_col(tail)).unwrap();
        batched.finalize_fit().unwrap();
        let df = one_col(values);
        assert_eq!(
            bits(&batched.transform(df.clone()).unwrap()),
            bits(&eager.transform(df).unwrap()),
            "batched fit must match eager fit bit for bit"
        );
        eager
    }

    fn bits(df: &DataFrame) -> Vec<u64> {
        column_values(df, "x").iter().map(|v| v.to_bits()).collect()
    }

    /// `transform` on `values`, checked against `transform_lazy` bit for bit.
    fn min_max_forward(scaler: &MinMaxScaler, values: &[f64]) -> Vec<f64> {
        let out = scaler.transform(one_col(values)).unwrap();
        #[cfg(feature = "lazy")]
        {
            let lazy = scaler
                .transform_lazy(one_col(values).lazy())
                .unwrap()
                .collect()
                .unwrap();
            assert_eq!(bits(&lazy), bits(&out), "lazy must match eager");
        }
        column_values(&out, "x")
    }

    fn min_max_inverse(scaler: &MinMaxScaler, values: &[f64]) -> Vec<f64> {
        column_values(&scaler.inverse_transform(one_col(values)).unwrap(), "x")
    }

    /// Regression for #563: `f64::MAX / 3.0` is a finite scale, but
    /// `3.0 * (f64::MAX / 3.0)` rounded past `f64::MAX`, so `transform`
    /// refused the scaler's own training maximum.
    #[test]
    fn test_minmax_scaler_range_up_to_f64_max() {
        let scaler = fit_min_max_both_ways(&[0.0, 3.0], (0.0, f64::MAX));
        assert_eq!(min_max_forward(&scaler, &[0.0, 3.0]), [0.0, f64::MAX]);
        let mid = min_max_forward(&scaler, &[1.0, 2.0]);
        assert!(mid.iter().all(|v| v.is_finite()), "{mid:?}");
        assert_relative_eq!(mid[0], f64::MAX / 3.0, max_relative = 1e-15);
        assert_relative_eq!(mid[1], f64::MAX / 3.0 * 2.0, max_relative = 1e-15);
        assert_eq!(min_max_inverse(&scaler, &[0.0, f64::MAX]), [0.0, 3.0]);
        let back = min_max_inverse(&scaler, &mid);
        assert_relative_eq!(back[0], 1.0, max_relative = 1e-15);
        assert_relative_eq!(back[1], 2.0, max_relative = 1e-15);
    }

    /// Regression for #563: `f64::from_bits(1) / 2.0` underflows to a zero
    /// scale, which mapped both training values to `0.0` and made
    /// `inverse_transform` divide by zero.
    #[test]
    fn test_minmax_scaler_subnormal_range_width() {
        let tiny = f64::from_bits(1);
        let scaler = fit_min_max_both_ways(&[0.0, 2.0], (0.0, tiny));
        assert_eq!(min_max_forward(&scaler, &[0.0, 2.0]), [0.0, tiny]);
        assert_eq!(min_max_inverse(&scaler, &[0.0, tiny]), [0.0, 2.0]);
    }

    /// A tiny span with a wide range used to be rejected at fit because
    /// `1e308 / 1e-15` overflows (#523). With the span and width applied in
    /// turn (#563), the training data maps onto the range and back exactly;
    /// unseen data that really scales past `f64::MAX` is still refused by
    /// `transform` (#557).
    #[test]
    fn test_minmax_scaler_tiny_span_wide_range() {
        let scaler = fit_min_max_both_ways(&[0.0, 1e-15], (0.0, 1e308));
        assert_eq!(min_max_forward(&scaler, &[0.0, 1e-15]), [0.0, 1e308]);
        assert_eq!(min_max_inverse(&scaler, &[0.0, 1e308]), [0.0, 1e-15]);
        let mid = min_max_forward(&scaler, &[5e-16])[0];
        assert_relative_eq!(mid, 5e307, max_relative = 1e-15);
        for unseen in [1.0, -1.0] {
            assert_overflow_error(scaler.transform(one_col(&[unseen])), "MinMaxScaler");
        }
    }

    /// `r_max - r_min` can round up: for `[1.5 * 2^971, f64::MAX]` the width
    /// is `f64::MAX - 2^971`, so the naive `r_min + 1.0 * width` is `+inf`.
    /// The endpoints still map exactly and the interior stays in range, for
    /// the mirrored negative range too.
    #[test]
    fn test_minmax_scaler_range_width_that_rounds_up() {
        let ulp = 2.0f64.powi(971);
        let (lo, hi) = (1.5 * ulp, f64::MAX);
        assert_eq!(lo + (hi - lo), f64::INFINITY, "the naive form overflows");
        assert_eq!(-hi - (-lo - -hi), f64::NEG_INFINITY);
        for (lo, hi) in [(lo, hi), (-hi, -lo)] {
            assert!(matches!(Lerp::new(lo, hi, hi - lo), Lerp::Pinned { .. }));
        }
        let values = [0.0, 1.0, 2.0, 3.0];
        for range in [(lo, hi), (-hi, -lo)] {
            let scaler = fit_min_max_both_ways(&values, range);
            let out = min_max_forward(&scaler, &values);
            assert_eq!((out[0], out[3]), range, "{range:?}");
            assert!(
                out.windows(2).all(|w| w[0] <= w[1]),
                "{range:?}: not monotonic: {out:?}"
            );
            assert!(out.iter().all(|v| (range.0..=range.1).contains(v)));
            let back = min_max_inverse(&scaler, &out);
            assert_eq!((back[0], back[3]), (0.0, 3.0), "{range:?}");
            for (got, want) in back.iter().zip(values) {
                assert_relative_eq!(*got, want, max_relative = 1e-15);
            }
        }
    }

    /// A range across zero extrapolates as `t * r_max + (1 - t) * r_min`,
    /// whose terms share the result's sign, so a value just past the training
    /// range does not overflow in an intermediate product: `1.2 * 1.6e308`
    /// would, although the result is `1.12e308`.
    #[test]
    fn test_minmax_scaler_wide_range_across_zero_extrapolates() {
        let scaler = fit_min_max_both_ways(&[0.0, 1.0], (-8e307, 8e307));
        let out = min_max_forward(&scaler, &[-0.2, 1.2]);
        assert_relative_eq!(out[0], -1.12e308, max_relative = 1e-15);
        assert_relative_eq!(out[1], 1.12e308, max_relative = 1e-15);
    }

    /// Non-finite input passes through `transform` with its sign whichever
    /// side of zero the range is on, in every [`Lerp`] form; finite input
    /// maps as before, with the training extrema on the endpoints exactly.
    #[test]
    fn test_minmax_scaler_non_finite_input_passes_through() {
        let ranges = [
            (0.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 0.0),
            // `0.2 + (0.9 - 0.2)` is `0.8999999999999999`.
            (0.2, 0.9),
            (-0.9, -0.2),
        ];
        let forms = ranges.map(|(lo, hi)| match Lerp::new(lo, hi, hi - lo) {
            Lerp::Across { .. } => "across",
            Lerp::FromLo { .. } => "from_lo",
            Lerp::FromHi { .. } => "from_hi",
            Lerp::Pinned { .. } => "pinned",
        });
        assert_eq!(forms, ["from_lo", "across", "from_hi", "pinned", "pinned"]);
        for range in ranges {
            let scaler = fit_min_max_both_ways(&[1.0, 3.0, 5.0], range);
            let out = min_max_forward(&scaler, &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
            assert_eq!(out[0], f64::INFINITY, "{range:?}");
            assert_eq!(out[1], f64::NEG_INFINITY, "{range:?}");
            assert!(out[2].is_nan(), "{range:?}");
            let out = min_max_forward(&scaler, &[1.0, 2.0, 5.0, 7.0]);
            let (lo, hi) = range;
            assert_eq!((out[0], out[2]), (lo, hi), "{range:?}");
            assert_relative_eq!(out[1], lo + 0.25 * (hi - lo), epsilon = 1e-15);
            assert_relative_eq!(out[3], lo + 1.5 * (hi - lo), epsilon = 1e-15);
        }
    }

    proptest::proptest! {
        /// Any finite column and any valid range, at any magnitude: the
        /// training data always transforms (never an overflow error), lands
        /// in the range with its extrema on the endpoints exactly, keeps its
        /// order, and inverts back inside the training range with the
        /// endpoints exact (#563).
        #[test]
        fn prop_minmax_training_data_maps_onto_any_range(
            values in proptest::collection::vec(extreme_f64(), 2..12),
            a in extreme_f64(),
            b in extreme_f64(),
        ) {
            // Halve an interval whose width overflows, rather than reject it,
            // so the extremes are kept (halving is exact but for subnormals).
            let halve = |v: f64| v / 2.0;
            let (mut lo, mut hi) = (a.min(b), a.max(b));
            if !(hi - lo).is_finite() {
                (lo, hi) = (halve(lo), halve(hi));
            }
            proptest::prop_assume!(lo < hi);
            let mut values = values;
            let extent = |v: &[f64]| {
                let min = v.iter().copied().fold(f64::INFINITY, f64::min);
                (min, v.iter().copied().fold(f64::NEG_INFINITY, f64::max))
            };
            if !(extent(&values).1 - extent(&values).0).is_finite() {
                values.iter_mut().for_each(|v| *v = halve(*v));
            }
            let (min, max) = extent(&values);
            proptest::prop_assume!(min < max);

            let scaler = fit_min_max_both_ways(&values, (lo, hi));
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            let out = min_max_forward(&scaler, &sorted);
            proptest::prop_assert_eq!((out[0], out[out.len() - 1]), (lo, hi));
            proptest::prop_assert!(out.iter().all(|v| (lo..=hi).contains(v)), "{:?}", out);
            proptest::prop_assert!(out.windows(2).all(|w| w[0] <= w[1]), "{:?}", out);

            let back = min_max_inverse(&scaler, &out);
            proptest::prop_assert_eq!((back[0], back[back.len() - 1]), (min, max));
            proptest::prop_assert!(back.iter().all(|v| (min..=max).contains(v)), "{:?}", back);
        }
    }

    /// Finite f64 values from every magnitude, including subnormals and the
    /// extremes next to `f64::MAX`.
    fn extreme_f64() -> impl proptest::strategy::Strategy<Value = f64> {
        use proptest::prelude::*;
        // The fixed values are rarer, so two draws are seldom equal.
        prop_oneof![
            8 => proptest::num::f64::NORMAL | proptest::num::f64::SUBNORMAL | proptest::num::f64::ZERO,
            8 => -10.0f64..10.0,
            1 => Just(f64::MAX),
            1 => Just(-f64::MAX),
            1 => Just(1.5 * 2.0f64.powi(971)),
            1 => Just(f64::from_bits(1)),
        ]
    }

    #[test]
    fn test_scalers_require_float64_columns() {
        use crate::traits::schema::validate_schema;

        let strings = Column::from(Series::new("s".into(), &["a", "b"]));
        let no_f64 = DataFrame::new(2, vec![strings]).unwrap();

        // Before fit each scaler only knows the dtype it needs.
        let specs = [
            StandardScaler::new().required_schema(),
            MinMaxScaler::new().required_schema(),
            RobustScaler::new().required_schema(),
        ];
        for spec in &specs {
            assert_eq!(*spec, SchemaSpec::f64_columns(1));
            assert!(validate_schema(spec, &no_f64).is_err());
            assert!(validate_schema(spec, &make_test_df()).is_ok());
        }

        // After fit the spec names the columns the scaler learned, so a frame
        // that swaps in a different Float64 column no longer passes.
        let mut scaler = StandardScaler::new();
        scaler.fit(make_test_df()).unwrap();
        let fitted = scaler.required_schema();
        assert_eq!(
            fitted,
            SchemaSpec::exact(&[("a", DataType::Float64), ("b", DataType::Float64)])
        );
        let other = Column::from(Series::new("c".into(), &[1.0f64, 2.0, 3.0]));
        let wrong_name = DataFrame::new(3, vec![other]).unwrap();
        let msg = validate_schema(&fitted, &wrong_name)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("Missing column 'a'"), "message: {msg}");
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

    fn assert_roundtrip(inverse: &DataFrame, original: &DataFrame) {
        for name in original.get_column_names() {
            let want = column_values(original, name);
            let got = column_values(inverse, name);
            assert_eq!(want.len(), got.len());
            for (w, g) in want.iter().zip(&got) {
                assert_relative_eq!(*w, *g, epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn test_standard_scaler_inverse_roundtrip() {
        let df = make_test_df();
        let mut scaler = StandardScaler::new();
        scaler.fit(df.clone()).unwrap();

        let scaled = scaler.transform(df.clone()).unwrap();
        let restored = scaler.inverse_transform(scaled).unwrap();

        assert_roundtrip(&restored, &df);
    }

    #[test]
    fn test_standard_scaler_inverse_without_mean_or_std() {
        let df = make_test_df();

        for scaler in [
            StandardScaler::new().with_mean(false),
            StandardScaler::new().with_std(false),
            StandardScaler::new().with_mean(false).with_std(false),
        ] {
            let mut scaler = scaler;
            scaler.fit(df.clone()).unwrap();
            let scaled = scaler.transform(df.clone()).unwrap();
            let restored = scaler.inverse_transform(scaled).unwrap();
            assert_roundtrip(&restored, &df);
        }
    }

    #[test]
    fn test_min_max_scaler_inverse_roundtrip() {
        let df = make_test_df();

        for scaler in [
            MinMaxScaler::new(),
            MinMaxScaler::new().feature_range((-1.0, 1.0)),
        ] {
            let mut scaler = scaler;
            scaler.fit(df.clone()).unwrap();
            let scaled = scaler.transform(df.clone()).unwrap();
            let restored = scaler.inverse_transform(scaled).unwrap();
            assert_roundtrip(&restored, &df);
        }
    }

    #[test]
    fn test_min_max_scaler_inverse_extrapolates_out_of_range() {
        let col = Column::from(Series::new("a".into(), &[1.0f64, 3.0, 5.0]));
        let df = DataFrame::new(3, vec![col]).unwrap();
        let mut scaler = MinMaxScaler::new();
        scaler.fit(df).unwrap();

        // 2.0 is outside the fitted output range [0, 1]; the inverse
        // extrapolates past the training maximum instead of clipping.
        let out = Column::from(Series::new("a".into(), &[2.0f64]));
        let extreme = DataFrame::new(1, vec![out]).unwrap();
        let restored = scaler.inverse_transform(extreme).unwrap();

        assert_relative_eq!(column_values(&restored, "a")[0], 9.0, epsilon = 1e-9);
    }

    #[test]
    fn test_robust_scaler_inverse_roundtrip() {
        let df = make_test_df();

        for scaler in [
            RobustScaler::new(),
            RobustScaler::new().with_centering(false),
            RobustScaler::new().with_scaling(false),
            RobustScaler::new()
                .with_centering(false)
                .with_scaling(false),
        ] {
            let mut scaler = scaler;
            scaler.fit(df.clone()).unwrap();
            let scaled = scaler.transform(df.clone()).unwrap();
            let restored = scaler.inverse_transform(scaled).unwrap();
            assert_roundtrip(&restored, &df);
        }
    }

    #[test]
    fn test_scaler_inverse_before_fit_is_not_fitted() {
        let df = make_test_df();

        let errors = [
            StandardScaler::new()
                .inverse_transform(df.clone())
                .unwrap_err(),
            MinMaxScaler::new()
                .inverse_transform(df.clone())
                .unwrap_err(),
            RobustScaler::new().inverse_transform(df).unwrap_err(),
        ];

        for err in errors {
            assert!(matches!(err, Error::NotFitted(_)), "error: {err}");
        }
    }

    /// Regression for #311: a builder call after `fit` changes the config, so
    /// the old fitted parameters must not be reused.
    #[test]
    fn test_standard_scaler_builders_after_fit_clear_fitted_state() {
        let df = make_test_df();
        type Builder = fn(StandardScaler) -> StandardScaler;
        let builders: [Builder; 4] = [
            |s| s.with_mean(false),
            |s| s.with_mean(true),
            |s| s.with_std(false),
            |s| s.with_std(true),
        ];
        for builder in builders {
            let mut scaler = StandardScaler::new();
            scaler.fit(df.clone()).unwrap();
            let mut scaler = builder(scaler);
            let err = scaler.transform(df.clone()).unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");
            let err = scaler.inverse_transform(df.clone()).unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");
            let err = scaler
                .feature_names_out(&["a".to_string(), "b".to_string()])
                .unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");

            scaler.fit(df.clone()).unwrap();
            let mut fresh = builder(StandardScaler::new());
            fresh.fit(df.clone()).unwrap();
            assert!(
                scaler
                    .transform(df.clone())
                    .unwrap()
                    .equals(&fresh.transform(df.clone()).unwrap())
            );
        }
    }

    /// Regression for #311: `with_mean(false)` after a centered fit used to
    /// keep subtracting the old mean.
    #[test]
    fn test_standard_scaler_refit_after_with_mean_false_does_not_center() {
        let df = make_test_df();
        let mut scaler = StandardScaler::new();
        scaler.fit(df.clone()).unwrap();
        let mut scaler = scaler.with_mean(false);
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();
        let vals: Vec<f64> = out
            .column("a")
            .unwrap()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        assert!(vals.iter().all(|v| *v > 0.0), "{vals:?}");
    }

    #[cfg(feature = "lazy")]
    #[test]
    fn test_standard_scaler_builder_after_fit_clears_lazy_fit() {
        let df = make_test_df();
        let mut scaler = StandardScaler::new();
        scaler.fit_lazy(df.clone().lazy()).unwrap();
        let scaler = scaler.with_std(false);
        let Err(err) = scaler.transform_lazy(df.lazy()) else {
            panic!("transform_lazy must fail after a builder call");
        };
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
    }

    /// Regression for #311.
    #[test]
    fn test_robust_scaler_builders_after_fit_clear_fitted_state() {
        let df = make_test_df();
        type Builder = fn(RobustScaler) -> RobustScaler;
        let builders: [Builder; 4] = [
            |s| s.with_centering(false),
            |s| s.with_centering(true),
            |s| s.with_scaling(false),
            |s| s.with_scaling(true),
        ];
        for builder in builders {
            let mut scaler = RobustScaler::new();
            scaler.fit(df.clone()).unwrap();
            let mut scaler = builder(scaler);
            let err = scaler.transform(df.clone()).unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");
            let err = scaler.inverse_transform(df.clone()).unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");
            let err = scaler
                .feature_names_out(&["a".to_string(), "b".to_string()])
                .unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");

            scaler.fit(df.clone()).unwrap();
            let mut fresh = builder(RobustScaler::new());
            fresh.fit(df.clone()).unwrap();
            assert!(
                scaler
                    .transform(df.clone())
                    .unwrap()
                    .equals(&fresh.transform(df.clone()).unwrap())
            );
        }
    }

    /// Regression for #311: repeated builder calls after `fit` keep the scaler
    /// unfitted, and a refit that fails leaves it unfitted too.
    #[test]
    fn test_scaler_builders_after_fit_stay_unfitted_until_refit_succeeds() {
        let df = make_test_df();
        let constant = Column::from(Series::new("a".into(), &[2.0f64, 2.0, 2.0]));
        let constant = DataFrame::new(3, vec![constant]).unwrap();

        let mut scaler = StandardScaler::new();
        scaler.fit(df.clone()).unwrap();
        // Back to the original settings: the fit is still dropped.
        let mut scaler = scaler
            .with_mean(false)
            .with_std(false)
            .with_std(true)
            .with_mean(true);
        let err = scaler.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        assert!(scaler.fit(constant.clone()).is_err());
        let err = scaler.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        let err = scaler.inverse_transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");

        let mut scaler = RobustScaler::new();
        scaler.fit(df.clone()).unwrap();
        let mut scaler = scaler
            .with_centering(false)
            .with_scaling(false)
            .with_scaling(true)
            .with_centering(true);
        let err = scaler.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        assert!(scaler.fit(constant).is_err());
        let err = scaler.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        let err = scaler.inverse_transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
    }

    /// Builder calls before `fit` still configure the scaler as before.
    #[test]
    fn test_builders_before_fit_still_apply() {
        let df = make_test_df();
        let mut scaler = StandardScaler::new().with_mean(false).with_std(false);
        scaler.fit(df.clone()).unwrap();
        assert!(scaler.transform(df.clone()).unwrap().equals(&df));
        let mut scaler = RobustScaler::new()
            .with_centering(false)
            .with_scaling(false);
        scaler.fit(df.clone()).unwrap();
        assert!(scaler.transform(df.clone()).unwrap().equals(&df));
    }

    fn one_col(vals: &[f64]) -> DataFrame {
        DataFrame::new(
            vals.len(),
            vec![Column::from(Series::new("x".into(), vals))],
        )
        .unwrap()
    }

    fn assert_overflow_error(result: Result<DataFrame>, who: &str) {
        match result {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains(who), "message names the scaler: {msg}");
                assert!(msg.contains("'x'"), "message names the column: {msg}");
            }
            other => {
                panic!("{who}: expected InvalidInput for finite input overflowing, got {other:?}")
            }
        }
    }

    /// Regression for #557: `RobustScaler` on its own training data. The
    /// median and IQR ignore the outlier, so `1e305 / 2e-15` passes f64::MAX.
    #[test]
    fn test_robust_fit_transform_overflow_is_rejected() {
        let df = one_col(&[0.0, 1e-15, 2e-15, 3e-15, 4e-15, 1e305]);
        assert_overflow_error(
            crate::traits::FitTransform::fit_transform(&mut RobustScaler::new(), df),
            "RobustScaler",
        );
    }

    /// Regression for #557: `StandardScaler`, `MinMaxScaler` and
    /// `MaxAbsScaler` on unseen data far outside a tiny fitted scale.
    #[test]
    fn test_transform_overflow_on_unseen_data_is_rejected() {
        let big = one_col(&[1e305]);

        let mut standard = StandardScaler::new();
        standard.fit(one_col(&[0.0, 1e-15, 2e-15])).unwrap();
        assert_overflow_error(standard.transform(big.clone()), "StandardScaler");

        let mut min_max = MinMaxScaler::new();
        min_max.fit(one_col(&[0.0, 1e-15])).unwrap();
        assert_overflow_error(min_max.transform(big.clone()), "MinMaxScaler");

        let mut max_abs = crate::preprocessing::max_abs_scaler::MaxAbsScaler::new();
        max_abs.fit(one_col(&[1e-15])).unwrap();
        assert_overflow_error(max_abs.transform(big), "MaxAbsScaler");

        // The negative direction overflows to -inf and is refused the same way.
        assert_overflow_error(standard.transform(one_col(&[-1e305])), "StandardScaler");
    }

    /// `MinMaxScaler` can overflow in `v - min` alone, before the scale is
    /// applied, when the input sits at the far end of the f64 range.
    #[test]
    fn test_min_max_subtraction_overflow_is_rejected() {
        let mut min_max = MinMaxScaler::new();
        min_max.fit(one_col(&[-1e308, -9e307])).unwrap();
        assert_overflow_error(min_max.transform(one_col(&[1e308])), "MinMaxScaler");
    }

    /// Null slots hold arbitrary values in the buffer: an overflow is found
    /// with a null in the column, and a null never reports one by itself.
    #[test]
    fn test_overflow_check_with_nulls() {
        let mut robust = RobustScaler::new();
        robust
            .fit(one_col(&[0.0, 1e-15, 2e-15, 3e-15, 4e-15]))
            .unwrap();
        let with_null = |vals: &[Option<f64>]| {
            DataFrame::new(
                vals.len(),
                vec![Column::from(Series::new("x".into(), vals))],
            )
            .unwrap()
        };
        assert_overflow_error(
            robust.transform(with_null(&[None, Some(1e305), None])),
            "RobustScaler",
        );
        // A null whose buffer slot holds a value that would overflow.
        let masked: Float64Chunked = ChunkedArray::from_vec_validity(
            "x".into(),
            vec![1e305, 1e-15, 1e305],
            with_null(&[None, Some(0.0), None])
                .column("x")
                .unwrap()
                .f64()
                .unwrap()
                .downcast_iter()
                .next()
                .unwrap()
                .validity()
                .cloned(),
        );
        let out = robust
            .transform(DataFrame::new(3, vec![masked.into_series().into()]).unwrap())
            .unwrap();
        let vals: Vec<Option<f64>> = out.column("x").unwrap().f64().unwrap().iter().collect();
        assert_eq!(vals[0], None);
        assert!(vals[1].is_some_and(f64::is_finite));
        assert_eq!(vals[2], None);
    }

    /// Large but representable results, and non-finite input, are unchanged:
    /// only finite input that becomes non-finite is refused.
    #[test]
    fn test_transform_keeps_large_finite_results_and_non_finite_input() {
        let mut robust = RobustScaler::new();
        robust
            .fit(one_col(&[0.0, 1e-15, 2e-15, 3e-15, 4e-15]))
            .unwrap();
        let out = robust
            .transform(one_col(&[
                1e290,
                f64::INFINITY,
                f64::NAN,
                f64::NEG_INFINITY,
            ]))
            .unwrap();
        let vals: Vec<f64> = out
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        assert!(vals[0].is_finite() && vals[0] > 1e300, "got {}", vals[0]);
        assert_eq!(vals[1], f64::INFINITY);
        assert!(vals[2].is_nan());
        assert_eq!(vals[3], f64::NEG_INFINITY);
    }

    /// Genuine spread far below `f64::EPSILON` (#558).
    const SMALL_MAGNITUDE: [f64; 4] = [1e-17, 2e-17, 3e-17, 4e-17];

    fn single(values: &[f64]) -> DataFrame {
        df!("x" => values).unwrap()
    }

    #[test]
    fn test_small_magnitude_column_is_scaled_not_rejected() {
        let df = single(&SMALL_MAGNITUDE);

        let mut standard = StandardScaler::new();
        standard.fit(df.clone()).unwrap();
        let got = column_values(&standard.transform(df.clone()).unwrap(), "x");
        let z = 1.0 / 1.25f64.sqrt();
        for (g, w) in got.iter().zip([-1.5 * z, -0.5 * z, 0.5 * z, 1.5 * z]) {
            assert_relative_eq!(*g, w, epsilon = 1e-9);
        }

        let mut min_max = MinMaxScaler::new();
        min_max.fit(df.clone()).unwrap();
        let got = column_values(&min_max.transform(df.clone()).unwrap(), "x");
        for (g, w) in got.iter().zip([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]) {
            assert_relative_eq!(*g, w, epsilon = 1e-9);
        }

        let mut robust = RobustScaler::new();
        robust.fit(df.clone()).unwrap();
        let got = column_values(&robust.transform(df).unwrap(), "x");
        // Median 2.5e-17, IQR 1.5e-17 (numpy's linear percentile).
        for (g, w) in got.iter().zip([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0]) {
            assert_relative_eq!(*g, w, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_small_magnitude_column_batched_fit() {
        let mut standard = StandardScaler::new();
        standard.partial_fit(single(&SMALL_MAGNITUDE[..2])).unwrap();
        standard.partial_fit(single(&SMALL_MAGNITUDE[2..])).unwrap();
        standard.finalize_fit().unwrap();

        let mut min_max = MinMaxScaler::new();
        min_max.partial_fit(single(&SMALL_MAGNITUDE[..2])).unwrap();
        min_max.partial_fit(single(&SMALL_MAGNITUDE[2..])).unwrap();
        min_max.finalize_fit().unwrap();

        #[cfg(feature = "quantiles")]
        {
            let mut robust = RobustScaler::new();
            robust.partial_fit(single(&SMALL_MAGNITUDE[..2])).unwrap();
            robust.partial_fit(single(&SMALL_MAGNITUDE[2..])).unwrap();
            robust.finalize_fit().unwrap();
        }
    }

    #[test]
    fn test_constant_columns_still_rejected_at_any_magnitude() {
        // `0.1` and `1e9 + 0.1` leave rounding in a computed mean or an
        // interpolated quartile; constancy must not depend on it.
        for value in [0.0, -0.0, 1e-300, 0.1, 7.0, 1e9 + 0.1, 1e150] {
            let df = single(&[value; 7]);
            for result in [
                StandardScaler::new().fit(df.clone()),
                MinMaxScaler::new().fit(df.clone()),
                RobustScaler::new().fit(df.clone()),
            ] {
                assert!(
                    matches!(result, Err(Error::Computation(_))),
                    "{value}: {result:?}"
                );
            }
            let mut batched = StandardScaler::new();
            batched.partial_fit(df.clone()).unwrap();
            batched.partial_fit(df).unwrap();
            assert!(
                matches!(batched.finalize_fit(), Err(Error::Computation(_))),
                "{value}"
            );
        }
    }

    #[test]
    fn test_robust_zero_iqr_with_outliers_still_rejected() {
        // The middle half is one value, so the IQR is zero despite the
        // outliers.
        let df = single(&[-5.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 9.0]);
        let result = RobustScaler::new().fit(df);
        assert!(matches!(result, Err(Error::Computation(_))), "{result:?}");
    }

    #[test]
    fn test_large_magnitude_adjacent_values_keep_their_spread() {
        // One representable step apart at `1e16`: a magnitude-relative
        // threshold would call this constant.
        let df = single(&[1e16, 1e16 + 2.0]);
        let mut min_max = MinMaxScaler::new();
        min_max.fit(df.clone()).unwrap();
        assert_eq!(
            column_values(&min_max.transform(df.clone()).unwrap(), "x"),
            [0.0, 1.0]
        );
        let mut standard = StandardScaler::new();
        standard.fit(df.clone()).unwrap();
        let got = column_values(&standard.transform(df).unwrap(), "x");
        assert!(got[0] < got[1], "{got:?}");
    }

    /// Regression for tiny nonzero IQR with an extreme outlier: `fit` accepts
    /// the subnormal IQR (`2e-310`) and `transform` rejects the overflowing
    /// outlier (#557) instead of silently returning `+inf`.
    #[test]
    fn test_robust_subnormal_iqr_outlier_rejected_at_transform() {
        let df = single(&[0.0, 1e-310, 2e-310, 3e-310, 1.0]);
        assert_overflow_error(
            crate::traits::FitTransform::fit_transform(&mut RobustScaler::new(), df),
            "RobustScaler",
        );
    }

    fn fitted_attributes_frame() -> DataFrame {
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0, 6.0]));
        let y = Column::from(Series::new("y".into(), &[-4.0f64, 0.0, 2.0, 2.0]));
        DataFrame::new(4, vec![x, y]).unwrap()
    }

    #[test]
    fn standard_scaler_reports_its_fitted_mean_and_std() {
        let mut scaler = StandardScaler::new();
        assert!(scaler.mean().is_none() && scaler.std().is_none());
        scaler.fit(fitted_attributes_frame()).unwrap();
        assert_eq!(scaler.mean().unwrap(), vec![("x", 3.0), ("y", 0.0)]);
        let std = scaler.std().unwrap();
        assert_eq!(std[0].0, "x");
        assert_relative_eq!(std[0].1, 3.5_f64.sqrt(), epsilon = 1e-12);
        assert_relative_eq!(std[1].1, 6.0_f64.sqrt(), epsilon = 1e-12);

        let mut no_center = StandardScaler::new().with_mean(false);
        no_center.fit(fitted_attributes_frame()).unwrap();
        assert!(no_center.mean().is_none());
        assert!(no_center.std().is_some());
        let mut no_scale = StandardScaler::new().with_std(false);
        no_scale.fit(fitted_attributes_frame()).unwrap();
        assert!(no_scale.std().is_none());
    }

    #[test]
    fn min_max_scaler_reports_its_fitted_extrema_and_range() {
        let mut scaler = MinMaxScaler::new().feature_range((-1.0, 1.0));
        assert!(scaler.data_min_max().is_none() && scaler.fitted_feature_range().is_none());
        scaler.fit(fitted_attributes_frame()).unwrap();
        assert_eq!(
            scaler.data_min_max().unwrap(),
            vec![("x", 1.0, 6.0), ("y", -4.0, 2.0)]
        );
        // A range set after fit applies from the next fit only.
        let scaler = scaler.feature_range((0.0, 5.0));
        assert_eq!(scaler.fitted_feature_range(), Some((-1.0, 1.0)));
    }

    #[test]
    fn robust_scaler_reports_its_fitted_center_and_scale() {
        let mut scaler = RobustScaler::new();
        assert!(scaler.center().is_none() && scaler.scale().is_none());
        scaler.fit(fitted_attributes_frame()).unwrap();
        // Linear quartiles of [1, 2, 3, 6]: 1.75, 2.5, 3.75.
        let center = scaler.center().unwrap();
        let scale = scaler.scale().unwrap();
        assert_eq!((center[0].0, scale[0].0), ("x", "x"));
        assert_relative_eq!(center[0].1, 2.5, epsilon = 1e-12);
        assert_relative_eq!(scale[0].1, 2.0, epsilon = 1e-12);

        let mut no_center = RobustScaler::new().with_centering(false);
        no_center.fit(fitted_attributes_frame()).unwrap();
        assert!(no_center.center().is_none());
        assert!(no_center.scale().is_some());
    }

    #[test]
    fn test_scalers_report_invertible() {
        assert!(StandardScaler::new().is_invertible());
        assert!(MinMaxScaler::new().is_invertible());
        assert!(RobustScaler::new().is_invertible());
    }

    /// The statistics are Polars' own, over the finite values and in the same
    /// chunks, and the error names the first column with a problem.
    #[test]
    fn test_standard_fit_matches_polars_per_column() {
        let cells = |c: i32| {
            (0..9000).map(move |i| match i % 97 {
                5 => None,
                11 => Some(f64::NAN),
                13 => Some(f64::NEG_INFINITY),
                _ => Some(f64::from((i * 31 + c * 17) % 1009).powf(1.3) / 7.0 - 40.0),
            })
        };
        let columns = (0..6).map(|c| {
            let mut ca: Float64Chunked = cells(c).take(1234).collect();
            ca.append(&cells(c).skip(1234).collect()).unwrap();
            ca.with_name(format!("x{c}").into()).into_column()
        });
        let mut df = DataFrame::new(9000, columns.collect()).unwrap();
        let mut scaler = StandardScaler::new();
        scaler.fit(df.clone()).unwrap();
        let (means, stds) = (scaler.mean().unwrap(), scaler.std().unwrap());
        assert_eq!(means.len(), 6);
        for (column, ((name, mean), (_, std))) in df.columns().iter().zip(means.iter().zip(&stds)) {
            let ca = column.f64().unwrap();
            let finite = ca.filter(&ca.is_finite()).unwrap();
            assert_eq!(column.name().as_str(), *name);
            assert_eq!(mean.to_bits(), finite.mean().unwrap().to_bits());
            assert_eq!(std.to_bits(), finite.var(0).unwrap().sqrt().to_bits());
        }

        // Rounding gives these equal values a nonzero variance.
        let mut constant = vec![Some(0.1); 9000];
        let equal: Float64Chunked = constant.iter().skip(1).copied().collect();
        assert_ne!(equal.var(0), Some(0.0));
        constant[7] = Some(f64::INFINITY);
        let bad = [
            Column::new("constant".into(), constant),
            Column::new("empty".into(), vec![None::<f64>; 9000]),
        ];
        for (first, second, message) in [
            (0, 1, "column 'constant' has zero variance"),
            (1, 0, "column 'empty' has no non-null"),
        ] {
            df.replace("x2", bad[first].clone().with_name("x2".into()))
                .unwrap();
            df.replace("x4", bad[second].clone().with_name("x4".into()))
                .unwrap();
            let error = scaler.fit(df.clone()).unwrap_err().to_string();
            let message = message.replace(["constant", "empty"][first], "x2");
            assert!(error.contains(&message), "{error}");
            assert!(scaler.mean().is_none());
        }
    }
}
