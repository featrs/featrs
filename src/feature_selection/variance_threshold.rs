//! Variance-based feature selection.
//!
//! [`VarianceThreshold`] removes features whose variance does not exceed
//! a threshold, i.e. features that are constant or nearly constant.
//!
//! Variance is computed over finite values only. Columns with no finite
//! values (e.g. all-`NaN` or all-`±Inf`) are dropped from selection, matching
//! the crate-wide finite-values-only convention used by the scalers.

use crate::streaming::online_stats::PerColumnOnlineStatistics;
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::subset_names;
use crate::traits::schema::{RequiresSchema, SchemaSpec, validate_schema};
use crate::traits::streaming::FitPartial;
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::finite_f64_values;
use polars::prelude::*;

/// Remove features whose variance does not exceed a threshold.
///
/// A feature is kept only when its variance is strictly greater than
/// `threshold`, as in scikit-learn, so a feature whose variance equals the
/// threshold is removed. By default (threshold `0.0`), exactly the constant
/// features are removed.
///
/// Variance is computed over finite values only; `±Inf` and `NaN` values do not
/// contribute to the mean/variance. A column with no finite values is dropped
/// from the selection (it cannot have a meaningful finite variance). This matches
/// the finite-values-only convention the crate uses elsewhere.
///
/// Fit considers only `Float64` columns. Transform requires every selected
/// column to be present with dtype `Float64` and drops unselected columns.
///
/// # Example
///
/// ```rust
/// use featrs::feature_selection::VarianceThreshold;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let low = Column::from(Series::new("low".into(), &[1.0_f64, 1.0, 1.0]));
/// let high = Column::from(Series::new("high".into(), &[1.0_f64, 5.0, 9.0]));
/// let df = DataFrame::new(3, vec![low, high])?;
///
/// let mut vt = VarianceThreshold::new(0.01);
/// vt.fit(df.clone())?;
/// let filtered = vt.transform(df)?;
/// assert_eq!(filtered.width(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VarianceThreshold {
    fitted: bool,
    threshold: f64,
    selected_columns: Option<Vec<String>>,
    /// Running statistics of a batched fit ([`FitPartial`]).
    #[cfg_attr(feature = "serde", serde(skip))]
    partial: Option<PerColumnOnlineStatistics>,
}

impl VarianceThreshold {
    /// Create a new `VarianceThreshold` transformer.
    ///
    /// Features with variance less than or equal to `threshold` are dropped.
    /// Use `0.0` (default) to remove only constant features.
    pub fn new(threshold: f64) -> Self {
        Self {
            fitted: false,
            threshold,
            selected_columns: None,
            partial: None,
        }
    }

    /// Whether a column with this finite-value population variance is kept:
    /// it must exceed the threshold. A variance that overflowed is unbounded,
    /// so the column is kept.
    ///
    /// `constant` says whether the finite values are all equal. A computed
    /// variance of `0.0` for a column that is not constant has underflowed
    /// (values near `1e-300`): its true variance is positive but below every
    /// positive `f64`, so it exceeds a threshold of `0.0` or less and no
    /// positive one.
    fn retains(&self, var: f64, constant: bool) -> bool {
        var.is_nan()
            || var == f64::INFINITY
            || var > self.threshold
            || (var == 0.0 && !constant && self.threshold <= 0.0)
    }

    /// The error for a fit that keeps no column out of `n_columns`.
    fn nothing_selected(&self, n_columns: usize) -> Error {
        Error::InvalidInput(format!(
            "VarianceThreshold: no features meet the variance threshold ({}) \
             out of {} f64 columns. Try lowering the threshold or checking \
             that your data has variance.",
            self.threshold, n_columns
        ))
    }
}

impl Default for VarianceThreshold {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl Fit<DataFrame> for VarianceThreshold {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset first so a failed re-fit cannot leave the previous selection
        // usable by transform.
        self.fitted = false;
        self.selected_columns = None;
        self.partial = None;
        if x.width() == 0 {
            return Err(Error::InvalidInput(
                "VarianceThreshold.fit received a DataFrame with 0 columns. \
                 Provide at least one column."
                    .into(),
            ));
        }
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "VarianceThreshold.fit received a DataFrame with 0 rows. \
                 Provide at least one row."
                    .into(),
            ));
        }

        let mut selected = Vec::new();
        for col in x.columns() {
            let name = col.name().to_string();
            let s = x.column(&name).map_err(|e| {
                Error::InvalidInput(format!(
                    "VarianceThreshold.fit: column '{}' not found. {}",
                    name, e
                ))
            })?;
            if s.dtype() != &DataType::Float64 {
                continue;
            }
            let ca = s.f64().map_err(|e| {
                Error::InvalidInput(format!(
                    "VarianceThreshold.fit: column '{}' has dtype {}; expected Float64. {}",
                    name,
                    s.dtype(),
                    e
                ))
            })?;
            let finite = finite_f64_values(ca, "VarianceThreshold")?;
            let Some(var) = population_variance(&finite) else {
                continue;
            };
            let constant = finite.min() == finite.max();
            // A finite column whose sum overflows f64 yields a non-finite
            // variance; treat an overflowed variance as unbounded so the
            // column is retained, as it was before the kernel switch.
            if self.retains(var, constant) {
                selected.push(name);
            }
        }

        if selected.is_empty() {
            let n_f64 = x
                .columns()
                .iter()
                .filter(|c| c.dtype() == &DataType::Float64)
                .count();
            return Err(self.nothing_selected(n_f64));
        }

        self.selected_columns = Some(selected);
        self.fitted = true;
        Ok(())
    }
}

/// Batched fit: the running population variance of each column's finite
/// values selects the same columns `fit` selects on the concatenated
/// batches. The variances agree up to rounding, so a column whose variance
/// is within rounding of the threshold can fall on either side.
impl FitPartial<DataFrame> for VarianceThreshold {
    fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
        if x.height() == 0 {
            return Ok(());
        }
        self.partial
            .get_or_insert_with(PerColumnOnlineStatistics::new)
            .add_batch(&x, "VarianceThreshold.partial_fit")?;
        self.fitted = false;
        self.selected_columns = None;
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        self.fitted = false;
        self.selected_columns = None;
        let stats = self
            .partial
            .as_ref()
            .filter(|stats| stats.is_started())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "VarianceThreshold.finalize_fit: no batch with rows was passed to \
                     partial_fit."
                        .into(),
                )
            })?;
        // A column with no finite value has no variance and is dropped, as in
        // `fit`.
        let selected: Vec<String> = stats
            .iter()
            .filter(|(_, col)| {
                col.count() > 0 && self.retains(col.population_variance(), col.min() == col.max())
            })
            .map(|(name, _)| name.to_owned())
            .collect();
        if selected.is_empty() {
            return Err(self.nothing_selected(stats.iter().count()));
        }
        self.selected_columns = Some(selected);
        self.fitted = true;
        Ok(())
    }

    fn reset_partial_fit(&mut self) {
        self.fitted = false;
        self.selected_columns = None;
        self.partial = None;
    }
}

impl Transform<DataFrame> for VarianceThreshold {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "VarianceThreshold has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        let cols = self.selected_columns.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "VarianceThreshold has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        validate_schema(&self.required_schema(), &x)?;
        let refs: Vec<&str> = cols.iter().map(|s| s.as_str()).collect();
        x.select(refs)
            .map_err(|e| Error::Computation(e.to_string()))
    }
}

/// `VarianceThreshold` scores `Float64` columns; after fitting, the columns it
/// selected must still be present.
impl RequiresSchema for VarianceThreshold {
    fn required_schema(&self) -> SchemaSpec {
        match &self.selected_columns {
            Some(selected) => SchemaSpec::from_names(
                selected
                    .iter()
                    .map(|name| (name.clone(), DataType::Float64)),
            ),
            None => SchemaSpec::f64_columns(1),
        }
    }
}

impl FeatureNamesOut for VarianceThreshold {
    /// The learned column subset, in selection order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        subset_names(
            self.fitted,
            "VarianceThreshold",
            self.selected_columns.as_deref(),
            input_columns,
        )
    }
}

/// Population variance of the finite values in `ca`, or `None` when it holds
/// no values.
///
/// The values are first shifted by the first finite value and only then are
/// their deviations from the mean squared. For a column like
/// `[offset, offset + 1]` with a huge common offset the shift is exact, so the
/// small spread survives, whereas the one-pass `E[x^2] - E[x]^2` form cancels
/// it away and can report a variance of zero. Both the mean and the sum of
/// squared deviations use Neumaier-compensated summation, so a large number of
/// terms does not accumulate rounding either. The deviations are divided by a
/// power of two near the largest one before squaring (exact), so the sum of
/// squares cannot overflow when the variance itself is representable (#648).
fn population_variance(ca: &ChunkedArray<Float64Type>) -> Option<f64> {
    let mut values = ca.iter().flatten();
    let origin = values.next()?;
    let shifted: Vec<f64> = std::iter::once(0.0)
        .chain(values.map(|v| v - origin))
        .collect();
    // Count the values actually shifted in, not `ca.len()`: `flatten()`
    // skips any nulls, so the two differ if a null ever reaches here.
    let n = shifted.len();

    let mean = compensated_sum(shifted.iter().copied()) / n as f64;
    let max_dev = shifted.iter().fold(0.0_f64, |m, v| m.max((v - mean).abs()));
    // 2^floor(log2(max_dev)); 1.0 when max_dev is zero, subnormal or not finite.
    let scale = if max_dev.is_normal() {
        f64::from_bits(max_dev.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        1.0
    };
    let squared_deviations = shifted.iter().map(|v| {
        let d = (v - mean) / scale;
        d * d
    });
    Some(compensated_sum(squared_deviations) / n as f64 * scale * scale)
}

/// Neumaier-compensated sum of `values`.
fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    for v in values {
        let t = sum + v;
        if sum.abs() >= v.abs() {
            compensation += (sum - t) + v;
        } else {
            compensation += (v - t) + sum;
        }
        sum = t;
    }
    sum + compensation
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("low_var".into(), &[1.0f64, 1.0, 1.0]));
        let b = Column::from(Series::new("high_var".into(), &[1.0f64, 5.0, 9.0]));
        DataFrame::new(3, vec![a, b]).unwrap()
    }

    /// #227: a failed re-fit leaves the selector unfitted.
    #[test]
    fn test_variance_threshold_failed_refit_clears_state() {
        let df = make_test_df();
        let mut vt = VarianceThreshold::new(0.0);
        vt.fit(df.clone()).unwrap();
        assert!(vt.fit(df.head(Some(0))).is_err());
        assert!(matches!(vt.transform(df).unwrap_err(), Error::NotFitted(_)));
    }

    #[test]
    fn test_variance_threshold_removes_low_var() {
        let mut vt = VarianceThreshold::new(0.1);
        let df = make_test_df();

        vt.fit(df.clone()).unwrap();
        let result = vt.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        assert_eq!(result.get_column_names()[0].as_str(), "high_var");
    }

    /// #279: the default threshold 0.0 removes the constant column, as
    /// documented, and keeps every column with any variance.
    #[test]
    fn test_variance_threshold_zero_removes_constant_column() {
        let mut vt = VarianceThreshold::default();
        let df = make_test_df();

        vt.fit(df.clone()).unwrap();
        let result = vt.transform(df).unwrap();

        assert_eq!(result.get_column_names(), ["high_var"]);
    }

    /// A column whose variance underflows to 0.0 is not constant, so the
    /// default threshold keeps it, while a positive threshold drops it.
    #[test]
    fn test_variance_threshold_underflowing_variance_is_not_constant() {
        let tiny: Vec<f64> = [1.0, 2.0, 3.0].iter().map(|v| v * 1e-300).collect();
        let df = DataFrame::new(3, vec![Column::from(Series::new("tiny".into(), tiny))]).unwrap();
        let mut vt = VarianceThreshold::default();
        vt.fit(df.clone()).unwrap();
        assert_eq!(
            vt.transform(df.clone()).unwrap().get_column_names(),
            ["tiny"]
        );
        assert!(VarianceThreshold::new(1e-300).fit(df).is_err());
    }

    /// The batched fit applies the same strict rule as `fit`: constant and
    /// equal-to-threshold columns are dropped, an underflowing one is kept.
    #[test]
    fn test_variance_threshold_partial_fit_matches_fit() {
        let col = |name: &str, v: &[f64]| Column::from(Series::new(name.into(), v));
        let batch = |c: &[f64], v: &[f64], t: &[f64], one: &[f64]| {
            DataFrame::new(
                c.len(),
                vec![col("c", c), col("v", v), col("t", t), col("one", one)],
            )
            .unwrap()
        };
        let first = batch(&[0.1, 0.1], &[1.0, 2.0], &[1e-300, 2e-300], &[0.0, 2.0]);
        let second = batch(&[0.1, 0.1], &[3.0, 4.0], &[3e-300, 4e-300], &[0.0, 2.0]);
        let mut whole = first.clone();
        whole.vstack_mut(&second).unwrap();

        for threshold in [0.0, 1.0] {
            let mut batched = VarianceThreshold::new(threshold);
            batched.partial_fit(first.clone()).unwrap();
            batched.partial_fit(second.clone()).unwrap();
            batched.finalize_fit().unwrap();
            let mut eager = VarianceThreshold::new(threshold);
            eager.fit(whole.clone()).unwrap();
            let names = |vt: &VarianceThreshold| {
                vt.transform(whole.clone())
                    .unwrap()
                    .get_column_names_owned()
            };
            assert_eq!(names(&batched), names(&eager), "threshold {threshold}");
        }
        let mut default = VarianceThreshold::default();
        default.partial_fit(first).unwrap();
        default.partial_fit(second).unwrap();
        default.finalize_fit().unwrap();
        assert_eq!(
            default.transform(whole).unwrap().get_column_names(),
            ["v", "t", "one"]
        );
    }

    /// A column whose variance equals the threshold is removed: only a
    /// variance strictly above it is kept.
    #[test]
    fn test_variance_threshold_drops_variance_equal_to_threshold() {
        // [0, 2] has population variance exactly 1.0.
        let col = |name: &str, v: &[f64]| Column::from(Series::new(name.into(), v));
        let df =
            DataFrame::new(2, vec![col("one", &[0.0, 2.0]), col("four", &[0.0, 4.0])]).unwrap();
        let mut vt = VarianceThreshold::new(1.0);
        vt.fit(df.clone()).unwrap();
        assert_eq!(vt.transform(df).unwrap().get_column_names(), ["four"]);
    }

    #[test]
    fn test_variance_threshold_with_null_and_nan() {
        // Col 'a': [1.0, null, NaN, 5.0]. Non-null/non-nan: [1.0, 5.0].
        // Mean = 3.0. Variance = ((1-3)^2 + (5-3)^2)/2 = 4.0.
        // Col 'b': [2.0, 2.0, 2.0, 2.0]. Variance = 0.0.
        let a = Column::from(Series::new(
            "a".into(),
            &[Some(1.0f64), None, Some(f64::NAN), Some(5.0)],
        ));
        let b = Column::from(Series::new("b".into(), &[2.0f64, 2.0, 2.0, 2.0]));
        let df = DataFrame::new(4, vec![a, b]).unwrap();

        let mut vt = VarianceThreshold::new(1.0);
        vt.fit(df.clone()).unwrap();
        let result = vt.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        assert_eq!(result.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_variance_threshold_inf_not_counted() {
        // Column 'inf_const' has finite values all equal to 1.0 plus one +Inf.
        // Column 'inf_high' has finite values with genuinely high variance plus
        // one +Inf. Under the finite-values-only policy the variance of a column
        // is computed over its finite values only, so:
        //   - 'inf_const' finite variance is 0.0  -> dropped at a positive threshold
        //   - 'inf_high'  finite variance is 20.0 -> retained
        // A `+Inf` present in a column must not inflate (or turn into NaN) the
        // variance of either column.
        let inf_const = Column::from(Series::new(
            "inf_const".into(),
            &[1.0f64, 1.0, 1.0, 1.0, f64::INFINITY],
        ));
        let inf_high = Column::from(Series::new(
            "inf_high".into(),
            &[1.0f64, 5.0, 9.0, 13.0, f64::INFINITY],
        ));
        let df = DataFrame::new(5, vec![inf_const, inf_high]).unwrap();

        let mut vt = VarianceThreshold::new(0.5);
        vt.fit(df.clone()).unwrap();
        let result = vt.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        assert_eq!(result.get_column_names()[0].as_str(), "inf_high");
    }

    #[test]
    fn test_variance_threshold_all_nonfinite_skipped() {
        // All-Inf / all-NaN columns have no finite values and are silently
        // skipped during fitting (no panic); a healthy finite column is still
        // selected.
        let inf_only = Column::from(Series::new("inf_only".into(), &[f64::INFINITY; 4]));
        let nan_only = Column::from(Series::new("nan_only".into(), &[f64::NAN; 4]));
        let good = Column::from(Series::new("good".into(), &[1.0f64, 5.0, 9.0, 13.0]));
        let df = DataFrame::new(4, vec![inf_only, nan_only, good]).unwrap();

        let mut vt = VarianceThreshold::new(0.5);
        vt.fit(df.clone()).unwrap();
        let result = vt.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        assert_eq!(result.get_column_names()[0].as_str(), "good");
    }

    /// A column can hold finite values whose variance is not representable
    /// in f64. An overflowed variance must count as unbounded, not as zero,
    /// so the column is retained.
    #[test]
    fn test_variance_threshold_overflowing_variance_keeps_column() {
        let df = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "huge".into(),
                &[1.0e308f64, 0.9e308, 1.1e308, 1.2e308],
            ))],
        )
        .unwrap();

        let mut vt = VarianceThreshold::new(0.5);
        vt.fit(df.clone()).unwrap();
        let result = vt.transform(df).unwrap();

        assert_eq!(result.get_column_names(), &["huge"]);
    }

    /// #648: the variance of `[-1e154, 1e154]` is 1e308, but the sum of the
    /// squared deviations, 2e308, overflows. `fit` must reject the column at a
    /// threshold of 1.5e308 as `fit_batches` does, and still keep a column whose
    /// variance (2.25e308) really overflows.
    #[test]
    fn test_variance_threshold_large_spread_agrees_with_fit_batches() {
        let x = df!("x" => [-1e154_f64, 1e154]).unwrap();
        assert!(VarianceThreshold::new(1.5e308).fit(x.clone()).is_err());
        assert!(VarianceThreshold::new(1.5e308).fit_batches([x]).is_err());

        let y = df!("y" => [-1.5e154_f64, 1.5e154]).unwrap();
        let mut vt = VarianceThreshold::new(1.5e308);
        vt.fit(y.clone()).unwrap();
        assert_eq!(vt.transform(y).unwrap().get_column_names(), &["y"]);
    }

    /// An overflowed variance is unbounded, so its column is kept even at an
    /// infinite threshold, by both fits. A representable variance is not.
    #[test]
    fn test_variance_threshold_infinite_threshold_keeps_overflowed_variance() {
        let x = df!("huge" => [-1.5e154_f64, 1.5e154], "small" => [1.0, 5.0]).unwrap();
        let mut eager = VarianceThreshold::new(f64::INFINITY);
        eager.fit(x.clone()).unwrap();
        assert_eq!(
            eager.transform(x.clone()).unwrap().get_column_names(),
            &["huge"]
        );

        let wide = df!("huge" => [-1e200_f64, 1e200], "small" => [1.0, 5.0]).unwrap();
        let mut batched = VarianceThreshold::new(f64::INFINITY);
        batched.fit_batches([wide.clone()]).unwrap();
        assert_eq!(
            batched.transform(wide).unwrap().get_column_names(),
            &["huge"]
        );
    }

    /// The two observations of `a` are one unit apart, so their population
    /// variance is 0.25. A huge but exactly representable common offset must
    /// not erase that spread, in either order, and a threshold below 0.25 must
    /// still keep the column.
    #[test]
    fn test_variance_threshold_common_offset_keeps_real_spread() {
        let offset = 4503599627370496.0_f64;
        for pair in [[offset, offset + 1.0], [offset + 1.0, offset]] {
            let x = DataFrame::new(
                2,
                vec![
                    Column::from(Series::new("a".into(), &pair)),
                    Column::from(Series::new("b".into(), &[0.0_f64, 2.0])),
                ],
            )
            .unwrap();

            let mut vt = VarianceThreshold::new(0.4);
            vt.fit(x.clone()).unwrap();
            let out = vt.transform(x).unwrap();
            assert_eq!(out.get_column_names(), ["b"], "pair {pair:?}");

            let mut below = VarianceThreshold::new(0.24);
            let single =
                DataFrame::new(2, vec![Column::from(Series::new("a".into(), &pair))]).unwrap();
            below.fit(single.clone()).unwrap();
            let kept = below.transform(single).unwrap();
            assert_eq!(kept.get_column_names(), ["a"], "pair {pair:?}");
        }
    }

    #[test]
    fn test_variance_threshold_one_row_at_zero() {
        // A single finite value has population variance 0.0, which does not
        // exceed threshold 0.0: the column is constant, so nothing is kept.
        let col = Column::from(Series::new("x".into(), &[7.0_f64]));
        let df = DataFrame::new(1, vec![col]).unwrap();

        let mut vt = VarianceThreshold::new(0.0);
        let err = vt.fit(df).unwrap_err();
        assert!(
            err.to_string()
                .contains("no features meet the variance threshold"),
            "{err}"
        );
    }

    #[test]
    fn test_variance_threshold_one_finite_after_filter() {
        // [1.0, null, NaN, inf] has the finite values [1.0]: variance 0.0, so
        // it is constant over its finite values and removed at threshold 0.0.
        let col = Column::from(Series::new(
            "single_finite".into(),
            &[Some(1.0f64), None, Some(f64::NAN), Some(f64::INFINITY)],
        ));
        let varying = Column::from(Series::new("varying".into(), &[1.0f64, 2.0, 3.0, 4.0]));
        let df = DataFrame::new(4, vec![col, varying]).unwrap();

        let mut vt = VarianceThreshold::new(0.0);
        vt.fit(df.clone()).unwrap();
        let result = vt.transform(df).unwrap();

        assert_eq!(result.get_column_names(), ["varying"]);
    }

    #[test]
    fn test_variance_threshold_one_finite_at_positive_threshold_dropped() {
        // Same column but at positive threshold: variance 0.0 < threshold -> dropped,
        // and fit returns Err because no features meet the threshold.
        let col = Column::from(Series::new(
            "single_finite".into(),
            &[Some(1.0f64), None, Some(f64::NAN), Some(f64::INFINITY)],
        ));
        let df = DataFrame::new(4, vec![col]).unwrap();

        let mut vt = VarianceThreshold::new(0.1);
        let err = vt.fit(df).unwrap_err();
        assert!(
            err.to_string()
                .contains("no features meet the variance threshold")
        );
    }

    #[test]
    fn test_variance_threshold_requires_float64_columns() {
        let spec = VarianceThreshold::new(0.5).required_schema();
        assert_eq!(spec, SchemaSpec::f64_columns(1));

        let s = Column::from(Series::new("s".into(), &["a", "b"]));
        let strings = DataFrame::new(2, vec![s]).unwrap();
        assert!(validate_schema(&spec, &strings).is_err());
        assert!(validate_schema(&spec, &make_test_df()).is_ok());

        // After fit the spec names the retained columns, so a frame without
        // them is rejected up front instead of failing inside transform.
        let mut vt = VarianceThreshold::new(0.1);
        vt.fit(make_test_df()).unwrap();
        let fitted = vt.required_schema();
        assert_eq!(
            fitted,
            SchemaSpec::exact(&[("high_var", DataType::Float64)])
        );
        let only_low = DataFrame::new(
            3,
            vec![Column::from(Series::new(
                "low_var".into(),
                &[1.0f64, 1.0, 1.0],
            ))],
        )
        .unwrap();
        let msg = validate_schema(&fitted, &only_low).unwrap_err().to_string();
        assert!(msg.contains("Missing column 'high_var'"), "message: {msg}");
    }

    #[test]
    fn test_transform_enforces_fitted_schema() {
        let mut vt = VarianceThreshold::new(0.1);
        vt.fit(make_test_df()).unwrap();

        let changed_dtype = DataFrame::new(
            3,
            vec![Series::new("high_var".into(), &["a", "b", "c"]).into()],
        )
        .unwrap();
        let missing_column = make_test_df().select(["low_var"]).unwrap();
        for invalid in [changed_dtype, missing_column] {
            let expected = validate_schema(&vt.required_schema(), &invalid).unwrap_err();
            let actual = vt.transform(invalid).unwrap_err();
            assert_eq!(actual.to_string(), expected.to_string());
        }

        let valid = make_test_df().select(["high_var"]).unwrap();
        assert_eq!(vt.transform(valid.clone()).unwrap(), valid);
    }
}
