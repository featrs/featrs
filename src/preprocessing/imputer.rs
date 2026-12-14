//! Missing value imputation.
//!
//! [`SimpleImputer`] replaces missing values with a statistic computed from
//! the non-missing values in each column. Both `null` (`None`) and `NaN`
//! cells count as missing, matching the crate-wide convention; the fill
//! statistic is computed only from non-`NaN` values, and an all-`NaN` column
//! is rejected like an all-null one.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_required_present, identity_names};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::require_f64_columns;
use polars::prelude::*;
use std::collections::{HashMap, HashSet};

/// Strategy for computing imputation values.
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Compute the median of a nonempty, sorted slice.
pub(crate) fn median_of_sorted(values: &[f64]) -> f64 {
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// Impute missing values using basic statistics.
///
/// Only operates on [`Float64`](DataType::Float64) columns; other columns
/// pass through unchanged, and [`fit`](Fit::fit) rejects a frame with no
/// `Float64` column with [`Error::InvalidInput`]. A `NaN` cell counts as
/// missing: it is excluded from the fill statistic, and is filled through
/// [`Transform`] like a `null` cell. Every `Float64` column gets a fill value
/// at fit time, so missing values that first appear at transform time are
/// filled too. [`Transform`] therefore needs every `Float64` column of the
/// fit frame to be present, and still `Float64`.
///
/// A column that had no missing value at fit time and whose fill statistic is
/// not finite (a mean of values holding `inf`, for example) is left as it is
/// by [`Transform`], and `Transform` fails only if a missing value has
/// appeared in it.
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
pub struct SimpleImputer {
    fitted: bool,
    strategy: Strategy,
    fill_values: Option<HashMap<String, f64>>,
    /// Columns without a finite fill value, which had no missing value at fit
    /// time. They are left as they are at transform time unless a missing
    /// value has appeared in them.
    unfillable: HashSet<String>,
}

impl SimpleImputer {
    /// Create a new `SimpleImputer` with the given strategy.
    pub fn new(strategy: Strategy) -> Self {
        Self {
            fitted: false,
            strategy,
            fill_values: None,
            unfillable: HashSet::new(),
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

    /// Reject a non-finite fill statistic from `Mean` or `Median` at fit time
    /// instead of writing `inf` or `NaN` into every null (issue #287).
    ///
    /// Mean and even-length Median of large finite values can overflow to ±inf.
    /// A ±inf already in the column always makes the Mean non-finite, and makes
    /// the Median non-finite only when it is one of the middle values.
    /// `MostFrequent` and `Constant` do not call this and remain unchanged.
    fn finite_fill(&self, column: &str, statistic: &str, value: f64) -> Result<f64> {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "SimpleImputer({}): column '{}' {} overflowed or is not finite",
                self.strategy.label(),
                column,
                statistic
            )));
        }
        Ok(value)
    }
}

impl Fit<DataFrame> for SimpleImputer {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        self.fill_values = None;
        self.unfillable = HashSet::new();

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
        let mut fill_values = HashMap::new();
        let mut unfillable = HashSet::new();

        for col in x.columns() {
            let name = col.name().to_string();
            if col.dtype() != &DataType::Float64 {
                continue;
            }
            let ca = col.f64().map_err(|e| {
                Error::InvalidInput(format!(
                    "SimpleImputer.fit: column '{}' has dtype {}; expected Float64. {}",
                    name,
                    col.dtype(),
                    e
                ))
            })?;
            // `NaN` counts as missing, matching the crate convention used by
            // the scalers: statistic inputs exclude `NaN`, so an all-`NaN`
            // column is rejected like an all-null one instead of producing a
            // `NaN` fill statistic that silently keeps the column broken.
            // Every Float64 column gets a fill value, including one with no
            // missing values at fit time: a null can still appear in it at
            // transform time, and must not pass through unimputed (#202).
            let all_vals: Vec<f64> = ca.iter().flatten().filter(|v| !v.is_nan()).collect();
            let has_missing = all_vals.len() < ca.len();

            let fill = match self.strategy {
                Strategy::Mean => {
                    if all_vals.is_empty() {
                        return Err(Error::Computation(format!(
                            "SimpleImputer({}): column '{}' has no non-missing values. \
                             Cannot compute the mean of an all-null or all-NaN column. \
                             Use Strategy::Constant instead.",
                            self.strategy.label(),
                            name
                        )));
                    }
                    let mean = all_vals.iter().sum::<f64>() / all_vals.len() as f64;
                    self.finite_fill(&name, "mean", mean)
                }
                Strategy::Median => {
                    let mut sorted = all_vals.clone();
                    sorted.sort_by(|a, b| a.total_cmp(b));
                    if sorted.is_empty() {
                        return Err(Error::Computation(format!(
                            "SimpleImputer({}): column '{}' has no non-missing values. \
                             Cannot compute the median of an all-null or all-NaN column. \
                             Use Strategy::Constant instead.",
                            self.strategy.label(),
                            name
                        )));
                    }
                    self.finite_fill(&name, "median", median_of_sorted(&sorted))
                }
                Strategy::MostFrequent => {
                    if all_vals.is_empty() {
                        return Err(Error::Computation(format!(
                            "SimpleImputer({}): column '{}' has no non-missing values. \
                             Cannot compute the mode of an all-null or all-NaN column. \
                             Use Strategy::Constant instead.",
                            self.strategy.label(),
                            name
                        )));
                    }
                    let mut freq: HashMap<u64, usize> = HashMap::new();
                    let mut has_pos_zero = false;
                    for &v in &all_vals {
                        // -0.0 and +0.0 are numerically equal, so they share
                        // one frequency count (issue #438).
                        if v == 0.0 && v.is_sign_positive() {
                            has_pos_zero = true;
                        }
                        let key = if v == 0.0 { 0.0f64 } else { v };
                        *freq.entry(key.to_bits()).or_default() += 1;
                    }
                    let (max_key, _) = freq
                        .into_iter()
                        .min_by(|(a_bits, a_count), (b_bits, b_count)| {
                            b_count.cmp(a_count).then_with(|| {
                                f64::from_bits(*a_bits).total_cmp(&f64::from_bits(*b_bits))
                            })
                        })
                        .ok_or_else(|| {
                            Error::Computation(format!(
                                "SimpleImputer({}): column '{}' has no non-missing values",
                                self.strategy.label(),
                                name
                            ))
                        })?;
                    // The count merges both signs, but the fill keeps the
                    // observed sign: when every observed zero is -0.0, the
                    // fill stays -0.0 so sign-sensitive consumers see the
                    // same result as before the merge.
                    if max_key == 0.0f64.to_bits() && !has_pos_zero {
                        Ok(-0.0f64)
                    } else {
                        Ok(f64::from_bits(max_key))
                    }
                }
                Strategy::Constant(v) => Ok(v),
            };

            match fill {
                Ok(fill) => {
                    fill_values.insert(name, fill);
                }
                // A column that had no missing value needs no fill yet, so a
                // statistic that is not finite only fails once a missing
                // value turns up in it at transform time.
                Err(err) if has_missing => return Err(err),
                Err(_) => {
                    unfillable.insert(name);
                }
            }
        }

        self.fill_values = Some(fill_values);
        self.unfillable = unfillable;
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for SimpleImputer {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "SimpleImputer has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        let fill_values = self.fill_values.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "SimpleImputer has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        let mut out = x.clone();

        for name in &self.unfillable {
            let s = out.column(name.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "SimpleImputer.transform: column '{}' not found. \
                     The imputer was fitted on columns: {:?}. {}",
                    name,
                    fill_values.keys().collect::<Vec<_>>(),
                    e
                ))
            })?;
            let ca = s.f64().map_err(|e| {
                Error::InvalidInput(format!(
                    "SimpleImputer.transform: column '{}' has dtype {}; expected Float64. {}",
                    name,
                    s.dtype(),
                    e
                ))
            })?;
            // The fitted statistic of this column is not finite, so a missing
            // value in it cannot be filled.
            if ca.null_count() > 0 || ca.iter().flatten().any(|v| v.is_nan()) {
                return Err(Error::Computation(format!(
                    "SimpleImputer({}): column '{}' has missing values, but its fitted fill \
                     value is not finite. Use Strategy::Constant instead.",
                    self.strategy.label(),
                    name
                )));
            }
        }

        for (name, fill) in fill_values {
            let s = out.column(name.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "SimpleImputer.transform: column '{}' not found. \
                     The imputer was fitted on columns: {:?}. {}",
                    name,
                    fill_values.keys().collect::<Vec<_>>(),
                    e
                ))
            })?;
            let ca = s.f64().map_err(|e| {
                Error::InvalidInput(format!(
                    "SimpleImputer.transform: column '{}' has dtype {}; expected Float64. {}",
                    name,
                    s.dtype(),
                    e
                ))
            })?;
            // `NaN` cells are missing too (fit excluded them from the
            // statistics), so they are filled alongside null cells.
            let filled: ChunkedArray<Float64Type> = ca
                .iter()
                .map(|opt| opt.filter(|v| !v.is_nan()).or(Some(*fill)))
                .collect();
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
            let required: Vec<String> = fill_values.keys().cloned().collect();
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
    }

    use super::*;
    use approx::assert_relative_eq;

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
        let fit_result = imp.fit(df.clone());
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

    #[test]
    fn test_imputer_mixed_all_missing_column_error() {
        // A column mixing nulls and NaNs is all-missing too, and must reach
        // the same rejection path as an all-null or all-NaN column.
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(f64::NAN), None, Some(f64::NAN)],
        ));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut imp = SimpleImputer::mean();
        let err = imp.fit(df).unwrap_err();
        assert!(matches!(err, Error::Computation(_)), "got {err}");
    }

    /// Regression for #287: a Mean or even-length Median of finite values
    /// near the top of the f64 range can overflow to +inf. Fit must reject
    /// that non-finite statistic instead of writing inf into every null cell.
    fn overflowing_frame() -> DataFrame {
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(1.7e308_f64), Some(1.7e308), None],
        ));
        DataFrame::new(3, vec![x]).unwrap()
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

    #[test]
    fn test_imputer_mean_infinite_input_error() {
        // ±inf is kept in the statistic input (only NaN is dropped). A +inf
        // already in the column makes the Mean non-finite, so fit must reject.
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(1.0_f64), Some(f64::INFINITY), None],
        ));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut imp = SimpleImputer::mean();
        let err = imp.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "non-finite Mean from +inf input must be InvalidInput, got {err}"
        );
        assert!(
            err.to_string().contains("SimpleImputer(Mean)"),
            "error should name SimpleImputer(Mean), got {err}"
        );
    }
}
