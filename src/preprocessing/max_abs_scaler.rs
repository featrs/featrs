//! Maximum-absolute-value scaling.
//!
//! [`MaxAbsScaler`] scales each feature by its maximum absolute value,
//! mapping values into `[-1, 1]` without centering, so sparsity is preserved
//! (zeros remain zeros). Analogous to `sklearn.preprocessing.MaxAbsScaler`.

use crate::traits::output_names::{
    ensure_consistent, ensure_required_present, fitted_state, identity_names,
};
use crate::util::{
    f64_column, replace_f64_column, replace_f64_column_finite, require_f64_columns, require_finite,
};
use polars::prelude::*;

use crate::streaming::batch_columns::{BatchColumns, batch_column, for_each_task};
use crate::traits::FeatureNamesOut;
use crate::traits::inverse::{HasInverse, InverseTransform};
use crate::traits::streaming::FitPartial;
use crate::traits::{Error, Fit, Result, Transform};

/// Scale features by their maximum absolute value into `[-1, 1]`.
///
/// Each column `x` is scaled as `x / max(|x|)` where `max(|x|)` is learned
/// from the training data. Unlike `StandardScaler`, no centering is applied,
/// so zero entries stay zero and sparsity is preserved — suitable for sparse
/// data, text feature vectors, and any scenario where zero entries matter.
///
/// Only `Float64` columns are scaled; columns of other dtypes are passed
/// through unchanged. Values in out-of-sample data may fall outside `[-1, 1]`
/// (they are divided by the same training-time maximum). A column that is
/// entirely zero at fit time has `max(|x|) = 0.0` and is left unchanged by
/// transform (division by zero is undefined). Nulls and `NaN` values are
/// preserved: `NaN` is ignored when learning the maximum, and `NaN` input
/// maps to `NaN` output. If a fitted column is missing or no longer `Float64`
/// in the frame passed to [`transform`](Transform::transform), transform
/// returns [`Error::InvalidInput`].
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::max_abs_scaler::MaxAbsScaler;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let a = Column::from(Series::new("a".into(), &[1.0_f64, -2.0]));
/// let b = Column::from(Series::new("b".into(), &[0.5_f64, 1.0]));
/// let df = DataFrame::new(2, vec![a, b])?;
///
/// let mut scaler = MaxAbsScaler::new();
/// scaler.fit(df.clone())?;
/// let scaled = scaler.transform(df)?;
/// assert_eq!(scaled.height(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MaxAbsScaler {
    fitted: bool,
    max_abs: Option<Vec<f64>>,
    column_names: Option<Vec<String>>,
    /// Running maxima of a batched fit ([`FitPartial`]).
    #[cfg_attr(feature = "serde", serde(skip))]
    partial: Option<MaxAbsPartial>,
}

/// Per-column largest finite absolute value over the batches of a batched
/// fit. `None` until a batch holds a non-null, finite value.
struct MaxAbsPartial {
    columns: BatchColumns,
    max_abs: Vec<Option<f64>>,
}

/// The largest of `seen` and the absolute values of the non-null, finite
/// values of `ca`: NaN and ±Inf must not poison the learned maximum
/// (NaN-checked aggregation, cf. issue #35).
fn max_finite_abs(seen: Option<f64>, ca: &Float64Chunked) -> Option<f64> {
    /// Below every absolute value.
    const NONE: f64 = -1.0;
    // Two selects rather than one condition: scattered NaN would make a branch
    // unpredictable.
    let larger = |seen: f64, v: f64| {
        let abs = if v.is_finite() { v.abs() } else { NONE };
        if abs > seen { abs } else { seen }
    };
    // Independent maxima, which the compiler can turn into SIMD code.
    let mut lanes = [seen.unwrap_or(NONE); 8];
    for arr in ca.downcast_iter() {
        let values = arr.values().as_slice();
        match arr.validity().filter(|valid| valid.unset_bits() > 0) {
            Some(valid) => {
                for (&v, ok) in values.iter().zip(valid) {
                    lanes[0] = larger(lanes[0], if ok { v } else { f64::NAN });
                }
            }
            None => {
                let (rows, rest) = values.as_chunks::<8>();
                for row in rows {
                    for (seen, &v) in lanes.iter_mut().zip(row) {
                        *seen = larger(*seen, v);
                    }
                }
                lanes[0] = rest.iter().fold(lanes[0], |seen, &v| larger(seen, v));
            }
        }
    }
    let max = lanes.into_iter().fold(NONE, f64::max);
    (max != NONE).then_some(max)
}

impl MaxAbsScaler {
    /// Create a new `MaxAbsScaler`.
    ///
    /// All `Float64` columns are scaled by their per-column maximum absolute
    /// value; columns of other dtypes are passed through unchanged.
    pub fn new() -> Self {
        Self {
            fitted: false,
            max_abs: None,
            column_names: None,
            partial: None,
        }
    }

    /// Validate a column's largest finite absolute value (`None` when it has
    /// no non-null, finite value). `fit` and `finalize_fit` share it.
    fn checked_max_abs(name: &str, max_abs: Option<f64>) -> Result<f64> {
        let Some(max_abs) = max_abs else {
            return Err(Error::Computation(format!(
                "MaxAbsScaler: column '{name}' has no non-null, finite values. \
                 Cannot scale an all-null or all-NaN column. Impute first or drop the column."
            )));
        };
        require_finite(
            max_abs,
            "MaxAbsScaler",
            &format!("column '{name}' max absolute value"),
        )
    }

    /// The fitted largest absolute value of each scaled column, in fit
    /// order, or `None` before `fit`.
    pub fn max_abs(&self) -> Option<Vec<(&str, f64)>> {
        let names = self.column_names.as_ref()?;
        let max_abs = self.max_abs.as_ref()?;
        Some(
            names
                .iter()
                .map(String::as_str)
                .zip(max_abs.iter().copied())
                .collect(),
        )
    }
}

impl Default for MaxAbsScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for MaxAbsScaler {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset state first so a failed re-fit cannot leave stale parameters.
        self.fitted = false;
        self.max_abs = None;
        self.column_names = None;
        self.partial = None;

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "MaxAbsScaler.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }

        let col_names = require_f64_columns(&x, "MaxAbsScaler")?;

        let mut max_abs = Vec::with_capacity(col_names.len());

        for name in &col_names {
            let ca = f64_column(&x, name, "MaxAbsScaler", "fit")?;
            max_abs.push(Self::checked_max_abs(name, max_finite_abs(None, ca))?);
        }

        self.max_abs = Some(max_abs);
        self.column_names = Some(col_names);
        self.fitted = true;
        Ok(())
    }
}

/// Batched fit: the largest absolute value over every batch equals that of
/// the concatenated batches exactly, so the parameters match `fit` bit for
/// bit.
impl FitPartial<DataFrame> for MaxAbsScaler {
    fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
        const WHO: &str = "MaxAbsScaler.partial_fit";
        if x.height() == 0 {
            return Ok(());
        }
        // Everything that can fail comes before the first update, so a
        // rejected batch changes nothing.
        if let Some(partial) = &self.partial {
            partial.columns.check(&x, WHO)?;
        } else {
            let columns = BatchColumns::from_first_batch(&x, WHO)?;
            let max_abs = vec![None; columns.names().len()];
            self.partial = Some(MaxAbsPartial { columns, max_abs });
        }
        if let Some(MaxAbsPartial { columns, max_abs }) = &mut self.partial {
            let cells = x.height().saturating_mul(max_abs.len());
            let tasks = columns.names().iter().zip(max_abs);
            for_each_task(tasks, cells, |(name, seen)| {
                *seen = max_finite_abs(*seen, batch_column(&x, name, WHO)?);
                Ok(())
            })?;
        }
        self.fitted = false;
        self.max_abs = None;
        self.column_names = None;
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        self.fitted = false;
        self.max_abs = None;
        self.column_names = None;
        let partial = self.partial.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "MaxAbsScaler.finalize_fit: no batch with rows was passed to partial_fit.".into(),
            )
        })?;
        let names = partial.columns.names();
        let max_abs = names
            .iter()
            .zip(&partial.max_abs)
            .map(|(name, &max_abs)| Self::checked_max_abs(name, max_abs))
            .collect::<Result<Vec<_>>>()?;
        self.max_abs = Some(max_abs);
        self.column_names = Some(names.to_vec());
        self.fitted = true;
        Ok(())
    }

    fn reset_partial_fit(&mut self) {
        self.fitted = false;
        self.max_abs = None;
        self.column_names = None;
        self.partial = None;
    }
}

impl Transform<DataFrame> for MaxAbsScaler {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let names = fitted_state(
            self.fitted,
            self.column_names.as_ref(),
            "MaxAbsScaler",
            "transform",
        )?;
        let max_abs = fitted_state(
            self.fitted,
            self.max_abs.as_ref(),
            "MaxAbsScaler",
            "transform",
        )?;

        ensure_consistent(names.len() == max_abs.len(), "MaxAbsScaler")?;

        let mut out = x;
        for (name, scale) in names.iter().zip(max_abs) {
            replace_f64_column_finite(&mut out, name, "MaxAbsScaler", "transform", |v| {
                if *scale == 0.0 {
                    // All-zero column at fit time: division by zero is
                    // undefined, so the value is passed through unchanged.
                    v
                } else {
                    v / *scale
                }
            })?;
        }

        Ok(out)
    }
}

impl InverseTransform<DataFrame> for MaxAbsScaler {
    type Output = DataFrame;

    /// Undo the max-abs scaling: `x * max_abs` per column.
    ///
    /// An all-zero training column stores `max_abs = 0` and passed values
    /// through unchanged during `transform`, so its inverse is the identity
    /// too rather than a multiplication into zero.
    fn inverse_transform(&self, x: DataFrame) -> Result<DataFrame> {
        let not_fitted = || {
            Error::NotFitted(
                "MaxAbsScaler has not been fitted. \
                 Call .fit(dataframe) before .inverse_transform()."
                    .into(),
            )
        };
        let names = self.column_names.as_ref().ok_or_else(not_fitted)?;
        let max_abs = self.max_abs.as_ref().ok_or_else(not_fitted)?;

        ensure_consistent(names.len() == max_abs.len(), "MaxAbsScaler")?;

        let mut out = x;
        for (name, scale) in names.iter().zip(max_abs) {
            replace_f64_column(&mut out, name, "MaxAbsScaler", "inverse_transform", |v| {
                if *scale == 0.0 { v } else { v * *scale }
            })?;
        }

        Ok(out)
    }
}

impl HasInverse for MaxAbsScaler {}

impl FeatureNamesOut for MaxAbsScaler {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let names = identity_names(self.fitted, "MaxAbsScaler", input_columns)?;
        if let Some(columns) = &self.column_names {
            ensure_required_present(input_columns, columns, "MaxAbsScaler")?;
        }
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0f64, -2.0]));
        let b = Column::from(Series::new("b".into(), &[0.5f64, 1.0]));
        DataFrame::new(2, vec![a, b]).unwrap()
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

    #[test]
    fn test_inverse_roundtrip() {
        let df = make_test_df();
        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df.clone()).unwrap();

        let scaled = scaler.transform(df.clone()).unwrap();
        let restored = scaler.inverse_transform(scaled).unwrap();

        for name in df.get_column_names() {
            let want = column_values(&df, name);
            let got = column_values(&restored, name);
            for (w, g) in want.iter().zip(&got) {
                assert_relative_eq!(*w, *g, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn test_inverse_before_fit_is_not_fitted() {
        let err = MaxAbsScaler::new()
            .inverse_transform(make_test_df())
            .unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "error: {err}");
    }

    #[test]
    fn test_inverse_all_zero_column_is_identity() {
        // An all-zero column stores max_abs = 0, and transform passes it
        // through unchanged, so the inverse must not multiply it into zero.
        let col = Column::from(Series::new("z".into(), &[0.0f64, 0.0]));
        let df = DataFrame::new(2, vec![col]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df.clone()).unwrap();
        let restored = scaler.inverse_transform(df).unwrap();

        assert_eq!(column_values(&restored, "z"), vec![0.0, 0.0]);
    }

    #[test]
    fn test_basic_fit_transform() {
        let mut scaler = MaxAbsScaler::new();
        let df = make_test_df();

        scaler.fit(df.clone()).unwrap();
        let result = scaler.transform(df).unwrap();

        // max_abs = [2.0, 1.0] → output [[0.5, -1.0], [0.5, 1.0]].
        // (The issue #47 example numbers are internally inconsistent: column
        // "a" = [1.0, -2.0] has max-abs 2.0, so its scaled values are
        // [0.5, -1.0] — no per-column divisor could yield [1.0, -1.0].)
        let a_vals: Vec<f64> = result
            .column("a")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(a_vals[0], 0.5, epsilon = 1e-12);
        assert_relative_eq!(a_vals[1], -1.0, epsilon = 1e-12);

        let b_vals: Vec<f64> = result
            .column("b")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(b_vals[0], 0.5, epsilon = 1e-12);
        assert_relative_eq!(b_vals[1], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_zeros_preserved() {
        let col = Column::from(Series::new("x".into(), &[0.0f64, 2.0, -4.0, 0.0]));
        let df = DataFrame::new(4, vec![col]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();

        let vals: Vec<f64> = out
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 0.5, epsilon = 1e-12);
        assert_relative_eq!(vals[2], -1.0, epsilon = 1e-12);
        assert_relative_eq!(vals[3], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_all_zero_column_unchanged() {
        let a = Column::from(Series::new("zero".into(), &[0.0f64, 0.0, 0.0]));
        let b = Column::from(Series::new("x".into(), &[2.0f64, 4.0, 8.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();

        let zero_vals: Vec<f64> = out
            .column("zero")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(zero_vals, vec![0.0, 0.0, 0.0]);

        let x_vals: Vec<f64> = out
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(x_vals[0], 0.25, epsilon = 1e-12);
        assert_relative_eq!(x_vals[1], 0.5, epsilon = 1e-12);
        assert_relative_eq!(x_vals[2], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_zero_scale_column_still_validates_dtype_at_transform() {
        let zero = Column::from(Series::new("x".into(), &[0.0f64, 0.0, 0.0]));
        let df = DataFrame::new(3, vec![zero]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df).unwrap();

        // The fitted column is re-declared as Int64 at transform time: the
        // zero-scale pass-through must still validate the dtype and error.
        let int_col = Column::from(Series::new("x".into(), &[1i64, 2, 3]));
        let int_df = DataFrame::new(3, vec![int_col]).unwrap();
        assert!(scaler.transform(int_df).is_err());
    }

    #[test]
    fn test_transform_before_fit_errors() {
        let scaler = MaxAbsScaler::new();
        let df = make_test_df();
        assert!(scaler.transform(df).is_err());
    }

    #[test]
    fn test_fit_empty_dataframe_errors() {
        let mut scaler = MaxAbsScaler::new();
        assert!(scaler.fit(DataFrame::empty()).is_err());
    }

    #[test]
    fn test_fit_zero_columns_errors() {
        // 0 columns with > 0 rows must hit the width guard independently.
        let df = DataFrame::new(5, Vec::<Column>::new()).unwrap();
        let mut scaler = MaxAbsScaler::new();
        assert!(scaler.fit(df).is_err());
    }

    #[test]
    fn test_null_preserved() {
        let col = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(-4.0)]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();

        let vals: Vec<Option<f64>> = out.column("x").unwrap().f64().unwrap().iter().collect();
        assert_relative_eq!(vals[0].unwrap(), 0.25, epsilon = 1e-12);
        assert!(
            vals[1].is_none(),
            "null input must stay null through transform"
        );
        assert_relative_eq!(vals[2].unwrap(), -1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_nan_ignored_in_fit_and_preserved_in_transform() {
        let col = Column::from(Series::new("x".into(), &[1.0f64, f64::NAN, -4.0]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();

        // max_abs = 4.0 — the NaN is ignored when learning the maximum.
        let vals: Vec<f64> = out
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[0], 0.25, epsilon = 1e-12);
        assert!(
            vals[1].is_nan(),
            "NaN input must map to NaN through transform"
        );
        assert_relative_eq!(vals[2], -1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_all_null_column_errors_at_fit() {
        let col = Column::from(Series::new("x".into(), &[None::<f64>, None, None]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-null column must error, not silently fit NaN params"
        );
    }

    #[test]
    fn test_all_nan_column_errors_at_fit() {
        let col = Column::from(Series::new("x".into(), &[f64::NAN, f64::NAN, f64::NAN]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-NaN column must error, not silently fit NaN params"
        );
    }

    #[test]
    fn test_all_inf_column_errors_at_fit() {
        let col = Column::from(Series::new("x".into(), &[f64::INFINITY; 3]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        let fit_result = scaler.fit(df);
        assert!(
            fit_result.is_err(),
            "fitting an all-±Inf column must error (no finite values to learn from)"
        );
    }

    #[test]
    fn test_non_f64_columns_passed_through() {
        let a = Column::from(Series::new("x".into(), &[1.0f64, 2.0]));
        let s = Column::from(Series::new("label".into(), &["a", "b"]));
        let df = DataFrame::new(2, vec![a, s]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();

        assert_eq!(out.width(), 2);
        let labels: Vec<&str> = out
            .column("label")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(labels, vec!["a", "b"]);

        let x_vals: Vec<f64> = out
            .column("x")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(x_vals[0], 0.5, epsilon = 1e-12);
        assert_relative_eq!(x_vals[1], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_transform_missing_fitted_column_errors() {
        let a = Column::from(Series::new("x".into(), &[1.0f64, 2.0]));
        let df = DataFrame::new(2, vec![a]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df).unwrap();

        // The transform-time frame no longer has the fitted column "x".
        let other = Column::from(Series::new("y".into(), &[1.0f64, 2.0]));
        let other_df = DataFrame::new(2, vec![other]).unwrap();
        assert!(scaler.transform(other_df).is_err());
    }

    #[test]
    fn test_failed_refit_resets_state() {
        let mut scaler = MaxAbsScaler::new();
        let df = make_test_df();

        scaler.fit(df.clone()).unwrap();
        // A failed re-fit must not leave stale fitted state behind: the
        // transformer must report NotFitted afterwards.
        assert!(scaler.fit(DataFrame::empty()).is_err());
        assert!(
            scaler.transform(df).is_err(),
            "transform after a failed re-fit must error"
        );
    }

    #[test]
    fn test_out_of_sample_values_can_exceed_unit_range() {
        let col = Column::from(Series::new("x".into(), &[1.0f64, 2.0]));
        let df = DataFrame::new(2, vec![col]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df).unwrap();

        // An unseen value larger than the training maximum is still divided by
        // the training-time max_abs, so it can fall outside [-1, 1].
        let new_col = Column::from(Series::new("x".into(), &[4.0f64]));
        let new_df = DataFrame::new(1, vec![new_col]).unwrap();
        let out = scaler.transform(new_df).unwrap();

        let v = out.column("x").unwrap().f64().unwrap().get(0).unwrap();
        assert_relative_eq!(v, 2.0, epsilon = 1e-12);
    }

    /// MaxAbsScaler on extreme magnitude data (~1e300) operates via absolute maximum
    /// without squaring, so it scales stably without overflowing.
    #[test]
    fn test_max_abs_scaler_extreme_magnitude_scales_ok() {
        let col = Column::from(Series::new("x".into(), &[1e300_f64, 5e300]));
        let df = DataFrame::new(2, vec![col]).unwrap();

        let mut scaler = MaxAbsScaler::new();
        scaler.fit(df.clone()).unwrap();
        let out = scaler.transform(df).unwrap();

        let s = out.column("x").unwrap().f64().unwrap();
        assert_relative_eq!(s.get(0).unwrap(), 0.2, epsilon = 1e-12);
        assert_relative_eq!(s.get(1).unwrap(), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn max_abs_scaler_reports_its_fitted_max_abs() {
        let mut scaler = MaxAbsScaler::new();
        assert!(scaler.max_abs().is_none());
        scaler.fit(make_test_df()).unwrap();
        assert_eq!(scaler.max_abs().unwrap(), vec![("a", 2.0), ("b", 1.0)]);
    }

    #[test]
    fn test_reports_invertible() {
        assert!(MaxAbsScaler::new().is_invertible());
    }

    proptest::proptest! {
        /// The largest absolute value, over any chunks and starting point, is
        /// the one a plain fold over the non-null, finite values finds.
        #[test]
        fn prop_max_finite_abs_matches_a_plain_fold(
            chunks in proptest::collection::vec(
                proptest::collection::vec((0usize..12, -1e3f64..1e3), 0..40),
                1..4,
            ),
            seen in proptest::option::of(0.0f64..1e3),
        ) {
            let mut ca = Float64Chunked::from_vec("x".into(), Vec::new());
            for chunk in &chunks {
                let values = chunk.iter().map(|&(pick, v)| match pick {
                    0 => f64::NAN,
                    1 => f64::NEG_INFINITY,
                    2 => -0.0,
                    3 => -f64::MAX,
                    // Garbage under a null must not count.
                    4 => f64::MAX,
                    _ => v,
                });
                let has_nulls = chunk.len() % 2 == 0;
                let validity = has_nulls.then(|| chunk.iter().map(|&(pick, _)| pick != 4).collect());
                let chunk = Float64Chunked::from_vec_validity("x".into(), values.collect(), validity);
                ca.append(&chunk).unwrap();
            }
            let expected = ca
                .iter()
                .flatten()
                .filter(|v| v.is_finite())
                .map(f64::abs)
                .chain(seen)
                .reduce(f64::max);
            let got = max_finite_abs(seen, &ca);
            proptest::prop_assert_eq!(got.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }
}
