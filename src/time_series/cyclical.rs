//! Cyclical encoding.
//!
//! [`CyclicalEncoder`] maps cyclical features (hour, day-of-week, month)
//! to `sin` and `cos` components so that `23:00` and `01:00` are close
//! in the encoded space.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_fitted, ensure_required_present};
use crate::traits::{Error, Fit, Result, Transform};
use polars::prelude::*;
use std::collections::HashSet;

use super::{column_names, ensure_new_column, push_generated};

/// Encode cyclical features with sin/cos transformation.
///
/// For each column, computes `sin(2π * x / period)` and
/// `cos(2π * x / period)`, preserving the cyclic relationship.
/// Finite inputs are reduced modulo the period before calculating the angle
/// to avoid overflow. Nulls stay null, and non-finite inputs produce NaN.
///
/// Periods are validated at [`fit`](Fit::fit) time: every period must be
/// `>= 1`; otherwise `fit` returns [`Error::InvalidInput`] whose message
/// contains `period must be >= 1`. A zero period would divide by zero and
/// silently emit `NaN`/`±Inf` encodings.
///
/// Each column may be configured only once; a repeated column makes `fit`
/// return [`Error::InvalidInput`], since the later period would overwrite
/// the earlier one's `{col}_sin`/`{col}_cos` output. For the same reason,
/// `fit`, `transform` and `feature_names_out` return
/// [`Error::InvalidInput`] when a generated name already exists.
///
/// # Example
///
/// ```rust
/// use featrs::time_series::cyclical::CyclicalEncoder;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("hour".into(), &[0.0_f64, 6.0, 12.0, 18.0]));
/// let df = DataFrame::new(4, vec![col])?;
///
/// let mut enc = CyclicalEncoder::new(&["hour"], 24);
/// enc.fit(df.clone())?;
/// let encoded = enc.transform(df)?;
/// assert_eq!(encoded.height(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CyclicalEncoder {
    fitted: bool,
    columns: Vec<(String, f64)>,
}

impl CyclicalEncoder {
    /// Create an encoder that maps each column to `(sin, cos)` using a single
    /// shared integer period (e.g. `24` for hours, `12` for months).
    ///
    /// Periods below 1 are rejected at `fit` time with [`Error::InvalidInput`].
    pub fn new(columns: &[&str], period: usize) -> Self {
        let period_f = period as f64;
        Self {
            fitted: false,
            columns: columns.iter().map(|s| (s.to_string(), period_f)).collect(),
        }
    }

    /// Create an encoder where each column gets its own integer period, given as
    /// `(column_name, period)` pairs.
    pub fn with_periods(columns: &[(&str, usize)]) -> Self {
        Self {
            fitted: false,
            columns: columns
                .iter()
                .map(|(s, p)| (s.to_string(), *p as f64))
                .collect(),
        }
    }
}

impl CyclicalEncoder {
    /// The input columns plus each generated column, in `transform` order.
    /// A generated name that already exists is an error.
    fn output_names(&self, input_columns: &[String], phase: &str) -> Result<Vec<String>> {
        // `transform` reads each source from the growing output frame.
        let mut names = input_columns.to_vec();
        for (col, _) in &self.columns {
            ensure_required_present(&names, std::slice::from_ref(col), "CyclicalEncoder")?;
            for generated in [format!("{col}_sin"), format!("{col}_cos")] {
                push_generated(&mut names, generated, "CyclicalEncoder", phase)?;
            }
        }
        Ok(names)
    }
}

impl Fit<DataFrame> for CyclicalEncoder {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        let n_cols = x.width();
        if x.height() == 0 || n_cols == 0 {
            return Err(Error::InvalidInput(
                "CyclicalEncoder.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }
        if self.columns.is_empty() {
            return Err(Error::InvalidInput(
                "CyclicalEncoder: at least one column is required.".into(),
            ));
        }
        for (col, _) in &self.columns {
            let s = x.column(col.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "CyclicalEncoder: column '{}' not found. {}",
                    col, e
                ))
            })?;
            if s.dtype() != &DataType::Float64 {
                return Err(Error::InvalidInput(format!(
                    "CyclicalEncoder: column '{}' has dtype {}; expected Float64.",
                    col,
                    s.dtype()
                )));
            }
        }
        for (col, period) in &self.columns {
            if *period < 1.0 {
                return Err(Error::InvalidInput(format!(
                    "CyclicalEncoder: period must be >= 1 (got {period} for column '{col}')."
                )));
            }
        }
        let mut seen: HashSet<&str> = HashSet::new();
        for (col, _) in &self.columns {
            if !seen.insert(col.as_str()) {
                return Err(Error::InvalidInput(format!(
                    "CyclicalEncoder: duplicate column '{col}' in columns. \
                     Each column may be configured once."
                )));
            }
        }
        self.output_names(&column_names(&x), "fit")?;
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for CyclicalEncoder {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted("CyclicalEncoder".into()));
        }
        let mut out = x.clone();
        let two_pi = 2.0 * std::f64::consts::PI;

        for (col, period) in &self.columns {
            let s = out.column(col.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "CyclicalEncoder.transform: column '{}' not found. {}",
                    col, e
                ))
            })?;
            let s = s.clone();
            let ca = s.f64().map_err(|e| {
                Error::InvalidInput(format!(
                    "CyclicalEncoder.transform: column '{}' has dtype {}; expected Float64. {}",
                    col,
                    s.dtype(),
                    e
                ))
            })?;

            let angle = |v| two_pi * (v % period) / period;
            let sin_vals: ChunkedArray<Float64Type> =
                ca.iter().map(|opt| opt.map(|v| angle(v).sin())).collect();
            let cos_vals: ChunkedArray<Float64Type> =
                ca.iter().map(|opt| opt.map(|v| angle(v).cos())).collect();

            let sin_name = format!("{}_sin", col);
            let cos_name = format!("{}_cos", col);
            ensure_new_column(&out, &sin_name, "CyclicalEncoder")?;
            ensure_new_column(&out, &cos_name, "CyclicalEncoder")?;
            out.with_column(
                sin_vals
                    .into_series()
                    .with_name(sin_name.as_str().into())
                    .into(),
            )
            .map_err(|e| Error::Computation(e.to_string()))?;
            out.with_column(
                cos_vals
                    .into_series()
                    .with_name(cos_name.as_str().into())
                    .into(),
            )
            .map_err(|e| Error::Computation(e.to_string()))?;
        }

        Ok(out)
    }
}

impl FeatureNamesOut for CyclicalEncoder {
    /// The input columns plus `{column}_sin` and `{column}_cos` per column.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "CyclicalEncoder")?;
        self.output_names(input_columns, "feature_names_out")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_cyclical_encoding() {
        let vals = Column::from(Series::new("hour".into(), &[0.0f64, 6.0, 12.0, 18.0]));
        let df = DataFrame::new(4, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::new(&["hour"], 24);

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.width(), 3); // hour, hour_sin, hour_cos
        let sin = result.column("hour_sin").unwrap().f64().unwrap();
        let cos = result.column("hour_cos").unwrap().f64().unwrap();

        // hour 0: sin=0, cos=1
        assert_relative_eq!(sin.get(0).unwrap(), 0.0, epsilon = 1e-6);
        assert_relative_eq!(cos.get(0).unwrap(), 1.0, epsilon = 1e-6);
        // hour 6 (90°): sin=1, cos=0
        assert_relative_eq!(sin.get(1).unwrap(), 1.0, epsilon = 1e-6);
        assert_relative_eq!(cos.get(1).unwrap(), 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_cyclical_encoding_wraps_large_finite_values() {
        let vals = [
            Some(1e308_f64),
            Some(8.0),
            Some(-1e308),
            Some(-8.0),
            Some(6.0),
            Some(30.0),
            None,
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
        ];
        let col = Column::from(Series::new("hour".into(), &vals));
        let df = DataFrame::new(vals.len(), vec![col]).unwrap();
        let mut enc = CyclicalEncoder::new(&["hour"], 24);
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        for name in ["hour_sin", "hour_cos"] {
            let values = result.column(name).unwrap().f64().unwrap();
            for (wrapped, reference) in [(0, 1), (2, 3), (5, 4)] {
                assert_relative_eq!(
                    values.get(wrapped).unwrap(),
                    values.get(reference).unwrap(),
                    epsilon = 1e-12
                );
            }
            assert_eq!(values.get(6), None);
            for row in 7..vals.len() {
                assert!(values.get(row).unwrap().is_nan());
            }
        }
    }

    #[test]
    fn test_cyclical_fit_validation() {
        // Test empty DataFrame
        let df_empty = DataFrame::empty();
        let mut enc = CyclicalEncoder::new(&["hour"], 24);
        let err = enc.fit(df_empty).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("received an empty DataFrame")),
            "Expected Error::InvalidInput containing 'received an empty DataFrame', got: {:?}",
            err
        );

        // Test non-Float64 column type (Int32)
        let vals = Column::from(Series::new("hour".into(), &[0_i32, 6, 12, 18]));
        let df_int = DataFrame::new(4, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::new(&["hour"], 24);
        let err = enc.fit(df_int).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("expected Float64")),
            "Expected Error::InvalidInput containing 'expected Float64', got: {:?}",
            err
        );

        // Test missing column
        let vals = Column::from(Series::new("day".into(), &[1.0_f64, 2.0]));
        let df_wrong_col = DataFrame::new(2, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::new(&["hour"], 24);
        let err = enc.fit(df_wrong_col).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("column 'hour' not found")),
            "Expected Error::InvalidInput containing 'column 'hour' not found', got: {:?}",
            err
        );

        // Test empty columns list regression test
        let vals = Column::from(Series::new("hour".into(), &[0.0_f64, 6.0]));
        let df = DataFrame::new(2, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::new(&[], 24);
        let err = enc.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("at least one column is required")),
            "Expected Error::InvalidInput containing 'at least one column is required', got: {:?}",
            err
        );
    }

    #[test]
    fn test_zero_period_rejected_new() {
        let vals = Column::from(Series::new("hour".into(), &[0.0_f64, 6.0]));
        let df = DataFrame::new(2, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::new(&["hour"], 0);
        let err = enc.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("period must be >= 1")),
            "Expected Error::InvalidInput containing 'period must be >= 1', got: {:?}",
            err
        );
    }

    #[test]
    fn test_zero_period_rejected_with_periods() {
        let vals = Column::from(Series::new("hour".into(), &[0.0_f64, 6.0]));
        let df = DataFrame::new(2, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::with_periods(&[("hour", 0)]);
        let err = enc.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("period must be >= 1")),
            "Expected Error::InvalidInput containing 'period must be >= 1', got: {:?}",
            err
        );
    }

    #[test]
    fn test_duplicate_column_rejected_with_periods() {
        let vals = Column::from(Series::new("hour".into(), &[6.0_f64]));
        let df = DataFrame::new(1, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::with_periods(&[("hour", 24), ("hour", 12)]);
        let err = enc.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("duplicate column 'hour'")),
            "Expected Error::InvalidInput naming duplicate 'hour', got: {:?}",
            err
        );
    }

    #[test]
    fn test_duplicate_column_rejected_new() {
        let vals = Column::from(Series::new("x".into(), &[6.0_f64]));
        let df = DataFrame::new(1, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::new(&["x", "x"], 24);
        let err = enc.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("duplicate column 'x'")),
            "Expected Error::InvalidInput naming duplicate 'x', got: {:?}",
            err
        );
    }

    #[test]
    fn test_period_one_boundary() {
        // period = 1 is the smallest valid period: integer values land at
        // multiples of 2π, so sin ≈ 0 and cos ≈ 1.
        let vals = Column::from(Series::new("hour".into(), &[0.0_f64, 1.0, 3.0]));
        let df = DataFrame::new(3, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::new(&["hour"], 1);

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.width(), 3); // hour, hour_sin, hour_cos
        let sin = result.column("hour_sin").unwrap().f64().unwrap();
        let cos = result.column("hour_cos").unwrap().f64().unwrap();

        for i in 0..3 {
            let s = sin.get(i).unwrap();
            let c = cos.get(i).unwrap();
            assert!(
                s.is_finite() && c.is_finite(),
                "period=1 outputs must be finite, got sin={s}, cos={c}"
            );
            assert_relative_eq!(s, 0.0, epsilon = 1e-6);
            assert_relative_eq!(c, 1.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_failed_refit_resets_fitted_state() {
        // A successful fit followed by a failed re-fit (zero period) must
        // leave the encoder un-fitted: transform must return NotFitted.
        let vals = Column::from(Series::new("hour".into(), &[0.0_f64, 6.0]));
        let df = DataFrame::new(2, vec![vals]).unwrap();
        let mut enc = CyclicalEncoder::new(&["hour"], 24);

        enc.fit(df.clone()).unwrap();
        assert!(enc.transform(df.clone()).is_ok());

        let bad = CyclicalEncoder::new(&["hour"], 0);
        enc.columns = bad.columns;
        let err = enc.fit(df.clone()).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("period must be >= 1")),
            "Expected Error::InvalidInput containing 'period must be >= 1', got: {:?}",
            err
        );
        assert!(matches!(enc.transform(df), Err(Error::NotFitted(_))));
    }
}
