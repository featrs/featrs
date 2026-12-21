//! Ratio feature generation from numeric column pairs.
//!
//! [`RatioFeatures`] creates the element-wise ratio `a / b` for every pair
//! of input columns, with an additive `epsilon` floor on the divisor to
//! avoid division-by-zero. Useful for feature engineering where the relative
//! proportion between two quantities is informative (e.g. price/earnings,
//! clicks/impressions, bedroom_count/square_footage).
//!
//! # Output semantics
//!
//! The original input columns are **preserved** and the new ratio columns
//! are **appended** in pair order. For input columns `[a, b, c]` the
//! default output columns are `[a, b, c, a_div_b, a_div_c, b_div_c]`.
//! Pairs are emitted in **lexicographic column order** for deterministic
//! output, regardless of the order columns appear in the fitted frame or
//! the order they were supplied via [`columns`](RatioFeatures::columns).
//! With [`include_reciprocal`](RatioFeatures::include_reciprocal) enabled,
//! the reciprocal `b / a` is emitted right after each `a / b`:
//! `[a, b, c, a_div_b, b_div_a, a_div_c, c_div_a, b_div_c, c_div_b]`.
//!
//! # Division by zero
//!
//! Each ratio is computed as `col_i / (col_j + epsilon)` with
//! `epsilon = 1e-12` by default, so an exact-zero divisor yields a large
//! finite value instead of `NaN`/`Inf`, as long as the quotient fits in an
//! `f64`. Setting
//! [`epsilon(0.0)`](RatioFeatures::epsilon) disables the floor: divisions
//! by zero then produce `±Inf`/`NaN` per IEEE-754 semantics. The floor
//! slightly biases ratios whose divisor is very small.
//!
//! The floor is sign-aware: it is applied with the divisor's sign
//! (`col_j + copysign(epsilon, col_j)`), so divisors in `(-epsilon, 0)`
//! stay negative and ratios keep their correct sign, and the floor can
//! never be cancelled by a divisor of exactly `-epsilon`.
//! If finite inputs yield an overflowing quotient with a nonzero adjusted
//! divisor, `transform` returns [`Error::Computation`] naming the ratio column.
//!
//! # Null and `NaN` propagation
//!
//! A null dividend or divisor produces a null output (a null divisor stays
//! null after adding `epsilon`); `NaN` values propagate through the
//! underlying `f64` division.
//!
//! # Name collisions
//!
//! Generated names use the `_div_` separator (e.g. `a_div_b`).
//! [`fit`](Fit::fit) returns [`Error::InvalidInput`] if a generated name
//! matches an input column or another generated name. Rename the conflicting
//! columns before fitting. [`transform`](Transform::transform) also checks
//! for collisions against the input it receives.

use std::collections::BTreeSet;

use polars::prelude::*;

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{
    ensure_fitted, ensure_required_present, with_fresh_generated_names,
};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{
    DEFAULT_MAX_TERMS, check_generated_name_collisions, check_pair_budgets, require_f64_columns,
    series_div,
};

/// Suffix inserted between the two source column names to form a ratio
/// column name (e.g. `a_div_b`).
const NAME_SEP: &str = "_div_";

/// Create ratio features (`a / b`) from pairs of numeric columns.
///
/// Stateless in the sense that no numeric parameters are learned; [`fit`](Fit::fit)
/// resolves and validates the column set, and [`transform`](Transform::transform)
/// emits the element-wise ratio for every pair. Implements [`Fit`] and
/// [`Transform`] on [`DataFrame`].
///
/// `n` fitted columns generate `n * (n - 1) / 2` ratios (twice that with
/// reciprocals). `fit`, `transform` and `feature_names_out` reject more than
/// [`max_terms`](RatioFeatures::max_terms) of them with
/// [`Error::InvalidInput`] before any is generated.
///
/// These operations also reject generated names totaling more than 256 MiB
/// of UTF-8 text before formatting them.
/// Intermediate copies and collection overhead can raise peak memory use
/// above this limit.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::ratio_features::RatioFeatures;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let a = Column::from(Series::new("a".into(), &[6.0_f64, 12.0, 18.0]));
/// let b = Column::from(Series::new("b".into(), &[2.0_f64, 3.0, 6.0]));
/// let df = DataFrame::new(3, vec![a, b])?;
///
/// let mut rf = RatioFeatures::new();
/// rf.fit(df.clone())?;
/// let out = rf.transform(df)?;
/// // a, b, a_div_b = [3.0, 4.0, 3.0]
/// assert_eq!(out.width(), 3);
/// let v = out.column("a_div_b")?.f64()?.get(1).unwrap();
/// assert!((v - 4.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RatioFeatures {
    fitted: bool,
    /// User-configured columns; empty means auto-discover all `Float64`
    /// columns at fit time.
    columns: Vec<String>,
    /// Resolved column list (lexicographically sorted) stored at fit time.
    fitted_columns: Vec<String>,
    include_reciprocal: bool,
    epsilon: f64,
    max_terms: usize,
}

impl RatioFeatures {
    /// Create a new `RatioFeatures` transformer.
    ///
    /// Defaults: auto-discover `Float64` columns at fit time, only `a / b`
    /// pairs (`include_reciprocal = false`), and an `epsilon` floor of
    /// `1e-12` on the divisor.
    pub fn new() -> Self {
        Self {
            fitted: false,
            columns: Vec::new(),
            fitted_columns: Vec::new(),
            include_reciprocal: false,
            epsilon: 1e-12,
            max_terms: DEFAULT_MAX_TERMS,
        }
    }

    /// Restrict ratio generation to the named columns.
    ///
    /// When omitted, the transformer auto-discovers all `Float64` columns
    /// at [`fit`](Fit::fit) time. An empty slice also selects
    /// auto-discovery.
    ///
    /// Each column must exist in the frame passed to `fit` and have dtype
    /// `Float64`; otherwise `fit` returns [`Error::InvalidInput`].
    ///
    /// Changing the selection after `fit` clears the fitted state, so the
    /// transformer must be refit before `transform` or `feature_names_out`.
    /// A selection with the same columns in a different order, or with
    /// duplicates, resolves to the same fitted set and keeps the fit.
    pub fn columns(mut self, cols: &[&str]) -> Self {
        let current: BTreeSet<_> = self.columns.iter().map(String::as_str).collect();
        if current != cols.iter().copied().collect() {
            self.columns = cols.iter().map(|&name| name.to_owned()).collect();
            self.reset_fit();
        }
        self
    }

    /// Whether to also emit the reciprocal ratio `b / a` for every pair.
    ///
    /// Default: `false` — only `a / b` for pairs `(i, j)` with `i < j` in
    /// lexicographic column order. When `true`, `b / a` is emitted
    /// immediately after each `a / b`.
    ///
    /// Changing this after `fit` clears the fitted state, so the transformer
    /// must be refit before `transform` or `feature_names_out`.
    pub fn include_reciprocal(mut self, b: bool) -> Self {
        if self.include_reciprocal != b {
            self.include_reciprocal = b;
            self.reset_fit();
        }
        self
    }

    /// Set the additive floor added to the divisor before dividing.
    ///
    /// Default: `1e-12`. Each ratio is `col_i / (col_j + epsilon)`, so an
    /// exact-zero divisor yields a large finite value instead of `NaN`/`Inf`,
    /// as long as the quotient fits in an `f64`. Set `0.0` to disable the
    /// floor: divisions by zero then produce `±Inf`/`NaN` per IEEE-754
    /// semantics.
    ///
    /// The floor is sign-aware (applied as `copysign(epsilon, col_j)`), so
    /// small negative divisors keep their sign instead of being flipped
    /// positive.
    ///
    /// `epsilon` must be finite and non-negative; anything else makes
    /// [`fit`](Fit::fit) return [`Error::InvalidInput`].
    ///
    /// Changing this after `fit` clears the fitted state, so the transformer
    /// must be refit before `transform` or `feature_names_out`.
    pub fn epsilon(mut self, e: f64) -> Self {
        if self.epsilon != e {
            self.epsilon = e;
            self.reset_fit();
        }
        self
    }

    /// The largest number of ratio columns that `fit`, `transform` and
    /// `feature_names_out` will generate (default [`DEFAULT_MAX_TERMS`]).
    ///
    /// A configuration that generates more, reciprocals included, is
    /// rejected with [`Error::InvalidInput`] before any ratio is generated.
    /// Raise the budget when the memory is available.
    pub fn max_terms(mut self, n: usize) -> Self {
        self.max_terms = n;
        self
    }

    /// Discard the column plan from the previous fit.
    fn reset_fit(&mut self) {
        self.fitted = false;
        self.fitted_columns.clear();
    }

    /// Check both budgets before formatting any ratio name.
    fn check_budgets(&self, columns: &[String]) -> Result<()> {
        check_pair_budgets(
            "RatioFeatures",
            columns,
            NAME_SEP,
            false,
            if self.include_reciprocal { 2 } else { 1 },
            self.max_terms,
        )
    }

    /// The source column names and generated name for each pair, in output order:
    /// `j > i`, each followed by its reciprocal `(j, i)` when enabled.
    fn named_pairs<'a>(
        &'a self,
        columns: &'a [String],
    ) -> impl Iterator<Item = (&'a str, &'a str, String)> + 'a {
        let n = columns.len();
        (0..n)
            .flat_map(move |i| {
                (i + 1..n).flat_map(move |j| {
                    let reciprocal = self.include_reciprocal.then_some((j, i));
                    std::iter::once((i, j)).chain(reciprocal)
                })
            })
            .map(|(i, j)| {
                let left = columns[i].as_str();
                let right = columns[j].as_str();
                (left, right, format!("{left}{NAME_SEP}{right}"))
            })
    }
}

impl Default for RatioFeatures {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for RatioFeatures {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset state first so a failed re-fit cannot leave stale columns
        // behind that `transform` would otherwise use.
        self.reset_fit();

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "RatioFeatures.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }

        if !self.epsilon.is_finite() || self.epsilon < 0.0 {
            return Err(Error::InvalidInput(format!(
                "RatioFeatures: epsilon must be a finite, non-negative number; got {}. \
                 Use 0.0 to disable the divisor floor, or keep the default 1e-12.",
                self.epsilon
            )));
        }

        let resolved = if self.columns.is_empty() {
            require_f64_columns(&x, "RatioFeatures")?
        } else {
            for col in &self.columns {
                let c = x.column(col.as_str()).map_err(|e| {
                    Error::InvalidInput(format!("RatioFeatures.fit: column '{col}' not found. {e}"))
                })?;
                if c.dtype() != &DataType::Float64 {
                    return Err(Error::InvalidInput(format!(
                        "RatioFeatures.fit: column '{col}' has dtype {}; expected Float64.",
                        c.dtype()
                    )));
                }
            }
            self.columns.clone()
        };

        // Lexicographic order for deterministic pair emission; dedupe so a
        // repeated name (e.g. `.columns(&["a", "a"])`) cannot produce a
        // self-ratio `a_div_a` or a spurious name collision.
        let mut fitted = resolved;
        fitted.sort();
        fitted.dedup();
        self.check_budgets(&fitted)?;
        check_generated_name_collisions(
            &x,
            self.named_pairs(&fitted).map(|(_, _, name)| name),
            "RatioFeatures.fit",
        )?;
        self.fitted_columns = fitted;
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for RatioFeatures {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "RatioFeatures has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }

        let mut out = x.clone();
        let who = "RatioFeatures";

        // Verify every fitted column exists up front, so the n < 2
        // pass-through behaves the same as the pair-generating path.
        for name in &self.fitted_columns {
            out.column(name.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "{who}.transform: column '{name}' not found. The transformer was \
                     fitted on columns: {:?}. {e}",
                    self.fitted_columns
                ))
            })?;
        }

        self.check_budgets(&self.fitted_columns)?;
        if self.fitted_columns.len() == 1 {
            return Ok(out);
        }

        check_generated_name_collisions(
            &out,
            self.named_pairs(&self.fitted_columns)
                .map(|(_, _, name)| name),
            "RatioFeatures.transform",
        )?;

        for (name_i, name_j, out_name) in self.named_pairs(&self.fitted_columns) {
            let s_i = out
                .column(name_i)
                .map_err(|e| {
                    Error::InvalidInput(format!(
                        "{who}.transform: column '{name_i}' not found. The transformer was \
                         fitted on columns: {:?}. {e}",
                        self.fitted_columns
                    ))
                })?
                .as_materialized_series();
            let s_j = out
                .column(name_j)
                .map_err(|e| {
                    Error::InvalidInput(format!(
                        "{who}.transform: column '{name_j}' not found. The transformer was \
                         fitted on columns: {:?}. {e}",
                        self.fitted_columns
                    ))
                })?
                .as_materialized_series();

            let mut ratio = series_div(s_i, s_j, self.epsilon, who, &out_name)?;
            ratio.rename(out_name.as_str().into());

            out.with_column(ratio.into())
                .map_err(|e| Error::Computation(format!("{who}.transform: {e}")))?;
        }

        Ok(out)
    }
}

impl FeatureNamesOut for RatioFeatures {
    /// The input columns plus each generated `_div_` ratio, in pair order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "RatioFeatures")?;
        ensure_required_present(input_columns, &self.fitted_columns, "RatioFeatures")?;
        self.check_budgets(&self.fitted_columns)?;
        let generated: Vec<String> = self
            .named_pairs(&self.fitted_columns)
            .map(|(_, _, name)| name)
            .collect();
        with_fresh_generated_names(input_columns, generated, "RatioFeatures")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::FitTransform;
    use approx::assert_relative_eq;

    fn make_two_col_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[6.0_f64, 12.0, 18.0]));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, 3.0, 6.0]));
        DataFrame::new(3, vec![a, b]).unwrap()
    }

    fn make_three_col_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[6.0_f64, 12.0, 18.0]));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, 3.0, 6.0]));
        let c = Column::from(Series::new("c".into(), &[3.0_f64, 4.0, 2.0]));
        DataFrame::new(3, vec![a, b, c]).unwrap()
    }

    fn ratio_values(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
        df.column(name).unwrap().f64().unwrap().iter().collect()
    }

    #[test]
    fn rejects_excessive_generated_name_bytes() {
        crate::util::assert_generated_name_budget(RatioFeatures::default(), |model, names| {
            model.fitted = true;
            model.fitted_columns = names;
        });
    }

    #[test]
    fn rejects_overflow_from_finite_ratio_inputs() {
        let df = df!("a" => [1e300, 1.0], "b" => [1e-300, 1.0]).unwrap();
        for epsilon in [0.0, 1e-12] {
            let err = RatioFeatures::new()
                .epsilon(epsilon)
                .fit_transform(df.clone())
                .unwrap_err();
            let Error::Computation(message) = err else {
                panic!("expected a computation error, got {err:?}");
            };
            assert!(message.contains("a_div_b"), "{message}");
            assert!(message.contains("overflow"), "{message}");
        }
    }

    #[test]
    fn rejects_overflow_in_the_reciprocal_and_keeps_the_fit() {
        let mut features = RatioFeatures::new().include_reciprocal(true);
        let finite = make_two_col_df();
        features.fit(finite.clone()).unwrap();

        let df = df!("a" => [1e-300], "b" => [-1e300]).unwrap();
        let err = features.transform(df).unwrap_err();
        let Error::Computation(message) = err else {
            panic!("expected a computation error, got {err:?}");
        };
        assert!(message.contains("b_div_a"), "{message}");
        assert!(message.contains("overflow"), "{message}");
        assert!(features.transform(finite).is_ok());
    }

    #[test]
    fn test_ratio_two_columns_default() {
        let df = make_two_col_df();
        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        // a, b  +  a_div_b
        assert_eq!(out.width(), 3);
        assert_eq!(out.height(), 3);
        let vals = ratio_values(&out, "a_div_b");
        assert_relative_eq!(vals[0].unwrap(), 3.0, epsilon = 1e-9);
        assert_relative_eq!(vals[1].unwrap(), 4.0, epsilon = 1e-9);
        assert_relative_eq!(vals[2].unwrap(), 3.0, epsilon = 1e-9);
        assert!(
            out.column("b_div_a").is_err(),
            "reciprocal must be off by default"
        );
    }

    #[test]
    fn test_ratio_include_reciprocal() {
        let df = make_two_col_df();
        let mut rf = RatioFeatures::new().include_reciprocal(true);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        // a, b  +  a_div_b, b_div_a
        assert_eq!(out.width(), 4);
        let fwd = ratio_values(&out, "a_div_b");
        let rev = ratio_values(&out, "b_div_a");
        assert_relative_eq!(fwd[0].unwrap(), 3.0, epsilon = 1e-9);
        assert_relative_eq!(rev[0].unwrap(), 1.0 / 3.0, epsilon = 1e-9);
        assert_relative_eq!(rev[1].unwrap(), 1.0 / 4.0, epsilon = 1e-9);
        assert_relative_eq!(rev[2].unwrap(), 1.0 / 3.0, epsilon = 1e-9);
    }

    #[test]
    fn test_ratio_three_columns_three_pairs() {
        let df = make_three_col_df();
        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        // a, b, c  +  a_div_b, a_div_c, b_div_c
        assert_eq!(out.width(), 6);
        assert!(out.column("a_div_b").is_ok());
        assert!(out.column("a_div_c").is_ok());
        assert!(out.column("b_div_c").is_ok());
        // no self-ratios and no reciprocals
        assert!(out.column("a_div_a").is_err());
        assert!(out.column("b_div_a").is_err());
    }

    #[test]
    fn test_ratio_division_by_zero_epsilon_floor() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[0.0_f64, 0.0, 0.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        let eps = 1e-12;
        assert_relative_eq!(vals[0].unwrap(), 1.0 / eps, epsilon = 1e-6);
        assert_relative_eq!(vals[1].unwrap(), 2.0 / eps, epsilon = 1e-6);
        assert_relative_eq!(vals[2].unwrap(), 3.0 / eps, epsilon = 1e-6);
        for v in vals.iter().flatten() {
            assert!(v.is_finite(), "epsilon floor must keep ratios finite");
        }
    }

    #[test]
    fn test_ratio_epsilon_zero_produces_inf() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, -1.0, 2.0]));
        let b = Column::from(Series::new("b".into(), &[0.0_f64, 0.0, 0.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new().epsilon(0.0);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        assert_eq!(vals[0].unwrap(), f64::INFINITY);
        assert_eq!(vals[1].unwrap(), f64::NEG_INFINITY);
        assert_eq!(vals[2].unwrap(), f64::INFINITY);
    }

    #[test]
    fn test_ratio_null_propagation() {
        let a = Column::from(Series::new("a".into(), &[Some(6.0_f64), None, Some(18.0)]));
        let b = Column::from(Series::new("b".into(), &[Some(2.0_f64), Some(3.0), None]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        assert_relative_eq!(vals[0].unwrap(), 3.0, epsilon = 1e-9);
        assert!(vals[1].is_none(), "null dividend must stay null");
        assert!(vals[2].is_none(), "null divisor must stay null");
    }

    #[test]
    fn test_ratio_nan_propagation() {
        let a = Column::from(Series::new("a".into(), &[6.0_f64, f64::NAN, 18.0]));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, 3.0, 6.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        assert_relative_eq!(vals[0].unwrap(), 3.0, epsilon = 1e-9);
        assert!(vals[1].unwrap().is_nan(), "NaN dividend must propagate");
        assert_relative_eq!(vals[2].unwrap(), 3.0, epsilon = 1e-9);
    }

    #[test]
    fn test_ratio_identical_columns_is_one() {
        let a = Column::from(Series::new("a".into(), &[5.0_f64, 5.0, 5.0]));
        let b = Column::from(Series::new("b".into(), &[5.0_f64, 5.0, 5.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        assert_relative_eq!(vals[0].unwrap(), 1.0, epsilon = 1e-9);
        assert_relative_eq!(vals[1].unwrap(), 1.0, epsilon = 1e-9);
        assert_relative_eq!(vals[2].unwrap(), 1.0, epsilon = 1e-9);
    }

    #[test]
    fn test_ratio_large_values_preserve_ratio() {
        // Regression for issue #500: when divisor + epsilon overflows to inf,
        // the ratio should still be computed from finite operands.
        for v in [1.0_f64, 1e308] {
            let a = Column::from(Series::new("a".into(), &[v]));
            let b = Column::from(Series::new("b".into(), &[v]));
            let df = DataFrame::new(1, vec![a, b]).unwrap();

            let mut rf = RatioFeatures::new().epsilon(v);
            rf.fit(df.clone()).unwrap();
            let out = rf.transform(df).unwrap();

            let val = out.column("a_div_b").unwrap().f64().unwrap().get(0);
            assert_relative_eq!(val.unwrap(), 0.5, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_ratio_large_negative_divisor_preserves_sign() {
        // Regression for issue #500: sign-aware epsilon must keep negative divisors.
        let a = Column::from(Series::new("a".into(), &[1e308_f64]));
        let b = Column::from(Series::new("b".into(), &[-1e308_f64]));
        let df = DataFrame::new(1, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new().epsilon(1e308);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let val = out
            .column("a_div_b")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        assert_relative_eq!(val, -0.5, epsilon = 1e-12);
    }

    #[test]
    fn test_ratio_epsilon_zero_large_values_preserves_zero_epsilon_behavior() {
        let a = Column::from(Series::new("a".into(), &[1e308_f64]));
        let b = Column::from(Series::new("b".into(), &[1e308_f64]));
        let df = DataFrame::new(1, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new().epsilon(0.0);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let val = out
            .column("a_div_b")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        assert_relative_eq!(val, 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_ratio_negative_values_signed() {
        let a = Column::from(Series::new("a".into(), &[-6.0_f64, 12.0]));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, 3.0]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        assert_relative_eq!(vals[0].unwrap(), -3.0, epsilon = 1e-9);
        assert_relative_eq!(vals[1].unwrap(), 4.0, epsilon = 1e-9);
    }

    #[test]
    fn test_ratio_lexicographic_pair_order() {
        // Supplied in reverse order; lexicographic sort must still yield a_div_b.
        let a = Column::from(Series::new("a".into(), &[6.0_f64, 12.0, 18.0]));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, 3.0, 6.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new().columns(&["b", "a"]);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        assert!(out.column("a_div_b").is_ok(), "pairs must be lexicographic");
        assert!(out.column("b_div_a").is_err());
    }

    #[test]
    fn test_ratio_explicit_columns() {
        let df = make_three_col_df();
        let mut rf = RatioFeatures::new().columns(&["a", "c"]);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        // a, b, c  +  a_div_c  (b not selected)
        assert_eq!(out.width(), 4);
        assert!(out.column("a_div_c").is_ok());
        assert!(out.column("a_div_b").is_err());
    }

    #[test]
    fn test_ratio_explicit_missing_column_errors() {
        let df = make_two_col_df();
        let mut rf = RatioFeatures::new().columns(&["a", "missing"]);
        let err = rf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_ratio_explicit_non_f64_column_errors() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let cat = Column::from(Series::new("cat".into(), &["x", "y", "z"]));
        let df = DataFrame::new(3, vec![a, cat]).unwrap();

        let mut rf = RatioFeatures::new().columns(&["a", "cat"]);
        let err = rf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_ratio_auto_discovery_skips_non_f64() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let cat = Column::from(Series::new("cat".into(), &["x", "y", "z"]));
        let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
        let df = DataFrame::new(3, vec![a, cat, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        // a, cat, b  +  a_div_b  (cat skipped)
        assert_eq!(out.width(), 4);
        assert!(out.column("a_div_b").is_ok());
    }

    #[test]
    fn test_ratio_auto_discovery_no_f64_errors() {
        let cat = Column::from(Series::new("cat".into(), &["x", "y", "z"]));
        let df = DataFrame::new(3, vec![cat]).unwrap();

        let mut rf = RatioFeatures::new();
        let err = rf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_ratio_single_column_no_new_cols() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![a]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        assert_eq!(out.width(), 1);
        assert_eq!(out.height(), 3);
    }

    #[test]
    fn test_ratio_empty_dataframe_rejected() {
        let df = DataFrame::empty();
        let mut rf = RatioFeatures::new();
        let err = rf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_ratio_not_fitted_error() {
        let df = make_two_col_df();
        let rf = RatioFeatures::new();
        let err = rf.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_ratio_fit_rejects_input_name_collision() {
        let clean = make_two_col_df();
        let mut colliding = clean.clone();
        colliding
            .with_column(Series::new("a_div_b".into(), &[7.0_f64, 8.0, 9.0]).into())
            .unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(clean.clone()).unwrap();
        let err = rf.fit(colliding).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(msg) if msg.contains("RatioFeatures.fit: generated column 'a_div_b'"))
        );
        assert!(matches!(rf.transform(clean), Err(Error::NotFitted(_))));
    }

    #[test]
    fn test_ratio_fit_rejects_reciprocal_name_collision() {
        let mut df = make_two_col_df();
        df.with_column(Series::new("b_div_a".into(), ["u", "v", "w"]).into())
            .unwrap();

        RatioFeatures::new().fit(df.clone()).unwrap();
        let err = RatioFeatures::new()
            .include_reciprocal(true)
            .fit(df)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(msg) if msg.contains("'b_div_a'")));
    }

    #[test]
    fn test_ratio_transform_rejects_input_name_collision() {
        // Input already contains a column literally named a_div_b.
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
        let clash = Column::from(Series::new("a_div_b".into(), &[7.0_f64, 8.0, 9.0]));
        let df = DataFrame::new(3, vec![a, b, clash]).unwrap();

        let mut rf = RatioFeatures::new().columns(&["a", "b"]);
        rf.fit(make_two_col_df()).unwrap();
        let err = rf.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "collision with an existing column must error, not overwrite"
        );
        assert!(err.to_string().contains("a_div_b"));
    }

    #[test]
    fn test_ratio_separator_in_names_still_generates() {
        // Column names containing the separator produce distinct names here;
        // this is the non-colliding separator case.
        let p = Column::from(Series::new("p".into(), &[1.0_f64, 2.0, 3.0]));
        let q_div_r = Column::from(Series::new("q_div_r".into(), &[4.0_f64, 5.0, 6.0]));
        let r = Column::from(Series::new("r".into(), &[7.0_f64, 8.0, 9.0]));
        let df = DataFrame::new(3, vec![p, q_div_r, r]).unwrap();

        // fitted lexicographic: [p, q_div_r, r]
        // pairs: (p, q_div_r) -> p_div_q_div_r, (p, r) -> p_div_r,
        //        (q_div_r, r) -> q_div_r_div_r
        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();
        assert!(out.column("p_div_q_div_r").is_ok());
        assert!(out.column("p_div_r").is_ok());
        assert!(out.column("q_div_r_div_r").is_ok());
    }

    #[test]
    fn test_ratio_fit_rejects_generated_name_collision() {
        // Two distinct pairs produce the same generated name because the
        // input names contain the separator: (a, b_div_c) and (a_div_b, c)
        // both map to a_div_b_div_c. Must error, not overwrite.
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let a_div_b = Column::from(Series::new("a_div_b".into(), &[4.0_f64, 5.0, 6.0]));
        let b_div_c = Column::from(Series::new("b_div_c".into(), &[7.0_f64, 8.0, 9.0]));
        let c = Column::from(Series::new("c".into(), &[10.0_f64, 11.0, 12.0]));
        let df = DataFrame::new(3, vec![a, a_div_b, b_div_c, c]).unwrap();

        // fitted lexicographic: [a, a_div_b, b_div_c, c]
        let mut rf = RatioFeatures::new().columns(&["a", "a_div_b", "b_div_c", "c"]);
        let err = rf.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "generated-vs-generated name collision must error"
        );
        assert!(err.to_string().contains("a_div_b_div_c"));
    }

    #[test]
    fn test_ratio_duplicate_config_columns_deduped() {
        // Repeating a column in .columns() must not produce a self-ratio or
        // a spurious collision.
        let df = make_two_col_df();
        let mut rf = RatioFeatures::new().columns(&["a", "a", "b"]);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df.clone()).unwrap();

        assert_eq!(out.width(), 3, "deduped [a, b] must yield exactly a_div_b");
        assert!(out.column("a_div_b").is_ok());
        assert!(out.column("a_div_a").is_err(), "no self-ratios");

        // Same config with reciprocal must not hit a bogus collision either.
        let mut rf = RatioFeatures::new()
            .columns(&["a", "a", "b"])
            .include_reciprocal(true);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();
        assert_eq!(out.width(), 4);
        assert!(out.column("a_div_b").is_ok());
        assert!(out.column("b_div_a").is_ok());
    }

    #[test]
    fn test_ratio_zero_over_zero_epsilon_zero_is_nan() {
        let a = Column::from(Series::new("a".into(), &[0.0_f64, 1.0]));
        let b = Column::from(Series::new("b".into(), &[0.0_f64, 0.0]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new().epsilon(0.0);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        assert!(vals[0].unwrap().is_nan(), "0/0 must be NaN with epsilon=0");
        assert_eq!(vals[1].unwrap(), f64::INFINITY);
    }

    #[test]
    fn test_ratio_nan_divisor_propagates() {
        let a = Column::from(Series::new("a".into(), &[6.0_f64, 12.0, 18.0]));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, f64::NAN, 6.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        assert_relative_eq!(vals[0].unwrap(), 3.0, epsilon = 1e-9);
        assert!(vals[1].unwrap().is_nan(), "NaN divisor must propagate");
        assert_relative_eq!(vals[2].unwrap(), 3.0, epsilon = 1e-9);
    }

    #[test]
    fn test_ratio_inf_divisor_propagates() {
        let a = Column::from(Series::new("a".into(), &[6.0_f64, 12.0]));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, f64::INFINITY]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        assert_relative_eq!(vals[0].unwrap(), 3.0, epsilon = 1e-9);
        assert_eq!(vals[1].unwrap(), 0.0, "finite / Inf must be 0.0");
    }

    #[test]
    fn test_ratio_neg_divisor_in_floor_interval_keeps_sign() {
        // Sign-aware floor (CodeRabbit #114): divisors in (-epsilon, 0)
        // must stay negative so ratios keep their correct sign, and the
        // floor is never cancelled by a divisor of exactly -epsilon.
        let a = Column::from(Series::new("a".into(), &[1.0_f64, -1.0, 6.0]));
        let b = Column::from(Series::new("b".into(), &[-5e-13_f64, -5e-13, -1e-12]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let vals = ratio_values(&out, "a_div_b");
        // 1.0 / (-5e-13 - 1e-12) = 1.0 / -1.5e-12: negative and finite.
        assert!(
            vals[0].unwrap().is_sign_negative(),
            "positive / small-negative divisor must stay negative"
        );
        assert!(vals[0].unwrap().is_finite());
        // -1.0 / -1.5e-12: positive.
        assert!(vals[1].unwrap().is_sign_positive());
        // 6.0 / (-1e-12 - 1e-12) = 6.0 / -2e-12: no cancellation, finite.
        assert!(vals[2].unwrap().is_sign_negative());
        assert!(vals[2].unwrap().is_finite());
        assert_relative_eq!(vals[2].unwrap(), 6.0 / -2e-12, epsilon = 1e-6);
    }

    #[test]
    fn test_ratio_reciprocal_output_order() {
        // With include_reciprocal, b_div_a must come immediately after a_div_b.
        let a = Column::from(Series::new("a".into(), &[6.0_f64, 12.0, 18.0]));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, 3.0, 6.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new().include_reciprocal(true);
        rf.fit(df.clone()).unwrap();
        let out = rf.transform(df).unwrap();

        let names: Vec<&str> = out.get_column_names().iter().map(|s| s.as_str()).collect();
        assert_eq!(names, &["a", "b", "a_div_b", "b_div_a"]);
    }

    #[test]
    fn test_ratio_transform_missing_fitted_column_errors() {
        // Transform receives a frame that lacks a fitted column.
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();

        let only_a = DataFrame::new(3, vec![df.column("a").unwrap().clone()]).unwrap();
        let err = rf.transform(only_a).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "missing fitted column must error, not silently pass through"
        );
    }

    #[test]
    fn test_ratio_single_column_transform_missing_errors() {
        // The n < 2 pass-through must still verify the fitted column exists.
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![a]).unwrap();

        let mut rf = RatioFeatures::new().columns(&["a"]);
        rf.fit(df.clone()).unwrap();

        let other = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
        let other_df = DataFrame::new(3, vec![other]).unwrap();
        let err = rf.transform(other_df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "n < 2 path must still reject a missing fitted column"
        );
    }

    #[test]
    fn test_ratio_refit_resets_state() {
        let df = make_two_col_df();
        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();
        assert!(rf.transform(df.clone()).is_ok());

        // A failed re-fit must leave the transformer unfitted.
        let empty = DataFrame::empty();
        assert!(rf.fit(empty).is_err());
        let err = rf.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_ratio_epsilon_invalid_rejected() {
        let df = make_two_col_df();

        let mut rf = RatioFeatures::new().epsilon(f64::NAN);
        let err = rf.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));

        let mut rf = RatioFeatures::new().epsilon(f64::INFINITY);
        let err = rf.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));

        let mut rf = RatioFeatures::new().epsilon(-1.0);
        let err = rf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    /// #391: `fit` rejects a column set whose ratios exceed `max_terms`
    /// before generating any, counting reciprocals only when enabled, and
    /// output exactly at the budget is unchanged.
    #[test]
    fn test_fit_rejects_ratios_over_max_terms() {
        let df = make_three_col_df();
        // a_div_b, a_div_c, b_div_c: 3 ratios.
        let mut over = RatioFeatures::new().max_terms(2);
        let err = over.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("RatioFeatures: "), "{msg}");
        assert!(msg.contains("3 terms"), "{msg}");
        assert!(msg.contains("max_terms budget of 2"), "{msg}");
        assert!(!over.fitted && over.fitted_columns.is_empty());

        let mut exact = RatioFeatures::new().max_terms(3);
        exact.fit(df.clone()).unwrap();
        assert_eq!(exact.transform(df.clone()).unwrap().width(), 6);

        // Reciprocals double it to 6.
        let mut over = RatioFeatures::new().include_reciprocal(true).max_terms(5);
        let err = over.fit(df.clone()).unwrap_err().to_string();
        assert!(err.contains("6 terms"), "{err}");

        let mut exact = RatioFeatures::new().include_reciprocal(true).max_terms(6);
        exact.fit(df.clone()).unwrap();
        let mut default = RatioFeatures::new().include_reciprocal(true);
        default.fit(df.clone()).unwrap();
        assert_eq!(
            exact.transform(df.clone()).unwrap(),
            default.transform(df).unwrap()
        );
    }

    /// #391: `max_terms` can change after `fit`, so `transform` and
    /// `feature_names_out` check the budget again.
    #[test]
    fn test_transform_rejects_ratios_over_max_terms_after_fit() {
        let df = make_three_col_df();
        let mut rf = RatioFeatures::new().include_reciprocal(true);
        rf.fit(df.clone()).unwrap();
        let rf = rf.max_terms(5);
        let err = rf.transform(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        assert!(err.to_string().contains("6 terms"), "{err}");
        let names = ["a", "b", "c"].map(String::from);
        let err = rf.feature_names_out(&names).unwrap_err();
        assert!(err.to_string().contains("6 terms"), "{err}");
    }

    /// #281, #296: changing `columns`, `epsilon` or `include_reciprocal` after
    /// `fit` must clear the fitted state for both `transform` and
    /// `feature_names_out`, and a refit must apply the new configuration.
    #[test]
    fn test_ratio_reconfiguration_clears_fitted_state_and_allows_refit() {
        let df = make_three_col_df();
        let names: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();

        type Reconfig = fn(RatioFeatures) -> RatioFeatures;
        let reconfigs: [Reconfig; 3] = [
            |rf| rf.columns(&["a", "b"]),
            |rf| rf.epsilon(0.0),
            |rf| rf.include_reciprocal(true),
        ];

        for reconfig in reconfigs {
            let mut rf = RatioFeatures::new();
            rf.fit(df.clone()).unwrap();

            let mut rf = reconfig(rf);
            let err = rf.transform(df.clone()).unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");
            let err = rf.feature_names_out(&names).unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");

            rf.fit(df.clone()).unwrap();
            let mut fresh = reconfig(RatioFeatures::new());
            fresh.fit(df.clone()).unwrap();
            assert!(
                rf.transform(df.clone())
                    .unwrap()
                    .equals(&fresh.transform(df.clone()).unwrap())
            );
            assert_eq!(
                rf.feature_names_out(&names).unwrap(),
                fresh.feature_names_out(&names).unwrap()
            );
        }
    }

    /// Repeating an equivalent configuration is a no-op, so it must not force
    /// a refit. `fit` sorts and dedupes the column selection, making order and
    /// duplicates irrelevant.
    #[test]
    fn test_ratio_reconfiguration_noop_preserves_fitted_state() {
        let df = make_three_col_df();
        let names = ["a", "b", "c"].map(String::from);

        let mut rf = RatioFeatures::new().columns(&["a", "b"]);
        rf.fit(df.clone()).unwrap();
        let expected_df = rf.transform(df.clone()).unwrap();
        let expected_names = rf.feature_names_out(&names).unwrap();

        let rf = rf
            .columns(&["b", "a", "a"])
            .epsilon(1e-12)
            .include_reciprocal(false);
        assert!(rf.transform(df).unwrap().equals(&expected_df));
        assert_eq!(rf.feature_names_out(&names).unwrap(), expected_names);
    }

    #[test]
    fn test_ratio_reconfiguration_checks_epsilon_at_refit() {
        let df = make_two_col_df();
        let mut rf = RatioFeatures::new();
        rf.fit(df.clone()).unwrap();

        let mut rf = rf.epsilon(f64::NAN);
        let err = rf.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        let err = rf.fit(df).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(msg) if msg.contains("epsilon")),
            "{err}"
        );
    }

    /// #391: a wide frame of a single row is rejected at the default budget
    /// when `fit` resolves its columns, before any pair is generated.
    /// 1,415 columns make 1,000,405 pairs, just over one million.
    #[test]
    fn test_fit_rejects_wide_frame_at_default_budget() {
        let columns = (0..1_415)
            .map(|i| Column::from(Series::new(format!("c{i}").into(), &[1.0_f64])))
            .collect();
        let df = DataFrame::new(1, columns).unwrap();
        let mut tf = RatioFeatures::new();
        let err = tf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("1000405 terms"), "{msg}");
        assert!(msg.contains("max_terms budget of 1000000"), "{msg}");
    }
}
