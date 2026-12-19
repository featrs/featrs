//! Pairwise interaction feature generation.
//!
//! [`InteractionFeatures`] generates the element-wise product of every pair
//! of input columns, without the pure-power terms (`a²`, `b²`, …) or
//! higher-degree crosses (`a·b·c`) that [`PolynomialFeatures`] would
//! produce. It is a focused alternative to
//! `PolynomialFeatures::builder().degree(2).interaction_only(true).include_bias(false).build()`,
//! offered as a dedicated, more discoverable transformer.
//!
//! # Output semantics
//!
//! The original input columns are **preserved** and the new interaction
//! columns are **appended** in column order. For input columns
//! `[a, b, c]` (no self-products), the output columns are
//! `[a, b, c, a_x_b, a_x_c, b_x_c]`.
//!
//! When [`include_self_products`](InteractionFeaturesBuilder::include_self_products)
//! is enabled, pure-square terms are also emitted:
//! `[a, b, c, a_x_a, a_x_b, a_x_c, b_x_b, b_x_c, c_x_c]`.
//!
//! Pairs are generated in the **order the columns appear** in the fitted
//! column list (frame order for auto-discovered columns; the user-supplied
//! order for explicit columns) — no lexicographic reordering is applied.
//!
//! # Name collisions
//!
//! Generated names use the `_x_` separator (e.g. `a_x_b`).
//! [`fit`](Fit::fit) returns [`Error::InvalidInput`] if a generated name
//! matches an input column or another generated name. Rename the conflicting
//! columns before fitting. [`transform`](Transform::transform) also checks
//! for collisions against the input it receives.
//!
//! [`PolynomialFeatures`]: crate::preprocessing::polynomial_features::PolynomialFeatures

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{
    ensure_fitted, ensure_required_present, with_fresh_generated_names,
};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{
    DEFAULT_MAX_TERMS, check_generated_name_collisions, check_pair_budgets, check_term_finite,
    numeric_f64_columns, series_mul,
};
use polars::prelude::*;

/// Suffix inserted between the names of the two factor columns to form an
/// interaction column name (e.g. `a_x_b`).
const NAME_SEP: &str = "_x_";

/// Generate pairwise interaction features (`a·b`) without the full
/// polynomial expansion.
///
/// Stateful only in the sense that it remembers which columns to operate
/// on; no numeric parameters are learned. Implements [`Fit`] and
/// [`Transform`] on [`DataFrame`].
///
/// `n` fitted columns generate `n * (n - 1) / 2` interactions (`n * (n + 1) / 2`
/// with self products). `fit`, `transform` and `feature_names_out` reject more than
/// [`max_terms`](InteractionFeaturesBuilder::max_terms) of them with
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
/// use featrs::preprocessing::interaction_features::InteractionFeatures;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
/// let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
/// let df = DataFrame::new(3, vec![a, b])?;
///
/// let mut xf = InteractionFeatures::builder().build();
/// xf.fit(df.clone())?;
/// let out = xf.transform(df)?;
/// // a, b, a_x_b = [4.0, 10.0, 18.0]
/// assert_eq!(out.width(), 3);
/// assert_eq!(out.column("a_x_b")?.f64()?.get(1).unwrap(), 10.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InteractionFeatures {
    fitted: bool,
    /// Explicit column configuration. `None` means auto-discover at fit time.
    /// Never mutated by `fit`; discovered columns live in `fitted_columns`.
    columns: Option<Vec<String>>,
    /// Columns actually used by the last successful fit.
    fitted_columns: Vec<String>,
    include_self_products: bool,
    max_terms: usize,
}

impl InteractionFeatures {
    /// Create a new transformer with auto-discovered columns and
    /// `include_self_products = false`.
    ///
    /// Equivalent to
    /// [`InteractionFeatures::builder().build()`](InteractionFeaturesBuilder::build).
    pub fn new() -> Self {
        Self {
            fitted: false,
            columns: None,
            fitted_columns: vec![],
            include_self_products: false,
            max_terms: DEFAULT_MAX_TERMS,
        }
    }

    /// Begin builder configuration.
    ///
    /// # Example
    ///
    /// ```rust
    /// use featrs::preprocessing::interaction_features::InteractionFeatures;
    ///
    /// let _xf = InteractionFeatures::builder()
    ///     .columns(&["a", "b"])
    ///     .include_self_products(true)
    ///     .build();
    /// ```
    pub fn builder() -> InteractionFeaturesBuilder {
        InteractionFeaturesBuilder::default()
    }

    fn check_budgets(&self, columns: &[String]) -> Result<()> {
        check_pair_budgets(
            "InteractionFeatures",
            columns,
            NAME_SEP,
            self.include_self_products,
            1,
            self.max_terms,
        )
    }

    /// The source column names and generated name for each pair, in output order:
    /// `j > i`, or `j >= i` with self products.
    fn named_pairs<'a>(
        &'a self,
        columns: &'a [String],
    ) -> impl Iterator<Item = (&'a str, &'a str, String)> + 'a {
        let n = columns.len();
        (0..n)
            .flat_map(move |i| {
                let start = if self.include_self_products { i } else { i + 1 };
                (start..n).map(move |j| (i, j))
            })
            .map(|(i, j)| {
                let left = columns[i].as_str();
                let right = columns[j].as_str();
                (left, right, format!("{left}{NAME_SEP}{right}"))
            })
    }
}

impl Default for InteractionFeatures {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder for [`InteractionFeatures`].
///
/// Provides a more ergonomic way to configure interaction feature
/// generation, mirroring the [`PolynomialFeaturesBuilder`] pattern.
///
/// [`PolynomialFeaturesBuilder`]: crate::preprocessing::polynomial_features::PolynomialFeaturesBuilder
#[derive(Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InteractionFeaturesBuilder {
    columns: Option<Vec<String>>,
    include_self_products: bool,
    max_terms: Option<usize>,
}

impl InteractionFeaturesBuilder {
    /// Restrict interaction generation to the named columns.
    ///
    /// When omitted, [`build`](InteractionFeaturesBuilder::build) produces a
    /// transformer that auto-discovers all `Float64` columns at [`Fit`]
    /// time.
    ///
    /// Each column must exist in the frame passed to `fit` and have dtype
    /// `Float64`; otherwise `fit` returns
    /// [`Error::InvalidInput`]. An explicit empty slice is also rejected at
    /// `fit` rather than treated as auto-discovery. A repeated name is used
    /// once, at its first position, so it never pairs a column with itself.
    pub fn columns(mut self, cols: &[&str]) -> Self {
        self.columns = Some(cols.iter().map(|s| s.to_string()).collect());
        self
    }

    /// Whether to also emit pure-square terms (`a·a`, `b·b`, …).
    ///
    /// Default: `false` — only distinct pairs (`i < j`) are generated.
    pub fn include_self_products(mut self, value: bool) -> Self {
        self.include_self_products = value;
        self
    }

    /// The largest number of interaction columns that `fit` will accept
    /// (default [`DEFAULT_MAX_TERMS`]).
    ///
    /// A column selection that generates more is rejected with
    /// [`Error::InvalidInput`] before any interaction is generated. Raise the
    /// budget when the memory is available.
    pub fn max_terms(mut self, n: usize) -> Self {
        self.max_terms = Some(n);
        self
    }

    /// Build the [`InteractionFeatures`] instance.
    ///
    /// This never fails: invalid column selections surface at [`Fit`] time.
    pub fn build(self) -> InteractionFeatures {
        InteractionFeatures {
            fitted: false,
            columns: self.columns,
            fitted_columns: vec![],
            include_self_products: self.include_self_products,
            max_terms: self.max_terms.unwrap_or(DEFAULT_MAX_TERMS),
        }
    }
}

impl Fit<DataFrame> for InteractionFeatures {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset state first so a failed (re)fit cannot leave a stale column
        // plan or fitted flag behind.
        self.fitted = false;
        self.fitted_columns.clear();

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "InteractionFeatures.fit received an empty DataFrame (0 rows or 0 columns).".into(),
            ));
        }

        let resolved = match &self.columns {
            Some(cols) if cols.is_empty() => {
                return Err(Error::InvalidInput(
                    "InteractionFeatures.fit: an explicit empty column selection is not allowed; \
                     omit `columns` to auto-discover all Float64 columns."
                        .into(),
                ));
            }
            Some(cols) => {
                for col in cols {
                    let c = x.column(col.as_str()).map_err(|e| {
                        Error::InvalidInput(format!(
                            "InteractionFeatures.fit: column '{col}' not found. {e}"
                        ))
                    })?;
                    if c.dtype() != &DataType::Float64 {
                        return Err(Error::InvalidInput(format!(
                            "InteractionFeatures.fit: column '{col}' has dtype {}; expected Float64.",
                            c.dtype()
                        )));
                    }
                }
                // A repeated name would pair a column with itself; keep the
                // first occurrence so the user's order is preserved.
                let mut unique: Vec<String> = Vec::with_capacity(cols.len());
                for col in cols {
                    if !unique.contains(col) {
                        unique.push(col.clone());
                    }
                }
                unique
            }
            None => {
                let discovered = numeric_f64_columns(&x);
                if discovered.is_empty() {
                    let all_types: Vec<String> = x
                        .get_column_names()
                        .iter()
                        .filter_map(|n| x.column(n).ok().map(|c| format!("'{n}' ({})", c.dtype())))
                        .collect();
                    return Err(Error::InvalidInput(format!(
                        "InteractionFeatures: no Float64 columns found. This transformer only \
                         operates on f64 columns. Available columns: [{}]. Cast non-f64 columns \
                         before fitting.",
                        all_types.join(", ")
                    )));
                }
                discovered
            }
        };

        self.check_budgets(&resolved)?;
        check_generated_name_collisions(
            &x,
            self.named_pairs(&resolved).map(|(_, _, name)| name),
            "InteractionFeatures.fit",
        )?;
        self.fitted_columns = resolved;
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for InteractionFeatures {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "InteractionFeatures has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }

        let mut out = x.clone();
        let who = "InteractionFeatures";

        // Check every fitted column up front: a selection that generates no
        // pairs (such as a single column) never looks one up below.
        for col in &self.fitted_columns {
            out.column(col.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "{who}.transform: column '{col}' not found. The transformer was \
                     fitted on columns: {:?}. {e}",
                    self.fitted_columns
                ))
            })?;
        }

        self.check_budgets(&self.fitted_columns)?;
        check_generated_name_collisions(
            &out,
            self.named_pairs(&self.fitted_columns)
                .map(|(_, _, name)| name),
            "InteractionFeatures.transform",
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
                .as_materialized_series()
                .clone();
            let s_j = out
                .column(name_j)
                .map_err(|e| {
                    Error::InvalidInput(format!(
                        "{who}.transform: column '{name_j}' not found. The transformer was \
                         fitted on columns: {:?}. {e}",
                        self.fitted_columns
                    ))
                })?
                .as_materialized_series()
                .clone();

            let product = series_mul(&s_i, &s_j, who)?;
            check_term_finite(&product, &[&s_i, &s_j], who, out_name.as_str())?;

            let mut product = product;
            product.rename(out_name.as_str().into());

            out.with_column(product.into())
                .map_err(|e| Error::Computation(format!("{who}.transform: {e}")))?;
        }

        Ok(out)
    }
}

impl FeatureNamesOut for InteractionFeatures {
    /// The input columns plus each generated `_x_` interaction, in pair order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "InteractionFeatures")?;
        ensure_required_present(input_columns, &self.fitted_columns, "InteractionFeatures")?;
        self.check_budgets(&self.fitted_columns)?;
        let generated: Vec<String> = self
            .named_pairs(&self.fitted_columns)
            .map(|(_, _, name)| name)
            .collect();
        with_fresh_generated_names(input_columns, generated, "InteractionFeatures")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_two_col_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
        DataFrame::new(3, vec![a, b]).unwrap()
    }

    fn make_three_col_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
        let c = Column::from(Series::new("c".into(), &[7.0_f64, 8.0, 9.0]));
        DataFrame::new(3, vec![a, b, c]).unwrap()
    }

    #[test]
    fn rejects_excessive_generated_name_bytes() {
        crate::util::assert_generated_name_budget(
            InteractionFeatures::default(),
            |model, names| {
                model.fitted = true;
                model.fitted_columns = names;
            },
        );
    }

    #[test]
    fn test_interaction_two_columns_default() {
        let df = make_two_col_df();
        let mut xf = InteractionFeatures::builder().build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        // originals: a, b  + new: a_x_b
        assert_eq!(out.width(), 3);
        assert_eq!(out.height(), 3);

        let prod = out.column("a_x_b").unwrap().f64().unwrap();
        assert_eq!(prod.get(0).unwrap(), 4.0);
        assert_eq!(prod.get(1).unwrap(), 10.0);
        assert_eq!(prod.get(2).unwrap(), 18.0);
    }

    #[test]
    fn test_interaction_repeated_column_is_not_a_self_product() {
        let df = make_two_col_df();
        let mut xf = InteractionFeatures::builder().columns(&["a", "a"]).build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();
        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|n| n.to_string())
            .collect();
        assert_eq!(names, ["a", "b"]);
    }

    #[test]
    fn test_interaction_transform_rejects_missing_column_without_pairs() {
        let df = make_two_col_df();
        let mut xf = InteractionFeatures::builder().columns(&["a", "a"]).build();
        xf.fit(df.clone()).unwrap();
        let without_a = df.drop("a").unwrap();
        let err = xf.transform(without_a).unwrap_err();
        match err {
            Error::InvalidInput(msg) => assert!(msg.contains("column 'a' not found"), "{msg}"),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_interaction_repeated_column_keeps_first_seen_order() {
        let df = make_three_col_df();
        let mut xf = InteractionFeatures::builder()
            .columns(&["b", "a", "b"])
            .build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();
        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|n| n.to_string())
            .collect();
        assert_eq!(names, ["a", "b", "c", "b_x_a"]);
    }

    #[test]
    fn test_interaction_repeated_column_with_self_products() {
        let df = make_two_col_df();
        let mut xf = InteractionFeatures::builder()
            .columns(&["a", "a", "b"])
            .include_self_products(true)
            .build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();
        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|n| n.to_string())
            .collect();
        assert_eq!(names, ["a", "b", "a_x_a", "a_x_b", "b_x_b"]);
    }

    #[test]
    fn test_interaction_include_self_products() {
        let df = make_two_col_df();
        let mut xf = InteractionFeatures::builder()
            .include_self_products(true)
            .build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        // a, b, a_x_a, a_x_b, b_x_b
        assert_eq!(out.width(), 5);

        let aa = out.column("a_x_a").unwrap().f64().unwrap();
        assert_eq!(aa.get(0).unwrap(), 1.0);
        assert_eq!(aa.get(1).unwrap(), 4.0);
        assert_eq!(aa.get(2).unwrap(), 9.0);

        let bb = out.column("b_x_b").unwrap().f64().unwrap();
        assert_eq!(bb.get(0).unwrap(), 16.0);
        assert_eq!(bb.get(1).unwrap(), 25.0);
        assert_eq!(bb.get(2).unwrap(), 36.0);

        // a_x_b still present
        assert!(out.column("a_x_b").is_ok());
    }

    #[test]
    fn test_interaction_three_columns_three_pairs() {
        let df = make_three_col_df();
        let mut xf = InteractionFeatures::builder().build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        // a, b, c  +  a_x_b, a_x_c, b_x_c
        assert_eq!(out.width(), 6);
        assert!(out.column("a_x_b").is_ok());
        assert!(out.column("a_x_c").is_ok());
        assert!(out.column("b_x_c").is_ok());
        // no self products
        assert!(out.column("a_x_a").is_err());
    }

    #[test]
    fn test_interaction_single_column_no_new_cols() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![a]).unwrap();

        let mut xf = InteractionFeatures::builder().build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        // kept originals; no pairs generated
        assert_eq!(out.width(), 1);
        assert_eq!(out.height(), 3);
    }

    #[test]
    fn test_interaction_single_column_self_products() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![a]).unwrap();

        let mut xf = InteractionFeatures::builder()
            .include_self_products(true)
            .build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        // a, a_x_a
        assert_eq!(out.width(), 2);
        let aa = out.column("a_x_a").unwrap().f64().unwrap();
        assert_eq!(aa.get(0).unwrap(), 1.0);
        assert_eq!(aa.get(1).unwrap(), 4.0);
        assert_eq!(aa.get(2).unwrap(), 9.0);
    }

    #[test]
    fn test_interaction_null_propagation() {
        let a = Column::from(Series::new("a".into(), &[Some(1.0_f64), None, Some(3.0)]));
        let b = Column::from(Series::new("b".into(), &[Some(4.0_f64), Some(5.0), None]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut xf = InteractionFeatures::builder().build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        let prod = out.column("a_x_b").unwrap().f64().unwrap();
        assert_eq!(prod.get(0).unwrap(), 4.0);
        assert!(prod.get(1).is_none()); // a null
        assert!(prod.get(2).is_none()); // b null
    }

    #[test]
    fn test_interaction_nan_propagation() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, f64::NAN, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut xf = InteractionFeatures::builder().build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        let prod = out.column("a_x_b").unwrap().f64().unwrap();
        assert_eq!(prod.get(0).unwrap(), 4.0);
        assert!(prod.get(1).unwrap().is_nan());
        assert_eq!(prod.get(2).unwrap(), 18.0);
    }

    #[test]
    fn test_interaction_not_fitted_error() {
        let df = make_two_col_df();
        let xf = InteractionFeatures::builder().build();
        let err = xf.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_interaction_auto_discovery_all_f64() {
        let df = make_two_col_df();
        let mut xf = InteractionFeatures::builder().build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();
        // auto-discovered a, b → one pair
        assert_eq!(out.width(), 3);
    }

    #[test]
    fn test_interaction_auto_discovery_skips_non_f64() {
        // mixed dtypes: only f64 columns participate
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let cat = Column::from(Series::new("cat".into(), &["x", "y", "z"]));
        let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
        let df = DataFrame::new(3, vec![a, cat, b]).unwrap();

        let mut xf = InteractionFeatures::builder().build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        // a, cat, b  +  a_x_b   (cat skipped)
        assert_eq!(out.width(), 4);
        assert!(out.column("a_x_b").is_ok());
    }

    #[test]
    fn test_interaction_auto_discovery_no_f64_errors() {
        let cat = Column::from(Series::new("cat".into(), &["x", "y", "z"]));
        let df = DataFrame::new(3, vec![cat]).unwrap();

        let mut xf = InteractionFeatures::builder().build();
        let err = xf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_interaction_explicit_columns() {
        let df = make_three_col_df();
        let mut xf = InteractionFeatures::builder().columns(&["a", "c"]).build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        // a, b, c  +  a_x_c   (b not selected)
        assert_eq!(out.width(), 4);
        assert!(out.column("a_x_c").is_ok());
        assert!(out.column("a_x_b").is_err());
    }

    #[test]
    fn test_interaction_explicit_missing_column_errors() {
        let df = make_two_col_df();
        let mut xf = InteractionFeatures::builder()
            .columns(&["a", "missing"])
            .build();
        let err = xf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_interaction_explicit_non_f64_column_errors() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let cat = Column::from(Series::new("cat".into(), &["x", "y", "z"]));
        let df = DataFrame::new(3, vec![a, cat]).unwrap();

        let mut xf = InteractionFeatures::builder()
            .columns(&["a", "cat"])
            .build();
        let err = xf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_interaction_empty_dataframe_rejected() {
        let df = DataFrame::empty();
        let mut xf = InteractionFeatures::builder().build();
        let err = xf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_interaction_zero_column_propagates() {
        // products involving an all-zero column are all zeros
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let z = Column::from(Series::new("z".into(), &[0.0_f64, 0.0, 0.0]));
        let df = DataFrame::new(3, vec![a, z]).unwrap();

        let mut xf = InteractionFeatures::builder().build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        let prod = out.column("a_x_z").unwrap().f64().unwrap();
        assert_eq!(prod.get(0).unwrap(), 0.0);
        assert_eq!(prod.get(1).unwrap(), 0.0);
        assert_eq!(prod.get(2).unwrap(), 0.0);
    }

    #[test]
    fn test_interaction_column_order_preserved() {
        // explicit column order [b, a] → pair name b_x_a, not a_x_b
        let df = make_two_col_df();
        let mut xf = InteractionFeatures::builder().columns(&["b", "a"]).build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();

        assert!(out.column("b_x_a").is_ok());
        assert!(out.column("a_x_b").is_err());
    }

    #[test]
    fn test_default_equals_new() {
        let d = InteractionFeatures::default();
        let n = InteractionFeatures::new();
        assert_eq!(d.columns, n.columns);
        assert_eq!(d.fitted_columns, n.fitted_columns);
        assert_eq!(d.include_self_products, n.include_self_products);
        assert_eq!(d.fitted, n.fitted);
    }

    #[test]
    fn test_interaction_fit_rejects_input_name_collision() {
        let clean = make_two_col_df();
        let mut colliding = clean.clone();
        colliding
            .with_column(Series::new("a_x_b".into(), &[7.0_f64, 8.0, 9.0]).into())
            .unwrap();

        let mut xf = InteractionFeatures::builder().columns(&["a", "b"]).build();
        xf.fit(clean.clone()).unwrap();
        let err = xf.fit(colliding).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(msg) if msg.contains("InteractionFeatures.fit: generated column 'a_x_b'"))
        );
        assert!(matches!(xf.transform(clean), Err(Error::NotFitted(_))));
    }

    #[test]
    fn test_interaction_fit_rejects_self_product_name_collision() {
        let mut df = make_two_col_df();
        df.with_column(Series::new("a_x_a".into(), ["u", "v", "w"]).into())
            .unwrap();

        InteractionFeatures::new().fit(df.clone()).unwrap();
        let err = InteractionFeatures::builder()
            .include_self_products(true)
            .build()
            .fit(df)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(msg) if msg.contains("'a_x_a'")));
    }

    #[test]
    fn test_interaction_transform_rejects_input_name_collision() {
        // Input already contains a column literally named a_x_b.
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
        let clash = Column::from(Series::new("a_x_b".into(), &[7.0_f64, 8.0, 9.0]));
        let df = DataFrame::new(3, vec![a, b, clash]).unwrap();

        let mut xf = InteractionFeatures::builder().columns(&["a", "b"]).build();
        xf.fit(make_two_col_df()).unwrap();
        let err = xf.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "collision with an existing column must error, not overwrite"
        );
        assert!(err.to_string().contains("a_x_b"));
    }

    #[test]
    fn test_interaction_separator_in_names_still_generates() {
        // Column names containing the separator produce distinct names here;
        // this is the non-colliding separator case.
        let p = Column::from(Series::new("p".into(), &[1.0_f64, 2.0, 3.0]));
        let q_x_r = Column::from(Series::new("q_x_r".into(), &[4.0_f64, 5.0, 6.0]));
        let r = Column::from(Series::new("r".into(), &[7.0_f64, 8.0, 9.0]));
        let df = DataFrame::new(3, vec![p, q_x_r, r]).unwrap();

        // fitted order: [p, q_x_r, r]
        // pairs: (p, q_x_r) -> p_x_q_x_r, (p, r) -> p_x_r,
        //        (q_x_r, r) -> q_x_r_x_r
        let mut xf = InteractionFeatures::builder().build();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();
        assert!(out.column("p_x_q_x_r").is_ok());
        assert!(out.column("p_x_r").is_ok());
        assert!(out.column("q_x_r_x_r").is_ok());
    }

    #[test]
    fn test_interaction_fit_rejects_generated_name_collision() {
        // Two distinct pairs produce the same generated name because the
        // input names contain the separator: (a, b_x_c) and (a_x_b, c)
        // both generate "a_x_b_x_c".
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
        let b_x_c = Column::from(Series::new("b_x_c".into(), &[4.0_f64, 5.0, 6.0]));
        let a_x_b = Column::from(Series::new("a_x_b".into(), &[7.0_f64, 8.0, 9.0]));
        let c = Column::from(Series::new("c".into(), &[10.0_f64, 11.0, 12.0]));
        let df = DataFrame::new(3, vec![a, b_x_c, a_x_b, c]).unwrap();

        let mut xf = InteractionFeatures::builder().build();
        let err = xf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        assert!(err.to_string().contains("a_x_b_x_c"));
    }

    #[test]
    fn test_interaction_explicit_empty_selection_rejected() {
        let df = make_two_col_df();
        let mut xf = InteractionFeatures::builder().columns(&[]).build();
        let err = xf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        assert!(err.to_string().contains("empty column selection"));
    }

    /// #391: `fit` rejects a column selection that generates more than
    /// `max_terms` interactions before generating any, and one exactly at the
    /// budget is unchanged.
    #[test]
    fn test_fit_rejects_pairs_over_max_terms() {
        let df = make_three_col_df();
        // a_x_b, a_x_c, b_x_c: 3 pairs.
        let mut over = InteractionFeatures::builder().max_terms(2).build();
        let err = over.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("InteractionFeatures: "), "{msg}");
        assert!(msg.contains("3 terms"), "{msg}");
        assert!(msg.contains("max_terms budget of 2"), "{msg}");
        assert!(!over.fitted && over.fitted_columns.is_empty());

        // Self products add a_x_a, b_x_b, c_x_c: 6 pairs.
        let mut over = InteractionFeatures::builder()
            .include_self_products(true)
            .max_terms(5)
            .build();
        let err = over.fit(df.clone()).unwrap_err().to_string();
        assert!(err.contains("6 terms"), "{err}");

        let mut exact = InteractionFeatures::builder()
            .include_self_products(true)
            .max_terms(6)
            .build();
        exact.fit(df.clone()).unwrap();
        let mut default = InteractionFeatures::builder()
            .include_self_products(true)
            .build();
        default.fit(df.clone()).unwrap();
        assert_eq!(
            exact.transform(df.clone()).unwrap(),
            default.transform(df).unwrap()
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
        let mut tf = InteractionFeatures::new();
        let err = tf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("1000405 terms"), "{msg}");
        assert!(msg.contains("max_terms budget of 1000000"), "{msg}");
    }

    /// Regression for #554: a finite product that overflows is refused with
    /// the generated column and both inputs named.
    #[test]
    fn test_interaction_overflow_is_rejected() {
        let a = Column::from(Series::new("a".into(), &[2e154_f64, 3e154]));
        let b = Column::from(Series::new("b".into(), &[2e154_f64, 3e154]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();
        let mut xf = InteractionFeatures::new();
        xf.fit(df.clone()).unwrap();
        match xf.transform(df) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("'a_x_b'"), "names the term: {msg}");
                assert!(msg.contains("'a' = 2e154"), "{msg}");
                assert!(msg.contains("'b' = 2e154"), "{msg}");
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    /// Columns whose chunk boundaries differ (a frame concatenated without
    /// rechunking) still report the first overflowing row, past NaN rows.
    #[test]
    fn test_overflow_with_misaligned_chunks() {
        let mut a = Series::new("a".into(), &[1.0_f64, f64::NAN]);
        a.append(&Series::new("a".into(), &[f64::NAN, 2e154, 1.0]))
            .unwrap();
        let mut b = Series::new("b".into(), &[1.0_f64]);
        b.append(&Series::new("b".into(), &[f64::NAN, 1.0]))
            .unwrap();
        b.append(&Series::new("b".into(), &[2e154_f64, f64::NAN]))
            .unwrap();
        assert_eq!((a.n_chunks(), b.n_chunks()), (2, 3));
        let df = DataFrame::new(5, vec![Column::from(a), Column::from(b)]).unwrap();
        let mut xf = InteractionFeatures::new();
        xf.fit(df.clone()).unwrap();
        match xf.transform(df) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("term 'a_x_b' overflows at row 3"), "{msg}");
                assert!(msg.contains("('a' = 2e154, 'b' = 2e154)"), "{msg}");
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    /// A self product names its one column once (#554 review).
    #[test]
    fn test_self_product_overflow_names_column_once() {
        let a = Column::from(Series::new("a".into(), &[1.0_f64, 2e154]));
        let df = DataFrame::new(2, vec![a]).unwrap();
        let mut xf = InteractionFeatures::builder()
            .columns(&["a"])
            .include_self_products(true)
            .build();
        xf.fit(df.clone()).unwrap();
        match xf.transform(df) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("term 'a_x_a' overflows at row 1"), "{msg}");
                assert!(
                    msg.contains("finite input ('a' = 2e154) gives inf"),
                    "{msg}"
                );
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    /// Infinite or NaN input still multiplies through as before.
    #[test]
    fn test_interaction_non_finite_input_passes_through() {
        let a = Column::from(Series::new("a".into(), &[f64::INFINITY, f64::NAN, 1e150]));
        let b = Column::from(Series::new("b".into(), &[2.0_f64, 2.0, 1e150]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();
        let mut xf = InteractionFeatures::new();
        xf.fit(df.clone()).unwrap();
        let out = xf.transform(df).unwrap();
        let p: Vec<f64> = out
            .column("a_x_b")
            .unwrap()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        assert_eq!(p[0], f64::INFINITY);
        assert!(p[1].is_nan());
        assert!(p[2].is_finite() && p[2] > 9.9e299, "got {}", p[2]);
    }
}
