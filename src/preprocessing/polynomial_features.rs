//! Polynomial feature generation.
//!
//! [`PolynomialFeatures`] generates all polynomial combinations of the
//! input features up to a specified degree. Analogous to
//! `sklearn.preprocessing.PolynomialFeatures`.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_fitted, ensure_required_present};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{
    DEFAULT_MAX_TERMS, check_generated_name_bytes, check_term_count, check_term_finite,
    require_f64_columns, series_mul, series_pow,
};
use polars::prelude::*;
use std::collections::HashSet;

const BIAS_NAME: &str = "bias";
const NAME_SEP: &str = "_";
const INTERACTION_SUFFIX: &str = "_inter";
const POWER_SEP: &str = "^";

/// Generate polynomial and interaction features.
///
/// Creates new features that are polynomial combinations of the original
/// features. For example, with `degree=2` and inputs `[a, b]`, the output
/// includes `[a, b, a², a·b, b²]` plus an optional bias term.
///
/// A generated column is named after its factors in input column order, each
/// followed by `^{exponent}` above 1, and ends in `_inter` when it has more
/// than one factor: `a^2`, `a_b_inter`, `a^2_b_inter`. Every degree is
/// supported, with or without `interaction_only`.
///
/// Only the `Float64` columns seen at fit are expanded. Every other column
/// (an identifier, a label, or a column that only appears at transform) is
/// preserved unchanged in the output, after the generated features.
/// `transform` rejects a fitted column that arrives with another dtype with
/// [`Error::InvalidInput`], whatever the degree.
///
/// The number of generated terms grows as a power of the input column count
/// (`C(n + degree, degree) - 1`, or the sum of `C(n, k)` for `k` up to
/// `degree` with `interaction_only`). `fit`, `transform` and
/// `feature_names_out` reject a configuration that generates more than
/// [`max_terms`](Self::max_terms) terms with [`Error::InvalidInput`] before
/// generating any of them. The bias and pass-through columns do not count
/// toward the term limit. Generated names, including the bias when enabled,
/// must also fit within 256 MiB of UTF-8 text before any names are formatted.
/// Intermediate copies and collection overhead can raise peak memory use
/// above this limit.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::polynomial_features::PolynomialFeatures;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
/// let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
/// let df = DataFrame::new(3, vec![a, b])?;
///
/// let mut pf = PolynomialFeatures::new(2)?
///     .include_bias(true)
///     .interaction_only(false);
/// pf.fit(df.clone())?;
/// let result = pf.transform(df)?;
/// assert_eq!(result.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PolynomialFeatures {
    fitted: bool,
    degree: usize,
    interaction_only: bool,
    include_bias: bool,
    max_terms: usize,
    input_columns: Option<Vec<String>>,
}

impl PolynomialFeatures {
    /// Create a new `PolynomialFeatures` with the given maximum degree.
    ///
    /// Returns [`Error::InvalidInput`] if `degree` is `0`.
    pub fn new(degree: usize) -> Result<Self> {
        if degree == 0 {
            return Err(Error::InvalidInput(format!(
                "PolynomialFeatures::new: degree must be >= 1, got {degree}"
            )));
        }
        Ok(Self {
            fitted: false,
            degree,
            interaction_only: false,
            include_bias: true,
            max_terms: DEFAULT_MAX_TERMS,
            input_columns: None,
        })
    }

    /// Create a builder for more ergonomic configuration.
    ///
    /// # Example
    ///
    /// ```rust
    /// use featrs::preprocessing::polynomial_features::PolynomialFeatures;
    ///
    /// let _pf = PolynomialFeatures::builder()
    ///     .degree(3)
    ///     .include_bias(false)
    ///     .interaction_only(true)
    ///     .build()?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn builder() -> PolynomialFeaturesBuilder {
        PolynomialFeaturesBuilder::default()
    }

    /// Discard the column plan from the previous fit.
    fn reset_fit(&mut self) {
        self.fitted = false;
        self.input_columns = None;
    }

    /// Whether to include only interaction features (`a·b`, `a·b·c`, ...)
    /// and exclude pure powers (`a²`, `a³`, ...). The original degree-1
    /// features are retained. Default: `false`.
    ///
    /// Changing this value clears any fitted state.
    pub fn interaction_only(mut self, value: bool) -> Self {
        if self.interaction_only != value {
            self.interaction_only = value;
            self.reset_fit();
        }
        self
    }

    /// Whether to include a bias column (all ones). Default: `true`.
    ///
    /// Changing this value clears any fitted state.
    pub fn include_bias(mut self, value: bool) -> Self {
        if self.include_bias != value {
            self.include_bias = value;
            self.reset_fit();
        }
        self
    }

    /// The largest number of generated terms that `fit`, `transform` and
    /// `feature_names_out` will produce (default [`DEFAULT_MAX_TERMS`]).
    ///
    /// A configuration that generates more is rejected with
    /// [`Error::InvalidInput`] before any term is generated. Raise the budget
    /// when the memory is available.
    pub fn max_terms(mut self, n: usize) -> Self {
        self.max_terms = n;
        self
    }

    /// The number of terms `for_each_term` visits, or `None` when it
    /// overflows `usize`.
    fn term_count(n_features: usize, degree: usize, interaction_only: bool) -> Option<usize> {
        let n = n_features as u128;
        if interaction_only {
            // The sum of C(n, k) for k = 1..=min(degree, n). Each C(n, k - 1)
            // fits in usize when it is multiplied, so the product fits in u128,
            // and C(n, k - 1) * (n - k + 1) is exactly k * C(n, k).
            let mut binom: u128 = 1;
            let mut total: usize = 0;
            for k in 1..=degree.min(n_features) as u128 {
                binom = binom * (n - k + 1) / k;
                total = total.checked_add(usize::try_from(binom).ok()?)?;
            }
            Some(total)
        } else {
            // Every power vector with a total degree in 1..=degree:
            // C(n + degree, degree) - 1, computed as C(m, k) with the smaller
            // k = min(n, degree). C(m, i) grows with i for i <= m / 2, so an
            // intermediate value over usize means the result is over too.
            let m = n + degree as u128;
            let mut binom: u128 = 1;
            for i in 1..=n_features.min(degree) as u128 {
                binom = binom.checked_mul(m - i + 1)? / i;
                usize::try_from(binom).ok()?;
            }
            usize::try_from(binom - 1).ok()
        }
    }

    /// Reject a configuration over the `max_terms` budget before any term is
    /// generated.
    fn check_term_budget(&self, n_features: usize) -> Result<()> {
        // A deserialized plan can bypass both construction and fit.
        if n_features == 0 || self.degree == 0 {
            return Err(Error::InvalidInput(format!(
                "PolynomialFeatures: invalid plan with {n_features} columns, degree {} and interaction_only={}.",
                self.degree, self.interaction_only
            )));
        }
        check_term_count(
            "PolynomialFeatures",
            Self::term_count(n_features, self.degree, self.interaction_only),
            self.max_terms,
        )
    }

    fn term_suffix(factors: &[(usize, usize)]) -> &'static str {
        if factors.len() > 1 {
            INTERACTION_SUFFIX
        } else {
            ""
        }
    }

    /// The bytes `^{exponent}` adds after a factor's name: none for `1`.
    fn exponent_bytes(exponent: usize) -> usize {
        if exponent > 1 {
            POWER_SEP.len() + exponent.ilog10() as usize + 1
        } else {
            0
        }
    }

    /// Name a nonempty term from its factors, in input column order: each
    /// factor is its column name, followed by `^{exponent}` above 1.
    fn term_name(factors: &[(usize, usize)], input_columns: &[String]) -> String {
        let mut name = String::new();
        for (i, &(index, exponent)) in factors.iter().enumerate() {
            if i != 0 {
                name.push_str(NAME_SEP);
            }
            name.push_str(&input_columns[index]);
            if exponent > 1 {
                name.push_str(POWER_SEP);
                name.push_str(&exponent.to_string());
            }
        }
        name.push_str(Self::term_suffix(factors));
        name
    }

    /// Count the same UTF-8 bytes as `term_name` without formatting the term.
    fn term_name_bytes(factors: &[(usize, usize)], columns: &[String]) -> Option<usize> {
        let separators = factors.len().checked_sub(1)?.checked_mul(NAME_SEP.len())?;
        let overhead = separators.checked_add(Self::term_suffix(factors).len())?;
        factors
            .iter()
            .try_fold(overhead, |bytes, &(index, exponent)| {
                bytes
                    .checked_add(columns[index].len())?
                    .checked_add(Self::exponent_bytes(exponent))
            })
    }

    fn check_name_budget(&self, columns: &[String]) -> Result<()> {
        let mut total = if self.include_bias {
            BIAS_NAME.len()
        } else {
            0
        };
        self.for_each_planned_term(columns.len(), |factors| {
            let bytes = Self::term_name_bytes(factors, columns).and_then(|n| total.checked_add(n));
            total = check_generated_name_bytes("PolynomialFeatures", bytes)?;
            Ok(())
        })
    }

    /// Visit every term of the fitted plan in output order.
    fn for_each_planned_term(
        &self,
        n_features: usize,
        visit: impl FnMut(&[(usize, usize)]) -> Result<()>,
    ) -> Result<()> {
        Self::for_each_term(n_features, self.degree, self.interaction_only, visit)
    }

    /// Visit each term as a slice of (column index, exponent) pairs.
    ///
    /// Without `interaction_only` the order is total degree first, then
    /// ascending lexicographic order of the corresponding dense powers. With
    /// it, each subset size is visited in turn, with the largest index chosen
    /// first. Both modes present factors in ascending column order.
    fn for_each_term(
        n_features: usize,
        degree: usize,
        interaction_only: bool,
        mut visit: impl FnMut(&[(usize, usize)]) -> Result<()>,
    ) -> Result<()> {
        if n_features == 0 {
            return Ok(());
        }

        // The checked term cap also bounds factor visits: a k-way interaction
        // implies all 2^k - 1 nonempty subsets are counted, so k is at most
        // log2(max_terms + 1).
        if interaction_only {
            fn combinations(
                factors: &mut [(usize, usize)],
                end: usize,
                remaining: usize,
                visit: &mut impl FnMut(&[(usize, usize)]) -> Result<()>,
            ) -> Result<()> {
                if remaining == 0 {
                    return visit(factors);
                }
                for index in remaining - 1..end {
                    factors[remaining - 1] = (index, 1);
                    combinations(factors, index, remaining - 1, visit)?;
                }
                Ok(())
            }

            let mut factors = Vec::new();
            for size in 1..=degree.min(n_features) {
                factors.push((0, 1));
                combinations(&mut factors, n_features, size, &mut visit)?;
            }
            return Ok(());
        }

        let last = n_features - 1;
        let mut factors = Vec::new();
        for total in 1..=degree {
            factors.clear();
            factors.push((last, total));
            while let Some(&(index, exponent)) = factors.last() {
                visit(&factors)?;
                // Move one power from the rightmost occupied column to the
                // column immediately before it. Put any remaining powers from
                // that column at the last index to get the next dense vector.
                if index == 0 {
                    break;
                }
                factors.pop();
                let prev = index - 1;
                if let Some((column, power)) = factors.last_mut()
                    && *column == prev
                {
                    *power += 1;
                } else {
                    factors.push((prev, 1));
                }
                if exponent > 1 {
                    factors.push((last, exponent - 1));
                }
            }
        }
        Ok(())
    }

    /// Every power vector `for_each_term` visits, collected.
    #[cfg(test)]
    fn generate_powers(
        n_features: usize,
        degree: usize,
        interaction_only: bool,
    ) -> Vec<Vec<usize>> {
        let mut result = Vec::new();
        Self::for_each_term(n_features, degree, interaction_only, |factors| {
            let mut power = vec![0; n_features];
            for &(index, exponent) in factors {
                power[index] = exponent;
            }
            result.push(power);
            Ok(())
        })
        .expect("collecting powers cannot fail");
        result
    }
}

/// Builder for [`PolynomialFeatures`].
///
/// Provides a more ergonomic way to configure polynomial feature generation.
/// Every setting except `degree` defaults to the value
/// [`PolynomialFeatures::new`] uses.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PolynomialFeaturesBuilder {
    degree: Option<usize>,
    interaction_only: bool,
    include_bias: bool,
    max_terms: Option<usize>,
}

impl Default for PolynomialFeaturesBuilder {
    fn default() -> Self {
        Self {
            degree: None,
            interaction_only: false,
            include_bias: true,
            max_terms: None,
        }
    }
}

impl PolynomialFeaturesBuilder {
    /// Set the maximum degree of polynomial features. Required.
    ///
    /// `degree == 0` is rejected at [`build`](PolynomialFeaturesBuilder::build) time.
    pub fn degree(mut self, degree: usize) -> Self {
        self.degree = Some(degree);
        self
    }

    /// Only include interaction terms (exclude pure powers). Default: `false`.
    pub fn interaction_only(mut self, value: bool) -> Self {
        self.interaction_only = value;
        self
    }

    /// Include a bias (intercept) column. Default: `true`.
    pub fn include_bias(mut self, value: bool) -> Self {
        self.include_bias = value;
        self
    }

    /// The largest number of generated terms (default
    /// [`DEFAULT_MAX_TERMS`]). See [`PolynomialFeatures::max_terms`].
    pub fn max_terms(mut self, n: usize) -> Self {
        self.max_terms = Some(n);
        self
    }

    /// Build the `PolynomialFeatures` instance.
    ///
    /// Returns [`Error::InvalidInput`] if `degree` was not set or is `0`.
    pub fn build(self) -> Result<PolynomialFeatures> {
        let degree = self.degree.ok_or_else(|| {
            Error::InvalidInput(
                "PolynomialFeaturesBuilder: degree is required. Call .degree(n) before .build()."
                    .into(),
            )
        })?;
        if degree == 0 {
            return Err(Error::InvalidInput(
                "PolynomialFeaturesBuilder: degree must be >= 1, got 0".into(),
            ));
        }
        Ok(PolynomialFeatures {
            fitted: false,
            degree,
            interaction_only: self.interaction_only,
            include_bias: self.include_bias,
            max_terms: self.max_terms.unwrap_or(DEFAULT_MAX_TERMS),
            input_columns: None,
        })
    }
}

impl Default for PolynomialFeatures {
    fn default() -> Self {
        // `new(2)` always succeeds; construct directly to avoid unwrapping a
        // `Result` in `Default::default`.
        Self {
            fitted: false,
            degree: 2,
            interaction_only: false,
            include_bias: true,
            max_terms: DEFAULT_MAX_TERMS,
            input_columns: None,
        }
    }
}

impl Fit<DataFrame> for PolynomialFeatures {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset state up front so a failed (re)fit cannot leave a stale
        // column plan or fitted flag behind.
        self.reset_fit();

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "PolynomialFeatures.fit received an empty DataFrame (0 rows or 0 columns).".into(),
            ));
        }
        let col_names = require_f64_columns(&x, "PolynomialFeatures")?;
        if self.include_bias && col_names.iter().any(|c| c == BIAS_NAME) {
            return Err(Error::InvalidInput(
                "PolynomialFeatures: input contains a column named 'bias', which collides \
                 with the synthetic bias column. Rename the input column or set \
                 include_bias(false)."
                    .into(),
            ));
        }
        self.check_term_budget(col_names.len())?;
        self.check_name_budget(&col_names)?;
        // Reject name collisions up front: `transform` names each term with
        // `term_name`, and two equal names (e.g. an input column called
        // `a_b_inter` next to the `a * b` interaction) only fail later, inside
        // a fitted pipeline, as an opaque duplicate-column error.
        let mut seen: HashSet<String> = HashSet::new();
        if self.include_bias {
            seen.insert(BIAS_NAME.to_string());
        }
        self.for_each_planned_term(col_names.len(), |factors| {
            let out_name = Self::term_name(factors, &col_names);
            if !seen.insert(out_name.clone()) {
                return Err(Error::InvalidInput(format!(
                    "PolynomialFeatures.fit: generated column '{out_name}' collides with \
                     another generated column. Rename the conflicting input column."
                )));
            }
            Ok(())
        })?;

        // A column passed through unchanged must not share a name with a
        // generated one, or every `transform` fails on a duplicate column.
        let expanded: HashSet<_> = col_names.iter().map(String::as_str).collect();
        for name in x.get_column_names() {
            if !expanded.contains(name.as_str()) && seen.contains(name.as_str()) {
                return Err(Error::InvalidInput(format!(
                    "PolynomialFeatures.fit: column '{name}', passed through unchanged, \
                     collides with a generated column. Rename the input column."
                )));
            }
        }

        self.input_columns = Some(col_names);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for PolynomialFeatures {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "PolynomialFeatures has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        let input_columns = self.input_columns.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "PolynomialFeatures has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        self.check_term_budget(input_columns.len())?;
        // Check every fitted column up front. A degree-1 term reuses the
        // column as is, so without this an `Int64` or `String` column would
        // pass through at degree 1 while higher degrees reject it.
        for name in input_columns {
            let dtype = x
                .column(name)
                .map_err(|e| {
                    Error::InvalidInput(format!(
                        "PolynomialFeatures.transform: column '{}' not found. \
                         The transformer was fitted on columns: {:?}. {}",
                        name, input_columns, e
                    ))
                })?
                .dtype();
            if *dtype != DataType::Float64 {
                return Err(Error::InvalidInput(format!(
                    "PolynomialFeatures.transform: column '{name}' was Float64 at fit \
                     but is {dtype}. Cast it to Float64 before transform."
                )));
            }
        }

        self.check_name_budget(input_columns)?;
        let mut columns: Vec<Column> = Vec::new();
        let n_rows = x.height();

        if self.include_bias {
            let bias = Column::from(Series::new(BIAS_NAME.into(), vec![1.0f64; n_rows]));
            columns.push(bias);
        }

        let emit = |factors: &[(usize, usize)]| {
            let mut series_vec = None;
            let mut sources = Vec::with_capacity(factors.len());

            for &(j, p) in factors {
                let name = &input_columns[j];
                let orig_series = x
                    .column(name)
                    .map_err(|e| {
                        Error::InvalidInput(format!(
                            "PolynomialFeatures.transform: column '{}' not found. \
                             The transformer was fitted on columns: {:?}. {}",
                            name, input_columns, e
                        ))
                    })?
                    .as_materialized_series();
                sources.push(orig_series);

                let powered = if p > 1 {
                    series_pow(orig_series, p, "PolynomialFeatures")?
                } else {
                    orig_series.clone()
                };
                series_vec = Some(match series_vec {
                    Some(prev) => series_mul(&prev, &powered, "PolynomialFeatures")?,
                    None => powered,
                });
            }

            if let Some(mut series) = series_vec {
                let col_name = Self::term_name(factors, input_columns);
                // Only computed terms can overflow. A linear term reuses its input.
                if factors.len() > 1 || factors[0].1 > 1 {
                    check_term_finite(&series, &sources, "PolynomialFeatures", &col_name)?;
                }
                series.rename(col_name.into());
                columns.push(Column::from(series));
            }
            Ok(())
        };
        self.for_each_planned_term(input_columns.len(), emit)?;

        // Columns that were not expanded (other dtypes) are carried through
        // unchanged, in input order, after the generated features.
        let generated: HashSet<String> = columns.iter().map(|c| c.name().to_string()).collect();
        let expanded: HashSet<_> = input_columns.iter().map(String::as_str).collect();
        for col in x.columns() {
            let name = col.name().as_str();
            if expanded.contains(name) {
                continue;
            }
            if generated.contains(name) {
                return Err(Error::InvalidInput(format!(
                    "PolynomialFeatures.transform: column '{name}', passed through unchanged, \
                     collides with a generated column. Rename the input column."
                )));
            }
            columns.push(col.clone());
        }

        // Defensive: `fit` requires a Float64 column and every configuration
        // emits the degree-1 terms, so a fitted plan always generates a term.
        if columns.is_empty() {
            return Err(Error::Computation(
                "PolynomialFeatures: no features were generated and no columns were passed \
                 through. Ensure degree >= 1 and the input has at least one f64 column."
                    .into(),
            ));
        }

        DataFrame::new(n_rows, columns)
            .map_err(|e| Error::Computation(format!("failed to create polynomial features: {}", e)))
    }
}

impl FeatureNamesOut for PolynomialFeatures {
    /// Bias (when enabled), the generated terms in power order, then the
    /// columns that `transform` passes through unchanged.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "PolynomialFeatures")?;
        let fitted_columns = self.input_columns.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "PolynomialFeatures has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        ensure_required_present(input_columns, fitted_columns, "PolynomialFeatures")?;
        self.check_term_budget(fitted_columns.len())?;
        self.check_name_budget(fitted_columns)?;
        // NOTE: no input-collision check here. `transform` rebuilds the frame
        // from the generated terms, so degree-1 terms intentionally reuse the
        // fitted input names; only pass-through columns must not collide.
        let mut names = Vec::new();
        if self.include_bias {
            names.push(BIAS_NAME.to_string());
        }
        self.for_each_planned_term(fitted_columns.len(), |factors| {
            names.push(Self::term_name(factors, fitted_columns));
            Ok(())
        })?;
        let expanded: HashSet<_> = fitted_columns.iter().map(String::as_str).collect();
        let mut seen: HashSet<_> = names.iter().map(String::as_str).collect();
        let mut passthrough = Vec::new();
        for name in input_columns {
            if !expanded.contains(name.as_str()) {
                if !seen.insert(name.as_str()) {
                    return Err(Error::InvalidInput(format!(
                        "PolynomialFeatures.feature_names_out: column '{name}', passed through \
                         unchanged, collides with a generated column. Rename the input column."
                    )));
                }
                passthrough.push(name);
            }
        }
        drop(seen);
        names.extend(passthrough.into_iter().cloned());
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    proptest::proptest! {
        #[test]
        fn prop_polynomial_column_count(df in crate::property_test_support::any_dataframe(1usize..6, 1usize..5), degree in 0usize..5) {
            let n = df.width();
            if degree == 0 {
                proptest::prop_assert!(PolynomialFeatures::new(degree).is_err());
                return Ok(());
            }
            let mut poly = PolynomialFeatures::new(degree).unwrap();
            poly.fit(df.clone()).unwrap();
            let out = poly.transform(df).unwrap();
            let expected = (1..=degree).fold(1usize, |acc, i| acc * (n + i) / i);
            proptest::prop_assert_eq!(out.width(), expected);
        }
    }

    use super::*;

    #[test]
    fn rejects_excessive_generated_name_bytes() {
        crate::util::assert_generated_name_budget(PolynomialFeatures::default(), |model, names| {
            model.fitted = true;
            model.input_columns = Some(names);
        });
    }

    #[test]
    fn polynomial_name_bytes_include_separators_and_suffixes() {
        let names = ["é".into(), "".into(), "abc".into()];
        for (factors, expected) in [
            (&[(1, 1)][..], ""),
            (&[(0, 1)], "é"),
            (&[(0, 2)], "é^2"),
            (&[(0, 12)], "é^12"),
            (&[(0, 2), (1, 1)], "é^2__inter"),
            (&[(0, 10), (2, 3)], "é^10_abc^3_inter"),
            (&[(0, 1), (1, 1), (2, 1)], "é__abc_inter"),
        ] {
            assert_eq!(PolynomialFeatures::term_name(factors, &names), expected);
            assert_eq!(
                PolynomialFeatures::term_name_bytes(factors, &names),
                Some(expected.len())
            );
        }
    }

    #[test]
    fn invalid_fitted_plan_is_rejected_before_traversal() {
        let names = vec!["a".into(), "b".into()];
        for (degree, columns) in [(2, vec![]), (3, vec![]), (0, names.clone())] {
            let pf = PolynomialFeatures {
                fitted: true,
                degree,
                input_columns: Some(columns),
                ..Default::default()
            };
            assert!(matches!(
                pf.transform(make_test_df()),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                pf.feature_names_out(&names),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0f64, 5.0, 6.0]));
        DataFrame::new(3, vec![a, b]).unwrap()
    }

    #[test]
    fn test_generate_powers_degree2_2features() {
        let powers = PolynomialFeatures::generate_powers(2, 2, false);
        assert_eq!(powers.len(), 5);
        assert_eq!(powers[0].iter().sum::<usize>(), 1);
        assert_eq!(powers[1].iter().sum::<usize>(), 1);
        assert_eq!(powers[2].iter().sum::<usize>(), 2);
        assert_eq!(powers[3].iter().sum::<usize>(), 2);
        assert_eq!(powers[4].iter().sum::<usize>(), 2);
    }

    #[test]
    fn test_polynomial_features_fit_transform() {
        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(true);
        let df = make_test_df();

        pf.fit(df.clone()).unwrap();
        let result = pf.transform(df).unwrap();

        assert_eq!(result.width(), 6);
        assert_eq!(result.height(), 3);
    }

    #[test]
    fn test_polynomial_features_no_bias() {
        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(false);
        let df = make_test_df();

        pf.fit(df.clone()).unwrap();
        let result = pf.transform(df).unwrap();

        assert_eq!(result.width(), 5);
    }

    #[test]
    fn test_bias_column_collision_detected_at_fit() {
        let bias_col = Column::from(Series::new("bias".into(), &[1.0f64, 2.0, 3.0]));
        let a = Column::from(Series::new("a".into(), &[4.0f64, 5.0, 6.0]));
        let df = DataFrame::new(3, vec![bias_col, a]).unwrap();

        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(true);
        let err = pf.fit(df).unwrap_err();
        match &err {
            Error::InvalidInput(msg) => {
                assert!(
                    msg.contains("bias"),
                    "expected message containing 'bias', got: {msg}"
                );
                assert!(
                    msg.contains("collides"),
                    "expected message containing 'collides', got: {msg}"
                );
            }
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_bias_column_collision_skipped_when_no_bias() {
        let bias_col = Column::from(Series::new("bias".into(), &[1.0f64, 2.0, 3.0]));
        let a = Column::from(Series::new("a".into(), &[4.0f64, 5.0, 6.0]));
        let df = DataFrame::new(3, vec![bias_col, a]).unwrap();

        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(false);
        pf.fit(df.clone()).unwrap();
        let result = pf.transform(df).unwrap();
        assert_eq!(result.width(), 5);
    }

    #[test]
    fn test_fit_rejects_generated_name_colliding_with_another() {
        // The `a * b` interaction is named `a_b_inter`, the same as the
        // degree-1 term for the input column `a_b_inter`.
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0f64, 5.0, 6.0]));
        let ab = Column::from(Series::new("a_b_inter".into(), &[7.0f64, 8.0, 9.0]));
        let df = DataFrame::new(3, vec![a, b, ab]).unwrap();
        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(false);
        let err = pf.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref m) if m.contains("'a_b_inter'")),
            "{err}"
        );
    }

    #[test]
    fn test_degree_three_and_four_name_every_term_once() {
        let df = DataFrame::new(
            1,
            vec![
                Column::from(Series::new("a".into(), &[2.0_f64])),
                Column::from(Series::new("b".into(), &[3.0_f64])),
            ],
        )
        .unwrap();
        let mut pf = PolynomialFeatures::new(3).unwrap().include_bias(false);
        pf.fit(df.clone()).unwrap();
        let out = pf.transform(df.clone()).unwrap();
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "b",
                "a",
                "b^2",
                "a_b_inter",
                "a^2",
                "b^3",
                "a_b^2_inter",
                "a^2_b_inter",
                "a^3"
            ]
        );
        let row: Vec<f64> = out
            .columns()
            .iter()
            .map(|c| c.f64().unwrap().get(0).unwrap())
            .collect();
        assert_eq!(row, [3.0, 2.0, 9.0, 6.0, 4.0, 27.0, 18.0, 12.0, 8.0]);

        let wide = make_test_df();
        let mut pf = PolynomialFeatures::new(4).unwrap();
        pf.fit(wide.clone()).unwrap();
        let out = pf.transform(wide).unwrap();
        let names: HashSet<_> = out.get_column_names().into_iter().collect();
        assert_eq!(names.len(), out.width());
        assert_eq!(out.width(), 15); // C(2 + 4, 4)
    }

    #[test]
    fn test_fit_rejects_a_square_named_like_an_input() {
        let columns = ["a", "a^2", "b", "b^2", "last"]
            .into_iter()
            .map(|name| Column::from(Series::new(name.into(), &[1.0_f64])))
            .collect();
        let df = DataFrame::new(1, columns).unwrap();
        let mut pf = PolynomialFeatures::new(3).unwrap();
        let err = pf.fit(df).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(msg) if msg.contains("generated column 'b^2' collides")),
            "{err}"
        );
    }

    #[test]
    fn test_output_names_unchanged() {
        let mut pf = PolynomialFeatures::new(2).unwrap();
        let df = make_test_df();
        pf.fit(df.clone()).unwrap();
        let out = pf.transform(df).unwrap();
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, ["bias", "b", "a", "b^2", "a_b_inter", "a^2"]);
    }

    fn df_with_label() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let label = Column::from(Series::new("label".into(), &["x", "y", "z"]));
        let id = Column::from(Series::new("id".into(), &[10i64, 20, 30]));
        DataFrame::new(3, vec![a, label, id]).unwrap()
    }

    #[test]
    fn test_non_f64_columns_are_preserved_unchanged() {
        let df = df_with_label();
        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(false);
        pf.fit(df.clone()).unwrap();
        let out = pf.transform(df.clone()).unwrap();
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, ["a", "a^2", "label", "id"]);
        assert!(
            out.column("label")
                .unwrap()
                .equals(df.column("label").unwrap())
        );
        assert!(out.column("id").unwrap().equals(df.column("id").unwrap()));
        assert_eq!(out.column("id").unwrap().dtype(), &DataType::Int64);
    }

    #[test]
    fn test_fit_rejects_passthrough_name_colliding_with_generated() {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let clash = Column::from(Series::new("a^2".into(), &["x", "y", "z"]));
        let df = DataFrame::new(3, vec![a, clash]).unwrap();
        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(false);
        let err = pf.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref m) if m.contains("'a^2'") && m.contains("collides")),
            "{err}"
        );
    }

    #[test]
    fn test_transform_rejects_passthrough_name_colliding_with_generated() {
        let mut pf = PolynomialFeatures::new(2).unwrap();
        pf.fit(df_with_label()).unwrap();
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let bias = Column::from(Series::new("bias".into(), &["x", "y", "z"]));
        let err = pf
            .transform(DataFrame::new(3, vec![a, bias]).unwrap())
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref m) if m.contains("'bias'")),
            "{err}"
        );
    }

    #[test]
    fn test_transform_passes_through_float64_column_not_seen_at_fit() {
        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(false);
        pf.fit(df_with_label()).unwrap();
        let mut df = df_with_label();
        df.with_column(Column::from(Series::new("b".into(), &[4.0f64, 5.0, 6.0])))
            .unwrap();
        let out = pf.transform(df.clone()).unwrap();
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, ["a", "a^2", "label", "id", "b"]);
        assert!(out.column("b").unwrap().equals(df.column("b").unwrap()));
    }

    #[test]
    fn test_transform_passes_through_column_whose_dtype_changed() {
        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(false);
        pf.fit(df_with_label()).unwrap();
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let id = Column::from(Series::new("id".into(), &[10.0f64, 20.0, 30.0]));
        let df = DataFrame::new(3, vec![a, id]).unwrap();
        let out = pf.transform(df.clone()).unwrap();
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, ["a", "a^2", "id"]);
        assert!(out.column("id").unwrap().equals(df.column("id").unwrap()));
    }

    #[test]
    fn test_interaction_only_preserves_single_feature_and_passthrough() {
        // A single numeric feature and its label both survive interaction-only
        // expansion, even when no higher-order interaction can be formed.
        let mut pf = PolynomialFeatures::new(2)
            .unwrap()
            .include_bias(false)
            .interaction_only(true);
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let label = Column::from(Series::new("label".into(), &["x", "y", "z"]));
        let df = DataFrame::new(3, vec![a, label]).unwrap();
        pf.fit(df.clone()).unwrap();

        let out = pf.transform(df.clone()).unwrap();

        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, ["a", "label"]);
        assert!(
            out.column("label")
                .unwrap()
                .equals(df.column("label").unwrap())
        );
    }

    #[test]
    fn test_polynomial_features_interaction_only() {
        let mut pf = PolynomialFeatures::new(2)
            .unwrap()
            .include_bias(false)
            .interaction_only(true);
        let df = make_test_df();

        pf.fit(df.clone()).unwrap();
        let result = pf.transform(df).unwrap();

        assert_eq!(result.width(), 3);
    }

    #[test]
    fn test_interaction_only_preserves_main_effects_at_word_boundary() {
        for n in [1, 2, usize::BITS as usize, usize::BITS as usize + 1] {
            let columns = (0..n)
                .map(|i| Column::from(Series::new(format!("c{i}").into(), &[2.0f64, 3.0])))
                .collect();
            let df = DataFrame::new(2, columns).unwrap();
            let mut pf = PolynomialFeatures::new(2).unwrap().interaction_only(true);
            pf.fit(df.clone()).unwrap();
            let out = pf.transform(df.clone()).unwrap();
            assert_eq!(out.width(), 1 + n + n * (n - 1) / 2);
            for col in df.columns() {
                assert!(out.column(col.name()).unwrap().equals(col));
            }
            if n > 1 {
                assert_eq!(
                    out.column("c0_c1_inter")
                        .unwrap()
                        .f64()
                        .unwrap()
                        .into_no_null_iter()
                        .collect::<Vec<_>>(),
                    vec![4.0, 9.0]
                );
            }
        }
    }

    #[test]
    fn test_interaction_powers_are_bounded_by_degree() {
        assert_eq!(
            PolynomialFeatures::generate_powers(0, 3, true),
            Vec::<Vec<usize>>::new()
        );
        assert_eq!(
            PolynomialFeatures::generate_powers(1, 3, true),
            vec![vec![1]]
        );
        assert_eq!(
            PolynomialFeatures::generate_powers(3, 1, true),
            vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]]
        );
        assert_eq!(
            PolynomialFeatures::generate_powers(3, 4, true),
            vec![
                vec![1, 0, 0],
                vec![0, 1, 0],
                vec![0, 0, 1],
                vec![1, 1, 0],
                vec![1, 0, 1],
                vec![0, 1, 1],
                vec![1, 1, 1]
            ]
        );
    }

    /// The generator before #391, which stored every power vector: the
    /// reference that the streaming `for_each_term` must reproduce exactly.
    fn reference_powers(
        n_features: usize,
        degree: usize,
        interaction_only: bool,
    ) -> Vec<Vec<usize>> {
        let mut result = Vec::new();
        if interaction_only {
            fn combinations(
                result: &mut Vec<Vec<usize>>,
                powers: &mut [usize],
                end: usize,
                remaining: usize,
            ) {
                if remaining == 0 {
                    result.push(powers.to_vec());
                    return;
                }
                for index in remaining - 1..end {
                    powers[index] = 1;
                    combinations(result, powers, index, remaining - 1);
                    powers[index] = 0;
                }
            }
            let mut powers = vec![0; n_features];
            for size in 1..=degree.min(n_features) {
                combinations(&mut result, &mut powers, n_features, size);
            }
        } else {
            fn recurse(
                result: &mut Vec<Vec<usize>>,
                current: &mut Vec<usize>,
                remaining: usize,
                n: usize,
                max_degree: usize,
            ) {
                if current.len() == n {
                    let total: usize = current.iter().sum();
                    if total >= 1 && total <= max_degree {
                        result.push(current.clone());
                    }
                    return;
                }
                for p in 0..=remaining.min(max_degree) {
                    current.push(p);
                    recurse(result, current, remaining.saturating_sub(p), n, max_degree);
                    current.pop();
                }
            }
            recurse(&mut result, &mut Vec::new(), degree, n_features, degree);
            result.sort_by_key(|p| (p.iter().sum::<usize>(), p.clone()));
        }
        result
    }

    /// #391: streaming the powers keeps the old order and set, so output
    /// names and values are unchanged, and `term_count` counts them exactly.
    #[test]
    fn test_streamed_powers_match_the_stored_table() {
        for n in 0..=5 {
            for degree in 1..=4 {
                for interaction_only in [false, true] {
                    let expected = reference_powers(n, degree, interaction_only);
                    assert_eq!(
                        PolynomialFeatures::generate_powers(n, degree, interaction_only),
                        expected,
                        "n={n} degree={degree} interaction_only={interaction_only}"
                    );
                    assert_eq!(
                        PolynomialFeatures::term_count(n, degree, interaction_only),
                        Some(expected.len()),
                        "n={n} degree={degree} interaction_only={interaction_only}"
                    );
                }
            }
        }
    }

    /// #391: the term count uses checked arithmetic, so a count past `usize`
    /// is `None` instead of wrapping to a small number.
    #[test]
    fn test_term_count_detects_overflow() {
        let bits = usize::BITS as usize;
        // 2,000 columns at degree 2 is the issue's 29.89 GiB term table.
        assert_eq!(
            PolynomialFeatures::term_count(2_000, 2, false),
            Some(2_003_000)
        );
        // Every non-empty subset of `bits` columns: exactly usize::MAX.
        assert_eq!(
            PolynomialFeatures::term_count(bits, bits, true),
            Some(usize::MAX)
        );
        assert_eq!(
            PolynomialFeatures::term_count(bits + 1, bits + 1, true),
            None
        );
        assert_eq!(PolynomialFeatures::term_count(usize::MAX, 2, false), None);
        assert_eq!(PolynomialFeatures::term_count(2, usize::MAX, false), None);
        assert_eq!(
            PolynomialFeatures::term_count(usize::MAX, usize::MAX, true),
            None
        );
    }

    /// #391: `fit` rejects a configuration over `max_terms` before generating
    /// any term, and one exactly at the budget is unchanged.
    #[test]
    fn test_fit_rejects_terms_over_max_terms() {
        let df = make_test_df();
        // a, b, a^2, a_b_inter, b^2: 5 terms (the bias does not count).
        let mut over = PolynomialFeatures::new(2).unwrap().max_terms(4);
        let err = over.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("PolynomialFeatures: "), "{msg}");
        assert!(msg.contains("5 terms"), "{msg}");
        assert!(msg.contains("max_terms budget of 4"), "{msg}");
        assert!(!over.fitted && over.input_columns.is_none());

        let mut exact = PolynomialFeatures::new(2).unwrap().max_terms(5);
        exact.fit(df.clone()).unwrap();
        let mut default = PolynomialFeatures::new(2).unwrap();
        default.fit(df.clone()).unwrap();
        assert_eq!(
            exact.transform(df.clone()).unwrap(),
            default.transform(df).unwrap()
        );

        // a, b, c, a_b_inter, a_c_inter, b_c_inter: 6 terms.
        let three = DataFrame::new(
            1,
            ["a", "b", "c"]
                .map(|n| Column::from(Series::new(n.into(), &[1.0f64])))
                .to_vec(),
        )
        .unwrap();
        let mut pf = PolynomialFeatures::builder()
            .degree(2)
            .interaction_only(true)
            .include_bias(false)
            .max_terms(5)
            .build()
            .unwrap();
        let err = pf.fit(three.clone()).unwrap_err().to_string();
        assert!(err.contains("6 terms"), "{err}");
        let mut pf = PolynomialFeatures::builder()
            .degree(2)
            .interaction_only(true)
            .include_bias(false)
            .max_terms(6)
            .build()
            .unwrap();
        pf.fit(three.clone()).unwrap();
        assert_eq!(pf.transform(three).unwrap().width(), 6);
    }

    /// #543: the builder keeps the documented `include_bias(true)` default, so
    /// it produces the same columns as `new`.
    #[test]
    fn test_builder_default_matches_new() {
        let df = make_test_df();
        let mut direct = PolynomialFeatures::new(2).unwrap();
        let mut built = PolynomialFeatures::builder().degree(2).build().unwrap();
        direct.fit(df.clone()).unwrap();
        built.fit(df.clone()).unwrap();
        let direct_out = direct.transform(df.clone()).unwrap();
        let built_out = built.transform(df).unwrap();
        assert!(built_out.column("bias").is_ok());
        assert_eq!(direct_out.get_column_names(), built_out.get_column_names());
    }

    /// #391: `max_terms` can change after `fit`, so `transform` and
    /// `feature_names_out` check the budget again instead of generating the
    /// larger set.
    #[test]
    fn test_transform_rejects_terms_over_max_terms_after_fit() {
        let df = make_test_df();
        // Fits at a, b, a^2, a*b, b^2: 5 terms.
        let mut pf = PolynomialFeatures::new(2).unwrap().max_terms(5);
        pf.fit(df.clone()).unwrap();
        let pf = pf.max_terms(3);
        let err = pf.transform(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        assert!(err.to_string().contains("5 terms"), "{err}");
        let err = pf
            .feature_names_out(&["a".to_string(), "b".to_string()])
            .unwrap_err();
        assert!(err.to_string().contains("5 terms"), "{err}");
    }

    #[test]
    fn test_reconfiguration_clears_fitted_state_and_allows_refit() {
        let df = make_test_df();
        let input_names = ["a".to_string(), "b".to_string()];

        type Reconfig = fn(PolynomialFeatures) -> PolynomialFeatures;
        let reconfigs: [Reconfig; 2] =
            [|pf| pf.interaction_only(true), |pf| pf.include_bias(false)];

        for reconfig in reconfigs {
            let mut pf = PolynomialFeatures::new(2).unwrap();
            pf.fit(df.clone()).unwrap();

            let mut pf = reconfig(pf);
            let err = pf.transform(df.clone()).unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");
            let err = pf.feature_names_out(&input_names).unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)), "{err}");

            pf.fit(df.clone()).unwrap();
            let mut fresh = reconfig(PolynomialFeatures::new(2).unwrap());
            fresh.fit(df.clone()).unwrap();
            assert!(
                pf.transform(df.clone())
                    .unwrap()
                    .equals(&fresh.transform(df.clone()).unwrap())
            );
            assert_eq!(
                pf.feature_names_out(&input_names).unwrap(),
                fresh.feature_names_out(&input_names).unwrap()
            );
        }
    }

    #[test]
    fn test_reconfiguration_noop_preserves_fitted_state() {
        let df = make_test_df();
        let input_names = ["a".to_string(), "b".to_string()];

        let mut pf = PolynomialFeatures::new(2).unwrap();
        pf.fit(df.clone()).unwrap();
        let expected_df = pf.transform(df.clone()).unwrap();
        let expected_names = pf.feature_names_out(&input_names).unwrap();

        let pf = pf.interaction_only(false).include_bias(true);
        assert!(pf.transform(df).unwrap().equals(&expected_df));
        assert_eq!(pf.feature_names_out(&input_names).unwrap(), expected_names);
    }

    #[test]
    fn test_reconfiguration_checks_bias_collision_at_refit() {
        let df = DataFrame::new(
            2,
            vec![
                Series::new("bias".into(), &[1.0, 2.0]).into(),
                Series::new("a".into(), &[3.0, 4.0]).into(),
            ],
        )
        .unwrap();
        let mut pf = PolynomialFeatures::new(2).unwrap().include_bias(false);
        pf.fit(df.clone()).unwrap();

        let mut pf = pf.include_bias(true);
        let err = pf.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        let err = pf.fit(df).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(msg) if msg.contains("bias")),
            "{err}"
        );
    }

    #[test]
    fn test_wide_degree_one_preserves_values_and_schema_in_both_orders() {
        let width = 2_048;
        let mut columns: Vec<Column> = (0..width)
            .map(|i| Series::new(format!("c{i}").into(), &[i as f64]).into())
            .collect();
        columns.push(Series::new("label".into(), &[7_i32]).into());
        let fit = DataFrame::new(1, columns.clone()).unwrap();
        columns.reverse();
        let input = DataFrame::new(1, columns).unwrap();
        let input_names: Vec<String> = input
            .get_column_names()
            .iter()
            .map(ToString::to_string)
            .collect();

        for interaction_only in [false, true] {
            let mut pf = PolynomialFeatures::new(1)
                .unwrap()
                .interaction_only(interaction_only)
                .max_terms(width);
            pf.fit(fit.clone()).unwrap();

            let mut expected: Vec<String> = (0..width).map(|i| format!("c{i}")).collect();
            if !interaction_only {
                expected.reverse();
            }
            expected.insert(0, "bias".into());
            expected.push("label".into());

            assert_eq!(pf.feature_names_out(&input_names).unwrap(), expected);
            let output = pf.transform(input.clone()).unwrap();
            let output_names: Vec<&str> = output
                .get_column_names()
                .into_iter()
                .map(|name| name.as_str())
                .collect();
            assert_eq!(output_names, expected);
            assert_eq!(
                output.column("bias").unwrap().f64().unwrap().get(0),
                Some(1.0)
            );
            for name in &expected[1..] {
                assert!(
                    output
                        .column(name)
                        .unwrap()
                        .equals(input.column(name).unwrap())
                );
            }
        }
    }

    /// #391: a wide one-row frame whose term count overflows `usize` is a
    /// normal error at the default budget, not an enumeration of 2^70 terms.
    #[test]
    fn test_fit_rejects_an_overflowing_term_count() {
        let columns = (0..70)
            .map(|i| Column::from(Series::new(format!("c{i}").into(), &[1.0f64])))
            .collect();
        let df = DataFrame::new(1, columns).unwrap();
        let mut pf = PolynomialFeatures::new(70).unwrap().interaction_only(true);
        let err = pf.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        assert!(err.to_string().contains("overflows usize"), "{err}");

        let mut pf = PolynomialFeatures::new(usize::MAX).unwrap();
        let err = pf.fit(df).unwrap_err();
        assert!(err.to_string().contains("overflows usize"), "{err}");
    }

    /// #391: the issue's degree-2 shape on a single row is rejected at the
    /// default budget before the term table is built. 1,414 columns make
    /// C(1416, 2) - 1 = 1,001,819 terms, just over one million, which used to
    /// need 1,001,819 vectors of 1,414 `usize` each (about 11 GiB).
    #[test]
    fn test_fit_rejects_wide_frame_at_default_budget() {
        let columns = (0..1_414)
            .map(|i| Column::from(Series::new(format!("c{i}").into(), &[1.0f64])))
            .collect();
        let df = DataFrame::new(1, columns).unwrap();
        let mut pf = PolynomialFeatures::new(2).unwrap();
        let err = pf.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("1001819 terms"), "{msg}");
        assert!(msg.contains("max_terms budget of 1000000"), "{msg}");
    }

    #[test]
    fn test_transform_rejects_dtype_change_at_every_degree() {
        let fit_df = DataFrame::new(
            3,
            vec![Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]))],
        )
        .unwrap();
        let ints = DataFrame::new(
            3,
            vec![Column::from(Series::new("a".into(), &[1_i64, 2, 3]))],
        )
        .unwrap();
        let strings = DataFrame::new(
            3,
            vec![Column::from(Series::new("a".into(), &["1", "2", "3"]))],
        )
        .unwrap();
        for degree in [1, 2] {
            for interaction_only in [false, true] {
                let mut pf = PolynomialFeatures::new(degree)
                    .unwrap()
                    .interaction_only(interaction_only);
                pf.fit(fit_df.clone()).unwrap();
                for bad in [&ints, &strings] {
                    let err = pf.transform(bad.clone()).unwrap_err();
                    assert!(
                        matches!(&err, Error::InvalidInput(m) if m.contains("'a' was Float64 at fit")),
                        "degree {degree}, interaction_only {interaction_only}: {err:?}"
                    );
                }
            }
        }
    }

    fn ab(a: &[Option<f64>], b: &[Option<f64>]) -> DataFrame {
        DataFrame::new(
            a.len(),
            vec![
                Column::from(Series::new("a".into(), a)),
                Column::from(Series::new("b".into(), b)),
            ],
        )
        .unwrap()
    }

    fn overflow_message(result: Result<DataFrame>) -> String {
        match result {
            Err(Error::InvalidInput(msg)) => msg,
            other => panic!("expected InvalidInput for an overflowing term, got {other:?}"),
        }
    }

    /// Regression for #554: the issue's frame. Every square and the cross
    /// term overflow; the error names the first one and its input column.
    #[test]
    fn test_overflowing_square_is_rejected() {
        let df = ab(&[Some(2e154), Some(3e154)], &[Some(2e154), Some(3e154)]);
        let mut poly = PolynomialFeatures::new(2).unwrap();
        poly.fit(df.clone()).unwrap();
        let msg = overflow_message(poly.transform(df));
        assert!(msg.contains("PolynomialFeatures"), "{msg}");
        assert!(msg.contains("term 'b^2' overflows at row 0"), "{msg}");
        assert!(
            msg.contains("('b' = 2e154)"),
            "names the column once: {msg}"
        );
    }

    /// NaN, inf and null input before the overflow pass through; the error
    /// names the first row whose finite input overflows (#554 review).
    #[test]
    fn test_overflow_row_after_non_finite_input() {
        let df = ab(
            &[
                Some(f64::NAN),
                Some(f64::INFINITY),
                None,
                Some(1.0),
                Some(2e154),
                Some(f64::NAN),
            ],
            &[Some(1.0); 6],
        );
        let mut poly = PolynomialFeatures::new(2).unwrap();
        poly.fit(df.clone()).unwrap();
        let msg = overflow_message(poly.transform(df));
        assert!(msg.contains("term 'a^2' overflows at row 4"), "{msg}");
        assert!(msg.contains("('a' = 2e154)"), "{msg}");
    }

    /// Without the bias column the same term and row are reported.
    #[test]
    fn test_overflow_without_bias_is_rejected() {
        let df = ab(&[Some(1.0), Some(2e154)], &[Some(1.0), Some(1.0)]);
        let mut poly = PolynomialFeatures::new(2).unwrap().include_bias(false);
        poly.fit(df.clone()).unwrap();
        let msg = overflow_message(poly.transform(df));
        assert!(msg.contains("term 'a^2' overflows at row 1"), "{msg}");
        assert!(msg.contains("('a' = 2e154)"), "{msg}");
    }

    /// A multi-chunk frame reports the row index across chunks.
    #[test]
    fn test_overflow_row_in_second_chunk() {
        let mut df = ab(&[Some(1.0), Some(f64::NAN)], &[Some(1.0), Some(1.0)]);
        df.vstack_mut(&ab(
            &[Some(f64::INFINITY), Some(3e154)],
            &[Some(1.0), Some(1.0)],
        ))
        .unwrap();
        assert!(df.column("a").unwrap().as_materialized_series().n_chunks() > 1);
        let mut poly = PolynomialFeatures::new(2).unwrap();
        poly.fit(df.clone()).unwrap();
        let msg = overflow_message(poly.transform(df));
        assert!(msg.contains("term 'a^2' overflows at row 3"), "{msg}");
        assert!(msg.contains("('a' = 3e154)"), "{msg}");
    }

    /// Only the cross term overflows: `a` is large and `b` is moderate, so
    /// `a^2` alone would fit when `a` is not squared.
    #[test]
    fn test_overflowing_cross_term_is_rejected() {
        let df = ab(&[Some(1e300)], &[Some(1e10)]);
        let mut poly = PolynomialFeatures::new(2).unwrap().interaction_only(true);
        poly.fit(df.clone()).unwrap();
        let msg = overflow_message(poly.transform(df));
        assert!(msg.contains("'a' = 1e300"), "{msg}");
        assert!(msg.contains("'b' = 1e10"), "{msg}");
        // The negative direction overflows to -inf and is refused too.
        let neg = ab(&[Some(-1e300)], &[Some(1e10)]);
        overflow_message(poly.transform(neg));
    }

    /// Degree 3 overflows sooner: three factors near 1e103 pass f64::MAX.
    #[test]
    fn test_degree_three_overflow_is_rejected() {
        let col = |n: &str| Column::from(Series::new(n.into(), &[1e103_f64]));
        let df = DataFrame::new(1, vec![col("a"), col("b"), col("c")]).unwrap();
        let mut poly = PolynomialFeatures::new(3).unwrap().interaction_only(true);
        poly.fit(df.clone()).unwrap();
        let msg = overflow_message(poly.transform(df));
        for name in ["'a' = 1e103", "'b' = 1e103", "'c' = 1e103"] {
            assert!(msg.contains(name), "{msg}");
        }
    }

    /// Large results that fit, nulls, and NaN or infinite input are left
    /// alone: only finite factors with a non-finite term are refused.
    #[test]
    fn test_finite_results_and_non_finite_input_pass_through() {
        let df = ab(
            &[Some(1e150), None, Some(f64::NAN), Some(f64::INFINITY)],
            &[Some(1e150), Some(1e300), Some(1e300), Some(2.0)],
        );
        let mut poly = PolynomialFeatures::new(2).unwrap();
        poly.fit(df.clone()).unwrap();
        // Row 1 has a null `a` next to a `b` whose square overflows, so it
        // must be refused for `b^2` but not because of the null.
        let msg = overflow_message(poly.transform(df.clone()));
        assert!(msg.contains("'b' = 1e300"), "{msg}");
        assert!(msg.contains("row 1"), "{msg}");

        let ok = ab(
            &[Some(1e150), None, Some(f64::NAN), Some(f64::INFINITY)],
            &[Some(1e150), Some(1.0), Some(1.0), Some(2.0)],
        );
        let out = poly.transform(ok).unwrap();
        let a2: Vec<Option<f64>> = out.column("a^2").unwrap().f64().unwrap().iter().collect();
        assert!(
            a2[0].is_some_and(|v| v.is_finite() && v > 9.9e299),
            "{a2:?}"
        );
        assert_eq!(a2[1], None);
        assert!(a2[2].unwrap().is_nan());
        assert_eq!(a2[3], Some(f64::INFINITY));
    }
}
