//! Row-wise normalization.
//!
//! [`Normalizer`] scales each row (sample) to unit norm independently.
//! Supports L1, L2, and Max norms. Analogous to `sklearn.preprocessing.Normalizer`.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::identity_names;
use crate::traits::{Error, Fit, Result, Transform};
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Normalize samples individually to unit norm.
///
/// Each row is divided by its norm so that the row has unit length.
/// Note: this is a **row-wise** operation, not column-wise like the scalers.
///
/// With the `parallel` cargo feature, `transform` reads the columns, computes
/// the row norms, scales the columns and builds the output on the rayon thread
/// pool. Each value goes through the
/// same arithmetic as in the sequential build, so the output is bit-identical.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::normalizer::Normalizer;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let a = Column::from(Series::new("a".into(), &[3.0_f64, 0.0, 1.0]));
/// let b = Column::from(Series::new("b".into(), &[4.0_f64, 0.0, 2.0]));
/// let df = DataFrame::new(3, vec![a, b])?;
///
/// let mut n = Normalizer::l2();
/// n.fit(df.clone())?;
/// let normalized = n.transform(df)?;
/// assert_eq!(normalized.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Normalizer {
    fitted: bool,
    norm: Norm,
}

/// The norm to use for normalization.
#[derive(Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Norm {
    /// L1 norm — sum of absolute values.
    L1,
    /// L2 norm — Euclidean (sqrt of sum of squares).
    L2,
    /// Max norm — maximum absolute value.
    Max,
}

/// The two divisors that together scale a row to unit norm.
#[derive(Clone, Copy)]
struct RowNorm {
    /// Applied first. `1.0` unless an L2 norm had to be rescaled.
    scale: f64,
    /// Applied second. The norm of the row after dividing by `scale`.
    divisor: f64,
}

impl RowNorm {
    fn direct(divisor: f64) -> Self {
        Self {
            scale: 1.0,
            divisor,
        }
    }
}

impl Normalizer {
    /// Create a new `Normalizer` with the given norm.
    pub fn new(norm: Norm) -> Self {
        Self {
            fitted: false,
            norm,
        }
    }

    /// Normalize using the L1 norm (sum of absolute values).
    pub fn l1() -> Self {
        Self::new(Norm::L1)
    }

    /// Normalize using the L2 norm (Euclidean).
    pub fn l2() -> Self {
        Self::new(Norm::L2)
    }

    /// Normalize using the Max norm (maximum absolute value).
    pub fn max() -> Self {
        Self::new(Norm::Max)
    }

    /// Compute the divisors that scale a single row to unit norm, ignoring
    /// `NaN` entries. Components are divided by `scale` first, then by
    /// `divisor`.
    ///
    /// Note: a row with an infinite component has an infinite divisor;
    /// callers must reject non-finite divisors.
    ///
    /// This is the reference that `row_norms` reproduces
    /// bit for bit without gathering rows; the tests compare the two.
    #[cfg(test)]
    fn row_norm(values: &[f64], norm: Norm) -> RowNorm {
        let clean_vals = values.iter().copied().filter(|v| !v.is_nan());
        match norm {
            Norm::L1 => Self::rescaled_norm(values, false),
            Norm::L2 => Self::rescaled_norm(values, true),
            Norm::Max => RowNorm::direct(clean_vals.map(|v| v.abs()).fold(0.0f64, f64::max)),
        }
    }

    /// The divisors of every row, in row order.
    ///
    /// Each row's first-pass total (the sum of absolute values, the sum of
    /// squares, or the largest absolute value) is accumulated column by
    /// column into one slot per row. That adds the same terms in the same
    /// order as `row_norm` folding the row, so the result is bit-identical,
    /// without gathering every row into its own vector. L1 and L2 rows whose
    /// total overflows, and L2 rows whose sum of squares falls below the
    /// normal range (all-zero rows among them), take the rescaled path of
    /// `rescaled_norm` in at most two more column passes.
    /// With the `parallel` feature, blocks of rows are accumulated on the
    /// rayon pool.
    fn row_norms(columns: &[&Float64Chunked], n_rows: usize, norm: Norm) -> Vec<RowNorm> {
        // `Iterator::sum` starts from this value, so start the per-row
        // accumulators there too.
        let sum_start = std::iter::empty::<f64>().sum::<f64>();
        let totals = match norm {
            Norm::L1 => accumulate_rows(columns, n_rows, sum_start, |total, v, _| total + v.abs()),
            Norm::L2 => accumulate_rows(columns, n_rows, sum_start, |total, v, _| total + v * v),
            Norm::Max => accumulate_rows(columns, n_rows, 0.0, |total, v, _| total.max(v.abs())),
        };
        let l2 = match norm {
            Norm::L1 => false,
            Norm::L2 => true,
            Norm::Max => return totals.into_iter().map(RowNorm::direct).collect(),
        };
        let finish = |total: f64| if l2 { total.sqrt() } else { total };
        let needs_rescale = |total: f64| needs_rescale(total, l2);
        if !totals.iter().copied().any(needs_rescale) {
            return totals
                .into_iter()
                .map(|total| RowNorm::direct(finish(total)))
                .collect();
        }

        // Some totals overflowed, or an L2 sum of squares fell below the
        // normal range (all-zero rows among them). Rescale those rows by their
        // largest absolute value, as `rescaled_norm` does, still folding
        // column by column.
        let scales = accumulate_rows(columns, n_rows, 0.0, |total, v, _| total.max(v.abs()));
        let rescaled = totals
            .iter()
            .zip(&scales)
            .any(|(&total, &scale)| needs_rescale(total) && scale != 0.0 && scale.is_finite())
            .then(|| {
                accumulate_rows(columns, n_rows, sum_start, |total, v, row| {
                    let ratio = v / scales[row];
                    total + if l2 { ratio * ratio } else { ratio.abs() }
                })
            });
        totals
            .into_iter()
            .zip(scales)
            .enumerate()
            .map(|(row, (total, scale))| match &rescaled {
                _ if !needs_rescale(total) => RowNorm::direct(finish(total)),
                _ if scale == 0.0 => RowNorm::direct(0.0),
                // An infinite component: the divisor stays infinite and the
                // row is rejected.
                _ if !scale.is_finite() => RowNorm::direct(total),
                Some(rescaled) => RowNorm {
                    scale,
                    divisor: finish(rescaled[row]),
                },
                None => unreachable!("a rescaled row with a finite nonzero scale is rescaled"),
            })
            .collect()
    }

    /// L1 (`l2 == false`) or L2 divisors. When the total overflows, or an L2
    /// sum of squares falls below the normal `f64` range, the norm is computed
    /// after dividing by the largest absolute component. Reconstructing it as
    /// `scale * divisor` would round a subnormal norm to a whole multiple of
    /// `scale` and lose the direction, and an overflowed norm to infinity
    /// (#651). A row with an infinite component still yields an infinite
    /// divisor.
    ///
    /// `row_norms` reproduces this column by column; the
    /// tests compare the two.
    #[cfg(test)]
    fn rescaled_norm(values: &[f64], l2: bool) -> RowNorm {
        let clean_vals = values.iter().copied().filter(|v| !v.is_nan());
        let term = |v: f64| if l2 { v * v } else { v.abs() };
        let finish = |total: f64| if l2 { total.sqrt() } else { total };
        let total: f64 = clean_vals.clone().map(term).sum();
        if !needs_rescale(total, l2) {
            return RowNorm::direct(finish(total));
        }
        let scale = clean_vals.clone().map(|v| v.abs()).fold(0.0f64, f64::max);
        if scale == 0.0 {
            return RowNorm::direct(0.0);
        }
        if !scale.is_finite() {
            return RowNorm::direct(total);
        }
        let divisor = finish(clean_vals.map(|v| term(v / scale)).sum::<f64>());
        RowNorm { scale, divisor }
    }
}

/// Whether a row's first-pass total must be recomputed after dividing the row
/// by its largest absolute value: it overflowed, or (L2) it fell below the
/// normal range.
fn needs_rescale(total: f64, l2: bool) -> bool {
    total.is_infinite() || (l2 && total < f64::MIN_POSITIVE)
}

/// Fold every row's non-null, non-`NaN` values into one total per row,
/// starting from `start` and adding the columns in order, as
/// `step(total, v, row)`.
/// With the `parallel` feature, blocks of rows are folded on the rayon pool;
/// each row still sees its values in column order, so the totals match.
fn accumulate_rows(
    columns: &[&Float64Chunked],
    n_rows: usize,
    start: f64,
    step: impl Fn(f64, f64, usize) -> f64 + Sync,
) -> Vec<f64> {
    let accumulate = |offset: usize, totals: &mut [f64]| {
        for ca in columns {
            // `offset` is below `n_rows`, a frame height, so it fits in `i64`.
            let rows = ca.slice(offset as i64, totals.len());
            let mut totals = totals.iter_mut().enumerate();
            for arr in rows.downcast_iter() {
                let chunk = totals.by_ref().take(arr.len());
                if arr.validity().is_none_or(|valid| valid.unset_bits() == 0) {
                    for ((k, total), &v) in chunk.zip(arr.values().iter()) {
                        if !v.is_nan() {
                            *total = step(*total, v, offset + k);
                        }
                    }
                } else {
                    for ((k, total), value) in chunk.zip(arr.iter()) {
                        if let Some(&v) = value
                            && !v.is_nan()
                        {
                            *total = step(*total, v, offset + k);
                        }
                    }
                }
            }
        }
    };
    let mut totals = vec![start; n_rows];
    #[cfg(feature = "parallel")]
    {
        let block = n_rows
            .div_ceil(rayon::current_num_threads() * 4)
            .max(MIN_BLOCK_ROWS);
        totals
            .par_chunks_mut(block)
            .enumerate()
            .for_each(|(b, chunk)| accumulate(b * block, chunk));
    }
    #[cfg(not(feature = "parallel"))]
    accumulate(0, &mut totals);
    totals
}

/// The fewest rows one parallel row-norm task accumulates.
#[cfg(feature = "parallel")]
const MIN_BLOCK_ROWS: usize = 64;

impl Default for Normalizer {
    fn default() -> Self {
        Self::l2()
    }
}

impl Fit<DataFrame> for Normalizer {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;

        if x.width() == 0 {
            return Err(Error::InvalidInput(
                "Normalizer.fit received a DataFrame with 0 columns. \
                 Provide at least one column."
                    .into(),
            ));
        }
        for col in x.columns() {
            if col.dtype() != &DataType::Float64 {
                return Err(Error::InvalidInput(format!(
                    "Normalizer.fit: column '{}' has dtype {}; expected Float64. \
                     Normalizer operates on f64 columns only.",
                    col.name(),
                    col.dtype()
                )));
            }
        }
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for Normalizer {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "Normalizer has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }

        let n_cols = x.width();
        let n_rows = x.height();
        let col_names: Vec<&str> = x.get_column_names().iter().map(|s| s.as_str()).collect();

        let mut inputs: Vec<&Float64Chunked> = Vec::with_capacity(n_cols);
        for name in &col_names {
            let s = x.column(name).map_err(|e| {
                Error::InvalidInput(format!(
                    "Normalizer.transform: column '{}' not found. {}",
                    name, e
                ))
            })?;
            let ca = s.f64().map_err(|e| {
                Error::InvalidInput(format!(
                    "Normalizer.transform: column '{}' has dtype {}; expected Float64. {}",
                    name,
                    s.dtype(),
                    e
                ))
            })?;
            inputs.push(ca);
        }
        // Two passes: every row's norm, then every column scaled by those
        // norms. Each value goes through the same arithmetic in either order,
        // so the parallel build is bit-identical to the sequential one.
        let norms = Self::row_norms(&inputs, n_rows, self.norm);
        if let Some(i) = norms.iter().position(|norm| !norm.divisor.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "Normalizer.transform: row {} norm overflowed or is not finite. \
                 Input values are too large for f64 norm computation.",
                i
            )));
        }
        // Scale the value buffers and keep each column's validity: a null
        // slot holds an arbitrary value whose result stays masked.
        let build = |(ca, name): (&&Float64Chunked, &&str)| -> Column {
            let values: Vec<f64> = ca
                .downcast_iter()
                .flat_map(|arr| arr.values().iter().copied())
                .zip(&norms)
                .map(|(v, norm)| {
                    // Any positive computed norm scales the row; a zero norm
                    // leaves it as is.
                    if norm.divisor > 0.0 && !v.is_nan() {
                        (v / norm.scale) / norm.divisor
                    } else {
                        v
                    }
                })
                .collect();
            Float64Chunked::from_vec_validity((*name).into(), values, ca.rechunk_validity())
                .into_column()
        };
        #[cfg(feature = "parallel")]
        let out_cols: Vec<Column> = inputs.par_iter().zip(&col_names).map(build).collect();
        #[cfg(not(feature = "parallel"))]
        let out_cols: Vec<Column> = inputs.iter().zip(&col_names).map(build).collect();

        DataFrame::new(n_rows, out_cols).map_err(|e| Error::Computation(e.to_string()))
    }
}

impl FeatureNamesOut for Normalizer {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        identity_names(self.fitted, "Normalizer", input_columns)
    }
}

#[cfg(test)]
mod tests {
    proptest::proptest! {
        #[test]
        fn prop_l2_unit_norm(values in proptest::collection::vec(-100.0f64..100.0, 1..30), scale in proptest::sample::select(vec![1e-160, 1e-100, 1.0, 1e100, 1e150])) {
            let values: Vec<f64> = values.into_iter().map(|v| v * scale).collect();
            proptest::prop_assume!(values.iter().any(|v| *v != 0.0));
            let cols = values.iter().enumerate().map(|(i, v)| Column::from(Series::new(format!("x{i}").into(), &[*v]))).collect();
            let df = DataFrame::new(1, cols).unwrap();
            let mut n = Normalizer::l2();
            n.fit(df.clone()).unwrap();
            let out = n.transform(df).unwrap();
            let norm = out.columns().iter().map(|c| c.f64().unwrap().get(0).unwrap().powi(2)).sum::<f64>().sqrt();
            proptest::prop_assert!((norm - 1.0).abs() < 1e-10);
        }
    }

    use super::*;
    use approx::assert_relative_eq;

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[3.0f64, 0.0, 1.0]));
        let b = Column::from(Series::new("b".into(), &[4.0f64, 0.0, 2.0]));
        DataFrame::new(3, vec![a, b]).unwrap()
    }

    #[test]
    fn test_l2_normalization() {
        let mut n = Normalizer::l2();
        let df = make_test_df();

        n.fit(df.clone()).unwrap();
        let result = n.transform(df).unwrap();

        let col_a = result.column("a").unwrap().f64().unwrap();
        let col_b = result.column("b").unwrap().f64().unwrap();
        assert_relative_eq!(col_a.get(0).unwrap(), 0.6, epsilon = 1e-6);
        assert_relative_eq!(col_b.get(0).unwrap(), 0.8, epsilon = 1e-6);
        assert_relative_eq!(col_a.get(1).unwrap(), 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_l1_normalization() {
        let mut n = Normalizer::l1();
        let df = make_test_df();

        n.fit(df.clone()).unwrap();
        let result = n.transform(df).unwrap();

        let col_a = result.column("a").unwrap().f64().unwrap();
        let col_b = result.column("b").unwrap().f64().unwrap();
        assert_relative_eq!(col_a.get(0).unwrap(), 3.0 / 7.0, epsilon = 1e-6);
        assert_relative_eq!(col_b.get(0).unwrap(), 4.0 / 7.0, epsilon = 1e-6);
    }

    #[test]
    fn test_max_normalization() {
        let mut n = Normalizer::max();
        let df = make_test_df();

        n.fit(df.clone()).unwrap();
        let result = n.transform(df).unwrap();

        let col_a = result.column("a").unwrap().f64().unwrap();
        let col_b = result.column("b").unwrap().f64().unwrap();
        assert_relative_eq!(col_a.get(0).unwrap(), 0.75, epsilon = 1e-6);
        assert_relative_eq!(col_b.get(0).unwrap(), 1.0, epsilon = 1e-6);
    }

    /// `Max` norm must use absolute values; rows containing negatives must
    /// normalize by `max(|x_i|)` rather than `max(x_i)` (regression test for
    /// issue #9). The existing `test_max_normalization` only used positive
    /// values, so the bug was hidden.
    #[test]
    fn test_max_normalization_negative_values() {
        let a = Column::from(Series::new("a".into(), &[-5.0f64, 1.0]));
        let b = Column::from(Series::new("b".into(), &[3.0f64, 2.0]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut n = Normalizer::max();
        n.fit(df.clone()).unwrap();
        let result = n.transform(df).unwrap();

        let col_a = result.column("a").unwrap().f64().unwrap();
        let col_b = result.column("b").unwrap().f64().unwrap();

        // Row 0 [-5, 3]: norm = max(|-5|, |3|) = 5.0  -> [-1.0, 0.6]
        assert_relative_eq!(col_a.get(0).unwrap(), -1.0, epsilon = 1e-6);
        assert_relative_eq!(col_b.get(0).unwrap(), 0.6, epsilon = 1e-6);

        // Row 1 [1, 2]: norm = max(|1|, |2|) = 2.0  -> [0.5, 1.0]
        assert_relative_eq!(col_a.get(1).unwrap(), 0.5, epsilon = 1e-6);
        assert_relative_eq!(col_b.get(1).unwrap(), 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_normalizer_with_null_and_nan() {
        // Row 0: [3.0, 4.0] -> norm L2 is 5.0 -> [0.6, 0.8]
        // Row 1: [null, 6.0] -> norm L2 is 6.0 -> [null, 1.0]
        // Row 2: [5.0, NaN] -> norm L2 is 5.0 -> [1.0, NaN]
        let a = Column::from(Series::new("a".into(), &[Some(3.0f64), None, Some(5.0)]));
        let b = Column::from(Series::new(
            "b".into(),
            &[Some(4.0f64), Some(6.0), Some(f64::NAN)],
        ));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut n = Normalizer::l2();
        n.fit(df.clone()).unwrap();
        let result = n.transform(df).unwrap();

        let col_a = result.column("a").unwrap().f64().unwrap();
        let col_b = result.column("b").unwrap().f64().unwrap();

        assert_relative_eq!(col_a.get(0).unwrap(), 0.6, epsilon = 1e-6);
        assert_relative_eq!(col_b.get(0).unwrap(), 0.8, epsilon = 1e-6);

        assert!(col_a.get(1).is_none());
        assert_relative_eq!(col_b.get(1).unwrap(), 1.0, epsilon = 1e-6);

        assert_relative_eq!(col_a.get(2).unwrap(), 1.0, epsilon = 1e-6);
        assert!(col_b.get(2).unwrap().is_nan());
    }

    /// #181, #651: a finite row whose sum of squares (or L1 sum) overflows is
    /// rescaled by its largest component and still scaled to unit norm, rather
    /// than mapped to 0.0 by an infinite norm or rejected.
    #[test]
    fn test_normalizer_overflowing_total_is_rescaled() {
        let df = df!("a" => [1e300_f64, 1e155], "b" => [3e300_f64, 1e155]).unwrap();
        let mut l2 = Normalizer::l2();
        l2.fit(df.clone()).unwrap();
        let out = l2.transform(df).unwrap();
        let a = out.column("a").unwrap().f64().unwrap();
        let b = out.column("b").unwrap().f64().unwrap();
        assert!((a.get(0).unwrap() - 1.0 / 10f64.sqrt()).abs() < 1e-15);
        assert!((b.get(0).unwrap() - 3.0 / 10f64.sqrt()).abs() < 1e-15);
        assert!((a.get(1).unwrap() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15);

        let df = df!("a" => [1e308_f64], "b" => [1e308_f64]).unwrap();
        let mut l1 = Normalizer::l1();
        l1.fit(df.clone()).unwrap();
        let out = l1.transform(df).unwrap();
        assert_eq!(out.column("a").unwrap().f64().unwrap().get(0), Some(0.5));
        assert_eq!(out.column("b").unwrap().f64().unwrap().get(0), Some(0.5));
    }

    /// Regression for #310: a row whose norm is positive but below
    /// `f64::EPSILON` is still scaled to unit norm under every norm.
    #[test]
    fn test_normalizer_tiny_nonzero_row_is_unit_norm() {
        let a = Column::from(Series::new("a".into(), &[1e-20_f64, 1e-16, 0.0]));
        let b = Column::from(Series::new("b".into(), &[2e-20_f64, 1e-16, 0.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();
        for norm in [Norm::L1, Norm::L2, Norm::Max] {
            let mut n = Normalizer::new(norm);
            n.fit(df.clone()).unwrap();
            let out = n.transform(df.clone()).unwrap();
            let col_a = out.column("a").unwrap().f64().unwrap();
            let col_b = out.column("b").unwrap().f64().unwrap();
            for row in 0..2 {
                let vals = [col_a.get(row).unwrap(), col_b.get(row).unwrap()];
                let row_norm = match norm {
                    Norm::L1 => vals[0].abs() + vals[1].abs(),
                    Norm::L2 => vals[0].hypot(vals[1]),
                    Norm::Max => vals[0].abs().max(vals[1].abs()),
                };
                assert_relative_eq!(row_norm, 1.0, epsilon = 1e-12);
            }
            // An all-zero row has no direction and stays zero.
            assert_eq!(col_a.get(2), Some(0.0));
            assert_eq!(col_b.get(2), Some(0.0));
        }
    }

    /// Regression for #367: L2 rows whose squares are subnormal or zero are
    /// still scaled to unit norm.
    #[test]
    fn test_normalizer_l2_subnormal_squares_unit_norm() {
        let tiny = 1.5 * 2f64.powi(-537);
        let a = Column::from(Series::new("a".into(), &[tiny, 1e-170, 3e-170]));
        let b = Column::from(Series::new("b".into(), &[0.0_f64, 0.0, 4e-170]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();
        let mut n = Normalizer::l2();
        n.fit(df.clone()).unwrap();
        let out = n.transform(df).unwrap();
        let col_a = out.column("a").unwrap().f64().unwrap();
        let col_b = out.column("b").unwrap().f64().unwrap();
        assert_relative_eq!(col_a.get(0).unwrap(), 1.0, epsilon = 1e-12);
        assert_relative_eq!(col_a.get(1).unwrap(), 1.0, epsilon = 1e-12);
        assert_eq!(col_b.get(1), Some(0.0));
        assert_relative_eq!(col_a.get(2).unwrap(), 0.6, epsilon = 1e-12);
        assert_relative_eq!(col_b.get(2).unwrap(), 0.8, epsilon = 1e-12);
    }

    /// Regression for rows made only of subnormal components: when the largest
    /// component is subnormal, reconstructing the norm as `scale * divisor`
    /// rounds it back to a whole multiple of `scale`, so each component must
    /// be divided by `scale` first.
    #[test]
    fn test_normalizer_l2_subnormal_components_unit_norm() {
        let t = f64::from_bits(1);
        let a = Column::from(Series::new("a".into(), &[t, t, 2.0 * t]));
        let b = Column::from(Series::new("b".into(), &[t, 2.0 * t, 3.0 * t]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();
        let mut n = Normalizer::l2();
        n.fit(df.clone()).unwrap();
        let out = n.transform(df).unwrap();
        let col_a = out.column("a").unwrap().f64().unwrap();
        let col_b = out.column("b").unwrap().f64().unwrap();
        let expected = [
            (
                std::f64::consts::FRAC_1_SQRT_2,
                std::f64::consts::FRAC_1_SQRT_2,
            ),
            (1.0 / 5.0f64.sqrt(), 2.0 / 5.0f64.sqrt()),
            (2.0 / 13.0f64.sqrt(), 3.0 / 13.0f64.sqrt()),
        ];
        for (row, (want_a, want_b)) in expected.into_iter().enumerate() {
            let got_a = col_a.get(row).unwrap();
            let got_b = col_b.get(row).unwrap();
            assert_relative_eq!(got_a, want_a, epsilon = 1e-12);
            assert_relative_eq!(got_b, want_b, epsilon = 1e-12);
            assert_relative_eq!(got_a.hypot(got_b), 1.0, epsilon = 1e-12);
        }
    }

    /// A frame large enough for rayon to split. Values cycle through
    /// magnitudes (overflowing ones included), signs, NaN, null and an
    /// all-zero row, so every branch of
    /// the row loop is exercised.
    fn wide_frame(rows: usize, cols: usize) -> DataFrame {
        let columns = (0..cols)
            .map(|j| {
                let values: Vec<Option<f64>> = (0..rows)
                    .map(|i| match (i * 31 + j * 7) % 13 {
                        _ if i % 97 == 0 => Some(0.0),
                        0 => None,
                        1 => Some(f64::NAN),
                        2 => Some(1e-170 * (j + 1) as f64),
                        // Rows whose L1 and L2 totals overflow (#651).
                        3 | 4 => Some(1e308 / (j + 1) as f64),
                        k => Some((k as f64 - 6.5) * (i + 1) as f64 / (j + 1) as f64),
                    })
                    .collect();
                Column::from(Series::new(format!("c{j}").into(), values))
            })
            .collect();
        DataFrame::new(rows, columns).unwrap()
    }

    /// `transform` matches a row-by-row reference bit for bit under every
    /// norm. With `--features parallel` this pins the rayon path to the
    /// sequential arithmetic (issue #25).
    #[test]
    fn test_transform_matches_row_by_row_reference_bitwise() {
        let (rows, cols) = (5_000, 12);
        let single = wide_frame(rows, cols);
        // The same rows split over two chunks per column.
        let mut chunked = single.slice(0, rows / 2);
        chunked
            .vstack_mut(&single.slice((rows / 2) as i64, rows - rows / 2))
            .unwrap();
        assert!(chunked.columns()[0].as_materialized_series().n_chunks() > 1);

        for (df, norm) in [single, chunked]
            .into_iter()
            .flat_map(|df| [Norm::L1, Norm::L2, Norm::Max].map(|norm| (df.clone(), norm)))
        {
            let data: Vec<Vec<Option<f64>>> = df
                .columns()
                .iter()
                .map(|c| c.f64().unwrap().iter().collect())
                .collect();
            let mut normalizer = Normalizer::new(norm);
            normalizer.fit(df.clone()).unwrap();
            let out = normalizer.transform(df.clone()).unwrap();

            for i in 0..rows {
                let row: Vec<f64> = data.iter().filter_map(|col| col[i]).collect();
                let rn = Normalizer::row_norm(&row, norm);
                for (j, col) in data.iter().enumerate() {
                    let want = match col[i] {
                        Some(v) if rn.divisor > 0.0 && !v.is_nan() => {
                            Some((v / rn.scale) / rn.divisor)
                        }
                        other => other,
                    };
                    let got = out.columns()[j].f64().unwrap().get(i);
                    assert_eq!(
                        got.map(f64::to_bits),
                        want.map(f64::to_bits),
                        "row {i}, column {j}"
                    );
                }
            }
        }
    }

    /// With several rows holding an infinite value, the error names the first
    /// one, also when the norms are computed out of order on the rayon pool.
    #[test]
    fn test_overflow_error_names_first_bad_row() {
        let rows = 4_000;
        let values: Vec<f64> = (0..rows)
            .map(|i| {
                if i == 1_234 || i == 3_500 {
                    f64::INFINITY
                } else {
                    1.0
                }
            })
            .collect();
        let a = Column::from(Series::new("a".into(), &values));
        let b = Column::from(Series::new("b".into(), &values));
        let df = DataFrame::new(rows, vec![a, b]).unwrap();
        let mut normalizer = Normalizer::l2();
        normalizer.fit(df.clone()).unwrap();
        let err = normalizer.transform(df).unwrap_err().to_string();
        assert!(err.contains("row 1234 "), "got: {err}");
    }
}
