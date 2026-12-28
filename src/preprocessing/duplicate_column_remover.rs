//! Duplicate-column removal.
//!
//! [`DuplicateColumnRemover`] detects columns that are perfect duplicates of an
//! earlier column (same values at every position) and keeps only the first
//! occurrence, in frame order. Duplicates commonly arise from joins, feature
//! engineering, or data export quirks.
//!
//! Comparison requires identical dtypes: a `Int32` column and a `Float64`
//! column are never considered duplicates, even when their values coincide.
//! `NaN` follows polars' total-order semantics: `NaN` is equal to `NaN`.
//!
//! Complexity: `fit` hashes a few sampled rows of every column and compares only
//! columns whose samples tie. When many tie, it hashes all their rows too and
//! compares only columns that share that hash. That is O(rows × columns) for
//! flat dtypes. Nested dtypes, and columns holding nulls under
//! `consider_nulls(true)`, are still compared pair by pair, which is
//! O(rows × columns²) at worst.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{fitted_state, subset_names};
use crate::traits::{Error, Fit, Result, Transform};
use polars::prelude::*;

/// Remove columns that duplicate an earlier column's content.
///
/// Two columns are duplicates when they share the same dtype and every value
/// (including null positions) is identical. Only the leftmost column of each
/// duplicate group is kept; output order matches the input frame order.
///
/// With `consider_nulls = true`, a null in either column is treated as equal
/// to *any* value, so `[1, null]` and `[1, 5]` are duplicates. With the
/// default `consider_nulls = false`, null positions must match exactly, so
/// `[1, null]` and `[1, 5]` are not duplicates.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::duplicate_column_remover::DuplicateColumnRemover;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
/// let a_dup = Column::from(Series::new("a_dup".into(), &[1.0_f64, 2.0, 3.0]));
/// let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
/// let df = DataFrame::new(3, vec![a, a_dup, b])?;
///
/// let mut remover = DuplicateColumnRemover::new();
/// remover.fit(df.clone())?;
/// let cleaned = remover.transform(df)?;
/// assert_eq!(cleaned.width(), 2);
/// assert_eq!(cleaned.get_column_names()[0].as_str(), "a");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DuplicateColumnRemover {
    fitted: bool,
    /// Names of the columns that survived `fit`, in frame order.
    selected_columns: Option<Vec<String>>,
    /// Whether nulls are ignored when comparing columns.
    ///
    /// `false` (default): columns must agree at every position, including
    /// nulls. `true`: a null in either column is treated as equal to any
    /// value, so null positions never make columns differ.
    consider_nulls: bool,
}

impl DuplicateColumnRemover {
    /// Create a new `DuplicateColumnRemover` with strict null handling
    /// (`consider_nulls = false`).
    pub fn new() -> Self {
        Self {
            fitted: false,
            selected_columns: None,
            consider_nulls: false,
        }
    }

    /// Set whether nulls are ignored when comparing columns.
    ///
    /// When `false` (default), two columns are duplicates only if they agree
    /// at every position, including nulls (a null position must match a null
    /// position). When `true`, a null in either column is treated as equal to
    /// any value, so `[1, null]` and `[1, 5]` are considered duplicates.
    ///
    /// In both modes the columns must still share the same dtype; the
    /// null-permissive rule never makes columns of different dtypes
    /// duplicates.
    ///
    /// Changing this after `fit` requires a re-`fit`: the fitted selection is
    /// cleared here so a stale plan cannot be reused.
    pub fn consider_nulls(mut self, b: bool) -> Self {
        self.consider_nulls = b;
        self.fitted = false;
        self.selected_columns = None;
        self
    }
}

impl Default for DuplicateColumnRemover {
    fn default() -> Self {
        Self::new()
    }
}

/// Return whether `b` is a duplicate of `a`.
///
/// Columns of different dtypes are never duplicates. When `consider_nulls` is
/// `true`, a null in either column is treated as equal to any value; otherwise
/// null positions must match exactly. Columns that polars cannot compare
/// (e.g. categoricals with distinct category objects) are treated as not
/// duplicates rather than failing the fit.
fn columns_are_duplicates(a: &Column, b: &Column, consider_nulls: bool) -> Result<bool> {
    if a.dtype() != b.dtype() {
        return Ok(false);
    }
    if consider_nulls {
        let lhs = a.as_materialized_series();
        let rhs = b.as_materialized_series();
        // Element-wise null-aware equality: null == null is true, null vs a
        // value is false (or null). OR with either-side null to make null
        // equal to any value. A comparison error (e.g. categoricals with
        // distinct category objects) means "not duplicates" — never remove a
        // column on a failed comparison (an all-null mask would vacuously
        // count as "all equal").
        let eq = match lhs.equal_missing(rhs) {
            Ok(eq) => eq,
            Err(_) => return Ok(false),
        };
        let either_null = &lhs.is_null() | &rhs.is_null();
        let permissive_eq = &eq | &either_null;
        Ok(permissive_eq.all())
    } else {
        Ok(a.equals_missing(b))
    }
}

/// How many rows of each column are hashed before any columns are compared.
const SAMPLE_ROWS: usize = 64;

/// How many distinct columns of one sample a column is compared with before its
/// rows are hashed, since a few comparisons cost less than a hash.
const DIRECT_COMPARISONS: usize = 4;

/// How many rows [`hash_column`] hashes at a time, which bounds its buffer.
const HASH_BLOCK_ROWS: usize = 1 << 16;

/// Marks a null in a row sample. A value that happens to hash to it only costs
/// an extra comparison.
const NULL_HASH: u64 = 0;

/// Whether `dtype` stores one plain value per row.
///
/// For these dtypes polars hashes two rows alike whenever it compares them as
/// equal: all `NaN` payloads are one value, and so are both zeros.
pub(super) fn is_flat(dtype: &DataType) -> bool {
    dtype.is_primitive()
        || dtype.is_decimal()
        || dtype.is_temporal()
        || dtype.is_categorical()
        || dtype.is_enum()
}

/// Hash each row of `col` into `hashes`, or return `None` for a dtype that is
/// left to pairwise comparison.
fn hash_rows(col: &Column, hashes: &mut Vec<u64>) -> Option<()> {
    if !is_flat(col.dtype()) {
        return None;
    }
    col.vec_hash(PlSeedableRandomStateQuality::fixed(), hashes)
        .ok()
}

/// Hash the given rows of `col`, with [`NULL_HASH`] for nulls.
fn sample_hashes(col: &Column, rows: &IdxCa) -> Option<Vec<u64>> {
    let sample = col.take(rows).ok()?;
    let mut hashes = Vec::new();
    hash_rows(&sample, &mut hashes)?;
    if sample.null_count() > 0 {
        for (hash, is_null) in hashes.iter_mut().zip(sample.is_null().no_null_iter()) {
            if is_null {
                *hash = NULL_HASH;
            }
        }
    }
    Some(hashes)
}

/// Hash every row of `col` into one value.
fn hash_column(col: &Column) -> Option<u64> {
    let mut digest = 0u64;
    let mut hashes = Vec::new();
    for start in (0..col.len()).step_by(HASH_BLOCK_ROWS) {
        hash_rows(&col.slice(start as i64, HASH_BLOCK_ROWS), &mut hashes)?;
        digest = hashes.iter().fold(digest, |digest, hash| {
            digest
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(*hash)
        });
    }
    Some(digest)
}

/// Mark in `dropped` each hashable column that strictly duplicates an earlier
/// hashable one. `samples` holds `None` for the columns to leave alone.
///
/// Hashes only rule pairs out: a column is dropped only after
/// [`columns_are_duplicates`] confirms it, so a collision cannot drop one.
fn drop_strict_duplicates(
    cols: &[Column],
    samples: &[Option<&[u64]>],
    dropped: &mut [bool],
) -> Result<()> {
    let mut groups: PlHashMap<&[u64], Vec<usize>> = PlHashMap::new();
    for (i, sample) in samples.iter().enumerate() {
        if let Some(sample) = sample {
            groups.entry(sample).or_default().push(i);
        }
    }
    let is_duplicate_of_any = |earlier: &[usize], i: usize| -> Result<bool> {
        for &j in earlier {
            if columns_are_duplicates(&cols[j], &cols[i], false)? {
                return Ok(true);
            }
        }
        Ok(false)
    };
    for group in groups.into_values() {
        // Strict equality is transitive for flat dtypes, so a kept column
        // stands in for the ones it already replaced.
        let mut kept: Vec<usize> = Vec::new();
        let mut kept_by_hash: PlHashMap<Option<u64>, Vec<usize>> = PlHashMap::new();
        for i in group {
            if is_duplicate_of_any(&kept, i)? {
                dropped[i] = true;
            } else if kept.len() < DIRECT_COMPARISONS {
                kept.push(i);
            } else {
                let same_hash = kept_by_hash.entry(hash_column(&cols[i])).or_default();
                if is_duplicate_of_any(same_hash, i)? {
                    dropped[i] = true;
                } else {
                    same_hash.push(i);
                }
            }
        }
    }
    Ok(())
}

/// Whether two row samples prove their columns different even when a null
/// equals any value.
fn samples_differ(a: Option<&[u64]>, b: Option<&[u64]>) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return false;
    };
    a.iter()
        .zip(b)
        .any(|(a, b)| a != b && *a != NULL_HASH && *b != NULL_HASH)
}

impl Fit<DataFrame> for DuplicateColumnRemover {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset fitted state up front: if a later fit fails, transform must
        // not silently apply a stale selection from a previous fit.
        self.fitted = false;
        self.selected_columns = None;

        if x.width() == 0 {
            return Err(Error::InvalidInput(
                "DuplicateColumnRemover.fit received a DataFrame with 0 columns. \
                 Provide at least one column."
                    .into(),
            ));
        }
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "DuplicateColumnRemover.fit received a DataFrame with 0 rows. \
                 Provide at least one row."
                    .into(),
            ));
        }

        let cols = x.columns();
        let rows: IdxCa = (0..x.height() as IdxSize)
            .step_by(x.height().div_ceil(SAMPLE_ROWS))
            .collect_ca(PlSmallStr::EMPTY);
        let samples: Vec<_> = cols.iter().map(|c| sample_hashes(c, &rows)).collect();

        // Keep the leftmost column of each duplicate group: a column that
        // duplicates any earlier column is removed. The first column always
        // survives, so `selected` can never be empty.
        let mut dropped = vec![false; cols.len()];
        // Permissive null equality is the strict one for columns without
        // nulls, but with them it is neither hashable nor transitive.
        let hashed: Vec<Option<&[u64]>> = samples
            .iter()
            .zip(cols)
            .map(|(s, col)| {
                s.as_deref()
                    .filter(|_| !(self.consider_nulls && col.has_nulls()))
            })
            .collect();
        drop_strict_duplicates(cols, &hashed, &mut dropped)?;
        if hashed.contains(&None) {
            // Compare the other pairs one by one, against ALL earlier columns
            // and not just the survivors.
            for i in 0..cols.len() {
                for j in 0..i {
                    if dropped[i] {
                        break;
                    }
                    dropped[i] = (hashed[i].is_none() || hashed[j].is_none())
                        && !samples_differ(samples[j].as_deref(), samples[i].as_deref())
                        && columns_are_duplicates(&cols[j], &cols[i], self.consider_nulls)?;
                }
            }
        }

        let selected = cols
            .iter()
            .zip(dropped)
            .filter(|(_, dropped)| !dropped)
            .map(|(col, _)| col.name().to_string())
            .collect();
        self.selected_columns = Some(selected);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for DuplicateColumnRemover {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let cols = fitted_state(
            self.fitted,
            self.selected_columns.as_ref(),
            "DuplicateColumnRemover",
            "transform",
        )?;
        let refs: Vec<&str> = cols.iter().map(|s| s.as_str()).collect();
        x.select(refs)
            .map_err(|e| Error::InvalidInput(e.to_string()))
    }
}

impl FeatureNamesOut for DuplicateColumnRemover {
    /// The columns that survived the last fit, in frame order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        subset_names(
            self.fitted,
            "DuplicateColumnRemover",
            self.selected_columns.as_deref(),
            input_columns,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cells that polars compares as equal in several bit patterns, plus nulls.
    fn cell() -> impl proptest::strategy::Strategy<Value = Option<f64>> {
        let other_nan = f64::from_bits(0xfff8_0000_0000_1234);
        proptest::sample::select(vec![
            None,
            Some(0.0),
            Some(-0.0),
            Some(f64::NAN),
            Some(other_nan),
            Some(1.0),
        ])
    }

    proptest::proptest! {
        /// Hashing must select what comparing every pair of columns selects.
        /// Every column is `base` with up to two cells replaced. Rows 1 and
        /// 199 are not sampled, so many distinct columns share a sample.
        #[test]
        fn prop_matches_pairwise_comparison(
            base in proptest::collection::vec(cell(), 200),
            fill_nulls: bool,
            edits in proptest::collection::vec(
                proptest::collection::vec(
                    (proptest::sample::select(vec![0usize, 1, 199]), cell()),
                    0..3,
                ),
                2..24,
            ),
        ) {
            let cols: Vec<Column> = edits
                .iter()
                .enumerate()
                .map(|(i, edits)| {
                    let mut values = base.clone();
                    if fill_nulls {
                        values.iter_mut().for_each(|v| *v = v.or(Some(2.0)));
                    }
                    for &(row, value) in edits {
                        values[row] = value;
                    }
                    let name = PlSmallStr::from(format!("c{i}"));
                    match i % 4 {
                        // A second dtype, and one that is not hashed.
                        2 => Series::new(name, values).cast(&DataType::Float32).unwrap(),
                        3 => values
                            .iter()
                            .map(|v| v.map(|v| Series::new("".into(), [v])))
                            .collect::<ListChunked>()
                            .with_name(name)
                            .into_series(),
                        _ => Series::new(name, values),
                    }
                    .into()
                })
                .collect();
            for consider_nulls in [false, true] {
                let mut expected = Vec::new();
                for (i, col) in cols.iter().enumerate() {
                    let duplicate = cols[..i]
                        .iter()
                        .any(|c| columns_are_duplicates(c, col, consider_nulls).unwrap());
                    if !duplicate {
                        expected.push(col.name().to_string());
                    }
                }
                let mut remover = DuplicateColumnRemover::new().consider_nulls(consider_nulls);
                remover.fit(DataFrame::new(200, cols.clone()).unwrap()).unwrap();
                proptest::prop_assert_eq!(remover.selected_columns.unwrap(), expected);
            }
        }
    }

    fn make_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let a_dup = Column::from(Series::new("a_dup".into(), &[1.0f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0f64, 5.0, 6.0]));
        DataFrame::new(3, vec![a, a_dup, b]).unwrap()
    }

    #[test]
    fn test_removes_duplicate_float64_columns() {
        let mut remover = DuplicateColumnRemover::new();
        let df = make_df();

        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 2);
        assert_eq!(result.get_column_names()[0].as_str(), "a");
        assert_eq!(result.get_column_names()[1].as_str(), "b");
    }

    #[test]
    fn test_removes_duplicate_string_columns() {
        let s = Column::from(Series::new("s".into(), &["x", "y", "z"]));
        let s_dup = Column::from(Series::new("s_dup".into(), &["x", "y", "z"]));
        let df = DataFrame::new(3, vec![s, s_dup]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        assert_eq!(result.get_column_names()[0].as_str(), "s");
    }

    #[test]
    fn test_columns_differing_at_one_row_are_kept() {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[1.0f64, 9.0, 3.0]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 2);
    }

    #[test]
    fn test_keeps_first_occurrence_of_duplicate_group() {
        // [a, b, a, c, a] -> keeps a, b, c (first occurrences).
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0f64, 5.0, 6.0]));
        let a2 = Column::from(Series::new("a2".into(), &[1.0f64, 2.0, 3.0]));
        let c = Column::from(Series::new("c".into(), &[7.0f64, 8.0, 9.0]));
        let a3 = Column::from(Series::new("a3".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![a, b, a2, c, a3]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        let names: Vec<&str> = result
            .get_column_names()
            .iter()
            .map(|s| s.as_str())
            .collect();
        assert_eq!(names, vec!["a", "b", "c"]);
    }

    #[test]
    fn test_all_unique_columns_pass_through() {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0f64, 5.0, 6.0]));
        let c = Column::from(Series::new("c".into(), &["x", "y", "z"]));
        let df = DataFrame::new(3, vec![a, b, c]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 3);
    }

    #[test]
    fn test_single_column_survives() {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![a]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        assert_eq!(result.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_null_only_columns_are_duplicates() {
        let n1 = Column::from(Series::new("n1".into(), &[None::<f64>, None, None]));
        let n2 = Column::from(Series::new("n2".into(), &[None::<f64>, None, None]));
        let b = Column::from(Series::new("b".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![n1, n2, b]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 2);
        assert_eq!(result.get_column_names()[0].as_str(), "n1");
        assert_eq!(result.get_column_names()[1].as_str(), "b");
    }

    #[test]
    fn test_strict_mode_requires_matching_null_positions() {
        // Strict (default): [1, null] vs [1, 5] are NOT duplicates because the
        // null position does not match.
        let a = Column::from(Series::new("a".into(), &[Some(1.0f64), None]));
        let b = Column::from(Series::new("b".into(), &[Some(1.0f64), Some(5.0)]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 2);
    }

    #[test]
    fn test_strict_mode_null_positions_identical_is_duplicate() {
        let a = Column::from(Series::new("a".into(), &[Some(1.0f64), None]));
        let b = Column::from(Series::new("b".into(), &[Some(1.0f64), None]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 1);
    }

    #[test]
    fn test_permissive_mode_null_equals_any_value() {
        // consider_nulls(true): [1, null] vs [1, 5] ARE duplicates.
        let a = Column::from(Series::new("a".into(), &[Some(1.0f64), None]));
        let b = Column::from(Series::new("b".into(), &[Some(1.0f64), Some(5.0)]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut remover = DuplicateColumnRemover::new().consider_nulls(true);
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        assert_eq!(result.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_permissive_mode_null_only_column_duplicates_value_column() {
        let n = Column::from(Series::new("n".into(), &[None::<f64>, None, None]));
        let v = Column::from(Series::new("v".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![n, v]).unwrap();

        let mut remover = DuplicateColumnRemover::new().consider_nulls(true);
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 1);
    }

    #[test]
    fn test_permissive_mode_still_detects_value_mismatches() {
        // [1, 2] vs [1, 5]: no nulls involved, values differ -> not duplicates.
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0]));
        let b = Column::from(Series::new("b".into(), &[1.0f64, 5.0]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut remover = DuplicateColumnRemover::new().consider_nulls(true);
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 2);
    }

    #[test]
    fn test_strict_mode_shifted_null_positions_not_duplicates() {
        // [1, null] vs [null, 1]: null positions differ -> both survive.
        let a = Column::from(Series::new("a".into(), &[Some(1.0f64), None]));
        let b = Column::from(Series::new("b".into(), &[None, Some(1.0f64)]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 2);
    }

    #[test]
    fn test_permissive_mode_nan_equals_null() {
        // NaN is a value, so permissive mode treats [NaN] and [null] as
        // duplicates; strict mode does not.
        let nan_col = Column::from(Series::new("nan".into(), &[f64::NAN]));
        let null_col = Column::from(Series::new("null".into(), &[None::<f64>]));
        let df = DataFrame::new(1, vec![nan_col, null_col]).unwrap();

        let mut permissive = DuplicateColumnRemover::new().consider_nulls(true);
        permissive.fit(df.clone()).unwrap();
        let result = permissive.transform(df.clone()).unwrap();
        assert_eq!(result.width(), 1);

        let mut strict = DuplicateColumnRemover::new();
        strict.fit(df.clone()).unwrap();
        let result = strict.transform(df).unwrap();
        assert_eq!(result.width(), 2);
    }

    #[test]
    fn test_permissive_mode_non_transitive_null_chain_keeps_only_first() {
        // Permissive null equality is not transitive: [null,1] ~ [2,null] and
        // [2,null] ~ [2,3], so the chain collapses to the first column only.
        let a = Column::from(Series::new("a".into(), &[None, Some(1.0f64)]));
        let b = Column::from(Series::new("b".into(), &[Some(2.0f64), None]));
        let c = Column::from(Series::new("c".into(), &[Some(2.0f64), Some(3.0)]));
        let df = DataFrame::new(2, vec![a, b, c]).unwrap();

        let mut remover = DuplicateColumnRemover::new().consider_nulls(true);
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        assert_eq!(result.get_column_names()[0].as_str(), "a");
    }

    #[test]
    fn test_comparison_error_is_never_a_duplicate() {
        // A failed polars comparison (here: different lengths, no broadcast)
        // must be treated as "not duplicates" — never remove a column, and
        // never fail the fit. Regression: an all-null fallback mask would
        // vacuously count as "all equal" and drop a column.
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &[4.0f64, 5.0]));

        assert!(!columns_are_duplicates(&a, &b, true).unwrap());
        assert!(!columns_are_duplicates(&a, &b, false).unwrap());
    }

    #[test]
    fn test_different_dtypes_not_duplicates() {
        // Same logical content, different dtype: not duplicates.
        let i = Column::from(Series::new("i".into(), &[1i32, 2, 3]));
        let f = Column::from(Series::new("f".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![i, f]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 2);
    }

    #[test]
    fn test_nan_equal_to_nan() {
        // Polars total-order semantics: NaN == NaN.
        let a = Column::from(Series::new("a".into(), &[f64::NAN, 1.0]));
        let b = Column::from(Series::new("b".into(), &[f64::NAN, 1.0]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        let result = remover.transform(df).unwrap();

        assert_eq!(result.width(), 1);
    }

    #[test]
    fn test_transform_before_fit_errors() {
        let remover = DuplicateColumnRemover::new();
        let df = make_df();
        assert!(matches!(remover.transform(df), Err(Error::NotFitted(_))));
    }

    #[test]
    fn test_empty_dataframe_errors() {
        let df = DataFrame::empty();
        let mut remover = DuplicateColumnRemover::new();
        assert!(matches!(remover.fit(df), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn test_transform_missing_column_errors() {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let a_dup = Column::from(Series::new("a_dup".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![a, a_dup]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();

        // Transform input missing the selected column -> InvalidInput error.
        let only_dup = df.select(["a_dup"]).unwrap();
        assert!(matches!(
            remover.transform(only_dup),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn test_refit_resets_state() {
        // After a failed re-fit (empty input), transform must still error
        // with NotFitted rather than applying the first fit's selection.
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let a_dup = Column::from(Series::new("a_dup".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![a, a_dup]).unwrap();

        let mut remover = DuplicateColumnRemover::new();
        remover.fit(df.clone()).unwrap();
        assert!(remover.fit(DataFrame::empty()).is_err());
        assert!(matches!(remover.transform(df), Err(Error::NotFitted(_))));
    }
}
