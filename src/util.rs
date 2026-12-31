//! Shared helpers for transformers operating on `Float64` columns.
//!
//! These utilities exist to keep the per-transformer code free of duplicated
//! column-discovery, validation, and in-place replacement boilerplate.

use std::collections::HashSet;

use polars::prelude::{
    ChunkApply, ChunkFilter, ChunkedArray, Column, DataFrame, DataType, Float64Type, IntoSeries,
    PlHashMap, PlSmallStr, PolarsResult, Series, StringChunked, polars_ensure, polars_err,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::traits::{Error, Result};

/// Return the names of all `Float64` columns in `df`, in frame order.
///
/// Non-`Float64` columns are silently skipped. Transformers that need to
/// surface this as an error should use [`require_f64_columns`] instead.
pub fn numeric_f64_columns(df: &DataFrame) -> Vec<String> {
    df.get_column_names()
        .iter()
        .filter_map(|name| {
            df.column(name)
                .ok()
                .filter(|s| s.dtype() == &DataType::Float64)
                .map(|_| name.to_string())
        })
        .collect()
}

/// The values of `col` if it is `Float64`.
///
/// The dtype is checked first because `Column::f64` expands a constant column
/// to full length, and builds a Polars error, before it reports a mismatch.
pub(crate) fn f64_values(col: &Column) -> Option<&ChunkedArray<Float64Type>> {
    if col.dtype() == &DataType::Float64 {
        col.f64().ok()
    } else {
        None
    }
}

/// The values of `col` if it is `String`. Checks the dtype first, as
/// [`f64_values`] does.
pub(crate) fn str_values(col: &Column) -> Option<&StringChunked> {
    if col.dtype() == &DataType::String {
        col.str().ok()
    } else {
        None
    }
}

/// Every column of `df` as `'name' (dtype)`, comma-separated, for error text.
pub(crate) fn column_dtypes(df: &DataFrame) -> String {
    let columns: Vec<String> = df
        .columns()
        .iter()
        .map(|c| format!("'{}' ({})", c.name(), c.dtype()))
        .collect();
    columns.join(", ")
}

/// Return the names of all `Float64` columns, or an `InvalidInput` error that
/// lists every column and its dtype when none are `Float64`.
///
/// `who` is the transformer name used in the error message
/// (e.g. `"StandardScaler"`), so failures are easy to trace back to the
/// transformer that produced them.
pub fn require_f64_columns(df: &DataFrame, who: &str) -> Result<Vec<String>> {
    let cols = numeric_f64_columns(df);
    if cols.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{who}: no Float64 columns found. This transformer only operates on f64 columns. \
             Available columns: [{}]. Cast non-f64 columns before fitting.",
            column_dtypes(df)
        )));
    }
    Ok(cols)
}

/// The distinct `names` in first-seen order, joined with `+`, or `None` when
/// there are none.
pub(crate) fn joined_names<S: AsRef<str>>(names: impl Iterator<Item = S>) -> Option<String> {
    let mut joined: Vec<S> = Vec::new();
    for name in names {
        if !joined.iter().any(|seen| seen.as_ref() == name.as_ref()) {
            joined.push(name);
        }
    }
    let parts: Vec<&str> = joined.iter().map(AsRef::as_ref).collect();
    (!parts.is_empty()).then(|| parts.join("+"))
}

/// True for `Date` and `Datetime` columns.
pub(crate) fn is_datetime_dtype(dt: &DataType) -> bool {
    matches!(dt, DataType::Date | DataType::Datetime(..))
}

/// Deduplicate while preserving first-seen order.
pub(crate) fn dedup_preserve_order<T: Clone + Eq + std::hash::Hash>(items: &[T]) -> Vec<T> {
    let mut seen = HashSet::new();
    items.iter().filter(|i| seen.insert(*i)).cloned().collect()
}

/// The `Date`/`Datetime` columns a calendar transformer works on: the
/// `configured` ones, checked, or every such column when none are configured.
pub(crate) fn resolve_datetime_columns(
    x: &DataFrame,
    configured: Option<&[String]>,
    who: &str,
) -> Result<Vec<String>> {
    if let Some(columns @ [_, ..]) = configured {
        for col in columns {
            let c = x.column(col).map_err(|e| {
                Error::InvalidInput(format!("{who}.fit: column '{col}' not found. {e}"))
            })?;
            if !is_datetime_dtype(c.dtype()) {
                return Err(Error::InvalidInput(format!(
                    "{who}.fit: column '{col}' has dtype {}; expected Date or Datetime.",
                    c.dtype()
                )));
            }
        }
        return Ok(dedup_preserve_order(columns));
    }
    let discovered: Vec<String> = x
        .columns()
        .iter()
        .filter(|c| is_datetime_dtype(c.dtype()))
        .map(|c| c.name().to_string())
        .collect();
    if discovered.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{who}: no Date or Datetime columns found. This transformer only \
             operates on Date/Datetime columns. Available columns: [{}]. Cast non-date \
             columns before fitting.",
            column_dtypes(x)
        )));
    }
    Ok(discovered)
}

/// A column learned at fit, or the error naming what the transformer `who` was
/// fitted on.
pub(crate) fn fitted_column<'a>(
    x: &'a DataFrame,
    name: &str,
    fitted: &[String],
    who: &str,
) -> Result<&'a Column> {
    x.column(name).map_err(|e| {
        Error::InvalidInput(format!(
            "{who}.transform: column '{name}' not found. The transformer was \
             fitted on columns: {fitted:?}. {e}"
        ))
    })
}

/// The series of a [`fitted_column`]. This expands a constant column to full
/// length, so a check that needs no values uses `fitted_column`.
pub(crate) fn fitted_series<'a>(
    x: &'a DataFrame,
    name: &str,
    fitted: &[String],
    who: &str,
) -> Result<&'a Series> {
    fitted_column(x, name, fitted, who).map(Column::as_materialized_series)
}

/// The `InvalidInput` error for a computed statistic that is not finite.
///
/// `who` names the transformer, as in [`require_f64_columns`], and `what`
/// names the statistic and where it was computed (e.g. `"column 'x' mean"`).
/// Every estimator that rejects an overflowed statistic uses this one message,
/// so callers can match on it (#373).
pub(crate) fn not_finite_error(who: &str, what: &str) -> Error {
    Error::InvalidInput(format!(
        "{who}: {what} overflowed or is not finite. \
         Input values are too large for f64 computation."
    ))
}

/// `Ok(value)` when `value` is finite, else [`not_finite_error`].
pub(crate) fn require_finite(value: f64, who: &str, what: &str) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(not_finite_error(who, what))
    }
}

/// Add `value` to an exact sum held as non-overlapping parts, smallest first
/// (Shewchuk's expansion, as in Python's `math.fsum`).
/// The sum is zero exactly when `parts` is empty. No partial sum may overflow.
pub(crate) fn add_exact(parts: &mut Vec<f64>, value: f64) {
    let mut carry = value;
    let mut kept = 0;
    for i in 0..parts.len() {
        let part = parts[i];
        let (large, small) = if carry.abs() >= part.abs() {
            (carry, part)
        } else {
            (part, carry)
        };
        let next = large + small;
        let error = small - (next - large);
        if error != 0.0 {
            parts[kept] = error;
            kept += 1;
        }
        carry = next;
    }
    parts.truncate(kept);
    if carry != 0.0 {
        parts.push(carry);
    }
}

/// The default `max_terms` budget for transformers that generate one output
/// column per combination of input columns: one million **distinct** terms.
///
/// [`PolynomialFeatures`](crate::preprocessing::polynomial_features::PolynomialFeatures),
/// [`InteractionFeatures`](crate::preprocessing::interaction_features::InteractionFeatures)
/// and [`RatioFeatures`](crate::preprocessing::ratio_features::RatioFeatures)
/// generate a number of terms that grows with a power of the input column
/// count, so a wide frame of a single row can request billions of them. The
/// budget turns such a request into an [`Error::InvalidInput`] before any term
/// is generated. Raise it with each transformer's `max_terms` setter.
///
/// [`CharacterNGramVectorizer`](crate::preprocessing::text::char_ngram_vectorizer::CharacterNGramVectorizer)
/// also uses this budget for the distinct n-grams its vocabulary may hold, not
/// for the number of n-gram occurrences across rows: a corpus of many short
/// documents shares one vocabulary. It pairs the budget with
/// [`DEFAULT_MAX_TERM_BYTES`], because a character n-gram key costs memory in
/// proportion to its length, not to its rank.
pub const DEFAULT_MAX_TERMS: usize = 1_000_000;

/// The default `max_term_bytes` budget for transformers whose generated terms
/// are stored as owned keys: 256 MiB.
///
/// [`CharacterNGramVectorizer`](crate::preprocessing::text::char_ngram_vectorizer::CharacterNGramVectorizer)
/// stores every distinct n-gram as a `Vec<char>`, so a key of length `L` costs
/// `L * size_of::<char>()` bytes of heap plus the allocator's per-allocation
/// header, the `Vec` header, the value and the hash-map slot — about 10 GB for
/// the 50,001 keys of a single 100 KB document under
/// `ngram_range(50_000, 50_000)`, which a term *count* budget admits. This
/// budget bounds that memory directly, and the transformer charges it per key
/// before the key is allocated, so a fit holds at most one budget's worth of
/// keys. Raise it with the transformer's `max_term_bytes` setter.
pub const DEFAULT_MAX_TERM_BYTES: usize = 256 * 1024 * 1024;

/// Default per-document n-gram work budget during `fit` or `transform`.
///
/// [`CharacterNGramVectorizer`](crate::preprocessing::text::char_ngram_vectorizer::CharacterNGramVectorizer)
/// counts candidate characters.
/// [`CountVectorizer`](crate::preprocessing::text::count_vectorizer::CountVectorizer)
/// and [`TFIDFVectorizer`](crate::preprocessing::text::tfidf_vectorizer::TFIDFVectorizer)
/// count candidate UTF-8 bytes, including joining spaces. Each occurrence
/// counts, even when the same n-gram repeats within a document.
///
/// This bounds time, not memory. Memory budgets cannot see a document that
/// offers few distinct keys but walks a huge number of occurrences:
/// `"a".repeat(1500)` under `ngram_range(1, 1500)` holds only 1,500 distinct
/// terms, about 130 KB, yet reaches them through 563,625,500 characters of
/// hashing. The transformer rejects such a document before generating its
/// first n-gram. Raise the budget with the `max_ngram_work` setter.
pub const DEFAULT_MAX_NGRAM_WORK: usize = 256 * 1024 * 1024;

/// Default work limit across all columns in one rolling transform.
/// See [`RollingAggregator::max_rolling_work`](crate::time_series::rolling::RollingAggregator::max_rolling_work)
/// for the cost of each statistic.
pub const DEFAULT_MAX_ROLLING_WORK: usize = 100_000_000;

/// The number of pairs `(i, j)` with `i < j` among `n` items, plus the `n`
/// pairs with `i == j` when `include_self` is set, or `None` when the count
/// overflows `usize`.
fn pair_count(n: usize, include_self: bool) -> Option<usize> {
    let n = n as u128;
    let pairs = if include_self {
        n * (n + 1) / 2
    } else {
        n * n.saturating_sub(1) / 2
    };
    usize::try_from(pairs).ok()
}

/// Reject a configuration that would generate more than `max_terms` terms,
/// before the caller generates any of them.
///
/// `terms` is `None` when the caller's checked count overflowed `usize`, which
/// is always over the budget. `who` names the calling transformer.
pub(crate) fn check_term_count(who: &str, terms: Option<usize>, max_terms: usize) -> Result<()> {
    match terms {
        Some(terms) if terms <= max_terms => Ok(()),
        Some(terms) => Err(Error::InvalidInput(format!(
            "{who}: the configuration would generate {terms} terms, over the max_terms \
             budget of {max_terms}. Reduce the generated terms, or raise the budget with \
             .max_terms(n) when the memory is available."
        ))),
        None => Err(Error::InvalidInput(format!(
            "{who}: the number of generated terms overflows usize, over the max_terms \
             budget of {max_terms}. Reduce the generated terms."
        ))),
    }
}

/// Check both limits before formatting pair names, including for a
/// deserialized plan that may never have passed through fit.
pub(crate) fn check_pair_budgets(
    who: &str,
    columns: &[String],
    separator: &str,
    include_self: bool,
    directions: usize,
    max_terms: usize,
) -> Result<()> {
    if columns.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{who}: expected at least one fitted column."
        )));
    }
    check_term_count(
        who,
        pair_count(columns.len(), include_self).and_then(|n| n.checked_mul(directions)),
        max_terms,
    )?;
    check_generated_name_bytes(
        who,
        pair_name_bytes(columns, separator, include_self, directions),
    )
    .map(drop)
}

/// Total UTF-8 bytes for pair names, including separators and reciprocals.
fn pair_name_bytes(
    columns: &[String],
    separator: &str,
    include_self: bool,
    directions: usize,
) -> Option<usize> {
    let n = columns.len();
    let pairs = pair_count(n, include_self)?;
    if pairs == 0 {
        return Some(0);
    }

    // Each source name occurs once with every other name, and twice more
    // when a self pair is included. Reciprocals repeat the entire byte cost.
    let occurrences = n
        .saturating_sub(1)
        .checked_add(if include_self { 2 } else { 0 })?;
    let source_bytes = columns
        .iter()
        .try_fold(0usize, |sum, name| sum.checked_add(name.len()))?;
    source_bytes
        .checked_mul(occurrences)?
        .checked_add(pairs.checked_mul(separator.len())?)?
        .checked_mul(directions)
}

/// Reject an overflowing or excessive sum of generated name lengths.
pub(crate) fn check_generated_name_bytes(who: &str, bytes: Option<usize>) -> Result<usize> {
    bytes
        .filter(|&n| n <= DEFAULT_MAX_OUTPUT_NAME_BYTES)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "{who}: generated names exceed the {DEFAULT_MAX_OUTPUT_NAME_BYTES}-byte budget. \
                 Select fewer columns, reduce expansion, or shorten column names."
            ))
        })
}

/// Check names before appending columns because `DataFrame::with_column`
/// would replace an existing column with the same name.
pub(crate) fn check_generated_name_collisions(
    input: &DataFrame,
    generated: impl IntoIterator<Item = String>,
    operation: &str,
) -> Result<()> {
    let mut used: HashSet<String> = input
        .get_column_names()
        .iter()
        .map(|name| name.to_string())
        .collect();
    for name in generated {
        if used.contains(&name) {
            return Err(Error::InvalidInput(format!(
                "{operation}: generated column '{name}' collides with an existing input \
                 column or a previously generated column. Rename the conflicting column(s) \
                 or choose different column names."
            )));
        }
        used.insert(name);
    }
    Ok(())
}

/// A frame that a transformer is adding columns to or replacing columns in.
///
/// `DataFrame::with_column`, and `replace` with another dtype, drop the frame's
/// cached name index. A loop that looks up one column and writes one column
/// then rehashes every name per step, which is quadratic in the frame width.
/// This keeps a single index for the whole loop. Like the frame, it frees a
/// replaced column at once.
pub(crate) struct ColumnMap {
    height: usize,
    columns: Vec<Column>,
    index: PlHashMap<PlSmallStr, usize>,
}

impl ColumnMap {
    pub(crate) fn new(df: DataFrame) -> Self {
        let height = df.height();
        let columns = df.into_columns();
        let index = columns
            .iter()
            .enumerate()
            .map(|(i, column)| (column.name().clone(), i))
            .collect();
        Self {
            height,
            columns,
            index,
        }
    }

    pub(crate) fn column(&self, name: &str) -> PolarsResult<&Column> {
        match self.index.get(name) {
            Some(&i) => Ok(&self.columns[i]),
            None => Err(polars_err!(col_not_found = name)),
        }
    }

    /// Replace the column of the same name, or append `column`.
    pub(crate) fn with_column(&mut self, column: Column) -> PolarsResult<()> {
        polars_ensure!(
            column.len() == self.height,
            ShapeMismatch: "unable to add a column of length {} to a DataFrame of height {}",
            column.len(), self.height
        );
        match self.index.get(column.name()) {
            Some(&i) => self.columns[i] = column,
            None => {
                self.index.insert(column.name().clone(), self.columns.len());
                self.columns.push(column);
            }
        }
        Ok(())
    }

    /// Replace the existing column `name`; the new column takes that name.
    pub(crate) fn replace(&mut self, name: &str, column: Column) -> PolarsResult<()> {
        self.column(name)?;
        self.with_column(column.with_name(name.into()))
    }

    pub(crate) fn finish(self) -> Result<DataFrame> {
        DataFrame::new(self.height, self.columns).map_err(|e| Error::Computation(e.to_string()))
    }
}

/// Whether `ca` has a non-null, finite value. Stops at the first one.
pub(crate) fn has_finite_value(ca: &ChunkedArray<Float64Type>) -> bool {
    ca.downcast_iter()
        .any(|arr| arr.non_null_values_iter().any(f64::is_finite))
}

/// The values at the ascending, fractional `indexes` of the sorted `keys`,
/// interpolated as `percentile_sorted` does. Reorders `keys`.
pub(crate) fn interpolate_ranks<const N: usize>(keys: &mut [i64], indexes: [f64; N]) -> [f64; N] {
    let mut start = 0;
    indexes.map(|index| {
        let rank = index as usize;
        let frac = index - rank as f64;
        let (lower, next) = select_with_next(&mut keys[start..], rank - start);
        start = rank;
        match next {
            Some(upper) if frac > 0.0 => lower * (1.0 - frac) + upper * frac,
            _ => lower,
        }
    })
}

/// The non-null, finite values of a `Float64` column.
///
/// Returns the column unchanged when every value is already finite, so the
/// common case costs one scan instead of a copy. `who` names the calling
/// transformer for error context.
pub(crate) fn finite_f64_values(
    ca: &ChunkedArray<Float64Type>,
    who: &str,
) -> Result<ChunkedArray<Float64Type>> {
    // Whole blocks without an early exit, so that the test vectorizes.
    let all_finite = |block: &[f64]| block.iter().fold(true, |all, v| all & v.is_finite());
    if ca.null_count() == 0
        && ca
            .downcast_iter()
            .all(|arr| arr.values().as_slice().chunks(1024).all(all_finite))
    {
        return Ok(ca.clone());
    }
    ca.filter(&ca.is_finite())
        .map_err(|e| Error::Computation(format!("{who}: failed to filter non-finite values. {e}")))
}

/// The bits of `v` as an integer that sorts as [`f64::total_cmp`] does.
/// Integers sort up to twice as fast as floats compared with `total_cmp`.
fn sort_key(v: f64) -> i64 {
    let bits = v.to_bits() as i64;
    // Flip the magnitude bits of a negative value.
    bits ^ (((bits >> 63) as u64) >> 1) as i64
}

/// The value whose [`sort_key`] is `key`.
pub(crate) fn from_sort_key(key: i64) -> f64 {
    f64::from_bits((key ^ (((key >> 63) as u64) >> 1) as i64) as u64)
}

/// Overwrite `keys` with the [`sort_key`]s of the non-null values of `ca` that
/// pass `keep`, in row order.
pub(crate) fn copy_sort_keys(
    ca: &ChunkedArray<Float64Type>,
    keep: impl Fn(f64) -> bool,
    keys: &mut Vec<i64>,
) {
    keys.clear();
    keys.reserve(ca.len());
    for arr in ca.downcast_iter() {
        let values = arr.values().as_slice();
        let validity = arr.validity().filter(|bits| bits.unset_bits() > 0);
        if validity.is_none() && values.iter().fold(true, |all, &v| all & keep(v)) {
            keys.extend(values.iter().map(|&v| sort_key(v)));
            continue;
        }
        // Write every key and step past the kept ones, so that scattered
        // missing cells cost no branch mispredictions.
        let mut end = keys.len();
        keys.resize(end + values.len(), 0);
        let mut push = |v: f64, valid: bool| {
            keys[end] = sort_key(v);
            end += usize::from(valid & keep(v));
        };
        match validity {
            None => values.iter().for_each(|&v| push(v, true)),
            Some(bits) => values.iter().zip(bits).for_each(|(&v, ok)| push(v, ok)),
        }
        keys.truncate(end);
    }
}

/// The value at position `rank` of the sorted `keys`, and the next one, if
/// any. Reorders `keys` so that everything from `rank` on follows it, which
/// lets a caller select ascending ranks from ever shorter tails.
pub(crate) fn select_with_next(keys: &mut [i64], rank: usize) -> (f64, Option<f64>) {
    let (_, &mut key, rest) = keys.select_nth_unstable(rank);
    let next = rest.iter().min().map(|&next| from_sort_key(next));
    (from_sort_key(key), next)
}

/// The fewest cells worth a task of their own in [`map_columns`].
#[cfg(feature = "parallel")]
const MIN_TASK_CELLS: usize = 1 << 14;

/// The keys the tasks of [`map_columns`] may hold together (512 MiB), unless
/// one column alone has more.
#[cfg(feature = "parallel")]
const MAX_SCRATCH_KEYS: usize = 1 << 26;

/// Apply `f` to each of `columns`, which have the same length, and return the
/// results in order, or the error of the first column that fails.
///
/// `f` also gets a buffer for [`copy_sort_keys`], reused from column to column.
/// With the `parallel` feature the columns of a large enough frame are spread
/// over the rayon pool.
pub(crate) fn map_columns<T: Send>(
    columns: &[&ChunkedArray<Float64Type>],
    f: impl Fn(&ChunkedArray<Float64Type>, &mut Vec<i64>) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    #[cfg(feature = "parallel")]
    {
        let rows = columns.first().map_or(0, |ca| ca.len()).max(1);
        if rows.saturating_mul(columns.len()) >= 2 * MIN_TASK_CELLS {
            let mut out = Vec::with_capacity(columns.len());
            for group in columns.chunks((MAX_SCRATCH_KEYS / rows).max(1)) {
                let results: Vec<Result<T>> = group
                    .par_iter()
                    .with_min_len((MIN_TASK_CELLS / rows).max(1))
                    .map_init(Vec::new, |keys, ca| f(ca, keys))
                    .collect();
                for result in results {
                    out.push(result?);
                }
            }
            return Ok(out);
        }
    }
    let mut keys = Vec::new();
    columns.iter().map(|ca| f(ca, &mut keys)).collect()
}

/// Apply a per-element f64 transform to a single named column of `df`,
/// replacing the column in place.
///
/// `f` maps each non-null `f64` value to its replacement; nulls are preserved.
/// `who` names the calling transformer and `op` the method being run
/// (`"transform"` or `"inverse_transform"`) for error context.
///
/// This collapses the `column(name).unwrap()` → `f64().unwrap()` →
/// `replace(...).unwrap()` boilerplate that would otherwise be duplicated in
/// every f64-based transformer's `transform` implementation.
pub fn replace_f64_column<F>(
    df: &mut DataFrame,
    name: &str,
    who: &str,
    op: &str,
    f: F,
) -> Result<()>
where
    F: Fn(f64) -> f64,
{
    let ca = f64_column(df, name, who, op)?;
    // `f` never yields a null, so map the value buffers and reuse the input's
    // validity instead of rebuilding a nullable array element by element.
    // Null slots hold arbitrary values that `f` also sees, but their results
    // stay masked, and every caller's `f` is plain arithmetic that cannot
    // panic.
    let mapped = ca.apply_values(&f);
    replace_column(df, name, who, op, mapped)
}

/// The named `Float64` column of `df`, with the shared not-found and dtype
/// errors of [`replace_f64_column`] and [`replace_f64_column_opt`].
pub(crate) fn f64_column<'a>(
    df: &'a DataFrame,
    name: &str,
    who: &str,
    op: &str,
) -> Result<&'a ChunkedArray<Float64Type>> {
    let s = df
        .column(name)
        .map_err(|_| Error::InvalidInput(format!("{who}.{op}: column '{name}' not found")))?;
    s.f64().map_err(|_| {
        Error::InvalidInput(format!(
            "{who}.{op}: column '{name}' has dtype {}; expected Float64",
            s.dtype()
        ))
    })
}

/// Replace the named column of `df` with `mapped`.
pub(crate) fn replace_column(
    df: &mut DataFrame,
    name: &str,
    who: &str,
    op: &str,
    mapped: ChunkedArray<Float64Type>,
) -> Result<()> {
    df.replace(name, mapped.into_series().into()).map_err(|e| {
        Error::Computation(format!(
            "{who}.{op}: failed to replace column '{name}'. {e}"
        ))
    })?;
    Ok(())
}

/// Like [`replace_f64_column`], but refuses to turn finite input into `±inf`.
///
/// Scalers use this in `transform`: a finite value divided by a small fitted
/// scale can pass `f64::MAX` and come back as `±inf`. Rather than return that
/// silently, this returns `Error::InvalidInput` naming the column and the
/// first offending value, and leaves `df` unchanged. Non-finite input (NaN,
/// `±inf`) still passes through as before, and so does a NaN result (for
/// example from parameters fitted on `±inf` input, which is the input policy's
/// concern rather than an overflow); nulls stay null.
pub(crate) fn replace_f64_column_finite<F>(
    df: &mut DataFrame,
    name: &str,
    who: &str,
    op: &str,
    f: F,
) -> Result<()>
where
    F: Fn(f64) -> f64,
{
    let ca = f64_column(df, name, who, op)?;
    // Map the value buffers as `replace_f64_column` does (#628).
    let mapped = ca.apply_values(&f);
    check_no_overflow(ca, &mapped, name, who, op)?;
    replace_column(df, name, who, op, mapped)
}

/// Reject a finite value of `input` that `output`, its element-wise image,
/// holds as `±inf`, as [`replace_f64_column_finite`] does. Scans input and
/// output slices together. Null slots hold arbitrary values, so a hit is
/// confirmed against the validity bitmap before it is reported.
pub(crate) fn check_no_overflow(
    input: &ChunkedArray<Float64Type>,
    output: &ChunkedArray<Float64Type>,
    name: &str,
    who: &str,
    op: &str,
) -> Result<()> {
    for (input, output) in input.downcast_iter().zip(output.downcast_iter()) {
        let (vals, outs) = (input.values().as_slice(), output.values().as_slice());
        let overflowed = |(v, r): (&f64, &f64)| r.is_infinite() && v.is_finite();
        // Branchless over the output alone, so it vectorizes; an infinite
        // output is rare and only then are the inputs and validity read.
        if !outs.iter().fold(false, |acc, r| acc | r.is_infinite()) {
            continue;
        }
        for (i, (v, r)) in vals.iter().zip(outs).enumerate() {
            if overflowed((v, r)) && input.validity().is_none_or(|bits| bits.get_bit(i)) {
                return Err(Error::InvalidInput(format!(
                    "{who}.{op}: column '{name}': finite value {v:e} becomes {r} \
                     when scaled with the fitted parameters (the result is outside \
                     the f64 range)"
                )));
            }
        }
    }
    Ok(())
}

/// Apply a per-element optional f64 transform to a single named column of `df`,
/// replacing the column in place.
///
/// Unlike [`replace_f64_column`], `f` may return `None` to emit a null,
/// letting callers map sentinel values such as `NaN` to missing data instead
/// of a computed value. Input nulls never reach `f` and stay null.
/// `who` names the calling transformer and `op` the method being run for
/// error context.
pub fn replace_f64_column_opt<F>(
    df: &mut DataFrame,
    name: &str,
    who: &str,
    op: &str,
    f: F,
) -> Result<()>
where
    F: Fn(f64) -> Option<f64>,
{
    let ca = f64_column(df, name, who, op)?;
    let mapped: ChunkedArray<Float64Type> = ca.iter().map(|opt| opt.and_then(&f)).collect();
    replace_column(df, name, who, op, mapped)
}

/// The `f64` values of `s`; `who` names the calling transformer.
fn as_f64<'a>(s: &'a Series, who: &str) -> Result<&'a ChunkedArray<Float64Type>> {
    s.f64().map_err(|e| {
        Error::InvalidInput(format!(
            "{who}: expected f64 series for column '{}'. {e}",
            s.name()
        ))
    })
}

/// Raise every non-null `f64` element of `s` to the integer power `exp`.
///
/// `who` names the calling transformer so failures are easy to trace.
/// Nulls are preserved; the returned series keeps the input's name.
pub(crate) fn series_pow(s: &Series, exp: usize, who: &str) -> Result<Series> {
    let ca = as_f64(s, who)?;
    let exp_f64 = exp as f64;
    let result: ChunkedArray<Float64Type> =
        ca.iter().map(|opt| opt.map(|v| v.powf(exp_f64))).collect();
    Ok(result.into_series())
}

/// Return `Error::InvalidInput` when a generated term is not finite at a row
/// where every factor it was computed from is finite: the power or product
/// overflowed `f64` (#554).
///
/// `term` is the computed column and `factors` the input columns it came
/// from; `who` names the transformer and `term_name` the generated column.
/// The common case costs one branch-free pass over the term's value buffer.
/// When that pass finds a non-finite value, rows are ruled out on the raw
/// value buffers, chunk by chunk, and only a candidate row is checked
/// against the validity masks, so NaN or inf input that the term carries
/// through stays cheap.
/// Nulls, and non-finite input that the term carries through, are left as
/// they are.
pub(crate) fn check_term_finite(
    term: &Series,
    factors: &[&Series],
    who: &str,
    term_name: &str,
) -> Result<()> {
    let ca = term.f64().map_err(|e| {
        Error::Computation(format!(
            "{who}: expected an f64 term for '{term_name}'. {e}"
        ))
    })?;
    // A value is not finite when its exponent bits are all ones; adding one
    // to that exponent carries into the sign bit. Integer-only, so it
    // vectorizes on every target.
    const EXP: u64 = 0x7ff0_0000_0000_0000;
    let any_non_finite = ca.downcast_iter().any(|arr| {
        let carry = arr
            .values()
            .as_slice()
            .iter()
            .fold(0u64, |acc, v| acc | ((v.to_bits() & EXP) + (1 << 52)));
        carry >> 63 != 0
    });
    if !any_non_finite {
        return Ok(());
    }
    let factor_cas = factors
        .iter()
        .map(|f| {
            f.f64().map_err(|e| {
                Error::Computation(format!(
                    "{who}: expected f64 series for column '{}'. {e}",
                    f.name()
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let hit = first_overflow_row(ca, &factor_cas);
    let Some(row) = hit else { return Ok(()) };
    let value = ca.get(row).unwrap_or(f64::NAN);
    let mut named: Vec<String> = Vec::with_capacity(factors.len());
    for (f, fca) in factors.iter().zip(&factor_cas) {
        let entry = format!("'{}' = {:e}", f.name(), fca.get(row).unwrap_or(f64::NAN));
        if !named.contains(&entry) {
            named.push(entry);
        }
    }
    Err(Error::InvalidInput(format!(
        "{who}.transform: term '{term_name}' overflows at row {row}: \
         finite input ({}) gives {value}, which is outside the f64 range. \
         Scale the input columns down before generating features.",
        named.join(", ")
    )))
}

/// The first row where `term` is not finite while every factor is finite,
/// with the term and all factors non-null.
///
/// Walks the arrays in segments where no chunk boundary falls, so each
/// segment compares plain value slices; a row is checked against the
/// validity masks only when its raw values already match. Chunk boundaries
/// may differ between the term and the factors (a frame concatenated
/// without rechunking).
fn first_overflow_row(
    term: &ChunkedArray<Float64Type>,
    factors: &[&ChunkedArray<Float64Type>],
) -> Option<usize> {
    struct Cursor<'a> {
        chunks: Vec<&'a [f64]>,
        chunk: usize,
        offset: usize,
    }
    impl<'a> Cursor<'a> {
        fn new(ca: &'a ChunkedArray<Float64Type>) -> Self {
            let chunks = ca.downcast_iter().map(|a| a.values().as_slice()).collect();
            Cursor {
                chunks,
                chunk: 0,
                offset: 0,
            }
        }
        /// The rest of the current chunk, skipping empty chunks.
        fn rest(&mut self) -> &'a [f64] {
            while self.chunk < self.chunks.len() && self.offset == self.chunks[self.chunk].len() {
                self.chunk += 1;
                self.offset = 0;
            }
            self.chunks
                .get(self.chunk)
                .map_or(&[], |c| &c[self.offset..])
        }
    }
    if factors.iter().any(|f| f.len() != term.len()) {
        return None;
    }
    let mut cursors: Vec<Cursor> = std::iter::once(term)
        .chain(factors.iter().copied())
        .map(Cursor::new)
        .collect();
    let mut slices: Vec<&[f64]> = Vec::with_capacity(cursors.len());
    let mut row = 0;
    while row < term.len() {
        slices.clear();
        slices.extend(cursors.iter_mut().map(Cursor::rest));
        let seg = slices.iter().map(|s| s.len()).min().unwrap_or(0);
        if seg == 0 {
            return None;
        }
        let (t, fs) = slices.split_first()?;
        let found = (0..seg).find(|&i| {
            !t[i].is_finite()
                && fs.iter().all(|f| f[i].is_finite())
                && term.get(row + i).is_some()
                && factors.iter().all(|f| f.get(row + i).is_some())
        });
        if let Some(i) = found {
            return Some(row + i);
        }
        for c in &mut cursors {
            c.offset += seg;
        }
        row += seg;
    }
    None
}

/// Element-wise product of two `f64` series.
///
/// `who` names the calling transformer for error context. The returned
/// series has no name set yet (callers typically rename it). If either
/// input is null at a given row, the output is null at that row; NaN
/// values are propagated by the underlying `f64` multiplication.
pub(crate) fn series_mul(a: &Series, b: &Series, who: &str) -> Result<Series> {
    let ca_a = as_f64(a, who)?;
    let ca_b = as_f64(b, who)?;
    let result: ChunkedArray<Float64Type> = ca_a
        .iter()
        .zip(ca_b.iter())
        .map(|(opt_a, opt_b)| match (opt_a, opt_b) {
            (Some(va), Some(vb)) => Some(va * vb),
            _ => None,
        })
        .collect();
    Ok(result.into_series())
}

/// Element-wise ratio of two `f64` series with an additive divisor floor.
///
/// Computes `a / (b + epsilon)` element-wise. The `epsilon` floor prevents
/// division-by-zero producing `NaN`/`Inf` when the divisor is exactly `0.0`;
/// set it to `0.0` to disable the floor (divisions by zero then yield
/// `±Inf`/`NaN` per IEEE-754 semantics).
///
/// The floor is sign-aware: `epsilon` is applied with the divisor's sign
/// (`b + copysign(epsilon, b)`), so a small negative divisor is moved
/// further from zero and keeps its sign — it is never flipped positive. As a
/// consequence the floor cannot be cancelled by a divisor of exactly
/// `-epsilon`.
///
/// Precondition: `epsilon` must be finite and non-negative (callers are
/// expected to validate this; a `NaN` epsilon would produce an all-`NaN`
/// output).
///
/// `who` names the calling transformer for error context. The returned
/// series has no name set yet (callers typically rename it). If either
/// input is null at a given row, the output is null at that row; NaN
/// values are propagated by the underlying `f64` division. A quotient of
/// finite inputs with a nonzero adjusted divisor returns an error if it
/// overflows. `output_name` identifies the generated column in that error.
pub(crate) fn series_div(
    a: &Series,
    b: &Series,
    epsilon: f64,
    who: &str,
    output_name: &str,
) -> Result<Series> {
    let ca_a = as_f64(a, who)?;
    let ca_b = as_f64(b, who)?;
    let result: ChunkedArray<Float64Type> = ca_a
        .iter()
        .zip(ca_b.iter())
        .enumerate()
        .map(|(row, (opt_a, opt_b))| match (opt_a, opt_b) {
            (Some(va), Some(vb)) => {
                let denom = vb + epsilon.copysign(vb);
                let quotient =
                    if denom.is_finite() || !vb.is_finite() || !va.is_finite() || epsilon == 0.0 {
                        va / denom
                    } else {
                        // denom overflowed to +/-inf, but both operands are finite and
                        // epsilon is non-zero: the ratio itself may still be representable.
                        // Rewrite a/(b + s*e) as (a/b)/(1 + s*e/b) to avoid the overflow.
                        let sign_eps = epsilon.copysign(vb);
                        (va / vb) / (1.0 + sign_eps / vb)
                    };
                if quotient.is_infinite() && va.is_finite() && vb.is_finite() && denom != 0.0 {
                    return Err(Error::Computation(format!(
                        "{who}.transform: ratio column '{output_name}' overflowed at row {row}."
                    )));
                }
                Ok(Some(quotient))
            }
            _ => Ok(None),
        })
        .collect::<Result<_>>()?;
    Ok(result.into_series())
}

/// The default `max_output_cells` budget for transformers that build a dense
/// `Float64` output: 100 million cells, about 800 MB of values.
///
/// [`OneHotEncoder`](crate::preprocessing::encoder::OneHotEncoder),
/// [`FeatureHasher`](crate::preprocessing::feature_hasher::FeatureHasher), and
/// the text vectorizers emit one column per category, bucket, or vocabulary
/// term, so their output grows as rows times features. The budget turns an
/// input that would need gigabytes into an [`Error::InvalidInput`] before
/// anything is allocated. Raise it with each transformer's `max_output_cells`
/// setter.
pub const DEFAULT_MAX_OUTPUT_CELLS: usize = 100_000_000;

/// Generated column names may total up to 256 MiB of UTF-8 text by default.
/// This limit is fixed for interaction, ratio, and polynomial features.
/// Intermediate copies and collection overhead can increase peak memory use.
///
/// [`OneHotEncoder`](crate::preprocessing::encoder::OneHotEncoder) uses this
/// as its default `max_output_name_bytes` budget.
///
/// One-hot output names are `{column}_{category}` strings, one per emitted
/// column, so a few long categories or many short ones can demand gigabytes of
/// names before a single cell is written, independently of the
/// [`DEFAULT_MAX_OUTPUT_CELLS`] budget on the values. The encoder sums the
/// UTF-8 bytes of every name it would emit during `fit`, `transform`, and
/// feature-name projection, and rejects a plan over budget with an
/// [`Error::InvalidInput`] before allocating any name. Raise it with the
/// encoder's `max_output_name_bytes` setter.
pub const DEFAULT_MAX_OUTPUT_NAME_BYTES: usize = 256 * 1024 * 1024;

/// Default limit on UTF-8 bytes added by regex replacements in one
/// [`StringCleaner`](crate::StringCleaner) transform (256 MiB).
pub const DEFAULT_MAX_REPLACEMENT_WORK: usize = 256 * 1024 * 1024;

/// Reject a dense output of `rows` by `features` cells that exceeds
/// `max_cells`, before the caller allocates it.
///
/// The product uses checked arithmetic, so a shape whose cell count overflows
/// `usize` is rejected instead of wrapping to a small number. `who` names the
/// calling transformer and starts the message, so a wrapper can relabel it.
pub(crate) fn check_output_cells(
    who: &str,
    rows: usize,
    features: usize,
    max_cells: usize,
) -> Result<()> {
    match rows.checked_mul(features) {
        Some(cells) if cells <= max_cells => Ok(()),
        Some(cells) => Err(Error::InvalidInput(format!(
            "{who}: the dense output would have {rows} rows x {features} columns = \
             {cells} cells, over the max_output_cells budget of {max_cells}. \
             Reduce the number of output columns or rows, or raise the budget \
             with .max_output_cells(n)."
        ))),
        None => Err(Error::InvalidInput(format!(
            "{who}: the dense output of {rows} rows x {features} columns overflows \
             the cell count, over the max_output_cells budget of {max_cells}. \
             Reduce the number of output columns or rows."
        ))),
    }
}

/// Lossless serde helpers for `f64` fields that can legitimately hold non-finite
/// values (`+inf`, `-inf`, or `NaN`).
///
/// Binary formats (MessagePack, bincode, etc.) write and read native `f64`
/// values unchanged. Human-readable formats (such as JSON, which otherwise
/// serializes non-finite floats as `null`) encode finite values as native
/// numbers and non-finite values as `"inf"`, `"-inf"`, or `"NaN"`.
#[cfg(feature = "serde")]
pub(crate) mod serde_f64 {
    use serde::ser::SerializeSeq;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Serialize an `f64`, encoding non-finite values as strings in
    /// human-readable formats while keeping binary formats unchanged.
    pub(crate) fn serialize<S: Serializer>(
        value: &f64,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        if !serializer.is_human_readable() || value.is_finite() {
            serializer.serialize_f64(*value)
        } else if value.is_nan() {
            serializer.serialize_str("NaN")
        } else if value.is_sign_positive() {
            serializer.serialize_str("inf")
        } else {
            serializer.serialize_str("-inf")
        }
    }

    /// Deserialize an `f64` written by [`serialize`].
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<f64, D::Error> {
        if !deserializer.is_human_readable() {
            return f64::deserialize(deserializer);
        }

        struct NonFiniteF64Visitor;

        impl<'de> serde::de::Visitor<'de> for NonFiniteF64Visitor {
            type Value = f64;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a finite number or \"inf\", \"-inf\", or \"NaN\"")
            }

            fn visit_f64<E: serde::de::Error>(self, value: f64) -> std::result::Result<f64, E> {
                Ok(value)
            }

            fn visit_i64<E: serde::de::Error>(self, value: i64) -> std::result::Result<f64, E> {
                Ok(value as f64)
            }

            fn visit_u64<E: serde::de::Error>(self, value: u64) -> std::result::Result<f64, E> {
                Ok(value as f64)
            }

            fn visit_i128<E: serde::de::Error>(self, value: i128) -> std::result::Result<f64, E> {
                Ok(value as f64)
            }

            fn visit_u128<E: serde::de::Error>(self, value: u128) -> std::result::Result<f64, E> {
                Ok(value as f64)
            }

            fn visit_str<E: serde::de::Error>(self, value: &str) -> std::result::Result<f64, E> {
                match value {
                    "inf" | "+inf" | "Infinity" | "+Infinity" => Ok(f64::INFINITY),
                    "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
                    "NaN" | "nan" => Ok(f64::NAN),
                    _ => Err(E::invalid_value(serde::de::Unexpected::Str(value), &self)),
                }
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<f64, A::Error> {
                // `serde_json` with `arbitrary_precision` enabled delivers JSON
                // numbers through `deserialize_any` as a single-entry map keyed
                // by `"$serde_json::private::Number"`.
                const NUMBER_KEY: &str = "$serde_json::private::Number";
                match map.next_key::<String>()? {
                    Some(key) if key == NUMBER_KEY => {
                        let raw = map.next_value::<String>()?;
                        if map.next_key::<serde::de::IgnoredAny>()?.is_some() {
                            return Err(serde::de::Error::invalid_type(
                                serde::de::Unexpected::Map,
                                &self,
                            ));
                        }
                        let parsed = raw.parse::<f64>().map_err(|_| {
                            serde::de::Error::invalid_value(serde::de::Unexpected::Str(&raw), &self)
                        })?;
                        if !parsed.is_finite() {
                            return Err(serde::de::Error::invalid_value(
                                serde::de::Unexpected::Str(&raw),
                                &self,
                            ));
                        }
                        Ok(parsed)
                    }
                    _ => Err(serde::de::Error::invalid_type(
                        serde::de::Unexpected::Map,
                        &self,
                    )),
                }
            }
        }

        deserializer.deserialize_any(NonFiniteF64Visitor)
    }

    /// Wrapper applying [`serialize`] / [`deserialize`] inside container types.
    struct LosslessF64(f64);

    impl Serialize for LosslessF64 {
        fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
            serialize(&self.0, serializer)
        }
    }

    impl<'de> Deserialize<'de> for LosslessF64 {
        fn deserialize<D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            deserialize(deserializer).map(Self)
        }
    }

    /// Lossless serde for `Option<Vec<(String, f64)>>` score lists.
    pub(crate) mod opt_named {
        use super::{LosslessF64, SerializeSeq};
        use serde::{Deserialize, Deserializer, Serialize, Serializer};

        /// Serialize an optional `(name, value)` list with lossless `f64` values.
        pub(crate) fn serialize<S: Serializer>(
            values: &Option<Vec<(String, f64)>>,
            serializer: S,
        ) -> std::result::Result<S::Ok, S::Error> {
            match values {
                None => serializer.serialize_none(),
                Some(pairs) => {
                    struct Pairs<'a>(&'a [(String, f64)]);

                    impl Serialize for Pairs<'_> {
                        fn serialize<S: Serializer>(
                            &self,
                            serializer: S,
                        ) -> std::result::Result<S::Ok, S::Error> {
                            let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
                            for (name, value) in self.0 {
                                seq.serialize_element(&(name.as_str(), LosslessF64(*value)))?;
                            }
                            seq.end()
                        }
                    }

                    serializer.serialize_some(&Pairs(pairs))
                }
            }
        }

        /// Deserialize an optional `(name, value)` list with lossless `f64` values.
        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Option<Vec<(String, f64)>>, D::Error> {
            let pairs = Option::<Vec<(String, LosslessF64)>>::deserialize(deserializer)?;
            Ok(pairs.map(|items| {
                items
                    .into_iter()
                    .map(|(name, LosslessF64(value))| (name, value))
                    .collect()
            }))
        }
    }
}

/// Exercise all three entry points, simulating a previously fitted model
/// that was loaded without running the current fit checks.
#[cfg(test)]
pub(crate) fn assert_generated_name_budget<T>(
    mut transformer: T,
    set_fitted: impl FnOnce(&mut T, Vec<String>),
) where
    T: crate::traits::Fit<DataFrame, Output = ()>
        + crate::traits::Transform<DataFrame, Output = DataFrame>
        + crate::traits::FeatureNamesOut,
{
    use polars::prelude::{Column, NamedFrom};

    // About 1 MiB of input names, but 32,640 pairs of over 8 KiB each.
    let prefix = "é".repeat(2100);
    let names: Vec<_> = (0..256).map(|i| format!("{prefix}{i:03}")).collect();
    let columns = names
        .iter()
        .map(|name| Column::from(Series::new(name.as_str().into(), [1.0_f64])))
        .collect();
    let df = DataFrame::new(1, columns).unwrap();
    let assert_over_budget = |err: Error| {
        assert!(matches!(err, Error::InvalidInput(msg) if msg.contains("generated names exceed")));
    };
    assert_over_budget(transformer.fit(df.clone()).unwrap_err());
    set_fitted(&mut transformer, names.clone());
    assert_over_budget(transformer.feature_names_out(&names).unwrap_err());
    assert_over_budget(transformer.transform(df).unwrap_err());
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::{Column, NamedFrom, Scalar};

    #[test]
    fn test_dtype_lookups_skip_other_columns_without_expanding_them() {
        let expanded = |col: &Column| match col {
            Column::Scalar(s) => s.lazy_as_materialized_series().is_some(),
            Column::Series(_) => panic!("expected a scalar column"),
        };
        let number = Column::new_scalar("n".into(), Scalar::from(1.5f64), 3);
        assert!(str_values(&number).is_none());
        assert!(!expanded(&number));
        assert_eq!(f64_values(&number).unwrap().get(2), Some(1.5));

        let id = Column::new_scalar("i".into(), Scalar::from(7i64), 3);
        assert!(f64_values(&id).is_none());
        assert!(!expanded(&id));

        let text = Column::from(Series::new("s".into(), &["a", "b"]));
        assert!(f64_values(&text).is_none());
        assert_eq!(str_values(&text).unwrap().get(1), Some("b"));
    }

    #[test]
    fn test_require_finite_passes_finite_values_and_names_the_statistic_otherwise() {
        assert_eq!(
            require_finite(1.5, "StandardScaler", "column 'x' mean").unwrap(),
            1.5
        );
        for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let err = require_finite(value, "StandardScaler", "column 'x' mean").unwrap_err();
            assert!(matches!(err, Error::InvalidInput(ref m)
                if m.starts_with("StandardScaler: column 'x' mean overflowed or is not finite.")));
        }
    }

    #[test]
    fn pair_budgets_reject_empty_plans_but_allow_a_single_column() {
        assert!(matches!(
            check_pair_budgets("Test", &[], "_x_", false, 1, 0),
            Err(Error::InvalidInput(_))
        ));
        assert!(check_pair_budgets("Test", &["a".into()], "_x_", false, 1, 0).is_ok());
    }

    #[test]
    fn pair_name_bytes_counts_utf8_separators_self_pairs_and_reciprocals() {
        let names = ["é".into(), "abc".into(), "".into()];
        assert_eq!(pair_name_bytes(&names, "_x_", false, 1), Some(19));
        assert_eq!(pair_name_bytes(&names, "_x_", true, 1), Some(38));
        assert_eq!(pair_name_bytes(&names, "_div_", false, 2), Some(50));
        assert_eq!(pair_name_bytes(&names[..1], "_x_", false, 1), Some(0));
        assert_eq!(pair_name_bytes(&names, "_x_", false, usize::MAX), None);
    }

    #[test]
    fn generated_name_byte_budget_rejects_excess_and_overflow() {
        assert!(check_generated_name_bytes("Test", Some(DEFAULT_MAX_OUTPUT_NAME_BYTES)).is_ok());
        for bytes in [Some(DEFAULT_MAX_OUTPUT_NAME_BYTES + 1), None] {
            assert!(matches!(
                check_generated_name_bytes("Test", bytes),
                Err(Error::InvalidInput(msg)) if msg.contains("generated names exceed")
            ));
        }
    }

    #[test]
    fn test_pair_count_matches_enumeration_and_detects_overflow() {
        for n in 0..6 {
            let distinct = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).count();
            assert_eq!(pair_count(n, false), Some(distinct));
            assert_eq!(pair_count(n, true), Some(distinct + n));
        }
        // usize::MAX * (usize::MAX - 1) / 2 needs about 2 * usize::BITS bits.
        assert_eq!(pair_count(usize::MAX, false), None);
        assert_eq!(pair_count(usize::MAX, true), None);
    }

    #[test]
    fn test_check_term_count_accepts_the_budget_exactly() {
        check_term_count("Test", Some(20), 20).unwrap();
        check_term_count("Test", Some(0), 0).unwrap();
        let err = check_term_count("Test", Some(21), 20).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("Test: "), "{msg}");
        assert!(msg.contains("21 terms"), "{msg}");
        assert!(msg.contains("max_terms budget of 20"), "{msg}");
    }

    #[test]
    fn test_check_term_count_rejects_an_overflowed_count() {
        let err = check_term_count("Test", None, usize::MAX).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        assert!(err.to_string().contains("overflows usize"), "{err}");
    }

    #[test]
    fn test_replace_f64_column_opt_maps_none_to_null() {
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(1.0), Some(f64::NAN), Some(-3.0)],
        ));
        let mut df = DataFrame::new(3, vec![x]).unwrap();

        replace_f64_column_opt(&mut df, "x", "Test", "transform", |v| {
            if v.is_nan() { None } else { Some(v) }
        })
        .unwrap();

        let vals: Vec<Option<f64>> = df.column("x").unwrap().f64().unwrap().iter().collect();
        assert_eq!(vals[0], Some(1.0));
        assert!(vals[1].is_none(), "None from the closure must become null");
        assert_eq!(vals[2], Some(-3.0));
    }

    #[test]
    fn test_replace_f64_column_opt_missing_column_errors() {
        let mut df = DataFrame::new(0, Vec::<Column>::new()).unwrap();
        let err = replace_f64_column_opt(&mut df, "nope", "Test", "transform", Some).unwrap_err();
        assert!(
            err.to_string().contains("not found"),
            "error should name the missing column"
        );
    }

    #[test]
    fn test_replace_f64_column_opt_wrong_dtype_errors() {
        let s = Column::from(Series::new("s".into(), &["a".to_string(), "b".to_string()]));
        let mut df = DataFrame::new(2, vec![s]).unwrap();
        let err = replace_f64_column_opt(&mut df, "s", "Test", "transform", Some).unwrap_err();
        assert!(
            err.to_string().contains("expected Float64"),
            "error should mention the dtype requirement"
        );
    }

    #[test]
    fn test_check_output_cells_accepts_the_budget_exactly() {
        check_output_cells("Test", 4, 5, 20).unwrap();
        check_output_cells("Test", 0, usize::MAX, 0).unwrap();
        check_output_cells("Test", usize::MAX, 1, usize::MAX).unwrap();
    }

    #[test]
    fn test_check_output_cells_rejects_one_cell_over() {
        let err = check_output_cells("Test", 3, 7, 20).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        let msg = err.to_string();
        assert!(msg.contains("Test: "), "{msg}");
        assert!(msg.contains("21 cells"), "{msg}");
        assert!(msg.contains("max_output_cells budget of 20"), "{msg}");
    }

    #[test]
    fn test_check_output_cells_rejects_an_overflowing_product() {
        let err = check_output_cells("Test", usize::MAX, 2, usize::MAX).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        assert!(err.to_string().contains("overflows"), "{err}");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_serde_f64_roundtrips_finite_and_non_finite_values() {
        #[derive(serde::Serialize, serde::Deserialize)]
        struct Scalar {
            #[serde(with = "serde_f64")]
            v: f64,
        }

        for value in [
            0.0,
            -0.0,
            1.5,
            -42.25,
            f64::MIN,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let json = serde_json::to_string(&Scalar { v: value }).unwrap();
            let from_json: Scalar = serde_json::from_str(&json).unwrap();
            let mp = rmp_serde::to_vec(&Scalar { v: value }).unwrap();
            let from_mp: Scalar = rmp_serde::from_slice(&mp).unwrap();
            let mp_named = rmp_serde::to_vec_named(&Scalar { v: value }).unwrap();
            let from_mp_named: Scalar = rmp_serde::from_slice(&mp_named).unwrap();

            for restored in [from_json.v, from_mp.v, from_mp_named.v] {
                if value.is_nan() {
                    assert!(restored.is_nan(), "expected NaN for {json}");
                } else {
                    assert_eq!(restored.to_bits(), value.to_bits(), "mismatch for {json}");
                }
            }
        }

        // JSON integers, arbitrary_precision number maps, and non-finite
        // string aliases deserialize cleanly.
        for (raw, expected) in [
            (r#"{"v":0}"#, 0.0),
            (r#"{"v":42}"#, 42.0),
            (r#"{"v":-7}"#, -7.0),
            (r#"{"v":{"$serde_json::private::Number":"1.5"}}"#, 1.5),
            (r#"{"v":{"$serde_json::private::Number":"-0.0"}}"#, -0.0),
            (r#"{"v":"inf"}"#, f64::INFINITY),
            (r#"{"v":"+inf"}"#, f64::INFINITY),
            (r#"{"v":"Infinity"}"#, f64::INFINITY),
            (r#"{"v":"+Infinity"}"#, f64::INFINITY),
            (r#"{"v":"-inf"}"#, f64::NEG_INFINITY),
            (r#"{"v":"-Infinity"}"#, f64::NEG_INFINITY),
        ] {
            let parsed: Scalar = serde_json::from_str(raw).unwrap();
            assert_eq!(parsed.v.to_bits(), expected.to_bits(), "raw={raw}");
        }
        for raw in [r#"{"v":"NaN"}"#, r#"{"v":"nan"}"#] {
            let parsed: Scalar = serde_json::from_str(raw).unwrap();
            assert!(parsed.v.is_nan(), "raw={raw}");
        }

        // Null, booleans, arbitrary strings, and malformed objects are rejected.
        for bad in [
            r#"{"v":null}"#,
            r#"{"v":true}"#,
            r#"{"v":"1.5"}"#,
            r#"{"v":"bogus"}"#,
            r#"{"v":""}"#,
            r#"{"v":{}}"#,
            r#"{"v":{"other":"1.5"}}"#,
            r#"{"v":{"$serde_json::private::Number":"inf"}}"#,
            r#"{"v":{"$serde_json::private::Number":"1e400"}}"#,
            r#"{"v":{"$serde_json::private::Number":"1.5","extra":1}}"#,
        ] {
            assert!(
                serde_json::from_str::<Scalar>(bad).is_err(),
                "expected error for {bad}"
            );
        }
    }

    fn numbered_frame(width: usize) -> DataFrame {
        let columns = (0..width)
            .map(|i| Column::new(format!("c{i}").into(), [i as f64, -1.0]))
            .collect();
        DataFrame::new(2, columns).unwrap()
    }

    proptest::proptest! {
        /// Looking up, appending and replacing match the same calls on a
        /// `DataFrame`, including sources written earlier in the loop, repeated
        /// output names, a changed dtype and missing columns.
        #[test]
        fn column_map_matches_a_data_frame(
            width in 0usize..8,
            steps in proptest::collection::vec(
                (0usize..12, 0usize..12, proptest::bool::ANY, proptest::bool::ANY),
                0..12,
            ),
        ) {
            let mut frame = numbered_frame(width);
            let mut map = ColumnMap::new(frame.clone());
            for (i, (source, target, replace, cast)) in steps.into_iter().enumerate() {
                let (source, target) = (format!("c{source}"), format!("c{target}"));
                let expected = frame.column(&source).cloned().map_err(|e| e.to_string());
                let found = map.column(&source).cloned().map_err(|e| e.to_string());
                proptest::prop_assert_eq!(&found, &expected);
                let Ok(found) = found else { continue };
                let mut column = found * (i as f64 + 2.0);
                if cast {
                    column = column.cast(&DataType::Float32).unwrap();
                }
                let (expected, written) = if replace {
                    (
                        frame.replace(&target, column.clone()).map(drop),
                        map.replace(&target, column),
                    )
                } else {
                    let column = column.with_name(target.into());
                    (
                        frame.with_column(column.clone()).map(drop),
                        map.with_column(column),
                    )
                };
                proptest::prop_assert_eq!(
                    written.map_err(|e| e.to_string()),
                    expected.map_err(|e| e.to_string())
                );
            }
            let out = map.finish().unwrap();
            proptest::prop_assert_eq!(out.schema(), frame.schema());
            proptest::prop_assert!(out.equals_missing(&frame));
        }
    }
}
