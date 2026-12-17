//! Feature hashing (the hashing trick).
//!
//! [`FeatureHasher`] maps categorical features into a fixed-size vector
//! using a hash function, enabling memory-efficient encoding of
//! high-cardinality categories. Uses the signed hashing trick
//! (Weinberger et al. 2009): a second independent hash determines the sign
//! (`+1.0` / `-1.0`) of each addition, so the expected value of every bucket
//! is zero and collisions do not bias the mean.
//!
//! By default only the cell value is hashed, so the same value in two
//! selected columns lands in the same bucket with the same sign. Call
//! [`FeatureHasher::field_aware`] to hash the source column name together
//! with the value, so the columns are hashed as separate features.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_fitted, ensure_required_present};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{DEFAULT_MAX_OUTPUT_CELLS, check_output_cells};
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use xxhash_rust::xxh3::xxh3_64_with_seed;

/// Seed of the hash that picks a value's bucket.
///
/// Part of the frozen hashing contract: changing it moves every value to a
/// different bucket, which breaks every model trained on hashed output.
const INDEX_SEED: u64 = 0;

/// Seed of the hash that picks a value's sign. Frozen like [`INDEX_SEED`].
const SIGN_SEED: u64 = 1;

/// The two XXH3 seeds used for the values of one column.
#[derive(Clone, Copy)]
struct HashSeeds {
    index: u64,
    sign: u64,
}

impl HashSeeds {
    /// Seeds for value-only hashing, or for values of `field` when hashing is
    /// field-aware. A field's seeds are the XXH3 hashes of its name under the
    /// base seeds, so the same value under two fields hashes independently.
    fn new(field: Option<&str>) -> Self {
        match field {
            None => Self {
                index: INDEX_SEED,
                sign: SIGN_SEED,
            },
            Some(field) => Self {
                index: xxh3_64_with_seed(field.as_bytes(), INDEX_SEED),
                sign: xxh3_64_with_seed(field.as_bytes(), SIGN_SEED),
            },
        }
    }
}

/// Map categorical columns to a fixed number of hash buckets.
///
/// Each string cell is mapped to a `(bucket, sign)` pair via two independent
/// hashes; the bucket is incremented by `sign` (`+1.0` or `-1.0`). This avoids
/// storing a category mapping, works with unseen categories at transform time,
/// and (unlike an unsigned trick) preserves a zero mean in expectation.
///
/// # Multiple columns
///
/// By default the hash key is the cell value alone. With several selected
/// columns, the same value therefore maps to the same bucket and sign whichever
/// column it comes from: a row with `color = "red", size = "blue"` gets the
/// same output as a row with `color = "blue", size = "red"`, for any number of
/// buckets. [`field_aware(true)`](Self::field_aware) adds the source column
/// name to the hash key so equal values in different columns are separate
/// features. They can still collide by chance, as any two features can, and
/// always do when `n_features` is `1`.
///
/// Field-aware hashing is opt-in because it changes the hash input of every
/// value, and so can change its bucket and sign, also when a single column is
/// selected. Output produced with
/// and without it is not comparable, so a model trained on one must not be fed
/// the other; refit downstream steps after switching the mode.
///
/// # Stability
///
/// Buckets and signs come from XXH3-64, whose output is fixed by the xxHash
/// specification, under two frozen seeds. A value is therefore hashed to the
/// same bucket and sign in every build and in every release of featrs from
/// 0.7.0 on, so hashed output can be stored and a model trained on it stays
/// valid. Changing the hash function or a seed is a breaking change.
///
/// This holds on every little-endian target and on big-endian targets without
/// NEON, such as s390x and PowerPC. On big-endian AArch64 (`aarch64_be`, a
/// tier-3 target) the hash crate's NEON path reads values longer than 240
/// bytes in native byte order, so those inputs can land in other buckets.
/// Field-aware hashing also hashes each column name to derive its seeds. On
/// that target, a column name longer than 240 bytes can change the bucket and
/// sign of every value in that column.
///
/// # Parallelism
///
/// With the `parallel` cargo feature, `transform` allocates the buckets,
/// hashes the cells and builds the output columns on the rayon thread pool.
/// The output is identical to the sequential build.
///
/// # Output budget
///
/// `transform` builds one dense `Float64` vector per bucket. `fit` and
/// `transform` reject an output larger than
/// [`max_output_cells`](Self::max_output_cells) before allocating it, so an
/// oversized `n_features` returns [`Error::InvalidInput`] instead of
/// panicking.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::feature_hasher::FeatureHasher;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("color".into(), &["red", "blue", "red"]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut fh = FeatureHasher::new(&["color"], 10);
/// fh.fit(df.clone())?;
/// let hashed = fh.transform(df)?;
/// assert_eq!(hashed.width(), 10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Keeping two columns apart:
///
/// ```rust
/// use featrs::preprocessing::feature_hasher::FeatureHasher;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let color = Column::from(Series::new("color".into(), &["red", "blue"]));
/// let size = Column::from(Series::new("size".into(), &["blue", "red"]));
/// let df = DataFrame::new(2, vec![color, size])?;
///
/// let mut fh = FeatureHasher::new(&["color", "size"], 1024).field_aware(true);
/// fh.fit(df.clone())?;
/// let hashed = fh.transform(df)?;
/// assert_eq!(hashed.width(), 1024);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FeatureHasher {
    fitted: bool,
    columns: Vec<String>,
    n_features: usize,
    field_aware: bool,
    max_output_cells: usize,
}

impl FeatureHasher {
    /// Create a new `FeatureHasher`.
    ///
    /// * `columns` — names of string columns to hash; duplicate names are
    ///   ignored after their first occurrence, so each column is hashed once;
    ///   `fit` rejects an empty selection
    /// * `n_features` — number of hash buckets (output dimension); `fit`
    ///   rejects a value whose dense output would exceed the output budget
    pub fn new(columns: &[&str], n_features: usize) -> Self {
        let mut selected: Vec<String> = Vec::with_capacity(columns.len());
        for column in columns {
            if !selected.iter().any(|s| s == column) {
                selected.push((*column).to_owned());
            }
        }
        Self {
            fitted: false,
            columns: selected,
            n_features,
            field_aware: false,
            max_output_cells: DEFAULT_MAX_OUTPUT_CELLS,
        }
    }

    /// Hash the source column name together with each value (default `false`).
    ///
    /// When `true`, the same value in two selected columns is hashed as two
    /// different features. When `false`, only the value is hashed and the
    /// column it came from is ignored.
    ///
    /// Turning this on changes the hash input of every value, which can
    /// change its bucket and sign, so the output is not comparable with
    /// output produced without it. Calling this on a fitted hasher resets it;
    /// call `fit` again before `transform`.
    pub fn field_aware(mut self, value: bool) -> Self {
        self.field_aware = value;
        self.fitted = false;
        self
    }

    /// The largest dense output, in rows times features, that `fit` and
    /// `transform` will build (default [`DEFAULT_MAX_OUTPUT_CELLS`]).
    ///
    /// A larger output is rejected with [`Error::InvalidInput`] before the
    /// bucket vectors are allocated. `n_features` is bounded by the budget
    /// even when the frame has 0 rows, because `transform` still allocates one
    /// empty bucket vector and one output column per feature. Raise the budget
    /// when the memory is available, or reduce `n_features`.
    pub fn max_output_cells(mut self, n: usize) -> Self {
        self.max_output_cells = n;
        self
    }

    /// Reject a shape whose bucket vectors and output columns cannot be
    /// allocated.
    ///
    /// The cell product uses checked arithmetic, and the per-bucket vector
    /// headers, the output `Column` headers and the row values must each fit
    /// in the allocator's capacity limit, so a huge `n_features` fails before
    /// `vec!` or `Vec::<Column>::with_capacity` panics.
    fn check_output_shape(&self, rows: usize, who: &str) -> Result<()> {
        check_output_cells(who, rows, self.n_features, self.max_output_cells)?;
        if self.n_features > self.max_output_cells {
            return Err(Error::InvalidInput(format!(
                "{who}: n_features ({}) is over the max_output_cells budget of \
                 {}. A frame with 0 rows still allocates one bucket vector and \
                 one column per feature, so the budget bounds n_features too. \
                 Reduce n_features or raise the budget with .max_output_cells(n).",
                self.n_features, self.max_output_cells
            )));
        }
        // `transform` allocates one bucket header (`Vec<f64>`) and one output
        // column (`Column`) per feature; the larger element bounds the count
        // that fits in a single allocation.
        let header_bytes = self
            .n_features
            .checked_mul(std::mem::size_of::<Vec<f64>>().max(std::mem::size_of::<Column>()));
        let value_bytes = rows
            .checked_mul(self.n_features)
            .and_then(|cells| cells.checked_mul(std::mem::size_of::<f64>()));
        match (header_bytes, value_bytes) {
            (Some(headers), Some(values))
                if headers <= isize::MAX as usize && values <= isize::MAX as usize =>
            {
                Ok(())
            }
            _ => Err(Error::InvalidInput(format!(
                "{who}: {rows} rows x {} features is too large to allocate.",
                self.n_features
            ))),
        }
    }

    /// Map `s` to a `(bucket, sign)` pair. Two XXH3-64 hashes of the value's
    /// UTF-8 bytes under different seeds produce the index and the sign bit,
    /// so collisions across the two are uncorrelated. The index is reduced
    /// in `u64`, so it does not depend on the platform's pointer width.
    fn hash_to_bucket(seeds: HashSeeds, s: &str, n: usize) -> (usize, f64) {
        let bytes = s.as_bytes();
        // `n` is a `usize`, so the remainder is below `n` and fits in `usize`.
        let idx = (xxh3_64_with_seed(bytes, seeds.index) % n as u64) as usize;
        let sign = if xxh3_64_with_seed(bytes, seeds.sign) & 1 == 1 {
            1.0
        } else {
            -1.0
        };
        (idx, sign)
    }

    /// One zeroed bucket vector per feature, holding the signed counts of
    /// every non-null cell of `inputs`.
    #[cfg(not(feature = "parallel"))]
    fn hash_columns(&self, inputs: &[(&StringChunked, HashSeeds)], n_rows: usize) -> Vec<Vec<f64>> {
        let mut buckets: Vec<Vec<f64>> = (0..self.n_features).map(|_| vec![0.0; n_rows]).collect();
        for (ca, seeds) in inputs {
            for (i, cell) in ca.iter().enumerate() {
                if let Some(val) = cell {
                    let (idx, sign) = Self::hash_to_bucket(*seeds, val, self.n_features);
                    buckets[idx][i] += sign;
                }
            }
        }
        buckets
    }

    /// One zeroed bucket vector per feature, holding the signed counts of
    /// every non-null cell of `inputs`, filled on the rayon pool.
    ///
    /// The rows are split into blocks, and each task receives every bucket's
    /// slice for its block, so tasks write disjoint memory and need no
    /// merge. Within a block each cell is still added in column order, and
    /// every addition is `±1.0`, so the output equals the sequential build.
    /// A block holds at least [`MIN_BLOCK_ROWS`] rows, which bounds the
    /// slice table at one 16-byte entry per `MIN_BLOCK_ROWS` output cells.
    #[cfg(feature = "parallel")]
    fn hash_columns(&self, inputs: &[(&StringChunked, HashSeeds)], n_rows: usize) -> Vec<Vec<f64>> {
        let mut buckets: Vec<Vec<f64>> = (0..self.n_features)
            .into_par_iter()
            .map(|_| vec![0.0; n_rows])
            .collect();

        let block = n_rows
            .div_ceil(rayon::current_num_threads() * 4)
            .max(MIN_BLOCK_ROWS);
        let mut blocks: Vec<Vec<&mut [f64]>> = (0..n_rows.div_ceil(block))
            .map(|_| Vec::with_capacity(self.n_features))
            .collect();
        for bucket in &mut buckets {
            for (b, rows) in bucket.chunks_mut(block).enumerate() {
                blocks[b].push(rows);
            }
        }

        blocks
            .into_par_iter()
            .enumerate()
            .for_each(|(b, mut slices)| {
                let start = b * block;
                let len = block.min(n_rows - start);
                for (ca, seeds) in inputs {
                    // `start` is below `n_rows`, which is a frame height, so it
                    // fits in `i64`.
                    let rows = ca.slice(start as i64, len);
                    for (k, cell) in rows.iter().enumerate() {
                        if let Some(val) = cell {
                            let (idx, sign) = Self::hash_to_bucket(*seeds, val, self.n_features);
                            slices[idx][k] += sign;
                        }
                    }
                }
            });
        buckets
    }
}

/// The fewest rows one parallel `transform` task hashes.
#[cfg(feature = "parallel")]
const MIN_BLOCK_ROWS: usize = 64;

impl Fit<DataFrame> for FeatureHasher {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;

        if self.n_features == 0 {
            return Err(Error::InvalidInput(
                "FeatureHasher: n_features must be >= 1.".into(),
            ));
        }
        if self.columns.is_empty() {
            return Err(Error::InvalidInput(
                "FeatureHasher.fit has no selected columns. \
                 Select at least one String column to hash."
                    .into(),
            ));
        }
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "FeatureHasher.fit received an empty DataFrame. \
                 Provide at least one row to fit."
                    .into(),
            ));
        }
        self.check_output_shape(x.height(), "FeatureHasher.fit")?;
        for col in &self.columns {
            let s = x.column(col.as_str()).map_err(|_| {
                Error::InvalidInput(format!("FeatureHasher.fit: column '{}' not found.", col))
            })?;
            let s = s.as_materialized_series();
            s.str().map_err(|e| {
                Error::InvalidInput(format!(
                    "FeatureHasher.fit: column '{}' has dtype {}; expected String. {}",
                    col,
                    s.dtype(),
                    e
                ))
            })?;
        }
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for FeatureHasher {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted("FeatureHasher".into()));
        }
        let n_rows = x.height();
        self.check_output_shape(n_rows, "FeatureHasher.transform")?;
        let mut inputs: Vec<(&StringChunked, HashSeeds)> = Vec::with_capacity(self.columns.len());
        for col in &self.columns {
            let s = x
                .column(col.as_str())
                .map_err(|e| {
                    Error::InvalidInput(format!(
                        "FeatureHasher.transform: column '{}' not found. {}",
                        col, e
                    ))
                })?
                .as_materialized_series();
            let ca = s.str().map_err(|e| {
                Error::InvalidInput(format!(
                    "FeatureHasher.transform: column '{}' has dtype {}; expected String. {}",
                    col,
                    s.dtype(),
                    e
                ))
            })?;
            inputs.push((ca, HashSeeds::new(self.field_aware.then_some(col.as_str()))));
        }

        let buckets = self.hash_columns(&inputs, n_rows);
        // Each bucket moves into its column without a copy.
        let to_column = |(idx, bucket): (usize, Vec<f64>)| {
            Float64Chunked::from_vec(format!("hashed_{idx}").into(), bucket).into_column()
        };
        #[cfg(feature = "parallel")]
        let out_cols: Vec<Column> = buckets.into_par_iter().enumerate().map(to_column).collect();
        #[cfg(not(feature = "parallel"))]
        let out_cols: Vec<Column> = buckets.into_iter().enumerate().map(to_column).collect();

        DataFrame::new(n_rows, out_cols).map_err(|e| Error::Computation(e.to_string()))
    }
}

impl FeatureNamesOut for FeatureHasher {
    /// The hasher rebuilds the frame as `hashed_0 .. hashed_{n-1}`.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "FeatureHasher")?;
        ensure_required_present(input_columns, &self.columns, "FeatureHasher")?;
        Ok((0..self.n_features)
            .map(|idx| format!("hashed_{idx}"))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature_hasher() {
        let c = Column::from(Series::new("color".into(), &["red", "blue", "red"]));
        let df = DataFrame::new(3, vec![c]).unwrap();
        let mut fh = FeatureHasher::new(&["color"], 10);

        fh.fit(df.clone()).unwrap();
        let result = fh.transform(df).unwrap();

        assert_eq!(result.width(), 10);
        assert_eq!(result.height(), 3);
    }

    /// The signed hashing trick: `hash_to_bucket` returns a valid index and a
    /// sign of exactly `+1.0` or `-1.0`, and is deterministic across calls.
    #[test]
    fn test_hash_to_bucket_signed_and_deterministic() {
        for s in &["red", "blue", "green", "x", "y", "a very long category"] {
            let (idx, sign) = FeatureHasher::hash_to_bucket(HashSeeds::new(None), s, 64);
            assert!(idx < 64, "index out of range for '{s}'");
            assert!(sign == 1.0 || sign == -1.0, "sign must be ±1 for '{s}'");
            // Determinism: same input, same output.
            let (idx2, sign2) = FeatureHasher::hash_to_bucket(HashSeeds::new(None), s, 64);
            assert_eq!((idx, sign), (idx2, sign2));
        }
    }

    /// The hash crate implements the XXH3 specification: the empty input
    /// under seed 0 hashes to the reference test vector.
    #[test]
    fn test_xxh3_matches_reference_vector() {
        assert_eq!(xxh3_64_with_seed(b"", 0), 0x2D06_8005_38D3_94C2);
    }

    /// Bucket assignment is a frozen contract (issue #26): these buckets and
    /// signs were computed independently with the reference xxHash C library
    /// (Python `xxhash.xxh3_64_intdigest`). Short, medium and long inputs
    /// take different XXH3 code paths, so each length class is pinned. If
    /// this test fails, previously hashed output and every model trained on
    /// it are no longer valid.
    #[test]
    fn test_bucket_assignment_is_frozen() {
        let n = 1 << 20;
        let medium = "y".repeat(100);
        let long = "x".repeat(242);
        let value_only = [
            ("red", 943_957, 1.0),
            ("blue", 402_707, 1.0),
            ("", 234_690, 1.0),
            ("ünïcödé", 717_681, -1.0),
            (medium.as_str(), 39_861, 1.0),
            (long.as_str(), 973_453, 1.0),
        ];
        for (value, idx, sign) in value_only {
            assert_eq!(
                FeatureHasher::hash_to_bucket(HashSeeds::new(None), value, n),
                (idx, sign),
                "value {value:?}"
            );
        }

        let color = HashSeeds::new(Some("color"));
        assert_eq!(
            FeatureHasher::hash_to_bucket(color, "red", n),
            (693_561, 1.0)
        );
        assert_eq!(
            FeatureHasher::hash_to_bucket(color, "blue", n),
            (1_008_836, -1.0)
        );
    }

    /// `transform` writes each value's signed unit into its frozen bucket.
    #[test]
    fn test_transform_output_is_frozen() {
        let c = Column::from(Series::new("color".into(), &["red", "blue", "red"]));
        let df = DataFrame::new(3, vec![c]).unwrap();
        let mut fh = FeatureHasher::new(&["color"], 8);
        fh.fit(df.clone()).unwrap();
        let out = fh.transform(df).unwrap();

        // 943_957 % 8 == 5 and 402_707 % 8 == 3; both signs are +1.
        for (idx, column) in out.columns().iter().enumerate() {
            let values: Vec<f64> = column.f64().unwrap().into_no_null_iter().collect();
            let expected = match idx {
                5 => vec![1.0, 0.0, 1.0],
                3 => vec![0.0, 1.0, 0.0],
                _ => vec![0.0; 3],
            };
            assert_eq!(values, expected, "hashed_{idx}");
        }
    }

    /// Every non-zero bucket value produced by `transform` must be an integer
    /// in `-1..=1` per single occurrence; summing repeated occurrences stays
    /// an integer (the signed trick never produces fractional magnitudes).
    #[test]
    fn test_feature_hasher_signed_values() {
        let c = Column::from(Series::new(
            "color".into(),
            &["red", "blue", "red", "green", "blue"],
        ));
        let df = DataFrame::new(5, vec![c]).unwrap();
        let mut fh = FeatureHasher::new(&["color"], 32);
        fh.fit(df.clone()).unwrap();
        let result = fh.transform(df).unwrap();

        for col in result.columns() {
            for v in col.as_materialized_series().f64().unwrap().iter().flatten() {
                let frac = v.fract();
                assert!(frac == 0.0, "bucket value {v} must be integral");
            }
        }
    }

    /// `fit` must reject non-String columns early instead of pushing the
    /// dtype error to `transform` time (regression test for issue #6).
    #[test]
    fn test_fit_rejects_non_string_column() {
        let c = Column::from(Series::new("count".into(), &[1_i32, 2, 3]));
        let df = DataFrame::new(3, vec![c]).unwrap();
        let mut fh = FeatureHasher::new(&["count"], 8);

        let err = fh.fit(df.clone()).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("expected String"),
            "error should mention expected String, got: {msg}"
        );

        // A failed fit must not mark the hasher as fitted; transform then
        // surfaces `NotFitted` rather than attempting to hash a numeric column.
        let transform_err = fh.transform(df).unwrap_err().to_string();
        assert!(
            transform_err.contains("not fitted"),
            "transform after a failed fit should report NotFitted, got: {transform_err}"
        );
    }

    /// An empty column selection is a fit error, not an all-zero output
    /// (regression test for issue #289).
    #[test]
    fn test_fit_rejects_empty_selection() {
        let c = Column::from(Series::new("text".into(), &["a", "b"]));
        let df = DataFrame::new(2, vec![c]).unwrap();
        let mut fh = FeatureHasher::new(&[], 4);

        let err = fh.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(
            err.to_string().contains("no selected columns"),
            "error should mention the empty selection, got: {err}"
        );
        assert!(matches!(fh.transform(df), Err(Error::NotFitted(_))));
    }

    /// A zero-row frame is a fit error, matching the sibling text transformers
    /// (regression test for issue #290).
    #[test]
    fn test_fit_rejects_zero_row_frame() {
        let empty: [&str; 0] = [];
        let c = Column::from(Series::new("text".into(), &empty));
        let df = DataFrame::new(0, vec![c]).unwrap();
        let mut fh = FeatureHasher::new(&["text"], 4);

        let err = fh.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(
            err.to_string().contains("empty DataFrame"),
            "error should mention the empty DataFrame, got: {err}"
        );
        assert!(matches!(fh.transform(df), Err(Error::NotFitted(_))));
    }

    fn swapped_df() -> DataFrame {
        let color = Column::from(Series::new("color".into(), &["red", "blue"]));
        let size = Column::from(Series::new("size".into(), &["blue", "red"]));
        DataFrame::new(2, vec![color, size]).unwrap()
    }

    /// Bucket values of one output row.
    fn row(df: &DataFrame, i: usize) -> Vec<f64> {
        df.columns()
            .iter()
            .map(|c| c.as_materialized_series().f64().unwrap().get(i).unwrap())
            .collect()
    }

    /// Field-aware hashing tells apart two rows that hold the same values in
    /// swapped columns (regression test for issue #428).
    #[test]
    fn test_field_aware_distinguishes_swapped_columns() {
        let df = swapped_df();
        let mut fh = FeatureHasher::new(&["color", "size"], 1024).field_aware(true);
        fh.fit(df.clone()).unwrap();
        let result = fh.transform(df).unwrap();

        assert_eq!(result.width(), 1024);
        assert_ne!(row(&result, 0), row(&result, 1));
        // Four (column, value) pairs, each contributing one signed unit per row.
        for i in 0..2 {
            let weight: f64 = row(&result, i).iter().map(|v| v.abs()).sum();
            assert_eq!(weight, 2.0, "row {i}");
        }

        // Deterministic across hashers.
        let mut again = FeatureHasher::new(&["color", "size"], 1024).field_aware(true);
        again.fit(swapped_df()).unwrap();
        let repeated = again.transform(swapped_df()).unwrap();
        assert_eq!(row(&result, 0), row(&repeated, 0));
        assert_eq!(row(&result, 1), row(&repeated, 1));
    }

    /// The default stays value-only: the column a value comes from does not
    /// change its bucket, so swapped rows hash identically.
    #[test]
    fn test_default_hashes_value_only_across_columns() {
        let df = swapped_df();
        let mut fh = FeatureHasher::new(&["color", "size"], 1024);
        fh.fit(df.clone()).unwrap();
        let result = fh.transform(df.clone()).unwrap();
        assert_eq!(row(&result, 0), row(&result, 1));

        let mut explicit = FeatureHasher::new(&["color", "size"], 1024).field_aware(false);
        explicit.fit(df.clone()).unwrap();
        let same = explicit.transform(df).unwrap();
        assert_eq!(row(&result, 0), row(&same, 0));
    }

    /// With one column, the default output does not depend on the column name,
    /// while the field-aware output does.
    #[test]
    fn test_single_column_field_aware_depends_on_column_name() {
        let values = ["red", "blue", "green", "red"];
        let hash = |name: &str, field_aware: bool| {
            let c = Column::from(Series::new(name.into(), &values));
            let df = DataFrame::new(4, vec![c]).unwrap();
            let mut fh = FeatureHasher::new(&[name], 1024).field_aware(field_aware);
            fh.fit(df.clone()).unwrap();
            let out = fh.transform(df).unwrap();
            (0..4).map(|i| row(&out, i)).collect::<Vec<_>>()
        };

        assert_eq!(hash("color", false), hash("size", false));
        assert_ne!(hash("color", true), hash("size", true));
        // Equal values in one column still share a bucket.
        let aware = hash("color", true);
        assert_eq!(aware[0], aware[3]);
    }

    /// `field_aware` on a fitted hasher resets it, so the mode cannot change
    /// between `fit` and `transform`.
    #[test]
    fn test_field_aware_after_fit_requires_refit() {
        let df = swapped_df();
        let mut fh = FeatureHasher::new(&["color", "size"], 8);
        fh.fit(df.clone()).unwrap();
        let fh = fh.field_aware(true);
        assert!(matches!(fh.transform(df), Err(Error::NotFitted(_))));
    }

    /// An output dimension the bucket allocation cannot hold is a normal fit
    /// error, not a `capacity overflow` panic in `transform` (issue #429).
    #[test]
    fn test_oversized_n_features_is_refused_before_allocation() {
        let c = Column::from(Series::new("color".into(), &["red", "blue"]));
        let df = DataFrame::new(2, vec![c]).unwrap();

        let mut fh = FeatureHasher::new(&["color"], usize::MAX);
        let result = fh.fit(df.clone()).and_then(|()| fh.transform(df));
        let err = result.unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(!fh.fitted, "a rejected fit must not mark the hasher fitted");
    }

    /// `transform` also allocates one `Column` per feature, and a `Column` is
    /// six times the size of a `Vec<f64>` bucket header, so bounding the
    /// bucket headers alone would let `Vec::<Column>::with_capacity` panic
    /// above `isize::MAX / size_of::<Column>()`. Even with an unbounded cell
    /// budget, `fit` must return `Error::InvalidInput` before allocating
    /// (issue #429).
    #[test]
    fn test_n_features_over_column_header_limit_is_refused() {
        let n_features = (isize::MAX as usize) / std::mem::size_of::<Column>() + 1;
        let c = Column::from(Series::new("color".into(), &["red", "blue"]));
        let df = DataFrame::new(2, vec![c]).unwrap();

        let mut fh = FeatureHasher::new(&["color"], n_features).max_output_cells(usize::MAX);
        let err = fh.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(!fh.fitted, "a rejected fit must not mark the hasher fitted");
    }

    /// `fit` rejects zero, an overflowing dimension and one over the default
    /// output budget with the same error type; an ordinary dimension still
    /// fits and transforms (issue #429).
    #[test]
    fn test_fit_rejects_dimensions_over_budget_and_zero() {
        let c = Column::from(Series::new("color".into(), &["red", "blue"]));
        let df = DataFrame::new(2, vec![c]).unwrap();

        let zero = FeatureHasher::new(&["color"], 0)
            .fit(df.clone())
            .unwrap_err();
        let over_budget = FeatureHasher::new(&["color"], crate::util::DEFAULT_MAX_OUTPUT_CELLS + 1)
            .fit(df.clone())
            .unwrap_err();
        for err in [zero, over_budget] {
            assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        }

        let mut ok = FeatureHasher::new(&["color"], 10);
        ok.fit(df.clone()).unwrap();
        let out = ok.transform(df).unwrap();
        assert_eq!((out.height(), out.width()), (2, 10));
    }

    /// The budget also covers a `transform` frame wider than the fitted one,
    /// and an output exactly at the budget is unchanged (issue #429).
    #[test]
    fn test_transform_rejects_output_over_budget() {
        let c = Column::from(Series::new("color".into(), &["red", "blue", "green"]));
        let three_rows = DataFrame::new(3, vec![c]).unwrap();
        let c = Column::from(Series::new("color".into(), &["red", "blue"]));
        let two_rows = DataFrame::new(2, vec![c]).unwrap();

        let mut at_budget = FeatureHasher::new(&["color"], 10).max_output_cells(30);
        at_budget.fit(two_rows.clone()).unwrap();
        let out = at_budget.transform(three_rows.clone()).unwrap();
        assert_eq!((out.height(), out.width()), (3, 10));

        let mut over_budget = FeatureHasher::new(&["color"], 10).max_output_cells(29);
        over_budget.fit(two_rows).unwrap();
        let err = over_budget.transform(three_rows).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
    }

    /// `n_features` is bounded by the budget even when the transform frame has
    /// no rows: `transform` still allocates one empty bucket vector and one
    /// output column per feature. Lowering the budget after `fit` is the
    /// reachable path, and the error names the 0-row allocation instead of a
    /// 0-cell product (issue #429).
    #[test]
    fn test_transform_zero_rows_rejects_n_features_over_budget() {
        let c = Column::from(Series::new("color".into(), &["red"]));
        let one_row = DataFrame::new(1, vec![c]).unwrap();

        let mut fh = FeatureHasher::new(&["color"], 10).max_output_cells(10);
        fh.fit(one_row).unwrap();
        let fh = fh.max_output_cells(9);
        let err = fh
            .transform(DataFrame::new(0, Vec::<Column>::new()).unwrap())
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "got: {err}");
        assert!(
            err.to_string().contains("n_features (10)"),
            "the error should name the dimension: {err}"
        );
        assert!(
            err.to_string().contains("0 rows"),
            "the error should name the empty frame: {err}"
        );
    }

    /// `transform` matches a cell-by-cell reference built from
    /// `hash_to_bucket`, with nulls skipped, in both hashing modes. With
    /// `--features parallel` the frame is large enough for rayon to split
    /// the cells (issue #25).
    #[test]
    fn test_transform_matches_cell_by_cell_reference() {
        let rows = 5_000;
        let n_features = 64;
        let names = ["a", "b", "c"];
        let columns: Vec<Column> = names
            .iter()
            .enumerate()
            .map(|(j, name)| {
                let values: Vec<Option<String>> = (0..rows)
                    .map(|i| (i % 11 != j).then(|| format!("v{}", (i * (j + 3)) % 257)))
                    .collect();
                Column::from(Series::new((*name).into(), values))
            })
            .collect();
        let df = DataFrame::new(rows, columns).unwrap();

        for field_aware in [false, true] {
            let mut expected = vec![vec![0.0f64; rows]; n_features];
            for name in names {
                let seeds = HashSeeds::new(field_aware.then_some(name));
                let ca = df.column(name).unwrap().str().unwrap().clone();
                for (i, cell) in ca.iter().enumerate() {
                    if let Some(val) = cell {
                        let (idx, sign) = FeatureHasher::hash_to_bucket(seeds, val, n_features);
                        expected[idx][i] += sign;
                    }
                }
            }

            let mut fh = FeatureHasher::new(&names, n_features).field_aware(field_aware);
            fh.fit(df.clone()).unwrap();
            let out = fh.transform(df.clone()).unwrap();
            for (idx, want) in expected.iter().enumerate() {
                let got: Vec<f64> = out.columns()[idx]
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect();
                assert_eq!(&got, want, "hashed_{idx}, field_aware {field_aware}");
            }
        }
    }
}
