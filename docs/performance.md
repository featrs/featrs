# Performance guide

This page lists the hot paths found in the transformer API. It covers the ones
already sped up, how each speedup works, and how to take on the ones that
remain. The Python bindings call the same Rust code, so every change here also
speeds up the Python classes.

- [Ground rule: outputs stay bit-identical](#ground-rule-outputs-stay-bit-identical)
- [How to measure](#how-to-measure)
- [Speedups made](#speedups-made)
- [Patterns to look for](#patterns-to-look-for)
- [Remaining opportunities](#remaining-opportunities)

## Ground rule: outputs stay bit-identical

A speedup must not change any output bit. That covers values, null positions,
the sign and payload of NaN, the sign of zero, column names and column order.
featrs pins its numerics closely (see the compensated rolling mean, #419), so a
faster algorithm that rounds differently is a behaviour change, not a speedup.
A change like that needs its own opt-in and a breaking-change note.

Two ways keep a rewrite exact:

- Keep the same operations in the same order. Folding a row column by column
  into one accumulator per row adds the same terms in the same order as folding
  the row itself.
- Fall back to the original computation in the rare cases where the fast path
  cannot match it bit for bit. Examples: an all-NaN rolling window, or tied
  signed zeros.

## How to measure

1. Benchmark against a saved `main` baseline (see
   [CONTRIBUTING](../CONTRIBUTING.md#benchmarks)). Use the full profile for
   numbers you quote:

   ```bash
   git switch main
   FEATRS_BENCH_PROFILE=full cargo bench --bench scalers -- --save-baseline main
   git switch -
   FEATRS_BENCH_PROFILE=full cargo bench --bench scalers -- --baseline main
   ```

2. Run a differential check. Build a small scratch binary against `main` and
   against the branch (`featrs = { path = "..." }`). Dump every output as f64
   bit patterns plus null markers, names and column order, then diff the dumps.
   Feed it seeded random frames with nulls (with garbage values under them),
   NaN, `-NaN`, payload NaNs, ±inf, ±0, ties, subnormal and huge values,
   all-null columns, and multi-chunk columns (`vstack_mut`). Run it in the
   `parallel` build too when the code has a rayon path.

3. Time the edge-case shapes as well as the bench shapes. A fast path can
   regress on null-heavy, sparse (all-zero rows), many-chunk or subnormal
   input, which the criterion frames do not contain.

4. Keep a permanent test only when it pins the new invariant. A property test
   against the old algorithm is a good fit. Check that it fails when the fast
   path is broken (a quick mutation), then restore the code.

## Speedups made

The times below are criterion results with `FEATRS_BENCH_PROFILE=full`, taken
against `main` at `0b36a7e`.

| Area | PR | Before | After |
|---|---|---|---|
| `replace_f64_column`: StandardScaler, MinMaxScaler, RobustScaler and other element-wise transforms | #628 | 4.2–5.4 ms | 0.9–1.9 ms (2.5–4.9x) |
| `RollingAggregator` min/max, 100k rows, window 1000 | #629 | 136 ms | 2.0 ms (~70x) |
| `RollingAggregator` mean/sum (std) | #629 | 79 (137) ms | 57 (116) ms |
| `OneHotEncoder.transform`, 10k rows × 50 categories | #627 | 4.3 ms | 1.4 ms (3.1x) |
| `KBinsDiscretizer` one-hot, 10k × 10 cols × 20 bins | #627 | 18.1 ms | 3.0 ms (6.0x) |
| `Normalizer` L2, 10k × 100 | #630 | 11.8 ms | 3.8 ms (3.1x) |
| Five-step `Pipeline.transform`, 10k × 50 | #628, #630 | 13.3 ms | 7.7–8.8 ms per PR |

### Map value buffers, keep validity (#628)

`replace_f64_column` collected `ca.iter().map(|o| o.and_then(f))`, which
rebuilt a nullable array one `Option` at a time. When the mapping can never
return a null, `ChunkApply::apply_values` maps the raw value slices instead and
reuses the validity bitmap. The closure then also runs on the arbitrary values
under nulls. Their results stay masked, so the closure only has to be unable to
panic on any `f64`.

### Rolling windows (#629)

- The window null check went from O(w) to O(1). Track the newest null index; a
  window holds a null exactly when that index lies inside it.
- Min and max went from O(n·w) to O(n) with a monotonic deque of the indices
  that can still become the extreme. To stay bit-identical with the
  `f64::min`/`f64::max` fold, the code falls back to the fold for two kinds of
  window:
  - all-NaN windows, where the fold returns one of the window's NaNs with its
    sign and payload;
  - windows whose extreme is zero and that hold both `+0.0` and `-0.0`, where
    the fold's choice depends on the target.

### One pass for one-hot output (#627)

Building `k` indicator columns with one pass per column costs O(n·k) compares.
Instead, find each row's category or bin once (binary search over the sorted
categories or bin edges), set that one cell, and move each buffer into its
column with `Float64Chunked::from_vec`, with no copy.

### Row reductions without row gathers (#630)

To reduce across columns per row, keep one accumulator per row and add the
columns in order. The result is the same as folding each gathered row, without
an allocation per row or strided reads. Monomorphize the step function, since
a `fn` pointer blocks inlining. Handle rare rows (here, L2 sums of squares
below `MIN_POSITIVE`) in extra column passes too, not per-row lookups, or
sparse input gets slower.

## Patterns to look for

- **An `Option` iterator collected into a `ChunkedArray`** when the mapping
  cannot add nulls: use `apply_values`, or build a `Vec<f64>` and call
  `from_vec_validity`.
- **An outer loop over output columns and an inner loop over rows** that
  re-derives the same per-row value each time (one-hot, binning, hashing):
  compute it once per row and scatter.
- **A full window scan per row**: use running counts, the newest special index,
  or a monotonic deque. Keep the per-window arithmetic where rounding matters.
- **`ca.get(i)` or `Vec` allocations inside per-row loops**: switch to column
  passes over `downcast_iter()` chunks.
- **`Series::new(name, &vec)`** copies the vector; use
  `Float64Chunked::from_vec`.

## Remaining opportunities

These were measured but not changed. The suggested approach comes first, then
the catch.

### FeatureHasher.transform (55 ms for 10k × 100 → 1024 features)

The time goes to the dense output (1024 × 10k f64, ~80 MB, zeroed and written
at random columns) and to one xxh3 per cell. Options, from safest:

- Hash each distinct value once per column. Iterate the dictionary of a
  Categorical column, or memoize per column with a small map. Buckets and signs
  stay identical because they depend only on the value and the seed.
- Write each row block's cells into an L2-sized tile before copying the tile
  out, so the scattered writes stay in cache.
- Offer a sparse output (CSR or a list of `(row, bucket, sign)`). This is a new
  API, not a drop-in change.

### RobustScaler.fit (8.9 ms for 10k × 100)

Each column calls Polars' `median()` and `quantile()` twice, and each call
copies and selects again. Copy the finite values once and use
`select_nth_unstable` for the three ranks. The catch: Polars interpolates as
`lower + fraction * (upper - lower)`, and the result must use that exact
formula (not `percentile_sorted`'s weighted form) to stay bit-identical. It
must also keep the existing overflow fallback.

### Rolling mean, sum and std (57–116 ms for 100k rows, window 1000)

These remain O(n·w) because each window is summed from scratch. A sliding sum
is O(n) but rounds differently, and with large values it can lose the
residuals that #419 protects. Exact options:

- A sliding exact accumulator, such as a two-sum with an error term or a
  superaccumulator, rounded once per window. Check it bit for bit against
  `window_mean` before replacing it.
- Otherwise, offer the faster approximate kernels (Polars' `rolling_*`) behind
  an explicit opt-in.

Rolling min over data where both signed zeros tie as the extreme still uses the
O(w) fold (116 ms on the worst case). Keeping the deque's choice of zero in line
with `f64::min` on each target would remove that fallback.

### `replace_f64_column_opt`

This helper still collects an `Option` iterator. Its one production caller is
`Binarizer`, whose mapping can emit a null. Build the values and a
`BitmapBuilder` in one pass, then combine with the input validity, for the same
kind of win as #628.
