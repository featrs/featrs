# Python benchmark results

featrs (Python bindings, release build) against scikit-learn and against
hand-written Polars expressions that compute the same result. Every number
below was measured by `benchmarks/run.py` on one machine; nothing is
estimated or extrapolated. The raw measurements are in `results-1t.json` and
`results-all.json` next to this file.

**Machine:** AMD Ryzen 7 7700X (8 cores, 16 logical CPUs), 63 GB RAM,
Windows 11 Pro 26200, desktop on AC power with the Ultimate Performance power
plan. CPython 3.13.15, featrs 0.7.0 (commit `3a7c5fb`), polars 2.2.0, numpy
2.5.5, scikit-learn 1.10.0. Nothing else was started during the runs, but
the usual desktop background apps (chat, game launcher, peripheral agents)
were open, so expect a few percent of noise.

## How it was measured

- **Same answer first.** `benchmarks/check.py` verifies that all three
  implementations of every workload produce the same output (to 1e-6, or to
  the optimizer's tolerance for PowerTransformer's fitted lambda; columns
  compared as a set for PolynomialFeatures, whose column order differs by
  design). It passed for all 19 comparisons before these runs.
- **Same threads.** Each measurement runs in a fresh worker process with
  `POLARS_MAX_THREADS`, `RAYON_NUM_THREADS`, `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set before any import: 1 thread
  per library, then 16 (every logical CPU). A worker above 8 GiB RSS would be
  stopped and reported; none was.
- **Fit and transform separately.** Each is the best of at least 5 runs (up
  to a 1.5 s budget); medians are in the JSON. Transform is timed on an
  already fitted estimator.
- **Inputs.** featrs and Polars get a `polars.DataFrame`; scikit-learn gets
  the same values as a float64 NumPy array (`NaN` where the frame has null).
  *featrs (NumPy)* is featrs given that NumPy array and returning NumPy, so it
  includes the Python layer's conversion both ways.
- **Data.** 10k, 100k and 1M rows; 8 and 64 features (16 at most for
  workloads whose output width grows); normal data, and lognormal data with
  10% missing values for the workloads that accept them. OneHotEncoder uses
  Zipf-distributed categories.
- **Peak memory** is the growth of the worker's peak working set (Windows;
  `ru_maxrss` on Linux/macOS) during one fit + transform, in a separate
  process, above the peak after the input was built.
- **Conversion overhead** is measured on its own: the Polars to Rust and back
  round trip (`featrs._featrs._echo`), and each NumPy/pandas conversion.

Reproduce from `bindings/python` with a release build:

```bash
.venv/bin/maturin develop --release
.venv/bin/python benchmarks/check.py
.venv/bin/python benchmarks/run.py --threads 1 --budget 1.5 --repeats 5 --out benchmarks/results-1t.json
.venv/bin/python benchmarks/run.py --threads 0 --budget 1.5 --repeats 5 --out benchmarks/results-all.json
.venv/bin/python benchmarks/report.py benchmarks/results-1t.json benchmarks/results-all.json
```

## Summary

Ratios are *other / featrs* (above 1: featrs is faster), over every shape
measured, with Polars input for featrs. Rows of `SimpleImputer` without
missing values are left out: featrs plans imputation at fit, so its
transform is a no-op there.

**Against scikit-learn**

- **Fit is usually faster.** StandardScaler, RobustScaler and MaxAbsScaler fit
  1.0-5.3x faster, QuantileTransformer 1.8-4.1x, SimpleImputer 1.1-2.1x.
  Slower: MinMaxScaler on data with nulls (down to 0.37x), OneHotEncoder
  (0.45x), VarianceThreshold at 64 features (0.54x), and PowerTransformer on
  normal data (0.27x; on lognormal data with nulls featrs is up to 1.5x
  faster). Normalizer and PolynomialFeatures fits do almost nothing in either
  library, so their large ratios mean little.
- **Transform is usually slower.** The scalers transform at 0.3-0.8x of
  scikit-learn's speed (at 1M x 64: ~335 ms vs ~210 ms), Normalizer at
  0.15-0.23x single-threaded, OneHotEncoder at 0.6-0.7x. Faster:
  QuantileTransformer (1.7-2.4x), PowerTransformer (0.8-2.0x; slower only on normal
  data at 100k rows), SimpleImputer with nulls (0.9-1.5x), and VarianceThreshold, whose transform is a
  zero-copy column selection (Polars input) where scikit-learn copies.
- **Memory.** At 1M rows featrs's peak is at most 2% above scikit-learn's
  (the scalers: 449 vs 440 MiB) and often far below (SimpleImputer 1M x 64:
  442 vs 1030 MiB; VarianceThreshold: 10 vs 610 MiB; PowerTransformer: 60 vs
  247 MiB). The exception is Normalizer, at about twice scikit-learn's peak
  (1001 vs 504 MiB).

**Against hand-written Polars expressions**

- featrs is slower in almost every case: 1.2-25x for fit and 2-25x for
  transform (StandardScaler 1M x 64, 1 thread: 248/338 ms against 83/38 ms).
  The exceptions are VarianceThreshold's transform at 16 threads (up to 2.6x
  faster: featrs selects columns without copying) and some MinMaxScaler fits
  at 16 threads (up to 1.26x).
  This is time spent in the core crate, not in the Python layer (see the
  conversion overhead below). The core has not been profiled yet; Polars
  fuses a whole expression plan while featrs runs per-column Rust code plus
  its validation, which is the likely difference and the clearest
  optimization target.

**Threads**

- Only `Normalizer` uses more than one thread in featrs (the bindings build
  the crate with its `parallel` feature): its transform is 5.5x faster with
  16 threads (1013 -> 185 ms at 1M x 64), which makes it 1.28x faster than
  scikit-learn. Every other featrs transformer, and every scikit-learn one,
  runs at the same speed with 1 or 16 threads; Polars expressions get faster
  (StandardScaler fit 83 -> 18 ms).

**Conversion overhead (Python layer)**

- The Polars to Rust round trip is 0.03 ms at 8 columns and 0.2 ms at 64,
  independent of the row count (10k to 1M rows): columns are passed, not
  copied.
- NumPy input is copied into columns: 13 ms at 1M x 8, 136 ms at 1M x 64.
  pandas input converts in 3-49 ms at 1M rows. That is why *featrs (NumPy)*
  is slower than featrs on Polars input; pass Polars frames when speed
  matters.

## Tables

### 1 thread(s) per library

featrs 0.7.0, polars 2.2.0, numpy 2.5.5, scikit-learn 1.10.0, CPython 3.13.15; AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD (16 logical CPUs), Windows-11-10.0.26200-SP0.

Times are the best of several runs, in milliseconds. featrs and Polars take a Polars frame; scikit-learn takes the same data as a NumPy array. *featrs (NumPy)* is featrs given that NumPy array, so it includes the conversion in and out. Speed-up columns are *other / featrs* on Polars input (above 1 means featrs is faster). Peak memory is the growth of peak RSS (peak working set on Windows) during one fit + transform, in MiB.

| workload | rows | features | data | featrs fit | sklearn fit | polars fit | featrs transform | sklearn transform | polars transform | featrs (NumPy) fit / transform | vs sklearn (fit / transform) | vs polars (fit / transform) | peak MiB featrs / sklearn / polars |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| StandardScaler | 10,000 | 8 | normal | 0.34 | 0.63 | 0.10 | 0.27 | 0.19 | 0.13 | 0.61 / 0.62 | 1.89x / 0.70x | 0.29x / 0.49x | 1.6 / 0.8 / 1.3 |
| StandardScaler | 10,000 | 8 | lognormal, 10% null | 0.28 | 1.12 | 0.16 | 0.36 | 0.20 | 0.14 | 0.59 / 0.90 | 4.03x / 0.56x | 0.56x / 0.39x | 1.8 / 1.4 / 1.2 |
| StandardScaler | 10,000 | 64 | normal | 2.56 | 2.48 | 0.52 | 3.10 | 1.27 | 0.82 | 5.28 / 6.03 | 0.97x / 0.41x | 0.20x / 0.27x | 5.9 / 5.6 / 6.3 |
| StandardScaler | 10,000 | 64 | lognormal, 10% null | 2.10 | 8.30 | 0.97 | 4.21 | 1.36 | 0.81 | 4.89 / 8.50 | 3.95x / 0.32x | 0.46x / 0.19x | 6.3 / 11.0 / 6.1 |
| StandardScaler | 100,000 | 8 | normal | 2.99 | 6.16 | 0.49 | 3.52 | 2.14 | 0.33 | 4.64 / 5.40 | 2.06x / 0.61x | 0.16x / 0.09x | 7.1 / 7.0 / 7.9 |
| StandardScaler | 100,000 | 8 | lognormal, 10% null | 2.40 | 12.81 | 1.05 | 4.08 | 2.24 | 0.33 | 4.19 / 8.21 | 5.33x / 0.55x | 0.44x / 0.08x | 7.4 / 13.9 / 7.8 |
| StandardScaler | 100,000 | 64 | normal | 24.49 | 29.21 | 4.30 | 29.85 | 15.49 | 4.44 | 40.36 / 49.74 | 1.19x / 0.52x | 0.18x / 0.15x | 50.0 / 55.1 / 53.8 |
| StandardScaler | 100,000 | 64 | lognormal, 10% null | 19.99 | 90.76 | 8.60 | 37.14 | 17.97 | 4.39 | 36.27 / 69.28 | 4.54x / 0.48x | 0.43x / 0.12x | 49.4 / 108.5 / 51.9 |
| StandardScaler | 1,000,000 | 8 | normal | 31.26 | 69.04 | 5.23 | 36.32 | 29.05 | 4.65 | 44.45 / 51.14 | 2.21x / 0.80x | 0.17x / 0.13x | 62.2 / 68.8 / 69.7 |
| StandardScaler | 1,000,000 | 8 | lognormal, 10% null | 31.69 | 146.43 | 10.84 | 42.41 | 32.48 | 4.57 | 45.01 / 74.90 | 4.62x / 0.77x | 0.34x / 0.11x | 59.7 / 133.9 / 66.1 |
| StandardScaler | 1,000,000 | 64 | normal | 246.77 | 323.09 | 42.89 | 280.26 | 187.84 | 40.41 | 387.19 / 451.35 | 1.31x / 0.67x | 0.17x / 0.14x | 489.7 / 549.4 / 500.9 |
| StandardScaler | 1,000,000 | 64 | lognormal, 10% null | 248.24 | 983.96 | 83.42 | 337.82 | 209.39 | 38.23 | 384.59 / 627.36 | 3.96x / 0.62x | 0.34x / 0.11x | 448.8 / 1050.1 / 452.1 |
| MinMaxScaler | 10,000 | 8 | normal | 0.07 | 0.41 | 0.06 | 0.29 | 0.17 | 0.13 | 0.35 / 0.63 | 5.77x / 0.58x | 0.84x / 0.46x | 1.6 / 0.7 / 1.3 |
| MinMaxScaler | 10,000 | 8 | lognormal, 10% null | 0.36 | 0.76 | 0.07 | 0.37 | 0.19 | 0.14 | 0.65 / 0.89 | 2.12x / 0.51x | 0.20x / 0.37x | 1.6 / 0.7 / 1.2 |
| MinMaxScaler | 10,000 | 64 | normal | 0.54 | 1.07 | 0.27 | 3.42 | 1.55 | 0.83 | 3.14 / 6.32 | 1.99x / 0.45x | 0.50x / 0.24x | 6.0 / 5.0 / 6.3 |
| MinMaxScaler | 10,000 | 64 | lognormal, 10% null | 2.97 | 1.09 | 0.35 | 4.01 | 1.28 | 0.81 | 5.72 / 8.24 | 0.37x / 0.32x | 0.12x / 0.20x | 6.0 / 5.5 / 6.2 |
| MinMaxScaler | 100,000 | 8 | normal | 0.54 | 3.31 | 0.18 | 3.48 | 2.10 | 0.32 | 2.09 / 5.70 | 6.11x / 0.60x | 0.33x / 0.09x | 7.1 / 6.2 / 7.9 |
| MinMaxScaler | 100,000 | 8 | lognormal, 10% null | 3.51 | 6.62 | 0.30 | 4.15 | 2.17 | 0.33 | 5.30 / 7.96 | 1.89x / 0.52x | 0.08x / 0.08x | 7.2 / 6.9 / 7.8 |
| MinMaxScaler | 100,000 | 64 | normal | 4.33 | 7.41 | 1.83 | 30.85 | 15.22 | 4.38 | 20.63 / 51.16 | 1.71x / 0.49x | 0.42x / 0.14x | 49.9 / 48.9 / 53.5 |
| MinMaxScaler | 100,000 | 64 | lognormal, 10% null | 28.78 | 13.72 | 2.46 | 36.61 | 18.20 | 4.37 | 44.68 / 68.07 | 0.48x / 0.50x | 0.09x / 0.12x | 49.2 / 47.4 / 51.9 |
| MinMaxScaler | 1,000,000 | 8 | normal | 5.45 | 39.02 | 2.02 | 36.45 | 28.04 | 4.89 | 18.94 / 52.54 | 7.16x / 0.77x | 0.37x / 0.13x | 62.2 / 61.3 / 69.8 |
| MinMaxScaler | 1,000,000 | 8 | lognormal, 10% null | 35.40 | 72.69 | 2.87 | 41.83 | 31.07 | 4.45 | 49.74 / 74.32 | 2.05x / 0.74x | 0.08x / 0.11x | 59.6 / 57.6 / 66.2 |
| MinMaxScaler | 1,000,000 | 64 | normal | 42.40 | 102.59 | 18.79 | 290.01 | 182.28 | 37.57 | 176.50 / 444.86 | 2.42x / 0.63x | 0.44x / 0.13x | 489.7 / 488.4 / 500.8 |
| MinMaxScaler | 1,000,000 | 64 | lognormal, 10% null | 282.50 | 167.80 | 23.15 | 336.21 | 212.81 | 38.76 | 425.37 / 624.94 | 0.59x / 0.63x | 0.08x / 0.12x | 448.6 / 439.7 / 452.0 |
| RobustScaler | 10,000 | 8 | normal | 0.71 | 2.09 | 0.41 | 0.28 | 0.18 | 0.13 | 0.99 / 0.63 | 2.95x / 0.64x | 0.58x / 0.49x | 1.6 / 0.9 / 1.5 |
| RobustScaler | 10,000 | 8 | lognormal, 10% null | 0.59 | 2.21 | 0.41 | 0.36 | 0.22 | 0.13 | 0.87 / 0.88 | 3.73x / 0.61x | 0.70x / 0.37x | 1.8 / 0.8 / 1.4 |
| RobustScaler | 10,000 | 64 | normal | 5.73 | 15.94 | 3.03 | 3.33 | 1.27 | 0.82 | 8.54 / 6.17 | 2.78x / 0.38x | 0.53x / 0.25x | 6.0 / 5.2 / 6.7 |
| RobustScaler | 10,000 | 64 | lognormal, 10% null | 4.40 | 16.67 | 2.78 | 4.24 | 1.49 | 1.09 | 7.45 / 8.98 | 3.79x / 0.35x | 0.63x / 0.26x | 6.2 / 5.8 / 6.6 |
| RobustScaler | 100,000 | 8 | normal | 6.94 | 15.55 | 2.92 | 3.40 | 2.14 | 0.33 | 8.58 / 5.31 | 2.24x / 0.63x | 0.42x / 0.10x | 7.1 / 7.8 / 8.3 |
| RobustScaler | 100,000 | 8 | lognormal, 10% null | 4.35 | 15.94 | 2.47 | 4.09 | 2.23 | 0.33 | 6.09 / 7.99 | 3.67x / 0.55x | 0.57x / 0.08x | 7.4 / 8.2 / 8.1 |
| RobustScaler | 100,000 | 64 | normal | 55.73 | 179.78 | 24.32 | 29.50 | 15.26 | 4.31 | 70.79 / 49.06 | 3.23x / 0.52x | 0.44x / 0.15x | 50.0 / 50.6 / 54.8 |
| RobustScaler | 100,000 | 64 | lognormal, 10% null | 41.66 | 187.11 | 22.63 | 36.53 | 17.69 | 4.43 | 57.37 / 68.04 | 4.49x / 0.48x | 0.54x / 0.12x | 49.8 / 49.2 / 53.0 |
| RobustScaler | 1,000,000 | 8 | normal | 89.75 | 202.23 | 32.38 | 35.85 | 28.69 | 5.09 | 103.00 / 51.37 | 2.25x / 0.80x | 0.36x / 0.14x | 62.2 / 62.1 / 70.0 |
| RobustScaler | 1,000,000 | 8 | lognormal, 10% null | 80.44 | 206.01 | 26.75 | 41.72 | 31.28 | 4.51 | 94.36 / 74.78 | 2.56x / 0.75x | 0.33x / 0.11x | 59.7 / 57.8 / 73.2 |
| RobustScaler | 1,000,000 | 64 | normal | 734.82 | 2150.87 | 255.21 | 276.32 | 188.65 | 38.47 | 862.56 / 431.76 | 2.93x / 0.68x | 0.35x / 0.14x | 489.7 / 489.4 / 501.4 |
| RobustScaler | 1,000,000 | 64 | lognormal, 10% null | 621.54 | 2225.04 | 206.95 | 346.63 | 209.79 | 38.14 | 760.56 / 634.21 | 3.58x / 0.61x | 0.33x / 0.11x | 448.7 / 439.8 / 459.4 |
| MaxAbsScaler | 10,000 | 8 | normal | 0.12 | 0.26 | 0.06 | 0.27 | 0.15 | 0.09 | 0.39 / 0.61 | 2.17x / 0.56x | 0.53x / 0.33x | 1.6 / 0.7 / 1.3 |
| MaxAbsScaler | 10,000 | 8 | lognormal, 10% null | 0.18 | 0.43 | 0.09 | 0.36 | 0.15 | 0.09 | 0.46 / 0.86 | 2.35x / 0.42x | 0.47x / 0.26x | 1.6 / 0.8 / 1.2 |
| MaxAbsScaler | 10,000 | 64 | normal | 0.88 | 1.07 | 0.31 | 3.28 | 1.06 | 0.46 | 3.56 / 6.36 | 1.22x / 0.32x | 0.35x / 0.14x | 5.9 / 5.0 / 6.0 |
| MaxAbsScaler | 10,000 | 64 | lognormal, 10% null | 1.40 | 1.41 | 0.37 | 4.02 | 1.16 | 0.47 | 4.24 / 8.11 | 1.00x / 0.29x | 0.26x / 0.12x | 6.0 / 5.5 / 5.9 |
| MaxAbsScaler | 100,000 | 8 | normal | 0.98 | 2.61 | 0.22 | 3.30 | 1.57 | 0.19 | 2.63 / 5.51 | 2.67x / 0.48x | 0.22x / 0.06x | 7.1 / 6.2 / 7.1 |
| MaxAbsScaler | 100,000 | 8 | lognormal, 10% null | 1.62 | 4.32 | 0.28 | 4.10 | 1.69 | 0.18 | 3.22 / 7.76 | 2.67x / 0.41x | 0.17x / 0.04x | 7.2 / 6.9 / 7.0 |
| MaxAbsScaler | 100,000 | 64 | normal | 7.78 | 12.97 | 2.10 | 29.52 | 12.26 | 3.31 | 24.14 / 50.23 | 1.67x / 0.42x | 0.27x / 0.11x | 49.9 / 48.9 / 52.6 |
| MaxAbsScaler | 100,000 | 64 | lognormal, 10% null | 12.89 | 16.98 | 2.64 | 36.45 | 14.37 | 3.19 | 29.36 / 68.61 | 1.32x / 0.39x | 0.20x / 0.09x | 49.2 / 47.4 / 50.9 |
| MaxAbsScaler | 1,000,000 | 8 | normal | 9.53 | 32.72 | 2.15 | 34.99 | 21.41 | 3.57 | 23.13 / 51.28 | 3.43x / 0.61x | 0.23x / 0.10x | 62.2 / 61.2 / 62.1 |
| MaxAbsScaler | 1,000,000 | 8 | lognormal, 10% null | 15.43 | 51.19 | 2.88 | 42.11 | 24.27 | 3.47 | 29.32 / 73.83 | 3.32x / 0.58x | 0.19x / 0.08x | 59.4 / 57.6 / 58.5 |
| MaxAbsScaler | 1,000,000 | 64 | normal | 76.26 | 158.95 | 16.96 | 278.84 | 151.72 | 32.66 | 211.41 / 438.68 | 2.08x / 0.54x | 0.22x / 0.12x | 489.7 / 488.4 / 493.0 |
| MaxAbsScaler | 1,000,000 | 64 | lognormal, 10% null | 126.41 | 199.74 | 22.03 | 339.68 | 174.83 | 33.20 | 265.51 / 630.24 | 1.58x / 0.51x | 0.17x / 0.10x | 448.5 / 439.7 / 444.2 |
| SimpleImputer(mean) | 10,000 | 8 | normal (no nulls: featrs transform is a no-op) | 0.21 | 0.55 | 0.04 | 0.04 | 0.32 | 0.08 | 0.50 / 0.33 | 2.55x / 8.86x | 0.19x / 2.28x | 1.1 / 42.1 / 0.4 |
| SimpleImputer(mean) | 10,000 | 8 | lognormal, 10% null | 0.32 | 0.66 | 0.05 | 0.33 | 0.40 | 0.11 | 0.62 / 0.69 | 2.09x / 1.22x | 0.15x / 0.32x | 1.6 / 42.4 / 1.1 |
| SimpleImputer(mean) | 10,000 | 64 | normal (no nulls: featrs transform is a no-op) | 1.75 | 1.75 | 0.13 | 0.22 | 2.42 | 0.40 | 4.48 / 3.08 | 1.00x / 11.17x | 0.08x / 1.86x | 1.2 / 46.9 / 0.5 |
| SimpleImputer(mean) | 10,000 | 64 | lognormal, 10% null | 2.55 | 3.37 | 0.20 | 3.81 | 3.49 | 0.57 | 5.33 / 6.92 | 1.32x / 0.92x | 0.08x / 0.15x | 6.2 / 51.0 / 5.9 |
| SimpleImputer(mean) | 100,000 | 8 | normal (no nulls: featrs transform is a no-op) | 2.88 | 4.26 | 0.10 | 0.04 | 2.77 | 0.08 | 4.49 / 1.63 | 1.48x / 72.41x | 0.03x / 2.13x | 2.4 / 48.5 / 0.4 |
| SimpleImputer(mean) | 100,000 | 8 | lognormal, 10% null | 3.90 | 6.35 | 0.18 | 3.86 | 4.18 | 0.22 | 5.54 / 6.18 | 1.63x / 1.08x | 0.05x / 0.06x | 7.3 / 54.2 / 7.0 |
| SimpleImputer(mean) | 100,000 | 64 | normal (no nulls: featrs transform is a no-op) | 23.53 | 20.79 | 0.83 | 0.21 | 27.38 | 0.41 | 39.38 / 16.48 | 0.88x / 127.76x | 0.04x / 1.90x | 2.4 / 101.7 / 0.5 |
| SimpleImputer(mean) | 100,000 | 64 | lognormal, 10% null | 32.16 | 36.53 | 1.40 | 34.32 | 41.69 | 4.13 | 47.54 / 54.06 | 1.14x / 1.21x | 0.04x / 0.12x | 48.9 / 143.8 / 51.7 |
| SimpleImputer(mean) | 1,000,000 | 8 | normal (no nulls: featrs transform is a no-op) | 36.49 | 48.02 | 0.95 | 0.04 | 35.84 | 0.08 | 49.75 / 13.61 | 1.32x / 914.25x | 0.03x / 2.01x | 9.6 / 117.4 / 0.4 |
| SimpleImputer(mean) | 1,000,000 | 8 | lognormal, 10% null | 45.37 | 69.35 | 1.71 | 39.92 | 53.04 | 4.68 | 58.75 / 56.23 | 1.53x / 1.33x | 0.04x / 0.12x | 59.2 / 166.9 / 59.4 |
| SimpleImputer(mean) | 1,000,000 | 64 | normal (no nulls: featrs transform is a no-op) | 293.21 | 218.42 | 9.22 | 0.21 | 328.24 | 0.39 | 429.76 / 133.87 | 0.74x / 1587.25x | 0.03x / 1.91x | 9.6 / 651.4 / 0.5 |
| SimpleImputer(mean) | 1,000,000 | 64 | lognormal, 10% null | 361.86 | 391.98 | 13.30 | 316.23 | 485.70 | 40.41 | 495.78 / 481.59 | 1.08x / 1.54x | 0.04x / 0.13x | 441.9 / 1029.5 / 452.2 |
| Normalizer(l2) | 10,000 | 8 | normal | 0.03 | 0.08 | 0.00 | 1.33 | 0.28 | 0.20 | 0.30 / 1.66 | 2.97x / 0.21x | 0.00x / 0.15x | 2.6 / 0.8 / 2.0 |
| Normalizer(l2) | 10,000 | 8 | lognormal | 0.03 | 0.08 | 0.00 | 1.33 | 0.29 | 0.19 | 0.31 / 1.67 | 3.18x / 0.22x | 0.00x / 0.15x | 2.6 / 0.8 / 2.0 |
| Normalizer(l2) | 10,000 | 64 | normal | 0.10 | 0.17 | 0.00 | 10.96 | 1.61 | 0.88 | 2.69 / 13.22 | 1.74x / 0.15x | 0.00x / 0.08x | 10.9 / 5.1 / 6.7 |
| Normalizer(l2) | 10,000 | 64 | lognormal | 0.10 | 0.18 | 0.00 | 10.59 | 1.64 | 0.91 | 2.81 / 13.64 | 1.83x / 0.15x | 0.00x / 0.09x | 11.0 / 5.1 / 6.7 |
| Normalizer(l2) | 100,000 | 8 | normal | 0.03 | 0.19 | 0.00 | 15.87 | 2.58 | 0.62 | 1.54 / 17.86 | 7.04x / 0.16x | 0.00x / 0.04x | 15.3 / 7.7 / 9.0 |
| Normalizer(l2) | 100,000 | 8 | lognormal | 0.03 | 0.21 | 0.00 | 15.66 | 2.50 | 0.61 | 1.58 / 18.06 | 7.53x / 0.16x | 0.00x / 0.04x | 15.4 / 7.7 / 9.0 |
| Normalizer(l2) | 100,000 | 64 | normal | 0.10 | 3.42 | 0.00 | 107.10 | 17.64 | 9.71 | 16.41 / 114.64 | 35.00x / 0.16x | 0.00x / 0.09x | 100.9 / 50.4 / 72.5 |
| Normalizer(l2) | 100,000 | 64 | lognormal | 0.10 | 3.40 | 0.00 | 105.53 | 18.24 | 7.87 | 16.41 / 114.12 | 33.04x / 0.17x | 0.00x / 0.07x | 100.9 / 50.4 / 72.2 |
| Normalizer(l2) | 1,000,000 | 8 | normal | 0.03 | 7.71 | 0.00 | 153.99 | 35.92 | 11.95 | 13.46 / 170.85 | 268.70x / 0.23x | 0.00x / 0.08x | 145.9 / 76.5 / 100.8 |
| Normalizer(l2) | 1,000,000 | 8 | lognormal | 0.03 | 7.81 | 0.00 | 154.53 | 35.57 | 11.62 | 13.52 / 171.33 | 253.67x / 0.23x | 0.00x / 0.08x | 145.9 / 76.4 / 100.8 |
| Normalizer(l2) | 1,000,000 | 64 | normal | 0.10 | 63.89 | 0.00 | 1040.13 | 233.74 | 79.14 | 133.28 / 1102.24 | 651.92x / 0.22x | 0.00x / 0.08x | 1000.7 / 503.6 / 524.0 |
| Normalizer(l2) | 1,000,000 | 64 | lognormal | 0.10 | 63.45 | 0.00 | 1013.24 | 237.27 | 82.78 | 133.42 / 1081.34 | 655.44x / 0.23x | 0.00x / 0.08x | 1000.6 / 503.6 / 524.0 |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | normal | 126.27 | 60.59 | - | 1.40 | 1.46 | - | 126.45 / 1.78 | 0.48x / 1.04x | - / - | 1.6 / 1.5 / - |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | lognormal, 10% null | 115.21 | 170.86 | - | 1.26 | 1.89 | - | 115.77 / 1.81 | 1.48x / 1.50x | - / - | 1.6 / 2.7 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | normal | 1259.23 | 335.85 | - | 15.19 | 12.19 | - | 1263.43 / 16.76 | 0.27x / 0.80x | - / - | 7.2 / 13.9 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | lognormal, 10% null | 1163.39 | 1647.39 | - | 13.05 | 16.38 | - | 1171.66 / 17.08 | 1.42x / 1.25x | - / - | 7.2 / 25.3 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | normal | 13575.23 | 4978.68 | - | 145.43 | 213.18 | - | 13580.12 / 161.80 | 0.37x / 1.47x | - / - | 63.1 / 129.9 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | lognormal, 10% null | 12377.81 | 18731.45 | - | 129.09 | 260.40 | - | 12384.27 / 161.31 | 1.51x / 2.02x | - / - | 59.5 / 246.7 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | normal | 1.29 | 5.32 | - | 3.91 | 6.78 | - | 1.70 / 4.53 | 4.13x / 1.73x | - / - | 1.8 / 1.3 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | lognormal, 10% null | 1.20 | 4.87 | - | 3.44 | 6.31 | - | 1.50 / 4.00 | 4.06x / 1.83x | - / - | 1.7 / 1.3 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | normal | 9.58 | 39.30 | - | 30.56 | 54.98 | - | 12.67 / 34.54 | 4.10x / 1.80x | - / - | 6.6 / 6.0 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | lognormal, 10% null | 9.49 | 39.04 | - | 28.66 | 50.73 | - | 12.41 / 33.52 | 4.11x / 1.77x | - / - | 6.7 / 6.4 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | normal | 14.26 | 33.60 | - | 37.85 | 69.21 | - | 15.93 / 40.43 | 2.36x / 1.83x | - / - | 7.2 / 10.7 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | lognormal, 10% null | 13.48 | 31.58 | - | 34.45 | 62.50 | - | 15.20 / 38.62 | 2.34x / 1.81x | - / - | 7.3 / 10.0 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | normal | 113.84 | 306.75 | - | 300.31 | 623.01 | - | 132.15 / 326.21 | 2.69x / 2.07x | - / - | 51.0 / 54.1 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | lognormal, 10% null | 107.30 | 292.72 | - | 275.73 | 582.41 | - | 125.36 / 308.93 | 2.73x / 2.11x | - / - | 50.1 / 52.7 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | normal | 175.00 | 331.94 | - | 376.99 | 737.52 | - | 191.66 / 409.81 | 1.90x / 1.96x | - / - | 63.1 / 95.8 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | lognormal, 10% null | 169.08 | 311.66 | - | 338.94 | 679.10 | - | 179.28 / 368.83 | 1.84x / 2.00x | - / - | 59.6 / 89.2 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | normal | 1423.59 | 3010.30 | - | 3026.36 | 6930.51 | - | 1553.10 / 3181.91 | 2.11x / 2.29x | - / - | 490.9 / 523.7 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | lognormal, 10% null | 1332.63 | 2889.25 | - | 2690.47 | 6438.47 | - | 1476.04 / 2977.26 | 2.17x / 2.39x | - / - | 449.4 / 471.8 / - |
| VarianceThreshold(0) | 10,000 | 8 | normal | 0.60 | 0.84 | 0.08 | 0.04 | 0.11 | 0.04 | 0.87 / 0.35 | 1.39x / 2.93x | 0.13x / 1.02x | 1.2 / 0.9 / 0.2 |
| VarianceThreshold(0) | 10,000 | 8 | lognormal | 0.60 | 0.82 | 0.08 | 0.04 | 0.11 | 0.04 | 0.86 / 0.35 | 1.37x / 2.88x | 0.13x / 1.05x | 1.2 / 0.9 / 0.2 |
| VarianceThreshold(0) | 10,000 | 64 | normal | 4.82 | 2.64 | 0.42 | 0.23 | 1.01 | 0.11 | 7.70 / 3.00 | 0.55x / 4.38x | 0.09x / 0.48x | 1.2 / 6.2 / 0.3 |
| VarianceThreshold(0) | 10,000 | 64 | lognormal | 4.84 | 2.62 | 0.42 | 0.22 | 1.06 | 0.11 | 7.39 / 3.00 | 0.54x / 4.81x | 0.09x / 0.52x | 1.2 / 6.2 / 0.3 |
| VarianceThreshold(0) | 100,000 | 8 | normal | 6.76 | 7.87 | 0.43 | 0.04 | 1.15 | 0.04 | 8.46 / 1.72 | 1.16x / 27.89x | 0.06x / 0.89x | 2.4 / 7.8 / 0.2 |
| VarianceThreshold(0) | 100,000 | 8 | lognormal | 6.80 | 7.68 | 0.42 | 0.04 | 1.15 | 0.04 | 8.49 / 1.66 | 1.13x / 28.29x | 0.06x / 0.88x | 2.4 / 7.9 / 0.2 |
| VarianceThreshold(0) | 100,000 | 64 | normal | 54.28 | 32.63 | 3.41 | 0.24 | 27.33 | 0.11 | 70.96 / 17.12 | 0.60x / 115.92x | 0.06x / 0.48x | 2.4 / 61.3 / 0.3 |
| VarianceThreshold(0) | 100,000 | 64 | lognormal | 54.50 | 31.45 | 3.36 | 0.36 | 27.16 | 0.11 | 70.92 / 16.63 | 0.58x / 75.79x | 0.06x / 0.31x | 2.4 / 61.1 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 8 | normal | 75.38 | 87.25 | 4.20 | 0.04 | 16.62 | 0.04 | 88.25 / 13.75 | 1.16x / 411.30x | 0.06x / 0.89x | 9.6 / 76.4 / 0.2 |
| VarianceThreshold(0) | 1,000,000 | 8 | lognormal | 75.36 | 87.49 | 4.06 | 0.04 | 16.57 | 0.04 | 89.85 / 13.62 | 1.16x / 391.70x | 0.05x / 0.88x | 9.6 / 76.4 / 0.2 |
| VarianceThreshold(0) | 1,000,000 | 64 | normal | 600.30 | 342.66 | 33.50 | 0.22 | 320.60 | 0.12 | 746.02 / 133.76 | 0.57x / 1430.61x | 0.06x / 0.52x | 9.7 / 610.5 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 64 | lognormal | 605.77 | 344.23 | 32.49 | 0.23 | 321.49 | 0.12 | 766.43 / 134.40 | 0.57x / 1394.13x | 0.05x / 0.50x | 9.7 / 610.4 / 0.3 |
| PolynomialFeatures(degree=2) | 10,000 | 8 | normal | 0.04 | 0.09 | - | 2.75 | 1.64 | - | 0.32 / 3.63 | 2.31x / 0.59x | - / - | 4.0 / 4.4 / - |
| PolynomialFeatures(degree=2) | 10,000 | 8 | lognormal | 0.04 | 0.09 | - | 2.76 | 1.62 | - | 0.31 / 3.90 | 2.36x / 0.59x | - / - | 4.0 / 4.3 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | normal | 0.04 | 0.21 | - | 32.05 | 23.65 | - | 1.59 / 36.21 | 5.21x / 0.74x | - / - | 29.4 / 40.7 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | lognormal | 0.04 | 0.21 | - | 31.69 | 23.59 | - | 1.59 / 35.44 | 5.37x / 0.74x | - / - | 29.5 / 40.7 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | normal | 0.04 | 7.68 | - | 309.22 | 334.51 | - | 13.56 / 336.96 | 192.52x / 1.08x | - / - | 283.7 / 404.6 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | lognormal | 0.04 | 7.72 | - | 310.27 | 335.88 | - | 13.55 / 337.23 | 191.64x / 1.08x | - / - | 283.7 / 404.6 / - |
| OneHotEncoder | 10,000 | 8 | category | 3.20 | 1.50 | 0.77 | 12.09 | 7.02 | 4.25 | - / - | 0.47x / 0.58x | 0.24x / 0.35x | 5.0 / 5.8 / 10.7 |
| OneHotEncoder | 100,000 | 8 | category | 30.87 | 13.98 | 5.31 | 100.72 | 68.33 | 24.17 | - / - | 0.45x / 0.68x | 0.17x / 0.24x | 42.5 / 61.8 / 53.0 |
| OneHotEncoder | 1,000,000 | 8 | category | 315.86 | 144.61 | 49.57 | 1053.07 | 737.45 | 215.56 | - / - | 0.46x / 0.70x | 0.16x / 0.20x | 407.9 / 598.7 / 414.2 |

#### Conversion overhead (featrs Python layer)

Best time in milliseconds for the input sizes above (one row per shape; the conversions do not depend on the workload).

| rows | features | Polars↔Rust round trip | NumPy→Polars | pandas→Polars | Polars→NumPy | Polars→pandas |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 8 | 0.029 | 0.252 | 0.839 | 0.018 | 0.428 |
| 10,000 | 64 | 0.204 | 2.514 | 3.124 | 0.098 | 2.657 |
| 100,000 | 8 | 0.030 | 1.490 | 0.908 | 0.102 | 2.771 |
| 100,000 | 64 | 0.200 | 15.988 | 6.518 | 2.450 | 22.064 |
| 1,000,000 | 8 | 0.031 | 13.269 | 5.334 | 2.210 | 26.383 |
| 1,000,000 | 64 | 0.217 | 136.345 | 48.739 | 18.984 | 216.537 |

### 16 thread(s) per library

featrs 0.7.0, polars 2.2.0, numpy 2.5.5, scikit-learn 1.10.0, CPython 3.13.15; AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD (16 logical CPUs), Windows-11-10.0.26200-SP0.

Times are the best of several runs, in milliseconds. featrs and Polars take a Polars frame; scikit-learn takes the same data as a NumPy array. *featrs (NumPy)* is featrs given that NumPy array, so it includes the conversion in and out. Speed-up columns are *other / featrs* on Polars input (above 1 means featrs is faster). Peak memory is the growth of peak RSS (peak working set on Windows) during one fit + transform, in MiB.

| workload | rows | features | data | featrs fit | sklearn fit | polars fit | featrs transform | sklearn transform | polars transform | featrs (NumPy) fit / transform | vs sklearn (fit / transform) | vs polars (fit / transform) | peak MiB featrs / sklearn / polars |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| StandardScaler | 10,000 | 8 | normal | 0.33 | 0.64 | 0.12 | 0.27 | 0.20 | 0.16 | 0.67 / 0.75 | 1.94x / 0.74x | 0.35x / 0.58x | 1.8 / 1.1 / 2.5 |
| StandardScaler | 10,000 | 8 | lognormal, 10% null | 0.28 | 1.09 | 0.12 | 0.35 | 0.20 | 0.19 | 0.62 / 0.85 | 3.95x / 0.57x | 0.44x / 0.53x | 2.0 / 1.7 / 2.3 |
| StandardScaler | 10,000 | 64 | normal | 2.54 | 2.55 | 0.26 | 3.44 | 1.31 | 0.67 | 5.26 / 5.86 | 1.00x / 0.38x | 0.10x / 0.19x | 6.0 / 5.6 / 8.0 |
| StandardScaler | 10,000 | 64 | lognormal, 10% null | 2.10 | 8.21 | 0.32 | 4.05 | 1.39 | 0.68 | 4.80 / 6.75 | 3.92x / 0.34x | 0.15x / 0.17x | 6.2 / 11.1 / 7.9 |
| StandardScaler | 100,000 | 8 | normal | 3.04 | 6.07 | 0.18 | 3.39 | 2.17 | 0.24 | 4.77 / 5.15 | 1.99x / 0.64x | 0.06x / 0.07x | 7.3 / 7.2 / 14.0 |
| StandardScaler | 100,000 | 8 | lognormal, 10% null | 2.44 | 13.12 | 0.30 | 4.19 | 2.26 | 0.25 | 4.17 / 6.61 | 5.37x / 0.54x | 0.12x / 0.06x | 8.3 / 13.9 / 13.7 |
| StandardScaler | 100,000 | 64 | normal | 24.07 | 29.82 | 1.28 | 29.37 | 15.40 | 3.82 | 40.49 / 49.04 | 1.24x / 0.52x | 0.05x / 0.13x | 50.0 / 55.0 / 76.4 |
| StandardScaler | 100,000 | 64 | lognormal, 10% null | 19.25 | 90.39 | 1.59 | 35.79 | 17.68 | 3.84 | 36.02 / 57.85 | 4.70x / 0.49x | 0.08x / 0.11x | 51.2 / 110.0 / 60.0 |
| StandardScaler | 1,000,000 | 8 | normal | 30.94 | 69.18 | 1.86 | 34.72 | 28.19 | 6.64 | 44.44 / 50.81 | 2.24x / 0.81x | 0.06x / 0.19x | 62.2 / 68.8 / 123.8 |
| StandardScaler | 1,000,000 | 8 | lognormal, 10% null | 30.67 | 143.97 | 2.16 | 42.21 | 31.54 | 6.44 | 44.37 / 61.89 | 4.69x / 0.75x | 0.07x / 0.15x | 63.2 / 137.5 / 123.6 |
| StandardScaler | 1,000,000 | 64 | normal | 242.97 | 315.63 | 17.61 | 276.83 | 183.58 | 58.69 | 383.43 / 443.73 | 1.30x / 0.66x | 0.07x / 0.21x | 489.8 / 549.4 / 588.2 |
| StandardScaler | 1,000,000 | 64 | lognormal, 10% null | 242.68 | 955.89 | 18.09 | 333.89 | 209.96 | 55.97 | 382.85 / 525.58 | 3.94x / 0.63x | 0.07x / 0.17x | 454.2 / 1055.5 / 543.9 |
| MinMaxScaler | 10,000 | 8 | normal | 0.07 | 0.42 | 0.09 | 0.30 | 0.17 | 0.18 | 0.41 / 0.85 | 5.83x / 0.58x | 1.26x / 0.61x | 1.8 / 0.9 / 2.5 |
| MinMaxScaler | 10,000 | 8 | lognormal, 10% null | 0.36 | 0.75 | 0.09 | 0.37 | 0.19 | 0.19 | 0.70 / 0.84 | 2.11x / 0.50x | 0.26x / 0.51x | 1.8 / 0.9 / 2.1 |
| MinMaxScaler | 10,000 | 64 | normal | 0.53 | 0.62 | 0.20 | 3.35 | 1.21 | 0.67 | 3.43 / 6.45 | 1.17x / 0.36x | 0.38x / 0.20x | 6.0 / 5.0 / 7.9 |
| MinMaxScaler | 10,000 | 64 | lognormal, 10% null | 3.00 | 1.11 | 0.23 | 4.19 | 1.33 | 0.67 | 5.87 / 6.68 | 0.37x / 0.32x | 0.08x / 0.16x | 6.1 / 5.5 / 7.7 |
| MinMaxScaler | 100,000 | 8 | normal | 0.54 | 3.33 | 0.10 | 3.44 | 2.07 | 0.23 | 2.17 / 5.49 | 6.18x / 0.60x | 0.19x / 0.07x | 7.2 / 6.4 / 14.0 |
| MinMaxScaler | 100,000 | 8 | lognormal, 10% null | 3.60 | 6.61 | 0.13 | 4.12 | 2.21 | 0.25 | 5.22 / 6.42 | 1.84x / 0.54x | 0.04x / 0.06x | 7.2 / 6.9 / 13.6 |
| MinMaxScaler | 100,000 | 64 | normal | 4.42 | 7.59 | 1.16 | 31.06 | 15.44 | 3.88 | 20.65 / 50.48 | 1.72x / 0.50x | 0.26x / 0.12x | 49.9 / 48.9 / 64.0 |
| MinMaxScaler | 100,000 | 64 | lognormal, 10% null | 29.20 | 13.61 | 1.30 | 36.62 | 17.35 | 4.00 | 45.39 / 57.76 | 0.47x / 0.47x | 0.04x / 0.11x | 50.8 / 48.9 / 62.4 |
| MinMaxScaler | 1,000,000 | 8 | normal | 5.42 | 37.47 | 1.55 | 36.41 | 27.89 | 7.69 | 18.92 / 52.36 | 6.91x / 0.77x | 0.29x / 0.21x | 62.2 / 61.2 / 123.8 |
| MinMaxScaler | 1,000,000 | 8 | lognormal, 10% null | 35.45 | 72.13 | 1.43 | 41.90 | 31.61 | 6.45 | 49.28 / 62.20 | 2.03x / 0.75x | 0.04x / 0.15x | 63.0 / 61.2 / 123.6 |
| MinMaxScaler | 1,000,000 | 64 | normal | 42.96 | 102.39 | 16.10 | 289.25 | 183.34 | 57.55 | 175.94 / 446.53 | 2.38x / 0.63x | 0.37x / 0.20x | 489.8 / 488.4 / 602.7 |
| MinMaxScaler | 1,000,000 | 64 | lognormal, 10% null | 282.11 | 167.18 | 16.27 | 336.35 | 209.20 | 55.85 | 425.41 / 527.49 | 0.59x / 0.62x | 0.06x / 0.17x | 454.0 / 445.1 / 551.5 |
| RobustScaler | 10,000 | 8 | normal | 0.73 | 2.13 | 0.23 | 0.28 | 0.23 | 0.17 | 1.07 / 0.72 | 2.91x / 0.81x | 0.32x / 0.63x | 1.7 / 1.1 / 4.0 |
| RobustScaler | 10,000 | 8 | lognormal, 10% null | 0.58 | 2.28 | 0.26 | 0.36 | 0.21 | 0.18 | 0.93 / 0.86 | 3.90x / 0.59x | 0.44x / 0.49x | 2.0 / 1.1 / 3.7 |
| RobustScaler | 10,000 | 64 | normal | 5.78 | 15.95 | 0.92 | 3.39 | 1.30 | 0.68 | 8.67 / 5.87 | 2.76x / 0.38x | 0.16x / 0.20x | 6.0 / 5.2 / 8.5 |
| RobustScaler | 10,000 | 64 | lognormal, 10% null | 4.34 | 16.22 | 0.92 | 3.74 | 1.34 | 0.67 | 7.19 / 6.71 | 3.74x / 0.36x | 0.21x / 0.18x | 6.3 / 5.9 / 7.9 |
| RobustScaler | 100,000 | 8 | normal | 6.95 | 15.60 | 0.57 | 3.38 | 2.15 | 0.22 | 8.65 / 5.32 | 2.25x / 0.64x | 0.08x / 0.07x | 7.2 / 7.9 / 19.3 |
| RobustScaler | 100,000 | 8 | lognormal, 10% null | 4.29 | 15.98 | 0.76 | 4.24 | 2.25 | 0.26 | 6.07 / 6.51 | 3.72x / 0.53x | 0.18x / 0.06x | 8.3 / 8.2 / 17.9 |
| RobustScaler | 100,000 | 64 | normal | 54.88 | 180.74 | 3.85 | 29.42 | 15.33 | 3.89 | 71.78 / 49.13 | 3.29x / 0.52x | 0.07x / 0.13x | 50.0 / 50.5 / 73.6 |
| RobustScaler | 100,000 | 64 | lognormal, 10% null | 40.88 | 189.16 | 5.70 | 35.92 | 18.38 | 4.37 | 58.31 / 56.96 | 4.63x / 0.51x | 0.14x / 0.12x | 51.0 / 50.8 / 74.0 |
| RobustScaler | 1,000,000 | 8 | normal | 89.99 | 201.73 | 4.09 | 34.81 | 28.44 | 6.50 | 103.60 / 50.56 | 2.24x / 0.82x | 0.05x / 0.19x | 62.2 / 62.1 / 141.0 |
| RobustScaler | 1,000,000 | 8 | lognormal, 10% null | 81.10 | 211.43 | 6.40 | 41.52 | 30.99 | 7.10 | 95.69 / 61.51 | 2.61x / 0.75x | 0.08x / 0.17x | 63.3 / 62.4 / 140.3 |
| RobustScaler | 1,000,000 | 64 | normal | 720.32 | 2138.44 | 37.76 | 278.02 | 187.03 | 56.84 | 866.74 / 434.81 | 2.97x / 0.67x | 0.05x / 0.20x | 489.8 / 489.4 / 652.0 |
| RobustScaler | 1,000,000 | 64 | lognormal, 10% null | 619.69 | 2176.50 | 43.11 | 335.27 | 209.77 | 57.25 | 749.49 / 523.24 | 3.51x / 0.63x | 0.07x / 0.17x | 454.2 / 446.4 / 599.6 |
| MaxAbsScaler | 10,000 | 8 | normal | 0.12 | 0.27 | 0.10 | 0.27 | 0.15 | 0.14 | 0.43 / 0.78 | 2.25x / 0.55x | 0.83x / 0.50x | 1.8 / 0.8 / 2.1 |
| MaxAbsScaler | 10,000 | 8 | lognormal, 10% null | 0.19 | 0.44 | 0.10 | 0.35 | 0.16 | 0.13 | 0.51 / 0.88 | 2.26x / 0.45x | 0.54x / 0.36x | 1.6 / 1.0 / 1.8 |
| MaxAbsScaler | 10,000 | 64 | normal | 0.89 | 1.10 | 0.23 | 3.01 | 1.05 | 0.40 | 3.58 / 5.93 | 1.24x / 0.35x | 0.26x / 0.13x | 6.0 / 5.0 / 6.1 |
| MaxAbsScaler | 10,000 | 64 | lognormal, 10% null | 1.41 | 1.38 | 0.23 | 4.10 | 1.14 | 0.45 | 4.03 / 6.83 | 0.98x / 0.28x | 0.16x / 0.11x | 6.1 / 5.6 / 6.0 |
| MaxAbsScaler | 100,000 | 8 | normal | 0.97 | 2.61 | 0.16 | 3.17 | 1.59 | 0.17 | 2.52 / 5.21 | 2.68x / 0.50x | 0.16x / 0.05x | 7.2 / 6.3 / 14.5 |
| MaxAbsScaler | 100,000 | 8 | lognormal, 10% null | 1.63 | 4.34 | 0.18 | 4.06 | 1.69 | 0.17 | 3.32 / 6.53 | 2.67x / 0.42x | 0.11x / 0.04x | 7.2 / 7.0 / 14.4 |
| MaxAbsScaler | 100,000 | 64 | normal | 7.71 | 12.92 | 1.23 | 29.36 | 12.26 | 2.84 | 23.66 / 49.07 | 1.68x / 0.42x | 0.16x / 0.10x | 49.9 / 48.9 / 55.6 |
| MaxAbsScaler | 100,000 | 64 | lognormal, 10% null | 12.92 | 17.97 | 1.34 | 36.52 | 15.26 | 2.95 | 29.64 / 57.60 | 1.39x / 0.42x | 0.10x / 0.08x | 50.8 / 48.9 / 53.4 |
| MaxAbsScaler | 1,000,000 | 8 | normal | 9.60 | 32.59 | 4.21 | 34.87 | 21.25 | 3.22 | 22.64 / 50.76 | 3.40x / 0.61x | 0.44x / 0.09x | 62.2 / 61.2 / 85.7 |
| MaxAbsScaler | 1,000,000 | 8 | lognormal, 10% null | 15.74 | 50.87 | 3.97 | 41.71 | 23.84 | 3.04 | 28.89 / 62.37 | 3.23x / 0.57x | 0.25x / 0.07x | 63.0 / 61.2 / 77.5 |
| MaxAbsScaler | 1,000,000 | 64 | normal | 75.41 | 158.70 | 34.69 | 279.90 | 152.85 | 28.81 | 211.38 / 433.18 | 2.10x / 0.55x | 0.46x / 0.10x | 489.8 / 488.4 / 502.1 |
| MaxAbsScaler | 1,000,000 | 64 | lognormal, 10% null | 125.63 | 201.57 | 35.61 | 338.55 | 175.68 | 28.80 | 263.12 / 542.73 | 1.60x / 0.52x | 0.28x / 0.09x | 454.1 / 445.1 / 470.5 |
| SimpleImputer(mean) | 10,000 | 8 | normal (no nulls: featrs transform is a no-op) | 0.22 | 0.52 | 0.08 | 0.04 | 0.31 | 0.16 | 0.55 / 0.38 | 2.30x / 8.90x | 0.37x / 4.68x | 1.3 / 42.5 / 0.7 |
| SimpleImputer(mean) | 10,000 | 8 | lognormal, 10% null | 0.33 | 0.67 | 0.11 | 0.34 | 0.38 | 0.15 | 0.95 / 0.88 | 2.02x / 1.14x | 0.32x / 0.46x | 1.7 / 42.4 / 1.7 |
| SimpleImputer(mean) | 10,000 | 64 | normal (no nulls: featrs transform is a no-op) | 1.72 | 1.73 | 0.14 | 0.22 | 2.36 | 0.44 | 4.50 / 2.83 | 1.01x / 10.54x | 0.08x / 1.98x | 1.2 / 47.8 / 0.5 |
| SimpleImputer(mean) | 10,000 | 64 | lognormal, 10% null | 2.56 | 3.42 | 0.16 | 3.76 | 3.31 | 0.48 | 5.33 / 6.21 | 1.33x / 0.88x | 0.06x / 0.13x | 6.0 / 51.6 / 6.1 |
| SimpleImputer(mean) | 100,000 | 8 | normal (no nulls: featrs transform is a no-op) | 2.90 | 4.13 | 0.10 | 0.04 | 2.79 | 0.13 | 4.62 / 1.61 | 1.42x / 76.27x | 0.03x / 3.57x | 2.4 / 48.9 / 0.6 |
| SimpleImputer(mean) | 100,000 | 8 | lognormal, 10% null | 3.84 | 6.53 | 0.12 | 4.06 | 4.52 | 0.21 | 5.73 / 5.76 | 1.70x / 1.11x | 0.03x / 0.05x | 7.2 / 53.6 / 7.0 |
| SimpleImputer(mean) | 100,000 | 64 | normal (no nulls: featrs transform is a no-op) | 23.04 | 19.50 | 0.74 | 0.21 | 26.82 | 0.44 | 40.24 / 16.62 | 0.85x / 126.74x | 0.03x / 2.09x | 2.4 / 102.2 / 0.5 |
| SimpleImputer(mean) | 100,000 | 64 | lognormal, 10% null | 30.19 | 36.11 | 0.81 | 33.91 | 42.08 | 2.98 | 47.33 / 53.72 | 1.20x / 1.24x | 0.03x / 0.09x | 50.2 / 145.0 / 52.5 |
| SimpleImputer(mean) | 1,000,000 | 8 | normal (no nulls: featrs transform is a no-op) | 36.46 | 48.78 | 0.84 | 0.04 | 35.72 | 0.16 | 50.56 / 13.67 | 1.34x / 892.89x | 0.02x / 3.94x | 9.7 / 118.3 / 0.5 |
| SimpleImputer(mean) | 1,000,000 | 8 | lognormal, 10% null | 44.66 | 69.86 | 1.02 | 40.16 | 53.90 | 3.47 | 58.57 / 56.20 | 1.56x / 1.34x | 0.02x / 0.09x | 63.1 / 171.3 / 63.0 |
| SimpleImputer(mean) | 1,000,000 | 64 | normal (no nulls: featrs transform is a no-op) | 290.77 | 218.81 | 9.31 | 0.21 | 329.34 | 0.54 | 434.46 / 133.94 | 0.75x / 1591.78x | 0.03x / 2.61x | 9.6 / 652.0 / 0.4 |
| SimpleImputer(mean) | 1,000,000 | 64 | lognormal, 10% null | 358.71 | 387.53 | 9.49 | 316.10 | 484.52 | 29.24 | 497.31 / 488.29 | 1.08x / 1.53x | 0.03x / 0.09x | 447.3 / 1035.8 / 457.6 |
| Normalizer(l2) | 10,000 | 8 | normal | 0.03 | 0.08 | 0.00 | 0.42 | 0.30 | 0.28 | 0.35 / 0.88 | 3.12x / 0.71x | 0.00x / 0.67x | 4.6 / 1.0 / 3.3 |
| Normalizer(l2) | 10,000 | 8 | lognormal | 0.03 | 0.08 | 0.00 | 0.45 | 0.31 | 0.35 | 0.46 / 0.90 | 3.18x / 0.68x | 0.00x / 0.77x | 4.5 / 0.9 / 3.1 |
| Normalizer(l2) | 10,000 | 64 | normal | 0.10 | 0.18 | 0.00 | 2.57 | 1.59 | 0.68 | 2.62 / 5.72 | 1.77x / 0.62x | 0.00x / 0.27x | 13.2 / 5.1 / 10.1 |
| Normalizer(l2) | 10,000 | 64 | lognormal | 0.10 | 0.18 | 0.00 | 2.36 | 1.61 | 0.68 | 2.71 / 6.07 | 1.76x / 0.68x | 0.00x / 0.29x | 13.2 / 5.1 / 12.1 |
| Normalizer(l2) | 100,000 | 8 | normal | 0.03 | 0.20 | 0.00 | 3.14 | 2.56 | 0.46 | 1.66 / 5.60 | 7.31x / 0.82x | 0.00x / 0.15x | 22.2 / 7.8 / 12.1 |
| Normalizer(l2) | 100,000 | 8 | lognormal | 0.03 | 0.20 | 0.00 | 3.22 | 2.63 | 0.51 | 1.61 / 5.43 | 7.37x / 0.81x | 0.00x / 0.16x | 21.7 / 7.8 / 13.6 |
| Normalizer(l2) | 100,000 | 64 | normal | 0.11 | 3.66 | 0.00 | 19.47 | 17.87 | 8.00 | 16.29 / 38.95 | 33.92x / 0.92x | 0.00x / 0.41x | 111.4 / 50.4 / 78.8 |
| Normalizer(l2) | 100,000 | 64 | lognormal | 0.10 | 3.26 | 0.00 | 19.48 | 17.16 | 8.56 | 16.21 / 39.10 | 32.39x / 0.88x | 0.00x / 0.44x | 108.4 / 50.5 / 79.1 |
| Normalizer(l2) | 1,000,000 | 8 | normal | 0.03 | 7.66 | 0.00 | 30.75 | 35.75 | 10.63 | 13.24 / 45.96 | 283.85x / 1.16x | 0.00x / 0.35x | 194.3 / 76.3 / 101.3 |
| Normalizer(l2) | 1,000,000 | 8 | lognormal | 0.03 | 7.79 | 0.00 | 31.68 | 35.73 | 11.20 | 13.65 / 49.39 | 251.39x / 1.13x | 0.00x / 0.35x | 195.1 / 76.3 / 93.6 |
| Normalizer(l2) | 1,000,000 | 64 | normal | 0.11 | 63.37 | 0.00 | 183.02 | 233.06 | 90.64 | 133.76 / 341.22 | 585.72x / 1.27x | 0.00x / 0.50x | 1113.8 / 503.6 / 741.6 |
| Normalizer(l2) | 1,000,000 | 64 | lognormal | 0.11 | 63.52 | 0.00 | 184.79 | 235.70 | 90.58 | 136.50 / 343.41 | 588.14x / 1.28x | 0.00x / 0.49x | 1089.0 / 503.7 / 742.2 |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | normal | 126.79 | 63.20 | - | 1.42 | 1.44 | - | 126.15 / 1.85 | 0.50x / 1.01x | - / - | 1.8 / 1.7 / - |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | lognormal, 10% null | 114.87 | 165.95 | - | 1.28 | 1.99 | - | 115.51 / 1.73 | 1.44x / 1.55x | - / - | 1.9 / 3.1 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | normal | 1260.75 | 295.55 | - | 14.57 | 12.07 | - | 1267.47 / 16.69 | 0.23x / 0.83x | - / - | 7.2 / 15.0 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | lognormal, 10% null | 1157.05 | 1750.32 | - | 12.94 | 16.18 | - | 1151.69 / 15.27 | 1.51x / 1.25x | - / - | 7.3 / 25.8 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | normal | 13461.80 | 4991.23 | - | 144.18 | 213.46 | - | 13544.88 / 161.06 | 0.37x / 1.48x | - / - | 63.1 / 132.7 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | lognormal, 10% null | 12381.38 | 18761.89 | - | 128.63 | 259.75 | - | 12418.42 / 157.75 | 1.52x / 2.02x | - / - | 63.0 / 250.3 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | normal | 1.23 | 5.23 | - | 3.74 | 6.66 | - | 1.54 / 4.18 | 4.25x / 1.78x | - / - | 2.0 / 1.5 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | lognormal, 10% null | 1.19 | 5.01 | - | 3.47 | 6.33 | - | 1.54 / 4.02 | 4.21x / 1.82x | - / - | 2.0 / 1.3 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | normal | 9.90 | 40.62 | - | 30.90 | 54.31 | - | 13.14 / 34.40 | 4.10x / 1.76x | - / - | 6.5 / 6.1 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | lognormal, 10% null | 9.62 | 39.74 | - | 29.25 | 51.48 | - | 12.47 / 32.44 | 4.13x / 1.76x | - / - | 6.8 / 6.7 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | normal | 14.06 | 33.37 | - | 37.52 | 66.40 | - | 16.21 / 40.30 | 2.37x / 1.77x | - / - | 7.3 / 10.6 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | lognormal, 10% null | 13.59 | 31.49 | - | 34.64 | 61.39 | - | 15.33 / 36.59 | 2.32x / 1.77x | - / - | 7.4 / 10.2 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | normal | 112.04 | 304.13 | - | 300.22 | 620.01 | - | 129.81 / 322.24 | 2.71x / 2.07x | - / - | 50.8 / 53.8 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | lognormal, 10% null | 107.82 | 288.63 | - | 276.18 | 584.79 | - | 126.57 / 297.50 | 2.68x / 2.12x | - / - | 51.7 / 53.5 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | normal | 176.57 | 331.42 | - | 375.22 | 729.67 | - | 190.64 / 393.14 | 1.88x / 1.94x | - / - | 63.1 / 95.9 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | lognormal, 10% null | 164.55 | 317.04 | - | 336.48 | 678.25 | - | 179.35 / 355.59 | 1.93x / 2.02x | - / - | 63.1 / 93.5 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | normal | 1424.52 | 3002.36 | - | 3017.91 | 6909.93 | - | 1555.64 / 3173.31 | 2.11x / 2.29x | - / - | 490.6 / 523.8 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | lognormal, 10% null | 1336.53 | 2860.22 | - | 2703.64 | 6425.43 | - | 1472.34 / 2889.93 | 2.14x / 2.38x | - / - | 454.7 / 477.7 / - |
| VarianceThreshold(0) | 10,000 | 8 | normal | 0.96 | 0.81 | 0.10 | 0.05 | 0.10 | 0.09 | 0.92 / 0.37 | 0.85x / 2.29x | 0.10x / 2.07x | 1.4 / 1.1 / 0.4 |
| VarianceThreshold(0) | 10,000 | 8 | lognormal | 0.59 | 0.79 | 0.10 | 0.04 | 0.10 | 0.07 | 0.92 / 0.39 | 1.34x / 2.66x | 0.17x / 1.89x | 1.4 / 1.1 / 0.6 |
| VarianceThreshold(0) | 10,000 | 64 | normal | 4.78 | 2.56 | 0.19 | 0.23 | 1.11 | 0.15 | 7.74 / 3.12 | 0.54x / 4.89x | 0.04x / 0.67x | 1.3 / 6.2 / 0.3 |
| VarianceThreshold(0) | 10,000 | 64 | lognormal | 4.87 | 2.67 | 0.18 | 0.38 | 1.02 | 0.15 | 7.64 / 2.89 | 0.55x / 2.69x | 0.04x / 0.41x | 1.3 / 6.4 / 0.3 |
| VarianceThreshold(0) | 100,000 | 8 | normal | 6.84 | 7.67 | 0.18 | 0.04 | 1.15 | 0.09 | 8.38 / 1.67 | 1.12x / 28.08x | 0.03x / 2.21x | 2.5 / 7.9 / 0.4 |
| VarianceThreshold(0) | 100,000 | 8 | lognormal | 6.76 | 7.79 | 0.19 | 0.04 | 1.19 | 0.07 | 8.36 / 1.67 | 1.15x / 29.90x | 0.03x / 1.80x | 2.4 / 7.8 / 0.5 |
| VarianceThreshold(0) | 100,000 | 64 | normal | 53.40 | 31.50 | 0.81 | 0.23 | 25.88 | 0.16 | 71.69 / 16.29 | 0.59x / 114.27x | 0.02x / 0.71x | 2.4 / 61.1 / 0.3 |
| VarianceThreshold(0) | 100,000 | 64 | lognormal | 53.34 | 31.35 | 0.78 | 0.23 | 27.56 | 0.15 | 69.72 / 16.63 | 0.59x / 120.23x | 0.01x / 0.67x | 2.4 / 61.1 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 8 | normal | 74.78 | 85.04 | 1.08 | 0.04 | 16.62 | 0.08 | 89.12 / 13.50 | 1.14x / 437.34x | 0.01x / 1.98x | 9.6 / 76.4 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 8 | lognormal | 75.98 | 87.92 | 1.01 | 0.04 | 17.01 | 0.10 | 89.27 / 13.38 | 1.16x / 425.37x | 0.01x / 2.59x | 9.6 / 76.4 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 64 | normal | 604.61 | 345.13 | 9.43 | 0.22 | 321.25 | 0.17 | 747.98 / 134.00 | 0.57x / 1448.39x | 0.02x / 0.77x | 9.8 / 610.5 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 64 | lognormal | 615.44 | 346.62 | 9.35 | 0.23 | 319.14 | 0.16 | 742.26 / 134.54 | 0.56x / 1397.27x | 0.02x / 0.70x | 9.7 / 610.4 / 0.3 |
| PolynomialFeatures(degree=2) | 10,000 | 8 | normal | 0.04 | 0.09 | - | 3.23 | 1.67 | - | 0.38 / 3.35 | 2.40x / 0.52x | - / - | 4.2 / 4.3 / - |
| PolynomialFeatures(degree=2) | 10,000 | 8 | lognormal | 0.04 | 0.09 | - | 2.92 | 1.63 | - | 0.35 / 3.29 | 2.30x / 0.56x | - / - | 4.2 / 4.6 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | normal | 0.04 | 0.22 | - | 32.04 | 24.40 | - | 1.91 / 35.52 | 5.45x / 0.76x | - / - | 29.7 / 40.7 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | lognormal | 0.04 | 0.21 | - | 31.71 | 23.96 | - | 1.60 / 36.61 | 5.11x / 0.76x | - / - | 29.5 / 40.8 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | normal | 0.04 | 7.71 | - | 311.12 | 336.47 | - | 13.30 / 337.23 | 185.36x / 1.08x | - / - | 283.8 / 404.6 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | lognormal | 0.04 | 7.69 | - | 313.24 | 338.02 | - | 13.14 / 339.28 | 190.36x / 1.08x | - / - | 283.9 / 404.6 / - |
| OneHotEncoder | 10,000 | 8 | category | 3.13 | 1.42 | 0.93 | 11.39 | 6.84 | 2.26 | - / - | 0.45x / 0.60x | 0.30x / 0.20x | 5.0 / 6.0 / 13.5 |
| OneHotEncoder | 100,000 | 8 | category | 30.92 | 13.21 | 5.35 | 99.79 | 68.11 | 7.01 | - / - | 0.43x / 0.68x | 0.17x / 0.07x | 42.4 / 62.0 / 57.3 |
| OneHotEncoder | 1,000,000 | 8 | category | 306.03 | 137.31 | 50.20 | 1059.22 | 746.41 | 78.80 | - / - | 0.45x / 0.70x | 0.16x / 0.07x | 407.9 / 599.1 / 421.9 |

#### Conversion overhead (featrs Python layer)

Best time in milliseconds for the input sizes above (one row per shape; the conversions do not depend on the workload).

| rows | features | Polars↔Rust round trip | NumPy→Polars | pandas→Polars | Polars→NumPy | Polars→pandas |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 8 | 0.030 | 0.285 | 1.255 | 0.012 | 0.235 |
| 10,000 | 64 | 0.201 | 2.519 | 4.996 | 0.033 | 0.737 |
| 100,000 | 8 | 0.031 | 1.500 | 1.302 | 0.057 | 0.663 |
| 100,000 | 64 | 0.203 | 15.899 | 6.739 | 2.076 | 3.107 |
| 1,000,000 | 8 | 0.032 | 13.206 | 3.176 | 2.098 | 4.781 |
| 1,000,000 | 64 | 0.205 | 133.687 | 23.224 | 18.469 | 30.088 |

