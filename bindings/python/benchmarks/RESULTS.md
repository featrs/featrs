# Python benchmark results

## featrs versus scikit-learn

With a Polars frame for featrs and a NumPy array for scikit-learn, featrs
was faster in **175 of 222 fits** and **173 of 222 transforms**. These counts
give each combination of workload, shape, distribution and thread count
equal weight. Small timing differences count as wins and can change on a rerun.

**Input format matters.** On the 216 numeric cases, featrs was faster in
175 fits and 170 transforms with Polars input. With NumPy arrays for both
libraries, those counts fell to 93 fits and 49 transforms. The NumPy path
includes conversion to Polars and, for transform, conversion back to NumPy.

Each cell below is the median of the per-case ratios of scikit-learn time
to featrs time, using the best time for each library. **Above 1x means
featrs was faster.** The two input headings refer to featrs. Scikit-learn
always received a NumPy array. The runner measures categorical data only
with Polars input for featrs.

| Workload | Cases | Polars fit | Polars transform | NumPy fit | NumPy transform |
|---|---:|---:|---:|---:|---:|
| `StandardScaler` | 24 | 2.70x | 1.62x | 1.51x | 0.50x |
| `MinMaxScaler` | 24 | 1.93x | 1.46x | 0.83x | 0.48x |
| `RobustScaler` | 24 | 3.19x | 1.55x | 2.34x | 0.48x |
| `MaxAbsScaler` | 24 | 1.34x | 1.17x | 0.58x | 0.39x |
| `SimpleImputer(mean)` | 24 | 1.08x | 0.98x | 0.75x | 0.58x |
| `Normalizer(l2)` | 24 | 19.60x | 1.14x | 0.20x | 0.53x |
| `PowerTransformer(yeo-johnson)` | 12 | 0.70x | 1.46x | 0.69x | 1.05x |
| `QuantileTransformer(uniform)` | 24 | 2.56x | 2.04x | 2.24x | 1.84x |
| `VarianceThreshold(0)` | 24 | 0.82x | 69.85x | 0.63x | 0.96x |
| `PolynomialFeatures(degree=2)` | 12 | 5.88x | 0.71x | 0.25x | 0.63x |
| `OneHotEncoder` | 6 | 0.45x | 1.00x | - | - |

- **Scaling.** With one thread on 1M rows × 64 columns of normal data,
  `StandardScaler.transform` took 107 ms with Polars input and 282 ms with
  NumPy input, against 187 ms in scikit-learn. Converting just the input
  array to Polars took 136 ms. The Polars to Rust round trip took 0.19 ms.
- **QuantileTransformer** had a median transform speedup of 1.84x even
  with NumPy input. Both libraries fitted on every row with subsampling
  disabled in scikit-learn.
- **Threads.** On the same 1M × 64 normal data, `Normalizer.transform` on
  Polars input went from 220 ms with one thread to 57 ms with 16 threads.
  Scikit-learn took 236 ms at both settings. By comparison, the featrs
  `StandardScaler.transform` times were 107 ms and 109 ms.
- **Memory.** On that shape with one thread, `VarianceThreshold` used
  9.6 MiB of additional peak memory in featrs and 610.5 MiB in scikit-learn.
  The Polars frame lets featrs select columns without copying. Returning
  NumPy arrays largely removes that transform speed advantage.

`Normalizer` and `PolynomialFeatures` learn little during fit, so their fit
ratios can be large even when the absolute time saved is small. The detailed
tables also include hand-written Polars expressions for eight workloads.

## How it was measured

Measured on 27 December 2026 at [`f5e7329`](https://github.com/featrs/featrs/commit/f5e732934ee9c5c62d4df46f198164be41b2bc78)
with the featrs 0.7.1 Python bindings built in release mode using Rust 1.98.0.
The machine had an AMD Ryzen 7 7700X (8 cores, 16 logical CPUs), 63 GiB of
usable RAM and Windows 11 Pro build 26200 with the Ultimate Performance
power plan. The runs used CPython 3.13.15, Polars 2.2.0, NumPy 2.5.5,
scikit-learn 1.10.0, SciPy 1.18.1, pandas 3.1.2 and PyArrow 27.0.0.

- **Correctness.** All 19 output comparisons in `check.py` passed on
  2,000-row samples. The check compares polynomial columns independent of
  order and allows for optimizer and interpolation differences in the
  power and quantile transforms.
- **Threads.** Each worker started in a fresh process with
  `POLARS_MAX_THREADS`, `RAYON_NUM_THREADS`, `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set before imports.
  The one-thread run finished before the 16-thread run started.
- **Timing.** After warm-up, the runner timed fit and transform separately,
  using an already fitted estimator for transform. Each timing loop ran
  three to five times with a 1.5-second budget checked after each run
  starting with the third. Conversion loops ran three to 20 times with a
  one-second budget. The [one-thread](results-1t.json) and
  [16-thread](results-all.json) files include best times, medians and
  repeat counts. Times in the JSON files are in seconds.
- **Inputs.** The runner generated 10k, 100k and 1M rows with 8 and 64
  features. PowerTransformer, PolynomialFeatures and OneHotEncoder ran
  with 8 features only. Numeric data was normal or lognormal, with 10%
  missing on lognormal data where supported (null in Polars, NaN in NumPy).
  OneHotEncoder used 20 categories per column with Zipf-like frequencies
  and dense output.
- **Memory.** Each implementation ran one fit and transform in a separate
  process. The measurement is the increase in peak working set after input
  construction. No worker hit the 8 GiB limit.

### Reproduce

From `bindings/python`, use the [development environment](../../../CONTRIBUTING.md#python-bindings)
with its virtual environment activated. The final command prints the detailed
tables. The summary above uses the unrounded timings from both JSON files.

```bash
maturin develop --release --locked
python benchmarks/check.py
python benchmarks/run.py --threads 1 --budget 1.5 --repeats 5 --out benchmarks/results-1t.json
python benchmarks/run.py --threads 0 --budget 1.5 --repeats 5 --out benchmarks/results-all.json
python benchmarks/report.py benchmarks/results-1t.json benchmarks/results-all.json
```

## Tables

### 1 thread per library

featrs 0.7.1, polars 2.2.0, numpy 2.5.5, scikit-learn 1.10.0, CPython 3.13.15. AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD (16 logical CPUs), Windows-11-10.0.26200-SP0.

Times are the best of several runs, in milliseconds. featrs and Polars take a Polars frame. Scikit-learn takes the same data as a NumPy array. *featrs (NumPy)* includes input conversion for both phases and output conversion for transform. Speed-up columns are *other / featrs* on Polars input (above 1 means featrs is faster). Peak memory is the growth of peak RSS (peak working set on Windows) during one fit + transform, in MiB.

| workload | rows | features | data | featrs fit | sklearn fit | polars fit | featrs transform | sklearn transform | polars transform | featrs (NumPy) fit / transform | vs sklearn (fit / transform) | vs polars (fit / transform) | peak MiB featrs / sklearn / polars |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| StandardScaler | 10,000 | 8 | normal | 0.36 | 0.63 | 0.09 | 0.13 | 0.19 | 0.14 | 0.63 / 0.46 | 1.74x / 1.45x | 0.26x / 1.09x | 1.6 / 0.8 / 1.3 |
| StandardScaler | 10,000 | 8 | lognormal, 10% null | 0.32 | 1.11 | 0.16 | 0.13 | 0.21 | 0.14 | 0.61 / 0.65 | 3.52x / 1.59x | 0.49x / 1.06x | 1.8 / 1.4 / 1.2 |
| StandardScaler | 10,000 | 64 | normal | 2.76 | 2.49 | 0.54 | 1.62 | 1.30 | 0.80 | 5.44 / 4.52 | 0.90x / 0.80x | 0.19x / 0.49x | 5.9 / 5.6 / 6.3 |
| StandardScaler | 10,000 | 64 | lognormal, 10% null | 2.39 | 8.11 | 0.96 | 1.60 | 1.34 | 0.79 | 5.16 / 6.00 | 3.39x / 0.84x | 0.40x / 0.49x | 6.1 / 11.0 / 6.2 |
| StandardScaler | 100,000 | 8 | normal | 3.27 | 5.95 | 0.50 | 1.36 | 2.13 | 0.32 | 4.88 / 3.25 | 1.82x / 1.56x | 0.15x / 0.23x | 7.1 / 7.0 / 7.9 |
| StandardScaler | 100,000 | 8 | lognormal, 10% null | 2.78 | 12.86 | 1.05 | 1.33 | 2.20 | 0.33 | 4.46 / 5.11 | 4.63x / 1.66x | 0.38x / 0.25x | 7.3 / 13.8 / 7.8 |
| StandardScaler | 100,000 | 64 | normal | 26.20 | 29.70 | 4.11 | 12.68 | 15.36 | 4.51 | 42.34 / 32.94 | 1.13x / 1.21x | 0.16x / 0.36x | 49.9 / 55.0 / 53.5 |
| StandardScaler | 100,000 | 64 | lognormal, 10% null | 22.64 | 92.76 | 8.52 | 12.88 | 18.27 | 4.65 | 39.77 / 45.93 | 4.10x / 1.42x | 0.38x / 0.36x | 48.8 / 108.5 / 51.9 |
| StandardScaler | 1,000,000 | 8 | normal | 33.38 | 68.90 | 5.00 | 13.37 | 27.98 | 4.68 | 47.34 / 30.25 | 2.06x / 2.09x | 0.15x / 0.35x | 62.1 / 68.8 / 69.8 |
| StandardScaler | 1,000,000 | 8 | lognormal, 10% null | 33.75 | 143.59 | 10.27 | 13.30 | 30.83 | 4.91 | 48.17 / 46.58 | 4.25x / 2.32x | 0.30x / 0.37x | 59.0 / 134.0 / 66.2 |
| StandardScaler | 1,000,000 | 64 | normal | 261.92 | 327.64 | 41.19 | 107.36 | 187.25 | 39.24 | 417.45 / 281.85 | 1.25x / 1.74x | 0.16x / 0.37x | 489.5 / 549.4 / 500.8 |
| StandardScaler | 1,000,000 | 64 | lognormal, 10% null | 272.08 | 952.37 | 82.50 | 108.31 | 206.76 | 39.47 | 416.36 / 406.58 | 3.50x / 1.91x | 0.30x / 0.36x | 441.4 / 1050.1 / 452.1 |
| MinMaxScaler | 10,000 | 8 | normal | 0.07 | 0.41 | 0.06 | 0.13 | 0.18 | 0.14 | 0.34 / 0.45 | 5.71x / 1.35x | 0.86x / 1.04x | 1.6 / 0.7 / 1.3 |
| MinMaxScaler | 10,000 | 8 | lognormal, 10% null | 0.35 | 0.73 | 0.07 | 0.13 | 0.18 | 0.13 | 0.63 / 0.62 | 2.08x / 1.35x | 0.21x / 0.99x | 1.6 / 0.7 / 1.2 |
| MinMaxScaler | 10,000 | 64 | normal | 0.53 | 0.60 | 0.26 | 1.64 | 1.28 | 0.83 | 3.17 / 4.66 | 1.12x / 0.78x | 0.49x / 0.51x | 5.9 / 5.0 / 6.3 |
| MinMaxScaler | 10,000 | 64 | lognormal, 10% null | 2.91 | 1.08 | 0.35 | 1.55 | 1.30 | 0.79 | 5.75 / 6.07 | 0.37x / 0.84x | 0.12x / 0.51x | 6.0 / 5.6 / 6.2 |
| MinMaxScaler | 100,000 | 8 | normal | 0.54 | 3.29 | 0.17 | 1.32 | 2.05 | 0.33 | 2.10 / 3.28 | 6.13x / 1.55x | 0.31x / 0.25x | 7.1 / 6.2 / 7.9 |
| MinMaxScaler | 100,000 | 8 | lognormal, 10% null | 3.48 | 6.38 | 0.30 | 1.36 | 2.13 | 0.36 | 5.13 / 4.99 | 1.83x / 1.57x | 0.08x / 0.26x | 7.1 / 6.9 / 7.8 |
| MinMaxScaler | 100,000 | 64 | normal | 4.29 | 7.25 | 1.78 | 13.33 | 15.12 | 4.44 | 20.27 / 33.49 | 1.69x / 1.13x | 0.42x / 0.33x | 49.9 / 48.9 / 53.8 |
| MinMaxScaler | 100,000 | 64 | lognormal, 10% null | 27.86 | 13.35 | 2.49 | 12.76 | 16.85 | 4.37 | 45.80 / 46.14 | 0.48x / 1.32x | 0.09x / 0.34x | 48.4 / 47.4 / 51.9 |
| MinMaxScaler | 1,000,000 | 8 | normal | 5.38 | 38.19 | 2.03 | 13.71 | 28.35 | 5.04 | 18.93 / 29.93 | 7.10x / 2.07x | 0.38x / 0.37x | 62.1 / 61.2 / 69.8 |
| MinMaxScaler | 1,000,000 | 8 | lognormal, 10% null | 34.82 | 70.52 | 2.84 | 13.40 | 30.88 | 4.40 | 49.87 / 46.58 | 2.03x / 2.30x | 0.08x / 0.33x | 58.5 / 57.6 / 66.2 |
| MinMaxScaler | 1,000,000 | 64 | normal | 41.51 | 104.47 | 18.61 | 107.30 | 186.87 | 40.33 | 178.13 / 277.27 | 2.52x / 1.74x | 0.45x / 0.38x | 489.6 / 488.4 / 500.8 |
| MinMaxScaler | 1,000,000 | 64 | lognormal, 10% null | 285.35 | 169.16 | 21.64 | 112.06 | 209.60 | 41.22 | 422.95 / 410.41 | 0.59x / 1.87x | 0.08x / 0.37x | 441.0 / 439.7 / 452.0 |
| RobustScaler | 10,000 | 8 | normal | 0.69 | 2.04 | 0.42 | 0.13 | 0.17 | 0.13 | 0.96 / 0.46 | 2.98x / 1.37x | 0.61x / 1.04x | 1.6 / 0.8 / 1.5 |
| RobustScaler | 10,000 | 8 | lognormal, 10% null | 0.57 | 2.12 | 0.39 | 0.13 | 0.20 | 0.13 | 0.87 / 0.62 | 3.72x / 1.57x | 0.68x / 1.04x | 1.8 / 0.8 / 1.4 |
| RobustScaler | 10,000 | 64 | normal | 5.61 | 15.84 | 3.04 | 1.94 | 1.36 | 0.87 | 8.32 / 4.70 | 2.83x / 0.70x | 0.54x / 0.45x | 6.0 / 5.2 / 6.8 |
| RobustScaler | 10,000 | 64 | lognormal, 10% null | 4.48 | 16.43 | 2.72 | 1.84 | 1.32 | 0.83 | 7.07 / 7.10 | 3.67x / 0.72x | 0.61x / 0.45x | 6.2 / 5.8 / 6.6 |
| RobustScaler | 100,000 | 8 | normal | 6.74 | 15.87 | 2.93 | 1.44 | 2.21 | 0.38 | 8.40 / 3.38 | 2.36x / 1.53x | 0.43x / 0.26x | 7.1 / 7.9 / 8.3 |
| RobustScaler | 100,000 | 8 | lognormal, 10% null | 4.22 | 15.71 | 2.49 | 1.33 | 2.22 | 0.34 | 5.83 / 5.10 | 3.72x / 1.67x | 0.59x / 0.25x | 8.3 / 8.2 / 8.0 |
| RobustScaler | 100,000 | 64 | normal | 53.37 | 176.96 | 23.95 | 12.43 | 15.03 | 4.28 | 70.40 / 33.21 | 3.32x / 1.21x | 0.45x / 0.34x | 50.0 / 50.6 / 54.7 |
| RobustScaler | 100,000 | 64 | lognormal, 10% null | 40.43 | 181.67 | 21.67 | 12.36 | 17.26 | 4.43 | 58.23 / 45.74 | 4.49x / 1.40x | 0.54x / 0.36x | 50.0 / 49.2 / 53.0 |
| RobustScaler | 1,000,000 | 8 | normal | 86.30 | 198.32 | 31.68 | 13.23 | 28.60 | 4.65 | 102.10 / 30.22 | 2.30x / 2.16x | 0.37x / 0.35x | 62.1 / 62.1 / 70.0 |
| RobustScaler | 1,000,000 | 8 | lognormal, 10% null | 80.08 | 210.74 | 26.97 | 13.56 | 31.84 | 4.79 | 96.97 / 47.61 | 2.63x / 2.35x | 0.34x / 0.35x | 59.1 / 57.7 / 73.1 |
| RobustScaler | 1,000,000 | 64 | normal | 707.97 | 2139.03 | 252.78 | 108.19 | 187.41 | 40.18 | 846.47 / 278.02 | 3.02x / 1.73x | 0.36x / 0.37x | 489.6 / 489.3 / 501.4 |
| RobustScaler | 1,000,000 | 64 | lognormal, 10% null | 604.80 | 2223.37 | 208.05 | 108.20 | 210.34 | 40.08 | 789.15 / 418.91 | 3.68x / 1.94x | 0.34x / 0.37x | 441.4 / 439.9 / 459.4 |
| MaxAbsScaler | 10,000 | 8 | normal | 0.18 | 0.26 | 0.07 | 0.13 | 0.13 | 0.09 | 0.44 / 0.47 | 1.42x / 1.04x | 0.38x / 0.73x | 1.6 / 0.7 / 1.3 |
| MaxAbsScaler | 10,000 | 8 | lognormal, 10% null | 0.25 | 0.43 | 0.07 | 0.13 | 0.16 | 0.10 | 0.53 / 0.63 | 1.72x / 1.26x | 0.27x / 0.75x | 1.6 / 0.7 / 1.2 |
| MaxAbsScaler | 10,000 | 64 | normal | 1.41 | 1.10 | 0.32 | 1.67 | 1.05 | 0.45 | 3.98 / 4.49 | 0.78x / 0.62x | 0.23x / 0.27x | 5.9 / 5.0 / 5.9 |
| MaxAbsScaler | 10,000 | 64 | lognormal, 10% null | 2.03 | 1.35 | 0.36 | 1.64 | 1.10 | 0.45 | 4.77 / 6.18 | 0.67x / 0.67x | 0.18x / 0.27x | 5.9 / 5.5 / 5.9 |
| MaxAbsScaler | 100,000 | 8 | normal | 1.63 | 2.61 | 0.23 | 1.43 | 1.55 | 0.20 | 3.19 / 3.45 | 1.60x / 1.08x | 0.14x / 0.14x | 7.1 / 6.2 / 7.1 |
| MaxAbsScaler | 100,000 | 8 | lognormal, 10% null | 2.41 | 4.21 | 0.27 | 1.35 | 1.63 | 0.19 | 4.00 / 5.12 | 1.75x / 1.22x | 0.11x / 0.14x | 7.1 / 6.9 / 7.0 |
| MaxAbsScaler | 100,000 | 64 | normal | 13.55 | 12.70 | 2.09 | 12.92 | 12.12 | 3.31 | 30.42 / 33.75 | 0.94x / 0.94x | 0.15x / 0.26x | 49.9 / 48.9 / 52.6 |
| MaxAbsScaler | 100,000 | 64 | lognormal, 10% null | 19.36 | 16.88 | 2.50 | 12.80 | 14.18 | 4.65 | 36.05 / 46.25 | 0.87x / 1.11x | 0.13x / 0.36x | 48.4 / 47.4 / 51.1 |
| MaxAbsScaler | 1,000,000 | 8 | normal | 16.33 | 32.36 | 2.18 | 13.85 | 21.24 | 3.66 | 30.63 / 30.47 | 1.98x / 1.53x | 0.13x / 0.26x | 62.0 / 61.1 / 62.1 |
| MaxAbsScaler | 1,000,000 | 8 | lognormal, 10% null | 24.05 | 50.13 | 2.80 | 13.46 | 23.78 | 3.65 | 38.57 / 46.72 | 2.08x / 1.77x | 0.12x / 0.27x | 58.5 / 57.7 / 58.3 |
| MaxAbsScaler | 1,000,000 | 64 | normal | 129.90 | 160.27 | 18.59 | 107.10 | 155.87 | 32.94 | 283.23 / 287.82 | 1.23x / 1.46x | 0.14x / 0.31x | 489.6 / 488.4 / 493.0 |
| MaxAbsScaler | 1,000,000 | 64 | lognormal, 10% null | 190.98 | 203.30 | 23.62 | 110.09 | 181.71 | 33.64 | 371.70 / 414.41 | 1.06x / 1.65x | 0.12x / 0.31x | 440.8 / 439.7 / 444.2 |
| SimpleImputer(mean) | 10,000 | 8 | normal | 0.30 | 0.51 | 0.04 | 0.31 | 0.28 | 0.08 | 0.59 / 0.66 | 1.71x / 0.92x | 0.14x / 0.27x | 1.6 / 41.3 / 0.3 |
| SimpleImputer(mean) | 10,000 | 8 | lognormal, 10% null | 0.34 | 0.66 | 0.05 | 0.36 | 0.38 | 0.10 | 0.65 / 0.71 | 1.93x / 1.06x | 0.14x / 0.29x | 1.7 / 41.9 / 1.1 |
| SimpleImputer(mean) | 10,000 | 64 | normal | 2.41 | 1.70 | 0.15 | 3.47 | 2.36 | 0.40 | 5.06 / 6.26 | 0.70x / 0.68x | 0.06x / 0.11x | 6.0 / 47.2 / 0.5 |
| SimpleImputer(mean) | 10,000 | 64 | lognormal, 10% null | 2.75 | 3.33 | 0.23 | 3.86 | 3.33 | 0.57 | 5.50 / 6.55 | 1.21x / 0.86x | 0.08x / 0.15x | 6.0 / 51.3 / 5.9 |
| SimpleImputer(mean) | 100,000 | 8 | normal | 3.72 | 4.14 | 0.10 | 3.58 | 2.73 | 0.09 | 5.53 / 5.50 | 1.11x / 0.76x | 0.03x / 0.02x | 7.4 / 48.5 / 0.3 |
| SimpleImputer(mean) | 100,000 | 8 | lognormal, 10% null | 4.14 | 6.15 | 0.18 | 4.02 | 4.08 | 0.24 | 5.73 / 6.48 | 1.48x / 1.02x | 0.04x / 0.06x | 7.4 / 53.2 / 7.0 |
| SimpleImputer(mean) | 100,000 | 64 | normal | 30.23 | 19.44 | 0.84 | 30.79 | 27.04 | 0.40 | 46.36 / 51.62 | 0.64x / 0.88x | 0.03x / 0.01x | 50.4 / 102.0 / 0.5 |
| SimpleImputer(mean) | 100,000 | 64 | lognormal, 10% null | 32.40 | 36.58 | 1.43 | 34.57 | 41.55 | 4.08 | 51.51 / 55.65 | 1.13x / 1.20x | 0.04x / 0.12x | 49.5 / 142.7 / 51.9 |
| SimpleImputer(mean) | 1,000,000 | 8 | normal | 44.79 | 47.68 | 1.12 | 37.42 | 35.30 | 0.08 | 61.51 / 55.24 | 1.06x / 0.94x | 0.02x / 0.00x | 63.2 / 116.6 / 0.4 |
| SimpleImputer(mean) | 1,000,000 | 8 | lognormal, 10% null | 47.76 | 69.03 | 1.70 | 41.06 | 52.95 | 4.66 | 63.25 / 58.64 | 1.45x / 1.29x | 0.04x / 0.11x | 59.5 / 166.7 / 59.4 |
| SimpleImputer(mean) | 1,000,000 | 64 | normal | 356.04 | 222.56 | 9.44 | 302.13 | 346.47 | 0.39 | 509.20 / 471.55 | 0.63x / 1.15x | 0.03x / 0.00x | 490.5 / 650.8 / 0.5 |
| SimpleImputer(mean) | 1,000,000 | 64 | lognormal, 10% null | 387.20 | 410.41 | 13.37 | 335.13 | 497.25 | 40.41 | 540.18 / 510.78 | 1.06x / 1.48x | 0.03x / 0.12x | 441.9 / 1030.0 / 452.2 |
| Normalizer(l2) | 10,000 | 8 | normal | 0.03 | 0.08 | 0.00 | 0.31 | 0.27 | 0.20 | 0.30 / 0.65 | 3.03x / 0.87x | 0.00x / 0.65x | 1.9 / 0.8 / 2.0 |
| Normalizer(l2) | 10,000 | 8 | lognormal | 0.02 | 0.08 | 0.00 | 0.31 | 0.27 | 0.20 | 0.30 / 0.65 | 3.29x / 0.85x | 0.00x / 0.65x | 1.9 / 0.8 / 2.0 |
| Normalizer(l2) | 10,000 | 64 | normal | 0.10 | 0.17 | 0.00 | 2.96 | 1.56 | 0.90 | 2.85 / 6.18 | 1.71x / 0.53x | 0.00x / 0.30x | 6.2 / 5.1 / 6.7 |
| Normalizer(l2) | 10,000 | 64 | lognormal | 0.09 | 0.18 | 0.00 | 2.84 | 1.55 | 0.89 | 2.69 / 5.68 | 1.87x / 0.55x | 0.00x / 0.31x | 6.2 / 5.1 / 6.7 |
| Normalizer(l2) | 100,000 | 8 | normal | 0.02 | 0.19 | 0.00 | 3.17 | 2.45 | 0.62 | 1.58 / 5.30 | 7.85x / 0.77x | 0.00x / 0.20x | 8.5 / 7.7 / 9.0 |
| Normalizer(l2) | 100,000 | 8 | lognormal | 0.03 | 0.19 | 0.00 | 3.13 | 2.48 | 0.62 | 1.59 / 5.38 | 7.61x / 0.79x | 0.00x / 0.20x | 8.5 / 7.7 / 9.0 |
| Normalizer(l2) | 100,000 | 64 | normal | 0.10 | 3.28 | 0.00 | 24.34 | 16.94 | 7.91 | 16.27 / 44.29 | 33.89x / 0.70x | 0.00x / 0.32x | 51.3 / 50.4 / 72.2 |
| Normalizer(l2) | 100,000 | 64 | lognormal | 0.09 | 3.23 | 0.00 | 24.58 | 17.08 | 7.79 | 16.17 / 44.67 | 34.09x / 0.69x | 0.00x / 0.32x | 51.3 / 50.4 / 72.2 |
| Normalizer(l2) | 1,000,000 | 8 | normal | 0.03 | 7.58 | 0.00 | 32.57 | 35.17 | 11.39 | 13.36 / 48.94 | 272.50x / 1.08x | 0.00x / 0.35x | 77.2 / 76.4 / 100.8 |
| Normalizer(l2) | 1,000,000 | 8 | lognormal | 0.03 | 6.90 | 0.00 | 32.41 | 34.92 | 12.11 | 14.19 / 50.69 | 262.20x / 1.08x | 0.00x / 0.37x | 77.1 / 76.4 / 100.8 |
| Normalizer(l2) | 1,000,000 | 64 | normal | 0.10 | 63.75 | 0.00 | 219.78 | 236.05 | 78.89 | 140.55 / 395.50 | 637.46x / 1.07x | 0.00x / 0.36x | 504.7 / 503.6 / 524.0 |
| Normalizer(l2) | 1,000,000 | 64 | lognormal | 0.10 | 63.68 | 0.00 | 219.01 | 234.96 | 78.98 | 135.61 / 394.65 | 636.19x / 1.07x | 0.00x / 0.36x | 504.7 / 503.6 / 524.0 |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | normal | 152.86 | 60.50 | - | 1.00 | 1.41 | - | 153.90 / 1.46 | 0.40x / 1.41x | - / - | 1.6 / 1.7 / - |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | lognormal, 10% null | 155.94 | 162.86 | - | 1.28 | 1.88 | - | 159.81 / 1.83 | 1.04x / 1.47x | - / - | 1.6 / 2.8 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | normal | 1548.55 | 354.96 | - | 10.44 | 15.19 | - | 1575.83 / 13.04 | 0.23x / 1.45x | - / - | 7.1 / 13.9 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | lognormal, 10% null | 1705.20 | 1768.45 | - | 13.20 | 16.39 | - | 1707.90 / 16.93 | 1.04x / 1.24x | - / - | 7.6 / 25.8 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | normal | 16627.64 | 5013.30 | - | 105.66 | 211.57 | - | 16574.05 / 122.57 | 0.30x / 2.00x | - / - | 63.0 / 130.9 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | lognormal, 10% null | 18020.98 | 18831.33 | - | 135.14 | 261.61 | - | 17914.51 / 171.99 | 1.04x / 1.94x | - / - | 59.5 / 246.8 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | normal | 1.19 | 5.07 | - | 3.47 | 6.52 | - | 1.48 / 3.80 | 4.25x / 1.88x | - / - | 1.7 / 1.3 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | lognormal, 10% null | 1.16 | 4.89 | - | 3.20 | 6.31 | - | 1.49 / 3.76 | 4.20x / 1.97x | - / - | 1.7 / 1.2 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | normal | 9.58 | 38.76 | - | 28.36 | 53.51 | - | 12.25 / 31.23 | 4.05x / 1.89x | - / - | 6.7 / 6.1 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | lognormal, 10% null | 9.30 | 37.31 | - | 26.16 | 49.73 | - | 12.16 / 30.76 | 4.01x / 1.90x | - / - | 6.6 / 6.5 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | normal | 13.75 | 32.54 | - | 34.39 | 65.34 | - | 15.50 / 36.68 | 2.37x / 1.90x | - / - | 7.6 / 10.3 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | lognormal, 10% null | 13.03 | 30.59 | - | 31.52 | 60.44 | - | 14.79 / 35.52 | 2.35x / 1.92x | - / - | 7.6 / 10.2 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | normal | 109.37 | 301.65 | - | 277.47 | 617.58 | - | 130.50 / 307.24 | 2.76x / 2.23x | - / - | 51.5 / 54.2 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | lognormal, 10% null | 104.65 | 287.05 | - | 255.11 | 582.93 | - | 123.85 / 292.31 | 2.74x / 2.28x | - / - | 49.5 / 52.8 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | normal | 170.72 | 334.42 | - | 344.96 | 733.27 | - | 189.05 / 373.91 | 1.96x / 2.13x | - / - | 63.0 / 95.9 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | lognormal, 10% null | 161.85 | 316.99 | - | 316.54 | 673.42 | - | 179.82 / 354.96 | 1.96x / 2.13x | - / - | 59.6 / 89.2 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | normal | 1412.37 | 3008.46 | - | 2822.07 | 6911.79 | - | 1552.12 / 2988.57 | 2.13x / 2.45x | - / - | 490.7 / 523.5 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | lognormal, 10% null | 1326.09 | 2880.90 | - | 2576.68 | 6416.04 | - | 1463.98 / 2883.02 | 2.17x / 2.49x | - / - | 442.6 / 471.8 / - |
| VarianceThreshold(0) | 10,000 | 8 | normal | 0.63 | 0.81 | 0.08 | 0.04 | 0.11 | 0.03 | 0.90 / 0.34 | 1.28x / 3.02x | 0.13x / 0.94x | 1.2 / 0.9 / 0.2 |
| VarianceThreshold(0) | 10,000 | 8 | lognormal | 0.62 | 0.80 | 0.08 | 0.03 | 0.10 | 0.04 | 0.91 / 0.33 | 1.29x / 2.99x | 0.12x / 1.05x | 1.2 / 0.9 / 0.2 |
| VarianceThreshold(0) | 10,000 | 64 | normal | 4.98 | 2.50 | 0.41 | 0.22 | 0.98 | 0.11 | 7.75 / 2.91 | 0.50x / 4.42x | 0.08x / 0.51x | 1.4 / 6.2 / 0.3 |
| VarianceThreshold(0) | 10,000 | 64 | lognormal | 5.02 | 2.51 | 0.43 | 0.22 | 0.99 | 0.11 | 7.63 / 2.90 | 0.50x / 4.54x | 0.09x / 0.51x | 1.3 / 6.2 / 0.3 |
| VarianceThreshold(0) | 100,000 | 8 | normal | 6.97 | 7.53 | 0.44 | 0.04 | 1.16 | 0.04 | 8.72 / 1.59 | 1.08x / 29.34x | 0.06x / 0.90x | 2.3 / 7.8 / 0.2 |
| VarianceThreshold(0) | 100,000 | 8 | lognormal | 7.02 | 7.59 | 0.44 | 0.04 | 1.15 | 0.03 | 8.75 / 1.61 | 1.08x / 29.08x | 0.06x / 0.87x | 2.4 / 7.8 / 0.2 |
| VarianceThreshold(0) | 100,000 | 64 | normal | 56.78 | 31.74 | 3.26 | 0.22 | 27.37 | 0.11 | 74.14 / 16.75 | 0.56x / 126.07x | 0.06x / 0.52x | 2.4 / 61.1 / 0.3 |
| VarianceThreshold(0) | 100,000 | 64 | lognormal | 57.36 | 32.77 | 3.48 | 0.23 | 28.86 | 0.12 | 75.14 / 16.82 | 0.57x / 127.61x | 0.06x / 0.52x | 2.4 / 61.1 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 8 | normal | 77.84 | 86.42 | 3.96 | 0.04 | 16.55 | 0.04 | 93.68 / 13.96 | 1.11x / 421.02x | 0.05x / 0.92x | 9.6 / 76.4 / 0.2 |
| VarianceThreshold(0) | 1,000,000 | 8 | lognormal | 77.44 | 85.44 | 4.18 | 0.04 | 17.14 | 0.04 | 93.73 / 14.05 | 1.10x / 432.79x | 0.05x / 0.96x | 9.6 / 76.4 / 0.2 |
| VarianceThreshold(0) | 1,000,000 | 64 | normal | 620.72 | 350.71 | 32.41 | 0.22 | 322.79 | 0.12 | 799.82 / 137.90 | 0.57x / 1457.96x | 0.05x / 0.52x | 9.6 / 610.5 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 64 | lognormal | 629.96 | 348.32 | 32.54 | 0.23 | 323.37 | 0.12 | 785.79 / 135.61 | 0.55x / 1430.22x | 0.05x / 0.52x | 9.7 / 610.6 / 0.3 |
| PolynomialFeatures(degree=2) | 10,000 | 8 | normal | 0.04 | 0.09 | - | 3.32 | 1.64 | - | 0.35 / 4.03 | 2.53x / 0.49x | - / - | 4.1 / 4.4 / - |
| PolynomialFeatures(degree=2) | 10,000 | 8 | lognormal | 0.03 | 0.09 | - | 3.32 | 1.61 | - | 0.33 / 3.96 | 2.70x / 0.48x | - / - | 4.0 / 4.3 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | normal | 0.04 | 0.22 | - | 33.25 | 23.29 | - | 1.62 / 37.44 | 5.86x / 0.70x | - / - | 29.5 / 40.7 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | lognormal | 0.03 | 0.21 | - | 33.00 | 23.55 | - | 1.53 / 37.01 | 6.07x / 0.71x | - / - | 29.5 / 40.7 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | normal | 0.04 | 7.70 | - | 324.63 | 338.49 | - | 13.91 / 361.99 | 217.44x / 1.04x | - / - | 283.7 / 404.6 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | lognormal | 0.04 | 7.69 | - | 325.10 | 337.72 | - | 13.88 / 362.01 | 202.81x / 1.04x | - / - | 283.7 / 404.6 / - |
| OneHotEncoder | 10,000 | 8 | category | 3.21 | 1.45 | 0.76 | 8.00 | 6.80 | 4.23 | - / - | 0.45x / 0.85x | 0.24x / 0.53x | 4.9 / 6.2 / 10.7 |
| OneHotEncoder | 100,000 | 8 | category | 30.16 | 13.06 | 5.17 | 67.34 | 66.96 | 23.82 | - / - | 0.43x / 0.99x | 0.17x / 0.35x | 41.6 / 61.6 / 52.9 |
| OneHotEncoder | 1,000,000 | 8 | category | 307.49 | 145.98 | 49.76 | 675.64 | 753.91 | 219.07 | - / - | 0.47x / 1.12x | 0.16x / 0.32x | 400.8 / 598.2 / 414.2 |

#### Conversion overhead (featrs Python layer)

Best time in milliseconds for the first workload with normal data at each shape. Output conversion costs can vary with the number of output columns.

| rows | features | Polars↔Rust round trip | NumPy→Polars | pandas→Polars | Polars→NumPy | Polars→pandas |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 8 | 0.029 | 0.246 | 0.797 | 0.018 | 0.445 |
| 10,000 | 64 | 0.196 | 2.510 | 2.948 | 0.098 | 2.727 |
| 100,000 | 8 | 0.030 | 1.445 | 0.885 | 0.103 | 2.871 |
| 100,000 | 64 | 0.196 | 15.953 | 6.427 | 2.411 | 22.996 |
| 1,000,000 | 8 | 0.030 | 13.171 | 5.368 | 2.227 | 27.312 |
| 1,000,000 | 64 | 0.193 | 136.215 | 48.866 | 18.496 | 228.096 |

### 16 threads per library

featrs 0.7.1, polars 2.2.0, numpy 2.5.5, scikit-learn 1.10.0, CPython 3.13.15. AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD (16 logical CPUs), Windows-11-10.0.26200-SP0.

Times are the best of several runs, in milliseconds. featrs and Polars take a Polars frame. Scikit-learn takes the same data as a NumPy array. *featrs (NumPy)* includes input conversion for both phases and output conversion for transform. Speed-up columns are *other / featrs* on Polars input (above 1 means featrs is faster). Peak memory is the growth of peak RSS (peak working set on Windows) during one fit + transform, in MiB.

| workload | rows | features | data | featrs fit | sklearn fit | polars fit | featrs transform | sklearn transform | polars transform | featrs (NumPy) fit / transform | vs sklearn (fit / transform) | vs polars (fit / transform) | peak MiB featrs / sklearn / polars |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| StandardScaler | 10,000 | 8 | normal | 0.36 | 0.65 | 0.10 | 0.13 | 0.20 | 0.17 | 0.66 / 0.53 | 1.81x / 1.54x | 0.27x / 1.27x | 1.9 / 1.1 / 2.2 |
| StandardScaler | 10,000 | 8 | lognormal, 10% null | 0.32 | 1.07 | 0.11 | 0.13 | 0.22 | 0.17 | 0.64 / 0.57 | 3.39x / 1.69x | 0.35x / 1.31x | 1.9 / 1.6 / 2.5 |
| StandardScaler | 10,000 | 64 | normal | 2.76 | 2.45 | 0.23 | 1.50 | 1.31 | 0.69 | 5.36 / 4.17 | 0.89x / 0.87x | 0.08x / 0.46x | 6.0 / 5.6 / 7.9 |
| StandardScaler | 10,000 | 64 | lognormal, 10% null | 2.38 | 7.93 | 0.31 | 1.54 | 1.33 | 0.65 | 4.99 / 4.35 | 3.33x / 0.86x | 0.13x / 0.42x | 6.2 / 11.0 / 7.7 |
| StandardScaler | 100,000 | 8 | normal | 3.31 | 5.98 | 0.19 | 1.29 | 2.13 | 0.25 | 4.90 / 3.43 | 1.80x / 1.66x | 0.06x / 0.19x | 7.3 / 7.1 / 14.0 |
| StandardScaler | 100,000 | 8 | lognormal, 10% null | 2.77 | 12.60 | 0.31 | 1.29 | 2.24 | 0.24 | 4.45 / 3.69 | 4.54x / 1.74x | 0.11x / 0.19x | 8.1 / 14.0 / 13.9 |
| StandardScaler | 100,000 | 64 | normal | 26.19 | 29.30 | 1.32 | 12.78 | 15.50 | 3.76 | 42.55 / 32.05 | 1.12x / 1.21x | 0.05x / 0.29x | 49.9 / 55.0 / 61.2 |
| StandardScaler | 100,000 | 64 | lognormal, 10% null | 22.29 | 91.29 | 1.59 | 12.57 | 18.02 | 3.85 | 39.24 / 34.69 | 4.10x / 1.43x | 0.07x / 0.31x | 50.9 / 110.0 / 62.3 |
| StandardScaler | 1,000,000 | 8 | normal | 33.16 | 68.56 | 1.55 | 13.29 | 28.09 | 6.42 | 47.00 / 29.59 | 2.07x / 2.11x | 0.05x / 0.48x | 62.1 / 68.8 / 123.8 |
| StandardScaler | 1,000,000 | 8 | lognormal, 10% null | 33.95 | 144.01 | 2.20 | 13.26 | 30.80 | 6.42 | 48.39 / 33.42 | 4.24x / 2.32x | 0.06x / 0.48x | 62.6 / 137.5 / 123.6 |
| StandardScaler | 1,000,000 | 64 | normal | 263.14 | 319.83 | 16.91 | 108.98 | 188.78 | 56.17 | 407.66 / 278.75 | 1.22x / 1.73x | 0.06x / 0.52x | 489.6 / 549.4 / 586.8 |
| StandardScaler | 1,000,000 | 64 | lognormal, 10% null | 270.13 | 957.49 | 17.86 | 113.60 | 208.20 | 57.01 | 419.96 / 312.74 | 3.54x / 1.83x | 0.07x / 0.50x | 447.0 / 1055.5 / 534.0 |
| MinMaxScaler | 10,000 | 8 | normal | 0.07 | 0.41 | 0.09 | 0.13 | 0.18 | 0.18 | 0.37 / 0.52 | 5.79x / 1.36x | 1.25x / 1.38x | 1.8 / 1.0 / 2.5 |
| MinMaxScaler | 10,000 | 8 | lognormal, 10% null | 0.35 | 0.76 | 0.10 | 0.13 | 0.18 | 0.16 | 0.70 / 0.58 | 2.14x / 1.35x | 0.30x / 1.22x | 1.8 / 0.9 / 2.1 |
| MinMaxScaler | 10,000 | 64 | normal | 0.53 | 0.59 | 0.21 | 1.85 | 1.19 | 0.66 | 3.12 / 4.40 | 1.12x / 0.64x | 0.39x / 0.36x | 6.1 / 5.0 / 8.0 |
| MinMaxScaler | 10,000 | 64 | lognormal, 10% null | 2.96 | 1.16 | 0.23 | 1.56 | 1.29 | 0.66 | 5.55 / 4.72 | 0.39x / 0.82x | 0.08x / 0.42x | 6.0 / 5.5 / 7.7 |
| MinMaxScaler | 100,000 | 8 | normal | 0.53 | 3.25 | 0.12 | 1.31 | 2.09 | 0.21 | 2.14 / 3.38 | 6.10x / 1.59x | 0.22x / 0.16x | 7.2 / 6.4 / 13.8 |
| MinMaxScaler | 100,000 | 8 | lognormal, 10% null | 3.50 | 6.43 | 0.13 | 1.34 | 2.14 | 0.22 | 5.08 / 3.76 | 1.84x / 1.59x | 0.04x / 0.16x | 7.2 / 6.9 / 13.6 |
| MinMaxScaler | 100,000 | 64 | normal | 4.30 | 7.23 | 1.33 | 13.36 | 15.14 | 3.83 | 20.11 / 32.43 | 1.68x / 1.13x | 0.31x / 0.29x | 49.9 / 48.9 / 62.0 |
| MinMaxScaler | 100,000 | 64 | lognormal, 10% null | 28.29 | 13.50 | 1.33 | 12.93 | 17.11 | 3.76 | 44.98 / 34.08 | 0.48x / 1.32x | 0.05x / 0.29x | 50.0 / 49.0 / 63.5 |
| MinMaxScaler | 1,000,000 | 8 | normal | 5.27 | 37.38 | 1.38 | 13.54 | 27.57 | 6.24 | 18.93 / 29.81 | 7.10x / 2.04x | 0.26x / 0.46x | 62.1 / 61.2 / 123.8 |
| MinMaxScaler | 1,000,000 | 8 | lognormal, 10% null | 35.28 | 71.64 | 1.62 | 13.73 | 30.33 | 6.06 | 50.04 / 34.42 | 2.03x / 2.21x | 0.05x / 0.44x | 62.1 / 61.3 / 123.6 |
| MinMaxScaler | 1,000,000 | 64 | normal | 42.74 | 104.69 | 15.98 | 108.24 | 187.21 | 58.21 | 181.66 / 280.68 | 2.45x / 1.73x | 0.37x / 0.54x | 489.6 / 488.4 / 593.9 |
| MinMaxScaler | 1,000,000 | 64 | lognormal, 10% null | 278.60 | 167.63 | 16.41 | 113.86 | 210.81 | 57.45 | 433.83 / 311.58 | 0.60x / 1.85x | 0.06x / 0.50x | 446.4 / 445.2 / 557.7 |
| RobustScaler | 10,000 | 8 | normal | 1.02 | 2.08 | 0.25 | 0.16 | 0.18 | 0.18 | 1.02 / 0.52 | 2.05x / 1.12x | 0.24x / 1.12x | 1.8 / 1.1 / 3.8 |
| RobustScaler | 10,000 | 8 | lognormal, 10% null | 0.58 | 2.16 | 0.25 | 0.13 | 0.19 | 0.18 | 0.92 / 0.57 | 3.73x / 1.48x | 0.44x / 1.34x | 2.0 / 1.1 / 4.0 |
| RobustScaler | 10,000 | 64 | normal | 5.48 | 15.26 | 0.89 | 1.65 | 1.26 | 0.65 | 8.18 / 4.28 | 2.78x / 0.76x | 0.16x / 0.39x | 6.0 / 5.3 / 8.4 |
| RobustScaler | 10,000 | 64 | lognormal, 10% null | 4.21 | 15.75 | 0.88 | 1.75 | 1.33 | 0.67 | 7.00 / 4.49 | 3.74x / 0.76x | 0.21x / 0.38x | 6.2 / 5.9 / 8.2 |
| RobustScaler | 100,000 | 8 | normal | 6.65 | 15.29 | 0.54 | 1.30 | 2.12 | 0.21 | 8.32 / 3.24 | 2.30x / 1.63x | 0.08x / 0.16x | 7.3 / 8.0 / 19.3 |
| RobustScaler | 100,000 | 8 | lognormal, 10% null | 4.19 | 15.55 | 0.85 | 1.33 | 2.22 | 0.23 | 5.87 / 3.65 | 3.71x / 1.66x | 0.20x / 0.17x | 7.4 / 8.3 / 18.2 |
| RobustScaler | 100,000 | 64 | normal | 53.19 | 176.95 | 3.85 | 12.63 | 15.29 | 3.81 | 70.99 / 32.74 | 3.33x / 1.21x | 0.07x / 0.30x | 49.9 / 50.6 / 75.1 |
| RobustScaler | 100,000 | 64 | lognormal, 10% null | 41.46 | 185.82 | 5.50 | 13.32 | 17.76 | 3.75 | 59.00 / 34.89 | 4.48x / 1.33x | 0.13x / 0.28x | 50.2 / 50.7 / 70.8 |
| RobustScaler | 1,000,000 | 8 | normal | 86.59 | 197.20 | 4.43 | 13.32 | 28.08 | 6.26 | 103.10 / 30.39 | 2.28x / 2.11x | 0.05x / 0.47x | 62.1 / 63.1 / 143.8 |
| RobustScaler | 1,000,000 | 8 | lognormal, 10% null | 79.48 | 207.20 | 5.65 | 13.30 | 30.97 | 6.31 | 95.94 / 33.84 | 2.61x / 2.33x | 0.07x / 0.47x | 62.6 / 63.7 / 140.1 |
| RobustScaler | 1,000,000 | 64 | normal | 706.59 | 2172.01 | 37.12 | 108.68 | 188.67 | 56.91 | 841.65 / 276.73 | 3.07x / 1.74x | 0.05x / 0.52x | 489.7 / 489.3 / 639.6 |
| RobustScaler | 1,000,000 | 64 | lognormal, 10% null | 608.36 | 2241.39 | 40.35 | 109.48 | 210.17 | 57.97 | 723.26 / 308.05 | 3.68x / 1.92x | 0.07x / 0.53x | 447.1 / 446.1 / 606.4 |
| MaxAbsScaler | 10,000 | 8 | normal | 0.18 | 0.26 | 0.14 | 0.13 | 0.14 | 0.13 | 0.48 / 0.52 | 1.47x / 1.10x | 0.81x / 1.03x | 1.8 / 0.8 / 2.3 |
| MaxAbsScaler | 10,000 | 8 | lognormal, 10% null | 0.27 | 0.44 | 0.09 | 0.13 | 0.15 | 0.15 | 0.60 / 0.62 | 1.64x / 1.12x | 0.35x / 1.13x | 1.8 / 1.0 / 1.9 |
| MaxAbsScaler | 10,000 | 64 | normal | 1.46 | 1.12 | 0.32 | 1.69 | 1.09 | 0.52 | 5.31 / 6.57 | 0.77x / 0.65x | 0.22x / 0.31x | 5.9 / 5.0 / 6.3 |
| MaxAbsScaler | 10,000 | 64 | lognormal, 10% null | 2.10 | 1.40 | 0.25 | 1.53 | 1.17 | 0.42 | 4.93 / 5.09 | 0.67x / 0.77x | 0.12x / 0.27x | 6.0 / 5.5 / 5.7 |
| MaxAbsScaler | 100,000 | 8 | normal | 1.66 | 2.56 | 0.16 | 1.26 | 1.54 | 0.15 | 3.26 / 3.30 | 1.54x / 1.23x | 0.10x / 0.12x | 7.2 / 6.3 / 14.6 |
| MaxAbsScaler | 100,000 | 8 | lognormal, 10% null | 2.40 | 4.21 | 0.16 | 1.33 | 1.64 | 0.17 | 3.93 / 3.67 | 1.75x / 1.23x | 0.07x / 0.12x | 7.1 / 7.0 / 14.3 |
| MaxAbsScaler | 100,000 | 64 | normal | 13.23 | 12.53 | 1.15 | 12.71 | 12.12 | 2.78 | 29.98 / 32.54 | 0.95x / 0.95x | 0.09x / 0.22x | 49.9 / 49.0 / 55.6 |
| MaxAbsScaler | 100,000 | 64 | lognormal, 10% null | 19.41 | 16.81 | 1.19 | 12.68 | 14.03 | 2.94 | 35.92 / 33.89 | 0.87x / 1.11x | 0.06x / 0.23x | 49.9 / 48.9 / 55.0 |
| MaxAbsScaler | 1,000,000 | 8 | normal | 16.33 | 31.81 | 4.16 | 13.49 | 21.45 | 3.29 | 30.28 / 29.91 | 1.95x / 1.59x | 0.25x / 0.24x | 62.0 / 61.1 / 78.5 |
| MaxAbsScaler | 1,000,000 | 8 | lognormal, 10% null | 24.07 | 50.09 | 3.98 | 13.47 | 23.64 | 3.04 | 38.39 / 33.36 | 2.08x / 1.75x | 0.17x / 0.23x | 62.1 / 61.2 / 62.7 |
| MaxAbsScaler | 1,000,000 | 64 | normal | 130.70 | 163.60 | 36.06 | 113.04 | 153.39 | 29.86 | 277.06 / 283.31 | 1.25x / 1.36x | 0.28x / 0.26x | 489.5 / 488.4 / 502.2 |
| MaxAbsScaler | 1,000,000 | 64 | lognormal, 10% null | 191.55 | 201.05 | 36.68 | 113.47 | 176.15 | 29.77 | 344.79 / 314.81 | 1.05x / 1.55x | 0.19x / 0.26x | 446.2 / 445.1 / 450.4 |
| SimpleImputer(mean) | 10,000 | 8 | normal | 0.49 | 0.50 | 0.08 | 0.33 | 0.29 | 0.12 | 0.63 / 0.75 | 1.02x / 0.87x | 0.16x / 0.35x | 1.8 / 42.0 / 0.6 |
| SimpleImputer(mean) | 10,000 | 8 | lognormal, 10% null | 0.34 | 0.64 | 0.08 | 0.35 | 0.37 | 0.13 | 0.67 / 0.80 | 1.87x / 1.07x | 0.25x / 0.37x | 1.9 / 42.6 / 1.5 |
| SimpleImputer(mean) | 10,000 | 64 | normal | 2.37 | 1.72 | 0.13 | 3.47 | 2.36 | 0.44 | 4.98 / 5.87 | 0.73x / 0.68x | 0.06x / 0.13x | 6.1 / 47.5 / 0.5 |
| SimpleImputer(mean) | 10,000 | 64 | lognormal, 10% null | 2.75 | 3.39 | 0.14 | 3.93 | 3.41 | 0.46 | 5.40 / 6.37 | 1.23x / 0.87x | 0.05x / 0.12x | 6.0 / 52.1 / 6.0 |
| SimpleImputer(mean) | 100,000 | 8 | normal | 3.78 | 4.11 | 0.10 | 3.51 | 2.72 | 0.14 | 5.45 / 5.65 | 1.09x / 0.78x | 0.03x / 0.04x | 7.3 / 48.6 / 0.7 |
| SimpleImputer(mean) | 100,000 | 8 | lognormal, 10% null | 3.98 | 6.12 | 0.12 | 3.87 | 4.09 | 0.20 | 5.83 / 6.24 | 1.54x / 1.06x | 0.03x / 0.05x | 7.2 / 54.0 / 7.1 |
| SimpleImputer(mean) | 100,000 | 64 | normal | 30.01 | 19.10 | 0.72 | 31.15 | 27.01 | 0.44 | 47.02 / 50.61 | 0.64x / 0.87x | 0.02x / 0.01x | 50.2 / 102.4 / 0.5 |
| SimpleImputer(mean) | 100,000 | 64 | lognormal, 10% null | 33.97 | 36.29 | 0.83 | 35.40 | 41.84 | 3.84 | 50.52 / 55.33 | 1.07x / 1.18x | 0.02x / 0.11x | 50.6 / 145.3 / 52.7 |
| SimpleImputer(mean) | 1,000,000 | 8 | normal | 44.55 | 47.85 | 0.93 | 37.14 | 35.05 | 0.14 | 58.46 / 53.93 | 1.07x / 0.94x | 0.02x / 0.00x | 63.1 / 117.2 / 0.5 |
| SimpleImputer(mean) | 1,000,000 | 8 | lognormal, 10% null | 47.14 | 68.39 | 0.87 | 40.71 | 52.42 | 3.46 | 62.63 / 58.53 | 1.45x / 1.29x | 0.02x / 0.09x | 63.1 / 171.2 / 63.0 |
| SimpleImputer(mean) | 1,000,000 | 64 | normal | 355.94 | 219.68 | 9.28 | 300.06 | 354.20 | 0.52 | 511.66 / 484.91 | 0.62x / 1.18x | 0.03x / 0.00x | 490.6 / 652.0 / 0.5 |
| SimpleImputer(mean) | 1,000,000 | 64 | lognormal, 10% null | 386.78 | 395.62 | 9.79 | 333.46 | 508.48 | 30.69 | 525.95 / 506.45 | 1.02x / 1.52x | 0.03x / 0.09x | 447.6 / 1035.5 / 457.6 |
| Normalizer(l2) | 10,000 | 8 | normal | 0.02 | 0.08 | 0.00 | 0.24 | 0.29 | 0.31 | 0.38 / 0.64 | 3.25x / 1.21x | 0.00x / 1.29x | 3.4 / 1.1 / 3.1 |
| Normalizer(l2) | 10,000 | 8 | lognormal | 0.03 | 0.08 | 0.00 | 0.23 | 0.27 | 0.30 | 0.34 / 0.61 | 3.05x / 1.19x | 0.00x / 1.29x | 3.3 / 1.1 / 3.2 |
| Normalizer(l2) | 10,000 | 64 | normal | 0.10 | 0.17 | 0.00 | 1.11 | 1.52 | 0.61 | 2.67 / 4.00 | 1.66x / 1.37x | 0.00x / 0.55x | 7.6 / 5.1 / 11.7 |
| Normalizer(l2) | 10,000 | 64 | lognormal | 0.11 | 0.18 | 0.00 | 1.11 | 1.51 | 0.65 | 2.83 / 4.16 | 1.56x / 1.37x | 0.00x / 0.59x | 7.6 / 5.1 / 10.1 |
| Normalizer(l2) | 100,000 | 8 | normal | 0.03 | 0.19 | 0.00 | 1.32 | 2.45 | 0.48 | 1.57 / 3.30 | 7.24x / 1.85x | 0.00x / 0.36x | 9.7 / 7.9 / 12.8 |
| Normalizer(l2) | 100,000 | 8 | lognormal | 0.02 | 0.20 | 0.00 | 1.35 | 2.50 | 0.49 | 1.59 / 3.43 | 8.42x / 1.85x | 0.00x / 0.36x | 9.8 / 7.8 / 13.8 |
| Normalizer(l2) | 100,000 | 64 | normal | 0.10 | 3.27 | 0.00 | 6.82 | 17.15 | 8.22 | 16.10 / 25.39 | 34.05x / 2.51x | 0.00x / 1.20x | 53.2 / 50.4 / 84.5 |
| Normalizer(l2) | 100,000 | 64 | lognormal | 0.11 | 3.30 | 0.00 | 6.84 | 16.95 | 8.53 | 16.35 / 26.15 | 30.78x / 2.48x | 0.00x / 1.25x | 53.2 / 50.4 / 85.9 |
| Normalizer(l2) | 1,000,000 | 8 | normal | 0.03 | 7.62 | 0.00 | 12.27 | 35.28 | 10.86 | 13.69 / 29.39 | 295.48x / 2.88x | 0.00x / 0.89x | 78.5 / 76.4 / 101.8 |
| Normalizer(l2) | 1,000,000 | 8 | lognormal | 0.03 | 6.98 | 0.00 | 13.15 | 36.40 | 11.03 | 13.35 / 29.14 | 247.63x / 2.77x | 0.00x / 0.84x | 78.4 / 76.3 / 106.0 |
| Normalizer(l2) | 1,000,000 | 64 | normal | 0.11 | 62.78 | 0.00 | 56.58 | 236.20 | 90.10 | 144.25 / 226.72 | 575.98x / 4.18x | 0.00x / 1.59x | 506.0 / 503.6 / 741.5 |
| Normalizer(l2) | 1,000,000 | 64 | lognormal | 0.10 | 62.94 | 0.00 | 56.09 | 234.18 | 90.84 | 143.69 / 227.44 | 632.57x / 4.18x | 0.00x / 1.62x | 506.1 / 503.6 / 741.9 |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | normal | 153.14 | 59.11 | - | 1.00 | 1.37 | - | 153.54 / 1.52 | 0.39x / 1.37x | - / - | 1.8 / 1.7 / - |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | lognormal, 10% null | 152.93 | 162.56 | - | 1.26 | 1.88 | - | 160.78 / 1.79 | 1.06x / 1.49x | - / - | 1.7 / 2.9 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | normal | 1548.23 | 329.85 | - | 10.46 | 12.05 | - | 1569.95 / 12.65 | 0.21x / 1.15x | - / - | 7.2 / 16.7 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | lognormal, 10% null | 1704.16 | 1696.54 | - | 13.24 | 16.36 | - | 1715.49 / 15.72 | 1.00x / 1.24x | - / - | 7.2 / 25.8 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | normal | 16511.74 | 4936.71 | - | 104.88 | 213.31 | - | 16512.43 / 121.35 | 0.30x / 2.03x | - / - | 63.0 / 132.8 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | lognormal, 10% null | 17995.83 | 18819.41 | - | 130.98 | 261.10 | - | 17983.21 / 151.30 | 1.05x / 1.99x | - / - | 63.0 / 250.2 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | normal | 1.21 | 5.12 | - | 3.49 | 6.63 | - | 1.55 / 3.94 | 4.23x / 1.90x | - / - | 2.1 / 1.7 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | lognormal, 10% null | 1.17 | 4.81 | - | 3.17 | 6.16 | - | 1.51 / 3.66 | 4.12x / 1.94x | - / - | 1.8 / 1.7 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | normal | 9.50 | 38.85 | - | 28.52 | 53.54 | - | 12.32 / 31.59 | 4.09x / 1.88x | - / - | 6.6 / 6.0 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | lognormal, 10% null | 9.10 | 37.28 | - | 26.21 | 50.30 | - | 12.21 / 29.76 | 4.10x / 1.92x | - / - | 6.5 / 6.6 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | normal | 13.70 | 33.36 | - | 34.51 | 64.86 | - | 15.45 / 36.82 | 2.43x / 1.88x | - / - | 7.4 / 11.0 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | lognormal, 10% null | 13.07 | 30.75 | - | 31.72 | 59.37 | - | 14.86 / 34.24 | 2.35x / 1.87x | - / - | 7.3 / 10.7 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | normal | 109.40 | 302.50 | - | 276.67 | 621.79 | - | 130.27 / 303.34 | 2.77x / 2.25x | - / - | 50.8 / 54.5 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | lognormal, 10% null | 106.82 | 287.92 | - | 257.68 | 577.39 | - | 124.45 / 282.86 | 2.70x / 2.24x | - / - | 50.6 / 54.2 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | normal | 171.29 | 331.54 | - | 346.70 | 730.13 | - | 190.33 / 367.84 | 1.94x / 2.11x | - / - | 63.1 / 96.6 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | lognormal, 10% null | 161.74 | 314.29 | - | 319.10 | 674.51 | - | 180.51 / 343.78 | 1.94x / 2.11x | - / - | 63.2 / 93.6 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | normal | 1409.90 | 3015.43 | - | 2822.42 | 6928.38 | - | 1528.43 / 2987.05 | 2.14x / 2.45x | - / - | 490.6 / 523.8 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | lognormal, 10% null | 1327.03 | 2865.79 | - | 2576.51 | 6404.38 | - | 1451.25 / 2783.94 | 2.16x / 2.49x | - / - | 447.4 / 477.9 / - |
| VarianceThreshold(0) | 10,000 | 8 | normal | 0.64 | 0.82 | 0.09 | 0.04 | 0.11 | 0.08 | 1.00 / 0.39 | 1.30x / 2.78x | 0.15x / 2.04x | 1.3 / 1.1 / 0.4 |
| VarianceThreshold(0) | 10,000 | 8 | lognormal | 0.63 | 0.80 | 0.11 | 0.04 | 0.11 | 0.08 | 0.95 / 0.37 | 1.28x / 2.78x | 0.17x / 2.15x | 1.3 / 1.1 / 0.5 |
| VarianceThreshold(0) | 10,000 | 64 | normal | 5.04 | 2.52 | 0.17 | 0.22 | 0.99 | 0.16 | 7.75 / 2.84 | 0.50x / 4.42x | 0.03x / 0.70x | 1.2 / 6.2 / 0.3 |
| VarianceThreshold(0) | 10,000 | 64 | lognormal | 5.03 | 2.51 | 0.18 | 0.22 | 1.01 | 0.16 | 7.79 / 2.84 | 0.50x / 4.52x | 0.04x / 0.70x | 1.3 / 6.2 / 0.3 |
| VarianceThreshold(0) | 100,000 | 8 | normal | 7.00 | 7.55 | 0.17 | 0.04 | 1.17 | 0.08 | 8.75 / 1.60 | 1.08x / 28.12x | 0.02x / 1.95x | 2.5 / 7.8 / 0.4 |
| VarianceThreshold(0) | 100,000 | 8 | lognormal | 7.09 | 7.57 | 0.19 | 0.04 | 1.15 | 0.07 | 8.72 / 1.62 | 1.07x / 30.12x | 0.03x / 1.90x | 2.5 / 7.9 / 0.5 |
| VarianceThreshold(0) | 100,000 | 64 | normal | 56.90 | 32.56 | 0.81 | 0.22 | 24.60 | 0.16 | 73.53 / 16.47 | 0.57x / 109.57x | 0.01x / 0.71x | 2.5 / 61.1 / 0.3 |
| VarianceThreshold(0) | 100,000 | 64 | lognormal | 56.63 | 31.65 | 0.77 | 0.23 | 27.64 | 0.16 | 72.72 / 16.22 | 0.56x / 122.68x | 0.01x / 0.72x | 2.4 / 61.1 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 8 | normal | 79.08 | 88.40 | 1.04 | 0.04 | 17.46 | 0.08 | 95.08 / 14.00 | 1.12x / 398.69x | 0.01x / 1.88x | 9.6 / 76.4 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 8 | lognormal | 77.77 | 87.05 | 1.02 | 0.04 | 16.80 | 0.09 | 92.75 / 13.71 | 1.12x / 425.22x | 0.01x / 2.32x | 9.6 / 76.4 / 0.2 |
| VarianceThreshold(0) | 1,000,000 | 64 | normal | 621.79 | 344.56 | 9.44 | 0.23 | 325.35 | 0.17 | 782.93 / 142.88 | 0.55x / 1392.76x | 0.02x / 0.73x | 9.7 / 610.5 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 64 | lognormal | 643.74 | 349.00 | 9.40 | 0.23 | 324.43 | 0.17 | 787.45 / 140.50 | 0.54x / 1424.80x | 0.01x / 0.76x | 9.8 / 610.5 / 0.3 |
| PolynomialFeatures(degree=2) | 10,000 | 8 | normal | 0.03 | 0.09 | - | 3.22 | 1.64 | - | 0.35 / 3.40 | 2.47x / 0.51x | - / - | 4.3 / 4.4 / - |
| PolynomialFeatures(degree=2) | 10,000 | 8 | lognormal | 0.03 | 0.09 | - | 3.22 | 1.68 | - | 0.37 / 3.37 | 2.58x / 0.52x | - / - | 4.3 / 4.5 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | normal | 0.04 | 0.21 | - | 32.85 | 23.15 | - | 1.65 / 36.84 | 5.90x / 0.70x | - / - | 29.6 / 40.7 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | lognormal | 0.04 | 0.21 | - | 33.57 | 24.67 | - | 1.78 / 37.47 | 5.66x / 0.73x | - / - | 29.7 / 40.8 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | normal | 0.04 | 7.78 | - | 328.73 | 338.25 | - | 13.46 / 364.13 | 209.20x / 1.03x | - / - | 283.9 / 404.6 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | lognormal | 0.04 | 7.73 | - | 326.27 | 340.50 | - | 13.26 / 363.26 | 209.38x / 1.04x | - / - | 283.9 / 404.6 / - |
| OneHotEncoder | 10,000 | 8 | category | 3.07 | 1.41 | 0.94 | 7.97 | 6.70 | 2.18 | - / - | 0.46x / 0.84x | 0.31x / 0.27x | 4.9 / 5.9 / 13.4 |
| OneHotEncoder | 100,000 | 8 | category | 30.42 | 13.92 | 5.30 | 67.49 | 68.14 | 7.00 | - / - | 0.46x / 1.01x | 0.17x / 0.10x | 41.7 / 61.3 / 57.5 |
| OneHotEncoder | 1,000,000 | 8 | category | 324.58 | 146.10 | 50.80 | 687.48 | 739.58 | 77.10 | - / - | 0.45x / 1.08x | 0.16x / 0.11x | 400.7 / 599.4 / 422.0 |

#### Conversion overhead (featrs Python layer)

Best time in milliseconds for the first workload with normal data at each shape. Output conversion costs can vary with the number of output columns.

| rows | features | Polars↔Rust round trip | NumPy→Polars | pandas→Polars | Polars→NumPy | Polars→pandas |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 8 | 0.029 | 0.277 | 1.119 | 0.012 | 0.231 |
| 10,000 | 64 | 0.203 | 2.481 | 4.690 | 0.038 | 0.747 |
| 100,000 | 8 | 0.030 | 1.531 | 1.258 | 0.056 | 0.681 |
| 100,000 | 64 | 0.199 | 15.867 | 6.440 | 2.057 | 3.684 |
| 1,000,000 | 8 | 0.029 | 12.997 | 3.188 | 2.097 | 3.996 |
| 1,000,000 | 64 | 0.207 | 137.001 | 22.706 | 18.593 | 30.069 |
