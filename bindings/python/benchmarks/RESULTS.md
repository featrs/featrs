# Python benchmark results

## featrs versus scikit-learn

With a Polars frame for featrs and a NumPy array for scikit-learn, featrs
was faster in **203 of 222 fits** and **191 of 222 transforms**. These counts
give each combination of workload, shape, distribution and thread count
equal weight. Small timing differences count as wins and can change on a rerun.

**Input format matters.** On the 216 numeric cases, featrs was faster in
197 fits and 187 transforms with Polars input. With NumPy arrays for both
libraries, those counts fell to 134 fits and 71 transforms. The NumPy path
includes conversion to Polars and, for transform, conversion back to NumPy.

Each cell below is the median of the per-case ratios of scikit-learn time
to featrs time, using the best time for each library. **Above 1x means
featrs was faster.** The two input headings refer to featrs. Scikit-learn
always received a NumPy array. The runner measures categorical data only
with Polars input for featrs.

| Workload | Cases | Polars fit | Polars transform | NumPy fit | NumPy transform |
|---|---:|---:|---:|---:|---:|
| `StandardScaler` | 24 | 5.07x | 1.59x | 2.40x | 0.50x |
| `MinMaxScaler` | 24 | 1.94x | 1.48x | 0.84x | 0.48x |
| `RobustScaler` | 24 | 11.50x | 1.59x | 4.96x | 0.48x |
| `MaxAbsScaler` | 24 | 4.19x | 1.16x | 0.95x | 0.39x |
| `SimpleImputer(mean)` | 24 | 4.54x | 6.59x | 1.39x | 1.48x |
| `Normalizer(l2)` | 24 | 12.54x | 1.10x | 0.21x | 0.55x |
| `PowerTransformer(yeo-johnson)` | 12 | 4.31x | 1.26x | 3.62x | 0.96x |
| `QuantileTransformer(uniform)` | 24 | 2.52x | 10.58x | 2.19x | 7.33x |
| `VarianceThreshold(0)` | 24 | 1.04x | 72.68x | 0.77x | 0.93x |
| `PolynomialFeatures(degree=2)` | 12 | 5.66x | 2.85x | 0.26x | 1.86x |
| `OneHotEncoder` | 6 | 4.88x | 1.01x | - | - |

The bullets below use 1M rows × 64 columns of normal data unless they say
otherwise.

- **Scaling.** With one thread, `StandardScaler.transform` took 113 ms with
  Polars input and 282 ms with NumPy input, against 195 ms in scikit-learn.
  Converting just the input array to Polars took 146 ms. The Polars to Rust
  round trip took 0.20 ms.
- **QuantileTransformer.** With one thread, transform took 530 ms, against
  6,869 ms in scikit-learn. With 16 threads it took 98 ms. Both libraries
  fitted on every row with subsampling disabled in scikit-learn.
- **Threads.** From one thread to 16, `StandardScaler.fit` went from 114 ms to
  27 ms, `SimpleImputer.fit` from 100 ms to 15 ms and `Normalizer.transform`
  from 225 ms to 62 ms. `PowerTransformer.fit` on 1M rows × 8 columns went from
  4.9 s to 0.67 s. Scikit-learn's times barely changed. Some featrs steps use
  one thread at either setting, such as the transforms of the scalers.
- **Where scikit-learn was faster.** `VarianceThreshold.fit` was slower in
  featrs in every case with 64 columns, and `MinMaxScaler.fit` in every case
  with 64 columns and missing values, where featrs ran at 0.37-0.61x the speed
  of scikit-learn. The scalers' transforms were slower at 10k rows × 64
  columns, as was `Normalizer.transform` with one thread at 10k and 100k rows.
  In eight other cases featrs ran at 0.72-0.96x.
- **Memory.** With one thread, `VarianceThreshold` used 9.7 MiB of additional
  peak memory in featrs and 610.5 MiB in scikit-learn. `SimpleImputer` used
  1.3 MiB and 651.2 MiB. featrs passes on columns it does not change without
  copying them. Returning NumPy arrays largely removes the transform speed
  advantage of `VarianceThreshold`.

`Normalizer` and `PolynomialFeatures` learn little during fit, so their fit
ratios can be large even when the absolute time saved is small. The detailed
tables also include hand-written Polars expressions for eight workloads.

## How it was measured

Measured on 28 December 2026 at [`2ec41a8`](https://github.com/featrs/featrs/commit/2ec41a836b92cd83763c1a05e719e3a514a9f38f)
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
| StandardScaler | 10,000 | 8 | normal | 0.19 | 0.64 | 0.10 | 0.13 | 0.20 | 0.13 | 0.47 / 0.47 | 3.39x / 1.58x | 0.52x / 1.04x | 1.8 / 0.8 / 1.3 |
| StandardScaler | 10,000 | 8 | lognormal, 10% null | 0.30 | 1.14 | 0.15 | 0.13 | 0.21 | 0.14 | 0.58 / 0.64 | 3.76x / 1.60x | 0.49x / 1.04x | 2.0 / 1.4 / 1.2 |
| StandardScaler | 10,000 | 64 | normal | 1.26 | 2.45 | 0.52 | 1.53 | 1.29 | 0.81 | 3.93 / 4.56 | 1.95x / 0.85x | 0.41x / 0.53x | 6.2 / 5.6 / 6.2 |
| StandardScaler | 10,000 | 64 | lognormal, 10% null | 2.13 | 8.28 | 0.96 | 1.60 | 1.37 | 0.79 | 5.08 / 6.33 | 3.89x / 0.86x | 0.45x / 0.50x | 6.3 / 11.0 / 6.2 |
| StandardScaler | 100,000 | 8 | normal | 1.46 | 6.03 | 0.51 | 1.33 | 2.13 | 0.33 | 3.05 / 3.44 | 4.14x / 1.60x | 0.35x / 0.25x | 7.3 / 7.0 / 7.9 |
| StandardScaler | 100,000 | 8 | lognormal, 10% null | 2.47 | 13.04 | 1.05 | 1.29 | 2.31 | 0.33 | 4.05 / 5.05 | 5.28x / 1.79x | 0.43x / 0.25x | 7.6 / 13.8 / 7.8 |
| StandardScaler | 100,000 | 64 | normal | 11.40 | 28.55 | 4.12 | 12.77 | 15.30 | 4.27 | 27.47 / 33.42 | 2.50x / 1.20x | 0.36x / 0.33x | 50.1 / 55.0 / 53.8 |
| StandardScaler | 100,000 | 64 | lognormal, 10% null | 19.24 | 93.66 | 8.36 | 12.71 | 17.25 | 4.26 | 36.12 / 46.52 | 4.87x / 1.36x | 0.43x / 0.34x | 48.9 / 108.4 / 51.9 |
| StandardScaler | 1,000,000 | 8 | normal | 14.53 | 68.74 | 5.03 | 13.57 | 27.92 | 4.46 | 28.28 / 30.62 | 4.73x / 2.06x | 0.35x / 0.33x | 62.3 / 68.8 / 69.8 |
| StandardScaler | 1,000,000 | 8 | lognormal, 10% null | 30.07 | 146.38 | 10.68 | 13.28 | 31.05 | 4.38 | 46.77 / 48.57 | 4.87x / 2.34x | 0.36x / 0.33x | 59.3 / 133.9 / 66.2 |
| StandardScaler | 1,000,000 | 64 | normal | 113.50 | 331.45 | 44.46 | 112.55 | 194.98 | 42.97 | 260.21 / 281.82 | 2.92x / 1.73x | 0.39x / 0.38x | 489.8 / 549.4 / 500.0 |
| StandardScaler | 1,000,000 | 64 | lognormal, 10% null | 232.71 | 960.84 | 84.28 | 114.51 | 218.40 | 43.05 | 385.26 / 409.49 | 4.13x / 1.91x | 0.36x / 0.38x | 441.7 / 1050.1 / 452.1 |
| MinMaxScaler | 10,000 | 8 | normal | 0.07 | 0.41 | 0.06 | 0.13 | 0.18 | 0.15 | 0.33 / 0.45 | 5.78x / 1.38x | 0.89x / 1.15x | 1.6 / 0.7 / 1.3 |
| MinMaxScaler | 10,000 | 8 | lognormal, 10% null | 0.36 | 0.74 | 0.07 | 0.13 | 0.18 | 0.14 | 0.64 / 0.63 | 2.04x / 1.41x | 0.20x / 1.10x | 1.6 / 0.7 / 1.2 |
| MinMaxScaler | 10,000 | 64 | normal | 0.52 | 0.60 | 0.27 | 1.78 | 1.25 | 0.80 | 3.11 / 4.50 | 1.14x / 0.70x | 0.52x / 0.45x | 6.0 / 5.0 / 6.3 |
| MinMaxScaler | 10,000 | 64 | lognormal, 10% null | 2.95 | 1.08 | 0.35 | 1.72 | 1.29 | 0.81 | 5.69 / 5.94 | 0.37x / 0.75x | 0.12x / 0.47x | 6.0 / 5.5 / 6.2 |
| MinMaxScaler | 100,000 | 8 | normal | 0.54 | 3.27 | 0.17 | 1.34 | 2.07 | 0.31 | 2.10 / 3.37 | 6.11x / 1.54x | 0.32x / 0.23x | 7.1 / 6.2 / 7.9 |
| MinMaxScaler | 100,000 | 8 | lognormal, 10% null | 3.58 | 6.63 | 0.31 | 1.42 | 2.28 | 0.36 | 5.65 / 5.61 | 1.85x / 1.61x | 0.09x / 0.25x | 7.1 / 6.9 / 7.8 |
| MinMaxScaler | 100,000 | 64 | normal | 4.32 | 7.40 | 1.83 | 12.82 | 15.40 | 4.35 | 20.29 / 33.42 | 1.71x / 1.20x | 0.42x / 0.34x | 49.9 / 48.9 / 53.8 |
| MinMaxScaler | 100,000 | 64 | lognormal, 10% null | 28.19 | 13.34 | 2.45 | 13.15 | 17.01 | 4.34 | 45.82 / 46.93 | 0.47x / 1.29x | 0.09x / 0.33x | 48.4 / 47.4 / 51.9 |
| MinMaxScaler | 1,000,000 | 8 | normal | 5.30 | 37.35 | 2.03 | 13.49 | 27.93 | 4.54 | 19.03 / 30.90 | 7.05x / 2.07x | 0.38x / 0.34x | 62.1 / 61.1 / 69.8 |
| MinMaxScaler | 1,000,000 | 8 | lognormal, 10% null | 34.86 | 71.09 | 2.83 | 13.48 | 30.88 | 4.39 | 50.14 / 47.21 | 2.04x / 2.29x | 0.08x / 0.33x | 58.5 / 57.6 / 66.1 |
| MinMaxScaler | 1,000,000 | 64 | normal | 41.90 | 104.43 | 19.60 | 117.65 | 190.51 | 43.58 | 183.38 / 285.25 | 2.49x / 1.62x | 0.47x / 0.37x | 489.6 / 488.4 / 500.0 |
| MinMaxScaler | 1,000,000 | 64 | lognormal, 10% null | 279.93 | 169.81 | 21.77 | 119.54 | 212.59 | 39.58 | 430.83 / 415.12 | 0.61x / 1.78x | 0.08x / 0.33x | 441.0 / 439.7 / 452.0 |
| RobustScaler | 10,000 | 8 | normal | 0.32 | 2.05 | 0.43 | 0.13 | 0.20 | 0.14 | 0.58 / 0.46 | 6.47x / 1.51x | 1.34x / 1.06x | 1.8 / 0.8 / 1.5 |
| RobustScaler | 10,000 | 8 | lognormal, 10% null | 0.35 | 2.21 | 0.44 | 0.13 | 0.24 | 0.15 | 0.60 / 0.63 | 6.39x / 1.83x | 1.28x / 1.11x | 1.8 / 0.8 / 1.4 |
| RobustScaler | 10,000 | 64 | normal | 2.09 | 15.40 | 3.01 | 1.67 | 1.25 | 0.82 | 5.12 / 4.92 | 7.36x / 0.75x | 1.44x / 0.49x | 6.2 / 5.1 / 6.8 |
| RobustScaler | 10,000 | 64 | lognormal, 10% null | 2.32 | 15.87 | 2.72 | 1.68 | 1.33 | 0.83 | 5.30 / 6.25 | 6.84x / 0.79x | 1.17x / 0.49x | 6.2 / 5.7 / 6.6 |
| RobustScaler | 100,000 | 8 | normal | 2.46 | 15.43 | 2.89 | 1.33 | 2.10 | 0.34 | 4.07 / 3.42 | 6.28x / 1.58x | 1.18x / 0.25x | 7.3 / 7.8 / 8.3 |
| RobustScaler | 100,000 | 8 | lognormal, 10% null | 2.72 | 15.63 | 2.52 | 1.33 | 2.25 | 0.34 | 4.37 / 4.99 | 5.74x / 1.69x | 0.92x / 0.26x | 7.3 / 8.2 / 8.0 |
| RobustScaler | 100,000 | 64 | normal | 19.53 | 177.33 | 24.09 | 12.92 | 14.97 | 4.18 | 36.19 / 34.11 | 9.08x / 1.16x | 1.23x / 0.32x | 50.1 / 50.6 / 54.8 |
| RobustScaler | 100,000 | 64 | lognormal, 10% null | 21.91 | 183.95 | 22.10 | 12.72 | 17.27 | 4.19 | 39.88 / 45.76 | 8.40x / 1.36x | 1.01x / 0.33x | 48.8 / 49.3 / 53.0 |
| RobustScaler | 1,000,000 | 8 | normal | 33.96 | 204.26 | 32.39 | 13.77 | 28.64 | 4.95 | 47.25 / 31.54 | 6.01x / 2.08x | 0.95x / 0.36x | 62.3 / 62.1 / 70.0 |
| RobustScaler | 1,000,000 | 8 | lognormal, 10% null | 34.03 | 207.39 | 26.17 | 13.69 | 30.66 | 4.56 | 48.92 / 48.10 | 6.09x / 2.24x | 0.77x / 0.33x | 58.7 / 57.7 / 73.2 |
| RobustScaler | 1,000,000 | 64 | normal | 206.25 | 2119.65 | 255.20 | 115.03 | 192.18 | 40.90 | 357.29 / 281.22 | 10.28x / 1.67x | 1.24x / 0.36x | 489.8 / 489.3 / 501.4 |
| RobustScaler | 1,000,000 | 64 | lognormal, 10% null | 227.10 | 2181.67 | 209.30 | 117.85 | 215.82 | 40.84 | 380.50 / 422.31 | 9.61x / 1.83x | 0.92x / 0.35x | 441.2 / 439.8 / 459.4 |
| MaxAbsScaler | 10,000 | 8 | normal | 0.06 | 0.26 | 0.07 | 0.13 | 0.13 | 0.09 | 0.33 / 0.46 | 4.54x / 1.03x | 1.20x / 0.72x | 1.6 / 0.7 / 1.3 |
| MaxAbsScaler | 10,000 | 8 | lognormal, 10% null | 0.12 | 0.42 | 0.07 | 0.13 | 0.14 | 0.11 | 0.40 / 0.63 | 3.41x / 1.10x | 0.60x / 0.81x | 1.6 / 0.7 / 1.2 |
| MaxAbsScaler | 10,000 | 64 | normal | 0.41 | 1.10 | 0.31 | 1.48 | 1.05 | 0.45 | 3.01 / 4.60 | 2.68x / 0.71x | 0.76x / 0.31x | 6.0 / 5.0 / 6.0 |
| MaxAbsScaler | 10,000 | 64 | lognormal, 10% null | 0.98 | 1.35 | 0.37 | 1.56 | 1.12 | 0.48 | 3.77 / 6.28 | 1.38x / 0.72x | 0.38x / 0.31x | 6.0 / 5.5 / 5.9 |
| MaxAbsScaler | 100,000 | 8 | normal | 0.39 | 2.56 | 0.21 | 1.33 | 1.56 | 0.19 | 1.93 / 3.43 | 6.61x / 1.17x | 0.54x / 0.14x | 7.1 / 6.2 / 7.1 |
| MaxAbsScaler | 100,000 | 8 | lognormal, 10% null | 0.94 | 4.19 | 0.28 | 1.32 | 1.66 | 0.18 | 2.49 / 4.98 | 4.45x / 1.25x | 0.30x / 0.14x | 7.1 / 6.9 / 7.0 |
| MaxAbsScaler | 100,000 | 64 | normal | 3.10 | 13.61 | 2.33 | 13.27 | 12.37 | 3.51 | 19.48 / 33.21 | 4.38x / 0.93x | 0.75x / 0.26x | 49.9 / 48.9 / 52.6 |
| MaxAbsScaler | 100,000 | 64 | lognormal, 10% null | 8.77 | 16.80 | 2.61 | 13.07 | 14.18 | 3.20 | 24.31 / 45.78 | 1.92x / 1.08x | 0.30x / 0.24x | 48.5 / 47.4 / 51.0 |
| MaxAbsScaler | 1,000,000 | 8 | normal | 3.68 | 32.12 | 2.23 | 13.47 | 21.07 | 3.64 | 17.78 / 30.60 | 8.72x / 1.56x | 0.60x / 0.27x | 62.1 / 61.1 / 62.1 |
| MaxAbsScaler | 1,000,000 | 8 | lognormal, 10% null | 9.32 | 49.78 | 2.78 | 13.42 | 23.86 | 3.59 | 23.33 / 47.55 | 5.34x / 1.78x | 0.30x / 0.27x | 58.5 / 57.6 / 58.5 |
| MaxAbsScaler | 1,000,000 | 64 | normal | 29.73 | 165.92 | 17.86 | 114.06 | 159.95 | 32.56 | 172.94 / 283.65 | 5.58x / 1.40x | 0.60x / 0.29x | 489.6 / 488.4 / 493.0 |
| MaxAbsScaler | 1,000,000 | 64 | lognormal, 10% null | 78.39 | 210.21 | 22.90 | 113.55 | 184.32 | 32.77 | 224.46 / 414.37 | 2.68x / 1.62x | 0.29x / 0.29x | 440.9 / 439.7 / 444.2 |
| SimpleImputer(mean) | 10,000 | 8 | normal | 0.16 | 0.51 | 0.04 | 0.06 | 0.29 | 0.08 | 0.43 / 0.37 | 3.24x / 4.53x | 0.26x / 1.27x | 1.2 / 41.0 / 0.4 |
| SimpleImputer(mean) | 10,000 | 8 | lognormal, 10% null | 0.20 | 0.65 | 0.06 | 0.18 | 0.38 | 0.11 | 0.47 / 0.52 | 3.32x / 2.10x | 0.32x / 0.59x | 1.9 / 41.7 / 1.1 |
| SimpleImputer(mean) | 10,000 | 64 | normal | 1.19 | 1.78 | 0.13 | 0.34 | 2.42 | 0.42 | 4.26 / 3.29 | 1.49x / 7.16x | 0.11x / 1.24x | 1.3 / 46.9 / 0.5 |
| SimpleImputer(mean) | 10,000 | 64 | lognormal, 10% null | 1.49 | 3.37 | 0.21 | 2.35 | 3.37 | 0.57 | 4.23 / 5.05 | 2.26x / 1.44x | 0.14x / 0.24x | 6.3 / 51.1 / 5.9 |
| SimpleImputer(mean) | 100,000 | 8 | normal | 1.29 | 4.07 | 0.10 | 0.12 | 2.72 | 0.09 | 2.93 / 1.71 | 3.15x / 23.33x | 0.08x / 0.77x | 1.2 / 47.9 / 0.3 |
| SimpleImputer(mean) | 100,000 | 8 | lognormal, 10% null | 1.73 | 6.33 | 0.18 | 1.91 | 4.15 | 0.23 | 3.49 / 4.07 | 3.66x / 2.17x | 0.11x / 0.12x | 7.4 / 53.8 / 7.0 |
| SimpleImputer(mean) | 100,000 | 64 | normal | 10.21 | 19.32 | 0.86 | 1.09 | 26.72 | 0.40 | 26.67 / 17.50 | 1.89x / 24.51x | 0.08x / 0.37x | 1.3 / 102.0 / 0.5 |
| SimpleImputer(mean) | 100,000 | 64 | lognormal, 10% null | 13.60 | 36.22 | 1.41 | 18.24 | 41.12 | 4.10 | 30.42 / 39.67 | 2.66x / 2.25x | 0.10x / 0.22x | 48.8 / 143.6 / 51.7 |
| SimpleImputer(mean) | 1,000,000 | 8 | normal | 12.56 | 47.13 | 1.03 | 1.06 | 35.07 | 0.08 | 25.80 / 14.79 | 3.75x / 33.12x | 0.08x / 0.08x | 1.2 / 116.9 / 0.3 |
| SimpleImputer(mean) | 1,000,000 | 8 | lognormal, 10% null | 17.29 | 70.89 | 1.77 | 20.95 | 54.45 | 5.11 | 31.82 / 38.76 | 4.10x / 2.60x | 0.10x / 0.24x | 58.8 / 167.1 / 59.3 |
| SimpleImputer(mean) | 1,000,000 | 64 | normal | 100.00 | 227.83 | 9.33 | 9.55 | 341.37 | 0.40 | 246.74 / 151.58 | 2.28x / 35.73x | 0.09x / 0.04x | 1.3 / 651.2 / 0.5 |
| SimpleImputer(mean) | 1,000,000 | 64 | lognormal, 10% null | 136.70 | 403.82 | 13.38 | 173.56 | 491.12 | 40.40 | 289.75 / 341.91 | 2.95x / 2.83x | 0.10x / 0.23x | 441.3 / 1029.9 / 452.2 |
| Normalizer(l2) | 10,000 | 8 | normal | 0.02 | 0.08 | 0.00 | 0.32 | 0.27 | 0.20 | 0.30 / 0.64 | 3.39x / 0.83x | 0.00x / 0.61x | 1.9 / 0.8 / 2.0 |
| Normalizer(l2) | 10,000 | 8 | lognormal | 0.03 | 0.08 | 0.00 | 0.32 | 0.27 | 0.21 | 0.30 / 0.64 | 3.06x / 0.84x | 0.00x / 0.64x | 1.9 / 0.8 / 2.0 |
| Normalizer(l2) | 10,000 | 64 | normal | 0.10 | 0.17 | 0.00 | 2.82 | 1.54 | 0.89 | 2.67 / 5.66 | 1.80x / 0.55x | 0.00x / 0.31x | 6.3 / 5.1 / 6.7 |
| Normalizer(l2) | 10,000 | 64 | lognormal | 0.10 | 0.16 | 0.00 | 2.78 | 1.56 | 0.88 | 2.63 / 5.86 | 1.69x / 0.56x | 0.00x / 0.32x | 6.3 / 5.1 / 6.7 |
| Normalizer(l2) | 100,000 | 8 | normal | 0.02 | 0.20 | 0.00 | 3.14 | 2.50 | 0.59 | 1.58 / 5.24 | 8.04x / 0.80x | 0.00x / 0.19x | 8.5 / 7.7 / 9.0 |
| Normalizer(l2) | 100,000 | 8 | lognormal | 0.03 | 0.19 | 0.00 | 3.16 | 2.46 | 0.61 | 1.56 / 5.27 | 5.45x / 0.78x | 0.00x / 0.19x | 8.5 / 7.7 / 9.0 |
| Normalizer(l2) | 100,000 | 64 | normal | 0.10 | 3.29 | 0.00 | 24.32 | 16.70 | 7.86 | 16.74 / 45.86 | 31.97x / 0.69x | 0.00x / 0.32x | 51.3 / 50.4 / 72.2 |
| Normalizer(l2) | 100,000 | 64 | lognormal | 0.10 | 3.02 | 0.00 | 25.08 | 17.43 | 7.89 | 16.39 / 44.26 | 31.21x / 0.69x | 0.00x / 0.31x | 51.2 / 50.4 / 72.2 |
| Normalizer(l2) | 1,000,000 | 8 | normal | 0.03 | 7.60 | 0.00 | 32.21 | 35.63 | 11.30 | 13.69 / 49.66 | 292.19x / 1.11x | 0.00x / 0.35x | 77.2 / 76.3 / 100.8 |
| Normalizer(l2) | 1,000,000 | 8 | lognormal | 0.03 | 7.62 | 0.00 | 32.26 | 35.43 | 11.26 | 13.78 / 49.80 | 284.43x / 1.10x | 0.00x / 0.35x | 77.2 / 76.3 / 100.7 |
| Normalizer(l2) | 1,000,000 | 64 | normal | 0.10 | 64.17 | 0.00 | 225.06 | 243.27 | 78.53 | 140.66 / 395.33 | 642.31x / 1.08x | 0.00x / 0.35x | 504.7 / 503.6 / 524.0 |
| Normalizer(l2) | 1,000,000 | 64 | lognormal | 0.10 | 64.25 | 0.00 | 226.90 | 246.18 | 80.79 | 141.36 / 395.77 | 662.33x / 1.08x | 0.00x / 0.36x | 504.7 / 503.6 / 524.0 |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | normal | 46.75 | 60.71 | - | 1.22 | 1.42 | - | 46.71 / 1.55 | 1.30x / 1.16x | - / - | 1.9 / 1.5 / - |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | lognormal, 10% null | 42.00 | 163.52 | - | 1.40 | 1.91 | - | 53.47 / 1.92 | 3.89x / 1.37x | - / - | 2.0 / 2.7 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | normal | 463.77 | 335.77 | - | 13.21 | 12.46 | - | 488.07 / 15.67 | 0.72x / 0.94x | - / - | 7.6 / 14.0 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | lognormal, 10% null | 584.19 | 1690.78 | - | 14.92 | 16.42 | - | 601.64 / 18.67 | 2.89x / 1.10x | - / - | 7.6 / 25.8 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | normal | 4912.23 | 4932.62 | - | 127.43 | 217.70 | - | 4838.79 / 144.72 | 1.00x / 1.71x | - / - | 63.4 / 132.8 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | lognormal, 10% null | 5997.43 | 18259.90 | - | 147.88 | 263.03 | - | 6076.07 / 182.44 | 3.04x / 1.78x | - / - | 60.3 / 246.8 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | normal | 1.19 | 5.01 | - | 0.92 | 6.54 | - | 1.50 / 1.27 | 4.20x / 7.14x | - / - | 1.8 / 1.2 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | lognormal, 10% null | 1.15 | 4.77 | - | 0.96 | 6.15 | - | 1.46 / 1.48 | 4.14x / 6.39x | - / - | 1.8 / 1.2 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | normal | 9.46 | 38.56 | - | 8.22 | 53.50 | - | 12.15 / 11.04 | 4.08x / 6.51x | - / - | 6.7 / 6.0 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | lognormal, 10% null | 9.18 | 37.25 | - | 8.45 | 49.81 | - | 11.88 / 13.06 | 4.06x / 5.89x | - / - | 6.6 / 6.5 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | normal | 13.84 | 32.75 | - | 6.99 | 65.21 | - | 15.55 / 8.93 | 2.37x / 9.33x | - / - | 7.5 / 10.8 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | lognormal, 10% null | 13.05 | 30.76 | - | 7.39 | 61.29 | - | 14.95 / 11.39 | 2.36x / 8.30x | - / - | 7.4 / 10.4 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | normal | 109.41 | 303.98 | - | 57.88 | 641.06 | - | 131.06 / 81.92 | 2.78x / 11.07x | - / - | 51.5 / 54.1 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | lognormal, 10% null | 106.05 | 288.63 | - | 61.90 | 579.00 | - | 123.14 / 94.88 | 2.72x / 9.35x | - / - | 49.9 / 52.6 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | normal | 170.64 | 334.29 | - | 63.90 | 727.37 | - | 185.84 / 82.76 | 1.96x / 11.38x | - / - | 63.2 / 95.8 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | lognormal, 10% null | 161.31 | 318.11 | - | 67.83 | 684.08 | - | 176.90 / 105.46 | 1.97x / 10.09x | - / - | 59.7 / 89.2 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | normal | 1364.67 | 3019.14 | - | 529.75 | 6869.46 | - | 1549.00 / 708.82 | 2.21x / 12.97x | - / - | 491.2 / 523.4 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | lognormal, 10% null | 1284.61 | 2858.10 | - | 566.52 | 6376.38 | - | 1435.10 / 866.96 | 2.22x / 11.26x | - / - | 442.6 / 471.7 / - |
| VarianceThreshold(0) | 10,000 | 8 | normal | 0.48 | 0.82 | 0.08 | 0.04 | 0.10 | 0.03 | 0.74 / 0.33 | 1.70x / 2.84x | 0.16x / 0.94x | 1.2 / 0.9 / 0.2 |
| VarianceThreshold(0) | 10,000 | 8 | lognormal | 0.48 | 0.80 | 0.08 | 0.04 | 0.10 | 0.03 | 0.76 / 0.34 | 1.66x / 2.84x | 0.16x / 0.92x | 1.2 / 0.9 / 0.2 |
| VarianceThreshold(0) | 10,000 | 64 | normal | 3.92 | 2.55 | 0.43 | 0.22 | 1.03 | 0.11 | 7.00 / 3.54 | 0.65x / 4.69x | 0.11x / 0.52x | 1.3 / 6.2 / 0.3 |
| VarianceThreshold(0) | 10,000 | 64 | lognormal | 3.88 | 2.50 | 0.43 | 0.22 | 1.02 | 0.11 | 6.64 / 2.97 | 0.65x / 4.65x | 0.11x / 0.50x | 1.3 / 6.3 / 0.3 |
| VarianceThreshold(0) | 100,000 | 8 | normal | 5.64 | 7.60 | 0.43 | 0.04 | 1.16 | 0.04 | 7.29 / 1.65 | 1.35x / 30.09x | 0.08x / 0.91x | 2.4 / 7.8 / 0.2 |
| VarianceThreshold(0) | 100,000 | 8 | lognormal | 5.62 | 7.56 | 0.43 | 0.04 | 1.16 | 0.03 | 7.14 / 1.65 | 1.35x / 29.89x | 0.08x / 0.88x | 2.3 / 7.8 / 0.2 |
| VarianceThreshold(0) | 100,000 | 64 | normal | 44.79 | 30.56 | 3.27 | 0.22 | 25.59 | 0.11 | 60.95 / 16.57 | 0.68x / 115.67x | 0.07x / 0.50x | 2.4 / 61.1 / 0.3 |
| VarianceThreshold(0) | 100,000 | 64 | lognormal | 45.74 | 31.00 | 3.27 | 0.22 | 26.48 | 0.11 | 60.88 / 16.47 | 0.68x / 119.82x | 0.07x / 0.51x | 2.4 / 61.1 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 8 | normal | 63.68 | 86.95 | 3.98 | 0.04 | 16.26 | 0.04 | 78.30 / 14.22 | 1.37x / 399.40x | 0.06x / 0.87x | 9.6 / 76.4 / 0.2 |
| VarianceThreshold(0) | 1,000,000 | 8 | lognormal | 63.91 | 87.36 | 4.15 | 0.04 | 16.95 | 0.04 | 80.51 / 14.40 | 1.37x / 379.18x | 0.06x / 0.93x | 9.6 / 76.4 / 0.2 |
| VarianceThreshold(0) | 1,000,000 | 64 | normal | 497.03 | 355.06 | 32.50 | 0.23 | 329.90 | 0.12 | 654.63 / 143.66 | 0.71x / 1429.38x | 0.07x / 0.51x | 9.7 / 610.5 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 64 | lognormal | 495.83 | 356.46 | 32.50 | 0.23 | 328.61 | 0.12 | 655.40 / 142.89 | 0.72x / 1414.58x | 0.07x / 0.50x | 9.7 / 610.5 / 0.3 |
| PolynomialFeatures(degree=2) | 10,000 | 8 | normal | 0.03 | 0.09 | - | 1.67 | 1.60 | - | 0.32 / 2.27 | 2.58x / 0.96x | - / - | 4.3 / 4.3 / - |
| PolynomialFeatures(degree=2) | 10,000 | 8 | lognormal | 0.03 | 0.09 | - | 1.44 | 1.61 | - | 0.32 / 2.26 | 2.66x / 1.12x | - / - | 4.3 / 4.3 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | normal | 0.03 | 0.21 | - | 16.13 | 23.30 | - | 1.56 / 20.10 | 5.99x / 1.44x | - / - | 30.4 / 40.7 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | lognormal | 0.04 | 0.21 | - | 16.32 | 23.32 | - | 1.54 / 20.46 | 5.65x / 1.43x | - / - | 30.4 / 40.7 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | normal | 0.04 | 7.62 | - | 160.20 | 336.26 | - | 14.03 / 195.20 | 202.08x / 2.10x | - / - | 284.0 / 404.6 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | lognormal | 0.04 | 7.66 | - | 163.59 | 344.22 | - | 13.98 / 193.70 | 200.13x / 2.10x | - / - | 284.1 / 404.6 / - |
| OneHotEncoder | 10,000 | 8 | category | 0.56 | 1.49 | 0.76 | 8.09 | 6.76 | 4.16 | - / - | 2.65x / 0.84x | 1.36x / 0.51x | 5.1 / 5.9 / 10.7 |
| OneHotEncoder | 100,000 | 8 | category | 4.78 | 13.37 | 5.14 | 67.71 | 69.10 | 23.57 | - / - | 2.80x / 1.02x | 1.08x / 0.35x | 41.9 / 61.3 / 53.3 |
| OneHotEncoder | 1,000,000 | 8 | category | 48.19 | 138.97 | 49.83 | 694.43 | 754.56 | 217.20 | - / - | 2.88x / 1.09x | 1.03x / 0.31x | 401.0 / 598.4 / 414.3 |

#### Conversion overhead (featrs Python layer)

Best time in milliseconds for the first workload with normal data at each shape. Output conversion costs can vary with the number of output columns.

| rows | features | Polars↔Rust round trip | NumPy→Polars | pandas→Polars | Polars→NumPy | Polars→pandas |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 8 | 0.030 | 0.249 | 0.827 | 0.018 | 0.459 |
| 10,000 | 64 | 0.192 | 2.527 | 3.235 | 0.098 | 2.700 |
| 100,000 | 8 | 0.029 | 1.504 | 0.895 | 0.102 | 2.900 |
| 100,000 | 64 | 0.200 | 15.895 | 6.462 | 2.365 | 22.852 |
| 1,000,000 | 8 | 0.031 | 13.413 | 5.252 | 2.179 | 27.030 |
| 1,000,000 | 64 | 0.204 | 145.540 | 48.368 | 18.660 | 226.965 |

### 16 threads per library

featrs 0.7.1, polars 2.2.0, numpy 2.5.5, scikit-learn 1.10.0, CPython 3.13.15. AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD (16 logical CPUs), Windows-11-10.0.26200-SP0.

Times are the best of several runs, in milliseconds. featrs and Polars take a Polars frame. Scikit-learn takes the same data as a NumPy array. *featrs (NumPy)* includes input conversion for both phases and output conversion for transform. Speed-up columns are *other / featrs* on Polars input (above 1 means featrs is faster). Peak memory is the growth of peak RSS (peak working set on Windows) during one fit + transform, in MiB.

| workload | rows | features | data | featrs fit | sklearn fit | polars fit | featrs transform | sklearn transform | polars transform | featrs (NumPy) fit / transform | vs sklearn (fit / transform) | vs polars (fit / transform) | peak MiB featrs / sklearn / polars |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| StandardScaler | 10,000 | 8 | normal | 0.14 | 0.63 | 0.10 | 0.13 | 0.20 | 0.18 | 0.43 / 0.54 | 4.52x / 1.57x | 0.71x / 1.36x | 3.3 / 1.0 / 2.5 |
| StandardScaler | 10,000 | 8 | lognormal, 10% null | 0.15 | 1.09 | 0.14 | 0.13 | 0.20 | 0.18 | 0.46 / 0.58 | 7.05x / 1.51x | 0.89x / 1.39x | 3.7 / 1.6 / 2.2 |
| StandardScaler | 10,000 | 64 | normal | 0.30 | 2.53 | 0.23 | 1.50 | 1.29 | 0.65 | 2.97 / 4.29 | 8.45x / 0.86x | 0.78x / 0.43x | 7.4 / 5.6 / 7.9 |
| StandardScaler | 10,000 | 64 | lognormal, 10% null | 0.38 | 8.03 | 0.30 | 1.68 | 1.38 | 0.65 | 3.01 / 4.51 | 20.97x / 0.82x | 0.78x / 0.39x | 8.0 / 11.0 / 7.8 |
| StandardScaler | 100,000 | 8 | normal | 0.32 | 5.91 | 0.20 | 1.28 | 2.14 | 0.24 | 1.91 / 3.35 | 18.27x / 1.67x | 0.61x / 0.19x | 8.8 / 7.1 / 13.9 |
| StandardScaler | 100,000 | 8 | lognormal, 10% null | 0.80 | 12.67 | 0.31 | 1.46 | 2.21 | 0.20 | 2.47 / 3.58 | 15.85x / 1.51x | 0.38x / 0.14x | 9.5 / 13.9 / 13.9 |
| StandardScaler | 100,000 | 64 | normal | 1.69 | 29.21 | 1.25 | 12.79 | 15.95 | 3.68 | 18.54 / 33.45 | 17.32x / 1.25x | 0.74x / 0.29x | 51.4 / 55.0 / 60.4 |
| StandardScaler | 100,000 | 64 | lognormal, 10% null | 3.34 | 92.32 | 1.54 | 12.67 | 17.41 | 3.85 | 18.85 / 33.50 | 27.60x / 1.37x | 0.46x / 0.30x | 52.8 / 110.0 / 61.8 |
| StandardScaler | 1,000,000 | 8 | normal | 3.25 | 68.07 | 1.71 | 13.10 | 27.18 | 6.49 | 17.23 / 30.59 | 20.95x / 2.08x | 0.53x / 0.50x | 63.4 / 68.8 / 123.8 |
| StandardScaler | 1,000,000 | 8 | lognormal, 10% null | 7.46 | 145.51 | 2.14 | 13.25 | 30.87 | 6.39 | 22.14 / 34.42 | 19.50x / 2.33x | 0.29x / 0.48x | 66.2 / 137.4 / 123.6 |
| StandardScaler | 1,000,000 | 64 | normal | 26.71 | 334.20 | 17.68 | 114.29 | 192.42 | 56.50 | 174.77 / 283.90 | 12.51x / 1.68x | 0.66x / 0.49x | 491.1 / 549.4 / 569.7 |
| StandardScaler | 1,000,000 | 64 | lognormal, 10% null | 57.59 | 961.20 | 18.24 | 113.14 | 215.06 | 56.96 | 206.96 / 309.46 | 16.69x / 1.90x | 0.32x / 0.50x | 448.1 / 1055.4 / 566.2 |
| MinMaxScaler | 10,000 | 8 | normal | 0.07 | 0.41 | 0.09 | 0.13 | 0.17 | 0.17 | 0.38 / 0.50 | 5.79x / 1.29x | 1.30x / 1.23x | 1.7 / 0.9 / 2.4 |
| MinMaxScaler | 10,000 | 8 | lognormal, 10% null | 0.36 | 0.74 | 0.10 | 0.13 | 0.18 | 0.17 | 0.69 / 0.59 | 2.05x / 1.38x | 0.27x / 1.30x | 1.8 / 0.7 / 2.2 |
| MinMaxScaler | 10,000 | 64 | normal | 0.53 | 0.60 | 0.21 | 1.54 | 1.30 | 0.73 | 3.47 / 5.01 | 1.12x / 0.84x | 0.39x / 0.47x | 6.0 / 5.0 / 8.0 |
| MinMaxScaler | 10,000 | 64 | lognormal, 10% null | 2.94 | 1.18 | 0.22 | 1.78 | 1.29 | 0.64 | 5.60 / 4.91 | 0.40x / 0.73x | 0.07x / 0.36x | 6.0 / 5.5 / 7.8 |
| MinMaxScaler | 100,000 | 8 | normal | 0.53 | 3.25 | 0.11 | 1.31 | 2.08 | 0.24 | 2.12 / 3.24 | 6.08x / 1.59x | 0.20x / 0.18x | 7.3 / 6.4 / 14.1 |
| MinMaxScaler | 100,000 | 8 | lognormal, 10% null | 3.53 | 6.40 | 0.13 | 1.37 | 2.14 | 0.23 | 5.10 / 3.70 | 1.81x / 1.56x | 0.04x / 0.17x | 7.2 / 7.1 / 13.7 |
| MinMaxScaler | 100,000 | 64 | normal | 4.31 | 7.29 | 1.34 | 13.01 | 15.19 | 3.87 | 20.63 / 32.89 | 1.69x / 1.17x | 0.31x / 0.30x | 49.9 / 48.9 / 61.0 |
| MinMaxScaler | 100,000 | 64 | lognormal, 10% null | 28.42 | 13.43 | 1.26 | 12.75 | 17.11 | 3.70 | 45.38 / 34.82 | 0.47x / 1.34x | 0.04x / 0.29x | 50.0 / 48.9 / 61.6 |
| MinMaxScaler | 1,000,000 | 8 | normal | 5.32 | 37.53 | 1.46 | 13.12 | 27.57 | 6.52 | 19.03 / 30.40 | 7.05x / 2.10x | 0.27x / 0.50x | 62.1 / 61.1 / 123.8 |
| MinMaxScaler | 1,000,000 | 8 | lognormal, 10% null | 34.96 | 71.11 | 1.41 | 13.91 | 30.63 | 6.79 | 50.11 / 35.52 | 2.03x / 2.20x | 0.04x / 0.49x | 62.1 / 61.2 / 123.6 |
| MinMaxScaler | 1,000,000 | 64 | normal | 42.20 | 113.32 | 17.01 | 114.79 | 193.23 | 56.86 | 184.70 / 280.15 | 2.68x / 1.68x | 0.40x / 0.50x | 489.6 / 488.4 / 596.2 |
| MinMaxScaler | 1,000,000 | 64 | lognormal, 10% null | 280.66 | 168.69 | 15.36 | 116.16 | 215.00 | 57.18 | 435.34 / 310.15 | 0.60x / 1.85x | 0.05x / 0.49x | 446.5 / 445.1 / 551.3 |
| RobustScaler | 10,000 | 8 | normal | 0.16 | 2.06 | 0.25 | 0.13 | 0.18 | 0.18 | 0.47 / 0.52 | 13.18x / 1.39x | 1.62x / 1.38x | 3.3 / 1.1 / 4.3 |
| RobustScaler | 10,000 | 8 | lognormal, 10% null | 0.17 | 2.14 | 0.24 | 0.13 | 0.19 | 0.20 | 0.46 / 0.59 | 12.73x / 1.43x | 1.41x / 1.48x | 3.3 / 0.9 / 3.8 |
| RobustScaler | 10,000 | 64 | normal | 0.43 | 15.31 | 0.91 | 1.57 | 1.23 | 0.66 | 3.05 / 4.34 | 35.86x / 0.78x | 2.12x / 0.42x | 7.4 / 5.2 / 8.3 |
| RobustScaler | 10,000 | 64 | lognormal, 10% null | 0.46 | 15.76 | 0.86 | 1.61 | 1.29 | 0.66 | 3.10 / 4.57 | 34.32x / 0.80x | 1.87x / 0.41x | 7.5 / 6.0 / 8.3 |
| RobustScaler | 100,000 | 8 | normal | 0.83 | 15.33 | 0.52 | 1.26 | 2.09 | 0.24 | 2.44 / 3.07 | 18.50x / 1.66x | 0.63x / 0.19x | 9.7 / 7.8 / 18.8 |
| RobustScaler | 100,000 | 8 | lognormal, 10% null | 0.85 | 15.67 | 0.74 | 1.37 | 2.20 | 0.23 | 2.51 / 3.75 | 18.51x / 1.60x | 0.88x / 0.17x | 8.8 / 8.3 / 18.0 |
| RobustScaler | 100,000 | 64 | normal | 3.79 | 177.78 | 3.63 | 12.50 | 15.09 | 3.74 | 20.30 / 33.19 | 46.88x / 1.21x | 0.96x / 0.30x | 51.5 / 50.6 / 73.8 |
| RobustScaler | 100,000 | 64 | lognormal, 10% null | 3.78 | 183.91 | 5.66 | 12.49 | 17.83 | 3.88 | 21.42 / 36.00 | 48.71x / 1.43x | 1.50x / 0.31x | 51.7 / 50.7 / 73.0 |
| RobustScaler | 1,000,000 | 8 | normal | 14.74 | 197.81 | 4.41 | 14.29 | 27.91 | 6.63 | 28.23 / 31.18 | 13.42x / 1.95x | 0.30x / 0.46x | 63.5 / 62.1 / 143.3 |
| RobustScaler | 1,000,000 | 8 | lognormal, 10% null | 11.62 | 206.07 | 5.57 | 13.75 | 31.03 | 6.52 | 26.71 / 35.19 | 17.73x / 2.26x | 0.48x / 0.47x | 63.6 / 62.2 / 138.3 |
| RobustScaler | 1,000,000 | 64 | normal | 120.53 | 2106.68 | 38.13 | 113.66 | 192.90 | 57.12 | 279.96 / 291.98 | 17.48x / 1.70x | 0.32x / 0.50x | 491.1 / 489.3 / 634.1 |
| RobustScaler | 1,000,000 | 64 | lognormal, 10% null | 110.41 | 2248.35 | 41.60 | 117.66 | 219.77 | 56.43 | 269.44 / 311.97 | 20.36x / 1.87x | 0.38x / 0.48x | 447.9 / 446.3 / 593.6 |
| MaxAbsScaler | 10,000 | 8 | normal | 0.06 | 0.26 | 0.10 | 0.13 | 0.15 | 0.14 | 0.36 / 0.53 | 4.64x / 1.16x | 1.69x / 1.06x | 1.8 / 1.0 / 2.3 |
| MaxAbsScaler | 10,000 | 8 | lognormal, 10% null | 0.12 | 0.44 | 0.10 | 0.14 | 0.15 | 0.12 | 0.41 / 0.59 | 3.53x / 1.11x | 0.81x / 0.85x | 1.7 / 1.0 / 2.1 |
| MaxAbsScaler | 10,000 | 64 | normal | 0.40 | 1.03 | 0.22 | 1.53 | 1.03 | 0.40 | 2.97 / 4.41 | 2.55x / 0.67x | 0.56x / 0.26x | 6.0 / 5.0 / 6.1 |
| MaxAbsScaler | 10,000 | 64 | lognormal, 10% null | 0.98 | 1.32 | 0.29 | 1.57 | 1.15 | 0.42 | 3.51 / 4.74 | 1.35x / 0.74x | 0.30x / 0.27x | 6.0 / 5.5 / 5.8 |
| MaxAbsScaler | 100,000 | 8 | normal | 0.38 | 2.47 | 0.16 | 1.29 | 1.43 | 0.16 | 1.77 / 2.90 | 6.42x / 1.11x | 0.42x / 0.12x | 7.2 / 6.4 / 14.6 |
| MaxAbsScaler | 100,000 | 8 | lognormal, 10% null | 1.10 | 4.12 | 0.17 | 1.27 | 1.49 | 0.17 | 2.35 / 3.44 | 3.76x / 1.17x | 0.16x / 0.13x | 7.1 / 7.1 / 14.3 |
| MaxAbsScaler | 100,000 | 64 | normal | 3.09 | 12.35 | 1.15 | 12.94 | 12.04 | 2.80 | 19.50 / 33.09 | 4.00x / 0.93x | 0.37x / 0.22x | 49.9 / 48.9 / 56.7 |
| MaxAbsScaler | 100,000 | 64 | lognormal, 10% null | 8.14 | 16.89 | 1.14 | 12.40 | 14.29 | 2.87 | 24.08 / 34.56 | 2.07x / 1.15x | 0.14x / 0.23x | 50.0 / 48.9 / 54.5 |
| MaxAbsScaler | 1,000,000 | 8 | normal | 3.83 | 33.55 | 3.80 | 14.87 | 21.97 | 2.97 | 17.38 / 30.64 | 8.75x / 1.48x | 0.99x / 0.20x | 62.1 / 61.1 / 107.9 |
| MaxAbsScaler | 1,000,000 | 8 | lognormal, 10% null | 10.11 | 51.01 | 4.12 | 13.97 | 24.15 | 3.16 | 23.10 / 34.68 | 5.05x / 1.73x | 0.41x / 0.23x | 62.1 / 61.1 / 70.4 |
| MaxAbsScaler | 1,000,000 | 64 | normal | 30.24 | 166.65 | 36.07 | 115.96 | 160.49 | 28.86 | 172.03 / 278.26 | 5.51x / 1.38x | 1.19x / 0.25x | 489.6 / 488.4 / 503.3 |
| MaxAbsScaler | 1,000,000 | 64 | lognormal, 10% null | 74.45 | 205.83 | 35.98 | 115.49 | 182.94 | 28.72 | 229.71 / 309.04 | 2.76x / 1.58x | 0.48x / 0.25x | 446.2 / 445.3 / 468.1 |
| SimpleImputer(mean) | 10,000 | 8 | normal | 0.11 | 0.52 | 0.08 | 0.10 | 0.29 | 0.13 | 0.41 / 0.44 | 4.98x / 2.81x | 0.79x / 1.28x | 2.5 / 42.1 / 0.7 |
| SimpleImputer(mean) | 10,000 | 8 | lognormal, 10% null | 0.12 | 0.66 | 0.08 | 0.14 | 0.39 | 0.15 | 0.43 / 0.51 | 5.42x / 2.79x | 0.63x / 1.07x | 3.2 / 42.4 / 1.6 |
| SimpleImputer(mean) | 10,000 | 64 | normal | 0.31 | 1.62 | 0.14 | 0.31 | 2.30 | 0.42 | 2.85 / 2.90 | 5.22x / 7.38x | 0.45x / 1.34x | 2.7 / 47.2 / 0.4 |
| SimpleImputer(mean) | 10,000 | 64 | lognormal, 10% null | 0.33 | 3.11 | 0.16 | 0.85 | 3.06 | 0.47 | 3.02 / 3.86 | 9.40x / 3.60x | 0.47x / 0.55x | 7.6 / 51.3 / 6.2 |
| SimpleImputer(mean) | 100,000 | 8 | normal | 0.39 | 4.09 | 0.12 | 0.14 | 2.70 | 0.13 | 1.76 / 1.54 | 10.39x / 19.29x | 0.31x / 0.89x | 2.6 / 49.3 / 0.6 |
| SimpleImputer(mean) | 100,000 | 8 | lognormal, 10% null | 0.44 | 5.88 | 0.13 | 0.63 | 3.87 | 0.20 | 1.71 / 2.22 | 13.28x / 6.12x | 0.30x / 0.31x | 8.7 / 54.1 / 7.2 |
| SimpleImputer(mean) | 100,000 | 64 | normal | 1.73 | 20.16 | 0.73 | 1.06 | 28.08 | 0.46 | 18.77 / 17.58 | 11.67x / 26.43x | 0.42x / 0.43x | 2.6 / 102.1 / 0.5 |
| SimpleImputer(mean) | 100,000 | 64 | lognormal, 10% null | 1.76 | 36.52 | 0.72 | 6.31 | 42.00 | 2.91 | 18.11 / 26.09 | 20.74x / 6.66x | 0.41x / 0.46x | 51.5 / 144.8 / 52.5 |
| SimpleImputer(mean) | 1,000,000 | 8 | normal | 2.32 | 48.05 | 0.87 | 0.83 | 35.23 | 0.15 | 16.10 / 14.60 | 20.68x / 42.20x | 0.38x / 0.18x | 2.5 / 117.6 / 0.4 |
| SimpleImputer(mean) | 1,000,000 | 8 | lognormal, 10% null | 3.62 | 69.38 | 0.90 | 8.20 | 53.50 | 3.49 | 15.91 / 25.06 | 19.19x / 6.52x | 0.25x / 0.43x | 63.6 / 170.8 / 63.0 |
| SimpleImputer(mean) | 1,000,000 | 64 | normal | 14.55 | 226.10 | 9.29 | 9.29 | 338.43 | 0.47 | 155.57 / 150.42 | 15.53x / 36.42x | 0.64x / 0.05x | 2.6 / 651.3 / 0.5 |
| SimpleImputer(mean) | 1,000,000 | 64 | lognormal, 10% null | 15.28 | 404.65 | 9.60 | 73.22 | 489.09 | 29.50 | 157.48 / 237.09 | 26.48x / 6.68x | 0.63x / 0.40x | 448.1 / 1035.2 / 457.6 |
| Normalizer(l2) | 10,000 | 8 | normal | 0.02 | 0.08 | 0.00 | 0.23 | 0.29 | 0.30 | 0.34 / 0.62 | 3.35x / 1.26x | 0.00x / 1.28x | 3.2 / 1.1 / 3.4 |
| Normalizer(l2) | 10,000 | 8 | lognormal | 0.03 | 0.08 | 0.00 | 0.26 | 0.28 | 0.27 | 0.34 / 0.62 | 3.04x / 1.08x | 0.01x / 1.04x | 3.4 / 1.0 / 3.1 |
| Normalizer(l2) | 10,000 | 64 | normal | 0.10 | 0.17 | 0.00 | 1.12 | 1.49 | 0.61 | 2.56 / 4.00 | 1.68x / 1.33x | 0.00x / 0.54x | 7.6 / 5.1 / 10.7 |
| Normalizer(l2) | 10,000 | 64 | lognormal | 0.10 | 0.18 | 0.00 | 1.13 | 1.46 | 0.65 | 2.82 / 4.51 | 1.83x / 1.30x | 0.00x / 0.58x | 7.5 / 5.1 / 10.9 |
| Normalizer(l2) | 100,000 | 8 | normal | 0.03 | 0.20 | 0.00 | 1.46 | 2.58 | 0.50 | 1.58 / 3.54 | 7.58x / 1.77x | 0.00x / 0.34x | 9.8 / 7.9 / 13.0 |
| Normalizer(l2) | 100,000 | 8 | lognormal | 0.03 | 0.20 | 0.00 | 1.44 | 2.42 | 0.52 | 1.43 / 2.94 | 7.70x / 1.68x | 0.00x / 0.36x | 9.8 / 7.8 / 13.8 |
| Normalizer(l2) | 100,000 | 64 | normal | 0.10 | 2.72 | 0.00 | 6.89 | 16.59 | 8.51 | 16.36 / 26.81 | 27.54x / 2.41x | 0.00x / 1.23x | 52.5 / 50.4 / 78.9 |
| Normalizer(l2) | 100,000 | 64 | lognormal | 0.16 | 2.68 | 0.00 | 6.68 | 16.94 | 8.15 | 16.50 / 26.49 | 17.04x / 2.54x | 0.00x / 1.22x | 53.3 / 50.4 / 85.8 |
| Normalizer(l2) | 1,000,000 | 8 | normal | 0.03 | 6.70 | 0.00 | 12.18 | 35.70 | 10.62 | 12.70 / 29.78 | 220.30x / 2.93x | 0.00x / 0.87x | 78.4 / 76.3 / 94.3 |
| Normalizer(l2) | 1,000,000 | 8 | lognormal | 0.03 | 6.62 | 0.00 | 12.49 | 35.53 | 10.67 | 12.86 / 29.37 | 224.45x / 2.84x | 0.00x / 0.85x | 78.3 / 76.3 / 97.9 |
| Normalizer(l2) | 1,000,000 | 64 | normal | 0.10 | 63.41 | 0.00 | 62.16 | 239.13 | 90.24 | 142.40 / 229.38 | 609.11x / 3.85x | 0.00x / 1.45x | 506.1 / 503.6 / 749.5 |
| Normalizer(l2) | 1,000,000 | 64 | lognormal | 0.11 | 63.38 | 0.00 | 61.76 | 239.48 | 89.94 | 139.64 / 223.18 | 595.68x / 3.88x | 0.00x / 1.46x | 506.1 / 503.6 / 773.9 |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | normal | 8.49 | 61.25 | - | 1.23 | 1.46 | - | 8.41 / 1.65 | 7.21x / 1.18x | - / - | 4.4 / 1.8 / - |
| PowerTransformer(yeo-johnson) | 10,000 | 8 | lognormal, 10% null | 9.26 | 164.49 | - | 1.41 | 1.90 | - | 9.30 / 1.89 | 17.77x / 1.34x | - / - | 5.0 / 2.9 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | normal | 62.01 | 293.64 | - | 12.81 | 12.03 | - | 70.26 / 15.13 | 4.74x / 0.94x | - / - | 15.6 / 13.4 / - |
| PowerTransformer(yeo-johnson) | 100,000 | 8 | lognormal, 10% null | 71.31 | 1755.48 | - | 15.12 | 16.43 | - | 70.85 / 17.81 | 24.62x / 1.09x | - / - | 21.4 / 26.0 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | normal | 667.38 | 4993.60 | - | 130.72 | 211.35 | - | 682.43 / 147.10 | 7.48x / 1.62x | - / - | 126.7 / 131.7 / - |
| PowerTransformer(yeo-johnson) | 1,000,000 | 8 | lognormal, 10% null | 683.45 | 18642.19 | - | 148.80 | 261.03 | - | 710.05 / 169.50 | 27.28x / 1.75x | - / - | 168.6 / 250.3 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | normal | 1.21 | 5.13 | - | 0.93 | 6.57 | - | 1.51 / 1.33 | 4.22x / 7.07x | - / - | 1.9 / 1.5 / - |
| QuantileTransformer(uniform) | 10,000 | 8 | lognormal, 10% null | 1.16 | 4.89 | - | 0.98 | 6.16 | - | 1.50 / 1.44 | 4.23x / 6.28x | - / - | 2.1 / 1.5 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | normal | 9.57 | 39.18 | - | 8.02 | 53.36 | - | 12.28 / 10.64 | 4.09x / 6.65x | - / - | 6.6 / 6.1 / - |
| QuantileTransformer(uniform) | 10,000 | 64 | lognormal, 10% null | 9.26 | 37.79 | - | 8.56 | 49.99 | - | 12.18 / 11.74 | 4.08x / 5.84x | - / - | 6.7 / 6.5 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | normal | 13.86 | 32.80 | - | 2.69 | 63.16 | - | 15.60 / 4.85 | 2.37x / 23.49x | - / - | 8.9 / 10.9 / - |
| QuantileTransformer(uniform) | 100,000 | 8 | lognormal, 10% null | 13.00 | 30.73 | - | 2.57 | 60.68 | - | 15.00 / 5.44 | 2.36x / 23.58x | - / - | 8.9 / 10.6 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | normal | 111.14 | 296.89 | - | 23.43 | 616.25 | - | 130.24 / 50.94 | 2.67x / 26.30x | - / - | 52.1 / 54.5 / - |
| QuantileTransformer(uniform) | 100,000 | 64 | lognormal, 10% null | 105.38 | 283.23 | - | 24.41 | 578.62 | - | 123.85 / 51.90 | 2.69x / 23.70x | - / - | 52.2 / 54.2 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | normal | 173.13 | 329.14 | - | 11.89 | 729.22 | - | 188.74 / 29.12 | 1.90x / 61.34x | - / - | 63.6 / 96.5 / - |
| QuantileTransformer(uniform) | 1,000,000 | 8 | lognormal, 10% null | 161.24 | 312.09 | - | 12.06 | 661.19 | - | 181.13 / 32.98 | 1.94x / 54.82x | - / - | 63.6 / 93.6 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | normal | 1417.99 | 3019.75 | - | 97.86 | 6912.18 | - | 1556.29 / 254.99 | 2.13x / 70.63x | - / - | 491.7 / 523.8 / - |
| QuantileTransformer(uniform) | 1,000,000 | 64 | lognormal, 10% null | 1330.96 | 2875.16 | - | 98.70 | 6424.11 | - | 1473.01 / 283.31 | 2.16x / 65.09x | - / - | 448.5 / 477.7 / - |
| VarianceThreshold(0) | 10,000 | 8 | normal | 0.49 | 0.81 | 0.10 | 0.04 | 0.11 | 0.08 | 0.81 / 0.37 | 1.65x / 2.83x | 0.21x / 2.17x | 1.4 / 1.1 / 0.5 |
| VarianceThreshold(0) | 10,000 | 8 | lognormal | 0.49 | 0.81 | 0.11 | 0.04 | 0.10 | 0.10 | 0.79 / 0.37 | 1.66x / 2.73x | 0.23x / 2.58x | 1.4 / 1.1 / 0.4 |
| VarianceThreshold(0) | 10,000 | 64 | normal | 3.83 | 2.50 | 0.18 | 0.23 | 1.01 | 0.14 | 6.46 / 2.80 | 0.65x / 4.47x | 0.05x / 0.64x | 1.3 / 6.2 / 0.3 |
| VarianceThreshold(0) | 10,000 | 64 | lognormal | 3.84 | 2.57 | 0.19 | 0.23 | 1.02 | 0.17 | 6.49 / 3.04 | 0.67x / 4.48x | 0.05x / 0.73x | 1.4 / 6.2 / 0.3 |
| VarianceThreshold(0) | 100,000 | 8 | normal | 5.58 | 7.55 | 0.17 | 0.04 | 1.15 | 0.08 | 7.26 / 1.62 | 1.35x / 27.83x | 0.03x / 1.82x | 2.6 / 8.0 / 0.4 |
| VarianceThreshold(0) | 100,000 | 8 | lognormal | 5.52 | 7.62 | 0.19 | 0.04 | 1.14 | 0.08 | 7.36 / 1.62 | 1.38x / 27.28x | 0.03x / 1.86x | 2.6 / 7.9 / 0.3 |
| VarianceThreshold(0) | 100,000 | 64 | normal | 45.04 | 33.29 | 0.75 | 0.22 | 26.68 | 0.17 | 61.59 / 16.71 | 0.74x / 120.02x | 0.02x / 0.75x | 2.5 / 61.1 / 0.3 |
| VarianceThreshold(0) | 100,000 | 64 | lognormal | 45.29 | 30.83 | 0.75 | 0.23 | 26.37 | 0.17 | 61.52 / 15.96 | 0.68x / 115.27x | 0.02x / 0.75x | 2.5 / 61.1 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 8 | normal | 64.12 | 87.28 | 1.09 | 0.04 | 16.59 | 0.09 | 77.73 / 13.41 | 1.36x / 411.76x | 0.02x / 2.29x | 9.6 / 76.4 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 8 | lognormal | 63.61 | 86.87 | 1.16 | 0.04 | 16.61 | 0.08 | 77.51 / 13.79 | 1.37x / 402.30x | 0.02x / 2.02x | 9.6 / 76.4 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 64 | normal | 511.47 | 344.27 | 9.45 | 0.26 | 322.01 | 0.17 | 679.25 / 141.60 | 0.67x / 1246.16x | 0.02x / 0.66x | 9.7 / 610.4 / 0.3 |
| VarianceThreshold(0) | 1,000,000 | 64 | lognormal | 516.40 | 343.69 | 9.43 | 0.23 | 321.29 | 0.17 | 657.39 / 135.42 | 0.67x / 1407.93x | 0.02x / 0.77x | 9.7 / 610.4 / 0.3 |
| PolynomialFeatures(degree=2) | 10,000 | 8 | normal | 0.04 | 0.09 | - | 0.45 | 1.62 | - | 0.37 / 0.84 | 1.97x / 3.60x | - / - | 5.7 / 4.3 / - |
| PolynomialFeatures(degree=2) | 10,000 | 8 | lognormal | 0.05 | 0.09 | - | 0.44 | 1.67 | - | 0.35 / 0.82 | 1.88x / 3.76x | - / - | 5.5 / 4.4 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | normal | 0.04 | 0.21 | - | 4.26 | 23.61 | - | 1.67 / 8.07 | 5.67x / 5.54x | - / - | 31.2 / 40.8 / - |
| PolynomialFeatures(degree=2) | 100,000 | 8 | lognormal | 0.04 | 0.21 | - | 4.04 | 23.12 | - | 1.65 / 7.66 | 5.56x / 5.72x | - / - | 31.3 / 40.8 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | normal | 0.04 | 7.59 | - | 38.06 | 329.87 | - | 13.59 / 66.08 | 205.83x / 8.67x | - / - | 286.0 / 404.6 / - |
| PolynomialFeatures(degree=2) | 1,000,000 | 8 | lognormal | 0.04 | 7.76 | - | 37.85 | 333.99 | - | 13.47 / 67.19 | 209.82x / 8.83x | - / - | 286.1 / 404.6 / - |
| OneHotEncoder | 10,000 | 8 | category | 0.21 | 1.43 | 0.98 | 8.31 | 6.96 | 2.37 | - / - | 6.87x / 0.84x | 4.70x / 0.29x | 6.4 / 6.2 / 13.6 |
| OneHotEncoder | 100,000 | 8 | category | 1.16 | 13.47 | 5.40 | 67.33 | 67.78 | 7.04 | - / - | 11.63x / 1.01x | 4.66x / 0.10x | 43.0 / 61.5 / 57.1 |
| OneHotEncoder | 1,000,000 | 8 | category | 10.70 | 139.22 | 52.20 | 699.33 | 751.65 | 76.29 | - / - | 13.01x / 1.07x | 4.88x / 0.11x | 402.1 / 598.6 / 422.3 |

#### Conversion overhead (featrs Python layer)

Best time in milliseconds for the first workload with normal data at each shape. Output conversion costs can vary with the number of output columns.

| rows | features | Polars↔Rust round trip | NumPy→Polars | pandas→Polars | Polars→NumPy | Polars→pandas |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 8 | 0.029 | 0.283 | 1.164 | 0.011 | 0.232 |
| 10,000 | 64 | 0.199 | 2.436 | 4.605 | 0.030 | 0.724 |
| 100,000 | 8 | 0.030 | 1.411 | 1.260 | 0.065 | 0.551 |
| 100,000 | 64 | 0.204 | 15.964 | 6.353 | 2.087 | 3.250 |
| 1,000,000 | 8 | 0.030 | 12.649 | 3.191 | 2.087 | 3.987 |
| 1,000,000 | 64 | 0.204 | 143.716 | 22.707 | 18.478 | 29.819 |
