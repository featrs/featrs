# featrs

Feature engineering transformers for Python, implemented in Rust on
[Polars](https://pola.rs), with scikit-learn's estimator API.

Every class wraps the Rust implementation from the
[`featrs`](https://crates.io/crates/featrs) crate; Python only converts data,
parameters, errors and pickled state. The classes work in scikit-learn
`Pipeline`s, `ColumnTransformer`s, `clone` and cross-validation. They take
Polars, pandas, NumPy or Arrow input and return the same container type by
default.

```bash
pip install featrs               # polars + numpy
pip install "featrs[pandas]"     # pandas / pyarrow input and output
pip install "featrs[sklearn]"    # scikit-learn pipelines and checks
```

Wheels are abi3 wheels for CPython 3.11+ on Linux (x86_64, aarch64), macOS
(arm64, x86_64) and Windows (x64).

## Usage

```python
import polars as pl
import featrs

df = pl.DataFrame(
    {
        "age": [23.0, 35.0, None, 52.0],
        "income": [32_000.0, 54_000.0, 61_000.0, 120_000.0],
        "city": ["Paris", "Lyon", "Paris", "Nice"],
    }
)

imputer = featrs.SimpleImputer(strategy="median")
scaled = featrs.StandardScaler().fit_transform(imputer.fit_transform(df))
encoded = featrs.OneHotEncoder().fit_transform(df.select("city"))
```

With scikit-learn and pandas:

```python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

X = pl.DataFrame(
    {
        "age": [23.0, 35.0, None, 52.0, 41.0, None, 60.0, 33.0],
        "income": [32e3, 54e3, 61e3, 120e3, 75e3, 40e3, 98e3, 51e3],
        "city": ["Paris", "Lyon", "Paris", "Nice", "Lyon", "Nice", "Paris", "Lyon"],
    }
).to_pandas()
y = [0, 1, 0, 1, 1, 0, 1, 0]
pre = ColumnTransformer(
    [
        ("num", make_pipeline(featrs.SimpleImputer(), featrs.StandardScaler()), ["age", "income"]),
        ("cat", featrs.OneHotEncoder(handle_unknown="ignore"), ["city"]),
    ]
)
model = make_pipeline(pre, LogisticRegression()).fit(X, y)
scores = cross_val_score(model, X, y, cv=2)
```

## What to expect

- **Polars input is not copied.** It crosses into Rust through the Arrow C
  Data Interface. pandas and NumPy input is converted to Polars first, which
  copies.
- **The GIL is released** while Rust runs. One fitted transformer can serve
  concurrent `transform` calls from several threads.
- **`NaN` in pandas/NumPy means missing**, as in scikit-learn. In Polars,
  `null` is missing and `NaN` is a float value.
- **Numeric transformers act on `Float64` columns** and pass other columns
  through. Encoders act on `String` columns.
- **Errors** are `featrs.exceptions.*`, subclasses of `ValueError` and the
  matching builtins. A Rust panic becomes `InternalError` and never crashes
  the interpreter.
- **Pickled fitted state** loads only with the identical featrs version.

Some behaviour differs from scikit-learn. For example, scalers reject
constant columns instead of scaling them by 1. `SimpleImputer` fills only the
columns that had missing values at `fit`, so nulls that first appear at
`transform` stay null. These differences are listed in
the [guide](https://github.com/featrs/featrs/blob/main/docs/python.md#differences-from-scikit-learn)
and in each class's docstring.

## Links

- [Python guide and API table](https://github.com/featrs/featrs/blob/main/docs/python.md)
- [Benchmarks](https://github.com/featrs/featrs/blob/main/bindings/python/benchmarks/RESULTS.md)
- [Source and issues](https://github.com/featrs/featrs)
- [Changelog](https://github.com/featrs/featrs/blob/main/CHANGELOG.md)

MIT licensed.
