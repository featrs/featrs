"""Conversion between Python containers and the Polars frames featrs uses.

featrs transformers operate on Polars ``DataFrame`` objects. This module turns
every supported input into one and turns results back into the caller's
container.

Copy behaviour (measured in ``benchmarks/conversion.py``; see
``docs/python.md#data-conversion-and-copies``):

* **polars.DataFrame**: not copied on the Python side. Each column crosses into
  Rust through the Arrow C Data Interface (``pyo3-polars``), which shares the
  column buffers instead of copying them. The result comes back the same way.
* **pandas.DataFrame**: converted with ``polars.from_pandas``, which copies
  in general. Output is built with ``polars.DataFrame.to_pandas``, which copies
  and needs ``pyarrow``.
* **numpy.ndarray** (and anything ``numpy.asarray`` accepts): copied into one
  Polars column per feature. Output is built with
  ``polars.DataFrame.to_numpy(writable=True)``: a new, writeable 2-D array that
  never shares memory with the input.

Missing values: Polars separates ``null`` (missing) from ``NaN`` (a float
value). NumPy and pandas have no ``null`` for floats, so ``NaN`` in NumPy or
pandas input becomes ``null``, which matches scikit-learn, where ``NaN`` means
missing. Polars input is passed through as-is, so ``NaN`` stays ``NaN``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl

from .exceptions import InvalidInputError

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = [
    "ArrayDtype",
    "Container",
    "OutputKind",
    "array_names",
    "from_polars",
    "target_to_polars",
    "to_polars",
]

#: How a NumPy array's values are typed when it becomes a Polars frame.
#: ``"float"``: numeric and boolean values become ``Float64`` (what the numeric
#: transformers read). ``"string"``: every value becomes a ``String`` (what the
#: encoders read). ``"infer"``: numeric arrays become ``Float64`` and everything
#: else ``String``.
ArrayDtype = Literal["float", "string", "infer"]

#: Output container requested through ``set_output``.
OutputKind = Literal["polars", "pandas", "numpy"]

_PANDAS_MISSING = "pandas input/output needs pandas and pyarrow: pip install 'featrs[pandas]'"


@dataclass(frozen=True, slots=True)
class Container:
    """Where an input came from, so the output can go back to the same place."""

    kind: OutputKind
    #: Column names were provided by the caller (DataFrame input).
    named: bool
    #: pandas row index, restored on pandas output when the row count matches.
    index: Any = None


def array_names(n: int) -> list[str]:
    """Column names for array input: ``x0, x1, ...`` as in scikit-learn."""
    return [f"x{i}" for i in range(n)]


def _is_pandas_frame(X: object) -> bool:
    module = type(X).__module__
    return module.startswith("pandas") and type(X).__name__ == "DataFrame"


def _is_pandas_series(X: object) -> bool:
    module = type(X).__module__
    return module.startswith("pandas") and type(X).__name__ == "Series"


def _nan_to_null(df: pl.DataFrame) -> pl.DataFrame:
    floats = [n for n, dt in df.schema.items() if dt in (pl.Float32, pl.Float64)]
    if not floats:
        return df
    return df.with_columns(pl.col(floats).fill_nan(None))


def _is_missing(v: object) -> bool:
    """None, NaN, NumPy or pandas NaT, or pandas NA (without importing pandas)."""
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return True
    if isinstance(v, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(v))
    t = type(v)
    return t.__module__.startswith("pandas") and t.__name__ in ("NAType", "NaTType")


def categoricals_as_strings(df: pl.DataFrame, columns: str | Sequence[str] | None) -> pl.DataFrame:
    """Cast ``Categorical`` and ``Enum`` columns, all or those named, to ``String``.

    pandas ``Categorical`` and Arrow dictionary columns arrive as Polars
    ``Categorical``; the encoders read ``String`` columns only.
    """
    if isinstance(columns, str):
        columns = (columns,)
    cats = [
        n
        for n, dt in df.schema.items()
        if isinstance(dt, (pl.Categorical, pl.Enum)) and (columns is None or n in columns)
    ]
    if not cats:
        return df
    return df.with_columns(pl.col(cats).cast(pl.String))


def _string_column(name: str, values: npt.NDArray[Any]) -> pl.Series:
    out: list[str | None] = []
    for v in values.tolist():
        out.append(None if _is_missing(v) else str(v))
    return pl.Series(name, out, dtype=pl.String)


def _numeric_object_target(values: npt.NDArray[Any], *, classification: bool) -> pl.Series | None:
    """A ``Float64`` target from an object array of numbers and missing values.

    ``np.asarray([1.0, None])`` and a pandas nullable ``boolean`` Series are
    ``object`` arrays; without this they would become ``String`` targets.
    """
    labels = values.tolist()
    if classification and all(
        isinstance(v, (bool, int, np.bool_, np.integer)) or _is_missing(v) for v in labels
    ):
        integers = [None if _is_missing(v) else int(v) for v in labels]
        codes = {v: i for i, v in enumerate(sorted({v for v in integers if v is not None}))}
        return pl.Series(
            "target", [None if v is None else codes[v] for v in integers], dtype=pl.Float64
        )
    out: list[float | None] = []
    for v in labels:
        if _is_missing(v):
            out.append(None)
        elif isinstance(v, (bool, int, float, np.bool_, np.integer, np.floating)):
            try:
                out.append(float(v))
            except OverflowError:  # a Python int past the Float64 range
                return None
        else:
            return None
    if all(v is None for v in out):
        return None
    return pl.Series("target", out, dtype=pl.Float64)


def _from_array(X: Any, dtype: ArrayDtype) -> pl.DataFrame:
    arr = np.asarray(X)
    if arr.ndim == 1:
        raise InvalidInputError(
            "Expected 2D array, got 1D array instead. Reshape your data either using "
            "array.reshape(-1, 1) if your data has a single feature or "
            "array.reshape(1, -1) if it contains a single sample."
        )
    if arr.ndim != 2:
        raise InvalidInputError(f"Expected a 2D array, got an array with {arr.ndim} dimensions.")
    if arr.dtype.kind == "c":
        raise InvalidInputError("Complex data not supported.")
    cols = array_names(arr.shape[1])
    numeric = arr.dtype.kind in "biuf"
    if dtype == "string" or (dtype == "infer" and not numeric):
        return pl.DataFrame([_string_column(c, arr[:, j]) for j, c in enumerate(cols)])
    if not numeric:
        try:
            arr = arr.astype(np.float64)
        except ValueError as e:
            raise InvalidInputError(
                f"This transformer needs numeric input; could not convert array of "
                f"dtype {arr.dtype} to float64: {e}"
            ) from None
        # A TypeError (e.g. a dict inside an object array) propagates as-is,
        # matching numpy and scikit-learn.
    columns_major = _columns_major(arr)
    df = pl.DataFrame({c: columns_major[j] for j, c in enumerate(cols)})
    return _nan_to_null(df)


# Rows per block of the transpose. Measured on a Ryzen 7 5800H: 1.6x faster
# than np.ascontiguousarray(arr.T) at 100k x 64 and 1M x 8, 1.4x at 1M x 64,
# where the cost is mostly faulting in the new 512 MB (a plain arr.copy()
# takes ~90% as long). Block sizes from 128 to 4096 measured the same.
_TRANSPOSE_BLOCK = 2048


def _columns_major(arr: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
    """Return ``arr`` as a float64 (features, rows) C-ordered array.

    Each Polars column is then built from one contiguous 1-D slice. A
    Fortran-ordered float64 input is already in that layout and is not copied;
    any other input is copied once, transposing block by block, which is much
    faster than ``np.ascontiguousarray(arr.T)`` on large row-major arrays.
    """
    t = arr.T
    if t.dtype == np.float64 and t.flags.c_contiguous:
        return t
    n_rows = arr.shape[0]
    out = np.empty(t.shape, dtype=np.float64)
    for start in range(0, n_rows, _TRANSPOSE_BLOCK):
        stop = start + _TRANSPOSE_BLOCK
        out[:, start:stop] = arr[start:stop].T
    return out


def to_polars(X: Any, *, array_dtype: ArrayDtype = "infer") -> tuple[pl.DataFrame, Container]:
    """Convert ``X`` to a Polars frame."""
    if isinstance(X, pl.LazyFrame):
        X = X.collect()
    if isinstance(X, pl.DataFrame):
        return X, Container("polars", named=True)
    if isinstance(X, pl.Series):
        raise InvalidInputError(
            "Expected a 2D DataFrame, got a polars Series. Use series.to_frame()."
        )
    if _is_pandas_frame(X):
        if not all(isinstance(c, str) for c in X.columns):
            # Non-string labels (e.g. RangeIndex columns) carry no names.
            frame = X.set_axis(array_names(X.shape[1]), axis=1)
            df = _nan_to_null(pl.from_pandas(frame, nan_to_null=True))
            return df, Container("pandas", named=False, index=X.index)
        df = _nan_to_null(pl.from_pandas(X, nan_to_null=True))
        return df, Container("pandas", named=True, index=X.index)
    if _is_pandas_series(X):
        raise InvalidInputError(
            "Expected a 2D DataFrame, got a pandas Series. Use series.to_frame()."
        )
    if hasattr(X, "__arrow_c_stream__") and not isinstance(X, np.ndarray):
        # pyarrow tables and other Arrow producers.
        return pl.DataFrame(X), Container("polars", named=True)
    if hasattr(X, "toarray") or type(X).__module__.startswith("scipy.sparse"):
        raise InvalidInputError(
            "Sparse input is not supported; featrs operates on dense columns. "
            "Convert with X.toarray()."
        )
    return _from_array(X, array_dtype), Container("numpy", named=False)


def _classification_array(y: Any) -> npt.NDArray[Any]:
    """Extract nullable integer labels before NumPy can round them to floats."""
    module = type(y).__module__
    if module.startswith("pandas"):
        dtype = getattr(y, "dtype", None)
        categories = getattr(dtype, "categories", None)
        label_dtype = categories.dtype if categories is not None else dtype
        if getattr(label_dtype, "kind", None) in ("i", "u"):
            return np.asarray(y.tolist(), dtype=object)
    elif module.startswith("pyarrow") and hasattr(y, "to_pylist"):
        import pyarrow as pa

        if isinstance(y, (pa.Array, pa.ChunkedArray)):
            dtype = y.type.value_type if pa.types.is_dictionary(y.type) else y.type
            if pa.types.is_integer(dtype):
                return np.asarray(y.to_pylist(), dtype=object)
    arr = np.asarray(y)
    if isinstance(y, Sequence):
        if arr.dtype.kind == "f":
            # A NaN or a mix of signed and unsigned integers can promote labels to floats.
            return np.asarray(y, dtype=object)
        if arr.dtype.kind == "m":
            # NumPy 1.x can turn NaT into zero when asarray combines different time units.
            return np.stack(y)
    return arr


def target_to_polars(y: Any, n_rows: int, *, classification: bool = False) -> pl.DataFrame:
    """Convert a target to the single-column frame featrs' supervised fit takes.

    Numeric targets, including numbers mixed with ``None`` or ``pd.NA``, become
    ``Float64``; anything else becomes ``String``. For classification, integers
    and Polars decimals become distinct numeric codes before the cast to
    ``Float64``.
    """
    if isinstance(y, pl.DataFrame) or _is_pandas_frame(y):
        if y.shape[1] != 1:
            raise InvalidInputError(f"y must have exactly one column, got {y.shape[1]}.")
        if isinstance(y, pl.DataFrame):
            y = y.to_series()
        else:
            y = y.iloc[:, 0] if classification else y.to_numpy()[:, 0]
    if isinstance(y, pl.Series):
        s = y.alias("target")
        if classification and (s.dtype.is_integer() or s.dtype.is_decimal()):
            s = (s.rank("dense") - 1).cast(pl.Float64)
        elif s.dtype.is_numeric() or s.dtype == pl.Boolean:
            s = s.cast(pl.Float64).fill_nan(None)
        elif s.dtype != pl.String:
            s = s.cast(pl.String)
    else:
        arr = _classification_array(y) if classification else np.asarray(y)
        if arr.dtype.kind == "U" and not isinstance(y, np.ndarray):
            # np.asarray(["a", np.nan]) turns the missing value into the string "nan"
            arr = np.asarray(y, dtype=object)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.ndim != 1:
            raise InvalidInputError(f"y must be 1-dimensional, got shape {arr.shape}.")
        if classification and arr.dtype.kind in "iu":
            _, codes = np.unique(arr, return_inverse=True)
            s = pl.Series("target", codes.astype(np.float64))
        elif arr.dtype.kind in "biuf":
            s = pl.Series("target", arr.astype(np.float64)).fill_nan(None)
        elif (
            arr.dtype == object
            and (numeric := _numeric_object_target(arr, classification=classification)) is not None
        ):
            s = numeric
        else:
            s = _string_column("target", arr)
    if s.len() != n_rows:
        raise InvalidInputError(
            f"Found input variables with inconsistent numbers of samples: [{n_rows}, {s.len()}]"
        )
    return s.to_frame()


def from_polars(
    df: pl.DataFrame,
    container: Container,
    output: OutputKind | None,
    *,
    n_rows: int | None = None,
) -> Any:
    """Convert a result back to the requested container (default: the input's).

    ``n_rows`` is the row count of a column-less result, which a Polars 1
    frame cannot carry.
    """
    kind = output or container.kind
    empty = n_rows is not None and df.width == 0
    if kind == "polars":
        return df
    if kind == "numpy":
        if empty and n_rows is not None:
            return np.empty((n_rows, 0))
        # When the columns are already adjacent in memory, a plain ``to_numpy``
        # returns a read-only view of them, which can be the caller's own array.
        # ``writable`` copies in that case only.
        return df.to_numpy(writable=True)
    try:
        out = df.to_pandas()
        # The default conversion rounds nullable integer IDs through float64.
        # Only these columns need Arrow's validity mask and original integer bits.
        for column in df.iter_columns():
            if (
                column.dtype.is_integer()
                and column.null_count()
                and any(abs(v) > 2**53 for v in (column.min(), column.max()) if isinstance(v, int))
            ):
                out[column.name] = column.to_pandas(use_pyarrow_extension_array=True)
    except ModuleNotFoundError as e:  # pragma: no cover - depends on environment
        raise ModuleNotFoundError(_PANDAS_MISSING) from e
    if empty and len(out) != n_rows:
        out = type(out)(index=range(n_rows or 0))
    if container.index is not None and len(container.index) == len(out):
        out.index = container.index
    return out


def warn_feature_names(message: str) -> None:
    """Emit scikit-learn's feature-name mismatch warning."""
    warnings.warn(message, UserWarning, stacklevel=4)
