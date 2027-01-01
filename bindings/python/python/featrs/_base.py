"""The scikit-learn compatible base class shared by every featrs transformer.

A featrs transformer is a thin Python object holding constructor parameters.
``fit`` builds a fresh native (Rust) transformer from the current parameters,
fits it, and keeps it as private fitted state. All computation happens in the
native object; this module only converts data, parameters and errors.

The base class implements scikit-learn's estimator contract without importing
scikit-learn: ``get_params``/``set_params`` (so ``sklearn.base.clone`` works),
``__sklearn_tags__``, ``__sklearn_is_fitted__``, ``set_output``,
``get_feature_names_out``, ``n_features_in_``/``feature_names_in_`` and
pickling. scikit-learn is imported lazily, only by ``__sklearn_tags__``.
"""

from __future__ import annotations

import inspect
import re
import sys
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import polars as pl

from . import _featrs
from ._io import (
    ArrayDtype,
    Container,
    OutputKind,
    array_names,
    categoricals_as_strings,
    from_polars,
    target_to_polars,
    to_polars,
    warn_feature_names,
)
from .exceptions import InvalidInputError, InvalidParameterError, NotFittedError, SerializationError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Self

    import numpy.typing as npt

    from ._featrs import NativeTransformer

__all__ = ["FeatrsTransformer", "InverseTransformMixin", "SupervisedMixin"]

_STATE_VERSION = 1
# A column name of array input (x0, x1, ...) inside an output name.
_ARRAY_NAME = re.compile(r"x\d+")
_OUTPUTS: dict[str | None, OutputKind | None] = {
    None: None,
    "default": None,
    "polars": "polars",
    "pandas": "pandas",
    "numpy": "numpy",
}


def column_list(columns: Sequence[str] | None) -> list[str] | None:
    """The names in a ``columns`` parameter; ``None`` stays ``None``."""
    if columns is None:
        return None
    if isinstance(columns, str):
        # A bare string is a sequence of characters; name it as one column.
        return [columns]
    return [str(c) for c in columns]


class FeatrsTransformer:
    """Base class of every featrs transformer.

    Subclasses set :attr:`_native_name` and declare their parameters as
    keyword arguments of ``__init__``, each stored unchanged on ``self`` under
    the same name (the scikit-learn convention).
    """

    #: Name of the native class in ``featrs._featrs``.
    _native_name: ClassVar[str]
    #: How NumPy array values are typed (see :data:`featrs._io.ArrayDtype`).
    _array_dtype: ClassVar[ArrayDtype] = "float"
    #: Whether the transformer accepts missing values (``null``/``NaN``).
    _allow_nan: ClassVar[bool] = True
    #: Whether the transformer reads string columns.
    _accepts_strings: ClassVar[bool] = False
    #: Whether the native code reads String columns only, so that Categorical
    #: and Enum input has to be cast (#647).
    _casts_categoricals: ClassVar[bool] = False
    #: The input dtypes ``transform`` keeps; empty when it emits its own
    #: dtype, such as the ``UInt32`` codes of ``OrdinalEncoder``.
    _preserves_dtype: ClassVar[list[str]] = ["float64"]
    #: Whether each output row depends only on the matching input row.
    #: False for time-series transformers (lags, rolling windows, ...).
    _row_independent: ClassVar[bool] = True
    #: Which column names an output name holds: only the first word that is
    #: one (the rest can be a learned category), all of them, or none (terms).
    _columns_in_names: ClassVar[Literal["first", "all", "none"]] = "first"
    #: Why fitted state cannot be pickled, for classes whose native
    #: ``SERIALIZABLE`` is false.
    _unpicklable_reason: ClassVar[str] = "featrs cannot serialize its fitted state"

    # ------------------------------------------------------------------
    # Parameters (scikit-learn's get_params / set_params contract)
    # ------------------------------------------------------------------

    @classmethod
    def _get_param_names(cls) -> list[str]:
        init = cls.__init__
        if init is object.__init__:
            return []
        params = inspect.signature(init).parameters.values()
        names = []
        for p in params:
            if p.name == "self":
                continue
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                raise TypeError(f"{cls.__name__}.__init__ must not take *args or **kwargs")
            names.append(p.name)
        return sorted(names)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get the parameters of this transformer.

        ``deep`` is accepted for scikit-learn compatibility; featrs
        transformers have no nested estimators.
        """
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params: Any) -> Self:
        """Set parameters. Takes effect at the next ``fit``."""
        valid = self._get_param_names()
        for key, value in params.items():
            if key not in valid:
                raise ValueError(
                    f"Invalid parameter {key!r} for estimator {self}. "
                    f"Valid parameters are: {valid!r}."
                )
            setattr(self, key, value)
        return self

    def __repr__(self) -> str:
        sig = inspect.signature(type(self).__init__).parameters
        parts = []
        for name in self._get_param_names():
            value = getattr(self, name, None)
            default = sig[name].default
            if default is inspect.Parameter.empty or not _same(value, default):
                parts.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def _native_params(self) -> dict[str, Any]:
        """Keyword arguments for the native constructor. Override to adapt."""
        return self.get_params(deep=False)

    def _make_native(self) -> NativeTransformer:
        cls = getattr(_featrs, self._native_name)
        try:
            native: NativeTransformer = cls(**self._native_params())
        except (ValueError, TypeError, OverflowError) as e:
            raise InvalidParameterError(f"{type(self).__name__}: {e}") from None
        return native

    # ------------------------------------------------------------------
    # Fitted state
    # ------------------------------------------------------------------

    def __sklearn_is_fitted__(self) -> bool:
        return "_core" in self.__dict__

    def _check_fitted(self) -> NativeTransformer:
        core: NativeTransformer | None = self.__dict__.get("_core")
        if core is None:
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. Call 'fit' with "
                "appropriate arguments before using this estimator."
            )
        return core

    def _to_polars(self, X: Any) -> tuple[pl.DataFrame, Container]:
        df, container = to_polars(X, array_dtype=self._array_dtype)
        if self._casts_categoricals:
            # An unselected column passes through, so it keeps its dtype.
            selected = getattr(self, "columns", None)
            if selected is None:
                selected = getattr(self, "column", None)
            df = categoricals_as_strings(df, selected)
        return df, container

    def _input(self, X: Any, *, reset: bool) -> tuple[pl.DataFrame, Container]:
        """Convert ``X``; on ``reset`` (fit) record the input schema."""
        if reset:
            df, container = self._to_polars(X)
            cls = type(self).__name__
            if df.width == 0:
                raise InvalidInputError(
                    f"Found array with 0 feature(s) (shape=({df.height}, 0)) while a "
                    f"minimum of 1 is required by {cls}."
                )
            if df.height == 0:
                raise InvalidInputError(
                    f"Found array with 0 sample(s) (shape=(0, {df.width})) while a "
                    f"minimum of 1 is required by {cls}."
                )
            for attr in ("feature_names_in_", "n_features_in_", "_input_names", "_core"):
                self.__dict__.pop(attr, None)
            self.n_features_in_ = df.width
            self._input_names = list(df.columns)
            if container.named:
                self.feature_names_in_ = np.asarray(df.columns, dtype=object)
            return df, container

        df, container = self._to_polars(X)
        fitted_named = "feature_names_in_" in self.__dict__
        cls = type(self).__name__
        if not (container.named and fitted_named):
            if df.width != self.n_features_in_:
                raise InvalidInputError(
                    f"X has {df.width} features, but {cls} is expecting "
                    f"{self.n_features_in_} features as input."
                )
            if container.named:
                warn_feature_names(
                    f"X has feature names, but {cls} was fitted without feature names"
                )
            elif fitted_named:
                warn_feature_names(
                    f"X does not have valid feature names, but {cls} was fitted with feature names"
                )
            df = df.rename(dict(zip(df.columns, self._input_names, strict=True)))
        elif df.columns != self._input_names and set(df.columns) == set(self._input_names):
            # Keep the fitted column order, including for transformers whose
            # generated feature names depend on the input order.
            # Index by literal names: select() interprets wildcard/regex names.
            df = df[self._input_names]
        return df, container

    def _output(
        self,
        df: pl.DataFrame,
        container: Container,
        source: pl.DataFrame | None = None,
        *,
        align_feature_names: bool = True,
    ) -> Any:
        n_rows = None
        if df.width == 0 and source is not None and df.height != source.height:
            # A frame with no columns loses its row count crossing back from
            # Rust (pyo3-polars rebuilds it from its columns). featrs
            # transformers preserve rows, so the input's height is the
            # output's. Polars 2 keeps the height of a column-less frame;
            # Polars 1 cannot represent one, so only NumPy and pandas output
            # keep it there.
            n_rows = source.height
            df = source.drop(source.columns)
        transform = self.__dict__.get("_sklearn_output_config", {}).get("transform")
        # Without set_output, follow scikit-learn's global config, as its own
        # transformers do. Never import scikit-learn for it; get_config is
        # missing while another thread is still importing it.
        get_config = getattr(sys.modules.get("sklearn"), "get_config", None)
        if transform is None and get_config is not None:
            transform = get_config().get("transform_output")
        output = _OUTPUTS.get(transform)
        if (
            align_feature_names
            and container.named
            and source is not None
            and source.columns != self._input_names
        ):
            # Named inputs can contain extra columns or omit columns.
            # Align the result to the fitted output schema when possible.
            expected = [str(name) for name in self.get_feature_names_out()]
            if set(df.columns) == set(expected):
                if df.columns != expected:
                    df = df[expected]
            elif (output or container.kind) == "numpy":
                # Named output can retain extra passthrough columns, but
                # positional output cannot describe a changed schema.
                raise InvalidInputError(
                    "NumPy output columns do not match get_feature_names_out(): "
                    f"expected {expected!r}, got {df.columns!r}. "
                    "Use a named output container or the fitted input columns."
                )
        return from_polars(df, container, output, n_rows=n_rows)

    def fit(self, X: Any, y: Any = None) -> Self:
        """Fit the transformer on ``X``.

        Parameters
        ----------
        X : polars.DataFrame, pandas.DataFrame or array-like of shape (n_samples, n_features)
            Training data.
        y : ignored
            Accepted for scikit-learn pipeline compatibility.

        Returns
        -------
        self
        """
        df, _ = self._input(X, reset=True)
        native = self._make_native()
        native.fit(df)
        self._core = native
        return self

    def transform(self, X: Any) -> Any:
        """Transform ``X`` with the fitted state.

        Returns the same container type as ``X`` (Polars, pandas or NumPy),
        unless a different one was requested with :meth:`set_output` or, when
        it was not called, with scikit-learn's global ``transform_output``.
        """
        core = self._check_fitted()
        df, container = self._input(X, reset=False)
        return self._output(core.transform(df), container, df)

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        """Fit on ``X``, then transform it, in one native call."""
        df, container = self._input(X, reset=True)
        native = self._make_native()
        out = native.fit_transform(df)
        self._core = native
        return self._output(out, container, df)

    # ------------------------------------------------------------------
    # Feature names and output container
    # ------------------------------------------------------------------

    def get_feature_names_out(
        self, input_features: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.object_]:
        """Output feature names, in the order ``transform`` emits them.

        ``input_features`` defaults to the names seen in ``fit``
        (``feature_names_in_``, or ``x0, x1, ...`` for array input).
        """
        core = self._check_fitted()
        if input_features is None:
            names = list(self._input_names)
        else:
            names = [str(n) for n in np.asarray(input_features, dtype=object).ravel()]
            fitted = self.__dict__.get("feature_names_in_")
            if fitted is not None and list(fitted) != names:
                raise InvalidInputError("input_features is not equal to feature_names_in_")
            if len(names) != self.n_features_in_:
                raise InvalidInputError(
                    f"input_features should have length equal to number of features "
                    f"({self.n_features_in_}), got {len(names)}"
                )
            if fitted is None and names != array_names(self.n_features_in_):
                # Array-fitted transformers know their columns as x0, x1, ...
                out = core.feature_names_out(array_names(self.n_features_in_))
                if self._columns_in_names != "none":
                    mapping = dict(zip(array_names(self.n_features_in_), names, strict=True))
                    count = 1 if self._columns_in_names == "first" else 0  # 0: no limit
                    out = [
                        _ARRAY_NAME.sub(lambda m: mapping.get(m[0], m[0]), n, count=count)
                        for n in out
                    ]
                return np.asarray(out, dtype=object)
        return np.asarray(core.feature_names_out(names), dtype=object)

    def set_output(self, *, transform: str | None = None) -> Self:
        """Choose the container ``transform`` returns.

        Parameters
        ----------
        transform : {"default", "polars", "pandas", "numpy"} or None
            ``"default"`` returns the input's container type: Polars in,
            Polars out; pandas in, pandas out; arrays in, NumPy out. ``None``
            leaves the setting unchanged, as in scikit-learn; an estimator
            never configured follows scikit-learn's global ``transform_output``
            when scikit-learn is imported, and ``"default"`` otherwise.
        """
        if transform not in _OUTPUTS:
            raise ValueError(
                f"transform must be one of 'default', 'polars', 'pandas', 'numpy' or None, "
                f"got {transform!r}"
            )
        if transform is None:
            return self
        self._sklearn_output_config = {"transform": transform}
        return self

    # ------------------------------------------------------------------
    # scikit-learn tags
    # ------------------------------------------------------------------

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils import InputTags, Tags, TargetTags, TransformerTags

        return Tags(
            estimator_type=None,
            target_tags=TargetTags(required=bool(getattr(self, "_supervised", False))),
            transformer_tags=TransformerTags(preserves_dtype=list(self._preserves_dtype)),
            input_tags=InputTags(
                two_d_array=True,
                allow_nan=self._allow_nan,
                string=self._accepts_strings,
                categorical=self._accepts_strings,
            ),
            requires_fit=True,
            non_deterministic=False,
        )

    # ------------------------------------------------------------------
    # Pickling
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        core = state.pop("_core", None)
        if core is not None:
            if not core.SERIALIZABLE:
                raise SerializationError(
                    f"A fitted {type(self).__name__} cannot be pickled: "
                    f"{self._unpicklable_reason}. Pickle it before fitting, or refit "
                    "after loading."
                )
            state["_core_bytes"] = core.to_bytes()
        state["_featrs_state_version"] = _STATE_VERSION
        state["_featrs_version"] = _featrs.__version__
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        version = state.pop("_featrs_state_version", None)
        state.pop("_featrs_version", None)
        if version != _STATE_VERSION:
            raise SerializationError(
                f"Unsupported featrs pickle state version {version!r} "
                f"(this featrs reads {_STATE_VERSION})."
            )
        data = state.pop("_core_bytes", None)
        self.__dict__.update(state)
        if data is not None:
            cls = getattr(_featrs, self._native_name)
            self._core = cls.from_bytes(data)


class SupervisedMixin:
    """Fit methods for transformers that learn from a target ``y``.

    Must come before :class:`FeatrsTransformer` in the bases.
    """

    _supervised: ClassVar[bool] = True

    def _is_classification(self) -> bool:
        return False

    def _fit_input(self: Any, X: Any, y: Any) -> tuple[pl.DataFrame, pl.DataFrame, Container]:
        """The training frame, the target frame and the container of ``X``."""
        if y is None:
            raise InvalidInputError(
                f"{type(self).__name__} requires y to be passed, but the target y is None."
            )
        df, container = self._input(X, reset=True)
        target = target_to_polars(y, df.height, classification=self._is_classification())
        return df, target, container

    def fit(self: Any, X: Any, y: Any = None) -> Any:
        """Fit the transformer on ``X`` and the target ``y``.

        Parameters
        ----------
        X : polars.DataFrame, pandas.DataFrame or array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target. Numeric targets are passed as ``Float64``, others as ``String``.

        Returns
        -------
        self
        """
        df, target, _ = self._fit_input(X, y)
        native = self._make_native()
        native.fit(df, target)
        self._core = native
        return self

    def fit_transform(self: Any, X: Any, y: Any = None) -> Any:
        """Fit on ``X`` and ``y``, then transform ``X``, in one native call."""
        df, target, container = self._fit_input(X, y)
        native = self._make_native()
        out = native.fit_transform(df, target)
        self._core = native
        return self._output(out, container, df)


class InverseTransformMixin:
    """``inverse_transform`` for invertible transformers.

    Only classes whose Rust transformer implements ``InverseTransform`` get
    this method, so ``hasattr(est, "inverse_transform")`` is meaningful (as
    scikit-learn's ``Pipeline`` expects).
    """

    def inverse_transform(self: Any, X: Any) -> Any:
        """Map transformed data back to the input domain (approximately)."""
        core = self._check_fitted()
        df, container = to_polars(X, array_dtype=self._array_dtype)
        if not container.named:
            names = core.feature_names_out(list(self._input_names))
            if df.width != len(names):
                raise InvalidInputError(
                    f"X has {df.width} features, but {type(self).__name__}.inverse_transform "
                    f"is expecting {len(names)} features as input."
                )
            df = df.rename(dict(zip(df.columns, names, strict=True)))
        return self._output(core.inverse_transform(df), container, df, align_feature_names=False)


def _same(a: object, b: object) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False
