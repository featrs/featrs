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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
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
from .exceptions import (
    FeatrsError,
    InvalidInputError,
    InvalidParameterError,
    NotFittedError,
    SerializationError,
)

if TYPE_CHECKING:
    from typing import Self

    import numpy.typing as npt

    from ._featrs import NativeTransformer

__all__ = ["FeatrsTransformer", "InverseTransformMixin", "SupervisedMixin"]


class _UnsetType:
    pass


_UNSET = _UnsetType()


@dataclass(frozen=True, slots=True)
class _FittedState:
    """Immutable snapshot published atomically when ``fit`` succeeds."""

    core: NativeTransformer
    input_names: tuple[str, ...]
    named: bool
    cast_columns: tuple[str, ...] | None = None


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

    def _native_params_for(self, df: pl.DataFrame) -> dict[str, Any]:
        """Keyword arguments for the native constructor, given the training frame."""
        return self._native_params()

    def _native_params_for_fit(
        self,
        df: pl.DataFrame,
        selected_columns: tuple[str, ...] | _UnsetType | None = _UNSET,
    ) -> dict[str, Any]:
        return self._native_params_for(df)

    def _make_native(
        self,
        df: pl.DataFrame,
        selected_columns: tuple[str, ...] | _UnsetType | None = _UNSET,
    ) -> NativeTransformer:
        cls = getattr(_featrs, self._native_name)
        try:
            native: NativeTransformer = cls(**self._native_params_for_fit(df, selected_columns))
        except (ValueError, TypeError, OverflowError) as e:
            raise InvalidParameterError(f"{type(self).__name__}: {e}") from None
        return native

    # ------------------------------------------------------------------
    # Fitted state
    # ------------------------------------------------------------------

    def __sklearn_is_fitted__(self) -> bool:
        return self.__dict__.get("_fitted") is not None

    @property
    def n_features_in_(self) -> int:
        """Number of features seen during ``fit``."""
        fitted: _FittedState | None = self.__dict__.get("_fitted")
        if fitted is None:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute 'n_features_in_'"
            )
        return len(fitted.input_names)

    @property
    def feature_names_in_(self) -> npt.NDArray[np.object_]:
        """Names of features seen during ``fit`` on a named DataFrame."""
        fitted: _FittedState | None = self.__dict__.get("_fitted")
        if fitted is None or not fitted.named:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute 'feature_names_in_'"
            )
        return np.asarray(fitted.input_names, dtype=object)

    def _check_fitted(self) -> _FittedState:
        fitted: _FittedState | None = self.__dict__.get("_fitted")
        if fitted is None:
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. Call 'fit' with "
                "appropriate arguments before using this estimator."
            )
        return fitted

    def _categorical_cast_columns(
        self, columns: object = _UNSET, column: object = _UNSET
    ) -> tuple[str, ...] | _UnsetType | None:
        """Resolve which ``Categorical``/``Enum`` columns should be cast to ``String``."""
        if not self._casts_categoricals:
            return None
        selected = getattr(self, "columns", None) if columns is _UNSET else columns
        if selected is None:
            selected = getattr(self, "column", None) if column is _UNSET else column
        if selected is None:
            return None
        if isinstance(selected, str):
            return (selected,)
        if isinstance(selected, Iterable) and not isinstance(selected, (bytes, bytearray)):
            return tuple(str(c) for c in selected)
        return _UNSET

    def _to_polars(
        self,
        X: Any,
        *,
        cast_columns: tuple[str, ...] | _UnsetType | None = _UNSET,
    ) -> tuple[pl.DataFrame, Container]:
        df, container = to_polars(X, array_dtype=self._array_dtype)
        if self._casts_categoricals:
            # An unselected column passes through, so it keeps its dtype.
            selected = (
                self._categorical_cast_columns()
                if isinstance(cast_columns, _UnsetType)
                else cast_columns
            )
            if not isinstance(selected, _UnsetType):
                df = categoricals_as_strings(df, selected)
        return df, container

    def _fit_frame(
        self, X: Any
    ) -> tuple[pl.DataFrame, Container, tuple[str, ...] | _UnsetType | None]:
        """Convert and validate training input without mutating ``self``."""
        cast_columns = self._categorical_cast_columns()
        df, container = self._to_polars(X, cast_columns=cast_columns)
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
        return df, container, cast_columns

    def _transform_input(self, X: Any, fitted: _FittedState) -> tuple[pl.DataFrame, Container]:
        """Convert ``X`` and align it against a single fitted-state snapshot."""
        df, container = self._to_polars(X, cast_columns=fitted.cast_columns)
        input_names = list(fitted.input_names)
        cls = type(self).__name__
        if not (container.named and fitted.named):
            n_features = len(input_names)
            if df.width != n_features:
                raise InvalidInputError(
                    f"X has {df.width} features, but {cls} is expecting "
                    f"{n_features} features as input."
                )
            if container.named:
                warn_feature_names(
                    f"X has feature names, but {cls} was fitted without feature names"
                )
            elif fitted.named:
                warn_feature_names(
                    f"X does not have valid feature names, but {cls} was fitted with feature names"
                )
            df = df.rename(dict(zip(df.columns, input_names, strict=True)))
        elif df.columns != input_names and set(df.columns) == set(input_names):
            # Keep the fitted column order, including for transformers whose
            # generated feature names depend on the input order.
            # Index by literal names: select() interprets wildcard/regex names.
            df = df[input_names]
        return df, container

    @staticmethod
    def _build_fitted(
        native: NativeTransformer,
        df: pl.DataFrame,
        container: Container,
        cast_columns: tuple[str, ...] | _UnsetType | None,
    ) -> _FittedState:
        return _FittedState(
            core=native,
            input_names=tuple(df.columns),
            named=container.named,
            cast_columns=None if isinstance(cast_columns, _UnsetType) else cast_columns,
        )

    def _output(
        self,
        df: pl.DataFrame,
        container: Container,
        source: pl.DataFrame | None = None,
        *,
        fitted: _FittedState | None = None,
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
        if align_feature_names and container.named and source is not None:
            state = self._check_fitted() if fitted is None else fitted
            if source.columns != list(state.input_names):
                # Named inputs can contain extra columns or omit columns.
                # Align the result to the fitted output schema when possible.
                expected = [str(name) for name in self._feature_names_out_for(state)]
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
        df, container, cast_columns = self._fit_frame(X)
        native = self._make_native(df, cast_columns)
        native.fit(df)
        self._fitted = self._build_fitted(native, df, container, cast_columns)
        return self

    def transform(self, X: Any) -> Any:
        """Transform ``X`` with the fitted state.

        Returns the same container type as ``X`` (Polars, pandas or NumPy),
        unless a different one was requested with :meth:`set_output` or, when
        it was not called, with scikit-learn's global ``transform_output``.
        """
        fitted = self._check_fitted()
        df, container = self._transform_input(X, fitted)
        return self._output(fitted.core.transform(df), container, df, fitted=fitted)

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        """Fit on ``X``, then transform it, in one native call."""
        df, container, cast_columns = self._fit_frame(X)
        native = self._make_native(df, cast_columns)
        out = native.fit_transform(df)
        fitted = self._build_fitted(native, df, container, cast_columns)
        result = self._output(out, container, df, fitted=fitted)
        self._fitted = fitted
        return result

    # ------------------------------------------------------------------
    # Feature names and output container
    # ------------------------------------------------------------------

    def _feature_names_out_for(
        self, fitted: _FittedState, input_features: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.object_]:
        n_features = len(fitted.input_names)
        if input_features is None:
            names = list(fitted.input_names)
        else:
            names = [str(n) for n in np.asarray(input_features, dtype=object).ravel()]
            if fitted.named and list(fitted.input_names) != names:
                raise InvalidInputError("input_features is not equal to feature_names_in_")
            if len(names) != n_features:
                raise InvalidInputError(
                    f"input_features should have length equal to number of features "
                    f"({n_features}), got {len(names)}"
                )
            if not fitted.named and names != array_names(n_features):
                # Array-fitted transformers know their columns as x0, x1, ...
                out = fitted.core.feature_names_out(array_names(n_features))
                if self._columns_in_names != "none":
                    mapping = dict(zip(array_names(n_features), names, strict=True))
                    count = 1 if self._columns_in_names == "first" else 0  # 0: no limit
                    out = [
                        _ARRAY_NAME.sub(lambda m: mapping.get(m[0], m[0]), n, count=count)
                        for n in out
                    ]
                return np.asarray(out, dtype=object)
        return np.asarray(fitted.core.feature_names_out(names), dtype=object)

    def get_feature_names_out(
        self, input_features: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.object_]:
        """Output feature names, in the order ``transform`` emits them.

        ``input_features`` defaults to the names seen in ``fit``
        (``feature_names_in_``, or ``x0, x1, ...`` for array input).
        """
        return self._feature_names_out_for(self._check_fitted(), input_features)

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
        fitted: _FittedState | None = self.__dict__.get("_fitted")
        state = dict(self.__dict__)
        state.pop("_fitted", None)
        if fitted is not None:
            if not fitted.core.SERIALIZABLE:
                raise SerializationError(
                    f"A fitted {type(self).__name__} cannot be pickled: "
                    f"{self._unpicklable_reason}. Pickle it before fitting, or refit "
                    "after loading."
                )
            state["_core_bytes"] = fitted.core.to_bytes()
            state["n_features_in_"] = len(fitted.input_names)
            state["_input_names"] = list(fitted.input_names)
            if fitted.named:
                state["feature_names_in_"] = np.asarray(fitted.input_names, dtype=object)
            if self._casts_categoricals:
                state["_cast_columns"] = (
                    None if fitted.cast_columns is None else list(fitted.cast_columns)
                )
        state["_featrs_state_version"] = _STATE_VERSION
        state["_featrs_version"] = _featrs.__version__
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        cls_name = type(self).__name__
        version = state.pop("_featrs_state_version", None)
        state.pop("_featrs_version", None)
        if version != _STATE_VERSION:
            raise SerializationError(
                f"Unsupported featrs pickle state version {version!r} "
                f"(this featrs reads {_STATE_VERSION})."
            )
        has_core = "_core_bytes" in state
        data = state.pop("_core_bytes", None)
        state.pop("_fitted", None)
        state.pop("_string_columns", None)
        input_names = state.pop("_input_names", None)
        n_features_in = state.pop("n_features_in_", None)
        feature_names_in = state.pop("feature_names_in_", None)
        raw_cast_columns = state.pop("_cast_columns", _UNSET)
        fitted: _FittedState | None = None
        if has_core:
            if not isinstance(data, (bytes, bytearray)):
                raise SerializationError(
                    f"Corrupt {cls_name} pickle state: _core_bytes must be bytes."
                )
            if n_features_in is not None and (type(n_features_in) is not int or n_features_in < 0):
                raise SerializationError(
                    f"Corrupt {cls_name} pickle state: invalid n_features_in_ {n_features_in!r}."
                )
            parsed_feature_names = (
                None
                if feature_names_in is None
                else _parse_name_sequence(feature_names_in, "feature_names_in_", cls_name)
            )
            if input_names is not None:
                names = _parse_name_sequence(input_names, "_input_names", cls_name)
            elif parsed_feature_names is not None:
                names = parsed_feature_names
            elif n_features_in is not None:
                names = tuple(array_names(n_features_in))
            else:
                raise SerializationError(
                    f"Corrupt {cls_name} pickle state: missing input feature names."
                )
            if n_features_in is not None and n_features_in != len(names):
                raise SerializationError(
                    f"Corrupt {cls_name} pickle state: "
                    f"n_features_in_ ({n_features_in}) does not match input names ({len(names)})."
                )
            if parsed_feature_names is not None and parsed_feature_names != names:
                raise SerializationError(
                    f"Corrupt {cls_name} pickle state: "
                    "feature_names_in_ does not match input names."
                )
            if isinstance(raw_cast_columns, _UnsetType):
                resolved = self._categorical_cast_columns(
                    columns=state.get("columns"),
                    column=state.get("column"),
                )
                cast_columns = None if isinstance(resolved, _UnsetType) else resolved
            elif raw_cast_columns is None:
                cast_columns = None
            else:
                cast_columns = _parse_name_sequence(raw_cast_columns, "_cast_columns", cls_name)
            cls = getattr(_featrs, self._native_name)
            core = cls.from_bytes(bytes(data))
            try:
                core.feature_names_out(list(names))
            except FeatrsError as e:
                raise SerializationError(
                    f"Corrupt {cls_name} pickle state: fitted metadata does not match native "
                    f"state ({e})."
                ) from None
            fitted = _FittedState(
                core=core,
                input_names=names,
                named=parsed_feature_names is not None,
                cast_columns=cast_columns,
            )
        self.__dict__.clear()
        self.__dict__.update(state)
        if fitted is not None:
            self._fitted = fitted


class SupervisedMixin:
    """Fit methods for transformers that learn from a target ``y``.

    Must come before :class:`FeatrsTransformer` in the bases.
    """

    _supervised: ClassVar[bool] = True

    def _is_classification(self) -> bool:
        return False

    def _fit_input(
        self: Any, X: Any, y: Any
    ) -> tuple[pl.DataFrame, pl.DataFrame, Container, tuple[str, ...] | _UnsetType | None]:
        """The training frame, target frame, container, and categorical cast selection."""
        if y is None:
            raise InvalidInputError(
                f"{type(self).__name__} requires y to be passed, but the target y is None."
            )
        df, container, cast_columns = self._fit_frame(X)
        target = target_to_polars(y, df.height, classification=self._is_classification())
        return df, target, container, cast_columns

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
        df, target, container, cast_columns = self._fit_input(X, y)
        native = self._make_native(df, cast_columns)
        native.fit(df, target)
        self._fitted = self._build_fitted(native, df, container, cast_columns)
        return self

    def fit_transform(self: Any, X: Any, y: Any = None) -> Any:
        """Fit on ``X`` and ``y``, then transform ``X``, in one native call."""
        df, target, container, cast_columns = self._fit_input(X, y)
        native = self._make_native(df, cast_columns)
        out = native.fit_transform(df, target)
        fitted = self._build_fitted(native, df, container, cast_columns)
        result = self._output(out, container, df, fitted=fitted)
        self._fitted = fitted
        return result


class InverseTransformMixin:
    """``inverse_transform`` for invertible transformers.

    Only classes whose Rust transformer implements ``InverseTransform`` get
    this method, so ``hasattr(est, "inverse_transform")`` is meaningful (as
    scikit-learn's ``Pipeline`` expects).
    """

    def inverse_transform(self: Any, X: Any) -> Any:
        """Map transformed data back to the input domain (approximately)."""
        fitted = self._check_fitted()
        df, container = to_polars(X, array_dtype=self._array_dtype)
        if not container.named:
            names = fitted.core.feature_names_out(list(fitted.input_names))
            if df.width != len(names):
                raise InvalidInputError(
                    f"X has {df.width} features, but {type(self).__name__}.inverse_transform "
                    f"is expecting {len(names)} features as input."
                )
            df = df.rename(dict(zip(df.columns, names, strict=True)))
        return self._output(
            fitted.core.inverse_transform(df),
            container,
            df,
            fitted=fitted,
            align_feature_names=False,
        )


def _parse_name_sequence(value: object, attr: str, cls_name: str) -> tuple[str, ...]:
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise SerializationError(
                f"Corrupt {cls_name} pickle state: {attr} must be a 1-D sequence of strings."
            )
        items: Sequence[object] = value.tolist()
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        raise SerializationError(
            f"Corrupt {cls_name} pickle state: {attr} must be a sequence of strings."
        )
    if not all(isinstance(item, str) for item in items):
        raise SerializationError(
            f"Corrupt {cls_name} pickle state: {attr} must contain only strings."
        )
    return tuple(items)  # type: ignore[arg-type]


def _same(a: object, b: object) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False
