"""Categorical encoders and string preparation.

OneHotEncoder, LabelEncoder, OrdinalEncoder, CountEncoder, FrequencyEncoder,
BinaryEncoder, TargetEncoder, LeaveOneOutEncoder, FeatureHasher,
RareCategoryGrouper and StringCleaner.

Every class here reads ``String`` columns. NumPy input is converted to one
``String`` column per feature (``None``/``NaN`` become null), so an array of
numbers is encoded by the text of each number.
"""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from ._base import _UNSET, FeatrsTransformer, SupervisedMixin, _UnsetType, column_list
from ._io import ArrayDtype

__all__ = [
    "BinaryEncoder",
    "CountEncoder",
    "FeatureHasher",
    "FrequencyEncoder",
    "LabelEncoder",
    "LeaveOneOutEncoder",
    "OneHotEncoder",
    "OrdinalEncoder",
    "RareCategoryGrouper",
    "StringCleaner",
    "TargetEncoder",
]

HandleUnknown = Literal["error", "ignore"]


class _StringEncoder(FeatrsTransformer):
    """Shared class variables: encoders read ``String`` columns."""

    _array_dtype: ClassVar[ArrayDtype] = "string"
    _accepts_strings: ClassVar[bool] = True
    _casts_categoricals: ClassVar[bool] = True


class _ColumnSelection(_StringEncoder):
    """Resolve ``columns=None`` to every ``String`` column seen by ``fit``."""

    columns: Sequence[str] | None

    def _selected_columns(
        self,
        df: pl.DataFrame,
        selected_columns: tuple[str, ...] | _UnsetType | None = _UNSET,
    ) -> list[str]:
        if isinstance(selected_columns, _UnsetType):
            columns = column_list(self.columns)
        else:
            columns = None if selected_columns is None else list(selected_columns)
        if columns is None:
            return [name for name, dt in df.schema.items() if dt == pl.String]
        return columns


def _categories(est: FeatrsTransformer) -> list[npt.NDArray[np.object_]]:
    """Fitted categories per input column; empty for a column with none."""
    fitted = est._check_fitted()
    core: Any = fitted.core
    by_name: dict[str, list[str]] = dict(core.categories())
    return [np.array(by_name.get(n, []), dtype=object) for n in fitted.input_names]


class OneHotEncoder(_StringEncoder):
    """Encode each ``String`` column as one ``Float64`` 0/1 column per category.

    Output columns are named ``{column}_{category}``, in input column order
    and, within a column, in ascending (byte-wise) category order. Only the
    encoded columns are returned; non-``String`` columns of a DataFrame are
    ignored, as are ``String`` columns that are entirely null at fit time.

    Parameters
    ----------
    handle_unknown : {"error", "ignore"}, default="error"
        What ``transform`` does with a category that was not seen during
        ``fit``. ``"error"`` raises :class:`~featrs.exceptions.InvalidInputError`
        naming the column and the value; ``"ignore"`` encodes it as an
        all-zeros row. Nulls are not categories: they always encode as an
        all-zeros row and never raise.
    drop_first : bool, default=False
        Drop the first category of each column (``k - 1`` columns for ``k``
        categories). Equivalent to scikit-learn's ``drop="first"``.
    max_output_cells : int or None, default=None
        Largest output (rows times one-hot columns) ``transform`` builds; a
        larger one raises :class:`~featrs.exceptions.InvalidInputError` before
        allocating. ``None`` uses featrs' default of 100,000,000 cells.

    Attributes
    ----------
    categories_ : list of ndarray
        The categories of each input column, in input order and, within a
        column, in output order. Includes the category ``drop_first`` drops.
        Empty for a column that is not encoded (not ``String``, or entirely
        null at fit time).

    Notes
    -----
    Differences from :class:`sklearn.preprocessing.OneHotEncoder`:

    * The output is always a dense ``Float64`` frame; there is no
      ``sparse_output``.
    * Null is not a category: a null input encodes as an all-zeros row
      instead of getting its own ``{column}_None`` column.
    * ``drop`` only supports dropping the first category (``drop_first``);
      ``"if_binary"`` and explicit drop lists are not available, nor are
      ``categories``, ``min_frequency`` or ``max_categories`` (group rare
      categories first with :class:`RareCategoryGrouper`).
    * Non-``String`` DataFrame columns are skipped instead of being encoded.
    * With ``handle_unknown="ignore"`` and ``drop_first=True``, an unseen
      category and the dropped first category both encode as all zeros.
    """

    _native_name = "OneHotEncoder"

    def __init__(
        self,
        *,
        handle_unknown: HandleUnknown = "error",
        drop_first: bool = False,
        max_output_cells: int | None = None,
    ) -> None:
        self.handle_unknown = handle_unknown
        self.drop_first = drop_first
        self.max_output_cells = max_output_cells

    @property
    def categories_(self) -> list[npt.NDArray[np.object_]]:
        """The categories of each input column, in input order."""
        return _categories(self)


class LabelEncoder(_StringEncoder):
    """Encode the categories of a single ``String`` column as ``0 .. n_classes - 1``.

    Classes are numbered in ascending (byte-wise) order. The output is one
    ``UInt32`` column with the same name as the input; nulls stay null.

    Parameters
    ----------
    handle_unknown : {"error", "ignore"}, default="error"
        What ``transform`` does with a class that was not seen during
        ``fit``: ``"error"`` raises
        :class:`~featrs.exceptions.InvalidInputError`, ``"ignore"`` encodes it
        as null.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The classes, each at the index of its code.

    Notes
    -----
    Unlike :class:`sklearn.preprocessing.LabelEncoder`, which encodes a
    1-D target ``y`` (``fit(y)``/``transform(y)``), this is a DataFrame
    transformer: ``fit(X)`` takes a frame with **exactly one** ``String``
    column, and the fitted encoder is bound to that column. ``transform``
    accepts only a frame whose single column has the same name; any other
    frame raises :class:`~featrs.exceptions.InvalidInputError`. It has no
    ``inverse_transform``. For several feature columns use
    :class:`OrdinalEncoder`.
    """

    _native_name = "LabelEncoder"

    def __init__(self, *, handle_unknown: HandleUnknown = "error") -> None:
        self.handle_unknown = handle_unknown

    @property
    def classes_(self) -> npt.NDArray[np.object_]:
        """The classes, each at the index of its code."""
        core: Any = self._check_fitted().core
        return np.array(core.classes(), dtype=object)


class OrdinalEncoder(_StringEncoder):
    """Encode every ``String`` column as integer codes ``0 .. n_categories - 1``.

    Each column gets its own mapping, in ascending (byte-wise) category
    order. Output columns keep their names and are ``UInt32``; nulls stay
    null.

    Parameters
    ----------
    handle_unknown : {"error", "ignore"}, default="error"
        What ``transform`` does with a category that was not seen during
        ``fit``: ``"error"`` raises
        :class:`~featrs.exceptions.InvalidInputError`, ``"ignore"`` encodes it
        as null.

    Attributes
    ----------
    categories_ : list of ndarray
        The categories of each input column, in input order, each category at
        the index of its code. Empty for a column that was entirely null at
        fit time.

    Notes
    -----
    Differences from :class:`sklearn.preprocessing.OrdinalEncoder`:

    * Codes are ``UInt32`` instead of ``float64``.
    * Every input column must be ``String``; ``fit`` raises
      :class:`~featrs.exceptions.InvalidInputError` for a column of another
      dtype. A column that is entirely null at fit time stays in the output
      and encodes to all null.
    * ``handle_unknown="ignore"`` encodes unknown categories as null, which
      corresponds to scikit-learn's ``handle_unknown="use_encoded_value"``
      with ``unknown_value=np.nan``. Nulls are kept as null rather than
      treated as a category (scikit-learn's ``encoded_missing_value``).
    """

    _native_name = "OrdinalEncoder"
    _preserves_dtype: ClassVar[list[str]] = []

    def __init__(self, *, handle_unknown: HandleUnknown = "error") -> None:
        self.handle_unknown = handle_unknown

    @property
    def categories_(self) -> list[npt.NDArray[np.object_]]:
        """The categories of each input column, in input order."""
        return _categories(self)


class CountEncoder(_StringEncoder):
    """Replace each category by the number of times it occurred during ``fit``.

    Every ``String`` column of a DataFrame is encoded under its own name as
    ``UInt32`` counts; other columns are ignored and not returned. Unseen
    categories encode as ``0``; nulls stay null and are not counted.

    Notes
    -----
    scikit-learn has no count encoder.
    """

    _native_name = "CountEncoder"
    _preserves_dtype: ClassVar[list[str]] = []


class FrequencyEncoder(_StringEncoder):
    """Replace each category by its relative frequency during ``fit``.

    The frequency of a category is its count divided by the number of
    non-null values in the column, so the frequencies of a column sum to 1.
    Every ``String`` column of a DataFrame is encoded under its own name as
    ``Float64``; other columns are ignored and not returned. Unseen
    categories encode as ``0.0``; nulls stay null.

    Notes
    -----
    scikit-learn has no frequency encoder.
    """

    _native_name = "FrequencyEncoder"


class BinaryEncoder(_StringEncoder):
    """Encode each ``String`` column as the binary digits of its category code.

    Categories are numbered ``0 .. n - 1`` in ascending (byte-wise) order and
    each code is written as ``max(1, ceil(log2(n)))`` ``UInt32`` bit columns
    named ``{column}_bit_{i}``, least-significant bit first. Each ``String``
    column is replaced in place by its bit columns; other columns pass
    through unchanged. Unseen categories and nulls become null in every bit
    column.

    Notes
    -----
    scikit-learn has no binary encoder. Unlike ``category_encoders``, codes
    start at ``0``, so the first category is the all-zeros row.
    """

    _native_name = "BinaryEncoder"
    _preserves_dtype: ClassVar[list[str]] = []


class TargetEncoder(SupervisedMixin, _StringEncoder):
    """Replace each category by the smoothed mean of a numeric target.

    For every ``String`` column, a category observed ``n`` times with target
    mean ``m`` is encoded as::

        (n * m + smooth * global_mean) / (n + smooth)

    where ``global_mean`` is the mean of the whole target. Encoded columns
    keep their names and positions and become ``Float64``; other columns
    pass through unchanged. Unseen categories encode as ``global_mean``;
    nulls stay null. Rows whose target is null or ``NaN`` are left out of all
    statistics.

    Parameters
    ----------
    smooth : float, default=1.0
        Smoothing strength (finite, ``>= 0``). ``0`` gives the plain
        per-category means; larger values pull every encoding toward
        ``global_mean``.

    Notes
    -----
    Differences from :class:`sklearn.preprocessing.TargetEncoder`:

    * **No cross-fitting.** scikit-learn's ``fit_transform`` encodes each
      training row with statistics from the other folds; featrs encodes the
      training rows with the full-data statistics, exactly as ``transform``
      does, so ``fit_transform(X, y)`` equals ``fit(X, y).transform(X)`` and
      exposes the target in the training features. Fit on a training split
      and apply ``transform`` to held-out data, or use the ``fit_transform``
      of :class:`LeaveOneOutEncoder` for leakage-free training encodings.
    * ``smooth`` is a number only (no ``"auto"``), default ``1.0``. With a
      numeric ``smooth`` the formula above is the one scikit-learn's ``fit``
      (and hence its ``transform``) uses for a continuous target.
    * The target must be numeric (it is used as ``Float64``); there is no
      multiclass encoding and no ``target_type``, ``cv`` or ``shuffle``.
    * Only ``String`` columns are encoded and the output keeps every input
      column (no ``categories`` parameter).
    """

    _native_name = "TargetEncoder"

    def __init__(self, *, smooth: float = 1.0) -> None:
        self.smooth = smooth


class LeaveOneOutEncoder(SupervisedMixin, _StringEncoder):
    """Replace each category by the target mean of the *other* rows with it.

    ``fit_transform(X, y)`` encodes the training rows: for every row and
    ``String`` column, the mean target of the other training rows of the same
    category::

        (category_sum - y_i + alpha * prior_i) / (category_n - 1 + alpha)

    where ``prior_i`` is the mean of every other usable target. A training
    row's encoding therefore never depends on its own target. A category
    seen once encodes as its prior. Encoded columns keep their names and
    positions and become ``Float64``; nulls stay null.

    ``transform(X)`` encodes any frame with the full-sample smoothed category
    means, ``(category_sum + alpha * global_mean) / (category_n + alpha)``,
    and encodes unseen categories as the global target mean, so the encoder
    can sit in a scikit-learn ``Pipeline`` that predicts on new data.

    Parameters
    ----------
    alpha : float, default=0.0
        Smoothing strength (finite, ``>= 0``) toward the prior. ``0`` gives
        the plain leave-one-out means.

    Notes
    -----
    scikit-learn has no leave-one-out encoder. As with its
    :class:`~sklearn.preprocessing.TargetEncoder`, ``fit_transform(X, y)``
    differs from ``fit(X, y).transform(X)`` on purpose: only ``fit_transform``
    leaves each row's own target out of its encoding.
    """

    _native_name = "LeaveOneOutEncoder"

    def __init__(self, *, alpha: float = 0.0) -> None:
        self.alpha = alpha

    def transform(self, X: Any) -> Any:
        """Encode ``X`` with the full-sample per-category target means.

        Categories not seen during ``fit`` encode as the global target mean;
        nulls stay null. Returns the same container type as ``X``, unless a
        different one was requested with :meth:`set_output` or, when it was not
        called, with scikit-learn's global ``transform_output``.
        """
        fitted = self._check_fitted()
        df, container = self._transform_input(X, fitted)
        # The native method is specific to this class, so it is not part of
        # the NativeTransformer protocol.
        native: Any = fitted.core
        return self._output(native.transform_unseen(df), container, df, fitted=fitted)

    def transform_unseen(self, X: Any) -> Any:
        """Deprecated alias of :meth:`transform`."""
        warnings.warn(
            "LeaveOneOutEncoder.transform_unseen is deprecated and will be removed; "
            "use transform, which now encodes any frame.",
            FutureWarning,
            stacklevel=2,
        )
        return self.transform(X)


class FeatureHasher(_ColumnSelection):
    """Hash the values of ``String`` columns into ``n_features`` signed buckets.

    Every non-null value is hashed (XXH3-64) to a bucket and a sign; the
    bucket's ``Float64`` column ``hashed_{i}`` is incremented by ``+1`` or
    ``-1``. No vocabulary is stored, so unseen values need no special
    handling. Only the ``hashed_*`` columns are returned.

    Parameters
    ----------
    n_features : int, default=1024
        Number of buckets (output columns), ``>= 1``.
    columns : str, sequence of str or None, default=None
        Columns to hash. ``None`` hashes every ``String`` column seen by
        ``fit``.
    field_aware : bool, default=False
        Hash each value together with its column name, so equal values in
        different columns are different features. By default only the value
        is hashed.
    max_output_cells : int or None, default=None
        Largest output (rows times ``n_features``) ``fit``/``transform``
        accept; ``None`` uses featrs' default of 100,000,000 cells.

    Notes
    -----
    Differences from :class:`sklearn.feature_extraction.FeatureHasher`:

    * featrs hashes with XXH3-64 (scikit-learn uses MurmurHash3), so bucket
      assignments differ; only the hashing-trick invariants are shared.
      Buckets are stable across featrs releases from 0.7.0 on.
    * Input is a frame of ``String`` columns (each cell is one feature with
      value 1), not dicts, pairs or token lists; there is no ``input_type``.
    * The sign is always alternating (``alternate_sign=True``), the output is
      dense, and the default ``n_features`` is ``1024`` instead of ``2**20``.
    """

    _native_name = "FeatureHasher"

    def __init__(
        self,
        *,
        n_features: int = 1024,
        columns: Sequence[str] | None = None,
        field_aware: bool = False,
        max_output_cells: int | None = None,
    ) -> None:
        self.n_features = n_features
        self.columns = columns
        self.field_aware = field_aware
        self.max_output_cells = max_output_cells

    def _native_params_for_fit(
        self,
        df: pl.DataFrame,
        selected_columns: tuple[str, ...] | _UnsetType | None = _UNSET,
    ) -> dict[str, Any]:
        return {
            "columns": self._selected_columns(df, selected_columns),
            "n_features": self.n_features,
            "field_aware": self.field_aware,
            "max_output_cells": self.max_output_cells,
        }


class RareCategoryGrouper(_ColumnSelection):
    """Relabel infrequent categories of ``String`` columns as ``other_label``.

    ``fit`` remembers, per column, the categories that reach
    ``min_frequency``. ``transform`` keeps those and relabels every other
    non-null value — rare during ``fit`` or never seen — to ``other_label``.
    Columns keep their names, positions and ``String`` dtype; unselected
    columns pass through.

    Parameters
    ----------
    columns : str, sequence of str or None, default=None
        Columns to group. ``None`` groups every ``String`` column seen by
        ``fit``.
    min_frequency : int or float, default=5
        An ``int`` keeps categories that occur at least this many times; a
        ``float`` in ``[0, 1]`` keeps categories whose share of the column's
        non-null values is at least this fraction (the scikit-learn
        ``min_frequency`` convention).
    other_label : str, default="Other"
        Label given to rare and unseen categories. It merges with an existing
        category of the same name.
    treat_null_as_rare : bool, default=False
        Relabel nulls to ``other_label`` too. By default they stay null.

    Notes
    -----
    scikit-learn has no standalone grouper; ``OneHotEncoder(min_frequency=...)``
    groups rare categories into an ``infrequent`` column. Unlike that, featrs
    also relabels categories unseen at fit time, and keeps the output as
    strings so any encoder can follow.
    """

    _native_name = "RareCategoryGrouper"

    def __init__(
        self,
        *,
        columns: Sequence[str] | None = None,
        min_frequency: float = 5,
        other_label: str = "Other",
        treat_null_as_rare: bool = False,
    ) -> None:
        self.columns = columns
        self.min_frequency = min_frequency
        self.other_label = other_label
        self.treat_null_as_rare = treat_null_as_rare

    def _native_params_for_fit(
        self,
        df: pl.DataFrame,
        selected_columns: tuple[str, ...] | _UnsetType | None = _UNSET,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "columns": self._selected_columns(df, selected_columns),
            "other_label": self.other_label,
            "treat_null_as_rare": self.treat_null_as_rare,
        }
        threshold = self.min_frequency
        if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
            raise ValueError(
                f"min_frequency must be an int (count) or a float (fraction), got {threshold!r}"
            )
        if isinstance(threshold, numbers.Integral):
            params["min_count"] = int(threshold)
        else:
            params["min_frequency"] = float(threshold)
        return params


class StringCleaner(_ColumnSelection):
    """Normalize the text of ``String`` columns.

    Operations run in this order on every non-null value: ``trim``,
    ``collapse_internal_ws``, ``case_style``, then each of ``replacements``
    in order. Columns keep their names, positions and ``String`` dtype;
    unselected columns pass through and nulls stay null. Every operation is
    off by default.

    Parameters
    ----------
    columns : str, sequence of str or None, default=None
        Columns to clean. ``None`` cleans every ``String`` column seen by
        ``fit``.
    trim : bool, default=False
        Strip leading and trailing Unicode whitespace.
    collapse_internal_ws : bool, default=False
        Replace each run of internal whitespace by one space (leading and
        trailing runs are left to ``trim``).
    case_style : {"original", "lower", "upper", "title", "camel"}, default="original"
        Case normalization. ``"title"`` capitalizes each word and joins words
        with one space; ``"camel"`` joins them without a separator
        (PascalCase).
    replacements : sequence of (str, str), default=()
        ``(pattern, replacement)`` pairs applied with Rust ``regex`` syntax.
        Replacements may reference groups as ``$1``, ``${name}``; ``$$`` is a
        literal dollar. An invalid pattern or a reference to a group the
        pattern does not define raises
        :class:`~featrs.exceptions.InvalidParameterError` at ``fit``.
    max_replacement_work : int or None, default=None
        Limit the total UTF-8 bytes added by regex replacements per transform.
        Each match counts only its positive growth across all rules, rows and
        selected columns. Zero forbids growth. ``None`` uses 256 MiB.

    Notes
    -----
    scikit-learn has no string cleaner. Patterns use Rust ``regex`` syntax,
    which has no look-around or backreferences (unlike Python's ``re``).
    """

    _native_name = "StringCleaner"
    # Older pickles lack this instance attribute.
    max_replacement_work: int | None = None

    def __init__(
        self,
        *,
        columns: Sequence[str] | None = None,
        trim: bool = False,
        collapse_internal_ws: bool = False,
        case_style: Literal["original", "lower", "upper", "title", "camel"] = "original",
        replacements: Sequence[tuple[str, str]] = (),
        max_replacement_work: int | None = None,
    ) -> None:
        self.columns = columns
        self.trim = trim
        self.collapse_internal_ws = collapse_internal_ws
        self.case_style = case_style
        self.replacements = replacements
        self.max_replacement_work = max_replacement_work

    def _native_params_for_fit(
        self,
        df: pl.DataFrame,
        selected_columns: tuple[str, ...] | _UnsetType | None = _UNSET,
    ) -> dict[str, Any]:
        if isinstance(self.replacements, str):
            raise ValueError("replacements must be a sequence of (pattern, replacement) pairs")
        pairs = []
        for pair in self.replacements:
            if isinstance(pair, str) or len(pair) != 2:
                raise ValueError(
                    f"each replacement must be a (pattern, replacement) pair, got {pair!r}"
                )
            pattern, replacement = pair
            pairs.append((pattern, replacement))
        return {
            "columns": self._selected_columns(df, selected_columns),
            "trim": self.trim,
            "collapse_internal_ws": self.collapse_internal_ws,
            "case_style": self.case_style,
            "replacements": pairs,
            "max_replacement_work": self.max_replacement_work,
        }
