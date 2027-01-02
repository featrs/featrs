"""Automatic type detection: AutoTypeDetector."""

from __future__ import annotations

from typing import Protocol, cast

from ._base import FeatrsTransformer

__all__ = ["AutoTypeDetector"]


class _Typed(Protocol):
    def column_types(self) -> list[tuple[str, str]] | None: ...


class AutoTypeDetector(FeatrsTransformer):
    """Detect each column's type and encode string columns accordingly.

    In ``fit`` every column is classified:

    * ``"numeric"``: any numeric dtype, a string column whose sampled values
      mostly parse as numbers or ISO 8601 dates (at least
      ``numeric_string_threshold`` of the first 1000 non-null values), and
      any other dtype. Passed through unchanged (no scaling, no parsing).
    * ``"categorical"``: other string columns with fewer than
      ``cat_threshold`` distinct values. One-hot encoded.
    * ``"high_cardinality"``: other string columns. Feature-hashed into
      ``hash_buckets`` columns named ``<column>_hashed_<i>``.

    Encoded columns replace their source column in place; the encoders are
    learned in ``fit`` and reused by ``transform``.

    Parameters
    ----------
    cat_threshold : int, default=20
        String columns with fewer distinct values than this are one-hot
        encoded; others are hashed.
    hash_buckets : int, default=100
        Number of hash columns for a high-cardinality column, ``>= 1``.
    numeric_string_threshold : float, default=0.95
        Fraction of sampled string values that must parse as a number or an
        ISO 8601 date for the column to count as numeric, in ``[0, 1]``.
    max_output_cells : int, default=100_000_000
        Largest dense output (rows * columns) allowed per encoded column,
        one-hot or hashed. Exceeding it fails: with
        :class:`~featrs.exceptions.InvalidInputError` for a one-hot column,
        and with :class:`~featrs.exceptions.ComputationError` (wrapping the
        hasher's error) for a hashed one.

    Attributes
    ----------
    column_types_ : dict of str to str
        Detected type of each input column, in input order:
        ``"numeric"``, ``"categorical"`` or ``"high_cardinality"``.

    Notes
    -----
    A fitted ``AutoTypeDetector`` cannot be pickled: its fitted encoders are
    chosen at run time and featrs cannot serialize them. Pickle it before
    fitting, or refit after loading. scikit-learn has no equivalent; the
    closest is a ``ColumnTransformer`` with ``OneHotEncoder`` and
    ``FeatureHasher`` on hand-picked columns.
    """

    _native_name = "AutoTypeDetector"
    _unpicklable_reason = (
        "its fitted encoders are chosen at fit time and featrs cannot serialize them yet"
    )
    _array_dtype = "infer"
    _accepts_strings = True
    _casts_categoricals = True

    def __init__(
        self,
        *,
        cat_threshold: int = 20,
        hash_buckets: int = 100,
        numeric_string_threshold: float = 0.95,
        max_output_cells: int = 100_000_000,
    ) -> None:
        self.cat_threshold = cat_threshold
        self.hash_buckets = hash_buckets
        self.numeric_string_threshold = numeric_string_threshold
        self.max_output_cells = max_output_cells

    @property
    def column_types_(self) -> dict[str, str]:
        """Detected type of each input column from the last fit."""
        core = cast("_Typed", self._check_fitted().core)
        return dict(core.column_types() or [])
