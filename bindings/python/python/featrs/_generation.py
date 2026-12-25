"""Feature generation: PolynomialFeatures, InteractionFeatures, RatioFeatures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

from ._base import FeatrsTransformer

__all__ = ["InteractionFeatures", "PolynomialFeatures", "RatioFeatures"]


def _columns(columns: Sequence[str] | None) -> list[str] | None:
    if columns is None:
        return None
    if isinstance(columns, str):
        # A bare string is a sequence of characters; name it as one column.
        return [columns]
    return [str(c) for c in columns]


class PolynomialFeatures(FeatrsTransformer):
    """Generate polynomial and interaction terms of the ``Float64`` features.

    With ``degree=2`` and features ``[a, b]`` the generated terms are
    ``a, b, a², a·b, b²`` plus an optional bias column of ones.

    Parameters
    ----------
    degree : int, default=2
        Maximum total degree, ``>= 1``.
    interaction_only : bool, default=False
        If True, only products of distinct features (``a·b``, ``a·b·c``, ...)
        are generated, no powers (``a²``).
    include_bias : bool, default=True
        Include a ``bias`` column of ones.

    Notes
    -----
    The values match :class:`sklearn.preprocessing.PolynomialFeatures` with the
    same parameters; the names and order of the output columns differ:

    * Names: ``bias`` (scikit-learn: ``1``), ``a``, ``a^2`` for ``a²``,
      ``a_b_inter`` for ``a·b`` (scikit-learn: ``a b``), and ``a^2_b_inter``
      for ``a²·b`` (scikit-learn: ``a^2 b``).
    * Order: ``bias`` first, then terms grouped by total degree, but within a
      degree featrs orders terms differently (degree 2 on ``[a, b]`` gives
      ``bias, b, a, b^2, a_b_inter, a^2``; scikit-learn gives
      ``1, a, b, a^2, a b, b^2``). Use :meth:`get_feature_names_out` to map
      columns.
    * Only ``Float64`` columns are expanded. Other columns of a Polars or
      pandas frame are passed through unchanged after the generated terms;
      scikit-learn rejects non-numeric input.
    * Missing values propagate: a term involving a ``null`` is ``null``
      (``NaN`` in NumPy/pandas output).
    * At most one million terms are generated; a larger expansion fails at
      ``fit`` with :class:`~featrs.exceptions.InvalidInputError`.
    """

    _native_name = "PolynomialFeatures"
    _columns_in_names: ClassVar[Literal["first", "all", "none"]] = "all"

    def __init__(
        self, *, degree: int = 2, interaction_only: bool = False, include_bias: bool = True
    ) -> None:
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias


class InteractionFeatures(FeatrsTransformer):
    """Append the pairwise products ``a·b`` of ``Float64`` features.

    The input columns are kept and one column ``{a}_x_{b}`` is appended for
    every pair, in column order. Equivalent in values to
    ``PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)``
    without the degree-1 terms being regenerated.

    Parameters
    ----------
    columns : sequence of str or None, default=None
        Columns to combine, in the order pairs are generated. ``None`` uses
        every ``Float64`` column seen in ``fit``. Each named column must be
        ``Float64``.
    include_self_products : bool, default=False
        Also append the squares ``{a}_x_{a}``.

    Notes
    -----
    A generated name that collides with an input column fails ``fit`` with
    :class:`~featrs.exceptions.InvalidInputError`. NumPy input has columns
    ``x0, x1, ...``. scikit-learn has no dedicated equivalent.
    """

    _native_name = "InteractionFeatures"
    _columns_in_names: ClassVar[Literal["first", "all", "none"]] = "all"

    def __init__(
        self, *, columns: Sequence[str] | None = None, include_self_products: bool = False
    ) -> None:
        self.columns = columns
        self.include_self_products = include_self_products

    def _native_params(self) -> dict[str, Any]:
        return {
            "columns": _columns(self.columns),
            "include_self_products": self.include_self_products,
        }


class RatioFeatures(FeatrsTransformer):
    """Append the ratios ``a / b`` of pairs of ``Float64`` features.

    The input columns are kept and one column ``{a}_div_{b}`` is appended for
    every pair ``a < b`` in **lexicographic** name order (whatever the input
    or ``columns`` order).

    Parameters
    ----------
    columns : sequence of str or None, default=None
        Columns to combine. ``None`` uses every ``Float64`` column seen in
        ``fit``. Each named column must be ``Float64``.
    include_reciprocal : bool, default=False
        Also append ``{b}_div_{a}`` right after each ``{a}_div_{b}``.
    epsilon : float, default=1e-12
        Floor added to the divisor with the divisor's sign,
        ``a / (b + copysign(epsilon, b))``, so a zero divisor gives a large
        finite value when the quotient fits in ``Float64``. A finite quotient
        that overflows (such as ``1e300 / 1e-12``) raises
        ``ComputationError``. ``0`` disables the floor (division by zero gives
        ``±inf`` or ``NaN``). Must be finite and non-negative.

    Notes
    -----
    A missing dividend or divisor gives a missing ratio; ``NaN`` propagates.
    scikit-learn has no equivalent.
    """

    _native_name = "RatioFeatures"
    _columns_in_names: ClassVar[Literal["first", "all", "none"]] = "all"

    def __init__(
        self,
        *,
        columns: Sequence[str] | None = None,
        include_reciprocal: bool = False,
        epsilon: float = 1e-12,
    ) -> None:
        self.columns = columns
        self.include_reciprocal = include_reciprocal
        self.epsilon = epsilon

    def _native_params(self) -> dict[str, Any]:
        return {
            "columns": _columns(self.columns),
            "include_reciprocal": self.include_reciprocal,
            "epsilon": float(self.epsilon),
        }
