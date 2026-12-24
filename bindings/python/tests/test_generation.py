"""Feature generation: parity with scikit-learn, edge cases, properties."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn import preprocessing as skp

import featrs
from featrs.exceptions import ComputationError, InvalidInputError, InvalidParameterError


def _powers(name: str, n_features: int) -> tuple[int, ...]:
    """The exponent vector a featrs PolynomialFeatures column name stands for.

    Names (for inputs ``x0, x1, ...``): ``bias``, ``x0``, ``x0^3`` (cube),
    ``x0^2_x2_inter`` (product of more than one feature).
    """
    powers = [0] * n_features
    if name == "bias":
        return tuple(powers)
    for part in name.removesuffix("_inter").split("_"):
        column, _, exponent = part.partition("^")
        powers[int(column[1:])] = int(exponent or 1)
    return tuple(powers)


@pytest.mark.parametrize(
    ("degree", "interaction_only", "include_bias"),
    [
        (1, False, True),
        (2, False, True),
        (2, False, False),
        (2, True, True),
        (3, True, False),
        (3, False, True),
        (4, True, True),
        (4, False, False),
    ],
)
def test_polynomial_features_parity(degree, interaction_only, include_bias, rng) -> None:
    X = rng.normal(0, 2, (100, 4))
    params = {"degree": degree, "interaction_only": interaction_only, "include_bias": include_bias}
    ours = featrs.PolynomialFeatures(**params).fit(X)
    theirs = skp.PolynomialFeatures(**params).fit(X)
    out = ours.transform(X)
    expected = theirs.transform(X)
    names = list(ours.get_feature_names_out())
    assert len(names) == expected.shape[1] == out.shape[1]
    # Same terms, different names and order: match columns by exponent vector.
    sk_index = {tuple(int(p) for p in row): j for j, row in enumerate(theirs.powers_)}
    for i, name in enumerate(names):
        j = sk_index[_powers(name, X.shape[1])]
        np.testing.assert_allclose(out[:, i], expected[:, j], rtol=1e-12)


def test_polynomial_features_names_and_order() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    out = featrs.PolynomialFeatures().fit_transform(df)
    assert out.columns == ["bias", "b", "a", "b^2", "a_b_inter", "a^2"]
    assert out.row(1) == (1.0, 4.0, 2.0, 16.0, 8.0, 4.0)


def test_polynomial_features_passes_other_columns_through() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0], "id": [7, 8], "s": ["u", "v"]})
    out = featrs.PolynomialFeatures(include_bias=False).fit_transform(df)
    assert out.columns == ["a", "a^2", "id", "s"]
    assert out["s"].to_list() == ["u", "v"]


def test_polynomial_features_nulls_propagate() -> None:
    df = pl.DataFrame({"a": [1.0, None, 3.0], "b": [2.0, 2.0, None]})
    out = featrs.PolynomialFeatures(include_bias=False).fit_transform(df)
    assert out["a_b_inter"].to_list() == [2.0, None, None]
    assert out["a^2"].to_list() == [1.0, None, 9.0]
    arr = featrs.PolynomialFeatures().fit_transform(df.to_numpy())
    assert np.isnan(arr[1]).sum() == 3  # x0, x0^2 and the interaction


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"degree": 0}, "degree must be >= 1"),
        ({"degree": -1}, "negative"),
    ],
)
def test_polynomial_features_invalid_degree(params, match) -> None:
    est = featrs.PolynomialFeatures(**params)
    with pytest.raises(InvalidParameterError, match=match):
        est.fit(np.ones((3, 2)))


def test_polynomial_features_degree_three_names_every_power() -> None:
    df = pl.DataFrame({"a": [2.0], "b": [3.0]})
    out = featrs.PolynomialFeatures(degree=3, include_bias=False).fit_transform(df)
    assert out.columns == [
        "b", "a", "b^2", "a_b_inter", "a^2", "b^3", "a_b^2_inter", "a^2_b_inter", "a^3",
    ]  # fmt: skip
    assert out.row(0) == (3.0, 2.0, 9.0, 6.0, 4.0, 27.0, 18.0, 12.0, 8.0)


def test_polynomial_features_bias_name_collision() -> None:
    df = pl.DataFrame({"bias": [1.0, 2.0], "b": [3.0, 4.0]})
    with pytest.raises(InvalidInputError, match="bias"):
        featrs.PolynomialFeatures().fit(df)
    assert featrs.PolynomialFeatures(include_bias=False).fit_transform(df).width == 5


def test_polynomial_features_requires_float_columns() -> None:
    with pytest.raises(InvalidInputError, match="no Float64 columns"):
        featrs.PolynomialFeatures().fit(pl.DataFrame({"n": [1, 2]}))


def test_polynomial_features_refit_with_new_params(rng) -> None:
    X = rng.normal(0, 1, (10, 3))
    est = featrs.PolynomialFeatures().fit(X)
    assert est.transform(X).shape[1] == 10
    est.set_params(degree=3, interaction_only=True, include_bias=False).fit(X)
    assert est.transform(X).shape[1] == 7
    est.fit(X[:, :2])
    assert est.transform(X[:, :2]).shape[1] == 3


# ---------------------------------------------------------------------------
# InteractionFeatures
# ---------------------------------------------------------------------------


def test_interaction_features_values_and_names() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, -1.0], "s": ["x", "y"]})
    out = featrs.InteractionFeatures().fit_transform(df)
    assert out.columns == ["a", "b", "c", "s", "a_x_b", "a_x_c", "b_x_c"]
    assert out["b_x_c"].to_list() == [15.0, -4.0]
    out = featrs.InteractionFeatures(columns=["c", "a"], include_self_products=True).fit_transform(
        df
    )
    assert out.columns == ["a", "b", "c", "s", "c_x_c", "c_x_a", "a_x_a"]


def test_interaction_features_match_polynomial_interactions(rng) -> None:
    X = rng.normal(0, 1, (50, 4))
    ours = featrs.InteractionFeatures().fit_transform(X)
    theirs = skp.PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    expected = theirs.fit_transform(X)  # x0..x3, then the pairs in the same order
    np.testing.assert_allclose(ours, expected, rtol=1e-12)


def test_interaction_features_errors() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0], "n": [1, 2]})
    with pytest.raises(InvalidInputError, match="'missing'"):
        featrs.InteractionFeatures(columns=["a", "missing"]).fit(df)
    with pytest.raises(InvalidInputError, match="Float64"):
        featrs.InteractionFeatures(columns=["a", "n"]).fit(df)
    with pytest.raises(InvalidParameterError, match="columns must not be empty"):
        featrs.InteractionFeatures(columns=[]).fit(df)
    with pytest.raises(InvalidInputError, match="collides"):
        featrs.InteractionFeatures().fit(pl.DataFrame({"a": [1.0], "b": [2.0], "a_x_b": [3.0]}))


# ---------------------------------------------------------------------------
# RatioFeatures
# ---------------------------------------------------------------------------


def test_ratio_features_values_order_and_epsilon() -> None:
    df = pl.DataFrame({"c": [6.0, 0.0], "a": [3.0, 1.0], "b": [0.0, -2.0]})
    out = featrs.RatioFeatures().fit_transform(df)
    # Pairs in lexicographic order of the names, whatever the input order.
    assert out.columns == ["c", "a", "b", "a_div_b", "a_div_c", "b_div_c"]
    eps = 1e-12
    np.testing.assert_allclose(out["a_div_b"].to_numpy(), [3.0 / eps, 1.0 / (-2.0 - eps)])
    np.testing.assert_allclose(out["b_div_c"].to_numpy(), [0.0, -2.0 / eps])


def test_ratio_features_reciprocal_and_zero_epsilon() -> None:
    df = pl.DataFrame({"x": [2.0, 1.0], "y": [4.0, 0.0]})
    out = featrs.RatioFeatures(include_reciprocal=True, epsilon=0.0).fit_transform(df)
    assert out.columns == ["x", "y", "x_div_y", "y_div_x"]
    assert out["x_div_y"].to_list() == [0.5, np.inf]
    assert out["y_div_x"].to_list() == [2.0, 0.0]


def test_ratio_features_zero_divisor_overflow_raises() -> None:
    # 1e300 / 1e-12 is outside the Float64 range (issue #639).
    df = pl.DataFrame({"a": [1e300], "b": [0.0]})
    with pytest.raises(ComputationError, match="overflow"):
        featrs.RatioFeatures().fit_transform(df)


def test_ratio_features_missing_values() -> None:
    df = pl.DataFrame({"x": [2.0, None, np.nan], "y": [4.0, 1.0, 1.0]})
    out = featrs.RatioFeatures().fit_transform(df)["x_div_y"]
    assert out[1] is None
    assert np.isnan(out[2])


@pytest.mark.parametrize("epsilon", [-1e-9, float("inf"), float("nan")])
def test_ratio_features_invalid_epsilon(epsilon: float) -> None:
    with pytest.raises(InvalidParameterError, match="epsilon"):
        featrs.RatioFeatures(epsilon=epsilon).fit(np.ones((2, 2)))


def test_generators_reject_empty_input() -> None:
    for est in (featrs.PolynomialFeatures(), featrs.InteractionFeatures(), featrs.RatioFeatures()):
        with pytest.raises(InvalidInputError, match="0 sample"):
            est.fit(pl.DataFrame({"a": []}, schema={"a": pl.Float64}))


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

_values = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False)


@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, st.tuples(st.integers(1, 20), st.integers(1, 5)), elements=_values))
def test_property_interactions_are_pairwise_products(X: np.ndarray) -> None:
    out = featrs.InteractionFeatures().fit_transform(X)
    n = X.shape[1]
    assert out.shape == (X.shape[0], n + n * (n - 1) // 2)
    np.testing.assert_array_equal(out[:, :n], X)
    col = n
    for i in range(n):
        for j in range(i + 1, n):
            np.testing.assert_array_equal(out[:, col], X[:, i] * X[:, j])
            col += 1


@settings(max_examples=40, deadline=None)
@given(
    arrays(np.float64, st.tuples(st.integers(1, 20), st.integers(1, 4)), elements=_values),
    st.booleans(),
)
def test_property_polynomial_matches_sklearn(X: np.ndarray, include_bias: bool) -> None:
    ours = featrs.PolynomialFeatures(include_bias=include_bias).fit(X)
    theirs = skp.PolynomialFeatures(include_bias=include_bias).fit(X)
    sk_index = {tuple(int(p) for p in row): j for j, row in enumerate(theirs.powers_)}
    order = [sk_index[_powers(n, X.shape[1])] for n in ours.get_feature_names_out()]
    np.testing.assert_allclose(
        ours.transform(X), theirs.transform(X)[:, order], rtol=1e-12, atol=1e-9
    )
