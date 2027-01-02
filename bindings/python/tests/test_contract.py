"""The estimator contract, checked for every registered transformer.

Each transformer family registers example inputs in ``cases_<family>.py``;
every test here runs once per case.
"""

from __future__ import annotations

import copy
import pickle
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.base import clone

import featrs
from featrs.exceptions import (
    ComputationError,
    InvalidInputError,
    InvalidParameterError,
    NotFittedError,
    SerializationError,
)

from cases import Case, all_cases
from conftest import assert_frame_close

CASES = all_cases()


def _fit(case: Case):
    est = case.make()
    est.fit(case.X, case.y)
    return est


@pytest.fixture(params=CASES, ids=[c.id for c in CASES])
def case(request: pytest.FixtureRequest) -> Case:
    return request.param


def test_columns_accepts_a_plain_string(case: Case) -> None:
    """``columns="a"`` means ``columns=["a"]`` in every transformer."""
    if "columns" not in case.make().get_params():
        pytest.skip("no columns parameter")

    def outcome(columns):
        est = case.make().set_params(columns=columns)
        try:
            return est.fit(case.X, case.y).transform(case.X)
        except InvalidInputError as error:  # a dtype it does not read, say
            return str(error)

    results = [(outcome(name), outcome([name])) for name in case.X.columns]
    assert any(isinstance(expected, pl.DataFrame) for _, expected in results)
    for actual, expected in results:
        if isinstance(expected, str):
            assert actual == expected
        else:
            assert_frame_close(actual, expected)


def test_every_public_transformer_has_a_case() -> None:
    covered = {type(c.make()).__name__ for c in CASES}
    public = {
        name
        for name in featrs.__all__
        if isinstance(getattr(featrs, name), type)
        and issubclass(getattr(featrs, name), featrs.FeatrsTransformer)
        and getattr(featrs, name) is not featrs.FeatrsTransformer
    }
    assert public - covered == set()


def test_fit_returns_self(case: Case) -> None:
    est = case.make()
    assert est.fit(case.X, case.y) is est


def test_fit_transform_matches_fit_then_transform(case: Case) -> None:
    if not case.transform_matches_fit_transform:
        pytest.skip("transformer treats training rows specially in fit_transform")
    a = case.make().fit_transform(case.X, case.y)
    b = _fit(case).transform(case.X)
    assert_frame_close(a, b)


def test_output_columns_match_feature_names_out(case: Case) -> None:
    est = _fit(case)
    out = est.transform(case.X)
    assert list(est.get_feature_names_out()) == out.columns
    assert est.n_features_in_ == case.X.width
    assert list(est.feature_names_in_) == case.X.columns


@pytest.mark.parametrize("names", [("a", "b"), ("*", "^none$"), ("*", "b")])
@pytest.mark.parametrize("input_kind", ["polars", "pandas"])
@pytest.mark.parametrize("output_kind", ["polars", "pandas", "numpy"])
def test_reordered_named_inputs_match_fitted_feature_order(names, input_kind, output_kind) -> None:
    X = pl.DataFrame({names[0]: [0.0, 2.0], names[1]: [12.0, 8.0]})
    reordered = X[list(reversed(names))]
    if input_kind == "pandas":
        X = X.to_pandas()
        reordered = reordered.to_pandas()
    est = featrs.StandardScaler().set_output(transform=output_kind).fit(X)
    expected = est.transform(X)
    out = est.transform(reordered)
    assert list(est.get_feature_names_out()) == list(names)
    if output_kind == "numpy":
        np.testing.assert_array_equal(out, expected)
    elif output_kind == "polars":
        # Polars 1.28's assert_frame_equal calls F.col(name) internally, which
        # interprets regex column names like "^none$" as selectors.
        assert list(out.columns) == list(expected.columns)
        assert out.schema == expected.schema
        np.testing.assert_allclose(out.to_numpy(), expected.to_numpy(), equal_nan=True)
    else:
        pd.testing.assert_frame_equal(out, expected)


@pytest.mark.parametrize("names", [("*", "^none$"), ("*", "b")])
def test_output_alignment_uses_literal_column_names(names) -> None:
    X = pl.DataFrame({names[0]: [1.0, 3.0], names[1]: [4.0, 2.0]})
    est = featrs.StandardScaler().set_output(transform="numpy").fit(X)
    # Exercise the output-alignment fallback independently of input reordering.
    reordered, container = est._to_polars(X[list(reversed(names))])
    out = est._output(reordered, container, reordered)
    np.testing.assert_array_equal(out, X.to_numpy())


def test_reordered_named_columns_across_transformers(case: Case) -> None:
    if case.X.width < 2:
        pytest.skip("needs multiple input columns")
    est = _fit(case)
    expected = est.transform(case.X)
    reordered = case.X.select(case.X.columns[::-1])
    assert_frame_close(est.transform(reordered), expected)


def test_extra_passthrough_columns_require_named_output() -> None:
    X = pl.DataFrame({"a": [0.0, 2.0], "b": [12.0, 8.0]})
    extra = X.with_columns(pl.lit("note").alias("extra"))
    est = featrs.StandardScaler().fit(X)
    assert est.transform(extra).columns == ["a", "b", "extra"]
    est.set_output(transform="numpy")
    with pytest.raises(InvalidInputError, match=r"NumPy output.*get_feature_names_out"):
        est.transform(extra)


def test_extra_columns_dropped_by_transform_can_use_numpy_output() -> None:
    X = pl.DataFrame({"a": [0.0, 2.0], "b": [12.0, 8.0]})
    est = featrs.VarianceThreshold().set_output(transform="numpy").fit(X)
    extra = X.select("b", "a").with_columns(pl.lit("note").alias("extra"))
    np.testing.assert_array_equal(est.transform(extra), est.transform(X))


def test_unfitted_transform_raises(case: Case) -> None:
    est = case.make()
    with pytest.raises(NotFittedError):
        est.transform(case.X)
    with pytest.raises(NotFittedError):
        est.get_feature_names_out()
    # sklearn's contract: also a ValueError and an AttributeError.
    assert issubclass(NotFittedError, ValueError)
    assert issubclass(NotFittedError, AttributeError)


def test_clone_and_params(case: Case) -> None:
    est = case.make()
    params = est.get_params()
    cloned = clone(est)
    assert type(cloned) is type(est)
    assert cloned.get_params().keys() == params.keys()
    for k, v in params.items():
        assert cloned.get_params()[k] == v
    # set_params round trip
    assert est.set_params(**params) is est
    with pytest.raises(ValueError, match="Invalid parameter"):
        est.set_params(not_a_parameter=1)
    assert type(est).__name__ in repr(est)


def test_clone_of_fitted_is_unfitted(case: Case) -> None:
    est = _fit(case)
    cloned = clone(est)
    with pytest.raises(NotFittedError):
        cloned.transform(case.X)


def test_pickle_round_trip(case: Case) -> None:
    unfitted = pickle.loads(pickle.dumps(case.make()))
    assert unfitted.get_params().keys() == case.make().get_params().keys()

    est = _fit(case)
    if not case.picklable:
        with pytest.raises(SerializationError):
            pickle.dumps(est)
        return
    expected = est.transform(case.X)
    for protocol in (2, pickle.HIGHEST_PROTOCOL):
        restored = pickle.loads(pickle.dumps(est, protocol=protocol))
        assert_frame_close(restored.transform(case.X), expected, rtol=0, atol=0)
        assert list(restored.get_feature_names_out()) == list(est.get_feature_names_out())
    assert_frame_close(copy.deepcopy(est).transform(case.X), expected, rtol=0, atol=0)


def test_corrupt_pickle_payload_raises(case: Case) -> None:
    if not case.picklable:
        pytest.skip("not picklable")
    est = _fit(case)
    state = est.__getstate__()
    state["_core_bytes"] = state["_core_bytes"][:12] + b"\x00garbage"
    restored = type(est).__new__(type(est))
    with pytest.raises(SerializationError):
        restored.__setstate__(state)


def test_pandas_round_trip(case: Case) -> None:
    est = _fit(case)
    expected = est.transform(case.X)
    pdf = case.X.to_pandas()
    pdf.index = pd.RangeIndex(100, 100 + len(pdf))
    out = est.transform(pdf)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == expected.columns
    assert out.index.equals(pdf.index) or len(out) != len(pdf)
    assert_frame_close(pl.from_pandas(out.reset_index(drop=True)), expected, rtol=1e-12)


def test_set_output(case: Case) -> None:
    est = _fit(case)
    expected = est.transform(case.X)
    assert isinstance(est.set_output(transform="pandas").transform(case.X), pd.DataFrame)
    arr = est.set_output(transform="numpy").transform(case.X)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == expected.shape
    assert isinstance(est.set_output(transform="polars").transform(case.X), pl.DataFrame)
    assert isinstance(est.set_output(transform="default").transform(case.X), pl.DataFrame)
    with pytest.raises(ValueError, match="transform must be one of"):
        est.set_output(transform="arrow")


def test_global_transform_output_applies_without_set_output() -> None:
    import sklearn

    X = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
    est = featrs.StandardScaler().fit(X)
    with sklearn.config_context(transform_output="pandas"):
        assert isinstance(est.transform(X), pd.DataFrame)
        assert isinstance(est.set_output(transform="polars").transform(X), pl.DataFrame)
    with sklearn.config_context(transform_output="default"):
        assert isinstance(featrs.StandardScaler().fit(X).transform(X), pl.DataFrame)


def test_partly_imported_sklearn_keeps_the_input_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    X = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
    est = featrs.StandardScaler().fit(X)
    monkeypatch.setitem(sys.modules, "sklearn", types.ModuleType("sklearn"))
    assert isinstance(est.transform(X), pl.DataFrame)


def test_integer_code_encoders_do_not_claim_to_preserve_float64() -> None:
    for cls in [featrs.OrdinalEncoder, featrs.CountEncoder, featrs.BinaryEncoder]:
        assert cls().__sklearn_tags__().transformer_tags.preserves_dtype == []
    tags = featrs.StandardScaler().__sklearn_tags__()
    assert tags.transformer_tags.preserves_dtype == ["float64"]


def test_numpy_input(case: Case) -> None:
    if not case.numpy_ok:
        pytest.skip("needs non-numeric columns")
    arr = case.X.to_numpy()
    est = case.make()
    est.fit(arr, case.y)
    out = est.transform(arr)
    assert isinstance(out, np.ndarray)
    assert not hasattr(est, "feature_names_in_")
    assert est.n_features_in_ == arr.shape[1]
    assert out.shape[1] == len(est.get_feature_names_out())
    with pytest.raises(ValueError, match="features"):
        est.transform(arr[:, :-1] if arr.shape[1] > 1 else np.hstack([arr, arr]))


def test_refit_replaces_state(case: Case) -> None:
    est = _fit(case)
    first = est.transform(case.X)
    est.fit(case.X, case.y)
    assert_frame_close(est.transform(case.X), first, rtol=0, atol=0)


def test_failed_fit_leaves_unfitted_estimator_clean() -> None:
    est = featrs.StandardScaler()
    with pytest.raises(ComputationError):
        est.fit(pl.DataFrame({"x": [1.0, 2.0], "const": [5.0, 5.0]}))
    assert not est.__sklearn_is_fitted__()
    assert not hasattr(est, "n_features_in_")
    assert not hasattr(est, "feature_names_in_")
    with pytest.raises(NotFittedError):
        est.transform(pl.DataFrame({"x": [1.0, 2.0]}))


def test_failed_refit_preserves_prior_fitted_state() -> None:
    X_ok = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
    X_const = pl.DataFrame({"x": [1.0, 2.0], "const": [5.0, 5.0]})
    scaler = featrs.StandardScaler().fit(X_ok)
    expected = scaler.transform(X_ok)

    with pytest.raises(ComputationError):
        scaler.fit(X_const)
    assert scaler.__sklearn_is_fitted__()
    assert scaler.n_features_in_ == 1
    assert list(scaler.feature_names_in_) == ["a"]
    assert_frame_close(scaler.transform(X_ok), expected, rtol=0, atol=0)

    with pytest.raises(ComputationError):
        scaler.fit_transform(X_const)
    assert scaler.__sklearn_is_fitted__()
    assert scaler.n_features_in_ == 1
    assert list(scaler.feature_names_in_) == ["a"]
    assert_frame_close(scaler.transform(X_ok), expected, rtol=0, atol=0)

    # Named -> unnamed failure keeps feature_names_in_; unnamed -> named keeps it absent.
    with pytest.raises(ComputationError):
        scaler.fit(np.array([[1.0, 5.0], [2.0, 5.0]]))
    assert list(scaler.feature_names_in_) == ["a"]

    arr_ok = np.array([[1.0], [2.0], [3.0]])
    arr_scaler = featrs.StandardScaler().fit(arr_ok)
    arr_expected = arr_scaler.transform(arr_ok)
    with pytest.raises(ComputationError):
        arr_scaler.fit(X_const)
    assert arr_scaler.__sklearn_is_fitted__()
    assert arr_scaler.n_features_in_ == 1
    assert not hasattr(arr_scaler, "feature_names_in_")
    np.testing.assert_array_equal(arr_scaler.transform(arr_ok), arr_expected)


def test_failed_refit_preserves_supervised_and_frame_dependent_estimators() -> None:
    X_sel = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y_sel = [0, 1, 0, 1]
    sel = featrs.SelectKBest(k=1).fit(X_sel, y_sel)
    expected_sel = sel.transform(X_sel)
    with pytest.raises(InvalidInputError, match="inconsistent numbers of samples"):
        sel.fit(pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}), [0])
    assert sel.__sklearn_is_fitted__()
    assert sel.n_features_in_ == 1
    assert list(sel.feature_names_in_) == ["a"]
    assert_frame_close(sel.transform(X_sel), expected_sel, rtol=0, atol=0)

    sel.set_params(k=0)
    with pytest.raises(InvalidParameterError):
        sel.fit(pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [4.0, 3.0, 2.0, 1.0]}), y_sel)
    assert sel.__sklearn_is_fitted__()
    assert sel.n_features_in_ == 1
    assert list(sel.feature_names_in_) == ["a"]
    assert_frame_close(sel.transform(X_sel), expected_sel, rtol=0, atol=0)

    # _ColumnSelection (_encoding.py): no leaked _string_columns or torn metadata,
    # and categorical casting still follows the fitted column selection after set_params.
    X_cat = pl.DataFrame({"city": pl.Series(["a", "a", "b"], dtype=pl.Categorical)})
    grouper = featrs.RareCategoryGrouper(min_frequency=2).fit(X_cat)
    expected_cat = grouper.transform(X_cat)
    grouper.set_params(columns=["missing"])
    with pytest.raises(InvalidInputError):
        grouper.fit(X_cat)
    assert grouper.__sklearn_is_fitted__()
    assert grouper.n_features_in_ == 1
    assert list(grouper.feature_names_in_) == ["city"]
    assert "_string_columns" not in grouper.__dict__
    assert_frame_close(grouper.transform(X_cat), expected_cat, rtol=0, atol=0)
    restored_grouper = pickle.loads(pickle.dumps(grouper))
    assert_frame_close(restored_grouper.transform(X_cat), expected_cat, rtol=0, atol=0)

    # _WindowTransformer (_time_series.py) and _Vectorizer (_text.py).
    X_ts = pl.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]})
    roll = featrs.RollingAggregator(window=2).fit(X_ts)
    expected_ts = roll.transform(X_ts)
    with pytest.raises(InvalidInputError):
        roll.fit(pl.DataFrame({"s1": ["a", "b"], "s2": ["c", "d"]}))
    assert roll.__sklearn_is_fitted__()
    assert roll.n_features_in_ == 1
    assert list(roll.feature_names_in_) == ["v"]
    assert_frame_close(roll.transform(X_ts), expected_ts, rtol=0, atol=0)

    X_txt = pl.DataFrame({"doc": ["alpha beta", "beta gamma"]})
    vec = featrs.CountVectorizer().fit(X_txt)
    expected_txt = vec.transform(X_txt)
    with pytest.raises(InvalidInputError):
        vec.fit(pl.DataFrame({"d1": ["a"], "d2": ["b"]}))
    assert vec.__sklearn_is_fitted__()
    assert vec.n_features_in_ == 1
    assert list(vec.feature_names_in_) == ["doc"]
    assert_frame_close(vec.transform(X_txt), expected_txt, rtol=0, atol=0)


def test_failed_fit_transform_output_conversion_preserves_prior_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import featrs._base as base_mod

    X_first = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    X_second = pl.DataFrame({"b": [10.0, 20.0, 30.0, 40.0], "c": [5.0, 15.0, 25.0, 35.0]})
    y = [0, 1, 0, 1]

    scaler = featrs.StandardScaler().fit(X_first)
    expected_scaler = scaler.transform(X_first)
    sel = featrs.SelectKBest(k=1).fit(X_first, y)
    expected_sel = sel.transform(X_first)

    def broken_from_polars(*args, **kwargs):
        raise ModuleNotFoundError("pandas unavailable")

    monkeypatch.setattr(base_mod, "from_polars", broken_from_polars)

    with pytest.raises(ModuleNotFoundError, match="pandas unavailable"):
        scaler.fit_transform(X_second)
    with pytest.raises(ModuleNotFoundError, match="pandas unavailable"):
        sel.fit_transform(X_second, y)

    monkeypatch.undo()
    assert list(scaler.feature_names_in_) == ["a"]
    assert_frame_close(scaler.transform(X_first), expected_scaler, rtol=0, atol=0)
    assert list(sel.feature_names_in_) == ["a"]
    assert_frame_close(sel.transform(X_first), expected_sel, rtol=0, atol=0)


def test_concurrent_fit_interleaving_keeps_core_and_metadata_consistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df_first = pl.DataFrame({"first": [1.0, 2.0, 3.0, 4.0]})
    df_second = pl.DataFrame({"second": [10.0, 20.0, 30.0, 40.0], "third": [5.0, 15.0, 25.0, 35.0]})
    expected_first = featrs.StandardScaler().fit_transform(df_first)

    est = featrs.StandardScaler()
    first_built = threading.Event()
    second_done = threading.Event()
    orig_make_native = featrs.StandardScaler._make_native

    def staged_make_native(self: featrs.StandardScaler, df: pl.DataFrame, *args, **kwargs):
        native = orig_make_native(self, df, *args, **kwargs)
        if df.columns == ["first"]:
            first_built.set()
            assert second_done.wait(timeout=5.0)
        return native

    monkeypatch.setattr(featrs.StandardScaler, "_make_native", staged_make_native)

    errors: list[BaseException] = []

    def run_first() -> None:
        try:
            est.fit(df_first)
        except BaseException as exc:  # pragma: no cover - assertion helper
            errors.append(exc)

    def run_second() -> None:
        try:
            assert first_built.wait(timeout=5.0)
            est.fit(df_second)
        except BaseException as exc:  # pragma: no cover - assertion helper
            errors.append(exc)
        finally:
            second_done.set()

    t1 = threading.Thread(target=run_first)
    t2 = threading.Thread(target=run_second)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not t1.is_alive()
    assert not t2.is_alive()
    assert not errors

    # Thread 1 committed last: both native core and schema metadata must match df_first.
    assert est.n_features_in_ == 1
    assert list(est.feature_names_in_) == ["first"]
    assert list(est.get_feature_names_out()) == ["first"]
    assert est.mean_ is not None
    assert est.mean_.shape == (1,)
    assert_frame_close(est.transform(df_first), expected_first, rtol=0, atol=0)


def test_concurrent_fit_and_transform_never_observe_torn_snapshot() -> None:
    # Same column set in opposite orders and very different scales so any torn read
    # between fitted column order and native scaler state produces mismatched values.
    df_a = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    df_b = pl.DataFrame({"b": [100.0, 200.0, 300.0, 400.0], "a": [1000.0, 2000.0, 3000.0, 4000.0]})
    df_bad = pl.DataFrame({"a": [1.0, 2.0], "b": [5.0, 5.0]})
    probe = pl.DataFrame({"a": [2.0, 3.0], "b": [20.0, 30.0]})

    est_a = featrs.StandardScaler().set_output(transform="numpy").fit(df_a)
    est_b = featrs.StandardScaler().set_output(transform="numpy").fit(df_b)
    expected_a = est_a.transform(probe)
    expected_b = est_b.transform(probe)
    mean_a, mean_b = est_a.mean_, est_b.mean_
    assert mean_a is not None
    assert mean_b is not None

    est = featrs.StandardScaler().set_output(transform="numpy").fit(df_a)
    n_readers = 3
    readers_started = threading.Barrier(n_readers + 1)
    reader_counts = [0] * n_readers
    stop = threading.Event()
    errors: list[BaseException] = []

    def writer(frame: pl.DataFrame, *, expect_error: bool = False) -> None:
        try:
            for _ in range(40):
                if expect_error:
                    with pytest.raises(ComputationError):
                        est.fit(frame)
                else:
                    est.fit(frame)
        except BaseException as exc:  # pragma: no cover - assertion helper
            errors.append(exc)

    def reader(idx: int) -> None:
        try:
            readers_started.wait(timeout=5.0)
            while not stop.is_set():
                out = est.transform(probe)
                if not (np.allclose(out, expected_a) or np.allclose(out, expected_b)):
                    raise AssertionError(f"Observed torn transform output: {out!r}")
                names = list(est.get_feature_names_out())
                if names not in (["a", "b"], ["b", "a"]):
                    raise AssertionError(f"Observed invalid feature names: {names!r}")
                mean = est.mean_
                if mean is None or not (np.allclose(mean, mean_a) or np.allclose(mean, mean_b)):
                    raise AssertionError(f"Observed torn mean_: {mean!r}")
                restored = pickle.loads(pickle.dumps(est))
                restored_out = restored.transform(probe)
                if not (
                    np.allclose(restored_out, expected_a) or np.allclose(restored_out, expected_b)
                ):
                    raise AssertionError(f"Observed torn pickled state: {restored_out!r}")
                reader_counts[idx] += 1
        except BaseException as exc:  # pragma: no cover - assertion helper
            errors.append(exc)

    readers = [threading.Thread(target=reader, args=(i,)) for i in range(n_readers)]
    writers = [
        threading.Thread(target=writer, args=(df_a,)),
        threading.Thread(target=writer, args=(df_b,)),
        threading.Thread(target=writer, args=(df_bad,), kwargs={"expect_error": True}),
    ]
    for t in readers:
        t.start()
    readers_started.wait(timeout=5.0)
    for t in writers:
        t.start()
    for t in writers:
        t.join(timeout=20.0)
        assert not t.is_alive()
    stop.set()
    for t in readers:
        t.join(timeout=20.0)
        assert not t.is_alive()

    assert not errors
    assert all(count > 0 for count in reader_counts)
    assert est.__sklearn_is_fitted__()
    assert est.n_features_in_ == 2
    assert list(est.feature_names_in_) == list(est.get_feature_names_out())


def test_concurrent_transform(case: Case) -> None:
    est = _fit(case)
    expected = est.transform(case.X)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: est.transform(case.X), range(32)))
    for r in results:
        assert_frame_close(r, expected, rtol=0, atol=0)


def test_concurrent_fit_on_separate_instances(case: Case) -> None:
    expected = _fit(case).transform(case.X)

    def run(_: int) -> pl.DataFrame:
        return case.make().fit_transform(case.X, case.y)

    if not case.transform_matches_fit_transform:
        expected = case.make().fit_transform(case.X, case.y)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for r in pool.map(run, range(16)):
            assert_frame_close(r, expected, rtol=0, atol=0)


def test_input_is_not_mutated(case: Case) -> None:
    X = case.X.clone()
    est = case.make()
    est.fit_transform(X, case.y)
    est.transform(X)
    assert_frame_close(X, case.X, rtol=0, atol=0)


@pytest.mark.slow
# featrs implements the estimator contract itself so scikit-learn stays an
# optional dependency; check_estimator warns about that, which is expected.
@pytest.mark.filterwarnings("ignore:Estimator .* does not inherit from:UserWarning")
def test_sklearn_check_estimator(case: Case) -> None:
    if case.skip_check_estimator:
        pytest.skip(case.skip_check_estimator)
    from sklearn.utils.estimator_checks import check_estimator

    check_estimator(
        case.make(),
        expected_failed_checks=case.expected_failed_checks,
        on_skip=None,
    )
