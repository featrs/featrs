"""Pickle / fitted-state serialization: versioning and corruption handling."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import polars as pl
import pytest

import featrs
from featrs import _featrs
from featrs.exceptions import NotFittedError, SerializationError

X = pl.DataFrame({"a": [1.0, 2.0, 4.0, 8.0], "b": [3.0, -1.0, 0.5, 2.0]})


def _payload() -> bytes:
    est = featrs.StandardScaler().fit(X)
    return bytes(est.__getstate__()["_core_bytes"])


def test_payload_header_records_version_and_class() -> None:
    data = _payload()
    assert data.startswith(b"FEATRS\x01")
    assert featrs.__version__.encode() in data[:32]
    assert b"StandardScaler" in data[:64]


def test_version_mismatch_is_rejected_with_instructions() -> None:
    data = _payload()
    version = featrs.__version__.encode()
    forged_version = b"9" * len(version)
    forged = data.replace(version, forged_version, 1)
    with pytest.raises(SerializationError, match=r"install featrs==9+ to load it, or refit"):
        _featrs.StandardScaler.from_bytes(forged)


def test_wrong_class_is_rejected() -> None:
    with pytest.raises(SerializationError, match="holds a StandardScaler, not a MinMaxScaler"):
        _featrs.MinMaxScaler.from_bytes(_payload())


@pytest.mark.parametrize(
    "data",
    [b"", b"FEATRS", b"NOTFEATRS....", b"FEATRS\x02xxxx", _payload()[:-3], _payload()[:9]],
)
def test_truncated_or_foreign_payloads_raise(data: bytes) -> None:
    with pytest.raises(SerializationError):
        _featrs.StandardScaler.from_bytes(data)


def test_pickle_state_version_is_checked() -> None:
    state = featrs.StandardScaler().fit(X).__getstate__()
    state["_featrs_state_version"] = 99
    est = featrs.StandardScaler.__new__(featrs.StandardScaler)
    with pytest.raises(SerializationError, match="pickle state version"):
        est.__setstate__(state)


def test_unfitted_pickle_stays_unfitted_and_keeps_params() -> None:
    est = pickle.loads(pickle.dumps(featrs.MinMaxScaler(feature_range=(-3.0, 3.0))))
    assert est.feature_range == (-3.0, 3.0)
    with pytest.raises(NotFittedError):
        est.transform(X)


def test_pickle_keeps_fitted_attributes_and_output_config() -> None:
    est = featrs.StandardScaler().fit(X).set_output(transform="numpy")
    restored = pickle.loads(pickle.dumps(est))
    assert restored.n_features_in_ == 2
    assert list(restored.feature_names_in_) == ["a", "b"]
    assert isinstance(restored.transform(X), np.ndarray)
    np.testing.assert_array_equal(restored.transform(X), est.transform(X))


def test_restored_object_is_independent() -> None:
    est = featrs.StandardScaler().fit(X)
    clone = copy.deepcopy(est)
    est.fit(X * 10)
    assert not np.allclose(est.transform(X).to_numpy(), clone.transform(X).to_numpy())


def test_array_fitted_pickle_round_trip() -> None:
    arr = X.to_numpy()
    est = featrs.RobustScaler().fit(arr)
    restored = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(restored.transform(arr), est.transform(arr))
    assert not hasattr(restored, "feature_names_in_")


def test_corrupt_pickle_metadata_raises() -> None:
    est = featrs.StandardScaler().fit(X)
    for mutate in [
        lambda s: s.update(_core_bytes=None),
        lambda s: s.update(_core_bytes=123),
        lambda s: s.update(n_features_in_=99),
        lambda s: s.update(n_features_in_=True),
        lambda s: s.update(n_features_in_=2.0),
        lambda s: s.update(_input_names=123),
        lambda s: s.update(_input_names="ab"),
        lambda s: s.update(feature_names_in_=np.asarray(["wrong", "names"], dtype=object)),
        lambda s: s.update(
            _input_names=["stale_a", "stale_b"],
            feature_names_in_=np.asarray(["stale_a", "stale_b"], dtype=object),
        ),
        lambda s: (s.pop("_input_names"), s.pop("feature_names_in_"), s.pop("n_features_in_")),
    ]:
        state = est.__getstate__()
        mutate(state)
        restored = featrs.StandardScaler.__new__(featrs.StandardScaler)
        with pytest.raises(SerializationError, match="Corrupt StandardScaler pickle state"):
            restored.__setstate__(state)
