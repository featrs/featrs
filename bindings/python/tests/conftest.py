from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

# Make `cases` and `cases_*` importable from the tests directory.
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


def assert_frame_close(
    left: pl.DataFrame, right: pl.DataFrame, *, rtol: float = 1e-9, atol: float = 1e-12
) -> None:
    """Compare two frames: same columns and dtypes, floats within tolerance."""
    import inspect

    from polars.testing import assert_frame_equal

    # polars 2 renamed rtol/atol to rel_tol/abs_tol.
    if "rel_tol" in inspect.signature(assert_frame_equal).parameters:
        assert_frame_equal(left, right, check_exact=False, rel_tol=rtol, abs_tol=atol)
    else:  # pragma: no cover - polars < 2
        assert_frame_equal(left, right, check_exact=False, rtol=rtol, atol=atol)
