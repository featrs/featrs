"""Verify that every benchmark workload computes the same result in each library.

Run before trusting a benchmark: a fast wrong answer is not a result.

    python benchmarks/check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from workloads import make_data, workloads  # noqa: E402


def _to_numpy(out: object) -> np.ndarray:
    if isinstance(out, pl.DataFrame):
        return out.to_numpy().astype(np.float64)
    return np.asarray(out, dtype=np.float64)


def main() -> int:
    failures = 0
    for wl in workloads():
        dist = "normal"
        df, arr = make_data(wl.data, 2_000, min(8, wl.max_features), dist, 0.0, seed=1)
        ref = _to_numpy(wl.featrs.transform(wl.featrs.fit(df), df))
        for name in ("sklearn", "polars"):
            impl = getattr(wl, name)
            if impl is None:
                continue
            X = arr if name == "sklearn" else df
            got = _to_numpy(impl.transform(impl.fit(X), X))
            ok = got.shape == ref.shape and np.allclose(got, ref, rtol=1e-6, atol=1e-9)
            if not ok and got.shape == ref.shape and wl.name.startswith("QuantileTransformer"):
                # Quantile interpolation differs slightly between libraries.
                ok = np.allclose(got, ref, atol=2e-3)
            print(f"{'ok  ' if ok else 'FAIL'} {wl.name:32} featrs vs {name}")
            failures += not ok
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
