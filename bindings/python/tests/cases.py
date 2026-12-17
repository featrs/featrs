"""Registry of example inputs, one entry per public transformer.

The contract tests in ``test_contract.py`` run every registered case through
the scikit-learn estimator contract (clone, get/set_params, pickling, feature
names, container round trips, concurrency, error handling). Each transformer
module adds its cases in a ``cases_<family>.py`` file next to this one;
``all_cases()`` collects them.

A case is a :class:`Case`: a factory returning an unfitted transformer, a
Polars training frame, an optional target, and flags describing what the
contract tests may assume.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl


@dataclass(frozen=True)
class Case:
    id: str
    make: Callable[[], Any]
    X: pl.DataFrame
    y: Any = None
    #: transform(X) equals fit_transform(X) (false for e.g. leave-one-out
    #: encoders, which treat training rows specially only on fit_transform).
    transform_matches_fit_transform: bool = True
    #: Pickling a fitted instance is supported.
    picklable: bool = True
    #: Accepts a NumPy float array built from X (all columns numeric).
    numpy_ok: bool = True
    #: sklearn check_estimator checks expected to fail, with reasons.
    expected_failed_checks: dict[str, str] = field(default_factory=dict)
    #: Skip check_estimator entirely (reason), e.g. needs string/datetime input.
    skip_check_estimator: str | None = None


def all_cases() -> list[Case]:
    cases: list[Case] = []
    here = Path(__file__).parent
    for mod in pkgutil.iter_modules([str(here)]):
        if mod.name.startswith("cases_"):
            module = importlib.import_module(mod.name)
            cases.extend(module.CASES)
    ids = [c.id for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    assert not dupes, f"duplicate case ids: {dupes}"
    return cases
