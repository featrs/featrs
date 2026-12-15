"""Run scikit-learn's check_estimator on one featrs transformer and list failures.

Usage: python scripts/estimator_checks.py StandardScaler

Unlike ``check_estimator(...)`` with the default ``on_fail="raise"``, this
runs every check and prints each failing one with its error, which is what you
need when deciding which checks to list as expected failures in
``tests/cases_<family>.py``.
"""

from __future__ import annotations

import sys
import warnings
from typing import Any

from sklearn.utils.estimator_checks import check_estimator

import featrs


def main(name: str) -> int:
    est = getattr(featrs, name)()
    failures: list[tuple[str, str]] = []

    def callback(*, check_name: str, exception: Any, status: str, **_: Any) -> None:
        if status == "failed":
            failures.append((check_name, f"{type(exception).__name__}: {exception}"[:400]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_estimator(est, on_fail=None, on_skip=None, callback=callback)
    for check, error in failures:
        print(f"{check}: {error}")
    print(f"{len(failures)} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
