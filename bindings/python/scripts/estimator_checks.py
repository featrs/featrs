"""Run scikit-learn's check_estimator on one featrs transformer and list failures.

Usage:
    python scripts/estimator_checks.py StandardScaler
    python scripts/estimator_checks.py "RollingAggregator(window=3)"

The argument is a class name (constructed with its defaults) or a constructor
expression evaluated with every public featrs name in scope.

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


def main(spec: str) -> int:
    if spec.isidentifier():
        est = getattr(featrs, spec)()
    else:
        scope = {name: getattr(featrs, name) for name in featrs.__all__}
        est = eval(spec, {"__builtins__": {}}, scope)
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
