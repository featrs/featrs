"""Run the Python examples in the documentation, so they cannot drift from the code.

Every ```python block of a document runs, in order, in one namespace per
document. The documents live outside the package, so these tests skip when
run from an installed wheel without the repository checkout.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
DOCS = [
    ROOT / "README.md",
    ROOT / "docs" / "python.md",
    ROOT / "bindings" / "python" / "README.md",
]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_doc_examples_run(doc: Path) -> None:
    if not doc.exists():
        pytest.skip("documentation is not part of the installed package")
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    blocks = BLOCK.findall(doc.read_text(encoding="utf-8"))
    if not blocks:
        pytest.skip("no python examples")
    namespace: dict[str, object] = {"__name__": "__docs__"}
    for i, code in enumerate(blocks):
        try:
            with warnings.catch_warnings():
                # A warning in an example (say, failed CV folds) is a broken example.
                warnings.simplefilter("error")
                exec(compile(code, f"{doc.name}[block {i}]", "exec"), namespace)
        except Exception as exc:
            raise AssertionError(f"{doc.name} block {i} failed:\n{code}") from exc
