"""Print the Markdown API table for docs/python.md from the installed package.

Usage: python scripts/api_table.py

The table is rebuilt from the classes themselves, so rerun it after adding or
renaming a transformer and paste the output between the API-TABLE markers.
"""

from __future__ import annotations

import inspect
import re

import featrs
from featrs import FeatrsTransformer, _featrs

MODULES = ["preprocessing", "feature_selection", "time_series"]


def summary(cls: type) -> str:
    doc = inspect.getdoc(cls) or ""
    text = doc.split("\n\n", 1)[0].replace("\n", " ")
    text = re.sub(r":\w+:`~?([^`]+)`", r"`\1`", text)  # :meth:`x` -> `x`
    return text.replace("``", "`").replace("|", "\\|")


def main() -> None:
    home = {}
    for mod in MODULES:
        for name in getattr(featrs, mod).__all__:
            home.setdefault(name, mod)
    rows = []
    for name in sorted(featrs.__all__):
        cls = getattr(featrs, name)
        if not (isinstance(cls, type) and issubclass(cls, FeatrsTransformer)):
            continue
        if cls is FeatrsTransformer:
            continue
        native = getattr(_featrs, cls._native_name)
        rows.append(
            "| `{}` | `featrs.{}` | {} | {} | {} | {} |".format(
                name,
                home.get(name, "-"),
                "yes" if native.SUPERVISED else "",
                "yes" if native.INVERSE else "",
                "yes" if native.SERIALIZABLE else "unfitted only",
                summary(cls),
            )
        )
    print("| Class | Module | Needs `y` | `inverse_transform` | Pickle | Summary |")
    print("|---|---|---|---|---|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
