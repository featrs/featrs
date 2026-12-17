"""Render benchmark JSON files (from run.py) as Markdown tables.

python benchmarks/report.py benchmarks/results-1t.json benchmarks/results-all.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _ms(entry: dict[str, Any] | None, phase: str) -> str:
    if not entry or phase not in entry:
        return "-"
    return f"{entry[phase]['best'] * 1e3:.2f}"


def _ratio(ours: dict[str, Any] | None, theirs: dict[str, Any] | None, phase: str) -> str:
    if not ours or not theirs or phase not in ours or phase not in theirs:
        return "-"
    return f"{theirs[phase]['best'] / ours[phase]['best']:.2f}x"


def _mib(value: Any) -> str:
    if not isinstance(value, dict) or value.get("peak_delta_bytes") is None:
        return "-"
    return f"{value['peak_delta_bytes'] / 2**20:.1f}"


def render(path: Path) -> str:
    data = json.loads(path.read_text())
    env = data["environment"]
    lines = [
        f"### {env['threads']} thread(s) per library",
        "",
        f"featrs {env['featrs']}, polars {env['polars']}, numpy {env['numpy']}, "
        f"scikit-learn {env['scikit-learn']}, CPython {env['python']}; "
        f"{env['cpu']} ({env['logical_cpus']} logical CPUs), {env['platform']}.",
        "",
        "Times are the best of several runs, in milliseconds. featrs and Polars take a "
        "Polars frame; scikit-learn takes the same data as a NumPy array. *featrs (NumPy)* "
        "is featrs given that NumPy array, so it includes the conversion in and out. "
        "Speed-up columns are *other / featrs* on Polars input (above 1 means featrs is "
        "faster). Peak memory is the growth of peak RSS (peak working set on Windows) "
        "during one fit + transform, in MiB.",
        "",
        "| workload | rows | features | data | featrs fit | sklearn fit | polars fit "
        "| featrs transform | sklearn transform | polars transform "
        "| featrs (NumPy) fit / transform "
        "| vs sklearn (fit / transform) | vs polars (fit / transform) "
        "| peak MiB featrs / sklearn / polars |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in data["results"]:
        t = r["timing"]
        if "error" in t:
            lines.append(
                f"| {r['workload']} | {r['rows']} | {r['features']} | {r['distribution']} "
                f"| error: {t['error']} ||||||||||"
            )
            continue
        f, s, p = t.get("featrs"), t.get("sklearn"), t.get("polars")
        fn = t.get("featrs_numpy_input")
        mem = r.get("peak_memory", {})
        data_desc = r["distribution"] + (
            f", {int(r['missing'] * 100)}% null" if r["missing"] else ""
        )
        if r["workload"].startswith("SimpleImputer") and not r["missing"]:
            # featrs plans imputation at fit: no nulls at fit means an empty
            # plan, and transform returns its input. Not a speed result.
            data_desc += " (no nulls: featrs transform is a no-op)"
        lines.append(
            f"| {r['workload']} | {r['rows']:,} | {r['features']} | {data_desc} "
            f"| {_ms(f, 'fit')} | {_ms(s, 'fit')} | {_ms(p, 'fit')} "
            f"| {_ms(f, 'transform')} | {_ms(s, 'transform')} | {_ms(p, 'transform')} "
            f"| {_ms(fn, 'fit')} / {_ms(fn, 'transform')} "
            f"| {_ratio(f, s, 'fit')} / {_ratio(f, s, 'transform')} "
            f"| {_ratio(f, p, 'fit')} / {_ratio(f, p, 'transform')} "
            f"| {_mib(mem.get('featrs'))} / {_mib(mem.get('sklearn'))} "
            f"/ {_mib(mem.get('polars'))} |"
        )

    conv_rows = [r for r in data["results"] if "conversion" in r["timing"]]
    if conv_rows:
        lines += [
            "",
            "#### Conversion overhead (featrs Python layer)",
            "",
            "Best time in milliseconds for the input sizes above (one row per shape; "
            "the conversions do not depend on the workload).",
            "",
            "| rows | features | Polars↔Rust round trip | NumPy→Polars | pandas→Polars "
            "| Polars→NumPy | Polars→pandas |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        seen: set[tuple[int, int]] = set()
        for r in conv_rows:
            key = (r["rows"], r["features"])
            if key in seen or r["distribution"] != "normal":
                continue
            seen.add(key)
            c = r["timing"]["conversion"]
            cells = [
                f"{c[k]['best'] * 1e3:.3f}"
                for k in (
                    "polars_boundary_round_trip",
                    "numpy_to_polars",
                    "pandas_to_polars",
                    "polars_to_numpy",
                    "polars_to_pandas",
                )
            ]
            lines.append(f"| {r['rows']:,} | {r['features']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(paths: list[str]) -> None:
    # The tables contain non-ASCII characters; Windows consoles and redirected
    # output default to a legacy code page that cannot encode them.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(render(Path(p)) for p in paths))


if __name__ == "__main__":
    main(sys.argv[1:])
