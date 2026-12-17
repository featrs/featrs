"""Benchmark featrs against scikit-learn and native Polars.

Usage (from bindings/python, with featrs built in release mode)::

    python benchmarks/run.py --threads 1 --out benchmarks/results-1t.json
    python benchmarks/run.py --threads 0 --out benchmarks/results-all.json
    python benchmarks/report.py benchmarks/results-*.json > benchmarks/RESULTS.md

Every measurement runs in a fresh worker process whose thread pools are
pinned before any library is imported: ``POLARS_MAX_THREADS`` (Polars and so
featrs, whose Rust code runs on the Polars/rayon pool), ``RAYON_NUM_THREADS``,
``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS`` and ``MKL_NUM_THREADS``
(NumPy/scikit-learn). ``--threads 0`` means one thread per logical CPU for
every library.

Measured separately, per (workload, rows, features, distribution):

* fit latency and transform latency (best and median of several repeats);
* peak memory: the growth of the worker's peak RSS (``ru_maxrss``) while
  running one fit + transform, in its own process, above the peak reached
  after the input data was built;
* conversion overhead for featrs: the Polars <-> Rust boundary on its own
  (``featrs._featrs._echo``) and the NumPy/pandas <-> Polars conversions the
  Python layer does for non-Polars input.

Peak memory uses ``resource.getrusage`` on Linux/macOS and the process's peak
working set (``psutil``) on Windows.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
THREAD_VARS = (
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:  # Windows: the peak working set is the equivalent.
        try:
            import psutil
        except ImportError:
            return None
        return int(psutil.Process().memory_info().peak_wset)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS bytes.
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _time(fn: Any, budget: float, max_repeats: int) -> list[float]:
    times: list[float] = []
    start = time.perf_counter()
    while len(times) < max_repeats:
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
        if len(times) >= 3 and time.perf_counter() - start > budget:
            break
    return times


def _summary(times: list[float]) -> dict[str, float]:
    return {"best": min(times), "median": statistics.median(times), "repeats": len(times)}


def worker(args: argparse.Namespace) -> dict[str, Any]:
    sys.path.insert(0, str(HERE))
    from workloads import make_data, workloads

    wl = next(w for w in workloads() if w.name == args.workload)
    df, arr = make_data(wl.data, args.rows, args.features, args.distribution, args.missing)
    impls = {"featrs": wl.featrs, "sklearn": wl.sklearn, "polars": wl.polars}

    if args.mode == "memory":
        impl = impls[args.impl]
        assert impl is not None
        X = arr if args.impl == "sklearn" else df
        base = _peak_rss_bytes()
        state = impl.fit(X)
        out = impl.transform(state, X)
        peak = _peak_rss_bytes()
        del out
        return {"peak_delta_bytes": None if base is None else peak - base}  # type: ignore[operator]

    result: dict[str, Any] = {}
    for name, impl in impls.items():
        if impl is None:
            continue
        X = arr if name == "sklearn" else df
        impl.transform(impl.fit(X), X)  # warm up (imports, allocator, caches)
        fit_times = _time(lambda impl=impl, X=X: impl.fit(X), args.budget, args.repeats)
        state = impl.fit(X)
        tr_times = _time(
            lambda impl=impl, X=X, state=state: impl.transform(state, X),
            args.budget,
            args.repeats,
        )
        result[name] = {"fit": _summary(fit_times), "transform": _summary(tr_times)}

    if wl.data == "float":
        from featrs import _featrs
        from featrs._io import Container, from_polars, to_polars

        pdf = df.to_pandas()
        out = wl.featrs.transform(wl.featrs.fit(df), df)
        conv = {
            "polars_boundary_round_trip": _time(lambda: _featrs._echo(df), 1.0, 20),
            "numpy_to_polars": _time(lambda: to_polars(arr, array_dtype="float"), 1.0, 20),
            "pandas_to_polars": _time(lambda: to_polars(pdf), 1.0, 20),
            "polars_to_numpy": _time(
                lambda: from_polars(out, Container("numpy", False), None), 1.0, 20
            ),
            "polars_to_pandas": _time(
                lambda: from_polars(out, Container("pandas", True, pdf.index), None), 1.0, 20
            ),
        }
        result["conversion"] = {k: _summary(v) for k, v in conv.items()}
        # End to end with NumPy input (featrs converts in and out).
        fitted = wl.featrs.fit(arr)
        result["featrs_numpy_input"] = {
            "fit": _summary(_time(lambda: wl.featrs.fit(arr), args.budget, args.repeats)),
            "transform": _summary(
                _time(lambda: wl.featrs.transform(fitted, arr), args.budget, args.repeats)
            ),
        }
    return result


#: Workers above this resident memory are stopped (--max-rss-gib).
MAX_RSS_BYTES = 8 * 2**30


def _spawn(cli: list[str], threads: int) -> dict[str, Any]:
    env = dict(os.environ)
    n = str(threads if threads > 0 else os.cpu_count() or 1)
    for var in THREAD_VARS:
        env[var] = n
    proc = subprocess.Popen(
        [sys.executable, __file__, "--worker", *cli],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    while True:
        try:
            stdout, stderr = proc.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            rss = _rss_bytes(proc.pid)
            if rss is not None and rss > MAX_RSS_BYTES:
                # A worker that would exhaust the machine's memory is stopped
                # (and reported) instead of taking the host down with it.
                proc.kill()
                proc.communicate()
                return {"error": f"stopped: RSS passed {MAX_RSS_BYTES / 2**30:.1f} GiB"}
    if proc.returncode != 0:
        return {"error": stderr.strip().splitlines()[-1] if stderr else "failed"}
    return json.loads(stdout.strip().splitlines()[-1])  # type: ignore[no-any-return]


def _rss_bytes(pid: int) -> int | None:
    """Current resident set size of ``pid`` (``/proc``, else ``psutil``)."""
    if not os.path.exists("/proc"):
        try:
            import psutil

            return int(psutil.Process(pid).memory_info().rss)
        except Exception:  # psutil missing, or the process just exited
            return None
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _environment(threads: int) -> dict[str, Any]:
    import numpy
    import polars
    import sklearn

    import featrs

    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "featrs": featrs.__version__,
        "polars": polars.__version__,
        "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "threads": threads if threads > 0 else os.cpu_count(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--mode", default="time", choices=["time", "memory"])
    p.add_argument("--impl", default="featrs")
    p.add_argument("--workload")
    p.add_argument("--rows", type=int)
    p.add_argument("--features", type=int)
    p.add_argument("--distribution", default="normal")
    p.add_argument("--missing", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=1, help="threads per library (0 = all CPUs)")
    p.add_argument("--sizes", default="10000,100000,1000000")
    p.add_argument("--feature-counts", default="8,64")
    p.add_argument("--distributions", default="normal,lognormal")
    p.add_argument("--only", default="", help="comma-separated workload names")
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--budget", type=float, default=3.0, help="seconds per timing loop")
    p.add_argument("--no-memory", action="store_true")
    p.add_argument("--out", type=Path, default=HERE / "results.json")
    p.add_argument(
        "--max-rss-gib",
        type=float,
        default=8.0,
        help="stop (and report) a worker whose resident memory passes this",
    )
    args = p.parse_args()
    global MAX_RSS_BYTES
    MAX_RSS_BYTES = int(args.max_rss_gib * 2**30)

    if args.worker:
        print(json.dumps(worker(args)))
        return

    sys.path.insert(0, str(HERE))
    from workloads import workloads

    only = {s for s in args.only.split(",") if s}
    results: list[dict[str, Any]] = []
    for wl in workloads():
        if only and wl.name not in only:
            continue
        dists = ["category"] if wl.data == "category" else args.distributions.split(",")
        for rows in map(int, args.sizes.split(",")):
            for n_feat in map(int, args.feature_counts.split(",")):
                if n_feat > wl.max_features:
                    continue
                for dist in dists:
                    # Lognormal runs carry 10% missing values where supported.
                    missing = 0.1 if dist == "lognormal" and wl.missing_ok else 0.0
                    cli = [
                        f"--workload={wl.name}",
                        f"--rows={rows}",
                        f"--features={n_feat}",
                        f"--distribution={'normal' if dist == 'category' else dist}",
                        f"--missing={missing}",
                        f"--repeats={args.repeats}",
                        f"--budget={args.budget}",
                    ]
                    entry: dict[str, Any] = {
                        "workload": wl.name,
                        "rows": rows,
                        "features": n_feat,
                        "distribution": dist,
                        "missing": missing,
                        "timing": _spawn(cli, args.threads),
                    }
                    if not args.no_memory:
                        entry["peak_memory"] = {
                            impl: _spawn([*cli, "--mode=memory", f"--impl={impl}"], args.threads)
                            for impl in ("featrs", "sklearn", "polars")
                            if getattr(wl, impl) is not None
                        }
                    results.append(entry)
                    print(
                        f"{wl.name:32} rows={rows:>8} features={n_feat:>3} {dist:9} done",
                        file=sys.stderr,
                        flush=True,
                    )
    payload = {"environment": _environment(args.threads), "results": results}
    args.out.write_text(json.dumps(payload, indent=1))
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
