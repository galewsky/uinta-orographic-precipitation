"""Offline Uinta analysis. Use Python 3.12 and the locked environment."""

import argparse
import hashlib
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare_glaciers import OUTLINES, SOURCE, matches_inventory

ROOT = Path(__file__).resolve().parent


def verify_inputs(source_only=False):
    lines = (ROOT / "checksums.sha256").read_text().splitlines()
    if source_only:
        lines = [line for line in lines if line.split("  ", 1)[1].startswith("reference/")]
    for line in lines:
        expected, key = line.split("  ", 1)
        if not (ROOT / key).is_file():
            if key in (SOURCE, OUTLINES):
                raise SystemExit(f"Missing {key}. Run python prepare_glaciers.py first.")
            raise SystemExit(
                f"Missing {key}. See README.md for the matching archive and extraction steps. "
                "The smoke tests can run without inputs: python run.py smoke"
            )
        with (ROOT / key).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                if matches_inventory(key, ROOT / key):
                    print(f"Verified reconstructed spatial data: {key}", flush=True)
                    continue
                raise SystemExit(f"Unexpected content: {key}")
    print(f"Confirmed {len(lines)} input and comparison files.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "mode",
        choices=("smoke", "test", "main", "full", "verify", "figures"),
        nargs="?",
        default="test",
    )
    ap.add_argument(
        "--out", type=Path, default=ROOT / "build", help="Use a fresh directory for main/full."
    )
    ap.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=3)
    ns = ap.parse_args()
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    root = ns.out.resolve()
    if ns.mode in ("main", "full") and root.exists() and any(root.iterdir()):
        raise SystemExit("Output directory already in use. Select a fresh --out directory.")
    if (
        any(
            x in root.parents or x == root
            for x in (
                ROOT / "inputs",
                ROOT / "reference",
                ROOT / "src",
                ROOT / "workflow",
                ROOT / "tests",
            )
        )
        or root == ROOT
    ):
        raise SystemExit("Select an output directory outside the source and data directories.")
    verify_inputs(source_only=ns.mode == "smoke")
    if ns.mode in ("verify", "figures") and not (root / "fits/fits.csv").is_file():
        raise SystemExit(
            "No completed run here. First run: python run.py full --out build-full "
            "and use --out build-full, or extract the matching results archive."
        )
    env = os.environ.copy()
    env.update(
        UINTA_OUT=str(root),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMBA_NUM_THREADS=str(ns.workers),
        NUMBA_CACHE_DIR=str(root / "jit"),
        MPLCONFIGDIR=str(root / "mpl"),
        PYTHONPATH=os.pathsep.join(
            str(ROOT / p) for p in ["src", "workflow", "workflow/sensitivity"]
        ),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        OGGM_USE_INTERNET="0",
        MPLBACKEND="Agg",
    )
    for name in ("PYTHONOPTIMIZE", "PYTEST_ADDOPTS"):
        env.pop(name, None)
    logs = root / "logs"
    logs.mkdir(exist_ok=True, parents=True)

    def invoke(key, *args):
        log = logs / (key + ".log")
        start = time.monotonic()
        print("Running", key, flush=True)
        with log.open("w") as stream:
            p = subprocess.run(
                [sys.executable, "-B", "-u", *args],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if p.returncode:
            print(log.read_text()[-2400:], file=sys.stderr)
            raise SystemExit(f"Stopped at {key}. See {log}")
        print(f"Passed {key} ({time.monotonic() - start:.1f} s)", flush=True)
        if key.startswith("pytest"):
            print(log.read_text().strip().splitlines()[-1], flush=True)

    def job(s, *args):
        name = Path(s).name
        path = "src/refit.py" if s == "refit" else f"workflow/{s}.py"
        invoke("-".join((name, *map(str, args))), path, *map(str, args))

    def tests(mode, expression):
        invoke(
            "pytest-" + mode,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            expression,
            "--junitxml",
            str(root / f"{mode}-tests.xml"),
        )

    def sens(*scripts):
        for name in scripts:
            job("sensitivity/" + name)

    def tiles(name):
        with ThreadPoolExecutor(max_workers=min(ns.workers, 3)) as pool:
            futures = [
                pool.submit(job, "sensitivity/" + name, i, *([3] if name == "terrain" else []))
                for i in range(3)
            ]
            for future in futures:
                future.result()

    def figures():
        for s in ["location", "ela", "maps", "moisture"]:
            job("figures/" + s)

    if ns.mode == "smoke":
        invoke(
            "pytest-smoke", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_portable.py"
        )
        return
    if ns.mode == "figures":
        figures()
        return
    tests("quick", "not fit and not replay")
    for s in ("input_checks", "columns", "boundaries"):
        job(s)
    if ns.mode == "test":
        return
    if ns.mode in ("main", "full"):
        job("refit")
        job("seasonality")
        for c in ("9.3", "5"):
            job("fields", c)
    job("verify")
    job("sensitivity/column_check")
    tests("main", "fit")
    if ns.mode == "main":
        return
    if ns.mode == "full":
        sens(
            "geometry",
            "stations",
            "plain",
            "atmosphere",
            "decompose",
            "screen",
            "benchmark",
            "reconstruct",
            "gradient",
        )
        tiles("terrain")
        sens(
            "suite",
            "spatial",
            "fixed",
            "checks",
            "information",
            "predictive",
            "resolution",
            "holdout_audit",
            "robustness",
        )
        tiles("resample")
        sens("resample")
        figures()
    job("tables")
    tests("complete", "replay")
    verify_inputs()
    print("Verified all tables and figures. See", root, flush=True)


if __name__ == "__main__":
    main()
