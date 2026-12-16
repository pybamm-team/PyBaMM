"""Check pybamm's type coverage, package by package, against recorded floors.

Coverage is the share of typable places (parameters, returns, attributes) with an
annotation other than ``Any``, from ``pyrefly coverage report``. Each module counts
towards the floor whose package prefix matches it most closely; ``total`` covers all
of ``pybamm``. A floor never falls: ``--update`` raises floors to the current
coverage and adds missing packages, but never lowers one.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "packages" / "pybamm" / "pyproject.toml"
FLOORS = ROOT / "packages" / "pybamm" / "type-coverage.json"
TOTAL = "total"


def run_report() -> dict:
    """Run ``pyrefly coverage report`` and return its JSON."""
    result = subprocess.run(
        ["pyrefly", "coverage", "report", "--config", str(CONFIG)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def contains(package: str, module: str) -> bool:
    """Whether ``module`` counts towards ``package``'s floor.

    The root package's floor covers its own modules only, so a module of a
    subpackage without a floor is reported instead of folded into the root.
    """
    if module == package:
        return True
    if not module.startswith(f"{package}."):
        return False
    return "." in package or "." not in module.removeprefix(f"{package}.")


def package_of(module: str, packages: list[str]) -> str | None:
    """Return the longest package in ``packages`` that contains ``module``."""
    matches = [p for p in packages if contains(p, module)]
    return max(matches, key=len, default=None)


def default_package(module: str) -> str:
    """Return the package a new floor is added for: ``pybamm.<subpackage>``."""
    parts = module.split(".")
    return ".".join(parts[:2]) if len(parts) > 2 else parts[0]


def coverage_by_package(
    report: dict, packages: list[str]
) -> dict[str, tuple[int, int]]:
    """Sum typed and typable places per package, plus ``total``."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for module in report["module_reports"]:
        if not module["n_typable"]:
            continue
        name = module["name"]
        # Pyrefly gives initializers the package name, which can look like a root module.
        if Path(module.get("path", "")).name in {"__init__.py", "__init__.pyi"}:
            name += ".__init__"
        package = package_of(name, packages) or default_package(name)
        for key in (package, TOTAL):
            counts[key][0] += module["n_typed"]
            counts[key][1] += module["n_typable"]
    return {key: (typed, typable) for key, (typed, typable) in counts.items()}


def percent(typed: int, typable: int) -> float:
    return 100.0 * typed / typable if typable else 100.0


def floor_of(value: float) -> float:
    """Round down to one decimal place, so a floor never exceeds its coverage."""
    return math.floor(value * 10 + 1e-9) / 10


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update",
        action="store_true",
        help="raise floors to the current coverage and add missing packages",
    )
    parser.add_argument(
        "--report", type=Path, help="read this pyrefly coverage JSON report"
    )
    args = parser.parse_args(argv)

    floors: dict[str, float] = json.loads(FLOORS.read_text()) if FLOORS.exists() else {}
    report = json.loads(args.report.read_text()) if args.report else run_report()
    counts = coverage_by_package(report, [p for p in floors if p != TOTAL])

    failures, raisable, added = [], [], []
    print(f"{'package':<38} {'typed':>12} {'coverage':>9} {'floor':>6}")
    for package in sorted(counts, key=lambda p: (p == TOTAL, p)):
        typed, typable = counts[package]
        value = percent(typed, typable)
        floor = floors.get(package)
        mark = ""
        if floor is None:
            added.append(package)
            mark = "  no floor"
        elif value + 1e-9 < floor:
            failures.append(package)
            mark = "  BELOW FLOOR"
        elif floor_of(value) > floor:
            raisable.append(package)
            mark = "  can rise"
        floor_text = "-" if floor is None else f"{floor:.1f}"
        print(
            f"{package:<38} {f'{typed}/{typable}':>12} {value:>8.1f}% {floor_text:>6}{mark}"
        )

    if args.update:
        for package in raisable + added:
            typed, typable = counts[package]
            floors[package] = floor_of(percent(typed, typable))
        ordered = dict(
            sorted(floors.items(), key=lambda item: (item[0] == TOTAL, item[0]))
        )
        FLOORS.write_text(json.dumps(ordered, indent=2) + "\n")
        print(
            f"Updated {FLOORS.relative_to(ROOT)}: {len(raisable)} raised, {len(added)} added"
        )
        return 1 if failures else 0

    if failures:
        print(f"Coverage fell below the floor for: {', '.join(failures)}")
    if added:
        print(f"No floor recorded for: {', '.join(added)}")
    if raisable:
        print("Coverage rose; record it with `nox -s type-check -- --update-coverage`")
    return 1 if failures or added else 0


if __name__ == "__main__":
    sys.exit(main())
