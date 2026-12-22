#!/usr/bin/env python3
"""Phase 5B frozen-file check (docs/PHASE5B_PLAN.md section 1).

Compares two commits over the frozen Phase 3/4/5A paths and fails when
  * any frozen path is modified, deleted, renamed or retyped (M/D/R/T, or any other non-A status), or
  * a file is added (A) under a frozen path, unless that path is in ALLOWLIST.

Phase 5B's own areas (configs/phase5b/, results/phase5b/) are not frozen and are excluded from the pathspec.

    python scripts/phase5b_frozen_check.py --base phase5-results --head phase5b-frozen

Exit 0 = pass, 1 = fail (each problem printed), 2 = git error.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

ROOT = Path(__file__).resolve().parents[1]

# Frozen directories (everything under them) and frozen single files.
FROZEN_PATHS = (
    "src/",
    "configs/",
    "results/",
    "scripts/build_epochs.py",
    "scripts/run_ablation.py",
    "scripts/evaluate.py",
    "scripts/run_phase4.py",
    "scripts/aggregate_phase4.py",
    "scripts/phase4_prepare_subject.py",
    "scripts/phase5_build_cache.py",
    "scripts/run_phase5.py",
    "scripts/aggregate_phase5.py",
    "kaggle/neurovision_phase4.ipynb",
    "kaggle/requirements_phase4.txt",
    "kaggle/neurovision_phase5.ipynb",
    "kaggle/neurovision_phase5_cache.ipynb",
    "kaggle/requirements_phase5.txt",
    "tests/test_phase4.py",
    "tests/test_phase5.py",
)

# Phase 5B's own folders inside the frozen directories: not frozen, not checked.
PHASE5B_OWN = ("configs/phase5b/", "results/phase5b/")

# Added files are allowed only under these prefixes (files committed after phase5-results
# that are not part of the 5B experiment). Extend only by an explicit, reviewed edit.
ALLOWLIST = ("results/phase4/robustness_posthoc/",)


def pathspec() -> List[str]:
    return list(FROZEN_PATHS) + [f":(exclude){p}" for p in PHASE5B_OWN]


def git_name_status(base: str, head: str, repo: Path = ROOT) -> List[str]:
    cmd = ["git", "-C", str(repo), "diff", "--no-color", "--name-status", "-M", base, head, "--", *pathspec()]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def allowed_addition(path: str) -> bool:
    return any(path.startswith(prefix) for prefix in ALLOWLIST)


def classify(lines: Sequence[str]) -> List[str]:
    """Problems for `git diff --name-status` lines (empty list = pass)."""
    problems = []
    for line in lines:
        parts = line.split("\t")
        status, paths = parts[0], parts[1:]
        if status == "A" and len(paths) == 1:
            if not allowed_addition(paths[0]):
                problems.append(f"added file under a frozen path, not in the allowlist: {paths[0]}")
        else:
            problems.append(f"frozen path changed ({status}): {' -> '.join(paths)}")
    return problems


def check(base: str, head: str, repo: Path = ROOT) -> List[str]:
    return classify(git_name_status(base, head, repo))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="phase5-results")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--repo", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    try:
        problems = check(a.base, a.head, a.repo)
    except subprocess.CalledProcessError as exc:
        print(f"git error: {exc.stderr.strip()}", file=sys.stderr)
        return 2
    for p in problems:
        print(f"FAIL {p}")
    if problems:
        print(f"frozen check FAILED: {len(problems)} problem(s) ({a.base}..{a.head})")
        return 1
    print(f"frozen check PASS ({a.base}..{a.head}; allowlist: {', '.join(ALLOWLIST)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
