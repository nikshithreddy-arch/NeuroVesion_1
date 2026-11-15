"""
Run an ablation study (variants x seeds) and write runs.csv / summary.csv / summary.md.

    python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml
    python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml --dry-run
    python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml --only ref no_zscore --seeds 42
    python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml --synthetic --epochs 2   # smoke test

Re-running the same command resumes: finished runs are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.ablation import run_study  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("study", help="Study YAML (see configs/ablations/).")
    ap.add_argument("--only", nargs="+", help="Run only these variants.")
    ap.add_argument("--seeds", nargs="+", type=int, help="Override the study's seeds.")
    ap.add_argument("--epochs", type=int, help="Override training.epochs (e.g. for a quick pass).")
    ap.add_argument("--synthetic", action="store_true", help="Synthetic data (pipeline smoke test; views are ignored).")
    ap.add_argument("--results-root", help="Where to write results (default: retrieval.results_dir).")
    ap.add_argument("--dry-run", action="store_true", help="Print the run plan only.")
    a = ap.parse_args()
    out = run_study(a.study, a.only, a.seeds, a.epochs, a.synthetic, a.results_root, a.dry_run)
    if not a.dry_run:
        md = out["out_dir"] / "summary.md"
        print("\n" + (md.read_text() if md.exists() else "No successful runs."))


if __name__ == "__main__":
    main()
