#!/usr/bin/env python3
"""
Generate the paper's result tables from the committed CSVs:
  * phase3:  Tables IV/V and the table-derived text numbers in paper/NeuroVision_Section_VI_Results.tex
             (from results/phase3_final/);
  * phase45: the Phase 4 and Phase 5A tables and figure captions in paper/tables/ (from results/phase4/summary/ and
             results/phase5/summary/; built by scripts/paper_tables_phase45.py). The manuscript does not input them yet.
All rounding goes through scripts/paper_rounding.py: Decimal(csv_string), then ROUND_HALF_UP, with no floats in between.

    python3 scripts/generate_paper_tables.py            # dry run: print a diff, write nothing
    python3 scripts/generate_paper_tables.py --check    # exit 1 if the paper differs from the CSVs
    python3 scripts/generate_paper_tables.py --write    # rewrite in place
    ... --only phase3 | --only phase45                  # restrict any of the three to one part

What phase3 regenerates (everything else in the file is left byte-for-byte unchanged):
  * Table IV  (tab:phase3_primary):   R@1, R@5, R@10 (%), MRR      <- master_runs.csv sig_avg_{r1,r5,r10,mrr}
  * Table V   (tab:phase3_secondary): Emb-Avg, 1-Repeat k=1, All-Trials R@1 (%)
                                       <- emb_avg_e2i_r1, one_repeat_k1_r1, all_trials_e2i_r1
    Each cell is mean ± sample SD (ddof=1) over training seeds 42/123/2026, 2 dp for %, 3 dp for MRR, written
    as \\ms{mean}{sd}; the best mean per column (ties: first row) is written as \\best{mean}{sd}.
  * The 4 Section VI text numbers that copy table cells, found by their surrounding wording (not by value):
      C0 R@5   "$<m> \\pm <s>\\%$ $\\mathrm{R@5}$"
      D2 R@5   "$\\mathrm{R@5}$ ($<m> \\pm <s>\\%$)"
      D2 R@10  "$\\mathrm{R@10}$ ($<m> \\pm <s>\\%$)"
      C0 k=1   "$<m> \\pm <s>\\%$ ($k=1$)"   (also cross-checked against phase3_repeat_curve.csv k=1)
    Each pattern must occur exactly once, otherwise the script stops.

Standard library only; runnable from any working directory.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import paper_tables_phase45  # noqa: E402
from paper_rounding import dec, mean, rnd, sample_sd  # noqa: E402

PAPER = REPO / "paper/NeuroVision_Section_VI_Results.tex"
MASTER = REPO / "results/phase3_final/master_runs.csv"
CURVE = REPO / "results/phase3_final/phase3_repeat_curve.csv"

VARS = {"C0": "C0_conformer_anchor", "A1": "A1_eegnet", "A3": "A3_gnn_conformer", "B1": "B1_clip_only",
        "B2": "B2_dino_only", "C2": "C2_mlp_head", "D2": "D2_mvnn_fixed_005", "D3": "D3_no_mvnn"}
SEEDS = [42, 123, 2026]
TABLES = {"tab:phase3_primary": ["R@1", "R@5", "R@10", "MRR"],
          "tab:phase3_secondary": ["Emb-Avg", "k=1", "All-Trials"]}
FIELD = {"R@1": "sig_avg_r1", "R@5": "sig_avg_r5", "R@10": "sig_avg_r10", "MRR": "sig_avg_mrr",
         "Emb-Avg": "emb_avg_e2i_r1", "k=1": "one_repeat_k1_r1", "All-Trials": "all_trials_e2i_r1"}
NUM = r"[\d.]+"
# (config, column, regex with groups: prefix, mean, middle, sd, suffix)
PROSE = [
    ("C0", "R@5", r"(\$)(" + NUM + r")( \\pm )(" + NUM + r")(\\%\$ \$\\mathrm\{R@5\}\$)"),
    ("D2", "R@5", r"(\$\\mathrm\{R@5\}\$ \(\$)(" + NUM + r")( \\pm )(" + NUM + r")(\\%\$\))"),
    ("D2", "R@10", r"(\$\\mathrm\{R@10\}\$ \(\$)(" + NUM + r")( \\pm )(" + NUM + r")(\\%\$\))"),
    ("C0", "k=1", r"(\$)(" + NUM + r")( \\pm )(" + NUM + r")(\\%\$ \(\$k=1\$\))"),
]


def dp(col: str) -> int:
    return 3 if col == "MRR" else 2


def compute_stats() -> dict:
    """(config, column) -> (mean_str, sd_str) from master_runs.csv; checks k=1 against the repeat-curve CSV."""
    with open(MASTER, newline="") as f:
        runs = {r["run_name"]: r for r in csv.DictReader(f) if r["status"] == "succeeded"}
    stats = {}
    for cfg, variant in VARS.items():
        for col, field in FIELD.items():
            xs = [runs[f"{variant}_s{s}"][field] for s in SEEDS]
            stats[(cfg, col)] = (rnd(mean(xs), dp(col)), rnd(sample_sd(xs), dp(col)))
    with open(CURVE, newline="") as f:
        curve = {(r["run_name"], int(r["k_repeats"])): r["recall_at_1"] for r in csv.DictReader(f)}
    for cfg, variant in VARS.items():
        k1 = [curve[(f"{variant}_s{s}", 1)] for s in SEEDS]
        if (rnd(mean(k1), 2), rnd(sample_sd(k1), 2)) != stats[(cfg, "k=1")]:
            sys.exit(f"ERROR: {cfg} k=1 differs between master_runs.csv and phase3_repeat_curve.csv")
    return stats


def render(tex: str, stats: dict) -> str:
    best = {col: max(VARS, key=lambda c: dec(stats[(c, col)][0])) for cols in TABLES.values() for col in cols}
    out = tex
    for label, cols in TABLES.items():
        a = out.index(r"\label{" + label + "}")
        b = out.index(r"\end{tabular}", a)
        seen = []

        def row(m: re.Match) -> str:
            cfg = m.group(1)
            n_cells = len(re.findall(r"\\(?:ms|best)\{", m.group(3)))
            if n_cells != len(cols):
                sys.exit(f"ERROR: {label} row {cfg} has {n_cells} cells, expected {len(cols)}")
            seen.append(cfg)
            cells = [("\\best" if best[col] == cfg else "\\ms") + "{%s}{%s}" % stats[(cfg, col)] for col in cols]
            return f"{cfg}{m.group(2)}& " + " & ".join(cells) + " \\\\"

        block = re.sub(r"^(C0|A1|A3|B1|B2|C2|D2|D3)(:[^&\n]*)&(.*)\\\\[ \t]*$", row, out[a:b], flags=re.M)
        if sorted(seen) != sorted(VARS):
            sys.exit(f"ERROR: {label}: found rows {seen}, expected one row per config {list(VARS)}")
        out = out[:a] + block + out[b:]

    for cfg, col, pat in PROSE:
        hits = list(re.finditer(pat, out))
        if len(hits) != 1:
            sys.exit(f"ERROR: text number {cfg} {col}: pattern matched {len(hits)} times, expected 1")
        m = hits[0]
        mean, sd = stats[(cfg, col)]
        out = out[:m.start()] + m.group(1) + mean + m.group(3) + sd + m.group(5) + out[m.end():]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="rewrite the paper files in place")
    g.add_argument("--check", action="store_true", help="exit 1 if a paper file differs from the CSVs")
    ap.add_argument("--only", choices=["phase3", "phase45"], help="default: both")
    a = ap.parse_args()

    want = {}
    if a.only != "phase45":
        want[PAPER] = render(PAPER.read_text(encoding="utf-8"), compute_stats())
    if a.only != "phase3":
        want.update(paper_tables_phase45.render())
    stale = 0
    for path, new in want.items():
        rel = path.relative_to(REPO).as_posix()
        old = path.read_text(encoding="utf-8") if path.is_file() else ""
        if new == old:
            print(f"{rel}: up to date")
            continue
        stale += 1
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                   f"a/{rel}", f"b/{rel}", n=0))
        if a.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(new, encoding="utf-8", newline="\n")
            print(f"written: {rel}")
    if stale and a.check:
        sys.exit(1)
    if stale and not a.write:
        print("\n(dry run: nothing written; use --write)")


if __name__ == "__main__":
    main()
