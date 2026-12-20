#!/usr/bin/env python3
"""Phase 4 robustness analysis: POST HOC, SECONDARY. It was not pre-registered.

    python scripts/phase4_robustness.py            # writes results/phase4/robustness_posthoc/
    python scripts/phase4_robustness.py --check    # recompute, exit 1 if the committed files differ

docs/PHASE4_PLAN.md (section 7) pre-specifies only paired t-tests with Holm correction. This script adds, on the primary
endpoint (all-repeats signal-averaged R@1) and for the same 7 contrasts (ablation - C0, 10 subjects):
  * exact two-sided sign-flip test of the mean, over all 2^10 = 1,024 sign patterns;
  * exact two-sided Wilcoxon signed-rank test, twice: Pratt (zeros ranked, no sign) and zero-drop (zeros removed);
  * BCa bootstrap 95% CI of the mean (20,000 resamples, seed 1). A NaN or infinite bound stops the script;
  * Holm across the 7 contrasts, for each test separately;
  * Phase 3 seed SD (sub-01, 3 seeds) next to Phase 4 subject SD (10 subjects, seed 42), per configuration.
The sign-flip, Pratt, BCa and Holm functions are the frozen Phase 5A and Phase 4 ones, imported and not changed.

Every output file name ends in _posthoc_secondary and every file starts with "post hoc, secondary". The CSVs carry that as
a comment line, so read them with comment="#" (pandas).
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aggregate_phase4 import holm  # noqa: E402
from aggregate_phase5 import BOOT_SEED, N_BOOT, _signs, bca_ci, sign_flip_p, wilcoxon_pratt  # noqa: E402
from paper_rounding import dec, mean, rnd, sample_sd  # noqa: E402

LABEL = "post hoc, secondary"
OUT = REPO / "results/phase4/robustness_posthoc"
P3_MASTER = REPO / "results/phase3_final/master_runs.csv"
P4_MASTER = REPO / "results/phase4/summary/phase4_master_runs.csv"
SUBJECTS = [f"sub-{i:02d}" for i in range(1, 11)]
CONFIGS = ["C0", "A1", "A3", "B1", "B2", "C2", "D2", "D3"]
PRIMARY = "sig_avg_r1"
SD_METRICS = ["sig_avg_r1", "sig_avg_r5", "sig_avg_r10", "sig_avg_mrr"]
TESTS = ["p_sign_flip", "p_wilcoxon_pratt", "p_wilcoxon_zero_drop"]


def read(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wilcoxon_zero_drop(d: list) -> dict:
    """Exact signed-rank after removing zeros. Without zeros Pratt's ranking is the ordinary one."""
    return wilcoxon_pratt([x for x in d if x != 0])


def finite(name: str, *xs: float) -> None:
    if not all(math.isfinite(x) for x in xs):
        raise SystemExit(f"ERROR: {name} is not finite: {xs}")


def contrasts(value: dict) -> list:
    """value[(subject, config)] = CSV string of the primary endpoint."""
    out = []
    for c in CONFIGS[1:]:
        exact = [dec(value[s, c]) - dec(value[s, "C0"]) for s in SUBJECTS]     # Decimal, so ties and zeros are exact
        d = [float(x) for x in exact]
        if len(_signs(len(d))) != 1024:
            raise SystemExit("ERROR: the sign-flip test must enumerate 1,024 patterns")
        pratt, drop, (lo, hi) = wilcoxon_pratt(d), wilcoxon_zero_drop(d), bca_ci(d)
        finite(f"{c} - C0 BCa interval", lo, hi)
        out.append({"analysis": LABEL, "metric": PRIMARY, "contrast": f"{c} - C0", "n": len(d), "mean_delta": mean(exact),
                    "sign_patterns": 1024, "p_sign_flip": sign_flip_p(d), "n_zero": pratt["n_zero"],
                    "w_plus_pratt": pratt["w_plus"], "w_minus_pratt": pratt["w_minus"], "p_wilcoxon_pratt": pratt["p"],
                    "w_plus_zero_drop": drop["w_plus"], "w_minus_zero_drop": drop["w_minus"],
                    "p_wilcoxon_zero_drop": drop["p"], "bca_ci_low": lo, "bca_ci_high": hi,
                    "bca_resamples": N_BOOT, "bca_seed": BOOT_SEED})
    for key in TESTS:
        ps = [r[key] for r in out]
        finite(key, *ps)
        for r, p in zip(out, holm(ps)):
            r[f"{key}_holm"] = p
    return out


def sd_rows() -> list:
    """Two different spreads, side by side: seeds within sub-01, and subjects at seed 42."""
    p3 = [r for r in read(P3_MASTER) if r["status"] == "succeeded"]
    p4, out = read(P4_MASTER), []
    variant = {r["config_id"]: r["variant"] for r in p4}
    for m in SD_METRICS:
        for c in CONFIGS:
            seeds = [r[m] for r in p3 if r["variant"] == variant[c]]
            subs = [r[m] for r in p4 if r["config_id"] == c]
            if (len(seeds), len(subs)) != (3, 10):
                raise SystemExit(f"ERROR: {c} {m}: {len(seeds)} seeds and {len(subs)} subjects, expected 3 and 10")
            a, b = sample_sd(seeds), sample_sd(subs)
            out.append({"analysis": LABEL, "metric": m, "config_id": c, "phase3_sub01_n_seeds": 3,
                        "phase3_seed_sd": a, "phase4_n_subjects": 10, "phase4_subject_sd": b,
                        "subject_sd_over_seed_sd": b / a})
    return out


def to_csv(table: list, title: str) -> str:
    f = io.StringIO()
    f.write(f"# {LABEL}: {title}\n")
    w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    return f.getvalue()


def p_text(p) -> str:
    return "<0.001" if dec(p) < dec("0.001") else rnd(p, 3)


def markdown(tests: list, sds: list) -> str:
    t = [{k: str(v) for k, v in r.items()} for r in tests]
    s = {(r["metric"], r["config_id"]): {k: str(v) for k, v in r.items()} for r in sds}
    paired = {r["comparison"]: r for r in read(REPO / "results/phase4/summary/paired_tests.csv") if r["metric"] == PRIMARY}
    for r in t:
        if rnd(r["mean_delta"], 4) != rnd(paired[r["contrast"]]["mean_delta"], 4):
            raise SystemExit(f"ERROR: {r['contrast']}: mean delta differs from paired_tests.csv")
    lines = [f"# Phase 4 robustness ({LABEL})", "",
             "These analyses were chosen after the Phase 4 results were known. They do not replace the pre-registered paired "
             "t-tests in `../summary/paired_tests.csv`, whose Holm p-values are repeated in the second table column for "
             "comparison.", "",
             f"## Primary endpoint R@1, ablation − C0, 10 subjects ({LABEL})", "",
             "All p-values are two-sided and Holm-corrected over the 7 contrasts. BCa intervals are not corrected.", "",
             "| Contrast | Pre-registered t-test | Mean Δ (pp) | Sign-flip (1,024 patterns) | Wilcoxon, Pratt | "
             "Wilcoxon, zero-drop | Zeros | BCa 95% CI (pp) |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['contrast'].replace('-', '−')} | {p_text(paired[r['contrast']]['p_holm'])} | "
              f"{rnd(r['mean_delta'], 2, plus=True)} | " + " | ".join(p_text(r[f"{k}_holm"]) for k in TESTS)
              + f" | {r['n_zero']} | [{rnd(r['bca_ci_low'], 2, plus=True)}, {rnd(r['bca_ci_high'], 2, plus=True)}] |" for r in t]
    lines += ["", "A non-significant contrast means no evidence of a difference. With 10 subjects the smallest possible "
              f"two-sided exact p-value is 2/1,024 = {rnd(dec(2) / dec(1024), 4)}, or {rnd(dec(14) / dec(1024), 4)} after "
              "Holm over 7 contrasts.", "",
              f"## Seed SD and subject SD ({LABEL})", "",
              "Phase 3 SD: sub-01, 3 training seeds. Phase 4 SD: 10 subjects, seed 42. The subject SD also contains seed "
              "noise, because each subject has one seed. An SD from 3 values is very imprecise, so the ratios are "
              "descriptive only.", "",
              "| Config | R@1 seed SD | R@1 subject SD | Ratio | MRR seed SD | MRR subject SD | Ratio |",
              "|---|---|---|---|---|---|---|"]
    for c in CONFIGS:
        a, b = s[PRIMARY, c], s["sig_avg_mrr", c]
        lines.append(f"| {c} | {rnd(a['phase3_seed_sd'], 2)} | {rnd(a['phase4_subject_sd'], 2)} | "
                     f"{rnd(a['subject_sd_over_seed_sd'], 1)} | {rnd(b['phase3_seed_sd'], 3)} | "
                     f"{rnd(b['phase4_subject_sd'], 3)} | {rnd(b['subject_sd_over_seed_sd'], 1)} |")
    lines += ["", "R@5 and R@10 are in the CSV.", ""]
    return "\n".join(lines)


def outputs() -> dict:
    value = {(r["subject"], r["config_id"]): r[PRIMARY] for r in read(P4_MASTER)}
    tests, sds = contrasts(value), sd_rows()
    return {"robustness_tests_posthoc_secondary.csv": to_csv(
                tests, "exact sign-flip, exact signed-rank (Pratt and zero-drop), BCa; Holm over the 7 contrasts"),
            "seed_sd_vs_subject_sd_posthoc_secondary.csv": to_csv(
                sds, "Phase 3 seed SD (sub-01) and Phase 4 subject SD (seed 42), sample SD"),
            "robustness_posthoc_secondary.md": markdown(tests, sds)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="recompute and compare with the files on disk")
    a = ap.parse_args()
    bad = 0
    for name, text in outputs().items():
        p = OUT / name
        if a.check:
            ok = p.is_file() and p.read_text(encoding="utf-8") == text
            bad += not ok
            print(f"{'ok' if ok else 'DIFFERS'}: {p.relative_to(REPO).as_posix()}")
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8", newline="\n")
            print(f"written: {p.relative_to(REPO).as_posix()}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
