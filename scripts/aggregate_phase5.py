#!/usr/bin/env python3
"""
Phase 5A aggregation: validate all 20 runs, then run the analysis pre-specified in docs/PHASE5_PLAN.md, section 9.

    python scripts/aggregate_phase5.py --phase5-root results/phase5 --expected-tag phase5-frozen
    python scripts/aggregate_phase5.py --pilot-check results/phase5/pilot --cache-root /tmp/nv/emb   # section 8 gate

Design: sub-01 ... sub-10 x {V1, V2} at seed 42 from <phase5-root>/sub-XX/<variant>_s42/. B1 and C0 are the Phase 4
rows (sub-01: Phase 3) of results/phase4/summary/, read-only and required to equal tag phase4-results.

Contrasts: V2 - V1 (primary), V1 - B1, V2 - C0. For every metric: two-sided paired t-test (df = 9), d_z, 95% t-CI,
wins, Holm across the three contrasts. Robustness, on the primary endpoint sig_avg_r1 only: exact sign-flip permutation test, exact
Wilcoxon signed-rank with Pratt zeros (Holm across the three contrasts for each), and a 20,000-resample BCa bootstrap
95% CI (seed 1).

The analysis refuses to run while a section 4.6 hash is TBD, on any validation failure (exit 1) and on an incomplete
matrix (exit 2): then only validation_report.txt is written.

Outputs (<phase5-root>/summary/): phase5_master_runs.csv (40 rows), phase5_repeat_curve.csv, per_subject_<metric>.csv,
summary_by_config.csv, contrasts.csv, robustness.csv, paired_sig_avg_r1.{png,pdf}, validation_report.txt, summary.md.
"""

from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import aggregate_phase4 as agg4  # noqa: E402
import phase5_build_cache as pb  # noqa: E402
import run_phase4 as rp  # noqa: E402
import run_phase5 as r5  # noqa: E402
from src.data.channels import EXPECTED_63_CHANNELS  # noqa: E402

CONFIGS = ["C0", "B1", "V1", "V2"]
VARIANT = {"C0": rp.CONFIG_IDS["C0"], **r5.VARIANTS}
LABELS = {"C0": "C0: CLIP B/32 + DINOv2 (Phase 4 anchor)", "B1": "B1: CLIP B/32, final (Phase 4)",
          "V1": "V1: CLIP H/14, final", "V2": "V2: CLIP H/14, block 11 patch mean"}
CONTRASTS = [("V2", "V1", "primary"), ("V1", "B1", "secondary"), ("V2", "C0", "secondary")]
PRIMARY, SECONDARY, MASTER_FIELDS = agg4.PRIMARY, agg4.SECONDARY, agg4.MASTER_FIELDS
METRICS = [PRIMARY, *SECONDARY]
ALPHA = 0.05
N_BOOT, BOOT_SEED = 20000, 1
COMPARATOR_TAG = "phase4-results"
P4_MASTER = ROOT / "results/phase4/summary/phase4_master_runs.csv"
P4_CURVE = ROOT / "results/phase4/summary/phase4_repeat_curve.csv"


# --------------------------------------------------------------------------------------------------------------
# Statistics (section 9). paired_test and holm are the Phase 4 functions.
# --------------------------------------------------------------------------------------------------------------
def deltas(value: Dict[str, Dict[str, float]], a: str, b: str) -> List[float]:
    """a - b per subject, in subject order. Rounded far below the stored precision (4-6 decimals) so that float
    noise cannot turn a zero or a tie into a non-zero or untied difference."""
    return [round(value[s][a] - value[s][b], 10) for s in r5.ALL_SUBJECTS]


def _signs(m: int) -> np.ndarray:
    """All 2^m sign vectors, shape (2^m, m)."""
    return 1 - 2 * ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1)


def sign_flip_p(d: Sequence[float]) -> float:
    """Exact two-sided sign-flip permutation p-value of the mean (all 2^n sign assignments)."""
    x = np.asarray(d, dtype=float)
    return float(np.mean(np.abs(_signs(len(x)) @ x) >= abs(x.sum()) - 1e-9))


def wilcoxon_pratt(d: Sequence[float]) -> Dict[str, float]:
    """Exact two-sided Wilcoxon signed-rank with Pratt zeros: zeros take part in the ranking (mid-ranks for ties) and
    get no sign; the null distribution enumerates every sign assignment of the non-zero differences."""
    from scipy.stats import rankdata

    x = np.asarray(d, dtype=float)
    ranks, nz = rankdata(np.abs(x)), x != 0
    w_plus, w_minus = float(ranks[x > 0].sum()), float(ranks[x < 0].sum())
    null = np.abs(_signs(int(nz.sum())) @ ranks[nz]) if nz.any() else np.zeros(1)
    return {"w_plus": w_plus, "w_minus": w_minus, "n_zero": int((~nz).sum()),
            "p": float(np.mean(null >= abs(w_plus - w_minus) - 1e-9))}


def bca_ci(d: Sequence[float], n_resamples: int = N_BOOT, seed: int = BOOT_SEED,
           conf: float = 0.95) -> Tuple[float, float]:
    """BCa bootstrap CI of the mean. NaN when all differences are equal (no resampling distribution)."""
    from scipy.stats import norm

    x = np.asarray(d, dtype=float)
    n = len(x)
    if np.ptp(x) == 0:
        return float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
    boot, theta = np.round(x[idx].mean(axis=1), 10), round(float(x.mean()), 10)
    z0 = norm.ppf(((boot < theta).mean() + (boot <= theta).mean()) / 2)      # mid-rank: the metric is discrete
    jack = (x.sum() - x) / (n - 1)
    u = jack.mean() - jack
    acc = (u ** 3).sum() / (6 * (u ** 2).sum() ** 1.5)
    z = norm.ppf([(1 - conf) / 2, (1 + conf) / 2])
    lo, hi = np.quantile(boot, norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))))
    return float(lo), float(hi)


def run_contrasts(value: Dict[str, Dict[str, Dict[str, float]]]) -> List[Dict[str, Any]]:
    rows = []
    for m in METRICS:
        block = [{"metric_role": "primary" if m == PRIMARY else "secondary", "metric": m, "contrast": f"{a} - {b}",
                  "contrast_role": role, **agg4.paired_test(deltas(value[m], a, b))} for a, b, role in CONTRASTS]
        for r, p in zip(block, agg4.holm([r["p"] for r in block])):
            r["p_holm"], r["significant_holm_0.05"] = p, (not math.isnan(p)) and p < ALPHA
        rows += block
    return rows


def run_robustness(value: Dict[str, Dict[str, Dict[str, float]]]) -> List[Dict[str, Any]]:
    """The three robustness tests of section 9, on sig_avg_r1 only (no other metric gets them)."""
    rows = []
    for a, b, role in CONTRASTS:
        d = deltas(value[PRIMARY], a, b)
        w, (lo, hi) = wilcoxon_pratt(d), bca_ci(d)
        rows.append({"metric": PRIMARY, "contrast": f"{a} - {b}", "contrast_role": role, "n": len(d),
                     "mean_delta": st.mean(d), "p_sign_flip": sign_flip_p(d), "w_plus": w["w_plus"],
                     "w_minus": w["w_minus"], "n_zero": w["n_zero"], "p_wilcoxon_pratt": w["p"],
                     "bca_ci_low": lo, "bca_ci_high": hi, "bca_resamples": N_BOOT, "bca_seed": BOOT_SEED})
    for key in ("p_sign_flip", "p_wilcoxon_pratt"):
        for r, p in zip(rows, agg4.holm([r[key] for r in rows])):
            r[f"{key}_holm"] = p
    return rows


# --------------------------------------------------------------------------------------------------------------
# Comparators (B1, C0)
# --------------------------------------------------------------------------------------------------------------
def comparator_problems(tag: str = COMPARATOR_TAG) -> List[str]:
    """The two Phase 4 summary files on disk must be the ones committed at phase4-results."""
    bad = []
    for path in (P4_MASTER, P4_CURVE):
        rel = path.relative_to(ROOT).as_posix()
        want = rp._git("rev-parse", "--verify", "--quiet", f"{tag}:{rel}")
        got = rp._git("hash-object", "--no-filters", rel) if path.is_file() else None
        if not want or got != want:
            bad.append(f"{rel}: git blob {got} != {tag} {want}")
    return bad


def load_comparators() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    keep = {(s, c) for s in r5.ALL_SUBJECTS for c in ("C0", "B1")}
    master = [r for r in agg4.read_csv_rows(P4_MASTER) if (r["subject"], r["config_id"]) in keep]
    curve = [r for r in agg4.read_csv_rows(P4_CURVE) if (r["subject"], r["config_id"]) in keep]
    if {(r["subject"], r["config_id"]) for r in master} != keep or len(master) != len(keep) \
            or len(curve) != len(keep) * len(rp.K_CURVE) or any(int(r["training_seed"]) != r5.SEED for r in master):
        raise r5.Phase5Error("the Phase 4 summary does not hold exactly one seed-42 B1 and C0 row per subject")
    for r in master:
        r.update({f: float(r[f]) for f in MASTER_FIELDS}, training_seed=int(r["training_seed"]),
                 best_epoch=int(r["best_epoch"]), source=f"{P4_MASTER.name} ({r['source']})")
    for r in curve:
        r.update(training_seed=int(r["training_seed"]), k_repeats=int(r["k_repeats"]),
                 **{k: float(r[k]) for k in ("recall_at_1", "recall_at_5", "mrr")})
    return master, curve


# --------------------------------------------------------------------------------------------------------------
# Validation of the 10 x 2 matrix
# --------------------------------------------------------------------------------------------------------------
def provenance_problems(prov: Dict[str, Any], sha: Optional[str], config_id: str) -> List[str]:
    p3, h, bad = rp.phase3_hashes(), prov.get("hashes") or {}, []
    if prov.get("git_commit") != sha or prov.get("git_dirty") is not False:
        bad.append(f"provenance commit {prov.get('git_commit')} dirty={prov.get('git_dirty')}")
    bad += [f"{k} sha256 {h.get(k)} != Phase 3" for k in ("eval_retrieval_py", "eval_signal_averaged_py")
            if h.get(k) != p3[k]]
    want = {fn: s for fn, s in r5.expected_cache_sha256(config_id).items() if fn != "image_sha256.csv"}
    got = {fn: (r or {}).get("sha256") for fn, r in (h.get("visual_feature_cache") or {}).items()}
    if got != want:                                        # run_training hashes the three files the loader reads
        bad.append(f"provenance visual-cache hashes differ from section 4.6: {got}")
    return bad


def run_problems(run: Dict[str, Any], man: Optional[Dict[str, Any]], sha: Optional[str], tag: str, config_id: str,
                 subject: str, pilot: bool, pins: Dict[str, Any]) -> List[str]:
    """Everything that must hold for one run, beyond run_phase4.validate_run."""
    rec, prov = run["record"], run["provenance"]
    bad = agg4.record_problems(rec, sha, tag, pins) + provenance_problems(prov, sha, config_id) \
        + r5.saved_config_problems(run["config"], config_id, subject)
    if rec.get("visual_feature_cache_sha256") != r5.expected_cache_sha256(config_id):
        bad.append("run_record visual-cache hashes differ from section 4.6")
    if rec.get("run_name") != r5.run_name_of(config_id) or rec.get("config_id") != config_id:
        bad.append(f"run_record run_name={rec.get('run_name')!r} config_id={rec.get('config_id')!r} "
                   f"(need {r5.run_name_of(config_id)!r}, {config_id!r})")
    if bool(rec.get("pilot")) != pilot:
        bad.append(f"run_record pilot={rec.get('pilot')}")
    if (run["config"].get("eeg_model") or {}).get("ch_names") != list(EXPECTED_63_CHANNELS):
        bad.append("config eeg_model.ch_names differ from the 63 expected channels")
    if man is None:
        bad.append("no preprocessing_manifest.json for this subject")
    else:
        want = {r["name"]: r["sha256"] for r in man.get("processed_files", []) if r["name"].endswith("_meta.csv")}
        got = {k: (r or {}).get("sha256") for k, r in ((prov.get("hashes") or {}).get("dataset_manifests") or {}).items()}
        if got != want:
            bad.append("provenance dataset-manifest hashes differ from the subject's preprocessing manifest")
    missing_k = [k for k in rp.K_CURVE if str(k) not in run["test_metrics"]["signal_averaged"]["curve"]]
    if missing_k:
        bad.append(f"repeat curve lacks k={missing_k}")
    return bad


def manifest_problems(man: Dict[str, Any], sha: Optional[str], pins: Dict[str, Any]) -> List[str]:
    bad = [] if man.get("status") == "ok" else [f"status {man.get('status')}"]
    bad += [f"structure {k}: {c['observed']} != {c['expected']}"
            for k, c in (man.get("structure_checks") or {}).items() if not c["ok"]]
    if man.get("val_concepts_sha256") != r5.VAL_CONCEPTS_SHA256:
        bad.append("validation-concept sha256 differs from Phase 4")
    if (man.get("git") or {}).get("commit") != sha:
        bad.append(f"built at commit {(man.get('git') or {}).get('commit')}")
    if any(not r.get("identical") for r in man.get("rebuilds", [])):
        bad.append("a resume rebuild was not byte-identical")
    env = man.get("environment") or {}
    bad += [f"preprocessing {p} {env.get(p)} != pin {pins['assert'][p]}"
            for p in ("mne", "scipy", "numpy", "pandas", "PyYAML") if env.get(p) != pins["assert"][p]]
    return bad


def same_as_phase4(man: Dict[str, Any], subject: str) -> str:
    """Informational: how many processed EEG files equal the ones the Phase 4 comparators were trained on."""
    p4 = ROOT / "results/phase4" / ("pilot" if subject == rp.PILOT_SUBJECT else "") / subject / "preprocessing_manifest.json"
    if not p4.is_file():
        return "no Phase 4 manifest to compare with"
    ref = {r["name"]: r["sha256"] for r in rp.read_json(p4)["processed_files"]}
    n = sum(ref.get(r["name"]) == r["sha256"] for r in man.get("processed_files", []))
    return f"{n}/{len(ref)} processed files byte-identical to Phase 4" + (
        " (the pilot's rebuild; sub-01's B1 and C0 used the Phase 3 data)" if subject == rp.PILOT_SUBJECT else "")


def validate(root: Path, expected_tag: str) -> Dict[str, Any]:
    pins = r5.read_pins()
    v: Dict[str, Any] = {"failures": [], "incomplete": [], "flags": [], "checks": [], "runs": {}}
    fail, check = v["failures"].append, v["checks"].append
    sha, go = rp.resolve_tag(expected_tag), rp.resolve_tag(r5.GO_TAG)
    v.update(expected_tag=expected_tag, sha=sha, go_sha=go)
    if not sha:
        fail(f"tag {expected_tag} does not resolve in this repository (git fetch --tags)")
    if go != sha:
        fail(f"tag {r5.GO_TAG} resolves to {go}, not to {expected_tag} ({sha})")
    check(f"tags: {expected_tag} = {sha}; {r5.GO_TAG} = {go}")

    pilot_json = root / "pilot" / "pilot_report.json"
    pilot = rp.read_json(pilot_json) if pilot_json.is_file() else {}
    if pilot.get("pass") is not True or pilot.get("sha") != sha:
        fail(f"{pilot_json}: pass={pilot.get('pass')} at {pilot.get('sha')} (need a passed pilot at {sha})")
    bad = comparator_problems()
    for b in bad:
        fail(f"comparators: {b}")
    if not bad:
        check(f"comparators: B1 and C0 from {P4_MASTER.name} and {P4_CURVE.name}, identical to tag {COMPARATOR_TAG}")

    signatures: Dict[Tuple, List[str]] = {}
    pythons = set()
    for sub in r5.ALL_SUBJECTS:
        man_path = root / sub / "preprocessing_manifest.json"
        man = rp.read_json(man_path) if man_path.is_file() else None
        if man is not None:
            for b in manifest_problems(man, sha, pins):
                fail(f"{sub} preprocessing: {b}")
            check(f"{sub} preprocessing: {agg4.resume_history(man)}; {same_as_phase4(man, sub)}")
        other = sorted(d.name for d in (root / sub).glob("*") if d.is_dir() and not d.name.startswith(".")
                       and d.name not in r5.RUN_NAMES.values())
        if other:
            fail(f"{sub}: run folders {other} are not Phase 5A runs (only {sorted(r5.RUN_NAMES.values())})")
        for cid, variant in r5.CONFIG_IDS.items():
            run_dir = root / sub / r5.run_name_of(cid)
            problems = rp.validate_run(run_dir, sub, variant, r5.SEED)
            if problems == ["missing"]:
                v["incomplete"].append(f"{sub} {cid}: missing")
                continue
            if problems:
                fail(f"{sub} {cid}: invalid run: {problems}")
                continue
            run = agg4.load_run(run_dir)
            for b in run_problems(run, man, sha, r5.GO_TAG, cid, sub, False, pins):
                fail(f"{sub} {cid}: {b}")
            env = run["record"].get("environment") or {}
            pythons.add(env.get("python"))
            signatures.setdefault(agg4.env_signature(env), []).append(f"{sub} {cid}")
            v["runs"][(sub, cid)] = run
    if len(signatures) > 1:
        fail(f"environment (torch/CUDA/GPU/packages) differs across runs: {list(signatures.values())}")
    if len(pythons) > 1:
        v["flags"].append(f"Python patch versions differ across runs (logged, not failing): {sorted(map(str, pythons))}")
    v["status"] = "FAIL" if v["failures"] else ("INCOMPLETE" if v["incomplete"] else "PASS")
    check(f"runs: {len(r5.ALL_SUBJECTS) * len(r5.CONFIG_IDS)} expected, {len(v['runs'])} present, "
          f"{len(v['incomplete'])} missing")
    return v


def write_validation_report(v: Dict[str, Any], root: Path, path: Path) -> str:
    lines = ["NeuroVision Phase 5A - validation report", f"generated: {rp.utc_now()}",
             f"expected tag: {v['expected_tag']} -> {v['sha']}", f"{r5.GO_TAG}: {v['go_sha']}",
             f"phase5 root: {root}", f"STATUS: {v['status']}", ""]
    for title, key in (("FAILURES", "failures"), ("INCOMPLETE", "incomplete"), ("FLAGS (not failing)", "flags"),
                       ("CHECKS", "checks")):
        lines += [f"{title} ({len(v[key])}):", *([f"  - {x}" for x in v[key]] or ["  (none)"]), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# Analysis output
# --------------------------------------------------------------------------------------------------------------
def build_tables(runs: Dict[Tuple[str, str], Dict[str, Any]]):
    """(master rows, curve rows, value[metric][subject][config])."""
    master, curve = load_comparators()
    for (sub, cid), run in runs.items():
        name = r5.run_name_of(cid)
        head = {"subject": sub, "config_id": cid, "run_name": name, "variant": VARIANT[cid], "training_seed": r5.SEED}
        master.append({**head, "status": "succeeded", **agg4.map_metrics(run["test_metrics"]),
                       "ckpt_sha256": run["record"].get("best_pt_sha256"), "source": f"phase5/{sub}/{name}"})
        curve += [{**head, **c} for c in agg4.map_curve(run["test_metrics"])]
    key = lambda r: (r5.ALL_SUBJECTS.index(r["subject"]), CONFIGS.index(r["config_id"]), r.get("k_repeats", 0))  # noqa: E731
    master.sort(key=key)
    curve.sort(key=key)
    value: Dict[str, Dict[str, Dict[str, float]]] = {m: {s: {} for s in r5.ALL_SUBJECTS} for m in [*METRICS, "best_val_mrr"]}
    for r in master:
        for m in MASTER_FIELDS:
            value[m][r["subject"]][r["config_id"]] = float(r[m])
    for r in curve:
        if r["k_repeats"] in agg4.CURVE_KS:
            value[f"curve_r1_k{r['k_repeats']}"][r["subject"]][r["config_id"]] = float(r["recall_at_1"])
    return master, curve, value


def summarise(value: Dict[str, Dict[str, Dict[str, float]]]) -> List[Dict[str, Any]]:
    rows = []
    for m, by_subject in value.items():
        for c in CONFIGS:
            xs = [by_subject[s][c] for s in r5.ALL_SUBJECTS]
            rows.append({"metric": m, "config_id": c, "variant": VARIANT[c], "n_subjects": len(xs), "mean": st.mean(xs),
                         "sd": st.stdev(xs), "min": min(xs), "max": max(xs)})
    return rows


def plot_paired(value: Dict[str, Dict[str, float]], tests: List[Dict[str, Any]], out: Path) -> None:
    """Per-subject paired R@1 for the three contrasts (one line per subject, the mean in blue). Numbers: summary.md."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, accent = "#191919", "#666666", "#e4e4e4", "#257de0"
    fig, axes = plt.subplots(1, len(CONTRASTS), figsize=(7.2, 3.3), sharey=True, layout="constrained")
    for ax, (a, b, role) in zip(axes, CONTRASTS):
        for i, s in enumerate(r5.ALL_SUBJECTS):
            ax.plot([0, 1], [value[s][b], value[s][a]], color="#a6a6a6", lw=1.1, marker="o", ms=4, mec="white", mew=0.7,
                    label="one subject" if i == 0 else None, zorder=2)
        ax.plot([0, 1], [st.mean(value[s][c] for s in r5.ALL_SUBJECTS) for c in (b, a)], color=accent, lw=2.4,
                marker="o", ms=8, mec="white", mew=1.4, label="mean (n = 10)", zorder=3)
        r = next(t for t in tests if t["metric"] == PRIMARY and t["contrast"] == f"{a} - {b}")
        ax.set_title(f"{a} \u2212 {b} ({role})\n{r['mean_delta']:+.2f} pp [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]",
                     fontsize=8.5, color=ink)
        ax.set_xticks([0, 1], [b, a])
        ax.set_xlim(-0.25, 1.25)
        ax.grid(axis="y", color=grid, lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=8, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    axes[0].set_ylabel("Signal-averaged R@1 (%)", fontsize=8.5, color=muted)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False, fontsize=8,
               labelcolor=ink)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"paired_{PRIMARY}.{ext}", dpi=200)
    plt.close(fig)


def reading(r: Dict[str, Any]) -> str:
    """Section 9 wording: hedged, and a non-significant contrast is never called equivalence."""
    if not r["significant_holm_0.05"]:
        return "no evidence of a difference"
    a, b = r["contrast"].split(" - ")
    return f"consistent with {a} {'higher' if r['mean_delta'] > 0 else 'lower'} than {b}"


def write_summary_md(path: Path, v: Dict[str, Any], summary: List[Dict[str, Any]], tests: List[Dict[str, Any]],
                     robust: List[Dict[str, Any]], value: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    by = {(r["metric"], r["config_id"]): r for r in summary}
    cols = [PRIMARY, "sig_avg_r5", "sig_avg_r10", "sig_avg_mrr", "emb_avg_e2i_r1", "one_repeat_k1_r1", "all_trials_e2i_r1"]
    lines = ["# Phase 5A summary", "",
             f"Tag `{v['expected_tag']}` = `{v['sha']}`. Seed 42, 10 subjects. B1 and C0 are the Phase 4 runs (sub-01: "
             "Phase 3); V1 and V2 are from this phase.", "", "## Mean ± sample SD across subjects", "",
             "| Config | R@1 (%) | R@5 (%) | R@10 (%) | MRR | Emb-avg R@1 | k=1 R@1 | All-trials R@1 |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {LABELS[c]} | " + " | ".join(f"{by[(m, c)]['mean']:.{agg4.dp_of(m)}f} ± {by[(m, c)]['sd']:.{agg4.dp_of(m)}f}"
                                               for m in cols) + " |" for c in CONFIGS]
    lines += ["", "## Contrasts (two-sided paired t-tests, Holm across the three contrasts within each metric)", "",
              "| Metric | Contrast | Δ mean | 95% CI | t(df) | p | p Holm | d_z | wins | Reading |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['metric']} ({r['metric_role']}) | {r['contrast']} ({r['contrast_role']}) | {r['mean_delta']:+.4f} | "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['t']:.2f} ({r['df']}) | {r['p']:.4g} | {r['p_holm']:.4g} | "
              f"{r['d_z']:.2f} | {r['wins']}/{r['n']} | {reading(r)} |" for r in tests]
    lines += ["", f"## Robustness on {PRIMARY} (secondary)", "",
              "| Contrast | Δ mean | Sign-flip p (Holm) | Wilcoxon-Pratt p (Holm) | zeros | BCa 95% CI |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {r['contrast']} | {r['mean_delta']:+.4f} | {r['p_sign_flip']:.4g} ({r['p_sign_flip_holm']:.4g}) | "
              f"{r['p_wilcoxon_pratt']:.4g} ({r['p_wilcoxon_pratt_holm']:.4g}) | {r['n_zero']} | "
              f"[{r['bca_ci_low']:+.4f}, {r['bca_ci_high']:+.4f}] |" for r in robust]
    lines += ["", f"## Per-subject {PRIMARY} (%)", "", "| Subject | " + " | ".join(CONFIGS) + " | V2 − V1 | V1 − B1 | V2 − C0 |",
              "|---|" + "---|" * (len(CONFIGS) + 3)]
    ds = [deltas(value[PRIMARY], a, b) for a, b, _ in CONTRASTS]
    lines += [f"| {s} | " + " | ".join(f"{value[PRIMARY][s][c]:.2f}" for c in CONFIGS) + " | "
              + " | ".join(f"{d[i]:+.2f}" for d in ds) + " |" for i, s in enumerate(r5.ALL_SUBJECTS)]
    lines += ["", "V1 − B1 changes backbone scale, pretraining data and activation together; V2 − C0 changes backbone, "
              "depth and fusion together. \"No evidence of a difference\" is not evidence of equivalence."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate(root: Path, expected_tag: str, out: Path) -> int:
    r5.require_frozen_hashes()
    v = validate(root, expected_tag)
    print(write_validation_report(v, root, out / "validation_report.txt"))
    if v["status"] != "PASS":
        print(f"Validation {v['status']}: no analysis output written.")
        return 1 if v["status"] == "FAIL" else 2
    master, curve, value = build_tables(v["runs"])
    head = ["subject", "config_id", "run_name", "variant", "training_seed"]
    agg4.write_csv(out / "phase5_master_runs.csv", master,
                   [*head, "status", *MASTER_FIELDS, "best_epoch", "ckpt_sha256", "source"])
    agg4.write_csv(out / "phase5_repeat_curve.csv", curve, [*head, "k_repeats", "recall_at_1", "recall_at_5", "mrr"])
    for m, by_subject in value.items():
        agg4.write_csv(out / f"per_subject_{m}.csv", [{"subject": s, **{c: by_subject[s][c] for c in CONFIGS}}
                                                      for s in r5.ALL_SUBJECTS])
    summary, tests, robust = summarise(value), run_contrasts(value), run_robustness(value)
    agg4.write_csv(out / "summary_by_config.csv", summary)
    agg4.write_csv(out / "contrasts.csv", tests)
    agg4.write_csv(out / "robustness.csv", robust)
    write_summary_md(out / "summary.md", v, summary, tests, robust, value)
    plot_paired(value[PRIMARY], tests, out)
    print(f"PASS: outputs in {out}")
    return 0


# --------------------------------------------------------------------------------------------------------------
# Pilot gate (section 8): cache gate + sub-01 / B1 / seed 42 vs Phase 3, with the Phase 4 section 6 criteria
# --------------------------------------------------------------------------------------------------------------
def cache_gate_problems(cache_root: Path) -> List[str]:
    """Section 8.1: section 4.6 hashes, then shapes, N, the recorded indexing guard and b32q provenance check, and
    metadata vs b32q."""
    bad = [p for cid in ("B1", "V1", "V2") for p in r5.check_cache(cache_root / r5.CACHE_OF[cid], cid)[1]]
    return bad or [p for name in pb.CACHES for p in pb.cache_dir_problems(cache_root / name, name, cache_root / "b32q")]


def pilot_check(pilot_dir: Path, expected_tag: str, cache_root: Path) -> int:
    r5.require_frozen_hashes()
    pins, gates, reported = r5.read_pins(), [], []
    sha, sub, variant = rp.resolve_tag(expected_tag), r5.PILOT_SUBJECT, r5.BASE_VARIANT
    run_name = r5.run_name_of(r5.PILOT_CONFIG)
    run_dir, man_path = pilot_dir / sub / run_name, pilot_dir / sub / "preprocessing_manifest.json"
    p3 = {r["run_name"]: r for r in agg4.read_csv_rows(rp.PHASE3_MASTER_CSV)}[run_name]

    def gate(name: str, ok: bool, detail: str) -> None:
        gates.append({"gate": name, "pass": bool(ok), "detail": detail})

    bad = cache_gate_problems(cache_root)
    gate("cache gate: section 4.6 hashes, recorded indexing guard and b32q provenance (64 images), shapes and N, "
         "metadata identical to b32q", not bad,
         "; ".join(bad) or "h14final and h14b11mean OK")
    problems = rp.validate_run(run_dir, sub, variant, r5.SEED)
    gate("run complete and valid", not problems, "; ".join(problems) or str(run_dir))
    run = None if problems else agg4.load_run(run_dir)
    man = rp.read_json(man_path) if man_path.is_file() else None
    bad = manifest_problems(man, sha, pins) if man else [f"{man_path} missing"]
    gate("preprocessing manifest (structure, commit, versions, 83 Phase 4 validation concepts)", not bad,
         "; ".join(bad) or f"val-concept sha256 {man['val_concepts_sha256']}")
    if man:
        counts = {k: man["counts"].get(k) for k in agg4.PILOT_TRIALS}
        extra = []
        if run:
            hist = agg4.read_csv_rows(run_dir / "history.csv")
            if hist and int(float(hist[0]["val_n_trials"])) != agg4.PILOT_TRIALS["val_trials"]:
                extra.append(f"history val_n_trials={hist[0]['val_n_trials']}")
            if int(run["test_metrics"]["metrics"]["n_trials"]) != agg4.PILOT_TRIALS["test_trials"]:
                extra.append(f"test n_trials={run['test_metrics']['metrics']['n_trials']}")
        gate("trial counts 63,480 / 3,360 / 16,224", counts == agg4.PILOT_TRIALS and not extra, f"{counts} {extra or ''}")
        want = {fn: r["sha256"] for fn, r in rp.phase3_hashes()["dataset_manifests"].items()}
        ours = {r["name"]: (r["sha256"], r.get("sha256_crlf")) for r in man["processed_files"]
                if r["name"].endswith("_meta.csv")}
        bad = sorted(fn for fn in set(want) | set(ours) if want.get(fn) not in ours.get(fn, ()))
        gate("8 *_meta.csv match the Phase 3 SHA-256 (raw or LF->CRLF)", len(want) == 8 and not bad, f"mismatch {bad or 'none'}")
        reported.append(("processed data", same_as_phase4(man, sub)))
        reported.append(("preprocessing resume history", agg4.resume_history(man)))
    if run:
        rec = run["record"]
        bad = run_problems(run, man, sha, expected_tag, r5.PILOT_CONFIG, sub, True, pins)
        gate("code, run type, environment, config = B1, b32q cache and eval-script hashes", not bad,
             "; ".join(bad) or f"commit {sha}, Batch, pins OK")
        m = agg4.map_metrics(run["test_metrics"])
        for key, tol, name in ((PRIMARY, agg4.PILOT_R1_TOL_PP, "signal-averaged R@1 (%)"),
                               ("best_val_mrr", agg4.PILOT_VAL_MRR_TOL, "best validation MRR")):
            gate(f"{name} within ±{tol} of Phase 3 B1 seed 42 ({float(p3[key])})", abs(m[key] - float(p3[key])) <= tol,
                 f"{m[key]} (Δ {m[key] - float(p3[key]):+.6g})")
        reported += [(f, f"{m[f]} (Phase 3: {p3[f]})") for f in [*MASTER_FIELDS, "best_epoch"]]
        reported.append(("wall clock", f"{(rec.get('wall_clock_s') or 0) / 60:.1f} min"))
    passed = all(g["pass"] for g in gates)
    lines = [f"# Phase 5 pilot report: {'PASS' if passed else 'FAIL'}", "",
             f"- generated: {rp.utc_now()}", f"- {expected_tag} resolves to `{sha}`",
             "- sub-01 / B1 / seed 42 through run_phase5.py. Wrapper-equivalence check only: never analysed.", "",
             "## Gates", "", "| Gate | Result | Detail |", "|---|---|---|",
             *[f"| {g['gate']} | {'PASS' if g['pass'] else 'FAIL'} | {g['detail']} |" for g in gates],
             "", "## Reported (not gating)", "", "| Item | Value |", "|---|---|", *[f"| {k} | {x} |" for k, x in reported],
             "", f"PILOT: {'PASS' if passed else 'FAIL'}"]
    if passed:
        lines += ["", f"Next: `git tag -a {r5.GO_TAG} {sha} -m 'pilot passed'` and `git push origin {r5.GO_TAG}`."]
    pilot_dir.mkdir(parents=True, exist_ok=True)
    (pilot_dir / "pilot_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rp.write_json(pilot_dir / "pilot_report.json", {"pass": passed, "sha": sha, "expected_tag": expected_tag,
                                                    "generated": rp.utc_now(), "gates": gates, "reported": dict(reported)})
    print("\n".join(lines))
    return 0 if passed else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase5-root", default="results/phase5")
    ap.add_argument("--expected-tag", default=r5.FROZEN_TAG)
    ap.add_argument("--out-dir", help="default <phase5-root>/summary")
    ap.add_argument("--pilot-check", metavar="PILOT_DIR", help="evaluate the pilot gate (writes pilot_report.md/.json)")
    ap.add_argument("--cache-root", default="/tmp/nv/emb", help="with --pilot-check: folder with b32q/, h14final/, h14b11mean/")
    a = ap.parse_args(argv)
    try:
        if a.pilot_check:
            return pilot_check(Path(a.pilot_check), a.expected_tag, Path(a.cache_root))
        root = Path(a.phase5_root)
        return aggregate(root, a.expected_tag, Path(a.out_dir) if a.out_dir else root / "summary")
    except r5.Phase5Error as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
