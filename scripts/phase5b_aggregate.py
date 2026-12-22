#!/usr/bin/env python3
"""
Phase 5B aggregation: validate all 30 runs, then run the analysis pre-specified in docs/PHASE5B_PLAN.md, section 9.

    python scripts/phase5b_aggregate.py --phase5b-root results/phase5b --expected-tag phase5b-frozen
    python scripts/phase5b_aggregate.py --pilot-check results/phase5b/pilot --cache-root /tmp/nv/emb   # section 8 gate

Design: sub-01 ... sub-10 x {V3, V4, V5} at seed 42 from <phase5b-root>/sub-XX/<variant>_s42/. V1 and V2 are the 5A
rows of results/phase5/summary/, read-only and required to equal tag phase5-results.

Confirmatory family (new, separate from 5A; primary endpoint sig_avg_r1 only):
    P1 = V2 - V4   depth at fixed pooling (patch mean): B11-patch - B32-patch
    P2 = V2 - V3   pooling at fixed depth (block 11):   B11-patch - B11-CLS
    P3 = V5 - V1   ln_post + proj (bundled):             B32-CLS - final embedding
Two-sided paired t-test (df = 9), d_z, 95% t-CI, wins, Holm across P1-P3. Robustness on sig_avg_r1: exact sign-flip
permutation test, exact Wilcoxon signed-rank with Pratt zeros (Holm across P1-P3 for each), 20,000-resample BCa
bootstrap 95% CI (seed 1). The test functions are those of scripts/aggregate_phase5.py and scripts/aggregate_phase4.py,
imported, not copied.

Descriptive only (no p-values), for all 12 metrics and best_val_mrr: mean +- SD per configuration (V1-V5), per-subject
values, mean delta / SD / wins for P1-P3, D1 = V4 - V5 (pooling at the final block) and the 2 x 2 interaction
(V2 - V3) - (V4 - V5).

The analysis refuses to run while a section 4.6 hash is TBD, on any validation failure (exit 1) and on an incomplete
matrix (exit 2): then only validation_report.txt is written.

Outputs (<phase5b-root>/summary/): phase5b_master_runs.csv (50 rows), phase5b_repeat_curve.csv,
per_subject_<metric>.csv, summary_by_config.csv, contrasts.csv, robustness.csv, descriptive_deltas.csv,
interaction_per_subject.csv, paired_sig_avg_r1.{png,pdf}, validation_report.txt, summary.md.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics as st
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aggregate_phase4 as agg4  # noqa: E402
import aggregate_phase5 as agg5  # noqa: E402  (statistics: deltas, sign_flip_p, wilcoxon_pratt, bca_ci, reading)
import phase5b_build_cache as pb  # noqa: E402
import run_phase4 as rp  # noqa: E402
import run_phase5b as r5b  # noqa: E402
from src.data.channels import EXPECTED_63_CHANNELS  # noqa: E402

CONFIGS = ["V1", "V2", "V3", "V4", "V5"]
NEW = list(r5b.CONFIG_IDS)                                            # V3, V4, V5: run in this phase
COMPARATORS = ["V1", "V2"]                                            # 5A, read-only
VARIANT = {"V1": "V1_h14_final", "V2": "V2_h14_b11mean", **r5b.CONFIG_IDS}
LABELS = {"V1": "V1: final embedding (B32-CLS + ln_post + proj, 1024-D; 5A)", "V2": "V2: B11-patch (5A)",
          "V3": "V3: B11-CLS", "V4": "V4: B32-patch", "V5": "V5: B32-CLS"}
# (a, b, id, what): delta = a - b
CONTRASTS: List[Tuple[str, str, str, str]] = [
    ("V2", "V4", "P1", "depth at fixed pooling (patch mean): B11-patch - B32-patch"),
    ("V2", "V3", "P2", "pooling at fixed depth (block 11): B11-patch - B11-CLS"),
    ("V5", "V1", "P3", "ln_post + proj, bundled with 1280 -> 1024: B32-CLS - V1"),
]
D1 = ("V4", "V5", "D1", "pooling at the final block (descriptive): B32-patch - B32-CLS")
INTERACTION = "(V2 - V3) - (V4 - V5)"
P3_WORDING = ("P3 compares the frozen projected embedding (V1) with the un-projected final-block class token (V5). "
              "Because the image head re-normalizes its input, P3 mainly reflects ln_post's learned scale and shift plus "
              "the fixed 1280\u21921024 projection, not normalization itself.")
PRIMARY, MASTER_FIELDS = agg4.PRIMARY, agg4.MASTER_FIELDS
METRICS = [PRIMARY, *agg4.SECONDARY]                                  # the 12 metrics of section 9
ALPHA = agg5.ALPHA
N_BOOT, BOOT_SEED = agg5.N_BOOT, agg5.BOOT_SEED
COMPARATOR_TAG = "phase5-results"
P5_MASTER = ROOT / "results/phase5/summary/phase5_master_runs.csv"
P5_CURVE = ROOT / "results/phase5/summary/phase5_repeat_curve.csv"
PILOT_FIELDS = [*MASTER_FIELDS, "best_epoch"]                         # the 9 metrics of the pilot gate (D3)
PILOT_REFERENCE_CKPT_PREFIX = "805cc99e"                              # 5A sub-01 V2 best.pt (reported, not gated)


class Phase5bAggregateError(r5b.Phase5bError):
    pass


# --------------------------------------------------------------------------------------------------------------
# Statistics (section 9): the 5A / Phase 4 functions, on the 5B contrasts
# --------------------------------------------------------------------------------------------------------------
deltas = agg5.deltas


def interaction(value: Dict[str, Dict[str, float]]) -> List[float]:
    """(V2 - V3) - (V4 - V5) per subject, rounded as agg5.deltas."""
    return [round((value[s]["V2"] - value[s]["V3"]) - (value[s]["V4"] - value[s]["V5"]), 10) for s in rp.ALL_SUBJECTS]


def run_contrasts(value: Dict[str, Dict[str, Dict[str, float]]]) -> List[Dict[str, Any]]:
    """P1-P3 on the primary endpoint: paired t-tests, Holm across the three."""
    rows = [{"metric": PRIMARY, "contrast_id": cid, "contrast": f"{a} - {b}", "what": what,
             **agg4.paired_test(deltas(value[PRIMARY], a, b))} for a, b, cid, what in CONTRASTS]
    for r, p in zip(rows, agg4.holm([r["p"] for r in rows])):
        r["p_holm"], r["significant_holm_0.05"] = p, (not math.isnan(p)) and p < ALPHA
    return rows


def run_robustness(value: Dict[str, Dict[str, Dict[str, float]]]) -> List[Dict[str, Any]]:
    """Sign-flip, Wilcoxon-Pratt (Holm across P1-P3 for each) and BCa, on sig_avg_r1 only."""
    rows = []
    for a, b, cid, _ in CONTRASTS:
        d = deltas(value[PRIMARY], a, b)
        w, (lo, hi) = agg5.wilcoxon_pratt(d), agg5.bca_ci(d)
        rows.append({"metric": PRIMARY, "contrast_id": cid, "contrast": f"{a} - {b}", "n": len(d),
                     "mean_delta": st.mean(d), "p_sign_flip": agg5.sign_flip_p(d), "w_plus": w["w_plus"],
                     "w_minus": w["w_minus"], "n_zero": w["n_zero"], "p_wilcoxon_pratt": w["p"],
                     "bca_ci_low": lo, "bca_ci_high": hi, "bca_resamples": N_BOOT, "bca_seed": BOOT_SEED})
    for key in ("p_sign_flip", "p_wilcoxon_pratt"):
        for r, p in zip(rows, agg4.holm([r[key] for r in rows])):
            r[f"{key}_holm"] = p
    return rows


def _describe(d: Sequence[float]) -> Dict[str, Any]:
    return {"n": len(d), "mean_delta": st.mean(d), "sd_delta": st.stdev(d) if len(d) > 1 else float("nan"),
            "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d), "ties": sum(x == 0 for x in d)}


def descriptive(value: Dict[str, Dict[str, Dict[str, float]]]) -> List[Dict[str, Any]]:
    """Mean delta, SD and wins for P1-P3, D1 and the interaction, for every metric. No p-values."""
    rows = []
    for m, by_subject in value.items():
        for a, b, cid, what in [*CONTRASTS, D1]:
            rows.append({"metric": m, "contrast_id": cid, "contrast": f"{a} - {b}", "what": what,
                         **_describe(deltas(by_subject, a, b))})
        rows.append({"metric": m, "contrast_id": "IX", "contrast": INTERACTION,
                     "what": "2 x 2 depth x pooling interaction (descriptive)", **_describe(interaction(by_subject))})
    return rows


# --------------------------------------------------------------------------------------------------------------
# Comparators (V1, V2 from 5A)
# --------------------------------------------------------------------------------------------------------------
def comparator_problems(tag: str = COMPARATOR_TAG) -> List[str]:
    """The two 5A summary files on disk must be the ones committed at phase5-results."""
    bad = []
    for path in (P5_MASTER, P5_CURVE):
        rel = path.relative_to(ROOT).as_posix()
        want = rp._git("rev-parse", "--verify", "--quiet", f"{tag}:{rel}")
        got = rp._git("hash-object", "--no-filters", rel) if path.is_file() else None
        if not want or got != want:
            bad.append(f"{rel}: git blob {got} != {tag} {want}")
    return bad


def load_comparators() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    keep = {(s, c) for s in rp.ALL_SUBJECTS for c in COMPARATORS}
    master = [r for r in agg4.read_csv_rows(P5_MASTER) if (r["subject"], r["config_id"]) in keep]
    curve = [r for r in agg4.read_csv_rows(P5_CURVE) if (r["subject"], r["config_id"]) in keep]
    if {(r["subject"], r["config_id"]) for r in master} != keep or len(master) != len(keep) \
            or len(curve) != len(keep) * len(rp.K_CURVE) or any(int(r["training_seed"]) != r5b.SEED for r in master):
        raise Phase5bAggregateError("the 5A summary does not hold exactly one seed-42 V1 and V2 row per subject")
    for r in master:
        r.update({f: float(r[f]) for f in MASTER_FIELDS}, training_seed=int(r["training_seed"]),
                 best_epoch=int(r["best_epoch"]), source=f"{P5_MASTER.name} ({r['source']})")
    for r in curve:
        r.update(training_seed=int(r["training_seed"]), k_repeats=int(r["k_repeats"]),
                 **{k: float(r[k]) for k in ("recall_at_1", "recall_at_5", "mrr")})
    return master, curve


# --------------------------------------------------------------------------------------------------------------
# Validation of the 10 x 3 matrix
# --------------------------------------------------------------------------------------------------------------
def provenance_problems(prov: Dict[str, Any], sha: Optional[str], config_id: str) -> List[str]:
    p3, h, bad = rp.phase3_hashes(), prov.get("hashes") or {}, []
    if prov.get("git_commit") != sha or prov.get("git_dirty") is not False:
        bad.append(f"provenance commit {prov.get('git_commit')} dirty={prov.get('git_dirty')}")
    bad += [f"{k} sha256 {h.get(k)} != Phase 3" for k in ("eval_retrieval_py", "eval_signal_averaged_py")
            if h.get(k) != p3[k]]
    want = {fn: s for fn, s in r5b.expected_cache_sha256(config_id).items() if fn != "image_sha256.csv"}
    got = {fn: (r or {}).get("sha256") for fn, r in (h.get("visual_feature_cache") or {}).items()}
    if got != want:                                        # run_training hashes the three files the loader reads
        bad.append(f"provenance visual-cache hashes differ from section 4.6: {got}")
    return bad


def params_problems(run_dir: Path, rec: Dict[str, Any]) -> List[str]:
    logged = r5b.logged_params(Path(run_dir) / "run.log")
    bad = [] if logged == [r5b.EXPECTED_PARAMS] else [f"run.log params={logged} (need [{r5b.EXPECTED_PARAMS}])"]
    if rec.get("trainable_params") != r5b.EXPECTED_PARAMS:
        bad.append(f"run_record trainable_params={rec.get('trainable_params')} (need {r5b.EXPECTED_PARAMS})")
    return bad


def run_problems(run: Dict[str, Any], run_dir: Path, man: Optional[Dict[str, Any]], sha: Optional[str], tag: str,
                 config_id: str, subject: str, pilot: bool, pins: Dict[str, Any]) -> List[str]:
    """Everything that must hold for one run, beyond run_phase4.validate_run."""
    rec, prov = run["record"], run["provenance"]
    bad = agg4.record_problems(rec, sha, tag, pins) + provenance_problems(prov, sha, config_id) \
        + r5b.saved_config_problems(run["config"], config_id, subject) + params_problems(run_dir, rec)
    if rec.get("visual_feature_cache_sha256") != r5b.expected_cache_sha256(config_id):
        bad.append("run_record visual-cache hashes differ from section 4.6")
    if rec.get("run_name") != r5b.run_name_of(config_id) or rec.get("config_id") != config_id:
        bad.append(f"run_record run_name={rec.get('run_name')!r} config_id={rec.get('config_id')!r} "
                   f"(need {r5b.run_name_of(config_id)!r}, {config_id!r})")
    spec_path = r5b.SPECS[config_id]["path"]
    if rec.get("config_file") != spec_path or rec.get("config_file_sha256") != rp.sha256_file(ROOT / spec_path):
        bad.append(f"run_record config file {rec.get('config_file')} {rec.get('config_file_sha256')} != {spec_path}")
    if bool(rec.get("pilot")) != pilot:
        bad.append(f"run_record pilot={rec.get('pilot')}")
    if not re.fullmatch(r5b.KAGGLE_ACCOUNT_RE, str(rec.get("kaggle_account"))):
        bad.append(f"run_record kaggle_account={rec.get('kaggle_account')!r} (the notebook's KAGGLE_ACCOUNT)")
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


def validate(root: Path, expected_tag: str) -> Dict[str, Any]:
    pins = r5b.read_pins()
    v: Dict[str, Any] = {"failures": [], "incomplete": [], "flags": [], "checks": [], "runs": {}}
    fail, check = v["failures"].append, v["checks"].append
    sha, go = rp.resolve_tag(expected_tag), rp.resolve_tag(r5b.GO_TAG)
    v.update(expected_tag=expected_tag, sha=sha, go_sha=go)
    if not sha:
        fail(f"tag {expected_tag} does not resolve in this repository (git fetch --tags)")
    if go != sha:
        fail(f"tag {r5b.GO_TAG} resolves to {go}, not to {expected_tag} ({sha})")
    check(f"tags: {expected_tag} = {sha}; {r5b.GO_TAG} = {go}")

    pilot_json = root / "pilot" / "pilot_report.json"
    pilot = rp.read_json(pilot_json) if pilot_json.is_file() else {}
    if pilot.get("pass") is not True or pilot.get("sha") != sha:
        fail(f"{pilot_json}: pass={pilot.get('pass')} at {pilot.get('sha')} (need a passed pilot at {sha})")
    bad = comparator_problems()
    for b in bad:
        fail(f"comparators: {b}")
    if not bad:
        check(f"comparators: V1 and V2 from {P5_MASTER.name} and {P5_CURVE.name}, identical to tag {COMPARATOR_TAG}")

    signatures: Dict[Tuple, List[str]] = {}
    pythons = set()
    for sub in rp.ALL_SUBJECTS:
        man_path = root / sub / "preprocessing_manifest.json"
        man = rp.read_json(man_path) if man_path.is_file() else None
        if man is not None:
            for b in agg5.manifest_problems(man, sha, pins):
                fail(f"{sub} preprocessing: {b}")
            check(f"{sub} preprocessing: {agg4.resume_history(man)}; {agg5.same_as_phase4(man, sub)}")
        other = sorted(d.name for d in (root / sub).glob("*") if d.is_dir() and not d.name.startswith(".")
                       and d.name not in r5b.RUN_NAMES.values())
        if other:
            fail(f"{sub}: run folders {other} are not Phase 5B runs (only {sorted(r5b.RUN_NAMES.values())})")
        for cid, variant in r5b.CONFIG_IDS.items():
            run_dir = root / sub / r5b.run_name_of(cid)
            problems = rp.validate_run(run_dir, sub, variant, r5b.SEED)
            if problems == ["missing"]:
                v["incomplete"].append(f"{sub} {cid}: missing")
                continue
            if problems:
                fail(f"{sub} {cid}: invalid run: {problems}")
                continue
            run = agg4.load_run(run_dir)
            for b in run_problems(run, run_dir, man, sha, r5b.GO_TAG, cid, sub, False, pins):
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
    check(f"runs: {len(rp.ALL_SUBJECTS) * len(NEW)} expected, {len(v['runs'])} present, "
          f"{len(v['incomplete'])} missing")
    return v


def write_validation_report(v: Dict[str, Any], root: Path, path: Path) -> str:
    lines = ["NeuroVision Phase 5B - validation report", f"generated: {rp.utc_now()}",
             f"expected tag: {v['expected_tag']} -> {v['sha']}", f"{r5b.GO_TAG}: {v['go_sha']}",
             f"phase5b root: {root}", f"STATUS: {v['status']}", ""]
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
        name = r5b.run_name_of(cid)
        head = {"subject": sub, "config_id": cid, "run_name": name, "variant": VARIANT[cid], "training_seed": r5b.SEED}
        master.append({**head, "status": "succeeded", **agg4.map_metrics(run["test_metrics"]),
                       "ckpt_sha256": run["record"].get("best_pt_sha256"), "source": f"phase5b/{sub}/{name}"})
        curve += [{**head, **c} for c in agg4.map_curve(run["test_metrics"])]
    key = lambda r: (rp.ALL_SUBJECTS.index(r["subject"]), CONFIGS.index(r["config_id"]), r.get("k_repeats", 0))  # noqa: E731
    master.sort(key=key)
    curve.sort(key=key)
    value: Dict[str, Dict[str, Dict[str, float]]] = {m: {s: {} for s in rp.ALL_SUBJECTS} for m in [*METRICS, "best_val_mrr"]}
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
            xs = [by_subject[s][c] for s in rp.ALL_SUBJECTS]
            rows.append({"metric": m, "config_id": c, "variant": VARIANT[c], "n_subjects": len(xs), "mean": st.mean(xs),
                         "sd": st.stdev(xs), "min": min(xs), "max": max(xs)})
    return rows


def plot_paired(value: Dict[str, Dict[str, float]], tests: List[Dict[str, Any]], out: Path) -> None:
    """Per-subject paired R@1 for P1-P3 (one line per subject, the mean in blue). Numbers: summary.md."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, accent = "#191919", "#666666", "#e4e4e4", "#257de0"
    fig, axes = plt.subplots(1, len(CONTRASTS), figsize=(7.2, 3.3), sharey=True, layout="constrained")
    for ax, (a, b, cid, _) in zip(axes, CONTRASTS):
        for i, s in enumerate(rp.ALL_SUBJECTS):
            ax.plot([0, 1], [value[s][b], value[s][a]], color="#a6a6a6", lw=1.1, marker="o", ms=4, mec="white", mew=0.7,
                    label="one subject" if i == 0 else None, zorder=2)
        ax.plot([0, 1], [st.mean(value[s][c] for s in rp.ALL_SUBJECTS) for c in (b, a)], color=accent, lw=2.4,
                marker="o", ms=8, mec="white", mew=1.4, label="mean (n = 10)", zorder=3)
        r = next(t for t in tests if t["contrast_id"] == cid)
        ax.set_title(f"{cid}: {a} \u2212 {b}\n{r['mean_delta']:+.2f} pp [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]",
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


reading = agg5.reading                                                # hedged; never claims equivalence


def write_summary_md(path: Path, v: Dict[str, Any], summary: List[Dict[str, Any]], tests: List[Dict[str, Any]],
                     robust: List[Dict[str, Any]], desc: List[Dict[str, Any]],
                     value: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    by = {(r["metric"], r["config_id"]): r for r in summary}
    cols = [PRIMARY, "sig_avg_r5", "sig_avg_r10", "sig_avg_mrr", "emb_avg_e2i_r1", "one_repeat_k1_r1", "all_trials_e2i_r1"]
    lines = ["# Phase 5B summary", "",
             f"Tag `{v['expected_tag']}` = `{v['sha']}`. Seed 42, 10 subjects. V1 and V2 are the 5A runs (tag "
             f"`{COMPARATOR_TAG}`); V3, V4 and V5 are from this phase.", "", "## Mean ± sample SD across subjects", "",
             "| Config | R@1 (%) | R@5 (%) | R@10 (%) | MRR | Emb-avg R@1 | k=1 R@1 | All-trials R@1 |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {LABELS[c]} | " + " | ".join(f"{by[(m, c)]['mean']:.{agg4.dp_of(m)}f} ± {by[(m, c)]['sd']:.{agg4.dp_of(m)}f}"
                                               for m in cols) + " |" for c in CONFIGS]
    lines += ["", f"## Confirmatory contrasts on {PRIMARY} (two-sided paired t-tests, Holm across P1–P3)", "",
              "| ID | Contrast | What | Δ mean | 95% CI | t(df) | p | p Holm | d_z | wins | Reading |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['contrast_id']} | {r['contrast']} | {r['what']} | {r['mean_delta']:+.4f} | "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['t']:.2f} ({r['df']}) | {r['p']:.4g} | {r['p_holm']:.4g} | "
              f"{r['d_z']:.2f} | {r['wins']}/{r['n']} | {reading(r)} |" for r in tests]
    lines += ["", f"## Robustness on {PRIMARY}", "",
              "| ID | Contrast | Δ mean | Sign-flip p (Holm) | Wilcoxon-Pratt p (Holm) | zeros | BCa 95% CI |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['contrast_id']} | {r['contrast']} | {r['mean_delta']:+.4f} | {r['p_sign_flip']:.4g} "
              f"({r['p_sign_flip_holm']:.4g}) | {r['p_wilcoxon_pratt']:.4g} ({r['p_wilcoxon_pratt_holm']:.4g}) | "
              f"{r['n_zero']} | [{r['bca_ci_low']:+.4f}, {r['bca_ci_high']:+.4f}] |" for r in robust]
    lines += ["", "## Descriptive deltas (no tests)", "", "| Metric | ID | Contrast | Δ mean ± SD | wins/losses/ties |",
              "|---|---|---|---|---|"]
    lines += [f"| {r['metric']} | {r['contrast_id']} | {r['contrast']} | {r['mean_delta']:+.4f} ± {r['sd_delta']:.4f} | "
              f"{r['wins']}/{r['losses']}/{r['ties']} |" for r in desc]
    lines += ["", f"## Per-subject {PRIMARY} (%)", "",
              "| Subject | " + " | ".join(CONFIGS) + " | P1 | P2 | P3 | D1 | interaction |", "|---|" + "---|" * (len(CONFIGS) + 5)]
    ds = [deltas(value[PRIMARY], a, b) for a, b, _, _ in [*CONTRASTS, D1]] + [interaction(value[PRIMARY])]
    lines += [f"| {s} | " + " | ".join(f"{value[PRIMARY][s][c]:.2f}" for c in CONFIGS) + " | "
              + " | ".join(f"{d[i]:+.2f}" for d in ds) + " |" for i, s in enumerate(rp.ALL_SUBJECTS)]
    lines += ["", P3_WORDING, "",
              "Phase 5B is a new Holm family; it does not re-open or re-correct the 5A family. \"No evidence of a "
              "difference\" is not evidence of equivalence (no TOST was pre-specified)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate(root: Path, expected_tag: str, out: Path) -> int:
    r5b.require_frozen_hashes()
    v = validate(root, expected_tag)
    print(write_validation_report(v, root, out / "validation_report.txt"))
    if v["status"] != "PASS":
        print(f"Validation {v['status']}: no analysis output written.")
        return 1 if v["status"] == "FAIL" else 2
    master, curve, value = build_tables(v["runs"])
    head = ["subject", "config_id", "run_name", "variant", "training_seed"]
    agg4.write_csv(out / "phase5b_master_runs.csv", master,
                   [*head, "status", *MASTER_FIELDS, "best_epoch", "ckpt_sha256", "source"])
    agg4.write_csv(out / "phase5b_repeat_curve.csv", curve, [*head, "k_repeats", "recall_at_1", "recall_at_5", "mrr"])
    for m, by_subject in value.items():
        agg4.write_csv(out / f"per_subject_{m}.csv", [{"subject": s, **{c: by_subject[s][c] for c in CONFIGS}}
                                                      for s in rp.ALL_SUBJECTS])
    summary, tests, robust, desc = summarise(value), run_contrasts(value), run_robustness(value), descriptive(value)
    agg4.write_csv(out / "summary_by_config.csv", summary)
    agg4.write_csv(out / "contrasts.csv", tests)
    agg4.write_csv(out / "robustness.csv", robust)
    agg4.write_csv(out / "descriptive_deltas.csv", desc)
    agg4.write_csv(out / "interaction_per_subject.csv",
                   [{"subject": s, **{m: interaction(value[m])[i] for m in value}} for i, s in enumerate(rp.ALL_SUBJECTS)])
    write_summary_md(out / "summary.md", v, summary, tests, robust, desc, value)
    plot_paired(value[PRIMARY], tests, out)
    print(f"PASS: outputs in {out}")
    return 0


# --------------------------------------------------------------------------------------------------------------
# Pilot gate (section 8, D3): cache gate + sub-01 / V2 / seed 42 through run_phase5b.py == 5A sub-01 V2, delta 0
# --------------------------------------------------------------------------------------------------------------
def cache_gate_problems(cache_root: Path) -> List[str]:
    """Section 8.1: all four files of each new cache equal section 4.6 and its cache_info.json records passed gates
    G1-G3, the pooling check and the activation statistics; the pilot's h14b11mean equals 5A section 4.6. No b32q:
    the build read every cache back against b32q before its hashes were recorded, and the hashes pin those bytes."""
    bad = [p for cid in (*NEW, r5b.PILOT_CONFIG) for p in r5b.check_cache(cache_root / r5b.CACHE_OF[cid], cid)[1]]
    return bad or [p for name in pb.CACHES
                   for p in pb.info_problems(rp.read_json(cache_root / name / "cache_info.json"), name)]


def pilot_reference() -> Dict[str, Any]:
    """The 5A sub-01 V2 row of phase5_master_runs.csv."""
    rows = [r for r in agg4.read_csv_rows(P5_MASTER) if (r["subject"], r["config_id"]) == (r5b.PILOT_SUBJECT, "V2")]
    if len(rows) != 1:
        raise Phase5bAggregateError(f"{P5_MASTER.name}: {len(rows)} sub-01 V2 rows (need 1)")
    return rows[0]


def pilot_deltas(got: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, float]:
    """Run value - 5A value for the 9 pilot metrics, at the precision stored in phase5_master_runs.csv."""
    return {f: (int(got[f]) - int(ref[f])) if f == "best_epoch" else float(got[f]) - float(ref[f]) for f in PILOT_FIELDS}


def pilot_check(pilot_dir: Path, expected_tag: str, cache_root: Path) -> int:
    r5b.require_frozen_hashes()
    pins, gates, reported = r5b.read_pins(), [], []
    sha, sub, cid = rp.resolve_tag(expected_tag), r5b.PILOT_SUBJECT, r5b.PILOT_CONFIG
    variant, run_name = r5b.VARIANTS[cid], r5b.run_name_of(cid)
    run_dir, man_path = pilot_dir / sub / run_name, pilot_dir / sub / "preprocessing_manifest.json"

    def gate(name: str, ok: bool, detail: str) -> None:
        gates.append({"gate": name, "pass": bool(ok), "detail": detail})

    bad = cache_gate_problems(cache_root)
    gate("cache gate: section 4.6 hashes (all four files), recorded gates G1-G3, pooling check and N; "
         "h14b11mean = 5A", not bad, "; ".join(bad) or "h14b11cls, h14b32mean, h14b32cls and h14b11mean OK")
    bad = comparator_problems()
    gate(f"5A reference file identical to tag {COMPARATOR_TAG}", not bad, "; ".join(bad) or P5_MASTER.name)
    problems = rp.validate_run(run_dir, sub, variant, r5b.SEED)
    gate("run complete and valid", not problems, "; ".join(problems) or str(run_dir))
    run = None if problems else agg4.load_run(run_dir)
    man = rp.read_json(man_path) if man_path.is_file() else None
    bad = agg5.manifest_problems(man, sha, pins) if man else [f"{man_path} missing"]
    gate("preprocessing manifest (structure, commit, versions, 83 Phase 4 validation concepts)", not bad,
         "; ".join(bad) or f"val-concept sha256 {man['val_concepts_sha256']}")
    if man:
        counts = {k: man["counts"].get(k) for k in agg4.PILOT_TRIALS}
        gate("trial counts 63,480 / 3,360 / 16,224", counts == agg4.PILOT_TRIALS, str(counts))
        reported.append(("processed data", agg5.same_as_phase4(man, sub)))
        reported.append(("preprocessing resume history", agg4.resume_history(man)))
    if run:
        rec = run["record"]
        bad = run_problems(run, run_dir, man, sha, expected_tag, cid, sub, True, pins)
        gate("code, run type, environment, config = B1 on h14b11mean, cache and eval-script hashes, "
             f"params = {r5b.EXPECTED_PARAMS:,}", not bad, "; ".join(bad) or f"commit {sha}, Batch, pins OK")
        ref, got = pilot_reference(), agg4.map_metrics(run["test_metrics"])
        d = pilot_deltas(got, ref)
        nonzero = {f: x for f, x in d.items() if x != 0}
        gate("D3: all 9 metrics equal 5A sub-01 V2 exactly (delta = 0)", not nonzero,
             "; ".join(f"{f} {got[f]} vs {ref[f]} (Δ {x:+.6g})" for f, x in nonzero.items()) or "Δ = 0 on all 9")
        reported += [(f, f"{got[f]} (5A: {ref[f]}; Δ {d[f]:+.6g})") for f in PILOT_FIELDS]
        ck = rec.get("best_pt_sha256") or ""
        reported.append(("best.pt SHA-256 (reported, not gated)", f"{ck} (5A: {ref['ckpt_sha256']}; "
                         f"{'identical' if ck == ref['ckpt_sha256'] else 'different'})"))
        reported.append(("wall clock", f"{(rec.get('wall_clock_s') or 0) / 60:.1f} min"))
    passed = all(g["pass"] for g in gates)
    lines = [f"# Phase 5B pilot report: {'PASS' if passed else 'FAIL'}", "",
             f"- generated: {rp.utc_now()}", f"- {expected_tag} resolves to `{sha}`",
             "- sub-01 / V2 / seed 42 through run_phase5b.py on the frozen 5A h14b11mean cache. Wrapper-equivalence "
             "check only: never analysed.", "", "## Gates", "", "| Gate | Result | Detail |", "|---|---|---|",
             *[f"| {g['gate']} | {'PASS' if g['pass'] else 'FAIL'} | {g['detail']} |" for g in gates],
             "", "## Reported (not gating)", "", "| Item | Value |", "|---|---|", *[f"| {k} | {x} |" for k, x in reported],
             "", f"PILOT: {'PASS' if passed else 'FAIL'}"]
    if passed:
        lines += ["", f"Next: `git tag -a {r5b.GO_TAG} {sha} -m 'pilot passed'` and `git push origin {r5b.GO_TAG}`."]
    else:
        lines += ["", f"Do not tag {r5b.GO_TAG}. Diagnose, fix, and re-freeze under a new tag (D3)."]
    pilot_dir.mkdir(parents=True, exist_ok=True)
    (pilot_dir / "pilot_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rp.write_json(pilot_dir / "pilot_report.json", {"pass": passed, "sha": sha, "expected_tag": expected_tag,
                                                    "generated": rp.utc_now(), "gates": gates, "reported": dict(reported)})
    print("\n".join(lines))
    return 0 if passed else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase5b-root", default="results/phase5b")
    ap.add_argument("--expected-tag", default=r5b.FROZEN_TAG)
    ap.add_argument("--out-dir", help="default <phase5b-root>/summary")
    ap.add_argument("--pilot-check", metavar="PILOT_DIR", help="evaluate the pilot gate (writes pilot_report.md/.json)")
    ap.add_argument("--cache-root", default="/tmp/nv/emb",
                    help="with --pilot-check: folder with h14b11mean/, h14b11cls/, h14b32mean/, h14b32cls/")
    a = ap.parse_args(argv)
    try:
        if a.pilot_check:
            return pilot_check(Path(a.pilot_check), a.expected_tag, Path(a.cache_root))
        root = Path(a.phase5b_root)
        return aggregate(root, a.expected_tag, Path(a.out_dir) if a.out_dir else root / "summary")
    except r5b.Phase5bError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
