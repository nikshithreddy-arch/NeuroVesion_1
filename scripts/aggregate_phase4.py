#!/usr/bin/env python3
"""
Phase 4 aggregation: validate all runs, then summarise and test (pre-specified in docs/PHASE4_PLAN.md).

    python scripts/aggregate_phase4.py --phase4-root results/phase4 --expected-tag phase4-frozen
    python scripts/aggregate_phase4.py --pilot-check results/phase4/pilot [--local-raw-hashes sub01_local_raw_sha256.csv]
                                       [--phase3-config ../1.local_archive/C0_s42_ckpt_backup.zip]
    python scripts/aggregate_phase4.py --self-test-phase3 ../1.local_archive    # mapping vs master_runs.csv

Design: subjects sub-01 ... sub-10 x configs C0, A1, A3, B1, B2, C2, D2, D3, training seed 42. Sub-01 is read from
the Phase 3 seed-42 rows of results/phase3_final/master_runs.csv and phase3_repeat_curve.csv (never re-run for
analysis); sub-02 ... sub-10 come from <phase4-root>/sub-XX/<variant>_s42/.

Validation (the analysis refuses to run on any failure; validation_report.txt says why):
  all 72 new runs valid (run_record ok, seed 42); one commit = the expected tag, clean tree, checked out as phase4-go;
  visual-cache and evaluation-script SHA-256 equal Phase 3; Tesla T4 and every pinned version identical across
  runs (a Python patch-version difference is flagged, not failed); configs differ from the Phase 3 rebuild only in
  allow-listed keys; every subject's validation-concept hash equals the pilot's (sub-01); Kaggle run type Batch.
Missing runs only (no failures): descriptive output marked INCOMPLETE, no inferential tests (exit code 2).

Outputs (<phase4-root>/summary/): phase4_master_runs.csv (80 rows), phase4_repeat_curve.csv,
per_subject_<metric>.csv, summary_by_config.csv, paired_tests.csv, validation_report.txt, summary.md, and LaTeX
fragments in latex/ using the paper's \\ms{mean}{sd} / \\best{mean}{sd} macros (not wired into the paper).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics as st
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import yaml  # noqa: E402

import run_phase4 as rp  # noqa: E402

CONFIGS = list(rp.CONFIG_IDS)                     # C0 first
ABLATIONS = [c for c in CONFIGS if c != "C0"]
LABELS = {"C0": "C0: Conformer (Anchor)", "A1": "A1: EEGNet", "A3": "A3: GNN-Conformer", "B1": "B1: CLIP-Only",
          "B2": "B2: DINOv2-Only", "C2": "C2: MLP Image Head", "D2": "D2: Fixed MVNN (0.05)", "D3": "D3: No MVNN"}
MASTER_FIELDS = ["sig_avg_r1", "sig_avg_r5", "sig_avg_r10", "sig_avg_mrr", "emb_avg_e2i_r1", "one_repeat_k1_r1",
                 "all_trials_e2i_r1", "best_val_mrr"]
PRIMARY = "sig_avg_r1"
CURVE_KS = [k for k in rp.K_CURVE if k != 1]       # k=1 R@1 is one_repeat_k1_r1
SECONDARY = ["sig_avg_r5", "sig_avg_r10", "sig_avg_mrr", "emb_avg_e2i_r1", "one_repeat_k1_r1", "all_trials_e2i_r1"] \
    + [f"curve_r1_k{k}" for k in CURVE_KS]
DESCRIPTIVE = [PRIMARY] + SECONDARY + ["best_val_mrr"]
ALPHA = 0.05
# Pilot gate (docs/PHASE4_PLAN.md). Trial counts: Table I / docs/audit/PHASE3_COMPLETION_REPORT.md.
PILOT_TRIALS = {"train_trials": 63480, "val_trials": 3360, "test_trials": 16224}
PILOT_VAL_CONCEPTS = 83
PILOT_R1_TOL_PP = 2.0
PILOT_VAL_MRR_TOL = 0.01


# --------------------------------------------------------------------------------------------------------------
# Metric mapping (the formula of finalize_phase3_archive.py, used for Phase 3 and Phase 4 alike)
# --------------------------------------------------------------------------------------------------------------
def map_metrics(tm: Dict[str, Any]) -> Dict[str, Any]:
    sa, k1, m = tm["signal_averaged"]["all_repeats"], tm["signal_averaged"]["curve"]["1"], tm["metrics"]
    return {
        "sig_avg_r1": round(sa["recall@1"] * 100, 4),
        "sig_avg_r5": round(sa["recall@5"] * 100, 4),
        "sig_avg_r10": round(sa["recall@10"] * 100, 4),
        "sig_avg_mrr": round(sa["mrr"], 6),
        "emb_avg_e2i_r1": round(m["e2i_recall@1"] * 100, 4),
        "one_repeat_k1_r1": round(k1["recall@1"] * 100, 4),
        "all_trials_e2i_r1": round(m["trial_e2i_recall@1"] * 100, 4),
        "best_val_mrr": round(tm["best_val_score"], 6),
        "best_epoch": tm["best_epoch"],
    }


def map_curve(tm: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"k_repeats": int(k), "recall_at_1": round(v["recall@1"] * 100, 4),
             "recall_at_5": round(v["recall@5"] * 100, 4), "mrr": round(v["mrr"], 6)}
            for k, v in sorted(tm["signal_averaged"]["curve"].items(), key=lambda x: int(x[0]))]


# --------------------------------------------------------------------------------------------------------------
# Statistics (pre-specified): two-sided paired t-test, 95% t-CI, d_z, wins; Holm within each metric
# --------------------------------------------------------------------------------------------------------------
def paired_test(delta: Sequence[float]) -> Dict[str, Any]:
    from scipy import stats

    d = [float(x) for x in delta]
    n = len(d)
    mean = st.mean(d) if n else float("nan")
    sd = st.stdev(d) if n > 1 else float("nan")
    out = {"n": n, "mean_delta": mean, "sd_delta": sd, "t": float("nan"), "df": n - 1, "p": float("nan"),
           "ci_low": float("nan"), "ci_high": float("nan"), "d_z": float("nan"),
           "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d), "ties": sum(x == 0 for x in d)}
    if n > 1 and sd > 0:
        se = sd / math.sqrt(n)
        t = mean / se
        q = float(stats.t.ppf(0.975, n - 1))
        out.update(t=t, p=float(2 * stats.t.sf(abs(t), n - 1)), ci_low=mean - q * se, ci_high=mean + q * se,
                   d_z=mean / sd)
    return out


def holm(pvals: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (NaN stays NaN and is not counted in the family size)."""
    idx = [i for i, p in enumerate(pvals) if not math.isnan(p)]
    m = len(idx)
    adj = [float("nan")] * len(pvals)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda j: pvals[j])):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


# --------------------------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------------------------
def dp_of(metric: str) -> int:
    return 3 if metric.endswith("mrr") else 2


def ms(mean: float, sd: float, dp: int, best: bool = False) -> str:
    if mean is None or math.isnan(mean):
        return "--"
    sd_s = "--" if sd is None or math.isnan(sd) else f"{sd:.{dp}f}"
    return ("\\best" if best else "\\ms") + f"{{{mean:.{dp}f}}}{{{sd_s}}}"


def fmt_p(p: float) -> str:
    if math.isnan(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def latex_table(rows: List[str], colspec: str, header: str, caption: str, label: str) -> str:
    return ("% Generated by scripts/aggregate_phase4.py - do not edit by hand. Needs \\ms / \\best from Section VI.\n"
            "\\begin{table*}[t]\n\\centering\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\footnotesize\n\\renewcommand{{\\arraystretch}}{{1.15}}\n"
            f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# --------------------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------------------
def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def phase3_sub01(master_csv: Path, curve_csv: Path) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Sub-01 = the Phase 3 seed-42 rows (read-only)."""
    runs = {r["variant"]: r for r in read_csv_rows(master_csv)
            if r["status"] == "succeeded" and int(r["training_seed"]) == rp.SEED}
    missing = [v for v in rp.CONFIG_IDS.values() if v not in runs]
    if missing:
        raise SystemExit(f"{master_csv}: no succeeded seed-42 rows for {missing}")
    master = {}
    for cid, variant in rp.CONFIG_IDS.items():
        r = runs[variant]
        row = {"subject": rp.PILOT_SUBJECT, "config_id": cid, "run_name": r["run_name"], "variant": variant,
               "training_seed": int(r["training_seed"]), "status": r["status"]}
        row.update({f: float(r[f]) for f in MASTER_FIELDS})
        row.update(best_epoch=int(r["best_epoch"]), ckpt_sha256=r["ckpt_sha256"], source=master_csv.name)
        master[cid] = row
    curve = [dict(subject=rp.PILOT_SUBJECT, config_id=rp.VARIANT_TO_ID[r["variant"]], run_name=r["run_name"],
                  variant=r["variant"], training_seed=int(r["training_seed"]), k_repeats=int(r["k_repeats"]),
                  recall_at_1=float(r["recall_at_1"]), recall_at_5=float(r["recall_at_5"]), mrr=float(r["mrr"]))
             for r in read_csv_rows(curve_csv) if int(r["training_seed"]) == rp.SEED]
    return master, curve


def load_run(run_dir: Path) -> Dict[str, Any]:
    return {"record": rp.read_json(run_dir / "run_record.json"),
            "test_metrics": rp.read_json(run_dir / "test_metrics.json"),
            "provenance": rp.read_json(run_dir / "provenance.json"),
            "config": yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))}


# --------------------------------------------------------------------------------------------------------------
# Checks shared by validation and the pilot gate
# --------------------------------------------------------------------------------------------------------------
def env_problems(env: Dict[str, Any], pins: Dict[str, Any]) -> List[str]:
    """check_environment on a recorded environment (run_record.json)."""
    try:
        return rp.check_environment(env, pins)
    except KeyError as e:
        return [f"environment record incomplete ({e})"]


def provenance_problems(prov: Dict[str, Any], sha: Optional[str]) -> List[str]:
    p3, bad = rp.phase3_hashes(), []
    if prov.get("git_commit") != sha or prov.get("git_dirty") is not False:
        bad.append(f"provenance commit {prov.get('git_commit')} dirty={prov.get('git_dirty')}")
    h = prov.get("hashes") or {}
    for key in ("eval_retrieval_py", "eval_signal_averaged_py"):
        if h.get(key) != p3[key]:
            bad.append(f"{key} sha256 {h.get(key)} != Phase 3")
    cache = {fn: (rec or {}).get("sha256") for fn, rec in (h.get("visual_feature_cache") or {}).items()}
    for fn, want in rp.phase3_cache_sha256().items():
        if cache.get(fn) != want:
            bad.append(f"visual cache {fn} sha256 {cache.get(fn)} != Phase 3")
    return bad


def config_problems(saved: Dict[str, Any], variant: str, subject: str) -> List[str]:
    from src.data.channels import EXPECTED_63_CHANNELS

    ref = rp.phase3_config(variant, rp.SEED)
    diff = rp.config_diff(saved, ref)
    bad = [f"config key {k} differs from the Phase 3 rebuild" for k in diff
           if k not in rp.PATH_KEYS and k not in rp.RUNTIME_KEYS]
    ds = saved.get("dataset") or {}
    if ds.get("subject") != subject or ds.get("subjects") != [subject]:
        bad.append(f"config dataset.subject(s) = {ds.get('subject')}/{ds.get('subjects')}")
    if (saved.get("eeg_model") or {}).get("ch_names") != list(EXPECTED_63_CHANNELS):
        bad.append("config eeg_model.ch_names differ from the 63 expected channels")
    return bad


def record_problems(rec: Dict[str, Any], sha: Optional[str], tag: str, pins: Dict[str, Any]) -> List[str]:
    bad = []
    if rec.get("git_commit") != sha or rec.get("git_dirty") is not False:
        bad.append(f"run commit {rec.get('git_commit')} dirty={rec.get('git_dirty')} (need {sha}, clean)")
    if rec.get("git_tag") != tag:
        bad.append(f"run checked out as tag {rec.get('git_tag')!r} (need {tag!r})")
    if rec.get("kaggle_run_type") != "Batch":
        bad.append(f"Kaggle run type {rec.get('kaggle_run_type')!r} (need 'Batch')")
    if rec.get("synthetic"):
        bad.append("synthetic run")
    bad += env_problems(rec.get("environment") or {}, pins)
    return bad


def env_signature(env: Dict[str, Any]) -> Tuple:
    return (env.get("torch"), env.get("cuda"), env.get("gpu"), tuple(sorted((env.get("packages") or {}).items())))


# --------------------------------------------------------------------------------------------------------------
# Validation of the 10 x 8 matrix
# --------------------------------------------------------------------------------------------------------------
def validate(root: Path, expected_tag: str, master_csv: Path, curve_csv: Path) -> Dict[str, Any]:
    pins = rp.read_pins()
    v: Dict[str, Any] = {"failures": [], "incomplete": [], "flags": [], "checks": [], "runs": {}, "manifests": {}}
    fail, check = v["failures"].append, v["checks"].append
    sha = rp.resolve_tag(expected_tag)
    go = rp.resolve_tag("phase4-go")
    v.update(expected_tag=expected_tag, sha=sha, go_sha=go)
    if not sha:
        fail(f"tag {expected_tag} does not resolve in this repository (git fetch --tags)")
    if go != sha:
        fail(f"tag phase4-go resolves to {go}, not to {expected_tag} ({sha})")
    check(f"tags: {expected_tag} = {sha}; phase4-go = {go}")

    # Pilot (sub-01) reference: preprocessing manifest and a passed pilot gate.
    pilot_man_path = root / "pilot" / rp.PILOT_SUBJECT / "preprocessing_manifest.json"
    ref_val = None
    if pilot_man_path.is_file():
        ref_val = rp.read_json(pilot_man_path).get("val_concepts_sha256")
    else:
        fail(f"{pilot_man_path} missing (the pilot's sub-01 validation concepts are the reference)")
    pilot_json = root / "pilot" / "pilot_report.json"
    if not pilot_json.is_file() or not rp.read_json(pilot_json).get("pass"):
        fail(f"{pilot_json} missing or not passed")
    elif rp.read_json(pilot_json).get("sha") != sha:
        fail(f"pilot ran at {rp.read_json(pilot_json).get('sha')}, not at {expected_tag} ({sha})")
    check(f"pilot reference val-concept sha256 = {ref_val}")

    try:
        phase3_sub01(master_csv, curve_csv)
        check(f"sub-01: Phase 3 seed-42 rows present in {master_csv.name} and {curve_csv.name}")
    except SystemExit as e:
        fail(str(e))

    py_versions, signatures = {}, {}
    for sub in rp.NEW_SUBJECTS:
        man_path = root / sub / "preprocessing_manifest.json"
        man = None
        if man_path.is_file():
            man = rp.read_json(man_path)
            v["manifests"][sub] = man
            bad = []
            if man.get("status") != "ok":
                bad.append(f"status {man.get('status')}")
            bad += [f"structure {k}: {c['observed']} != {c['expected']}"
                    for k, c in (man.get("structure_checks") or {}).items() if not c["ok"]]
            if ref_val and man.get("val_concepts_sha256") != ref_val:
                bad.append("validation-concept sha256 differs from the pilot's (sub-01)")
            if (man.get("git") or {}).get("commit") != sha:
                bad.append(f"built at commit {(man.get('git') or {}).get('commit')}")
            if any(not r.get("identical") for r in man.get("rebuilds", [])):
                bad.append("a resume rebuild was not byte-identical")
            envm = man.get("environment") or {}
            bad += [f"preprocessing {p} {envm.get(p)} != pin {pins['assert'][p]}"
                    for p in ("mne", "scipy", "numpy", "pandas", "PyYAML") if envm.get(p) != pins["assert"][p]]
            for b in bad:
                fail(f"{sub} preprocessing: {b}")
            check(f"{sub} preprocessing: {resume_history(man)}")
        for cid, variant in rp.CONFIG_IDS.items():
            run_dir = root / sub / rp.run_name_for(variant, rp.SEED)
            problems = rp.validate_run(run_dir, sub, variant, rp.SEED)
            if problems == ["missing"]:
                v["incomplete"].append(f"{sub} {cid}: missing")
                continue
            if problems:
                fail(f"{sub} {cid}: invalid run: {problems}")
                continue
            run = load_run(run_dir)
            rec, prov, tm = run["record"], run["provenance"], run["test_metrics"]
            bad = record_problems(rec, sha, "phase4-go", pins) + provenance_problems(prov, sha) \
                + config_problems(run["config"], variant, sub)
            if rec.get("pilot"):
                bad.append("pilot run in a subject folder")
            if man is None:
                bad.append("no preprocessing_manifest.json for this subject")
            else:
                want = {r["name"]: r["sha256"] for r in man.get("processed_files", []) if r["name"].endswith("_meta.csv")}
                got = {k: (r or {}).get("sha256") for k, r in ((prov.get("hashes") or {}).get("dataset_manifests") or {}).items()}
                if got != want:
                    bad.append("provenance dataset-manifest hashes differ from the subject's preprocessing manifest")
            missing_k = [k for k in rp.K_CURVE if str(k) not in tm["signal_averaged"]["curve"]]
            if missing_k:
                bad.append(f"repeat curve lacks k={missing_k}")
            for b in bad:
                fail(f"{sub} {cid}: {b}")
            env = rec.get("environment") or {}
            py_versions[f"{sub} {cid}"] = env.get("python")
            signatures.setdefault(env_signature(env), []).append(f"{sub} {cid}")
            v["runs"][(sub, cid)] = run
    if len(signatures) > 1:
        fail(f"environment (torch/CUDA/GPU/packages) differs across runs: {list(signatures.values())}")
    if len(set(py_versions.values())) > 1:
        v["flags"].append(f"Python patch versions differ across runs (logged, not failing): "
                          f"{sorted(set(py_versions.values()))}")
    v["status"] = "FAIL" if v["failures"] else ("INCOMPLETE" if v["incomplete"] else "PASS")
    check(f"runs: {len(rp.NEW_SUBJECTS) * len(CONFIGS)} expected, {len(v['runs'])} valid, "
          f"{len(v['incomplete'])} missing")
    return v


def resume_history(man: Dict[str, Any]) -> str:
    """Informational: how a subject's processed data were reused across Kaggle sessions. Runs cannot use
    unverified data (run_phase4.check_processed), and non-identical rebuilds are failures (checked separately)."""
    rs, rb = man.get("restores", []), man.get("rebuilds", [])
    return (f"built once; {sum(r.get('verified') is True for r in rs)}/{len(rs)} restores of the persisted files "
            f"verified, {sum(r.get('identical') is True for r in rb)}/{len(rb)} rebuilds byte-identical")


def write_validation_report(v: Dict[str, Any], root: Path, path: Path) -> None:
    lines = ["NeuroVision Phase 4 - validation report", f"generated: {rp.utc_now()}",
             f"expected tag: {v['expected_tag']} -> {v['sha']}", f"phase4-go: {v['go_sha']}",
             f"phase4 root: {root}", f"STATUS: {v['status']}", ""]
    for title, key in (("FAILURES", "failures"), ("INCOMPLETE", "incomplete"), ("FLAGS (not failing)", "flags"),
                       ("CHECKS", "checks")):
        lines.append(f"{title} ({len(v[key])}):")
        lines += [f"  - {x}" for x in v[key]] or ["  (none)"]
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------------------------------
def build_tables(v: Dict[str, Any], master_csv: Path, curve_csv: Path):
    p3_master, p3_curve = phase3_sub01(master_csv, curve_csv)
    master, curve = list(p3_master.values()), list(p3_curve)
    for (sub, cid), run in sorted(v["runs"].items()):
        variant = rp.CONFIG_IDS[cid]
        row = {"subject": sub, "config_id": cid, "run_name": rp.run_name_for(variant, rp.SEED), "variant": variant,
               "training_seed": rp.SEED, "status": "succeeded"}
        row.update(map_metrics(run["test_metrics"]))
        row.update(ckpt_sha256=run["record"].get("best_pt_sha256"), source=f"{sub}/{row['run_name']}")
        master.append(row)
        curve += [dict(subject=sub, config_id=cid, run_name=row["run_name"], variant=variant,
                       training_seed=rp.SEED, **c) for c in map_curve(run["test_metrics"])]
    order = {s: i for i, s in enumerate(rp.ALL_SUBJECTS)}
    master.sort(key=lambda r: (order[r["subject"]], CONFIGS.index(r["config_id"])))
    curve.sort(key=lambda r: (order[r["subject"]], CONFIGS.index(r["config_id"]), r["k_repeats"]))
    # value[metric][subject][config]
    value: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in DESCRIPTIVE}
    for r in master:
        for m in [PRIMARY, *SECONDARY, "best_val_mrr"]:
            if not m.startswith("curve_"):
                value[m].setdefault(r["subject"], {})[r["config_id"]] = float(r[m])
    for r in curve:
        if r["k_repeats"] in CURVE_KS:
            value[f"curve_r1_k{r['k_repeats']}"].setdefault(r["subject"], {})[r["config_id"]] = float(r["recall_at_1"])
    return master, curve, value


def summarise(value: Dict[str, Dict[str, Dict[str, float]]]) -> List[Dict[str, Any]]:
    rows = []
    for m in DESCRIPTIVE:
        for c in CONFIGS:
            xs = [value[m][s][c] for s in rp.ALL_SUBJECTS if c in value[m].get(s, {})]
            rows.append({"metric": m, "config_id": c, "variant": rp.CONFIG_IDS[c], "n_subjects": len(xs),
                         "mean": st.mean(xs) if xs else float("nan"),
                         "sd": st.stdev(xs) if len(xs) > 1 else float("nan"),
                         "min": min(xs) if xs else float("nan"), "max": max(xs) if xs else float("nan")})
    return rows


def run_tests(value: Dict[str, Dict[str, Dict[str, float]]]) -> List[Dict[str, Any]]:
    rows = []
    for m in [PRIMARY, *SECONDARY]:
        block = []
        for c in ABLATIONS:
            subs = [s for s in rp.ALL_SUBJECTS if {"C0", c} <= set(value[m].get(s, {}))]
            delta = [value[m][s][c] - value[m][s]["C0"] for s in subs]
            block.append({"family": "primary" if m == PRIMARY else "secondary", "metric": m,
                          "comparison": f"{c} - C0", "config_id": c, **paired_test(delta)})
        for r, p in zip(block, holm([r["p"] for r in block])):
            r["p_holm"] = p
            r["significant_holm_0.05"] = (not math.isnan(p)) and p < ALPHA
        rows += block
    return rows


def write_latex(out: Path, summary: List[Dict[str, Any]], tests: List[Dict[str, Any]],
                value: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    by = {(r["metric"], r["config_id"]): r for r in summary}

    def table(metrics, heads, caption, label):
        best = {m: max(CONFIGS, key=lambda c: by[(m, c)]["mean"]) for m in metrics}
        rows = []
        for c in CONFIGS:
            cells = [ms(by[(m, c)]["mean"], by[(m, c)]["sd"], dp_of(m), best[m] == c) for m in metrics]
            rows.append(f"{LABELS[c]} & " + " & ".join(cells) + " \\\\" + ("\n\\midrule" if c == "C0" else ""))
        return latex_table(rows, "@{}l" + "c" * len(metrics) + "@{}",
                           "\\textbf{Configuration} & " + " & ".join(f"\\textbf{{{h}}}" for h in heads),
                           caption, label)

    n = len(rp.ALL_SUBJECTS)
    (out / "table_phase4_primary.tex").write_text(table(
        [PRIMARY, "sig_avg_r5", "sig_avg_r10", "sig_avg_mrr"], ["R@1 (\\%)", "R@5 (\\%)", "R@10 (\\%)", "MRR"],
        f"Phase~4 Primary Results: All-Repeats Signal-Averaged Retrieval (Mean $\\pm$ Sample SD across $n={n}$ "
        "Subjects, Seed 42). Best Mean per Column in Bold.", "tab:phase4_primary"), encoding="utf-8")
    (out / "table_phase4_secondary.tex").write_text(table(
        ["emb_avg_e2i_r1", "one_repeat_k1_r1", "all_trials_e2i_r1"], ["Emb-Avg E2I", "1-Repeat ($k=1$)", "All-Trials"],
        f"Phase~4 Secondary Protocols, Recall@1 (\\%) (Mean $\\pm$ Sample SD across $n={n}$ Subjects).",
        "tab:phase4_secondary"), encoding="utf-8")
    rows = []
    for r in (t for t in tests if t["metric"] == PRIMARY):
        rows.append(f"{LABELS[r['config_id']]} & {r['mean_delta']:+.2f} & [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
                    f"& {r['t']:.2f} & {fmt_p(r['p'])} & {fmt_p(r['p_holm'])} & {r['d_z']:.2f} "
                    f"& {r['wins']}/{r['n']} \\\\")
    (out / "table_phase4_paired_tests.tex").write_text(latex_table(
        rows, "@{}lccccccc@{}",
        "\\textbf{Ablation} & \\textbf{$\\Delta$R@1 (pp)} & \\textbf{95\\% CI} & \\textbf{$t(9)$} & \\textbf{$p$} "
        "& \\textbf{$p_\\mathrm{Holm}$} & \\textbf{$d_z$} & \\textbf{Wins}",
        "Phase~4 Paired Comparisons with \\texttt{C0} on Primary R@1 ($\\Delta$ = Ablation $-$ C0; Two-Sided "
        "Paired $t$-Tests, Holm-Corrected over 7 Tests).", "tab:phase4_paired"), encoding="utf-8")
    rows = []
    for s in rp.ALL_SUBJECTS:
        rows.append(f"{s} & " + " & ".join(f"{value[PRIMARY][s][c]:.2f}" for c in CONFIGS) + " \\\\")
    (out / "table_phase4_per_subject_r1.tex").write_text(latex_table(
        rows, "@{}l" + "c" * len(CONFIGS) + "@{}",
        "\\textbf{Subject} & " + " & ".join(f"\\textbf{{{c}}}" for c in CONFIGS),
        "Phase~4 Per-Subject Primary R@1 (\\%), Seed 42 (sub-01: Phase~3 Seed-42 Runs).",
        "tab:phase4_per_subject"), encoding="utf-8")


def write_summary_md(path: Path, v: Dict[str, Any], summary: List[Dict[str, Any]],
                     tests: Optional[List[Dict[str, Any]]]) -> None:
    by = {(r["metric"], r["config_id"]): r for r in summary}
    lines = [f"# Phase 4 summary ({v['status']})", "",
             f"Tag `{v['expected_tag']}` = `{v['sha']}`. Seed 42. Sub-01 = Phase 3 seed-42 runs.", ""]
    if v["status"] != "PASS":
        lines += ["**INCOMPLETE: descriptive only, no inferential tests.** Missing: "
                  + ", ".join(v["incomplete"]), ""]
    lines += ["## Mean ± sample SD across subjects", "",
              "| Config | n | R@1 (%) | R@5 (%) | R@10 (%) | MRR | Emb-avg R@1 | k=1 R@1 | All-trials R@1 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for c in CONFIGS:
        cells = []
        for m in [PRIMARY, "sig_avg_r5", "sig_avg_r10", "sig_avg_mrr", "emb_avg_e2i_r1", "one_repeat_k1_r1",
                  "all_trials_e2i_r1"]:
            r, dp = by[(m, c)], dp_of(m)
            cells.append("-" if math.isnan(r["mean"]) else
                         f"{r['mean']:.{dp}f}" + ("" if math.isnan(r["sd"]) else f" ± {r['sd']:.{dp}f}"))
        lines.append(f"| {c} | {by[(PRIMARY, c)]['n_subjects']} | " + " | ".join(cells) + " |")
    if tests:
        lines += ["", "## Paired tests vs C0 (Δ = ablation − C0; Holm within each metric)", "",
                  "| Family | Metric | Comparison | Δ mean | 95% CI | t(df) | p | p Holm | d_z | wins |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in tests:
            lines.append(f"| {r['family']} | {r['metric']} | {r['comparison']} | {r['mean_delta']:+.4f} | "
                         f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['t']:.2f} ({r['df']}) | {r['p']:.4g} | "
                         f"{r['p_holm']:.4g} | {r['d_z']:.2f} | {r['wins']}/{r['n']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate(root: Path, expected_tag: str, master_csv: Path, curve_csv: Path, out: Path) -> int:
    v = validate(root, expected_tag, master_csv, curve_csv)
    write_validation_report(v, root, out / "validation_report.txt")
    print((out / "validation_report.txt").read_text(encoding="utf-8"))
    if v["status"] == "FAIL":
        print("Validation FAILED: no analysis output written.")
        return 1
    master, curve, value = build_tables(v, master_csv, curve_csv)
    write_csv(out / "phase4_master_runs.csv", master,
              ["subject", "config_id", "run_name", "variant", "training_seed", "status", *MASTER_FIELDS,
               "best_epoch", "ckpt_sha256", "source"])
    write_csv(out / "phase4_repeat_curve.csv", curve,
              ["subject", "config_id", "run_name", "variant", "training_seed", "k_repeats", "recall_at_1",
               "recall_at_5", "mrr"])
    for m in DESCRIPTIVE:
        write_csv(out / f"per_subject_{m}.csv",
                  [{"subject": s, **{c: value[m].get(s, {}).get(c, "") for c in CONFIGS}} for s in rp.ALL_SUBJECTS],
                  ["subject", *CONFIGS])
    summary = summarise(value)
    write_csv(out / "summary_by_config.csv", summary)
    tests = None
    if v["status"] == "PASS":
        tests = run_tests(value)
        write_csv(out / "paired_tests.csv", tests)
        (out / "latex").mkdir(parents=True, exist_ok=True)
        write_latex(out / "latex", summary, tests, value)
    write_summary_md(out / "summary.md", v, summary, tests)
    print(f"{v['status']}: outputs in {out}")
    return 0 if v["status"] == "PASS" else 2


# --------------------------------------------------------------------------------------------------------------
# Pilot gate
# --------------------------------------------------------------------------------------------------------------
def load_phase3_config(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Archived Phase 3 C0_s42 config.yaml, from the file or from inside C0_s42_ckpt_backup.zip."""
    if not path or not Path(path).exists():
        return None
    if str(path).endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("C0_conformer_anchor_s42/config.yaml"))
            return yaml.safe_load(z.read(name))
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def compare_raw_hashes(kaggle_csv: Path, local_csv: Path) -> Dict[str, Any]:
    k = {r["relpath"]: r for r in read_csv_rows(kaggle_csv)}
    loc = {}
    for r in read_csv_rows(local_csv):
        rel = r["relpath"][len("sourcedata/"):] if r["relpath"].startswith("sourcedata/") else r["relpath"]
        loc.setdefault(rel, r)
    rows = []
    for rel in sorted(set(k) | set(loc)):
        a, b = k.get(rel), loc.get(rel)
        if not a or not b:
            status = "only on Kaggle" if a else "only local"
        elif b["sha256"] == "ANNEX-STUB":
            status = "local is a git-annex stub"
        elif a["sha256"] == b["sha256"]:
            status = "identical"
        elif rel.endswith(".tsv") and a.get("sha256_lf") and a["sha256_lf"] == b.get("sha256_lf"):
            status = "identical after LF normalisation"
        else:
            status = "DIFFERENT"
        rows.append({"relpath": rel, "status": status})
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"counts": counts, "rows": rows}


def pilot_check(pilot_dir: Path, expected_tag: str, master_csv: Path, local_raw: Optional[Path],
                phase3_config_path: Optional[Path]) -> int:
    pins, gates, reported = rp.read_pins(), [], []
    sha = rp.resolve_tag(expected_tag)

    def gate(name: str, ok: bool, detail: str) -> None:
        gates.append({"gate": name, "pass": bool(ok), "detail": detail})

    sub, variant = rp.PILOT_SUBJECT, rp.CONFIG_IDS["C0"]
    run_dir = pilot_dir / sub / rp.run_name_for(variant, rp.SEED)
    man_path = pilot_dir / sub / "preprocessing_manifest.json"
    p3 = {r["run_name"]: r for r in read_csv_rows(master_csv)}[rp.run_name_for(variant, rp.SEED)]
    problems = rp.validate_run(run_dir, sub, variant, rp.SEED)
    gate("run complete and valid", not problems, "; ".join(problems) or str(run_dir))
    run = load_run(run_dir) if not problems else None
    man = rp.read_json(man_path) if man_path.is_file() else None
    gate("preprocessing manifest", bool(man) and man.get("status") == "ok", str(man_path))
    rec = run["record"] if run else {}
    env = rec.get("environment") or {}

    if run:
        bad = record_problems(rec, sha, expected_tag, pins) + provenance_problems(run["provenance"], sha)
        if not rec.get("pilot"):
            bad.append("run_record pilot flag not set")
        gate("code, run type, environment, cache and eval-script hashes", not bad,
             "; ".join(bad) or f"commit {sha}, Batch, pins OK")
    if man:
        c = man["counts"]
        got = {k: c[k] for k in PILOT_TRIALS}
        extra = []
        if run:
            hist = read_csv_rows(run_dir / "history.csv")
            if hist and int(float(hist[0]["val_n_trials"])) != PILOT_TRIALS["val_trials"]:
                extra.append(f"history val_n_trials={hist[0]['val_n_trials']}")
            if int(run["test_metrics"]["metrics"]["n_trials"]) != PILOT_TRIALS["test_trials"]:
                extra.append(f"test n_trials={run['test_metrics']['metrics']['n_trials']}")
        gate("trial counts 63,480 / 3,360 / 16,224", got == PILOT_TRIALS and not extra, f"{got} {extra}")
        p3_meta = {fn: r["sha256"] for fn, r in rp.phase3_hashes()["dataset_manifests"].items()}
        ours = {r["name"]: r for r in man["processed_files"] if r["name"].endswith("_meta.csv")}
        meta_bad = [fn for fn, want in p3_meta.items()
                    if fn not in ours or want not in (ours[fn]["sha256"], ours[fn].get("sha256_crlf"))]
        crlf = sum(1 for fn, want in p3_meta.items() if fn in ours and ours[fn].get("sha256_crlf") == want
                   and ours[fn]["sha256"] != want)
        gate(f"{len(p3_meta)} *_meta.csv match the Phase 3 manifest SHA-256 (raw or LF->CRLF)",
             len(p3_meta) == 8 and not meta_bad and set(ours) == set(p3_meta),
             f"mismatch {meta_bad}; {crlf} matched after LF->CRLF" if meta_bad else f"{crlf} matched after LF->CRLF")
        direct = (man.get("phase3_comparison") or {}).get("phase3_val_concepts_sha256")
        same = direct == man["val_concepts_sha256"] if direct else not meta_bad
        how = "compared with the attached Phase 3 meta CSVs" if direct else \
            "identical by construction: the 4 train meta CSVs equal Phase 3's"
        gate("identical 83 validation concepts", c["n_val_concepts"] == PILOT_VAL_CONCEPTS and same,
             f"{c['n_val_concepts']} concepts, sha256 {man['val_concepts_sha256']} ({how})")
    if run:
        diff = rp.config_diff(run["config"], rp.phase3_config(variant, rp.SEED))
        bad = [k for k in diff if k not in rp.PATH_KEYS and k not in rp.RUNTIME_KEYS] \
            + config_problems(run["config"], variant, sub)
        arch = load_phase3_config(phase3_config_path)
        if arch is not None:
            bad += [f"vs archived: {k}" for k in rp.config_diff(run["config"], arch) if k not in rp.PATH_KEYS]
        gate("config equals Phase 3 apart from allow-listed paths", not bad,
             "; ".join(bad) or f"differs only in {[k for k in diff]}"
             + (" (also checked against the archived Phase 3 config.yaml)" if arch is not None else ""))
        m = map_metrics(run["test_metrics"])
        r1, r1_ref = m["sig_avg_r1"], float(p3["sig_avg_r1"])
        gate(f"signal-averaged R@1 within ±{PILOT_R1_TOL_PP} pp of Phase 3 ({r1_ref:.2f}%)",
             abs(r1 - r1_ref) <= PILOT_R1_TOL_PP, f"{r1:.2f}% (Δ {r1 - r1_ref:+.2f} pp)")
        mrr, mrr_ref = m["best_val_mrr"], float(p3["best_val_mrr"])
        gate(f"best validation MRR within ±{PILOT_VAL_MRR_TOL} of Phase 3 ({mrr_ref:.5f})",
             abs(mrr - mrr_ref) <= PILOT_VAL_MRR_TOL, f"{mrr:.5f} (Δ {mrr - mrr_ref:+.5f})")
        reported.append(("best epoch", f"{m['best_epoch']} (Phase 3: {p3['best_epoch']})"))
        for f in MASTER_FIELDS:
            reported.append((f, f"{m[f]} (Phase 3: {p3[f]})"))
        reported.append(("checkpoint SHA-256 equal to Phase 3",
                         f"{rec.get('best_pt_sha256') == p3['ckpt_sha256']} ({rec.get('best_pt_sha256')})"))
        reported.append(("epochs trained / wall clock", f"{rec.get('epochs_trained')} / "
                         f"{(rec.get('wall_clock_s') or 0) / 60:.1f} min"))
    raw_csv = pilot_dir / f"{sub}_raw_sha256.csv"
    if local_raw and raw_csv.is_file():
        cmp = compare_raw_hashes(raw_csv, local_raw)
        reported.append(("raw files, NEMAR vs local copy", json.dumps(cmp["counts"])))
        reported += [(f"raw {r['relpath']}", r["status"]) for r in cmp["rows"] if r["status"] != "identical"]
    elif local_raw:
        reported.append(("raw files, NEMAR vs local copy", f"{raw_csv} missing"))
    if man and man.get("phase3_comparison"):
        for fn, r in man["phase3_comparison"]["files"].items():
            reported.append((f"rebuilt vs Phase 3 {fn}", json.dumps(r)))
    if man:
        reported.append(("preprocessing timings (s)", json.dumps(man.get("timings_s"))))
        reported.append(("preprocessing resume history", resume_history(man)))

    passed = all(g["pass"] for g in gates)
    head = [f"# Phase 4 pilot report: {'PASS' if passed else 'FAIL'}", "",
            f"- generated: {rp.utc_now()}",
            f"- {expected_tag} resolves to `{sha}`; run commit `{rec.get('git_commit')}`",
            f"- Kaggle run type: {rec.get('kaggle_run_type')}; GPU: {env.get('gpu')} (driver {env.get('gpu_driver')})",
            f"- Python {env.get('python')}, torch {env.get('torch')}, CUDA {env.get('cuda')}, cuDNN {env.get('cudnn')}; "
            + ", ".join(f"{k} {v}" for k, v in (env.get("packages") or {}).items()), "",
            "## Gates", "", "| Gate | Result | Detail |", "|---|---|---|"]
    head += [f"| {g['gate']} | {'PASS' if g['pass'] else 'FAIL'} | {g['detail']} |" for g in gates]
    head += ["", "## Reported (not gating)", "", "| Item | Value |", "|---|---|"]
    head += [f"| {k} | {v} |" for k, v in reported]
    head += ["", f"PILOT: {'PASS' if passed else 'FAIL'}"]
    if passed:
        head += ["", f"Next: tag `phase4-go` on `{sha}` and push it (git tag -a phase4-go {sha} -m 'pilot passed'; "
                     "git push origin phase4-go)."]
    (pilot_dir / "pilot_report.md").write_text("\n".join(head) + "\n", encoding="utf-8")
    rp.write_json(pilot_dir / "pilot_report.json", {"pass": passed, "sha": sha, "expected_tag": expected_tag,
                                                    "generated": rp.utc_now(), "gates": gates,
                                                    "reported": dict(reported)})
    print("\n".join(head))
    return 0 if passed else 1


# --------------------------------------------------------------------------------------------------------------
# Self-test against Phase 3 (verification step 4)
# --------------------------------------------------------------------------------------------------------------
def phase3_test_metrics(source: Path) -> Dict[str, Dict[str, Any]]:
    """run_name -> test_metrics.json from a folder of extracted runs and/or the Phase 3 result zips in it."""
    found: Dict[str, Dict[str, Any]] = {}
    for p in sorted(Path(source).rglob("test_metrics.json")):
        found.setdefault(p.parent.name, json.loads(p.read_text()))
    for z in sorted(Path(source).glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if n.endswith("/test_metrics.json"):
                    found.setdefault(n.split("/")[-2], json.loads(zf.read(n)))
    return found


def self_test_phase3(source: Path, master_csv: Path, curve_csv: Path) -> Dict[str, Any]:
    tms = phase3_test_metrics(source)
    master = {r["run_name"]: r for r in read_csv_rows(master_csv) if r["status"] == "succeeded"}
    curve = {(r["run_name"], int(r["k_repeats"])): r for r in read_csv_rows(curve_csv)}
    out = {"n_runs_csv": len(master), "n_test_metrics": len(tms), "missing": sorted(set(master) - set(tms)),
           "metric_mismatches": [], "curve_mismatches": []}
    for name, row in master.items():
        if name not in tms:
            continue
        got = map_metrics(tms[name])
        for f in MASTER_FIELDS + ["best_epoch"]:
            if float(got[f]) != float(row[f]):
                out["metric_mismatches"].append((name, f, got[f], row[f]))
        for c in map_curve(tms[name]):
            ref = curve.get((name, c["k_repeats"]))
            for f in ("recall_at_1", "recall_at_5", "mrr"):
                if ref is None or float(ref[f]) != c[f]:
                    out["curve_mismatches"].append((name, c["k_repeats"], f, c[f], ref and ref[f]))
    # Summary over the 3 Phase 3 seeds with this script's summary code == the paper-table generator's numbers.
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_paper_tables as gpt

    paper = gpt.compute_stats()
    seeds_value: Dict[str, Dict[str, Dict[str, float]]] = {}
    for r in master.values():
        for f in MASTER_FIELDS:
            seeds_value.setdefault(f, {}).setdefault(r["training_seed"], {})[rp.VARIANT_TO_ID[r["variant"]]] = float(r[f])
    summary_mismatches = []
    for (cid, col), (mean_s, sd_s) in paper.items():
        f = gpt.FIELD[col]
        xs = [seeds_value[f][s][cid] for s in sorted(seeds_value[f])]
        dp = gpt.dp(col)
        mine = (f"{st.mean(xs):.{dp}f}", f"{st.stdev(xs):.{dp}f}")
        if mine != (mean_s, sd_s):
            summary_mismatches.append((cid, col, mine, (mean_s, sd_s)))
    out["summary_mismatches"] = summary_mismatches
    out["ok"] = not (out["missing"] or out["metric_mismatches"] or out["curve_mismatches"] or summary_mismatches) \
        and len(tms) >= len(master)
    return out


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase4-root", default="results/phase4")
    ap.add_argument("--phase3-csv", default=str(rp.PHASE3_MASTER_CSV))
    ap.add_argument("--phase3-curve", default=str(rp.PHASE3_CURVE_CSV))
    ap.add_argument("--expected-tag", default="phase4-frozen")
    ap.add_argument("--out-dir", help="default <phase4-root>/summary")
    ap.add_argument("--pilot-check", metavar="PILOT_DIR", help="evaluate the pilot gate (writes pilot_report.md)")
    ap.add_argument("--local-raw-hashes", help="with --pilot-check: CSV from scripts/phase4_hash_raw.py")
    ap.add_argument("--phase3-config", help="with --pilot-check: archived Phase 3 C0_s42 config.yaml or its zip")
    ap.add_argument("--self-test-phase3", metavar="DIR", help="mapping/summary self-test on Phase 3 test_metrics")
    a = ap.parse_args(argv)
    if a.self_test_phase3:
        res = self_test_phase3(Path(a.self_test_phase3), Path(a.phase3_csv), Path(a.phase3_curve))
        print(json.dumps(res, indent=2, default=str))
        return 0 if res["ok"] else 1
    if a.pilot_check:
        return pilot_check(Path(a.pilot_check), a.expected_tag, Path(a.phase3_csv),
                           Path(a.local_raw_hashes) if a.local_raw_hashes else None,
                           Path(a.phase3_config) if a.phase3_config else None)
    root = Path(a.phase4_root)
    return aggregate(root, a.expected_tag, Path(a.phase3_csv), Path(a.phase3_curve),
                     Path(a.out_dir) if a.out_dir else root / "summary")


if __name__ == "__main__":
    sys.exit(main())
