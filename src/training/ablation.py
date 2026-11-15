"""
Ablation studies: run several config variants x several seeds and summarise them fairly.

A study file (YAML) looks like::

    study: step1_preprocessing
    base_config: configs/phase1_repro.yaml
    reference: ref                     # variant the others are compared with
    seeds: [42, 43, 44]
    common:                            # dotted-key overrides applied to every variant
      dataset.processed_dir: data/processed_wide
    variants:
      - name: ref
        overrides: {}
      - name: no_zscore
        overrides: {preprocessing.view.normalization: none}

Fairness rules built in:
  * Every variant runs with the same seeds, so the train/validation image split and the
    initialisation are paired; deltas are computed per seed, then averaged.
  * Runs are seed-major (all variants for seed 1, then seed 2, ...) so an interrupted study
    still has complete paired comparisons.
  * Finished runs are skipped on restart (resume), failures are logged and skipped.
  * Validation scores are reported next to test scores: pick winners on validation, then
    confirm on test - choosing by test score alone overfits the 200 test images.
"""

from __future__ import annotations

import copy
import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from src.utils.config import ConfigDict, load_config

# Metrics collected per run: (column, how to read it from the run result / test_metrics.json)
METRIC_COLUMNS = [
    "test_avg_R@1", "test_avg_R@5", "test_avg_R@10", "test_avg_median_rank",
    "test_single_R@1", "test_single_R@5", "test_k10_R@1",
    "test_embavg_R@1", "val_score", "best_epoch",
]
HEADLINE = ["test_avg_R@1", "test_avg_R@5", "test_avg_R@10", "test_single_R@1", "val_score"]


def set_dotted(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    """``set_dotted(cfg, "a.b.c", 1)`` -> cfg["a"]["b"]["c"] = 1 (creating dicts as needed)."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = copy.deepcopy(value)


def _resolve(value: Any, cache_root: Optional[str]) -> Any:
    """'@cache:<name>' -> '<cache_root>/<name>' (feature-cache folders named in the study's ``caches``)."""
    if isinstance(value, str) and value.startswith("@cache:"):
        return str(Path(cache_root or "data/emb") / value[len("@cache:"):])
    return value


def build_variant_config(base: Dict[str, Any], common: Dict[str, Any], overrides: Dict[str, Any],
                         seed: int, run_name: str, cache_root: Optional[str] = None) -> ConfigDict:
    cfg = copy.deepcopy(base)
    for k, v in (common or {}).items():
        set_dotted(cfg, k, _resolve(v, cache_root))
    for k, v in (overrides or {}).items():
        set_dotted(cfg, k, _resolve(v, cache_root))
    cfg["seed"] = int(seed)
    cfg["training"]["run_name"] = run_name
    return ConfigDict(cfg)


def load_study(path: str | Path) -> Dict[str, Any]:
    study = yaml.safe_load(Path(path).read_text())
    for key in ("study", "base_config", "variants"):
        if key not in study:
            raise ValueError(f"Study file {path} is missing '{key}'.")
    names = [v["name"] for v in study["variants"]]
    if len(set(names)) != len(names):
        raise ValueError("Variant names must be unique.")
    ref = study.get("reference", names[0])
    if ref not in names:
        raise ValueError(f"reference '{ref}' is not one of the variants {names}.")
    study["reference"] = ref
    study.setdefault("seeds", [42])
    study.setdefault("common", {})
    return study


def metrics_row(test_json: Dict[str, Any]) -> Dict[str, float]:
    """Flatten a run's test_metrics.json into the METRIC_COLUMNS."""
    sig = test_json.get("signal_averaged") or {}
    allr = sig.get("all_repeats") or {}
    curve = sig.get("curve") or {}
    m = test_json.get("metrics") or {}
    nan = float("nan")
    return {
        "test_avg_R@1": allr.get("recall@1", nan),
        "test_avg_R@5": allr.get("recall@5", nan),
        "test_avg_R@10": allr.get("recall@10", nan),
        "test_avg_median_rank": allr.get("median_rank", nan),
        "test_single_R@1": (curve.get("1") or {}).get("recall@1", nan),
        "test_single_R@5": (curve.get("1") or {}).get("recall@5", nan),
        "test_k10_R@1": (curve.get("10") or {}).get("recall@1", nan),
        "test_embavg_R@1": m.get("e2i_recall@1", nan),
        "val_score": test_json.get("best_val_score", nan),
        "best_epoch": test_json.get("best_epoch", nan),
    }


def summarise(runs: pd.DataFrame, reference: str, variant_order: List[str]) -> pd.DataFrame:
    """Mean / std per variant, plus paired (same-seed) deltas vs the reference."""
    ok = runs[runs["status"] == "ok"]
    rows = []
    ref = ok[ok["variant"] == reference].set_index("seed")
    for name in variant_order:
        g = ok[ok["variant"] == name]
        if g.empty:
            continue
        row: Dict[str, Any] = {"variant": name, "n_seeds": len(g)}
        for c in METRIC_COLUMNS:
            row[f"{c}_mean"] = g[c].mean()
            row[f"{c}_std"] = g[c].std(ddof=1) if len(g) > 1 else float("nan")
        paired = g.set_index("seed").join(ref[HEADLINE], rsuffix="_ref", how="inner")
        for c in HEADLINE:
            d = paired[c] - paired[f"{c}_ref"]
            row[f"{c}_delta"] = d.mean() if len(d) else float("nan")
            row[f"{c}_wins"] = f"{int((d > 0).sum())}/{len(d)}" if len(d) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(summary: pd.DataFrame, reference: str) -> str:
    def pct(m, s):
        if np.isnan(m):
            return "-"
        return f"{100 * m:.1f}" + ("" if np.isnan(s) else f" ± {100 * s:.1f}")

    def dlt(d, w):
        return "ref" if w == "" or np.isnan(d) else f"{100 * d:+.1f} ({w})"

    head = ("| variant | seeds | avg R@1 | Δ R@1 vs ref (wins) | avg R@5 | avg R@10 | single-trial R@1 | "
            "Δ single R@1 | val score (MRR) | median rank |\n|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for _, r in summary.iterrows():
        is_ref = r["variant"] == reference
        lines.append(
            f"| {r['variant']}{' (ref)' if is_ref else ''} | {r['n_seeds']} "
            f"| {pct(r['test_avg_R@1_mean'], r['test_avg_R@1_std'])} "
            f"| {'ref' if is_ref else dlt(r['test_avg_R@1_delta'], r['test_avg_R@1_wins'])} "
            f"| {pct(r['test_avg_R@5_mean'], r['test_avg_R@5_std'])} "
            f"| {pct(r['test_avg_R@10_mean'], r['test_avg_R@10_std'])} "
            f"| {pct(r['test_single_R@1_mean'], r['test_single_R@1_std'])} "
            f"| {'ref' if is_ref else dlt(r['test_single_R@1_delta'], r['test_single_R@1_wins'])} "
            f"| {r['val_score_mean']:.4f} "
            f"| {r['test_avg_median_rank_mean']:.1f} |"
        )
    note = ("\nAll values in % except val score and median rank. avg = EEG averaged over all test repeats "
            "before encoding (the app's protocol); single-trial = one random repeat (curve k=1). "
            "Δ = mean paired difference vs the reference over identical seeds; (wins) = seeds where the "
            "variant beat the reference. Choose by validation score, confirm on test.\n")
    return head + "\n".join(lines) + "\n" + note


def run_study(
    study_path: str | Path,
    only: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    epochs: Optional[int] = None,
    synthetic: bool = False,
    results_root: Optional[str] = None,
    dry_run: bool = False,
    runner: Optional[Callable[[ConfigDict, bool], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run (or resume) a study. ``runner`` defaults to ``train_alignment.run_training``."""
    study = load_study(study_path)
    base = load_config(study["base_config"]).to_dict()
    variants = [v for v in study["variants"] if not only or v["name"] in only]
    if only and study["reference"] not in only:
        print(f"note: reference '{study['reference']}' not selected; deltas need its runs to exist.")
    seeds = [int(s) for s in (seeds or study["seeds"])]
    out_root = Path(results_root or base["retrieval"]["results_dir"]) / study["study"]
    ckpt_root = Path(base["training"]["checkpoint_dir"]) / study["study"]
    out_root.mkdir(parents=True, exist_ok=True)
    runs_csv = out_root / "runs.csv"

    if runner is None and not dry_run:
        from src.training.train_alignment import run_training as runner  # noqa: N806

    plan = [(seed, v) for seed in seeds for v in variants]
    print(f"Study '{study['study']}': {len(variants)} variants x {len(seeds)} seeds = {len(plan)} runs -> {out_root}")
    records: List[Dict[str, Any]] = []
    for i, (seed, v) in enumerate(plan, 1):
        run_name = f"{v['name']}_s{seed}"
        cfg = build_variant_config(base, study["common"], v.get("overrides"), seed, run_name, study.get("cache_root"))
        cfg["training"]["checkpoint_dir"] = str(ckpt_root)
        cfg["retrieval"]["results_dir"] = str(out_root)
        if epochs:
            cfg["training"]["epochs"] = int(epochs)
        test_json_path = out_root / run_name / "test_metrics.json"
        rec: Dict[str, Any] = {"variant": v["name"], "seed": seed, "run_name": run_name}
        if dry_run:
            print(f"[{i}/{len(plan)}] would run {run_name}: {v.get('overrides') or '{}'}")
            continue
        if test_json_path.exists():
            print(f"[{i}/{len(plan)}] {run_name}: already done - skipping")
            rec.update(status="ok", minutes=float("nan"), **metrics_row(json.loads(test_json_path.read_text())))
            records.append(rec)
            continue
        print(f"[{i}/{len(plan)}] {run_name}: {v.get('overrides') or '{}'}")
        t0 = time.time()
        try:
            res = runner(cfg, synthetic)
            test_json = json.loads(test_json_path.read_text())
            test_json["best_val_score"] = float(res.get("best_score", float("nan")))
            test_json_path.write_text(json.dumps(test_json, indent=2))
            rec.update(status="ok", **metrics_row(test_json))
        except Exception as exc:  # keep the study going; the failure is recorded
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            (out_root / f"{run_name}.error.txt").write_text(traceback.format_exc())
            print(f"   FAILED: {rec['error']}")
        rec["minutes"] = (time.time() - t0) / 60
        records.append(rec)
        _write_outputs(records, study, variants, out_root)

    if dry_run:
        return {"plan": plan, "out_dir": out_root}
    summary = _write_outputs(records, study, variants, out_root)
    return {"runs": pd.DataFrame(records), "summary": summary, "out_dir": out_root, "runs_csv": runs_csv}


def _write_outputs(records, study, variants, out_root: Path) -> pd.DataFrame:
    runs = pd.DataFrame(records)
    for c in METRIC_COLUMNS:
        if c not in runs:
            runs[c] = float("nan")
    runs.to_csv(out_root / "runs.csv", index=False)
    summary = summarise(runs, study["reference"], [v["name"] for v in variants]) if (runs["status"] == "ok").any() else pd.DataFrame()
    if not summary.empty:
        summary.to_csv(out_root / "summary.csv", index=False)
        md = f"# {study['study']}\n\nBase config: `{study['base_config']}`\n\n" + markdown_table(summary, study["reference"])
        (out_root / "summary.md").write_text(md, encoding="utf-8")
    return summary
