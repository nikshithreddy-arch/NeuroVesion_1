"""Ablation runner (src/training/ablation.py) with a fake trainer - no torch needed."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.training.ablation import build_variant_config, load_study, run_study, set_dotted, summarise


def test_set_dotted_creates_and_replaces():
    cfg = {"a": {"b": 1}}
    set_dotted(cfg, "a.c.d", 2)
    set_dotted(cfg, "a.b", {"x": 1})
    assert cfg == {"a": {"b": {"x": 1}, "c": {"d": 2}}}


def test_variant_overrides_apply_after_common_and_do_not_leak():
    base = {"training": {"run_name": None}, "preprocessing": {"view": {"tmin": 0}}}
    a = build_variant_config(base, {"preprocessing.view": {"tmin": -0.1, "tmax": 0.8}}, {"preprocessing.view.tmin": 0.0}, 7, "a_s7")
    assert a["preprocessing"]["view"] == {"tmin": 0.0, "tmax": 0.8} and a["seed"] == 7
    assert base["preprocessing"]["view"] == {"tmin": 0}                  # base untouched


def write_study(tmp_path, variants=("ref", "better", "broken")):
    base = yaml.safe_load(Path("configs/phase1.yaml").read_text())
    base["training"]["checkpoint_dir"] = str(tmp_path / "ckpt")
    base["retrieval"]["results_dir"] = str(tmp_path / "res")
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    study = {"study": "s", "base_config": str(tmp_path / "base.yaml"), "reference": "ref", "seeds": [1, 2],
             "variants": [{"name": n, "overrides": {"training.tag": n}} for n in variants]}
    p = tmp_path / "study.yaml"
    p.write_text(yaml.safe_dump(study))
    return p


def fake_runner(calls):
    def run(cfg, synthetic):
        tag, seed = cfg["training"]["tag"], cfg["seed"]
        calls.append((tag, seed))
        if tag == "broken":
            raise RuntimeError("boom")
        r1 = 0.10 + (0.05 if tag == "better" else 0.0) + 0.01 * seed
        out = Path(cfg["retrieval"]["results_dir"]) / cfg["training"]["run_name"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "test_metrics.json").write_text(json.dumps({
            "best_epoch": 3, "metrics": {"e2i_recall@1": r1 / 2},
            "signal_averaged": {"all_repeats": {"recall@1": r1, "recall@5": 0.4, "recall@10": 0.6, "median_rank": 6},
                                "curve": {"1": {"recall@1": r1 / 5, "recall@5": 0.1}}}}))
        return {"best_score": r1 / 3}
    return run


def test_run_study_pairs_seeds_records_failures_and_resumes(tmp_path):
    calls = []
    out = run_study(write_study(tmp_path), runner=fake_runner(calls))
    assert calls == [("ref", 1), ("better", 1), ("broken", 1), ("ref", 2), ("better", 2), ("broken", 2)]  # seed-major
    s = out["summary"].set_index("variant")
    assert list(s.index) == ["ref", "better"]                           # failed variant has no summary row
    assert s.loc["better", "test_avg_R@1_delta"] == pytest.approx(0.05)
    assert s.loc["better", "test_avg_R@1_wins"] == "2/2"
    assert s.loc["better", "val_score_mean"] == pytest.approx((0.16 + 0.17) / 2 / 3)
    runs = out["runs"]
    assert (runs["status"] == "failed").sum() == 2
    assert (tmp_path / "res" / "s" / "broken_s1.error.txt").exists()
    md = (tmp_path / "res" / "s" / "summary.md").read_text()
    assert "+5.0 (2/2)" in md

    calls.clear()                                                        # resume: only failures rerun
    run_study(write_study(tmp_path), runner=fake_runner(calls))
    assert calls == [("broken", 1), ("broken", 2)]


def test_dry_run_and_study_validation(tmp_path):
    calls = []
    out = run_study(write_study(tmp_path), dry_run=True, runner=fake_runner(calls))
    assert len(out["plan"]) == 6 and calls == []
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"study": "x", "base_config": "c", "reference": "nope", "variants": [{"name": "a"}]}))
    with pytest.raises(ValueError, match="reference"):
        load_study(bad)


def test_the_step1_study_file_is_valid():
    study = load_study("configs/ablations/step1_preprocessing.yaml")
    assert study["reference"] == "ref" and len(study["seeds"]) >= 3
    names = [v["name"] for v in study["variants"]]
    assert {"ref", "no_zscore", "win_0_1000", "post17", "no_mvnn"} <= set(names)


def test_cache_names_resolve_against_cache_root():
    base = {"training": {"run_name": None}, "dataset": {"embeddings_dir": "data/embeddings"}}
    c = build_variant_config(base, {}, {"dataset.embeddings_dir": "@cache:h14"}, 1, "r", "/kaggle/working/emb")
    assert c["dataset"]["embeddings_dir"].replace("\\", "/") == "/kaggle/working/emb/h14"
    assert build_variant_config(base, {}, {}, 1, "r", "x")["dataset"]["embeddings_dir"] == "data/embeddings"


def test_the_step2_study_file_is_valid():
    study = load_study("configs/ablations/step2_vision.yaml")
    names = {v["name"] for v in study["variants"]}
    assert {"ref", "b32_quickgelu", "l14", "h14"} <= names
    used = {v["overrides"]["dataset.embeddings_dir"][len("@cache:"):] for v in study["variants"]
            if str((v.get("overrides") or {}).get("dataset.embeddings_dir", "")).startswith("@cache:")}
    assert used <= set(study["caches"])                    # every referenced cache is defined


def test_the_step3_study_file_is_valid():
    study = load_study("configs/ablations/step3_regularization.yaml")
    assert study["reference"] == "ref" and study["common"]["training.val_split"] == "concept"
    assert {"ema", "wd_high", "dropout_high", "small_conformer", "aug_strong"} <= {v["name"] for v in study["variants"]}


def test_the_step3b_study_file_is_valid():
    study = load_study("configs/ablations/step3b_confirm.yaml")
    assert len(study["seeds"]) == 3 and study["reference"] == "h14_linear"
    for v in study["variants"]:
        cache = v["overrides"]["dataset.embeddings_dir"][len("@cache:"):]
        assert cache in study["caches"]


def test_the_step4_study_file_is_valid():
    study = load_study("configs/ablations/step4_architectures.yaml")
    encs = {(v.get("overrides") or {}).get("eeg_model.encoder_type", "conformer") for v in study["variants"]}
    assert encs == {"conformer", "eegnet", "gnn_conformer"}
    assert "torch_geometric" in study["requires"]
