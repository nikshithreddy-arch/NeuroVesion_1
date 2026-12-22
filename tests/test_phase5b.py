"""
Phase 5B tests (docs/PHASE5B_PLAN.md): labels and run configs, the cache builder (gates, two-index call, pooling, end to
end with a fake open_clip), the tiny-ViT smoke test on the installed open_clip, the run wrapper (parameter count,
names, guards) and the aggregator (P1-P3 statistics, validation, pilot gate) on synthetic data. No GPU, no weights.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aggregate_phase4 as agg4  # noqa: E402
import aggregate_phase5 as agg5  # noqa: E402
import phase5_build_cache as pb5a  # noqa: E402
import phase5b_aggregate as agg  # noqa: E402
import phase5b_build_cache as pb  # noqa: E402
import phase5b_frozen_check as fc  # noqa: E402
import run_phase4 as rp  # noqa: E402
import run_phase5 as r5  # noqa: E402
import run_phase5b as r5b  # noqa: E402
import test_phase4 as t4  # noqa: E402  (helpers only)
import test_phase5 as t5  # noqa: E402  (helpers only: MockCLIP, fake open_clip, small b32q folders)
from src.data.channels import EXPECTED_63_CHANNELS  # noqa: E402

SHA = "a" * 40
ACCOUNT = "sainikshithreddy"
PLAN = ROOT / "docs/PHASE5B_PLAN.md"
NEW = ["V3", "V4", "V5"]
NEW_FILES = ["scripts/phase5b_build_cache.py", "scripts/phase5b_smoke_tiny_vit.py", "scripts/run_phase5b.py",
             "scripts/phase5b_aggregate.py", "scripts/phase5b_frozen_check.py", "kaggle/neurovision_phase5b.ipynb", "kaggle/neurovision_phase5b_cache.ipynb",
             "docs/PHASE5B_PLAN.md", *[f"configs/phase5b/{p.name}" for p in sorted((ROOT / "configs/phase5b").glob("*.yaml"))]]


@pytest.fixture(autouse=True)
def _not_on_kaggle(monkeypatch):
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)


@pytest.fixture
def tbd(monkeypatch):
    """The state before the cache build."""
    monkeypatch.setattr(r5b, "PHASE5B_CACHE_SHA256", {c: {**f, "image_features.npz": r5b.TBD, "cache_info.json": r5b.TBD}
                                                      for c, f in r5b.PHASE5B_CACHE_SHA256.items()})


@pytest.fixture
def frozen(monkeypatch):
    """Section 4.6 filled in (with fake values for the files the build makes)."""
    fake = {c: {fn: (h if re.fullmatch(r"[0-9a-f]{64}", h) else hashlib.sha256(f"{c}{fn}".encode()).hexdigest())
                for fn, h in files.items()} for c, files in r5b.PHASE5B_CACHE_SHA256.items()}
    monkeypatch.setattr(r5b, "PHASE5B_CACHE_SHA256", fake)
    return fake


# ==============================================================================================================
# D1 labels, run configs, pins (D5) and the plan
# ==============================================================================================================
def test_labels_use_1_based_block_numbers_and_code_keeps_0_based_indices():
    assert (pb.LAYER, pb.LAYER_LAST, pb.IMAGE_INDICES) == (10, 31, [10, 31])
    assert list(pb.CACHES) == ["h14b11cls", "h14b32mean", "h14b32cls"]
    assert [c["config_id"] for c in pb.CACHES.values()] == NEW
    assert [c["label"] for c in pb.CACHES.values()] == ["B11-CLS", "B32-patch", "B32-CLS"]
    for name, c in pb.CACHES.items():
        assert c["block_number"] == c["block_index"] + 1 == int(re.search(r"B(\d+)", c["label"]).group(1))
        assert f"b{c['block_number']}" in name and c["clip_dim"] == 1280
        spec = r5b.SPECS[c["config_id"]]
        assert (spec["visual_cache"], spec["block_index"], spec["block_number"], spec["label"]) == \
            (name, c["block_index"], c["block_number"], c["label"])
    for rel in NEW_FILES:                                                  # the 0-based "B31" labels are gone
        assert not re.search(r"\b[Bb]31\b|b31(cls|mean)|B31-", (ROOT / rel).read_text(encoding="utf-8")), rel


def test_run_config_files():
    assert sorted(p.name for p in (ROOT / "configs/phase5b").glob("*.yaml")) == [
        "V3_h14_b11cls.yaml", "V4_h14_b32mean.yaml", "V5_h14_b32cls.yaml", "pilot_V2_h14_b11mean.yaml"]
    assert r5b.CONFIG_IDS == {"V3": "V3_h14_b11cls", "V4": "V4_h14_b32mean", "V5": "V5_h14_b32cls"}
    assert r5b.RUN_NAMES == {"V3": "V3_h14_b11cls_s42", "V4": "V4_h14_b32mean_s42", "V5": "V5_h14_b32cls_s42"}
    assert (r5b.PILOT_CONFIG, r5b.PILOT_RUN_NAME, r5b.CACHE_OF["V2"]) == ("V2", "V2_h14_b11mean_s42", "h14b11mean")
    for cid, spec in r5b.SPECS.items():
        assert spec["config_id"] == cid and spec["clip_dim"] == 1280 and spec["expected_trainable_params"] == 4534545
        assert spec["base_variant"] == "B1_clip_only" == r5b.BASE_VARIANT and spec["seed"] == 42
        assert spec["run_name"] == rp.run_name_for(spec["variant"], 42) and spec["pilot"] == (cid == "V2")
    assert r5b.VARIANTS["V2"] == r5.VARIANTS["V2"] and r5b.PILOT_RUN_NAME == r5.RUN_NAMES["V2"]   # the 5A V2 run


def _cfg(mod, subject, cid, emb=None):
    return mod.build_phase5_config(subject, cid, processed_dir="/p", embeddings_dir=emb or f"/e/{mod.CACHE_OF[cid]}",
                                   raw_root="/raw", results_dir="/r", checkpoint_dir="/c")


@pytest.mark.parametrize("cid", NEW)
def test_v3_v5_equal_5a_v2_except_cache_and_name(cid):
    mine, diff = _cfg(r5b, "sub-02", cid)
    v2, _ = _cfg(r5, "sub-02", "V2")
    assert sorted(rp.config_diff(mine.to_dict(), v2.to_dict())) == ["dataset.embeddings_dir", "training.run_name"]
    assert set(diff) <= set(rp.PATH_KEYS) | {"training.run_name"}
    assert mine["vision"]["features"] == "clip" and mine["vision"]["image_head"] == "linear"
    saved = mine.to_dict()                                                 # as run_training saves it
    saved["vision"]["clip_dim"], saved["eeg_model"]["ch_names"] = 1280, list(EXPECTED_63_CHANNELS)
    assert r5b.saved_config_problems(saved, cid, "sub-02") == []
    for sec, key, value in (("vision", "clip_dim", 1024), ("training", "run_name", "V2_h14_b11mean_s42"),
                            ("training", "learning_rate", 3e-4)):
        broken = json.loads(json.dumps(saved))
        broken[sec][key] = value
        assert any(key in p for p in r5b.saved_config_problems(broken, cid, "sub-02")), key


def test_pilot_config_is_exactly_the_5a_v2_config():
    mine, _ = _cfg(r5b, "sub-01", "V2")
    v2, _ = _cfg(r5, "sub-01", "V2")
    assert rp.config_diff(mine.to_dict(), v2.to_dict()) == []


def test_trainable_parameter_count_is_asserted_at_startup(monkeypatch):
    assert r5b.EXPECTED_PARAMS == 4_534_545
    for cid in [*NEW, "V2"]:
        assert r5b.trainable_params(cid) == r5b.require_expected_params(cid) == 4_534_545
    monkeypatch.setitem(r5b.CLIP_DIM, "V3", 1024)                         # the 5A V1 width
    with pytest.raises(r5b.Phase5bError, match="4,402,961 trainable"):
        r5b.require_expected_params("V3")
    with pytest.raises(r5b.Phase5bError, match="4,402,961"):              # before any guard, even for --synthetic
        r5b.execute_run("sub-02", "V3", results_root=Path("/nonexistent"), checkpoint_root=Path("/nonexistent"),
                        processed_dir=Path("/p"), embeddings_dir=Path("/e"), synthetic=True, allow_dirty=True)


def test_logged_params_reads_the_training_log_line():
    for cid, n in (("V2", 4_534_545), ("V1", 4_402_961)):                  # the real 5A logs
        log = ROOT / f"results/phase5/sub-01/{r5.RUN_NAMES[cid]}/run.log"
        if not log.is_file():
            pytest.skip("5A run.log files not present")
        assert r5b.logged_params(log) == [n]
    assert r5b.logged_params(Path("/no/such/run.log")) == []


def test_pins_file_is_the_5a_file_unchanged(monkeypatch):
    assert r5b.REQUIREMENTS == r5.REQUIREMENTS == pb.REQUIREMENTS
    assert rp.sha256_file(r5b.REQUIREMENTS) == r5b.REQUIREMENTS_SHA256
    assert r5b.read_pins() == r5.read_pins()
    assert r5b.REQUIREMENTS_SHA256 in _plan()
    monkeypatch.setattr(r5b, "REQUIREMENTS_SHA256", "0" * 64)
    with pytest.raises(r5b.Phase5bError, match="unchanged"):
        r5b.read_pins()


def _plan():
    return PLAN.read_text(encoding="utf-8")


def test_plan_records_the_decisions():
    plan = _plan()
    for d in ("D1", "D2", "D3", "D4", "D5", "D6", "D7"):
        assert re.search(rf"^\*\*{d} — ", plan, re.M), d
    assert agg.P3_WORDING in plan.replace("\n", " ")                       # D7, verbatim
    assert "max(1e-4, 1e-5 × max |reference|)" in plan and "0.9999" in plan
    assert (pb.GATE_MIN_COSINE, pb.GATE_ABS_TOL, pb.GATE_REL_TOL) == (0.9999, 1e-4, 1e-5)
    flat = " ".join(plan.split())
    assert "Other (specified in description)" in flat and "CC BY 4.0" in flat
    assert "805cc99e" in plan and agg.PILOT_REFERENCE_CKPT_PREFIX == "805cc99e"
    assert "## 14. Open items" in plan and "dilipili" in plan and "sarampallivamshith" in plan
    assert "scripts/phase5b_aggregate.py" in plan and "aggregate_phase5b.py" not in plan

D6_SHARED = """Precomputed image embeddings for the NeuroVision EEG-to-image retrieval project (Phase 5B visual target).
No stimulus images or raw EEG are included.

Stimuli: features are derived from the THINGS image database (Hebart et al., 2019,
PLOS ONE). THINGS images are licensed for academic use only; these derived
features are shared for non-commercial academic research only.

EEG data and concept splits: THINGS-EEG2 (Gifford et al., 2022, NeuroImage),
CC BY 4.0, https://osf.io/3jk45/

Model: <per-cache line below>
Code: https://github.com/nikshithreddy-arch/NeuroVesion_1
"""
D6_MODEL_LINES = {
    "h14b11cls": "- h14b11cls:  OpenCLIP ViT-H-14 (laion2b_s32b_b79k, plain GELU) — block 11 of 32 (0-based LAYER=10) "
                 "class token, pre-ln_post (1280-D)",
    "h14b32mean": "- h14b32mean: OpenCLIP ViT-H-14 (laion2b_s32b_b79k, plain GELU) — final block 32 of 32 (0-based "
                  "LAYER=31) 256-patch mean, pre-ln_post (1280-D)",
    "h14b32cls": "- h14b32cls:  OpenCLIP ViT-H-14 (laion2b_s32b_b79k, plain GELU) — final block 32 of 32 (0-based "
                 "LAYER=31) class token, pre-ln_post (1280-D)",
}


def test_plan_d6_is_the_final_text_and_matches_the_caches():
    plan = _plan()
    d6 = plan[plan.index("**D6 — "):plan.index("**D7 — ")]
    assert d6.startswith("**D6 — Public caches (verified).**") and "draft" not in d6.lower()
    assert 'licence **"Other (specified in\ndescription)"**' in d6
    assert "```text\n" + D6_SHARED + "```" in d6                           # verbatim, line breaks included
    for name, line in D6_MODEL_LINES.items():
        assert "\n" + line + "\n" in d6, name
        spec = pb.CACHES[name]
        assert f"block {spec['block_number']} of 32 (0-based LAYER={spec['block_index']})" in line
        assert ("class token" in line) == name.endswith("cls") and f"({spec['clip_dim']}-D)" in line
        assert pb.MODEL_NAME in line and pb.PRETRAINED in line and not pb.H14_FORCE_QUICK_GELU and "plain GELU" in line
    assert sorted(D6_MODEL_LINES) == sorted(pb.CACHES)


def test_plan_section_14_leaves_only_the_quota_open():
    sec = _plan().split("## 14. Open items")[1]
    still_open, resolved = sec.split("Resolved on 2026-12-22")
    bullets = [line for line in still_open.splitlines() if line.startswith("- ")]
    assert len(bullets) == 1 and "quota" in bullets[0]
    flat = " ".join(resolved.split())
    assert "original version's output is attached" in flat and "`best.pt` SHA-256 verify" in flat
    assert "whole subject is rerun" in flat
    assert "a failed attempt is a committed version that ends in an error" in flat.lower()
    assert "A clean time-guard stop is a resume, not a failure" in flat


def test_roster_separates_recorded_and_verified_accounts():
    roster = (ROOT / "docs/PHASE5B_ROSTER.md").read_text(encoding="utf-8")
    headers = [line for line in roster.splitlines() if line.startswith("| Batch") or line.startswith("| Date")]
    assert len(headers) == 2
    for h in headers:
        assert "| Account recorded |" in h and "| Account verified on version page |" in h
    assert "stated, not recorded" not in roster
    for account in re.findall(r"`([a-z0-9_-]+)`", roster.split("## Slots")[1].split("## Rerun log")[0]):
        if account not in ("run_record.json",):
            assert r5b.check_kaggle_account(account) == account


# ==============================================================================================================
# Section 1: the frozen-file check
# ==============================================================================================================
def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def frozen_repo(tmp_path):
    """A tiny repository with frozen files at tag `base`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    for rel in ("results/phase5/summary/phase5_master_runs.csv", "results/phase4/summary/a.csv",
                "results/phase4/robustness_posthoc/old.md", "src/a.py", "scripts/run_phase5.py", "configs/b.yaml",
                "kaggle/neurovision_phase5.ipynb", "tests/test_phase5.py", "docs/notes.md"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"{rel}\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "tag", "base")
    return repo


def _commit(repo, add=(), change=(), remove=(), rename=(), symlink=()):
    for rel in add:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("new\n")
    for rel in change:
        (repo / rel).write_text("changed\n")
    for rel in remove:
        (repo / rel).unlink()
    for old, new in rename:
        _git(repo, "mv", old, new)
    for rel in symlink:
        (repo / rel).unlink()
        (repo / rel).symlink_to("elsewhere")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")


def test_frozen_check_fails_on_an_added_file_under_results_phase5(frozen_repo, capsys):
    _commit(frozen_repo, add=["results/phase5/fake.csv"])
    assert fc.check("base", "HEAD", frozen_repo) == [
        "added file under a frozen path, not in the allowlist: results/phase5/fake.csv"]
    assert fc.main(["--base", "base", "--head", "HEAD", "--repo", str(frozen_repo)]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_frozen_check_passes_an_added_file_under_the_allowlisted_path(frozen_repo, capsys):
    assert fc.ALLOWLIST == ("results/phase4/robustness_posthoc/",)
    _commit(frozen_repo, add=["results/phase4/robustness_posthoc/fake.csv",
                              "configs/phase5b/V3.yaml", "results/phase5b/cache/cache_info.json",   # 5B's own folders
                              "scripts/new_tool.py", "kaggle/new.ipynb", "tests/test_new.py", "docs/new.md"])
    _commit(frozen_repo, change=["docs/notes.md"])
    assert fc.check("base", "HEAD", frozen_repo) == []
    assert fc.main(["--base", "base", "--head", "HEAD", "--repo", str(frozen_repo)]) == 0
    assert "PASS" in capsys.readouterr().out


@pytest.mark.parametrize("kw,status", [
    ({"change": ["results/phase5/summary/phase5_master_runs.csv"]}, "(M)"),
    ({"change": ["results/phase4/robustness_posthoc/old.md"]}, "(M)"),     # the allowlist covers additions only
    ({"change": ["scripts/run_phase5.py"]}, "(M)"),
    ({"remove": ["src/a.py"]}, "(D)"),
    ({"rename": [("results/phase4/summary/a.csv", "results/phase4/summary/b.csv")]}, "(R"),
    ({"symlink": ["configs/b.yaml"]}, "(T)"),
    ({"add": ["src/new.py"]}, "not in the allowlist"),
    ({"add": ["configs/phase5/new.yaml"]}, "not in the allowlist"),
])
def test_frozen_check_fails_on_mdrt_and_unlisted_additions(frozen_repo, kw, status):
    _commit(frozen_repo, **kw)
    problems = fc.check("base", "HEAD", frozen_repo)
    assert len(problems) == 1 and status in problems[0], problems


def test_frozen_check_classify_and_plan():
    assert fc.classify(["A\tresults/phase4/robustness_posthoc/x.csv"]) == []
    assert fc.classify(["A\tresults/phase4/robustness_posthocX/x.csv"]) != []
    assert fc.classify(["M\tsrc/a.py", "D\tsrc/b.py", "R100\tsrc/c.py\tsrc/d.py", "T\tsrc/e.py", "C90\ta\tb"]) == [
        "frozen path changed (M): src/a.py", "frozen path changed (D): src/b.py",
        "frozen path changed (R100): src/c.py -> src/d.py", "frozen path changed (T): src/e.py",
        "frozen path changed (C90): a -> b"]
    sec1 = _plan().split("## 1. Purpose")[1].split("## 2. ")[0]
    flat = " ".join(sec1.split())
    assert "python scripts/phase5b_frozen_check.py --base phase5-results --head phase5b-frozen" in sec1
    for path in (*fc.FROZEN_PATHS, *fc.PHASE5B_OWN, *fc.ALLOWLIST):
        assert Path(path).name in flat, path
    assert "--diff-filter" not in sec1


def test_frozen_check_on_this_repository():
    if not rp.resolve_tag("phase5-results"):
        pytest.skip("tag phase5-results not present")
    assert fc.check("phase5-results", "HEAD") == []



def test_plan_section_46_equals_the_code():
    rows = re.findall(r"^\| (`h14b11cls` \(V3\)|`h14b32mean` \(V4\)|`h14b32cls` \(V5\)|all three) \| `([\w.]+)` \| "
                      r"`?(TBD|[0-9a-f]{64})`?", _plan(), re.M)
    assert len(rows) == 8
    got = {}
    for who, fn, h in rows:
        for c in (pb.CACHES if who == "all three" else [who.split("`")[1]]):
            got.setdefault(c, {})[fn] = h
    assert got == r5b.PHASE5B_CACHE_SHA256
    assert {f["image_metadata.csv"] for f in got.values()} == {pb.METADATA_SHA256}
    assert {f["image_sha256.csv"] for f in got.values()} == {pb.IMAGE_SHA256_CSV}


def test_plan_uses_the_two_index_call():
    import ast

    call = re.search(r"model\.forward_intermediates\((.*?)\)\n", _plan(), re.S).group(1)
    kw = {k.arg: ast.literal_eval(k.value) for k in ast.parse(f"f({call})").body[0].value.keywords if k.arg != "image"}
    assert kw == {"image_indices": pb.IMAGE_INDICES, **pb.FORWARD_KWARGS}


def test_tbd_hashes_stop_every_real_run(tmp_path, tbd, capsys):
    common = ["--results-root", str(tmp_path / "res"), "--checkpoint-root", str(tmp_path / "ck")]
    assert r5b.unfrozen_hashes()
    assert r5b.main(["--subject", "02", "--config", "V3", "--require-tag", "phase5b-go", *common]) == 1
    assert r5b.main(["--subject", "01", "--config", "V2", "--pilot", "--require-tag", "phase5b-frozen", *common]) == 1
    assert agg.main(["--phase5b-root", str(tmp_path / "res")]) == 1
    assert agg.main(["--pilot-check", str(tmp_path / "res/pilot")]) == 1
    assert capsys.readouterr().err.count("not filled in yet") == 4
    assert not (tmp_path / "res").exists()


def test_parse_config():
    assert r5b.parse_config("v4") == ("V4", "V4_h14_b32mean") and r5b.parse_config("V2_h14_b11mean")[0] == "V2"
    for bad in ("V1", "B1", "V6", "V4_h14_b31mean", ""):
        with pytest.raises(ValueError):
            r5b.parse_config(bad)


# ==============================================================================================================
# Cache builder: unchanged 5A helpers, the two-index call, pooling, gates, statistics
# ==============================================================================================================
UNCHANGED = ["read_cache_pins", "cache_constraints_text", "observed_versions", "version_problems", "check_signature",
             "activation_counts", "gelu_problems", "check_architecture", "forward_targets", "indexing_guard",
             "read_stimulus_ids", "metadata_order_problems", "id_problems", "resolve_images", "write_image_hashes",
             "load_batch", "provenance_ids", "weights_record", "b32q_provenance", "diagnostics", "write_cache_dir",
             "code_problems", "_stop_if"]


def test_the_5a_helpers_are_kept_byte_for_byte():
    for name in UNCHANGED:
        assert inspect.getsource(getattr(pb, name)) == inspect.getsource(getattr(pb5a, name)), name
    for const in ("MODEL_NAME", "PRETRAINED", "LAYER", "GUARD_BATCH", "BATCH_SIZE", "TOL_FINAL", "TOL_LAST_BLOCK",
                  "B32Q_CLIP", "H14_FORCE_QUICK_GELU", "N_PROVENANCE", "MIN_PROVENANCE_COSINE", "CACHE_FILES",
                  "FORWARD_KWARGS", "REQUIREMENTS"):
        assert getattr(pb, const) == getattr(pb5a, const), const
    from dataclasses import asdict
    assert asdict(pb.H14) == asdict(pb5a.H14) and inspect.getsource(pb.ArchSpec) == inspect.getsource(pb5a.ArchSpec)
    assert pb.H14_WEIGHTS["sha256"] in (ROOT / "docs/PHASE5_PLAN.md").read_text(encoding="utf-8")


class PooledMock(t5.MockCLIP):
    """The 5A mock plus the open_clip 4.x pooling attributes of a ViT-H-14 vision tower."""
    def __init__(self, spec=pb.H14, seed=0):
        super().__init__(spec, seed)
        self.visual.pool_type, self.visual.final_ln_after_pool = "tok", False


def _batch(n=3, seed=1):
    return torch.randn(n, 3, 224, 224, generator=torch.Generator().manual_seed(seed))


def _by_hand(model, x, upto):
    h = model.visual.tokens(x)
    for blk in model.visual.transformer.resblocks[:upto]:
        h = blk(h)
    return h


@pytest.fixture(scope="module")
def mock():
    return PooledMock().eval()


def test_two_index_call_returns_the_intended_tensors(mock):
    x = _batch()
    with torch.no_grad():
        t = pb.extract_targets(mock, x)
        h11, h32 = _by_hand(mock, x, 11), _by_hand(mock, x, 32)
        v1, v2 = pb5a.extract_targets(mock, x)                             # the frozen 5A extraction
    assert {k: tuple(v.shape) for k, v in t.items()} == {"h14b11cls": (3, 1280), "h14b32mean": (3, 1280),
                                                         "h14b32cls": (3, 1280), "b11mean": (3, 1280),
                                                         "v1_rebuilt": (3, 1024), "final": (3, 1024)}
    assert torch.equal(t["h14b11cls"], h11[:, 0]) and torch.equal(t["h14b32cls"], h32[:, 0])
    assert torch.equal(t["h14b32mean"], h32[:, 1:].mean(dim=1)) and torch.equal(t["b11mean"], h11[:, 1:].mean(dim=1))
    assert not torch.allclose(t["h14b32mean"], h32.mean(dim=1), atol=1e-4)  # the class token is excluded
    assert torch.equal(t["b11mean"], v2) and torch.equal(t["final"], v1)   # G1 / G2 references, rebuilt
    assert torch.allclose(t["v1_rebuilt"], v1, atol=1e-5)
    assert pb.two_index_guard(mock, x)["pass"] and pb.indexing_guard(mock, x)["pass"]


class _SwapsIndices(PooledMock):
    """A multi-index call that returns the blocks in the wrong order."""
    def forward_intermediates(self, image=None, image_indices=None, **kw):
        out = super().forward_intermediates(image=image, image_indices=image_indices, **kw)
        if isinstance(image_indices, list) and len(image_indices) > 1:
            for k in ("image_intermediates", "image_intermediates_prefix"):
                out[k] = out[k][::-1]
        return out


class _OneIndex(PooledMock):
    def forward_intermediates(self, image=None, image_indices=None, **kw):
        out = super().forward_intermediates(image=image, image_indices=image_indices, **kw)
        return {**out, "image_intermediates": out["image_intermediates"][:1]}


def test_two_index_guard_and_shape_checks_catch_wrong_calls():
    x = _batch(2)
    with pytest.raises(pb.CacheBuildError, match="two-index guard failed"):
        pb.two_index_guard(_SwapsIndices().eval(), x)
    with pytest.raises(pb.CacheBuildError, match="need 2 entries"):
        pb.forward_targets_5b(_OneIndex().eval(), x)


def test_pooling_record(mock):
    assert pb.pooling_record(mock, "4.3.0") == {"pool_type": "tok", "attn_pool": None, "final_ln_after_pool": False,
                                                "open_clip_version": "4.3.0", "pass": True}
    for attr, value in (("pool_type", "avg"), ("final_ln_after_pool", True), ("attn_pool", nn.Identity())):
        m = PooledMock()
        setattr(m.visual, attr, value)
        with pytest.raises(pb.CacheBuildError, match="not class-token pooling"):
            pb.pooling_record(m)
    with pytest.raises(pb.CacheBuildError, match="pool_type"):              # the 5A mock has no pool_type at all
        pb.pooling_record(t5.MockCLIP())


def test_equivalence_gate_rule():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(50, 1280)).astype(np.float32)
    same = pb.equivalence_gate(ref.copy(), ref)
    assert same["pass"] and same["max_abs_diff"] == 0.0 and same["min_row_cosine"] == pytest.approx(1.0)
    assert same["tolerance_abs"] == 1e-4 and same["n_rows"] == 50 and same["n_rows_below"] == 0
    assert pb.equivalence_gate(ref + 5e-5, ref)["pass"]                     # rounding-sized: passes
    bumped = ref.copy()
    bumped[3, 7] += 2e-4
    assert not pb.equivalence_gate(bumped, ref)["pass"]                     # over the absolute bound
    big = ref * 1e3                                                         # max|ref| ~ 4.6e3: bound 1e-5 * max|ref|
    r = pb.equivalence_gate(big + 2e-2, big)
    assert r["pass"] and r["tolerance_abs"] == pytest.approx(1e-5 * np.abs(big).max())
    assert not pb.equivalence_gate(big + 0.1, big)["pass"]
    swapped = pb.equivalence_gate(ref[[1, 0, *range(2, 50)]], ref)          # an order shift: cosine fails
    assert not swapped["pass"] and swapped["n_rows_below"] == 2
    nan = ref.copy()
    nan[5, 0] = np.nan
    assert not pb.equivalence_gate(nan, ref)["pass"]
    assert not pb.equivalence_gate(ref[:, :1024], ref)["pass"]


def test_activation_stats():
    x = np.array([[3, -4], [0, 0], [1, 0]], dtype=np.float32)
    assert pb.activation_stats(x) == {"n_rows": 3, "min": -4.0, "max": 3.0, "mean_abs": pytest.approx(8 / 6),
                                      "mean_row_l2_norm": pytest.approx(2.0)}


# ==============================================================================================================
# Cache builder end to end with a fake open_clip (the 5A mocks), and its stops
# ==============================================================================================================
@pytest.fixture
def build5b(tmp_path, monkeypatch):
    """34 fake stimuli, a small b32q, and h14final / h14b11mean built by the frozen 5A extraction from the same mock."""
    from PIL import Image

    ids, stim, files = t5._ids(31, 3), tmp_path / "stimuli", []
    rng, rows = np.random.default_rng(0), ["stimulus_id\tfilename\tdescription"]
    for i, s in enumerate(ids):
        folder = stim / ("test_images" if "test" in s else "training_images_full") / f"c{i}"
        folder.mkdir(parents=True)
        files.append(folder / f"im{i}.png")
        Image.fromarray(rng.integers(0, 255, (40, 50, 3), dtype=np.uint8)).save(files[-1])
        rows.append(f'{s}\tnone/{i}.jpg\tx; concept "c{i}"; original filename "im{i}.png"')
    (stim / "stimuli.tsv").write_text("\n".join(rows) + "\n")
    weights = tmp_path / "hf" / "snapshots" / "rev123" / "w.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    monkeypatch.setattr(rp, "git_state", lambda *a: {"commit": SHA, "dirty": False})
    monkeypatch.setattr(rp, "check_visual_cache", lambda d: ({"image_features.npz": "x"}, []))
    original = pb.id_problems
    monkeypatch.setattr(pb, "id_problems", lambda i: original(i, 31, 3))
    pins = {"torch": rp.read_pins(pb.REQUIREMENTS)["assert"]["torch"], "torchvision": "0.26.0+cu130"}
    monkeypatch.setattr(pb, "observed_versions", lambda: {**pins, **pb.read_cache_pins(), "timm": "1.0.31"})
    rp.write_json(tmp_path / "before.json", {**pins, "timm": "1.0.20"})
    monkeypatch.setattr(pb, "N_PROVENANCE", 16)
    monkeypatch.setattr(pb, "H14_WEIGHTS", {"file": "w.safetensors", "size_bytes": 7,
                                            "sha256": hashlib.sha256(b"weights").hexdigest(), "hf_revision": "rev123"})
    b32q = t5._b32q(tmp_path / "b32q", ids)
    with torch.no_grad():
        batch = pb.load_batch(files, t5._fake_preprocess, "cpu")
        clip = t5.MockB32(True).encode_image(batch).numpy()
        model = PooledMock().eval()                                        # batches of 32, as the 5A build
        parts = [pb5a.extract_targets(model, batch[i:i + pb.BATCH_SIZE]) for i in range(0, len(batch), pb.BATCH_SIZE)]
        v1, v2 = (torch.cat([p[k] for p in parts]).numpy() for k in (0, 1))
    t5._set_b32q(b32q, clip)
    refs = {}
    for name, arr in (("h14final", v1), ("h14b11mean", v2)):
        refs[name] = tmp_path / name
        refs[name].mkdir()
        np.savez_compressed(refs[name] / "image_features.npz", dinov2=np.zeros((len(ids), 384), np.float32), clip=arr)
    monkeypatch.setattr(pb, "reference_problems", lambda a: [])            # their 5A hashes are faked: tested below
    pb.write_image_hashes(ids, files, stim, tmp_path / "img.csv")
    monkeypatch.setattr(pb, "IMAGE_SHA256_CSV", rp.sha256_file(tmp_path / "img.csv"))
    monkeypatch.setattr(pb, "METADATA_SHA256", rp.sha256_file(b32q / "image_metadata.csv"))
    calls = []
    monkeypatch.setitem(sys.modules, "open_clip", t5._fake_open_clip(calls, PooledMock, weights=weights))
    return SimpleNamespace(ids=ids, files=files, b32q=b32q, refs=refs, v1=v1, v2=v2, calls=calls,
                           args=argparse.Namespace(b32q_dir=str(b32q), stimuli_dir=str(stim), out_root=str(tmp_path / "out"),
                                                   h14final_dir=str(refs["h14final"]), h14b11mean_dir=str(refs["h14b11mean"]),
                                                   commit_sha=SHA, kaggle_account=ACCOUNT,
                                                   preinstalled_json=str(tmp_path / "before.json"), device="cpu"))


def test_build_end_to_end_with_a_fake_open_clip(build5b, capsys):
    b, a = build5b, build5b.args
    hashes = pb.build(a)
    assert [c for c in b.calls if c[0] == "create"] == [("create", "ViT-B-32", "openai", "fp32", True),
                                                        ("create", "ViT-H-14", "laion2b_s32b_b79k", "fp32", False)]
    out = Path(a.out_root)
    with torch.no_grad():
        batch = pb.load_batch(b.files, t5._fake_preprocess, "cpu")
        h11, h32 = _by_hand(PooledMock().eval(), batch, 11), _by_hand(PooledMock().eval(), batch, 32)
    want = {"h14b11cls": h11[:, 0], "h14b32mean": h32[:, 1:].mean(dim=1), "h14b32cls": h32[:, 0]}
    for name, spec in pb.CACHES.items():
        assert pb.cache_dir_problems(out / name, name, b.b32q) == []
        assert hashes[name] == {fn: rp.sha256_file(out / name / fn) for fn in pb.CACHE_FILES}
        with np.load(out / name / "image_features.npz") as z:
            assert z["clip"].shape == (34, 1280) and np.array_equal(z["clip"], want[name].numpy())
        info = rp.read_json(out / name / "cache_info.json")
        assert info["config_id"] == spec["config_id"] and info["label"] == spec["label"]
        assert info["block_number"] == spec["block_index"] + 1 and info["schema"] == "neurovision-phase5b-cache/1"
        g = info["gates"]
        assert g["G1"]["pass"] and g["G1"]["max_abs_diff"] == 0.0 and g["G1"]["min_row_cosine"] == pytest.approx(1.0)
        assert g["G2"]["pass"] and g["G2"]["max_abs_diff"] <= 1e-5 and g["G2"]["reported_image_features_vs_h14final"]["max_abs_diff"] == 0.0
        assert g["G3"]["pass"] and g["G3"]["two_index_guard"]["pass"] and info["pooling_check"]["open_clip_version"] == "4.3.0"
        assert set(info["activation_stats"]) == {"n_rows", "min", "max", "mean_abs", "mean_row_l2_norm"}
        assert info["activation_stats"]["n_rows"] == 34
        assert info["forward_call"]["image_indices"] == [10, 31] and info["code_commit"] == SHA
    gates = rp.read_json(out / "phase5b_gates.json")
    assert set(gates["gates"]) == {"G1", "G2", "G3", "G4"} and all(gates["gates"][g]["pass"] for g in gates["gates"])
    assert gates["kaggle_account"] == ACCOUNT
    assert rp.read_json(out / "phase5b_cache_hashes.json")["sha256"] == hashes
    assert not (out / "image_sha256.csv").exists() and not (out / "phase5b_gates_FAILED.json").exists()
    printed = capsys.readouterr().out
    assert "pooling re-checked" in printed and "gates G1-G4 PASS" in printed and "git add -f" in printed
    with pytest.raises(pb.CacheBuildError, match="never overwritten"):
        pb.build(a)


@pytest.mark.parametrize("ref,gate", [("h14b11mean", "G1"), ("h14final", "G2")])
def test_build_stops_on_a_gate_failure_and_writes_no_cache(build5b, ref, gate):
    arr = build5b.v2.copy() if ref == "h14b11mean" else build5b.v1.copy()
    arr[[4, 5]] = arr[[5, 4]]                                               # two rows swapped
    np.savez_compressed(build5b.refs[ref] / "image_features.npz", dinov2=np.zeros((34, 384), np.float32), clip=arr)
    assert pb.main([f"--{k.replace('_', '-')}={v}" for k, v in vars(build5b.args).items()]) == 1
    out = Path(build5b.args.out_root)
    assert not any((out / n).exists() for n in pb.CACHES) and not (out / "image_sha256.csv").exists()
    assert rp.read_json(out / "phase5b_gates_FAILED.json")["kaggle_account"] == ACCOUNT
    failed = rp.read_json(out / "phase5b_gates_FAILED.json")["gates"]
    assert failed[gate]["pass"] is False and failed[gate]["n_rows_below"] == 2
    assert failed["G1" if gate == "G2" else "G2"]["pass"] is True


def test_build_stops_before_any_model_on_wrong_inputs(build5b, monkeypatch):
    b = build5b
    monkeypatch.setattr(pb, "IMAGE_SHA256_CSV", "0" * 64)                   # G3: image_sha256.csv differs from 5A
    with pytest.raises(pb.CacheBuildError, match="G3 inputs"):
        pb.build(b.args)
    assert b.calls == []
    monkeypatch.setattr(pb, "reference_problems", lambda a: ["h14final/image_features.npz: sha256 x != y"])
    with pytest.raises(pb.CacheBuildError, match="5A reference caches"):
        pb.build(b.args)
    assert b.calls == [] and not any((Path(b.args.out_root) / n).exists() for n in pb.CACHES)


@pytest.mark.parametrize("account", [None, "", "TBD", "has space"])
def test_build_needs_the_kaggle_account(build5b, account):
    build5b.args.kaggle_account = account
    with pytest.raises(pb.CacheBuildError, match="KAGGLE_ACCOUNT"):
        pb.build(build5b.args)
    assert build5b.calls == [] and not Path(build5b.args.out_root).exists()
    argv = [f"--{k.replace('_', '-')}={v}" for k, v in vars(build5b.args).items() if k != "kaggle_account"]
    with pytest.raises(SystemExit):                                        # --kaggle-account is a required argument
        pb.main(argv)


def test_build_stops_on_other_weights(build5b, monkeypatch):
    monkeypatch.setattr(pb, "H14_WEIGHTS", {**pb.H14_WEIGHTS, "sha256": "0" * 64})
    with pytest.raises(pb.CacheBuildError, match="the 5A file"):
        pb.build(build5b.args)
    assert ("create", "ViT-H-14", "laion2b_s32b_b79k", "fp32", False) not in build5b.calls


def test_reference_problems_use_the_5a_hashes(tmp_path):
    a = argparse.Namespace(h14b11mean_dir=str(tmp_path / "x"), h14final_dir=str(tmp_path / "y"))
    bad = pb.reference_problems(a)
    assert len(bad) == 8 and any(r5.PHASE5_CACHE_SHA256["h14final"]["image_features.npz"] in p for p in bad)


# ==============================================================================================================
# The tiny-ViT smoke test on the installed open_clip (its own VisionTransformer, ViT-H-14 geometry, width 64)
# ==============================================================================================================
def test_smoke_tiny_vit_on_the_installed_open_clip(tmp_path):
    if importlib.util.find_spec("open_clip") is None:
        pytest.skip("open_clip is not installed (subject-run environment)")
    out = tmp_path / "smoke.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/phase5b_smoke_tiny_vit.py"), "--allow-torchvision-stub",
                        "--json-out", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads(out.read_text())
    assert res["pass"] and len(res["checks"]) == 17 and res["model"]["vision_cfg"]["layers"] == 32
    assert res["checks"]["B32-CLS_ln_post_proj_equals_encode_image_exactly"]["max_abs_diff_vs_encode_image"] == 0.0


# ==============================================================================================================
# Run wrapper: layout, resume, the pilot, the parameter check on the logged line
# ==============================================================================================================
def _fake_runner(calls, params=r5b.EXPECTED_PARAMS, clip_dim=1280):
    """What run_training writes, including its 'params=' log line."""
    def run(cfg, synthetic):
        name = cfg["training"]["run_name"]
        calls.append((cfg["dataset"]["subject"], name))
        lg = logging.getLogger("neurovision.train")
        lg.setLevel(logging.INFO)
        lg.info(f"Encoder=conformer | params={params:,} | device=cpu | train_trials=1 | val_trials=1 | "
                "adversarial=False | mvnn=True")
        cfg["vision"]["clip_dim"] = clip_dim
        ck, res = Path(cfg["training"]["checkpoint_dir"]) / name, Path(cfg["retrieval"]["results_dir"]) / name
        ck.mkdir(parents=True)
        res.mkdir(parents=True, exist_ok=True)
        (ck / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        (ck / "best.pt").write_bytes(name.encode())
        (ck / "history.csv").write_text("epoch,val_n_trials\n1,3360\n")
        rp.write_json(res / "test_metrics.json", t4._test_metrics(name, best_epoch=1))
        rp.write_json(res / "provenance.json", {"seeds": {"training_seed": cfg["seed"]}})
        return {"best_score": 0.12, "history": [{"epoch": 1}]}
    return run


def _exec(tmp_path, subject, cid, calls, **kw):
    kw = {"synthetic": True, "allow_dirty": True, "runner": _fake_runner(calls), "embeddings_dir": tmp_path / "emb", **kw}
    return r5b.execute_run(subject, cid, results_root=tmp_path / "res", checkpoint_root=tmp_path / "ck",
                           processed_dir=tmp_path / "proc", **kw)


def test_execute_run_layout_resume_pilot_and_params(tmp_path, tbd, capsys):
    calls = []
    assert _exec(tmp_path, "sub-01", "V3", calls)["status"] == "ok"
    d = tmp_path / "res/sub-01/V3_h14_b11cls_s42"
    rec = rp.read_json(d / "run_record.json")
    assert rec["schema"] == "neurovision-phase5b-run-record/1" and rec["trainable_params"] == 4_534_545
    assert rec["clip_dim"] == 1280 and rec["visual_cache"] == "h14b11cls"
    assert rec["config_file"] == "configs/phase5b/V3_h14_b11cls.yaml"
    assert rec["config_file_sha256"] == rp.sha256_file(ROOT / rec["config_file"])
    assert "sub-01 V3: 4,534,545 trainable parameters (startup check)" in capsys.readouterr().out
    assert _exec(tmp_path, "sub-01", "V3", calls)["status"] == "skipped" and len(calls) == 1
    assert _exec(tmp_path, "sub-01", "V2", calls, pilot=True)["status"] == "ok"
    assert (tmp_path / "res/pilot/sub-01/V2_h14_b11mean_s42").is_dir()
    assert r5b.status_grid(tmp_path / "res", tmp_path / "ck", ["sub-01"]) == {"sub-01": {"V3": "ok", "V4": "missing",
                                                                                         "V5": "missing"}}
    assert r5b.status_grid(tmp_path / "res", tmp_path / "ck", ["sub-01"], pilot=True) == {"sub-01": {"V2": "ok"}}
    for args, kw in ((("sub-01", "V2"), {}), (("sub-01", "V3"), {"pilot": True}), (("sub-02", "V2"), {"pilot": True})):
        with pytest.raises(r5b.Phase5bError, match="pilot"):
            _exec(tmp_path, *args, calls, **kw)
    out = _exec(tmp_path, "sub-03", "V4", calls, runner=_fake_runner(calls, params=4_402_961))
    assert out["status"] == "failed" and "params=[4402961]" in out["error"]
    assert not (tmp_path / "res/sub-03/V4_h14_b32mean_s42").exists()
    out = _exec(tmp_path, "sub-04", "V5", calls, runner=_fake_runner(calls, clip_dim=1024))
    assert out["status"] == "failed" and "vision.clip_dim = 1024" in out["error"]


def test_kaggle_account_rule():
    assert pb.KAGGLE_ACCOUNT_RE == r5b.KAGGLE_ACCOUNT_RE
    for ok in ("sainikshithreddy", "rajojisaranya", "csrinidhi", "dilipili", "sarampallivamshith"):
        assert r5b.check_kaggle_account(ok) == ok
    for bad in (None, "", " ", "TBD", "ab", "Sai Nikshith", "user@example.com"):
        with pytest.raises(r5b.Phase5bError, match="KAGGLE_ACCOUNT"):
            r5b.check_kaggle_account(bad)


def test_a_finished_run_needs_its_best_pt(tmp_path, tbd):
    """Plan section 14 (a): run_phase4.validate_run accepts a missing best.pt; the 5B check does not."""
    calls = []
    assert _exec(tmp_path, "sub-01", "V3", calls, kaggle_account=ACCOUNT)["status"] == "ok"
    run, ck = tmp_path / "res/sub-01/V3_h14_b11cls_s42", tmp_path / "ck/sub-01/V3_h14_b11cls_s42"
    assert rp.read_json(run / "run_record.json")["kaggle_account"] == ACCOUNT
    assert r5b.validate_run(run, "sub-01", r5b.VARIANTS["V3"], ck) == []
    assert r5b.restored_subject_problems(tmp_path / "res", tmp_path / "ck", "sub-01") == []
    (ck / "best.pt").rename(tmp_path / "best.pt")                           # restored without its checkpoint
    assert rp.validate_run(run, "sub-01", r5b.VARIANTS["V3"], r5b.SEED, ck) == []
    assert r5b.validate_run(run, "sub-01", r5b.VARIANTS["V3"], ck) == [f"best.pt missing in {ck}"]
    assert r5b.status_grid(tmp_path / "res", tmp_path / "ck", ["sub-01"])["sub-01"]["V3"] == "invalid"
    assert r5b.restored_subject_problems(tmp_path / "res", tmp_path / "ck", "sub-01") == ["sub-01 V3: invalid"]
    (ck / "best.pt").write_bytes(b"another checkpoint")                     # present, but not the recorded one
    assert r5b.status_grid(tmp_path / "res", tmp_path / "ck", ["sub-01"])["sub-01"]["V3"] == "invalid"
    assert _exec(tmp_path, "sub-01", "V3", calls)["status"] == "ok" and len(calls) == 2     # not skipped: rerun
    assert any((tmp_path / "res/sub-01/.invalid").iterdir())
    rec = rp.read_json(run / "run_record.json")
    rp.write_json(run / "run_record.json", {**rec, "synthetic": False, "kaggle_account": None})
    assert r5b.validate_run(run, "sub-01", r5b.VARIANTS["V3"], ck) == ["run_record kaggle_account=None"]


@pytest.fixture
def real_run(tmp_path, monkeypatch, frozen):
    """Everything a real Kaggle run needs, faked; V3's cache files have the section 4.6 hashes."""
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    tags = {"phase5b-frozen": SHA, "phase5b-go": SHA}
    state = {"commit": SHA, "dirty": False, "tags_at_head": sorted(tags)}
    monkeypatch.setattr(rp, "resolve_tag", tags.get)
    monkeypatch.setattr(rp, "git_state", lambda tag=None: {**state, "tag": tag, "tag_commit": tags.get(tag)})
    monkeypatch.setattr(rp, "observed_environment", t4._pinned_env)
    emb, proc = tmp_path / "emb", tmp_path / "proc"
    emb.mkdir()
    proc.mkdir()
    for fn in frozen["h14b11cls"]:
        (emb / fn).write_bytes(fn.encode())
        frozen["h14b11cls"][fn] = rp.sha256_file(emb / fn)
    for n in t5.prep.processed_names("sub-02", "ses-01"):
        (proc / n).write_bytes(n.encode())
    man = {"subject": "sub-02", "status": "ok", "processed_files": t5.prep.processed_file_records(proc, "sub-02"),
           "val_concepts_sha256": r5b.VAL_CONCEPTS_SHA256}
    rp.write_json(tmp_path / "res/sub-02/preprocessing_manifest.json", man)
    return SimpleNamespace(tags=tags, state=state, emb=emb)


def test_real_run_guards(tmp_path, real_run):
    calls = []

    def go(**kw):
        return _exec(tmp_path, "sub-02", "V3", calls, **{"synthetic": False, "allow_dirty": False,
                                                         "require_tag": "phase5b-go", "kaggle_account": ACCOUNT, **kw})

    for account in (None, "", "TBD", "Sai Nikshith"):                       # required, checked before any I/O
        with pytest.raises(r5b.Phase5bError, match="KAGGLE_ACCOUNT"):
            go(kaggle_account=account)
    assert calls == [] and not (tmp_path / "res/sub-02/attempts.csv").exists()

    for needle, kw in (("--require-tag", {"require_tag": None}), ("--require-tag", {"require_tag": "phase5-go"}),
                       ("--require-tag", {"require_tag": "phase5b-frozen"})):
        out = go(**kw)
        assert out["status"] == "failed" and needle in out["error"] and calls == []
    real_run.tags["phase5b-go"] = None                                     # the pilot has not passed yet
    assert "phase5b-go" in go()["error"]
    real_run.tags["phase5b-go"] = SHA
    (real_run.emb / "image_sha256.csv").write_bytes(b"tampered")
    assert "h14b11cls/image_sha256.csv" in go()["error"] and calls == []
    (real_run.emb / "image_sha256.csv").write_bytes(b"image_sha256.csv")
    out = go()
    assert out["status"] == "ok" and out["record"]["git_tag"] == "phase5b-go" and out["record"]["kaggle_account"] == ACCOUNT
    assert rp.read_json(tmp_path / "res/sub-02/V3_h14_b11cls_s42/run_record.json")["kaggle_account"] == ACCOUNT
    assert out["record"]["visual_feature_cache_sha256"] == r5b.PHASE5B_CACHE_SHA256["h14b11cls"]


# ==============================================================================================================
# Aggregator: statistics (imported from 5A), the 10 x 3 matrix, the pilot gate
# ==============================================================================================================
def test_aggregator_reuses_the_5a_statistics_by_import():
    src = (ROOT / "scripts/phase5b_aggregate.py").read_text(encoding="utf-8")
    for fn in ("sign_flip_p", "wilcoxon_pratt", "bca_ci", "paired_test", "holm", "_signs"):
        assert f"def {fn}(" not in src, fn
    assert agg.deltas is agg5.deltas and agg.reading is agg5.reading
    assert [c[:3] for c in agg.CONTRASTS] == [("V2", "V4", "P1"), ("V2", "V3", "P2"), ("V5", "V1", "P3")]
    assert agg.D1[:3] == ("V4", "V5", "D1") and agg.INTERACTION == "(V2 - V3) - (V4 - V5)"
    assert len(agg.METRICS) == 12 and agg.METRICS[0] == "sig_avg_r1"
    assert (agg.N_BOOT, agg.BOOT_SEED, agg.ALPHA) == (20000, 1, 0.05)


def _values(seed=0):
    """value[metric][subject][config] with known structure: V2 = b + 4, V3 = b + 1, V4 = b + 2, V5 = b + 0.5 (+ noise)."""
    rng = np.random.default_rng(seed)
    value = {}
    for m in [*agg.METRICS, "best_val_mrr"]:
        value[m] = {}
        for s in rp.ALL_SUBJECTS:
            base = rng.normal(30, 5)
            value[m][s] = {c: round(base + off + rng.normal(0, 0.5), 1) for c, off in
                           (("V1", 0.0), ("V2", 4.0), ("V3", 1.0), ("V4", 2.0), ("V5", 0.5))}
    return value


def test_contrasts_robustness_and_descriptives_on_synthetic_values():
    value = _values()
    tests = agg.run_contrasts(value)
    assert [r["contrast_id"] for r in tests] == ["P1", "P2", "P3"] and all(r["metric"] == "sig_avg_r1" for r in tests)
    for r, (a, b, _, _) in zip(tests, agg.CONTRASTS):
        d = agg5.deltas(value["sig_avg_r1"], a, b)
        assert r["mean_delta"] == pytest.approx(np.mean(d)) and r == {**r, **agg4.paired_test(d)}
    assert [r["p_holm"] for r in tests] == agg4.holm([r["p"] for r in tests])
    assert tests[0]["mean_delta"] == pytest.approx(2.0, abs=0.6) and tests[1]["mean_delta"] == pytest.approx(3.0, abs=0.6)
    rob = agg.run_robustness(value)
    for r, (a, b, _, _) in zip(rob, agg.CONTRASTS):
        d = agg5.deltas(value["sig_avg_r1"], a, b)
        assert r["p_sign_flip"] == agg5.sign_flip_p(d) and r["p_wilcoxon_pratt"] == agg5.wilcoxon_pratt(d)["p"]
        assert (r["bca_ci_low"], r["bca_ci_high"]) == agg5.bca_ci(d)
    assert [r["p_sign_flip_holm"] for r in rob] == agg4.holm([r["p_sign_flip"] for r in rob])
    ix = agg.interaction(value["sig_avg_r1"])
    for i, s in enumerate(rp.ALL_SUBJECTS):
        v = value["sig_avg_r1"][s]
        assert ix[i] == pytest.approx((v["V2"] - v["V3"]) - (v["V4"] - v["V5"]))
    desc = agg.descriptive(value)
    assert len(desc) == 13 * 5 and {r["contrast_id"] for r in desc} == {"P1", "P2", "P3", "D1", "IX"}
    assert all("p" not in r for r in desc)
    exact = {s: {"V2": 4.0, "V3": 1.0, "V4": 2.0, "V5": 0.5} for s in rp.ALL_SUBJECTS}
    assert agg.interaction(exact) == [1.5] * 10                             # (4 - 1) - (2 - 0.5)


def _run(root, sub, cid, r1, *, pilot=False, tag="phase5b-go", val=0.125, tm=None, params=r5b.EXPECTED_PARAMS):
    """One finished run as run_phase5b.py leaves it on Kaggle."""
    subj = root / ("pilot" if pilot else "") / sub
    man = rp.read_json(subj / "preprocessing_manifest.json")
    name, want, h3 = r5b.run_name_of(cid), r5b.expected_cache_sha256(cid), rp.phase3_hashes()
    cfg = _cfg(r5b, sub, cid)[0].to_dict()
    cfg["vision"]["clip_dim"], cfg["eeg_model"]["ch_names"] = 1280, list(EXPECTED_63_CHANNELS)
    d = subj / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "history.csv").write_text("epoch,val_n_trials\n1,3360\n")
    (d / "run.log").write_text(f"[x] [INFO] [neurovision.train]: Encoder=conformer | params={params:,} | device=cuda | x\n")
    if tm is None:
        tm = t4._test_metrics(name, r1, best_val=val)
        tm["metrics"]["n_trials"] = 16224
    rp.write_json(d / "test_metrics.json", tm)
    rp.write_json(d / "provenance.json", {
        "git_commit": SHA, "git_dirty": False, "seeds": {"training_seed": 42},
        "hashes": {**{k: h3[k] for k in ("eval_retrieval_py", "eval_signal_averaged_py")},
                   "visual_feature_cache": {fn: {"sha256": s} for fn, s in want.items() if fn != "image_sha256.csv"},
                   "dataset_manifests": {r["name"]: {"sha256": r["sha256"]} for r in man["processed_files"]
                                         if r["name"].endswith("_meta.csv")}}})
    spec = r5b.SPECS[cid]["path"]
    rp.write_json(d / "run_record.json", {
        "status": "ok", "subject": sub, "variant": r5b.VARIANTS[cid], "config_id": cid, "seed": 42, "run_name": name,
        "git_commit": SHA, "git_dirty": False, "git_tag": tag, "kaggle_run_type": "Batch", "synthetic": False,
        "pilot": pilot, "environment": t4._pinned_env(), "best_pt_sha256": "b" * 64, "visual_feature_cache_sha256": want,
        "trainable_params": params, "config_file": spec, "config_file_sha256": rp.sha256_file(ROOT / spec),
        "kaggle_account": "rajojisaranya"})


@pytest.fixture
def tree(tmp_path, monkeypatch, frozen):
    monkeypatch.setattr(rp, "resolve_tag", {"phase5b-frozen": SHA, "phase5b-go": SHA}.get)
    monkeypatch.setattr(agg, "comparator_problems", lambda: [])            # its own test below needs the tag
    root, rng = tmp_path / "phase5b", np.random.default_rng(0)
    rp.write_json(root / "pilot/pilot_report.json", {"pass": True, "sha": SHA})
    for sub in rp.ALL_SUBJECTS:
        rp.write_json(root / sub / "preprocessing_manifest.json", t4._fake_manifest(sub, r5b.VAL_CONCEPTS_SHA256))
        base = rng.normal(0.30, 0.04)
        for cid, gain in (("V3", -0.02), ("V4", 0.01), ("V5", -0.04)):
            _run(root, sub, cid, round((base + gain + rng.normal(0, 0.01)) * 200) / 200)
    return root


def test_aggregate_pass(tree):
    pytest.importorskip("matplotlib")
    out = tree / "summary"
    assert agg.main(["--phase5b-root", str(tree)]) == 0
    report = (out / "validation_report.txt").read_text()
    assert "STATUS: PASS" in report and "30 expected, 30 present" in report
    master = pd.read_csv(out / "phase5b_master_runs.csv")
    assert len(master) == 50 and list(master["config_id"][:5]) == agg.CONFIGS
    p5 = pd.read_csv(agg.P5_MASTER)
    p5 = p5[p5["config_id"].isin(["V1", "V2"])].set_index(["subject", "config_id"]).sort_index()
    mine = master[master["config_id"].isin(["V1", "V2"])].set_index(["subject", "config_id"]).sort_index()
    for f in [*agg.MASTER_FIELDS, "best_epoch", "ckpt_sha256"]:            # comparators copied unchanged
        assert list(mine[f]) == list(p5[f]), f
    tests = pd.read_csv(out / "contrasts.csv")
    assert list(tests["contrast_id"]) == ["P1", "P2", "P3"] and list(tests["contrast"]) == ["V2 - V4", "V2 - V3", "V5 - V1"]
    assert len(pd.read_csv(out / "robustness.csv")) == 3 and len(pd.read_csv(out / "descriptive_deltas.csv")) == 65
    assert len(pd.read_csv(out / "interaction_per_subject.csv")) == 10
    assert len(pd.read_csv(out / "phase5b_repeat_curve.csv")) == 50 * len(rp.K_CURVE)
    summary = (out / "summary.md").read_text()
    assert agg.P3_WORDING in summary and ("no evidence of a difference" in summary or "consistent with" in summary)
    assert (out / "paired_sig_avg_r1.png").is_file() and (out / "paired_sig_avg_r1.pdf").is_file()


def _edit(path, fn):
    if path.suffix == ".json":
        rp.write_json(path, fn(rp.read_json(path)))
    else:
        path.write_text(fn(path.read_text()))


@pytest.mark.parametrize("rel,edit,needle", [
    ("sub-03/V4_h14_b32mean_s42/run.log", lambda t: t.replace("4,534,545", "4,402,961"), "run.log params=[4402961]"),
    ("sub-03/V4_h14_b32mean_s42/run_record.json", lambda r: {**r, "trainable_params": 4402961}, "trainable_params=4402961"),
    ("sub-03/V4_h14_b32mean_s42/run_record.json", lambda r: {**r, "config_file_sha256": "0" * 64}, "config file"),
    ("sub-03/V4_h14_b32mean_s42/run_record.json", lambda r: {**r, "visual_feature_cache_sha256": {}}, "section 4.6"),
    ("sub-03/V4_h14_b32mean_s42/run_record.json", lambda r: {**r, "git_tag": "phase5-go"}, "checked out as tag"),
    ("sub-03/V4_h14_b32mean_s42/run_record.json", lambda r: {**r, "kaggle_account": ""}, "kaggle_account=''"),
    ("sub-03/V4_h14_b32mean_s42/run_record.json", lambda r: {k: v for k, v in r.items() if k != "kaggle_account"},
     "kaggle_account=None"),
    ("sub-05/preprocessing_manifest.json", lambda m: {**m, "val_concepts_sha256": "0" * 64}, "validation-concept"),
    ("pilot/pilot_report.json", lambda p: {**p, "pass": False}, "pilot"),
])
def test_aggregate_refuses_on_integrity_failures(tree, rel, edit, needle):
    _edit(tree / rel, edit)
    assert agg.main(["--phase5b-root", str(tree)]) == 1
    report = (tree / "summary/validation_report.txt").read_text()
    assert "STATUS: FAIL" in report and needle in report, report
    assert not (tree / "summary/contrasts.csv").exists()


def test_aggregate_refuses_other_run_folders_and_an_incomplete_matrix(tree):
    (tree / "sub-02/V4_h14_b31mean_s42").mkdir()
    assert agg.main(["--phase5b-root", str(tree)]) == 1
    assert "are not Phase 5B runs" in (tree / "summary/validation_report.txt").read_text()
    (tree / "sub-02/V4_h14_b31mean_s42").rmdir()
    import shutil
    shutil.rmtree(tree / "sub-07/V5_h14_b32cls_s42")
    assert agg.main(["--phase5b-root", str(tree)]) == 2
    assert "sub-07 V5: missing" in (tree / "summary/validation_report.txt").read_text()


def test_comparators_equal_the_phase5_results_tag():
    if not rp.resolve_tag("phase5-results"):
        pytest.skip("tag phase5-results not present")
    assert agg.comparator_problems() == []
    master, curve = agg.load_comparators()
    assert len(master) == 20 and len(curve) == 20 * len(rp.K_CURVE)
    bad = agg.comparator_problems("phase5-frozen")                        # the summaries were committed later
    assert len(bad) == 2 and all("phase5-frozen None" in b for b in bad)


def _tm_equal_to_5a_sub01_v2(name):
    """test_metrics.json whose mapped metrics equal the 5A sub-01 V2 row exactly."""
    ref = agg.pilot_reference()
    tm = t4._test_metrics(name, best_epoch=int(ref["best_epoch"]), best_val=float(ref["best_val_mrr"]))
    tm["metrics"].update({"n_trials": 16224, "e2i_recall@1": float(ref["emb_avg_e2i_r1"]) / 100,
                          "trial_e2i_recall@1": float(ref["all_trials_e2i_r1"]) / 100})
    tm["signal_averaged"]["all_repeats"].update({"recall@1": float(ref["sig_avg_r1"]) / 100,
                                                 "recall@5": float(ref["sig_avg_r5"]) / 100,
                                                 "recall@10": float(ref["sig_avg_r10"]) / 100,
                                                 "mrr": float(ref["sig_avg_mrr"])})
    tm["signal_averaged"]["curve"]["1"]["recall@1"] = float(ref["one_repeat_k1_r1"]) / 100
    return tm


@pytest.fixture
def pilot_tree(tmp_path, monkeypatch, frozen):
    monkeypatch.setattr(rp, "resolve_tag", {"phase5b-frozen": SHA}.get)
    monkeypatch.setattr(agg, "cache_gate_problems", lambda root: [])      # tested on its own below
    monkeypatch.setattr(agg, "comparator_problems", lambda: [])
    pilot = tmp_path / "phase5b/pilot"
    man = t4._fake_manifest("sub-01", r5b.VAL_CONCEPTS_SHA256)
    man["counts"].update(agg4.PILOT_TRIALS)
    rp.write_json(pilot / "sub-01/preprocessing_manifest.json", man)
    return pilot


def test_pilot_gate_needs_delta_zero_on_all_9_metrics(pilot_tree):
    if not agg.P5_MASTER.is_file():
        pytest.skip("5A summary not present")
    name = r5b.PILOT_RUN_NAME
    _run(pilot_tree.parent, "sub-01", "V2", 0, pilot=True, tag="phase5b-frozen", tm=_tm_equal_to_5a_sub01_v2(name))
    assert agg.main(["--pilot-check", str(pilot_tree)]) == 0
    rep = rp.read_json(pilot_tree / "pilot_report.json")
    assert rep["pass"] and rep["sha"] == SHA
    assert any("Δ = 0 on all 9" in g["detail"] for g in rep["gates"])
    ck = rep["reported"]["best.pt SHA-256 (reported, not gated)"]
    assert "different" in ck and "805cc99e" in ck                          # reported only: the pilot still passes
    tm_path = pilot_tree / "sub-01" / name / "test_metrics.json"
    _edit(tm_path, lambda tm: {**tm, "best_val_score": tm["best_val_score"] + 1e-6})   # the smallest stored change
    assert agg.main(["--pilot-check", str(pilot_tree)]) == 1
    rep = rp.read_json(pilot_tree / "pilot_report.json")
    gate = next(g for g in rep["gates"] if g["gate"].startswith("D3"))
    assert not gate["pass"] and "best_val_mrr" in gate["detail"] and not rep["pass"]
    assert "Do not tag phase5b-go" in (pilot_tree / "pilot_report.md").read_text()


def test_pilot_gate_fails_on_the_parameter_count(pilot_tree):
    if not agg.P5_MASTER.is_file():
        pytest.skip("5A summary not present")
    _run(pilot_tree.parent, "sub-01", "V2", 0, pilot=True, tag="phase5b-frozen",
         tm=_tm_equal_to_5a_sub01_v2(r5b.PILOT_RUN_NAME), params=4_402_961)
    assert agg.main(["--pilot-check", str(pilot_tree)]) == 1
    assert "params=[4402961]" in (pilot_tree / "pilot_report.md").read_text()


def test_cache_gate(tmp_path, monkeypatch, frozen):
    ids = t5._ids(10, 2)
    root = tmp_path / "emb"                                              # no b32q/ in here: the gate does not need it
    b32q = t5._b32q(tmp_path / "b32q", ids)
    img = tmp_path / "img.csv"
    img.write_text("stimulus_id,file,size_bytes,sha256\n")
    good = {"quick_gelu": pb.QUICK_GELU, "indexing_guard": {"pass": True}, "b32q_provenance": t5.PROVENANCE_OK,
            "gates": {g: {"pass": True} for g in ("G1", "G2", "G3")}, "pooling_check": {"pass": True},
            "activation_stats": {"min": -1.0, "max": 1.0, "mean_abs": 0.5, "mean_row_l2_norm": 3.0}}
    for name in pb.CACHES:
        feats = np.random.default_rng(1).normal(size=(12, 1280)).astype(np.float32)
        pb.write_cache_dir(root / name, feats, b32q, img, {"cache": name, **good})
        frozen[name] = {fn: rp.sha256_file(root / name / fn) for fn in pb.CACHE_FILES}
    (root / "h14b11mean").mkdir()
    for fn in pb.CACHE_FILES:
        (root / "h14b11mean" / fn).write_bytes(fn.encode())
    monkeypatch.setitem(r5.PHASE5_CACHE_SHA256, "h14b11mean",
                        {fn: rp.sha256_file(root / "h14b11mean" / fn) for fn in pb.CACHE_FILES})
    monkeypatch.setattr(pb, "N_TRAIN_IMAGES", 10)
    monkeypatch.setattr(pb, "N_TEST_IMAGES", 2)
    assert agg.cache_gate_problems(root) == [] and not (root / "b32q").exists()
    info = rp.read_json(root / "h14b32cls/cache_info.json")
    rp.write_json(root / "h14b32cls/cache_info.json", {**info, "gates": {**good["gates"], "G2": {"pass": False}}})
    frozen["h14b32cls"]["cache_info.json"] = rp.sha256_file(root / "h14b32cls/cache_info.json")
    assert agg.cache_gate_problems(root) == ["h14b32cls: cache_info.json has no passed gate(s) ['G2']"]
    (root / "h14b11cls/image_features.npz").write_bytes(b"x")
    assert any("h14b11cls/image_features.npz" in p for p in agg.cache_gate_problems(root))


# ==============================================================================================================
# Notebooks
# ==============================================================================================================
def _code(name):
    nb = json.loads((ROOT / "kaggle" / name).read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_subject_notebook():
    code = _code("neurovision_phase5b.ipynb")
    assert 'FROZEN_TAG = "phase5b-frozen"' in code and 'GO_TAG = "phase5b-go"' in code
    assert 'CONFIG_ORDER = ["V3", "V4", "V5"]' in code and 'CONFIGS = ["V2"] if PILOT else CONFIG_ORDER' in code
    assert '"scripts/run_phase5b.py"' in code and '"scripts/phase5b_aggregate.py"' in code
    assert 'RESULTS = "/kaggle/working/results/phase5b"' in code and "tests/test_phase5b.py" in code
    assert "TIME_LIMIT_H = 11.0" in code and 'WORST_CASE_H = {"prepare": 1.5, "default": 1.1}' in code
    assert "r5." not in code.replace("r5b.", "") and "phase5-go" not in code and "phase5-frozen" not in code
    for cid in ("V2", "V3", "V4", "V5"):
        assert f"neurovision-{r5b.CACHE_OF[cid]}-cache" in code
    assert "b32q" not in code                                               # the pilot gate does not need it
    assert "r5b.restored_subject_problems(" in code and "invalid_restore" in code
    compile(code, "nb", "exec")


def _first_code_cell(name):
    nb = json.loads((ROOT / "kaggle" / name).read_text(encoding="utf-8"))
    return "".join(next(c for c in nb["cells"] if c["cell_type"] == "code")["source"])


@pytest.mark.parametrize("name,stored", [("neurovision_phase5b.ipynb", "every run_record.json"),
                                         ("neurovision_phase5b_cache.ipynb", "phase5b_gates.json")])
def test_notebooks_require_the_kaggle_account(name, stored):
    cell = _first_code_cell(name)
    assert re.search(r'^KAGGLE_ACCOUNT = ""  ', cell, re.M)               # at the top, no default
    assert cell.index("KAGGLE_ACCOUNT") < cell.index("# ---------------- fixed constants")
    assert f'r"{r5b.KAGGLE_ACCOUNT_RE}"' in cell and stored in cell
    with pytest.raises(RuntimeError, match="KAGGLE_ACCOUNT = ''"):          # refuses to start while empty
        exec(compile(cell, name, "exec"), {})
    exec(compile(cell.replace('KAGGLE_ACCOUNT = ""', 'KAGGLE_ACCOUNT = "csrinidhi"', 1), name, "exec"), {})
    assert '"--kaggle-account", KAGGLE_ACCOUNT' in _code(name)


def test_cache_notebook():
    code = _code("neurovision_phase5b_cache.ipynb")
    assert '"scripts/phase5b_build_cache.py"' in code and '"--h14final-dir", REF["h14final"]' in code
    assert '"--h14b11mean-dir", REF["h14b11mean"]' in code and "import phase5b_build_cache as pb" in code
    assert "scripts/phase5b_smoke_tiny_vit.py" in code and '["torchvision_stub"]' in code
    assert "phase5_build_cache.py" not in code.replace("phase5b_build_cache.py", "")
    assert 'CODE_SHA = "TBD"' in code and 'GATES_JSON.get("kaggle_account") != KAGGLE_ACCOUNT' in code
    compile(code, "nb", "exec")


# ==============================================================================================================
# Slow: 1-epoch synthetic training of V3, V4 and V5 through the wrapper (plan section 8.3)
# ==============================================================================================================
@pytest.mark.slow
@pytest.mark.parametrize("cid", NEW)
def test_synthetic_one_epoch_run_on_a_1280_cache(tmp_path, monkeypatch, tbd, cid):
    import src.data.synthetic as syn
    from src.vision.cache_embeddings import ImageFeatureCache

    original, name = syn.make_synthetic_alignment_data, r5b.CACHE_OF[cid]

    def from_disk(**kw):
        assert kw["clip_dim"] == 1280
        data = original(**{**kw, "n_train_images": 40, "n_test_images": 10})
        ids = list(data.cache.metadata_df["stimulus_id"])
        b32q, img = t5._b32q(tmp_path / "b32q", ids), tmp_path / "images.csv"
        img.write_text("")
        pb.write_cache_dir(tmp_path / name, data.cache.clip_feats, b32q, img, {"cache": name})
        data.cache = ImageFeatureCache(tmp_path / name / "image_features.npz", tmp_path / name / "image_metadata.csv")
        return data

    monkeypatch.setattr(syn, "make_synthetic_alignment_data", from_disk)
    assert r5b.main(["--subject", "02", "--config", cid, "--synthetic", "--epochs", "1", "--allow-dirty",
                     "--results-root", str(tmp_path / "res"), "--checkpoint-root", str(tmp_path / "ck")]) == 0
    run = r5b.RUN_NAMES[cid]
    rec = rp.read_json(tmp_path / "res/sub-02" / run / "run_record.json")
    assert rec["synthetic"] and rec["epochs_trained"] == 1 and rec["clip_dim"] == 1280
    assert rec["trainable_params"] == 4_534_545
    assert r5b.logged_params(tmp_path / "res/sub-02" / run / "run.log") == [4_534_545]
    ckpt = torch.load(tmp_path / "ck/sub-02" / run / "best.pt", map_location="cpu", weights_only=False)
    weights = next(v for v in ckpt.values() if isinstance(v, dict) and any(torch.is_tensor(t) for t in v.values()))
    head = [tuple(t.shape) for n, t in weights.items() if n.startswith("image_head.") and t.ndim == 2]
    assert head == [(512, 1280)]                                           # LayerNorm(1280) -> Linear(1280, 512)
