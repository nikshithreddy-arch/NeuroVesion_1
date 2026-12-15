"""
Phase 4 tests (CPU only, no real data, no network beyond 127.0.0.1).

Covers scripts/run_phase4.py, scripts/phase4_prepare_subject.py, scripts/aggregate_phase4.py,
kaggle/requirements_phase4.txt and kaggle/neurovision_phase4.ipynb:
  * subject / config parsing; requirements pins; the notebook's hard-coded gate equals the pins
  * config equivalence: all 8 variants vs the configs the Phase 3 driver (run_study) builds; the archived
    Phase 3 C0_s42 config.yaml (data-marked, needs ../1.local_archive)
  * resume validity, atomic finalize, the attempts ledger, guards (pilot rules, mixed commits, Kaggle run type)
  * metric mapping, Holm, d_z, paired t-test, LaTeX formatting; aggregator end to end (PASS / INCOMPLETE / FAIL);
    pilot gate; mapping self-test against the 24 archived Phase 3 runs (data-marked)
  * NEMAR manifest selection, git blob SHA-1, resumable download over a local HTTP server
  * resume of processed data: full verification of persisted files, restore without network, fallback to a rebuild;
    the notebook's restore cell and main loop (keep a subject's processed data until its 8 runs are complete)
  * slow: synthetic end-to-end wrapper run; fake NEMAR -> prepare -> per-session builds byte-identical to one
    multi-session build_epochs.py call (verification step 2b); resume by restore (no request), and byte-identical
    rebuilds when the persisted files are missing or corrupted
"""

from __future__ import annotations

import ast
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import aggregate_phase4 as agg  # noqa: E402
import phase4_prepare_subject as prep  # noqa: E402
import run_phase4 as rp  # noqa: E402
from src.data.channels import EXPECTED_63_CHANNELS  # noqa: E402
from src.training.ablation import run_study  # noqa: E402

ARCHIVE = ROOT.parent / "1.local_archive"
SHA = "a" * 40
NOTEBOOK = ROOT / "kaggle/neurovision_phase4.ipynb"


@pytest.fixture(autouse=True)
def _not_on_kaggle(monkeypatch):
    """Tests behave the same locally and inside the Kaggle Batch smoke-test cell."""
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)


# ==============================================================================================================
# Parsing, pins, notebook constants
# ==============================================================================================================
@pytest.mark.parametrize("s,want", [("2", "sub-02"), ("02", "sub-02"), ("sub-02", "sub-02"), ("SUB-10", "sub-10"),
                                    (1, "sub-01")])
def test_parse_subject(s, want):
    assert rp.parse_subject(s) == want


@pytest.mark.parametrize("s", ["0", "11", "sub-11", "abc", "", "sub-", "2.0"])
def test_parse_subject_rejects(s):
    with pytest.raises(ValueError):
        rp.parse_subject(s)


def test_parse_config():
    assert rp.parse_config("c0") == ("C0", "C0_conformer_anchor")
    assert rp.parse_config("D3_no_mvnn") == ("D3", "D3_no_mvnn")
    assert list(rp.CONFIG_IDS) == ["C0", "A1", "A3", "B1", "B2", "C2", "D2", "D3"]
    for bad in ("C1", "A2", "conformer", "c0_conformer_anchor"):
        with pytest.raises(ValueError):
            rp.parse_config(bad)
    assert rp.run_name_for("A1_eegnet", 42) == "A1_eegnet_s42"


def test_requirements_pins():
    pins = rp.read_pins()
    a = pins["assert"]
    assert a["python"] == "3.13"                                    # major.minor gate, patch only logged
    assert a["torch"] == "2.11.0+cu130" and a["cuda"] == "13.0" and a["gpu"] == "Tesla T4"
    assert {k: a[k] for k in ("numpy", "scipy", "pandas", "PyYAML", "mne")} == {
        "numpy": "2.1.3", "scipy": "1.16.3", "pandas": "2.3.3", "PyYAML": "6.0.3", "mne": "1.13.2"}
    assert pins["install"] == {"torch_geometric": "2.8.1"} == {"torch_geometric": a["torch_geometric"]}
    assert "mne" not in pins["install"]                             # asserted, never reinstalled
    cons = rp.constraints_text(pins)
    assert "numpy==2.1.3\n" in cons and "torch==2.11.0+cu130\n" in cons
    assert not re.search(r"^(python|cuda|gpu)==", cons, re.M)
    # the Phase 3 values in the pins equal the Phase 3 manifest
    env3 = rp.read_json(rp.PHASE3_MANIFEST)["common_environment"]
    assert env3["torch_version"] == a["torch"] and env3["cuda_version"] == a["cuda"] and env3["gpu_model"] == a["gpu"]
    assert env3["python_version"].startswith(a["python"] + ".")


def _pinned_env(python="3.13.18"):
    a = rp.read_pins()["assert"]
    return {"python": python, "python_major_minor": ".".join(python.split(".")[:2]), "torch": a["torch"],
            "cuda": a["cuda"], "cuda_available": True, "cudnn": 91000, "gpu": a["gpu"], "gpu_memory_gb": 14.6,
            "gpu_driver": "570.0", "kaggle_run_type": "Batch", "packages": {p: a[p] for p in rp.PACKAGE_PINS}}


def test_check_environment():
    pins = rp.read_pins()
    assert rp.check_environment(_pinned_env("3.13.18"), pins) == []
    assert rp.check_environment(_pinned_env("3.13.16"), pins) == []            # patch difference passes the gate
    bad = _pinned_env("3.12.3")
    bad["gpu"], bad["packages"]["mne"] = "Tesla P100-PCIE-16GB", "1.6.0"
    msgs = " | ".join(rp.check_environment(bad, pins))
    assert "python 3.12.3" in msgs and "GPU Tesla P100" in msgs and "mne 1.6.0" in msgs


def _notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_cells():
    return ["".join(c["source"]) for c in _notebook()["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_and_gate_matches_pins():
    nb = _notebook()
    assert nb["nbformat"] == 4 and nb["cells"][0]["cell_type"] == "markdown"
    intro = "".join(nb["cells"][0]["source"])
    assert "Save Version" in intro and "Save & Run All" in intro and "Never run the subjects interactively" in intro
    for src in _code_cells():
        ast.parse(src)                                              # no shell magics, every cell is Python
    consts = {}
    for node in ast.parse(_code_cells()[0]).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    a = rp.read_pins()["assert"]
    assert consts["GATE"] == {k: a[k] for k in ("python", "torch", "cuda", "gpu")}
    assert consts["CONFIG_ORDER"] == list(rp.CONFIG_IDS)
    assert consts["TIME_LIMIT_H"] == 11.0
    assert consts["WORST_CASE_H"] == {"prepare": 1.5, "A3": 2.25, "default": 1.1}
    assert consts["MIN_FREE_GB"] == {"/tmp": 20, "/kaggle/working": 10} and consts["PREPARE_FREE_GB"] == 8
    assert consts["PROCESSED_ROOT"] == "/kaggle/working/processed" and "PROCESSED" not in consts
    assert consts["PROCESSED_TMP"].startswith("/tmp/")             # training reads a local copy, as in Phase 3
    assert consts["SUBJECTS"] and all(s in rp.ALL_SUBJECTS for s in consts["SUBJECTS"])
    assert consts["FROZEN_TAG"] == "phase4-frozen" and consts["GO_TAG"] == "phase4-go"
    assert consts["REPO_URL"].removesuffix(".git") in (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    assert consts["CKPTS"].startswith("/kaggle/working/") and consts["REPO"].startswith("/tmp/")


def test_notebook_checks_run_type_before_anything_else():
    cells = _code_cells()
    pre = cells[1]
    first = pre.index("KAGGLE_KERNEL_RUN_TYPE")
    for later in ("import torch", "git", "pip", "urlopen"):
        assert pre.find(later) == -1 or pre.find(later) > first, later
    assert "Interactive session: outputs will not persist. Use Save Version -> Save & Run All." in pre
    joined = "\n".join(cells)
    assert joined.index("KAGGLE_KERNEL_RUN_TYPE") < joined.index("git\", \"clone")
    assert "amazonaws" not in joined and "s3://" not in joined      # HTTPS manifest only, no S3 fallback


def test_notebook_zip_excludes_checkpoints_and_processed_data():
    finish = _code_cells()[-1]
    assert "for top in (RESULTS, LOGS):" in finish and "CKPTS" not in finish.split("for top in")[1].split("print(")[0]
    assert "PROCESSED_ROOT" not in finish.split("for top in")[1].split("print(")[0]


def _nb_ns(tmp_path, subjects=("sub-02", "sub-03"), pilot=False, shutil_mod=shutil):
    """Cells 1 and 6 (constants, restore) executed against tmp folders; /kaggle/input -> tmp_path/input."""
    cells = _code_cells()
    ns = {"__name__": "nb"}
    exec(cells[0], ns)
    w = tmp_path / "working"
    ns.update(SUBJECTS=list(subjects), PILOT=pilot, CONFIGS=["C0"] if pilot else list(ns["CONFIG_ORDER"]),
              TAG="phase4-frozen" if pilot else "phase4-go", PHASE3_DATA=None, OUT=str(w),
              RESULTS=str(w / "results/phase4"), CKPTS=str(w / "checkpoints/phase4"), LOGS=str(w / "logs"),
              PROCESSED_ROOT=str(w / "processed"), REPO=str(ROOT), WORK=str(tmp_path / "nv"),
              RAW=str(tmp_path / "nv/raw"), EMB=str(tmp_path / "nv/emb"), PROCESSED_TMP=str(tmp_path / "nv/proc_tmp"),
              rp=rp, prep=prep, shutil=shutil_mod, subprocess=subprocess, Path=Path, glob=glob)
    os.makedirs(ns["LOGS"], exist_ok=True)
    inp = tmp_path / "input"
    inp.mkdir(exist_ok=True)
    fn = next(n for n in ast.parse(cells[4]).body if isinstance(n, ast.FunctionDef) and n.name == "find_under_input")
    src = ast.get_source_segment(cells[4], fn)
    assert '"/kaggle/input/"' in src
    exec(src.replace('"/kaggle/input/"', repr(f"{inp}/")), ns)
    exec(cells[5], ns)
    return ns


def test_notebook_restore_cell_copies_processed_data_of_its_subjects(tmp_path):
    prev = tmp_path / "input" / "notebooks" / "someone" / "nv-phase4"
    for rel, data in {"results/phase4/sub-02/preprocessing_manifest.json": b"{}",
                      "checkpoints/phase4/sub-02/C0_conformer_anchor_s42/best.pt": b"w",
                      "logs/sub-02_prepare.log": b"log",
                      "processed/sub-02/sub-02_ses-01_train_eeg.npy": b"a" * 1000,
                      "processed/sub-02/sub-02_ses-01_train_meta.csv": b"m",
                      "processed/sub-04/sub-04_ses-01_train_eeg.npy": b"b"}.items():
        (prev / rel).parent.mkdir(parents=True, exist_ok=True)
        (prev / rel).write_bytes(data)
    ns = _nb_ns(tmp_path)
    w = tmp_path / "working"
    assert ns["RESTORED_FROM"] == {"sub-02": str(prev / "processed/sub-02")}
    assert (w / "processed/sub-02/sub-02_ses-01_train_eeg.npy").read_bytes() == b"a" * 1000
    assert not (w / "processed/sub-04").exists() and not (w / "processed/sub-03").exists()   # not in SUBJECTS
    assert (w / "results/phase4/sub-02/preprocessing_manifest.json").is_file()
    assert (w / "checkpoints/phase4/sub-02/C0_conformer_anchor_s42/best.pt").is_file()
    assert ns["processed_present"]("sub-02") and not ns["processed_present"]("sub-03")
    assert str(prev / "processed/sub-02") in (w / "logs/restore.txt").read_text()

    full = SimpleNamespace(disk_usage=lambda p: SimpleNamespace(free=2**30, used=0, total=2**30),
                           copyfile=shutil.copyfile, rmtree=shutil.rmtree)
    again = tmp_path / "again"
    shutil.copytree(tmp_path / "input", again / "input")
    with pytest.raises(RuntimeError, match="do not fit"):                  # Phase4Stop
        _nb_ns(again, shutil_mod=full)
    assert not (again / "working/processed/sub-02").exists()


def _main_loop(ns, calls, fail=(), free_gb=None):
    """Executes the notebook's main loop (cell 8) with a fake subprocess.Popen: the prepare script fills the
    processed folder and writes its manifest, run_phase4.py checks it was given the verified /tmp copy and writes a
    valid run. (script, subject, config) in `fail` exits 1; ("bad-manifest", subject, None) records a wrong SHA-256."""
    def popen(cmd, **kw):
        opt = lambda k: cmd[cmd.index(k) + 1] if k in cmd else None   # noqa: E731
        script, sub, cid = Path(cmd[2]).name, opt("--subject"), opt("--config")
        calls.append((script, sub, cid, opt("--processed-dir"), opt("--restored-from")))
        rc = 1 if (script, sub, cid) in fail else 0
        if not rc and script == "phase4_prepare_subject.py":
            d = Path(opt("--processed-dir"))
            d.mkdir(parents=True, exist_ok=True)
            for n in prep.processed_names(sub, "ses-01"):
                (d / n).write_bytes(n.encode())
            recs = prep.processed_file_records(d, sub)
            if ("bad-manifest", sub, None) in fail:
                recs[0]["sha256"] = "0" * 64
            rp.write_json(Path(opt("--manifest-out")), {"status": "ok", "subject": sub, "processed_files": recs})
        elif not rc:
            staged = Path(opt("--processed-dir"))
            assert staged == Path(ns["PROCESSED_TMP"]) / sub and len(list(staged.iterdir())) == 6
            subj, ck = rp.subject_dirs(Path(ns["RESULTS"]), Path(ns["CKPTS"]), sub, "--pilot" in cmd)
            _write_run(subj, sub, cid, ckpt_root=ck)
        return SimpleNamespace(stdout=iter([f"fake {script}\n"]), wait=lambda: rc)

    ns["subprocess"] = SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT)
    ns["shutil"] = shutil if free_gb is None else SimpleNamespace(
        disk_usage=lambda p: SimpleNamespace(free=free_gb * 2**30, used=0, total=0), rmtree=shutil.rmtree,
        copytree=shutil.copytree)
    exec(_code_cells()[7], ns)
    assert not Path(ns["PROCESSED_TMP"]).exists() or not any(Path(ns["PROCESSED_TMP"]).iterdir())   # /tmp copy gone


def test_notebook_main_loop_keeps_processed_data_until_the_subject_is_complete(tmp_path):
    proc = lambda s: tmp_path / "working" / "processed" / s   # noqa: E731
    prep_call = ("phase4_prepare_subject.py",)

    # Session 1: the time guard stops sub-02 after A1 (A3's 2.25 h worst case no longer fits): data are kept.
    ns, calls = _nb_ns(tmp_path), []
    ns["T0"] = time.time() - 9.0 * 3600
    _main_loop(ns, calls)
    assert [c[:3] for c in calls] == [(*prep_call, "sub-02", None), ("run_phase4.py", "sub-02", "C0"),
                                      ("run_phase4.py", "sub-02", "A1")]
    assert calls[0][3] == str(proc("sub-02")) and ns["STOPPED_BY_TIME_GUARD"]
    assert all(c[3] == str(tmp_path / "nv/proc_tmp/sub-02") for c in calls[1:])
    assert ns["processed_present"]("sub-02") and not proc("sub-03").exists()

    # Session 2 (data restored): prepare gets the source; sub-02 completes -> its data are deleted. sub-03's C2 fails
    # -> sub-03 is incomplete and its data are kept.
    ns, calls = _nb_ns(tmp_path), []
    ns["RESTORED_FROM"] = {"sub-02": "/kaggle/input/x/processed/sub-02"}
    _main_loop(ns, calls, fail={("run_phase4.py", "sub-03", "C2")})
    assert calls[0] == (*prep_call, "sub-02", None, str(proc("sub-02")), "/kaggle/input/x/processed/sub-02")
    assert [c[2] for c in calls[1:7]] == ["A3", "B1", "B2", "C2", "D2", "D3"]
    assert not proc("sub-02").exists()
    assert calls[7] == (*prep_call, "sub-03", None, str(proc("sub-03")), None) and len(calls) == 16
    assert len(ns["PROBLEMS"]) == 1 and "sub-03 C2: run failed" in ns["PROBLEMS"][0]
    assert ns["processed_present"]("sub-03")

    # Session 3: sub-02 is complete and skipped; sub-03 prepares (restore) and reruns C2 only, then its data go.
    ns, calls = _nb_ns(tmp_path), []
    _main_loop(ns, calls)
    assert [c[:3] for c in calls] == [(*prep_call, "sub-03", None), ("run_phase4.py", "sub-03", "C2")]
    assert not proc("sub-03").exists() and not ns["PROBLEMS"]

    # Leftover data of a complete subject are deleted; nothing runs.
    proc("sub-02").mkdir(parents=True)
    (proc("sub-02") / "sub-02_ses-01_test_eeg.npy").write_bytes(b"x")
    ns, calls = _nb_ns(tmp_path), []
    _main_loop(ns, calls)
    assert calls == [] and not proc("sub-02").exists()


def test_notebook_main_loop_failure_disk_space_and_pilot(tmp_path):
    proc = lambda s: tmp_path / "working" / "processed" / s   # noqa: E731
    # A failed preparation deletes the subject's processed data and stops the loop.
    proc("sub-02").mkdir(parents=True)
    (proc("sub-02") / "sub-02_ses-01_test_eeg.npy").write_bytes(b"corrupt")
    ns, calls = _nb_ns(tmp_path), []
    _main_loop(ns, calls, fail={("phase4_prepare_subject.py", "sub-02", None)})
    assert len(calls) == 1 and not proc("sub-02").exists() and "preparation failed" in ns["PROBLEMS"][0]

    # The /tmp training copy is checked in full against the manifest: a mismatch stops before any run.
    ns, calls = _nb_ns(tmp_path), []
    _main_loop(ns, calls, fail={("bad-manifest", "sub-02", None)})
    assert len(calls) == 1 and "does not match the manifest" in ns["PROBLEMS"][0]
    shutil.rmtree(proc("sub-02"))
    (tmp_path / "working/results/phase4/sub-02/preprocessing_manifest.json").unlink()

    # Not enough space in /kaggle/working for a build: nothing is started.
    ns, calls = _nb_ns(tmp_path), []
    _main_loop(ns, calls, free_gb=5)
    assert calls == [] and "GB free" in ns["PROBLEMS"][0]
    # ... but persisted data already on disk count towards the space needed.
    proc("sub-02").mkdir(parents=True)
    (proc("sub-02") / "sub-02_ses-01_test_eeg.npy").write_bytes(b"x")
    ns, calls = _nb_ns(tmp_path), []
    ns["dir_gb"] = lambda d: 6.3
    _main_loop(ns, calls, free_gb=2)
    assert calls[0][:2] == ("phase4_prepare_subject.py", "sub-02")

    # Pilot: keeps its processed data; a second pilot session rehearses the restore (C0 is skipped as valid).
    pt = tmp_path / "pilot"
    ns, calls = _nb_ns(pt, subjects=["sub-01"], pilot=True), []
    _main_loop(ns, calls)
    assert [c[:3] for c in calls] == [("phase4_prepare_subject.py", "sub-01", None), ("run_phase4.py", "sub-01", "C0")]
    assert ns["processed_present"]("sub-01") and (pt / "working/results/phase4/pilot/sub-01").is_dir()
    ns, calls = _nb_ns(pt, subjects=["sub-01"], pilot=True), []
    _main_loop(ns, calls)
    assert [c[:2] for c in calls] == [("phase4_prepare_subject.py", "sub-01")]
    assert ns["processed_present"]("sub-01")


# ==============================================================================================================
# Config equivalence
# ==============================================================================================================
def _phase3_driver_configs(tmp_path):
    """Configs exactly as the Phase 3 driver (src.training.ablation.run_study) hands them to the trainer."""
    captured = {}

    class Stop(Exception):
        pass

    def capture(cfg, synthetic):
        captured[cfg["training"]["run_name"]] = cfg.to_dict()
        raise Stop()

    run_study(rp.STUDY_PATH, seeds=[42], results_root=str(tmp_path / "p3res"), runner=capture)
    return captured


def test_config_equivalence_all_variants_vs_phase3_driver(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)                                         # the study names its base config relative to ROOT
    driver = _phase3_driver_configs(tmp_path)
    assert sorted(driver) == sorted(f"{v}_s42" for v in rp.CONFIG_IDS.values())
    for cid, variant in rp.CONFIG_IDS.items():
        cfg, diff = rp.build_phase4_config("sub-05", cid, 42, processed_dir="/tmp/nv/processed_wide",
                                           embeddings_dir="/tmp/nv/emb/b32q", raw_root="/tmp/nv/raw",
                                           results_dir="/r/sub-05/.staging", checkpoint_dir="/c/sub-05")
        d = rp.config_diff(cfg, driver[f"{variant}_s42"])
        assert set(d) <= set(rp.PATH_KEYS), (cid, d)
        assert {"dataset.subject", "dataset.processed_dir", "training.checkpoint_dir"} <= set(d)
        assert cfg["seed"] == 42 and cfg["training"]["run_name"] == f"{variant}_s42"
        assert cfg["dataset"]["subjects"] == ["sub-05"] and cfg["dataset"]["training_zip"] is None
        assert set(diff) <= set(rp.PATH_KEYS)
    # the variant-defining keys really differ between variants (no override was lost)
    c = {cid: rp.build_phase4_config("sub-02", cid, processed_dir="p", embeddings_dir="e", raw_root="r",
                                     results_dir="x", checkpoint_dir="y")[0] for cid in rp.CONFIG_IDS}
    assert c["A1"]["eeg_model"]["encoder_type"] == "eegnet" and c["A3"]["eeg_model"]["encoder_type"] == "gnn_conformer"
    assert c["B1"]["vision"]["features"] == "clip" and c["B2"]["vision"]["features"] == "dino"
    assert c["C2"]["vision"]["image_head"] == "mlp" and c["D3"]["preprocessing"]["mvnn"]["enabled"] is False
    assert c["D2"]["preprocessing"]["mvnn"]["shrinkage"] == 0.05 and c["C0"]["preprocessing"]["mvnn"]["shrinkage"] == "auto"


def test_config_assertion_rejects_other_changes():
    ref = rp.phase3_config("C0_conformer_anchor")
    cfg = json.loads(json.dumps(ref))
    cfg["training"]["learning_rate"] = 3e-4
    with pytest.raises(rp.Phase4Error, match="training.learning_rate"):
        rp.assert_config_equivalent(cfg, ref, rp.PATH_KEYS)
    cfg = json.loads(json.dumps(ref))
    del cfg["preprocessing"]["view"]
    with pytest.raises(rp.Phase4Error, match="preprocessing.view"):
        rp.assert_config_equivalent(cfg, ref, rp.PATH_KEYS)
    _, diff = rp.build_phase4_config("sub-02", "C0", processed_dir="p", embeddings_dir="e", raw_root="r",
                                     results_dir="x", checkpoint_dir="y", epochs=1)
    assert "training.epochs" in diff                                 # only via the synthetic test path


@pytest.mark.data
def test_archived_phase3_config_equivalence():
    zp = ARCHIVE / "C0_s42_ckpt_backup.zip"
    if not zp.exists():
        pytest.skip("../1.local_archive/C0_s42_ckpt_backup.zip not present")
    archived = agg.load_phase3_config(zp)
    # the draft's verified claim: rebuild vs archive differs only in paths + runtime ch_names
    assert set(rp.config_diff(archived, rp.phase3_config("C0_conformer_anchor"))) <= set(rp.PATH_KEYS) | set(rp.RUNTIME_KEYS)
    cfg, _ = rp.build_phase4_config("sub-01", "C0", processed_dir="/tmp/nv/processed_wide",
                                    embeddings_dir="/tmp/nv/emb/b32q", raw_root="/tmp/nv/raw",
                                    results_dir="/kaggle/working/results/phase4/pilot/sub-01/.staging",
                                    checkpoint_dir="/kaggle/working/checkpoints/phase4/pilot/sub-01")
    cfg["eeg_model"]["ch_names"] = list(EXPECTED_63_CHANNELS)        # added by run_training at runtime
    assert set(rp.config_diff(cfg, archived)) <= set(rp.PATH_KEYS)
    assert archived["eeg_model"]["ch_names"] == list(EXPECTED_63_CHANNELS)


# ==============================================================================================================
# Run validity, execution, resume
# ==============================================================================================================
def _test_metrics(run_name, r1=0.25, min_repeats=80, best_epoch=5, best_val=None):
    curve = {str(k): {"recall@1": r1 * k / 50, "recall@5": min(1, 3 * r1 * k / 50), "recall@10": 0.5,
                      "mrr": r1 * k / 40} for k in rp.K_CURVE if k <= min_repeats}
    tm = {"run_name": run_name, "best_epoch": best_epoch,
          "metrics": {"n_trials": 16224.0, "n_images": 200.0, "e2i_recall@1": r1 * 0.9, "trial_e2i_recall@1": r1 / 5},
          "signal_averaged": {"n_images": 200, "min_repeats": min_repeats,
                              "all_repeats": {"recall@1": r1, "recall@5": min(1, 2.2 * r1), "recall@10": min(1, 2.7 * r1),
                                              "mrr": 0.15 + r1},
                              "curve": curve}}
    if best_val is not None:
        tm["best_val_score"] = best_val
    return tm


def _write_run(subj_dir, subject, cid, *, seed=42, commit=None, ckpt_root=None, r1=0.25, extra=None, tm=None,
               config=None, prov=None):
    variant = rp.CONFIG_IDS[cid]
    name = rp.run_name_for(variant, seed)
    d = Path(subj_dir) / name
    d.mkdir(parents=True)
    rp.write_json(d / "test_metrics.json", tm or _test_metrics(name, r1, best_val=0.13))
    rp.write_json(d / "provenance.json", prov or {"seeds": {"training_seed": seed}})
    (d / "config.yaml").write_text(yaml.safe_dump(config or {"seed": seed}))
    (d / "history.csv").write_text("epoch,val_n_trials\n1,3360\n")
    rec = {"schema": rp.RECORD_SCHEMA, "status": "ok", "subject": subject, "config_id": cid, "variant": variant,
           "seed": seed, "run_name": name, "git_commit": commit or rp.git_state()["commit"], "best_pt_sha256": None}
    if ckpt_root:
        ck = Path(ckpt_root) / name
        ck.mkdir(parents=True)
        (ck / "best.pt").write_bytes(b"w" + name.encode())
        rec["best_pt_sha256"] = rp.sha256_file(ck / "best.pt")
    rec.update(extra or {})
    rp.write_json(d / "run_record.json", rec)
    return d


def test_validate_run_cases(tmp_path):
    subj, ck = tmp_path / "res" / "sub-02", tmp_path / "ck" / "sub-02"
    d = _write_run(subj, "sub-02", "C0", ckpt_root=ck)
    name = d.name
    assert rp.validate_run(d, "sub-02", "C0_conformer_anchor", 42, ck / name) == []
    assert rp.validate_run(subj / "nope", "sub-02", "C0_conformer_anchor", 42) == ["missing"]
    assert rp.validate_run(d, "sub-03", "C0_conformer_anchor", 42)               # wrong subject
    assert rp.validate_run(d, "sub-02", "C0_conformer_anchor", 123)              # seed suffix / seed mismatch
    assert rp.validate_run(d, "sub-02", "A1_eegnet", 42)                         # wrong variant

    (ck / name / "best.pt").write_bytes(b"tampered")
    assert any("best.pt" in p for p in rp.validate_run(d, "sub-02", "C0_conformer_anchor", 42, ck / name))
    assert rp.validate_run(d, "sub-02", "C0_conformer_anchor", 42) == []          # no checkpoint passed: not checked

    def broken(mutate):
        root = tmp_path / f"case{len(list(tmp_path.iterdir()))}"
        dd = _write_run(root, "sub-02", "C0")
        mutate(dd)
        return rp.validate_run(dd, "sub-02", "C0_conformer_anchor", 42)

    assert broken(lambda dd: (dd / "test_metrics.json").write_text("{not json"))
    assert broken(lambda dd: rp.write_json(dd / "run_record.json", {**rp.read_json(dd / "run_record.json"),
                                                                     "status": "failed"}))
    assert broken(lambda dd: (dd / "history.csv").unlink())
    assert broken(lambda dd: (dd / "provenance.json").unlink())
    assert broken(lambda dd: rp.write_json(dd / "provenance.json", {"seeds": {"training_seed": 7}}))

    def no_curve(dd):
        tm = rp.read_json(dd / "test_metrics.json")
        del tm["signal_averaged"]["curve"]["40"]
        rp.write_json(dd / "test_metrics.json", tm)

    def nan_metric(dd):
        tm = rp.read_json(dd / "test_metrics.json")
        tm["signal_averaged"]["all_repeats"]["recall@1"] = float("nan")
        rp.write_json(dd / "test_metrics.json", tm)

    assert any("curve" in p for p in broken(no_curve))
    assert broken(nan_metric)
    assert broken(lambda dd: rp.write_json(dd / "test_metrics.json",
                                           {k: v for k, v in rp.read_json(dd / "test_metrics.json").items()
                                            if k != "best_val_score"}))


def _fake_runner(calls, fail=False, best=0.131):
    """Writes what src.training.train_alignment.run_training writes (no torch needed)."""
    def run(cfg, synthetic):
        name = cfg["training"]["run_name"]
        calls.append((cfg["dataset"]["subject"], name, synthetic))
        ck = Path(cfg["training"]["checkpoint_dir"]) / name
        ck.mkdir(parents=True, exist_ok=True)
        (ck / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        (ck / "best.pt").write_bytes(b"weights-" + name.encode())
        if fail:
            raise RuntimeError("boom: CUDA out of memory")
        (ck / "history.csv").write_text("epoch,val_e2i_mrr\n1,0.1\n2,0.131\n")
        res = Path(cfg["retrieval"]["results_dir"]) / name
        res.mkdir(parents=True, exist_ok=True)
        rp.write_json(res / "test_metrics.json", _test_metrics(name, best_epoch=2))
        rp.write_json(res / "provenance.json", {"seeds": {"training_seed": cfg["seed"]}})
        return {"best_score": best, "history": [{"epoch": 1}, {"epoch": 2}]}
    return run


def _exec(tmp_path, subject="sub-02", cid="C0", runner=None, **kw):
    kw.setdefault("synthetic", True)
    kw.setdefault("allow_dirty", True)
    return rp.execute_run(subject, cid, 42, results_root=tmp_path / "res", checkpoint_root=tmp_path / "ck",
                          processed_dir=tmp_path / "proc", embeddings_dir=tmp_path / "emb", runner=runner, **kw)


def test_execute_run_finalizes_atomically_and_resumes(tmp_path):
    calls = []
    out = _exec(tmp_path, runner=_fake_runner(calls))
    assert out["status"] == "ok" and calls == [("sub-02", "C0_conformer_anchor_s42", True)]
    d = tmp_path / "res" / "sub-02" / "C0_conformer_anchor_s42"
    assert rp.validate_run(d, "sub-02", "C0_conformer_anchor", 42,
                           tmp_path / "ck" / "sub-02" / "C0_conformer_anchor_s42") == []
    assert not any((tmp_path / "res" / "sub-02" / ".staging").iterdir())       # staging renamed into place
    tm = rp.read_json(d / "test_metrics.json")
    assert tm["best_val_score"] == pytest.approx(0.131)                        # injected as run_study does
    rec = rp.read_json(d / "run_record.json")
    assert rec["epochs_trained"] == 2 and rec["best_epoch"] == 2 and rec["git_commit"] == rp.git_state()["commit"]
    assert rec["best_pt_sha256"] == hashlib.sha256(b"weights-C0_conformer_anchor_s42").hexdigest()
    assert set(rec["config_keys_overridden"]) <= set(rp.PATH_KEYS) | set(rp.SYNTHETIC_KEYS)
    assert {"python", "torch", "packages", "gpu", "kaggle_run_type"} <= set(rec["environment"])
    assert (d / "config.yaml").is_file() and (d / "history.csv").is_file() and (d / "run.log").is_file()
    ledger = pd.read_csv(tmp_path / "res" / "sub-02" / "attempts.csv")
    assert list(ledger["status"]) == ["ok"]

    assert _exec(tmp_path, runner=_fake_runner(calls))["status"] == "skipped"     # resume: valid run is skipped
    assert len(calls) == 1 and len(pd.read_csv(tmp_path / "res" / "sub-02" / "attempts.csv")) == 1


def test_execute_run_failure_is_recorded_then_quarantined(tmp_path):
    calls = []
    out = _exec(tmp_path, cid="A3", runner=_fake_runner(calls, fail=True))
    subj = tmp_path / "res" / "sub-02"
    assert out["status"] == "failed"
    assert "CUDA out of memory" in (subj / "A3_gnn_conformer_s42.error.txt").read_text()
    assert (subj / ".staging" / "A3_gnn_conformer_s42").is_dir()                # half-finished, kept
    assert list(pd.read_csv(subj / "attempts.csv")["status"]) == ["failed"]

    out = _exec(tmp_path, cid="A3", runner=_fake_runner(calls))
    assert out["status"] == "ok"
    moved = sorted(p.name for p in (subj / ".invalid").iterdir())
    assert len(moved) == 1 and moved[0].startswith("A3_gnn_conformer_s42__")   # moved aside, not deleted
    assert sorted(p.name for p in (tmp_path / "ck" / "sub-02" / ".invalid").iterdir())[0].startswith("A3_")
    assert list(pd.read_csv(subj / "attempts.csv")["status"]) == ["failed", "ok"]

    rp.write_json(subj / "A3_gnn_conformer_s42" / "run_record.json", {"status": "ok"})  # corrupt a finished run
    assert _exec(tmp_path, cid="A3", runner=_fake_runner(calls))["status"] == "ok"   # invalid -> rerun
    assert len(list((subj / ".invalid").iterdir())) == 2


def test_execute_run_guards(tmp_path):
    calls = []
    with pytest.raises(rp.Phase4Error, match="pilot"):
        _exec(tmp_path, subject="sub-01", runner=_fake_runner(calls))
    with pytest.raises(rp.Phase4Error, match="pilot"):
        _exec(tmp_path, subject="sub-02", runner=_fake_runner(calls), pilot=True)
    with pytest.raises(rp.Phase4Error, match="C0 / seed 42"):
        _exec(tmp_path, subject="sub-01", cid="A1", runner=_fake_runner(calls), pilot=True)
    with pytest.raises(rp.Phase4Error, match="--epochs"):
        _exec(tmp_path, runner=_fake_runner(calls), synthetic=False, epochs=1)

    # mixed commits within one subject folder
    _write_run(tmp_path / "res" / "sub-03", "sub-03", "A1", commit="0" * 40)
    out = _exec(tmp_path, subject="sub-03", runner=_fake_runner(calls))
    assert out["status"] == "failed" and "another commit" in out["error"]

    # real (non-synthetic) runs need a committed Kaggle version
    out = _exec(tmp_path, subject="sub-04", runner=_fake_runner(calls), synthetic=False)
    assert out["status"] == "failed" and "KAGGLE_KERNEL_RUN_TYPE" in out["error"]
    out = _exec(tmp_path, subject="sub-04", runner=_fake_runner(calls), require_tag="no-such-tag-xyz")
    assert out["status"] == "failed" and "no-such-tag-xyz" in out["error"]
    assert calls == []
    led = pd.read_csv(tmp_path / "res" / "sub-04" / "attempts.csv")
    assert list(led["status"]) == ["guard_failed", "guard_failed"]

    # the pilot lives in its own folder
    out = _exec(tmp_path, subject="sub-01", runner=_fake_runner(calls), pilot=True)
    assert out["status"] == "ok" and (tmp_path / "res" / "pilot" / "sub-01" / "C0_conformer_anchor_s42").is_dir()


def test_status_grid(tmp_path):
    _exec(tmp_path, cid="B1", runner=_fake_runner([]))
    (tmp_path / "res" / "sub-02" / "D3_no_mvnn_s42").mkdir()
    grid = rp.status_grid(tmp_path / "res", tmp_path / "ck", ["sub-02", "sub-03"])
    assert grid["sub-02"]["B1"] == "ok" and grid["sub-02"]["D3"] == "invalid" and grid["sub-03"]["C0"] == "missing"
    text = rp.format_grid(grid)
    assert "1/8" in text and "0/8" in text and "INVALID" in text


def test_check_visual_cache_and_processed(tmp_path):
    emb = tmp_path / "emb"
    emb.mkdir()
    for fn in rp.phase3_cache_sha256():
        (emb / fn).write_bytes(b"not the cache")
    _, bad = rp.check_visual_cache(emb)
    assert len(bad) == 3

    proc = tmp_path / "proc"
    proc.mkdir()
    for n in prep.processed_names("sub-02", "ses-01"):
        (proc / n).write_bytes(n.encode())
    man = {"subject": "sub-02", "status": "ok", "processed_files": prep.processed_file_records(proc, "sub-02")}
    rp.write_json(tmp_path / "m.json", man)
    assert rp.check_processed(proc, "sub-02", tmp_path / "m.json") == []
    (proc / "sub-02_ses-01_train_meta.csv").write_bytes(b"sub-02_ses-01_train_meta.csX")   # same size, new bytes
    assert any("sha256" in b for b in rp.check_processed(proc, "sub-02", tmp_path / "m.json"))
    (proc / "sub-02_ses-02_test_eeg.npy").write_bytes(b"x")
    assert any("extra" in b for b in rp.check_processed(proc, "sub-02", tmp_path / "m.json"))
    man["rebuilds"] = [{"identical": False}]
    rp.write_json(tmp_path / "m.json", man)
    assert any("rebuild" in b for b in rp.check_processed(proc, "sub-02", tmp_path / "m.json"))


def test_dry_run_cli(capsys):
    assert rp.main(["--subject", "07", "--config", "D2", "--dry-run", "--results-root", "/r", "--checkpoint-root", "/c"]) == 0
    out = capsys.readouterr().out
    assert "D2_mvnn_fixed_005_s42" in out and "dataset.subject: 'sub-01' -> 'sub-07'" in out
    keys = re.findall(r"^  ([\w.]+): ", out, re.M)
    assert keys and set(keys) <= set(rp.PATH_KEYS)


# ==============================================================================================================
# Metric mapping, statistics, LaTeX
# ==============================================================================================================
def test_metric_mapping():
    tm = _test_metrics("C0_conformer_anchor_s42", r1=0.2750000059604645, best_val=0.13362360000610352, best_epoch=57)
    m = agg.map_metrics(tm)
    assert m["sig_avg_r1"] == 27.5 and m["best_val_mrr"] == 0.133624 and m["best_epoch"] == 57
    assert m["sig_avg_mrr"] == round(0.15 + 0.2750000059604645, 6)
    assert m["one_repeat_k1_r1"] == round(0.2750000059604645 / 50 * 100, 4)
    assert m["all_trials_e2i_r1"] == round(0.2750000059604645 / 5 * 100, 4)
    curve = agg.map_curve(tm)
    assert [c["k_repeats"] for c in curve] == list(rp.K_CURVE)          # numeric, not string, order


def test_paired_test_matches_scipy():
    from scipy import stats

    a = np.array([26.5, 24.0, 30.5, 22.0, 27.5, 25.0, 29.0, 21.5, 28.0, 26.0])
    b = np.array([19.5, 20.0, 24.5, 18.0, 21.5, 22.0, 20.5, 17.0, 23.0, 19.0])
    r = agg.paired_test(b - a)
    ref = stats.ttest_rel(b, a)
    assert r["n"] == 10 and r["df"] == 9
    assert r["t"] == pytest.approx(ref.statistic) and r["p"] == pytest.approx(ref.pvalue)
    d = b - a
    se = d.std(ddof=1) / math.sqrt(10)
    assert r["ci_low"] == pytest.approx(d.mean() - stats.t.ppf(0.975, 9) * se)
    assert r["ci_high"] == pytest.approx(d.mean() + stats.t.ppf(0.975, 9) * se)
    assert r["d_z"] == pytest.approx(d.mean() / d.std(ddof=1))
    assert (r["wins"], r["losses"], r["ties"]) == (0, 10, 0)
    z = agg.paired_test([1.0, 1.0, 1.0])                                  # zero SD: no t / p
    assert math.isnan(z["t"]) and math.isnan(z["p"]) and z["mean_delta"] == 1.0


def test_holm():
    assert agg.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert agg.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    out = agg.holm([0.01, float("nan"), 0.02])
    assert out[0] == pytest.approx(0.02) and math.isnan(out[1]) and out[2] == pytest.approx(0.02)


def test_latex_formatting():
    assert agg.ms(26.5, 1.0, 2) == "\\ms{26.50}{1.00}"
    assert agg.ms(0.40633, 0.01161, 3, best=True) == "\\best{0.406}{0.012}"
    assert agg.ms(float("nan"), 1.0, 2) == "--" and agg.ms(5.0, float("nan"), 2) == "\\ms{5.00}{--}"
    assert agg.dp_of("sig_avg_mrr") == 3 and agg.dp_of("sig_avg_r1") == 2
    assert agg.fmt_p(0.0004) == "$<$0.001" and agg.fmt_p(0.0312) == "0.031"
    t = agg.latex_table(["a & b \\\\"], "@{}lc@{}", "x & y", "Cap", "tab:x")
    assert "\\begin{tabular}{@{}lc@{}}" in t and "\\label{tab:x}" in t and t.count("\\toprule") == 1
    sec6 = (ROOT / "paper/NeuroVision_Section_VI_Results.tex").read_text(encoding="utf-8")
    assert "\\providecommand{\\ms}[2]" in sec6 and "\\providecommand{\\best}[2]" in sec6


# ==============================================================================================================
# Aggregator end to end on a fake 10 x 8 matrix
# ==============================================================================================================
def _phase3_provenance(meta_hashes):
    h = rp.phase3_hashes()
    return {"git_commit": SHA, "git_dirty": False, "seeds": {"training_seed": 42, "split_seed": 42, "mvnn_seed": 0,
                                                             "eval_seed": 42},
            "hashes": {"eval_retrieval_py": h["eval_retrieval_py"],
                       "eval_signal_averaged_py": h["eval_signal_averaged_py"],
                       "visual_feature_cache": {fn: {"sha256": s} for fn, s in rp.phase3_cache_sha256().items()},
                       "dataset_manifests": {n: {"sha256": s} for n, s in meta_hashes.items()}}}


def _fake_manifest(sub, val_sha="v" * 64, **over):
    a = rp.read_pins()["assert"]
    files = [{"name": n, "size_bytes": 10, "sha256": hashlib.sha256(f"{sub}{n}".encode()).hexdigest()}
             for ses in prep.SESSIONS for n in prep.processed_names(sub, ses)]
    man = {"schema": prep.SCHEMA, "status": "ok", "subject": sub, "git": {"commit": SHA, "dirty": False},
           "environment": {p: a[p] for p in ("mne", "scipy", "numpy", "pandas", "PyYAML")},
           "processed_files": files, "val_concepts_sha256": val_sha,
           "structure_checks": {k: {"expected": v, "observed": v, "ok": True} for k, v in prep.EXPECTED_STRUCTURE.items()},
           "counts": {"train_trials": 63000, "val_trials": 3300, "test_trials": 16000, "n_val_concepts": 83}}
    man.update(over)
    return man


def _full_run(root, sub, cid, r1, *, pilot=False, tag="phase4-go", python="3.13.18", val=0.13):
    subj = root / ("pilot" if pilot else "") / sub
    man = rp.read_json(subj / "preprocessing_manifest.json")
    meta = {r["name"]: r["sha256"] for r in man["processed_files"] if r["name"].endswith("_meta.csv")}
    cfg, _ = rp.build_phase4_config(sub, cid, processed_dir="/tmp/nv/processed_wide", embeddings_dir="/tmp/nv/emb/b32q",
                                    raw_root="/tmp/nv/raw", results_dir=f"/kaggle/working/results/phase4/{sub}/.staging",
                                    checkpoint_dir=f"/kaggle/working/checkpoints/phase4/{sub}")
    cfg = cfg.to_dict()
    cfg["eeg_model"]["ch_names"] = list(EXPECTED_63_CHANNELS)
    name = rp.run_name_for(rp.CONFIG_IDS[cid], 42)
    env = _pinned_env(python)
    return _write_run(subj, sub, cid, commit=SHA, r1=r1, config=cfg, prov=_phase3_provenance(meta),
                      tm=_test_metrics(name, r1, best_val=val),
                      extra={"git_dirty": False, "git_tag": tag, "kaggle_run_type": "Batch", "environment": env,
                             "synthetic": False, "pilot": pilot, "best_pt_sha256": "b" * 64})


@pytest.fixture
def phase4_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "resolve_tag", lambda tag: SHA if tag in ("phase4-frozen", "phase4-go") else None)
    root = tmp_path / "phase4"
    pilot = root / "pilot" / "sub-01"
    pilot.mkdir(parents=True)
    rp.write_json(pilot / "preprocessing_manifest.json", _fake_manifest("sub-01"))
    rp.write_json(root / "pilot" / "pilot_report.json", {"pass": True, "sha": SHA})
    rng = np.random.default_rng(0)
    base = {"C0": 0.26, "A1": 0.20, "A3": 0.235, "B1": 0.22, "B2": 0.225, "C2": 0.16, "D2": 0.262, "D3": 0.18}
    for sub in rp.NEW_SUBJECTS:
        (root / sub).mkdir()
        rp.write_json(root / sub / "preprocessing_manifest.json", _fake_manifest(sub))
        shift = rng.normal(0, 0.02)
        for cid in rp.CONFIG_IDS:
            r1 = round(float(base[cid] + shift + rng.normal(0, 0.01)) * 200) / 200      # multiples of 0.5 %
            _full_run(root, sub, cid, r1)
    return root


def test_aggregate_pass(phase4_tree, capsys):
    out = phase4_tree / "summary"
    m = phase4_tree / "sub-02" / "preprocessing_manifest.json"     # resumed: a failed restore, then an identical rebuild
    rp.write_json(m, {**rp.read_json(m), "restores": [{"verified": True}, {"verified": False}],
                      "rebuilds": [{"identical": True}]})
    assert agg.aggregate(phase4_tree, "phase4-frozen", rp.PHASE3_MASTER_CSV, rp.PHASE3_CURVE_CSV, out) == 0
    report = (out / "validation_report.txt").read_text()
    assert "STATUS: PASS" in report and f"phase4-frozen -> {SHA}" in report
    assert ("sub-02 preprocessing: built once; 1/2 restores of the persisted files verified, "
            "1/1 rebuilds byte-identical") in report
    master = pd.read_csv(out / "phase4_master_runs.csv")
    assert len(master) == 80 and master["subject"].nunique() == 10
    p3 = pd.read_csv(rp.PHASE3_MASTER_CSV)
    p3 = p3[(p3["training_seed"] == 42) & (p3["status"] == "succeeded")].set_index("variant")
    s1 = master[master["subject"] == "sub-01"].set_index("variant")
    for f in agg.MASTER_FIELDS:                                    # sub-01 = Phase 3 seed-42 rows, unchanged
        assert (s1.loc[p3.index, f] == p3[f]).all()
    assert len(pd.read_csv(out / "phase4_repeat_curve.csv")) == 80 * 6
    tests = pd.read_csv(out / "paired_tests.csv")
    assert len(tests) == 7 * (1 + len(agg.SECONDARY))
    prim = tests[tests["metric"] == "sig_avg_r1"]
    assert list(prim["family"].unique()) == ["primary"] and (prim["n"] == 10).all() and (prim["df"] == 9).all()
    assert (prim["p_holm"] >= prim["p"] - 1e-12).all()
    r1 = pd.read_csv(out / "per_subject_sig_avg_r1.csv").set_index("subject")
    c2 = prim.set_index("config_id").loc["C2"]
    assert c2["mean_delta"] == pytest.approx((r1["C2"] - r1["C0"]).mean())
    for fn in ("table_phase4_primary.tex", "table_phase4_secondary.tex", "table_phase4_paired_tests.tex",
               "table_phase4_per_subject_r1.tex"):
        tex = (out / "latex" / fn).read_text()
        assert "\\begin{tabular}" in tex
    assert "\\best{" in (out / "latex" / "table_phase4_primary.tex").read_text()
    assert "PASS" in (out / "summary.md").read_text()


def test_aggregate_incomplete_is_descriptive_only(phase4_tree):
    import shutil
    shutil.rmtree(phase4_tree / "sub-05" / "C2_mlp_head_s42")
    out = phase4_tree / "summary"
    assert agg.aggregate(phase4_tree, "phase4-frozen", rp.PHASE3_MASTER_CSV, rp.PHASE3_CURVE_CSV, out) == 2
    assert "STATUS: INCOMPLETE" in (out / "validation_report.txt").read_text()
    assert not (out / "paired_tests.csv").exists() and not (out / "latex").exists()
    assert "INCOMPLETE" in (out / "summary.md").read_text()
    s = pd.read_csv(out / "summary_by_config.csv")
    assert s[(s["metric"] == "sig_avg_r1") & (s["config_id"] == "C2")]["n_subjects"].item() == 9


@pytest.mark.parametrize("breakage,needle", [
    (lambda r: _full_run(r, "sub-03", "A1", 0.2, tag="phase4-frozen") if _rm(r / "sub-03" / "A1_eegnet_s42") else None,
     "tag"),
    (lambda r: _set(r / "sub-04" / "B1_clip_only_s42" / "run_record.json", "git_commit", "c" * 40), "commit"),
    (lambda r: _set(r / "sub-04" / "B1_clip_only_s42" / "run_record.json", "kaggle_run_type", "Interactive"), "Batch"),
    (lambda r: _set_env(r / "sub-06" / "D2_mvnn_fixed_005_s42" / "run_record.json", "gpu", "Tesla P100-PCIE-16GB"),
     "GPU"),
    (lambda r: _set(r / "sub-07" / "preprocessing_manifest.json", "val_concepts_sha256", "x" * 64),
     "validation-concept"),
    (lambda r: _cfg(r / "sub-08" / "C0_conformer_anchor_s42" / "config.yaml"), "training.learning_rate"),
    (lambda r: _prov(r / "sub-09" / "A3_gnn_conformer_s42" / "provenance.json"), "eval_retrieval_py"),
    (lambda r: _set(r / "pilot" / "pilot_report.json", "pass", False), "pilot_report"),
])
def test_aggregate_refuses_on_integrity_failures(phase4_tree, breakage, needle):
    breakage(phase4_tree)
    out = phase4_tree / "summary"
    assert agg.aggregate(phase4_tree, "phase4-frozen", rp.PHASE3_MASTER_CSV, rp.PHASE3_CURVE_CSV, out) == 1
    report = (out / "validation_report.txt").read_text()
    assert "STATUS: FAIL" in report and needle in report
    assert not (out / "phase4_master_runs.csv").exists()


def test_aggregate_flags_python_patch_difference(phase4_tree):
    import shutil
    shutil.rmtree(phase4_tree / "sub-10" / "D3_no_mvnn_s42")
    _full_run(phase4_tree, "sub-10", "D3", 0.18, python="3.13.16")
    out = phase4_tree / "summary"
    assert agg.aggregate(phase4_tree, "phase4-frozen", rp.PHASE3_MASTER_CSV, rp.PHASE3_CURVE_CSV, out) == 0
    report = (out / "validation_report.txt").read_text()
    assert "STATUS: PASS" in report and "Python patch versions differ" in report and "3.13.16" in report


def _rm(p):
    import shutil
    shutil.rmtree(p)
    return True


def _set(path, key, value):
    obj = rp.read_json(path)
    obj[key] = value
    rp.write_json(path, obj)


def _set_env(path, key, value):
    obj = rp.read_json(path)
    obj["environment"][key] = value
    rp.write_json(path, obj)


def _cfg(path):
    cfg = yaml.safe_load(path.read_text())
    cfg["training"]["learning_rate"] = 3e-4
    path.write_text(yaml.safe_dump(cfg))


def _prov(path):
    obj = rp.read_json(path)
    obj["hashes"]["eval_retrieval_py"] = "0" * 64
    rp.write_json(path, obj)


# ==============================================================================================================
# Pilot gate
# ==============================================================================================================
def _pilot_tree(root, r1=0.27, val=0.135):
    p3_meta = {fn: r["sha256"] for fn, r in rp.phase3_hashes()["dataset_manifests"].items()}
    files = []
    for i, (fn, s) in enumerate(sorted(p3_meta.items())):          # half match raw, half only after LF->CRLF
        files.append({"name": fn, "size_bytes": 1, "sha256": s if i % 2 else "0" * 64,
                      "sha256_crlf": "1" * 64 if i % 2 else s})
    for ses in prep.SESSIONS:
        for split in ("train", "test"):
            files += [{"name": f"sub-01_{ses}_{split}_{k}", "size_bytes": 1, "sha256": "2" * 64}
                      for k in ("eeg.npy", "info.json")]
    man = _fake_manifest("sub-01", processed_files=files,
                         counts={**agg.PILOT_TRIALS, "n_val_concepts": 83})
    (root / "pilot" / "sub-01").mkdir(parents=True)
    rp.write_json(root / "pilot" / "sub-01" / "preprocessing_manifest.json", man)
    d = _full_run(root, "sub-01", "C0", r1, pilot=True, tag="phase4-frozen", val=val)
    return d


def test_pilot_check_pass_and_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "resolve_tag", lambda tag: SHA if tag == "phase4-frozen" else None)
    _pilot_tree(tmp_path)
    assert agg.pilot_check(tmp_path / "pilot", "phase4-frozen", rp.PHASE3_MASTER_CSV, None, None) == 0
    rep = (tmp_path / "pilot" / "pilot_report.md").read_text()
    assert "PILOT: PASS" in rep and SHA in rep and "4 matched after LF->CRLF" in rep
    assert rp.read_json(tmp_path / "pilot" / "pilot_report.json")["pass"] is True

    other = tmp_path / "too_far"
    _pilot_tree(other, r1=0.30)                                        # +2.5 pp vs Phase 3's 27.50 %
    assert agg.pilot_check(other / "pilot", "phase4-frozen", rp.PHASE3_MASTER_CSV, None, None) == 1
    rep = (other / "pilot" / "pilot_report.md").read_text()
    assert "PILOT: FAIL" in rep and re.search(r"R@1 within .* \| FAIL", rep)

    bad = tmp_path / "bad_counts"
    _pilot_tree(bad)
    _set(bad / "pilot" / "sub-01" / "preprocessing_manifest.json", "counts",
         {**agg.PILOT_TRIALS, "val_trials": 3359, "n_val_concepts": 83})
    assert agg.pilot_check(bad / "pilot", "phase4-frozen", rp.PHASE3_MASTER_CSV, None, None) == 1


def test_compare_raw_hashes(tmp_path):
    k, loc = tmp_path / "k.csv", tmp_path / "l.csv"
    pd.DataFrame([{"relpath": "sub-01/ses-01/eeg/a_eeg.bdf", "size_bytes": 1, "sha256": "x", "sha256_lf": ""},
                  {"relpath": "stimuli/stimuli.tsv", "size_bytes": 1, "sha256": "y", "sha256_lf": "z"},
                  {"relpath": "sub-01/ses-01/eeg/b_eeg.bdf", "size_bytes": 1, "sha256": "q", "sha256_lf": ""}]).to_csv(k, index=False)
    pd.DataFrame([{"relpath": "sourcedata/sub-01/ses-01/eeg/a_eeg.bdf", "size_bytes": 1, "sha256": "x", "sha256_lf": ""},
                  {"relpath": "stimuli/stimuli.tsv", "size_bytes": 1, "sha256": "crlf", "sha256_lf": "z"},
                  {"relpath": "sub-01/ses-01/eeg/b_eeg.bdf", "size_bytes": 1, "sha256": "other", "sha256_lf": ""}]).to_csv(loc, index=False)
    c = agg.compare_raw_hashes(k, loc)["counts"]
    assert c == {"identical": 1, "identical after LF normalisation": 1, "DIFFERENT": 1}


@pytest.mark.data
def test_self_test_against_phase3_archive():
    if not (ARCHIVE / "phase3_overnight_part1_results.zip").exists():
        pytest.skip("../1.local_archive Phase 3 result zips not present")
    res = agg.self_test_phase3(ARCHIVE, rp.PHASE3_MASTER_CSV, rp.PHASE3_CURVE_CSV)
    assert res["n_test_metrics"] == 24 and res["ok"], res


# ==============================================================================================================
# NEMAR selection, hashing, download
# ==============================================================================================================
def _names(sub, ses):
    recs = [f"{sub}_{ses}_task-test"] + [f"{sub}_{ses}_task-train_run-{r:02d}" for r in range(1, 6)]
    return [f"{r}_{k}" for r in recs for k in ("eeg.bdf", "events.tsv")]


def _fake_entries():
    files = [f"sub-01/{ses}/eeg/{n}" for ses in prep.SESSIONS for n in _names("sub-01", ses)]
    decoys = ["sourcedata/sub-01/ses-01/eeg/sub-01_ses-01_task-test_eeg.bdf",
              "derivatives/pre/sub-01/ses-01/eeg/sub-01_ses-01_task-test_eeg.bdf",
              "sub-01/ses-01/eeg/sub-01_ses-01_task-test_eeg.vhdr", "sub-01/ses-01/eeg/sub-01_ses-01_task-test_eeg.eeg",
              "sub-01/ses-01/eeg/sub-01_ses-01_task-rest_eeg.bdf", "sub-01/ses-01/eeg/sub-01_ses-01_task-rest_events.tsv",
              "sub-01/ses-01/eeg/sub-01_ses-01_task-test_channels.tsv", "sub-02/ses-01/eeg/sub-02_ses-01_task-test_eeg.bdf",
              "stimuli/training_images/00001_aardvark/aardvark_01b.jpg", "participants.tsv"]
    entries = [{"path": p, "size": 100 + i, "checksum_algorithm": "git", "checksum": f"{i:040x}",
                "bytes_url": f"https://example.invalid/{p}"} for i, p in enumerate(files + decoys)]
    entries.append({"path": "stimuli/stimuli.tsv", "size": 4934517, "checksum_algorithm": "git", "checksum": "0" * 40})
    return {"dataset": "nm000232", "version": "v1.1.1", "files": {"items": entries}}


def test_manifest_selection():
    entries = prep.manifest_entries(_fake_entries())
    assert len(entries) == 48 + 10 + 1
    sel = prep.select_files(entries, "sub-01")
    assert sel["prefix"] == "" and sel["stimuli"]["relpath"] == "stimuli/stimuli.tsv"
    assert sum(len(v) for v in sel["sessions"].values()) == 48
    for ses, files in sel["sessions"].items():
        assert sorted(f["relpath"].rsplit("/", 1)[1] for f in files) == sorted(_names("sub-01", ses))
    assert prep.bids_relpath("nm000232/v1.1.1/sub-03/ses-02/eeg/x_eeg.bdf") == ("nm000232/v1.1.1/", "sub-03/ses-02/eeg/x_eeg.bdf")
    assert prep.bids_relpath("participants.tsv") is None
    # a session without one events.tsv is refused
    broken = [e for e in entries if e["path"] != "sub-01/ses-03/eeg/sub-01_ses-03_task-train_run-04_events.tsv"]
    with pytest.raises(ValueError, match="ses-03"):
        prep.select_files(broken, "sub-01")
    with pytest.raises(ValueError, match="stimuli"):
        prep.select_files([e for e in entries if not e["path"].startswith("stimuli/stimuli")], "sub-01")


def test_git_blob_sha1_and_verify(tmp_path):
    assert prep.git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"   # git hash-object
    p = tmp_path / "x_events.tsv"
    p.write_bytes(b"a\tb\r\n1\t2\r\n")
    h = prep.file_hashes(p)
    assert h["git_sha1"] == prep.git_blob_sha1(p.read_bytes()) and h["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert h["sha256_lf"] == hashlib.sha256(b"a\tb\n1\t2\n").hexdigest()
    entry = {"size": h["size_bytes"], "checksum_algorithm": "git", "checksum": h["git_sha1"]}
    assert prep.verify(entry, h, p) == []
    assert prep.verify({**entry, "checksum": "f" * 40}, h, p)
    assert prep.verify({**entry, "size": 3}, h, p)
    assert prep.verify({**entry, "checksum_algorithm": "crc32"}, h, p)
    assert prep.to_crlf(b"a\nb\r\nc") == b"a\r\nb\r\nc"


def test_build_config_changes_only_dataset_paths(tmp_path):
    diff = prep.write_build_config("sub-04", tmp_path / "raw", tmp_path / "proc", tmp_path / "b.yaml")
    assert set(diff) <= set(prep.BUILD_DATASET_KEYS) and "dataset.bids_root" in diff
    cfg = yaml.safe_load((tmp_path / "b.yaml").read_text())
    base = yaml.safe_load(prep.BUILD_BASE_CONFIG.read_text())
    assert cfg["preprocessing"] == base["preprocessing"]
    assert cfg["dataset"]["stimuli_tsv"] == str(tmp_path / "raw" / "stimuli" / "stimuli.tsv")
    cmd = prep.build_command(tmp_path / "b.yaml", "sub-04", ["ses-02"], tmp_path / "proc")
    assert cmd[-2:] == ["--processed-dir", str(tmp_path / "proc")]
    assert ["--epoch-start", "-0.2", "--epoch-end", "1.0", "--normalization", "none"] == cmd[-8:-2]
    assert cmd[cmd.index("--sessions") + 1] == "ses-02"


class _Server:
    """Tiny HTTP server with Range support; can cut a file's first response short to test resume."""

    def __init__(self, files, drop_once=()):
        self.files, self.drop = dict(files), set(drop_once)
        self.ranges = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                data = outer.files.get(self.path)
                if data is None:
                    self.send_error(404)
                    return
                m = re.match(r"bytes=(\d+)-", self.headers.get("Range") or "")
                start = int(m.group(1)) if m else 0
                outer.ranges.append((self.path, start))
                body = data[start:]
                self.send_response(206 if m else 200)
                if m:
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.path in outer.drop:
                    outer.drop.discard(self.path)
                    self.wfile.write(body[: len(body) // 3])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_download_resumes_after_dropped_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(prep.time, "sleep", lambda s: None)
    data = bytes(range(256)) * 4000
    srv = _Server({"/f.bin": data}, drop_once={"/f.bin"})
    try:
        prep.download(f"{srv.base}/f.bin", tmp_path / "f.bin", len(data), retries=4, timeout=10)
    finally:
        srv.close()
    assert (tmp_path / "f.bin").read_bytes() == data and not (tmp_path / "f.bin.part").exists()
    assert srv.ranges[0] == ("/f.bin", 0) and srv.ranges[1][1] > 0          # second request resumed via Range


def _persisted(proc, sub="sub-02"):
    proc.mkdir(parents=True, exist_ok=True)
    for ses in ("ses-01", "ses-02"):
        for n in prep.processed_names(sub, ses):
            (proc / n).write_bytes(n.encode() * 50)
    counts = {k: 1 for k in ("train_trials", "val_trials", "test_trials", "n_pool_images", "n_val_images",
                             "n_test_images", "n_pool_concepts", "n_val_concepts", "test_repeats_min",
                             "test_repeats_max")}
    return {"schema": prep.SCHEMA, "status": "ok", "subject": sub, "counts": counts, "val_concepts_sha256": "v" * 64,
            "processed_files": prep.processed_file_records(proc, sub), "raw_files": []}


def test_verify_processed_checks_every_file_in_full(tmp_path):
    proc = tmp_path / "proc"
    recs = _persisted(proc)["processed_files"]
    assert prep.verify_processed(proc, "sub-02", recs) == []
    npy = proc / "sub-02_ses-01_train_eeg.npy"
    b = bytearray(npy.read_bytes())
    b[-1] ^= 1
    npy.write_bytes(bytes(b))                                        # same size, one bit flipped
    assert prep.verify_processed(proc, "sub-02", recs) == ["sub-02_ses-01_train_eeg.npy: sha256 differs from the manifest"]
    npy.write_bytes(b"short")
    assert "size" in prep.verify_processed(proc, "sub-02", recs)[0]
    npy.unlink()
    (proc / "sub-02_ses-03_test_eeg.npy").write_bytes(b"x")
    bad = prep.verify_processed(proc, "sub-02", recs)
    assert len(bad) == 1 and "missing ['sub-02_ses-01_train_eeg.npy']" in bad[0] and "sub-02_ses-03_test_eeg.npy" in bad[0]


def test_prepare_restores_persisted_files_without_network_else_rebuilds(tmp_path):
    proc, out = tmp_path / "working" / "processed" / "sub-02", tmp_path / "res" / "sub-02" / "preprocessing_manifest.json"
    man = _persisted(proc)
    rp.write_json(out, man)
    src = "/kaggle/input/x/processed/sub-02"
    args = ["--subject", "sub-02", "--work-dir", str(tmp_path / "nv"), "--processed-dir", str(proc),
            "--manifest-out", str(out), "--nemar-base", "http://127.0.0.1:9/unreachable", "--restored-from", src]
    before = {p.name: p.read_bytes() for p in proc.iterdir()}
    assert prep.main(args) == 0                                      # no network needed: verified in place
    man2 = rp.read_json(out)
    r = man2["restores"][-1]
    assert r["verified"] is True and r["problems"] == [] and r["restored_from"] == src and r["n_files"] == 12
    assert "rebuilds" not in man2 and man2["processed_files"] == man["processed_files"]
    assert {p.name: p.read_bytes() for p in proc.iterdir()} == before
    assert rp.check_processed(proc, "sub-02", out) == []

    # A bit flip in an EEG array passes the per-run check (array sizes only) but not the restore check, which
    # deletes the files and rebuilds; the rebuild here cannot reach NEMAR, so it fails and is recorded.
    npy = proc / "sub-02_ses-02_test_eeg.npy"
    b = bytearray(npy.read_bytes())
    b[0] ^= 1
    npy.write_bytes(bytes(b))
    assert rp.check_processed(proc, "sub-02", out) == []
    with pytest.raises(OSError):
        prep.main(args)
    man3 = rp.read_json(out)
    assert man3["status"] == "ok" and [x["verified"] for x in man3["restores"]] == [True, False]
    assert man3["restores"][-1]["problems"] == ["sub-02_ses-02_test_eeg.npy: sha256 differs from the manifest"]
    assert not list(proc.glob("sub-02_*"))                           # unverified data are never left behind
    failed = list(out.parent.glob("preprocessing_manifest.rebuild_failed_*.json"))
    assert len(failed) == 1 and rp.read_json(failed[0])["status"] == "failed"
    assert any("missing" in x for x in rp.check_processed(proc, "sub-02", out))   # runs refuse until rebuilt


# ==============================================================================================================
# Slow end-to-end tests
# ==============================================================================================================
@pytest.mark.slow
def test_synthetic_end_to_end_wrapper_run(tmp_path):
    args = ["--subject", "02", "--config", "C0", "--synthetic", "--epochs", "1", "--allow-dirty",
            "--results-root", str(tmp_path / "res"), "--checkpoint-root", str(tmp_path / "ck"),
            "--processed-dir", str(tmp_path), "--embeddings-dir", str(tmp_path)]
    assert rp.main(args) == 0
    d = tmp_path / "res" / "sub-02" / "C0_conformer_anchor_s42"
    assert rp.validate_run(d, "sub-02", "C0_conformer_anchor", 42, tmp_path / "ck" / "sub-02" / d.name) == []
    rec = rp.read_json(d / "run_record.json")
    assert rec["synthetic"] is True and rec["epochs_trained"] == 1 and rec["best_pt_sha256"]
    assert (tmp_path / "ck" / "sub-02" / d.name / "mvnn_whitening.npz").is_file()
    assert rp.main(args) == 0                                                   # resume: skipped
    assert len(pd.read_csv(tmp_path / "res" / "sub-02" / "attempts.csv")) == 1


N_TRAIN, N_TEST, TEST_REPS = 30, 10, 2


def _write_recording(path, onsets, numbers):
    import mne
    rng = np.random.default_rng(len(numbers))
    n = int((onsets[-1] + 3) * 1000)
    data = rng.normal(scale=1e-6, size=(63, n))
    t = np.arange(n) / 1000.0
    for o, k in zip(onsets, numbers):
        data[0] += 5e-5 * np.exp(-0.5 * ((t - (o + 0.15 + 0.02 * (k % 20))) / 0.015) ** 2)
    raw = mne.io.RawArray(data, mne.create_info(list(EXPECTED_63_CHANNELS), 1000.0, "eeg"), verbose=False)
    mne.export.export_raw(str(path), raw, fmt="bdf", overwrite=True, verbose=False)


def _write_events(path, onsets, numbers):
    pd.DataFrame({"onset": onsets, "sample": (np.array(onsets) * 1000).astype(int), "duration": 0.1,
                  "trial_type": "image", "tot_img_number": numbers, "img_category": [k % 10 + 1 for k in numbers],
                  "category_name": [f"cat{k % 10}" for k in numbers]}).to_csv(path, sep="\t", index=False)


@pytest.fixture(scope="module")
def fake_nemar(tmp_path_factory):
    """A fake THINGS-EEG2 subject (4 sessions x [test + 5 train runs]) served like NEMAR's HTTPS manifest."""
    pytest.importorskip("edfio", reason="edfio is required to write synthetic BDF files")
    bids = tmp_path_factory.mktemp("nemar") / "bids"
    rows = [{"stimulus_id": f"stim-train{n:05d}", "filename": f"training_images/{n:05d}_thing{n}/thing{n}_01b.jpg",
             "description": f'concept "{n:05d}_thing{n}"; original filename "thing{n}_01b.jpg".'}
            for n in range(1, N_TRAIN + 1)]
    rows += [{"stimulus_id": f"stim-test{n:03d}", "filename": f"test_images/{n:05d}_obj{n}/obj{n}_01b.jpg",
              "description": f'concept "{n:05d}_obj{n}"; original filename "obj{n}_01b.jpg".'} for n in range(1, N_TEST + 1)]
    (bids / "stimuli").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(bids / "stimuli" / "stimuli.tsv", sep="\t", index=False)
    for ses in prep.SESSIONS:
        eeg = bids / "sub-01" / ses / "eeg"
        eeg.mkdir(parents=True)
        for run in range(1, 6):
            nums = list(range((run - 1) * 6 + 1, run * 6 + 1))
            on = [2.0 + i for i in range(len(nums))]
            _write_recording(eeg / f"sub-01_{ses}_task-train_run-{run:02d}_eeg.bdf", on, nums)
            _write_events(eeg / f"sub-01_{ses}_task-train_run-{run:02d}_events.tsv", on, nums)
        nums = [n for _ in range(TEST_REPS) for n in range(1, N_TEST + 1)]
        on = [2.0 + i for i in range(len(nums))]
        _write_recording(eeg / f"sub-01_{ses}_task-test_eeg.bdf", on, nums)
        _write_events(eeg / f"sub-01_{ses}_task-test_events.tsv", on, nums)
        (eeg / f"sub-01_{ses}_task-test_eeg.vhdr").write_text("BrainVision duplicate (never downloaded)")
    files = {f"/files/{p.relative_to(bids).as_posix()}": p.read_bytes() for p in sorted(bids.rglob("*")) if p.is_file()}
    srv = _Server(files)
    entries = [{"path": k[len("/files/"):], "size": len(v), "checksum_algorithm": "git",
                "checksum": prep.git_blob_sha1(v), "bytes_url": f"{srv.base}{k}", "url": f"{srv.base}{k}"}
               for k, v in files.items()]
    srv.files["/nm000232/v1.1.1/manifest.json"] = json.dumps({"files": entries}).encode()
    yield {"base": f"{srv.base}/nm000232/v1.1.1", "bids": bids, "server": srv}
    srv.close()


@pytest.mark.slow
def test_prepare_subject_end_to_end_and_per_session_byte_identity(fake_nemar, tmp_path):
    work, out = tmp_path / "nv", tmp_path / "results" / "sub-01" / "preprocessing_manifest.json"
    args = ["--subject", "sub-01", "--work-dir", str(work), "--manifest-out", str(out), "--nemar-base",
            fake_nemar["base"], "--raw-hash-csv", str(tmp_path / "raw.csv"), "--keep-raw", "--skip-structure-check"]
    assert prep.main(args) == 0
    man = rp.read_json(out)
    assert man["status"] == "ok" and len(man["raw_files"]) == 49
    assert all(r["git_sha1"] == r["checksum"] for r in man["raw_files"])
    assert len(man["processed_files"]) == 24 and man["counts"]["test_trials"] == 4 * N_TEST * TEST_REPS
    assert man["counts"]["pool_trials"] == man["counts"]["train_trials"] + man["counts"]["val_trials"] == 4 * N_TRAIN
    assert man["counts"]["n_val_concepts"] == 2 and len(man["val_concepts"]) == 2
    assert not man["structure_checks"]["n_pool_images"]["ok"]                    # fake data: recorded, skipped
    assert set(man["build"]["config_keys_changed"]) <= set(prep.BUILD_DATASET_KEYS)
    assert len(pd.read_csv(tmp_path / "raw.csv")) == 49
    assert not any(p.suffix == ".vhdr" for p in (work / "raw").rglob("*"))
    processed = work / "processed_wide"
    assert rp.check_processed(processed, "sub-01", out) == []

    # Verification 2b: the four per-session build_epochs.py calls == one multi-session call, byte for byte.
    once = tmp_path / "once"
    r = subprocess.run(prep.build_command(work / "build_config_sub-01.yaml", "sub-01", list(prep.SESSIONS), once),
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    a = sorted(p.name for p in processed.iterdir())
    assert a == sorted(p.name for p in once.iterdir()) and len(a) == 24
    for name in a:
        assert (processed / name).read_bytes() == (once / name).read_bytes(), name

    # Resume with the persisted processed files present: verified in place; no request, no rebuild.
    srv = fake_nemar["server"]
    n_req, mtimes = len(srv.ranges), {p.name: p.stat().st_mtime_ns for p in processed.iterdir()}
    assert prep.main(args) == 0
    man2 = rp.read_json(out)
    assert len(srv.ranges) == n_req and {p.name: p.stat().st_mtime_ns for p in processed.iterdir()} == mtimes
    assert man2["restores"][-1]["verified"] is True and "rebuilds" not in man2

    # Persisted files missing -> rebuild from NEMAR, which must be byte-identical and is recorded as such.
    for p in processed.iterdir():
        p.unlink()
    assert prep.main(args) == 0
    man3 = rp.read_json(out)
    assert len(srv.ranges) == n_req + 49
    rb = man3["rebuilds"][-1]
    assert rb["identical"] is True and rb["raw_files_identical"] is True and rb["reason"] == "persisted processed files missing"
    assert man3["processed_files"] == man["processed_files"] and rp.check_processed(processed, "sub-01", out) == []

    # Persisted EEG array corrupted (same size) -> fails the full check -> byte-identical rebuild.
    npy = processed / "sub-01_ses-03_train_eeg.npy"
    b = bytearray(npy.read_bytes())
    b[-1] ^= 1
    npy.write_bytes(bytes(b))
    assert prep.main(args) == 0
    man4 = rp.read_json(out)
    assert man4["restores"][-1]["verified"] is False and "sub-01_ses-03_train_eeg.npy" in man4["restores"][-1]["problems"][0]
    assert man4["rebuilds"][-1]["identical"] is True
    assert man4["rebuilds"][-1]["reason"] == "persisted processed files failed verification"
    assert prep.verify_processed(processed, "sub-01", man["processed_files"]) == []

    # Without --keep-raw the raw session folders are deleted after each build.
    out3 = tmp_path / "results3" / "preprocessing_manifest.json"
    assert prep.main(["--subject", "sub-01", "--work-dir", str(tmp_path / "nv3"), "--manifest-out", str(out3),
                      "--nemar-base", fake_nemar["base"], "--skip-structure-check"]) == 0
    assert not (tmp_path / "nv3" / "raw" / "sub-01").exists()
    assert rp.read_json(out3)["processed_files"] == man["processed_files"]


@pytest.mark.slow
def test_prepare_list_only(fake_nemar, tmp_path, capsys):
    assert prep.main(["--subject", "sub-01", "--list-only", "--work-dir", str(tmp_path),
                      "--nemar-base", fake_nemar["base"]]) == 0
    out = capsys.readouterr().out
    assert "TOTAL sub-01: 48 files + stimuli.tsv" in out and "download check: OK" in out
    assert not list(tmp_path.glob("tmp*"))
