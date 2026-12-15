#!/usr/bin/env python3
"""
Phase 4: run ONE (subject, config, seed 42) training run with the unchanged Phase 3 code.

    python scripts/run_phase4.py --subject 02 --config C0 \\
        --processed-dir /tmp/nv/processed_wide/sub-02 --embeddings-dir /tmp/nv/emb/b32q --raw-root /tmp/nv/raw \\
        --results-root /kaggle/working/results/phase4 --checkpoint-root /kaggle/working/checkpoints/phase4 \\
        --require-tag phase4-go
    python scripts/run_phase4.py --subject 01 --config C0 --pilot ... --require-tag phase4-frozen   # the pilot
    python scripts/run_phase4.py --subject 02 --config A3 --dry-run ...      # resolved config vs Phase 3, runs nothing
    python scripts/run_phase4.py --check-env [--env-json logs/env.json]     # environment gate only (exit 1 on mismatch)
    python scripts/run_phase4.py --status --subjects sub-02 sub-03 --results-root ... --checkpoint-root ...
    # local tests only (no data, no GPU):
    python scripts/run_phase4.py --subject 02 --config C0 --synthetic --epochs 1 --allow-dirty ...

The config is built exactly as scripts/run_ablation.py built it in Phase 3 (configs/phase3/phase3_study.yaml +
configs/phase1_repro.yaml, src.training.ablation.build_variant_config). Only the allow-listed keys in PATH_KEYS
are overridden (subject and paths), and the code asserts that nothing else differs. Training and evaluation are
src.training.train_alignment.run_training, called exactly as src.training.ablation.run_study calls it, including
the injection of best_val_score into test_metrics.json.

Layout (run_name = <variant>_s<seed>, the Phase 3 convention):
    <results-root>/[pilot/]sub-XX/<run_name>/      test_metrics.json, provenance.json, run_record.json,
                                                   config.yaml, history.csv, run.log
    <results-root>/[pilot/]sub-XX/attempts.csv     one row per attempt (ok or failed)
    <results-root>/[pilot/]sub-XX/<run_name>.error.txt   tracebacks of failed attempts
    <results-root>/[pilot/]sub-XX/.staging/        runs in progress; renamed into place when complete
    <results-root>/[pilot/]sub-XX/.invalid/        half-finished or invalid runs moved aside (never deleted)
    <checkpoint-root>/[pilot/]sub-XX/<run_name>/   best.pt, mvnn_whitening.npz, config.yaml, history.csv, provenance.json

Resume: a run is skipped when validate_run() finds it complete; anything else is moved to .invalid/ and rerun.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.training.ablation import build_variant_config, load_study, set_dotted  # noqa: E402
from src.utils.config import ConfigDict, load_config  # noqa: E402

STUDY_PATH = ROOT / "configs/phase3/phase3_study.yaml"
PHASE3_MANIFEST = ROOT / "results/phase3_final/reproducibility_manifest.json"
PHASE3_MASTER_CSV = ROOT / "results/phase3_final/master_runs.csv"
PHASE3_CURVE_CSV = ROOT / "results/phase3_final/phase3_repeat_curve.csv"
REQUIREMENTS = ROOT / "kaggle/requirements_phase4.txt"

CONFIG_IDS: Dict[str, str] = {          # run order (C0 first, the anchor)
    "C0": "C0_conformer_anchor", "A1": "A1_eegnet", "A3": "A3_gnn_conformer", "B1": "B1_clip_only",
    "B2": "B2_dino_only", "C2": "C2_mlp_head", "D2": "D2_mvnn_fixed_005", "D3": "D3_no_mvnn",
}
VARIANT_TO_ID = {v: k for k, v in CONFIG_IDS.items()}
ALL_SUBJECTS = [f"sub-{i:02d}" for i in range(1, 11)]
PILOT_SUBJECT = "sub-01"
NEW_SUBJECTS = [s for s in ALL_SUBJECTS if s != PILOT_SUBJECT]
SEED = 42
K_CURVE = (1, 2, 5, 10, 20, 40)

# The only config keys Phase 4 may change (dotted). Everything else must equal the Phase 3 config.
PATH_KEYS = (
    "dataset.subject", "dataset.subjects", "dataset.bids_root", "dataset.stimuli_dir", "dataset.stimuli_tsv",
    "dataset.training_zip", "dataset.training_images_dir", "dataset.test_images_dir",
    "dataset.processed_dir", "dataset.embeddings_dir", "training.checkpoint_dir", "retrieval.results_dir",
)
# Added to the saved config.yaml by run_training at runtime (match_model_to_data), also in Phase 3.
RUNTIME_KEYS = ("eeg_model.ch_names",)
SYNTHETIC_KEYS = ("training.epochs",)    # --synthetic --epochs N (local tests only)

RECORD_SCHEMA = "neurovision-phase4-run-record/1"
ATTEMPT_FIELDS = ["utc_start", "utc_end", "subject", "config_id", "variant", "seed", "run_name", "status",
                  "wall_clock_s", "git_commit", "git_tag", "kaggle_run_type", "error"]


class Phase4Error(RuntimeError):
    """A Phase 4 guard failed. The message says what to do."""


# --------------------------------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------------------------------
def parse_subject(s: str | int) -> str:
    """'2', '02', 'sub-02' -> 'sub-02'. Only sub-01 ... sub-10 exist in Phase 4."""
    t = str(s).strip().lower()
    t = t[4:] if t.startswith("sub-") else t
    if not t.isdigit():
        raise ValueError(f"Invalid subject {s!r}: use 01-10 or sub-01 ... sub-10.")
    sub = f"sub-{int(t):02d}"
    if sub not in ALL_SUBJECTS:
        raise ValueError(f"Invalid subject {s!r}: Phase 4 covers sub-01 ... sub-10 only.")
    return sub


def parse_config(s: str) -> Tuple[str, str]:
    """'C0' or 'C0_conformer_anchor' (any case for the ID) -> ('C0', 'C0_conformer_anchor')."""
    t = str(s).strip()
    if t.upper() in CONFIG_IDS:
        return t.upper(), CONFIG_IDS[t.upper()]
    if t in VARIANT_TO_ID:
        return VARIANT_TO_ID[t], t
    raise ValueError(f"Invalid config {s!r}: use one of {', '.join(CONFIG_IDS)} (or the Phase 3 variant name).")


def run_name_for(variant: str, seed: int) -> str:
    return f"{variant}_s{int(seed)}"


# --------------------------------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_file(path: Path | str) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def flatten(d: Any, prefix: str = "") -> Dict[str, Any]:
    """{'a': {'b': 1}} -> {'a.b': 1}. Lists and scalars are leaves."""
    if not isinstance(d, dict):
        return {prefix: d}
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v:
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def config_diff(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    """Dotted keys whose values differ between two (nested) configs, including keys present in only one."""
    fa, fb = flatten(_plain(a)), flatten(_plain(b))
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, "<missing>") != fb.get(k, "<missing>"))


def _plain(cfg: Any) -> Dict[str, Any]:
    return cfg.to_dict() if hasattr(cfg, "to_dict") else copy.deepcopy(dict(cfg))


def assert_config_equivalent(cfg: Dict[str, Any], ref: Dict[str, Any], allowed: Iterable[str]) -> List[str]:
    """Raise Phase4Error if cfg differs from ref outside `allowed`; return the differing (allowed) keys."""
    allowed = set(allowed)
    diff = config_diff(cfg, ref)
    bad = [k for k in diff if k not in allowed]
    if bad:
        fa, fb = flatten(_plain(cfg)), flatten(_plain(ref))
        lines = [f"  {k}: phase4={fa.get(k, '<missing>')!r} phase3={fb.get(k, '<missing>')!r}" for k in bad]
        raise Phase4Error("Config differs from Phase 3 outside the allow-list:\n" + "\n".join(lines))
    return diff


# --------------------------------------------------------------------------------------------------------------
# Config: the exact Phase 3 path + the allow-listed Phase 4 overrides
# --------------------------------------------------------------------------------------------------------------
def load_phase3_study() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    study = load_study(STUDY_PATH)
    names = [v["name"] for v in study["variants"]]
    if names != list(CONFIG_IDS.values()):
        raise Phase4Error(f"{STUDY_PATH.relative_to(ROOT)} variants {names} != expected {list(CONFIG_IDS.values())}")
    base = load_config(ROOT / study["base_config"]).to_dict()
    return study, base


def phase3_config(variant: str, seed: int = SEED) -> ConfigDict:
    """The config src.training.ablation.run_study built for this variant/seed in Phase 3 (default results root)."""
    study, base = load_phase3_study()
    v = next(x for x in study["variants"] if x["name"] == variant)
    cfg = build_variant_config(base, study["common"], v.get("overrides"), seed, run_name_for(variant, seed),
                               study.get("cache_root"))
    cfg["training"]["checkpoint_dir"] = str(Path(base["training"]["checkpoint_dir"]) / study["study"])
    cfg["retrieval"]["results_dir"] = str(Path(base["retrieval"]["results_dir"]) / study["study"])
    return cfg


def phase4_overrides(subject: str, *, processed_dir: str, embeddings_dir: str, raw_root: str,
                     results_dir: str, checkpoint_dir: str) -> Dict[str, Any]:
    raw = Path(raw_root)
    return {
        "dataset.subject": subject,
        "dataset.subjects": [subject],
        "dataset.bids_root": str(raw),                       # informational: training reads processed_dir only
        "dataset.stimuli_dir": str(raw / "stimuli"),
        "dataset.stimuli_tsv": str(raw / "stimuli" / "stimuli.tsv"),
        "dataset.training_zip": None,                        # as in Phase 3
        "dataset.training_images_dir": None,                 # images are never read in Phase 4 (feature cache)
        "dataset.test_images_dir": None,
        "dataset.processed_dir": str(processed_dir),
        "dataset.embeddings_dir": str(embeddings_dir),
        "training.checkpoint_dir": str(checkpoint_dir),
        "retrieval.results_dir": str(results_dir),
    }


def build_phase4_config(subject: str, config_id: str, seed: int = SEED, *, processed_dir: str, embeddings_dir: str,
                        raw_root: str, results_dir: str, checkpoint_dir: str,
                        epochs: Optional[int] = None) -> Tuple[ConfigDict, List[str]]:
    """Phase 3 config for (config_id, seed) + allow-listed Phase 4 overrides. Returns (cfg, differing keys)."""
    _, variant = parse_config(config_id)
    ref = phase3_config(variant, seed)
    cfg = copy.deepcopy(_plain(ref))
    over = phase4_overrides(subject, processed_dir=processed_dir, embeddings_dir=embeddings_dir, raw_root=raw_root,
                            results_dir=results_dir, checkpoint_dir=checkpoint_dir)
    for k, v in over.items():
        if k not in PATH_KEYS:
            raise Phase4Error(f"override {k} is not allow-listed")
        set_dotted(cfg, k, v)
    allowed = set(PATH_KEYS)
    if epochs:
        cfg["training"]["epochs"] = int(epochs)
        allowed |= set(SYNTHETIC_KEYS)
    diff = assert_config_equivalent(cfg, ref, allowed)
    return ConfigDict(cfg), diff


# --------------------------------------------------------------------------------------------------------------
# Environment gate (pins from kaggle/requirements_phase4.txt)
# --------------------------------------------------------------------------------------------------------------
def read_pins(path: Path = REQUIREMENTS) -> Dict[str, Any]:
    """{'assert': {name: value}, 'install': {name: version}, 'local': [names]} from the requirements file."""
    pins: Dict[str, Any] = {"assert": {}, "install": {}, "local": []}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("#assert "):
            spec = line[len("#assert "):].split("  ")[0].strip()
            name, value = (x.strip() for x in spec.split("==", 1))
            pins["assert"][name] = value
        elif line.startswith("#local "):
            pins["local"].append(line[len("#local "):].split()[0])
        elif line and not line.startswith("#"):
            name, version = (x.strip() for x in line.split("#")[0].split("==", 1))
            pins["install"][name] = version
    for need in ("python", "torch", "cuda", "gpu"):
        if need not in pins["assert"]:
            raise Phase4Error(f"{path}: missing '#assert {need}==...'")
    return pins


PACKAGE_PINS = ("numpy", "scipy", "pandas", "PyYAML", "mne", "torch_geometric")


def package_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def observed_environment() -> Dict[str, Any]:
    """Everything the environment gate and run_record.json need. Imports torch."""
    import torch

    cuda = torch.cuda.is_available()
    env: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "cuda_available": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if cuda else None,
        "gpu_driver": None,
        "kaggle_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "packages": {p: package_version(p) for p in PACKAGE_PINS},
    }
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        if q.returncode == 0:
            env["gpu_driver"] = q.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return env


def check_environment(env: Dict[str, Any], pins: Dict[str, Any]) -> List[str]:
    """Mismatches between the observed environment and the #assert pins (empty list = pass)."""
    a, bad = pins["assert"], []
    if env["python_major_minor"] != a["python"]:
        bad.append(f"python {env['python']} (need {a['python']}.x)")
    if env["torch"] != a["torch"]:
        bad.append(f"torch {env['torch']} (need {a['torch']})")
    if env["cuda"] != a["cuda"] or not env["cuda_available"]:
        bad.append(f"CUDA {env['cuda']} available={env['cuda_available']} (need {a['cuda']}, available)")
    if env["gpu"] != a["gpu"]:
        bad.append(f"GPU {env['gpu']} (need {a['gpu']})")
    for name, want in a.items():
        if name in ("python", "torch", "cuda", "gpu"):
            continue
        got = env["packages"].get(name, package_version(name))
        if got != want:
            bad.append(f"{name} {got} (need {want})")
    return bad


def constraints_text(pins: Dict[str, Any]) -> str:
    """pip constraints that freeze every asserted package at its pinned version (used with pip install -c)."""
    skip = {"python", "cuda", "gpu"}
    return "".join(f"{n}=={v}\n" for n, v in pins["assert"].items() if n not in skip)


# --------------------------------------------------------------------------------------------------------------
# Git
# --------------------------------------------------------------------------------------------------------------
def _git(*args: str) -> Optional[str]:
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def resolve_tag(tag: str) -> Optional[str]:
    return _git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")


def git_state(require_tag: Optional[str] = None) -> Dict[str, Any]:
    status = _git("status", "--porcelain")
    tags = _git("tag", "--points-at", "HEAD")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "tags_at_head": sorted(tags.split()) if tags else [],
        "tag": require_tag,
        "tag_commit": resolve_tag(require_tag) if require_tag else None,
    }


# --------------------------------------------------------------------------------------------------------------
# Phase 3 references (read from the committed Phase 3 manifest, never retyped)
# --------------------------------------------------------------------------------------------------------------
def phase3_hashes() -> Dict[str, Any]:
    return read_json(PHASE3_MANIFEST)["common_environment"]["hashes"]


def phase3_cache_sha256() -> Dict[str, str]:
    return {fn: rec["sha256"] for fn, rec in phase3_hashes()["visual_feature_cache"].items()}


def check_visual_cache(emb_dir: Path) -> Tuple[Dict[str, Optional[str]], List[str]]:
    got = {fn: sha256_file(Path(emb_dir) / fn) for fn in phase3_cache_sha256()}
    bad = [f"{fn}: sha256 {got[fn]} != Phase 3 {want}" for fn, want in phase3_cache_sha256().items() if got[fn] != want]
    return got, bad


def check_processed(processed_dir: Path, subject: str, manifest_path: Path) -> List[str]:
    """Processed files on disk vs the subject's preprocessing_manifest.json (meta/info SHA-256, npy size)."""
    if not manifest_path.is_file():
        return [f"{manifest_path} missing: run scripts/phase4_prepare_subject.py first"]
    man = read_json(manifest_path)
    if man.get("subject") != subject or man.get("status") != "ok":
        return [f"{manifest_path}: subject={man.get('subject')} status={man.get('status')} (need {subject}, ok)"]
    if any(not r.get("identical") for r in man.get("rebuilds", [])):
        return [f"{manifest_path}: a resume rebuild was not byte-identical to the first build (escalate to P5)"]
    want = {r["name"]: r for r in man["processed_files"]}
    have = {p.name for p in Path(processed_dir).glob(f"{subject}_ses-*_*") if p.is_file()}
    bad = []
    if have != set(want):
        bad.append(f"processed files differ from the manifest: missing {sorted(set(want) - have)}, "
                   f"extra {sorted(have - set(want))}")
    for name in sorted(set(want) & have):
        p, rec = Path(processed_dir) / name, want[name]
        if p.stat().st_size != rec["size_bytes"]:
            bad.append(f"{name}: size {p.stat().st_size} != manifest {rec['size_bytes']}")
        elif not name.endswith("_eeg.npy") and sha256_file(p) != rec["sha256"]:
            bad.append(f"{name}: sha256 differs from the manifest")
    return bad


# --------------------------------------------------------------------------------------------------------------
# Run validity (resume)
# --------------------------------------------------------------------------------------------------------------
def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_run(run_dir: Path, subject: str, variant: str, seed: int,
                 ckpt_dir: Optional[Path] = None) -> List[str]:
    """Problems that make a finished run unusable (empty list = valid, the run is skipped on resume)."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return ["missing"]
    problems: List[str] = []
    try:
        rec = read_json(run_dir / "run_record.json")
    except (OSError, ValueError) as e:
        return [f"run_record.json unreadable ({type(e).__name__})"]
    expect = {"status": "ok", "subject": subject, "variant": variant, "seed": int(seed),
              "run_name": run_name_for(variant, seed)}
    problems += [f"run_record {k}={rec.get(k)!r} (need {v!r})" for k, v in expect.items() if rec.get(k) != v]
    try:
        tm = read_json(run_dir / "test_metrics.json")
        m, sig = tm["metrics"], tm["signal_averaged"]
        allr, curve = sig["all_repeats"], sig["curve"]
        need = [m["e2i_recall@1"], m["trial_e2i_recall@1"], allr["recall@1"], allr["recall@5"],
                allr["recall@10"], allr["mrr"], tm["best_val_score"]]
        if not all(_finite(x) for x in need) or not isinstance(tm["best_epoch"], int):
            problems.append("test_metrics.json has non-finite metrics or no best_epoch")
        if tm.get("run_name") != run_name_for(variant, seed):
            problems.append(f"test_metrics run_name={tm.get('run_name')!r}")
        want_k = [str(k) for k in K_CURVE if k <= int(sig.get("min_repeats", 0))] or ["1"]
        missing_k = [k for k in want_k if not _finite((curve.get(k) or {}).get("recall@1"))]
        if missing_k:
            problems.append(f"test_metrics curve missing k={missing_k}")
    except (OSError, ValueError, KeyError, TypeError) as e:
        problems.append(f"test_metrics.json invalid ({type(e).__name__}: {e})")
    try:
        prov = read_json(run_dir / "provenance.json")
        if int(prov["seeds"]["training_seed"]) != int(seed):
            problems.append(f"provenance training_seed={prov['seeds']['training_seed']}")
    except (OSError, ValueError, KeyError, TypeError) as e:
        problems.append(f"provenance.json invalid ({type(e).__name__})")
    for fn in ("config.yaml", "history.csv"):
        if not (run_dir / fn).is_file():
            problems.append(f"{fn} missing")
    if ckpt_dir is not None and (Path(ckpt_dir) / "best.pt").is_file():
        if sha256_file(Path(ckpt_dir) / "best.pt") != rec.get("best_pt_sha256"):
            problems.append("checkpoint best.pt SHA-256 differs from run_record.json")
    return problems


def subject_dirs(results_root: Path, checkpoint_root: Path, subject: str, pilot: bool) -> Tuple[Path, Path]:
    sub = Path("pilot") / subject if pilot else Path(subject)
    return Path(results_root) / sub, Path(checkpoint_root) / sub


def run_status(results_root: Path, checkpoint_root: Path, subject: str, config_id: str, seed: int = SEED,
               pilot: bool = False) -> str:
    _, variant = parse_config(config_id)
    subj, ck = subject_dirs(results_root, checkpoint_root, subject, pilot)
    name = run_name_for(variant, seed)
    problems = validate_run(subj / name, subject, variant, seed, ck / name)
    return "ok" if not problems else ("missing" if problems == ["missing"] else "invalid")


def status_grid(results_root: Path, checkpoint_root: Path, subjects: List[str], pilot: bool = False,
                configs: Optional[List[str]] = None) -> Dict[str, Dict[str, str]]:
    configs = configs or list(CONFIG_IDS)
    return {s: {c: run_status(results_root, checkpoint_root, s, c, SEED, pilot) for c in configs} for s in subjects}


def format_grid(grid: Dict[str, Dict[str, str]]) -> str:
    mark = {"ok": "ok", "missing": "-", "invalid": "INVALID"}
    configs = list(next(iter(grid.values())).keys()) if grid else list(CONFIG_IDS)
    lines = ["subject  " + " ".join(f"{c:>7}" for c in configs) + "   done"]
    for s, row in grid.items():
        n = sum(v == "ok" for v in row.values())
        lines.append(f"{s:8} " + " ".join(f"{mark[row[c]]:>7}" for c in configs) + f"   {n}/{len(configs)}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------------------------------
def _quarantine(path: Path, invalid_root: Path, why: str) -> Optional[Path]:
    """Move a half-finished / invalid directory aside (never delete)."""
    if not path.exists():
        return None
    invalid_root.mkdir(parents=True, exist_ok=True)
    dst = invalid_root / f"{path.name}__{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    shutil.move(str(path), str(dst))
    print(f"   moved {path} -> {dst} ({why})")
    return dst


def _append_attempt(subj_dir: Path, row: Dict[str, Any]) -> None:
    subj_dir.mkdir(parents=True, exist_ok=True)
    path = subj_dir / "attempts.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ATTEMPT_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in ATTEMPT_FIELDS})


def _completed_commits(subj_dir: Path) -> Dict[str, Optional[str]]:
    """run_name -> git commit of every VALID completed run (invalid ones are quarantined when rerun)."""
    out = {}
    for rec_path in sorted(subj_dir.glob("*/run_record.json")):
        try:
            rec = read_json(rec_path)
            ok = not validate_run(rec_path.parent, rec["subject"], rec["variant"], int(rec["seed"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if ok:
            out[rec_path.parent.name] = rec.get("git_commit")
    return out


def execute_run(subject: str, config_id: str, seed: int = SEED, *, results_root: Path, checkpoint_root: Path,
                processed_dir: Path, embeddings_dir: Path, raw_root: Path = Path("/tmp/nv/raw"),
                pilot: bool = False, synthetic: bool = False, epochs: Optional[int] = None,
                allow_dirty: bool = False, require_tag: Optional[str] = None,
                preprocessing_manifest: Optional[Path] = None,
                runner: Optional[Callable[[Any, bool], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Guards -> (skip if valid) -> run_training into .staging -> run_record.json -> atomic rename."""
    subject = parse_subject(subject)
    config_id, variant = parse_config(config_id)
    seed = int(seed)
    if (subject == PILOT_SUBJECT) != bool(pilot):
        raise Phase4Error("sub-01 runs only as the pilot (--pilot), and the pilot runs only sub-01.")
    if pilot and (config_id != "C0" or seed != SEED):
        raise Phase4Error("The pilot is sub-01 / C0 / seed 42 only.")
    if seed != SEED and not synthetic:
        raise Phase4Error(f"Phase 4 uses training seed {SEED} only.")
    if epochs and not synthetic:
        raise Phase4Error("--epochs is for local --synthetic tests only.")

    run_name = run_name_for(variant, seed)
    subj_dir, ck_subj = subject_dirs(results_root, checkpoint_root, subject, pilot)
    run_dir, staging_root, ckpt_dir = subj_dir / run_name, subj_dir / ".staging", ck_subj / run_name
    t0, start = time.time(), utc_now()
    git = git_state(require_tag)
    attempt = {"utc_start": start, "subject": subject, "config_id": config_id, "variant": variant, "seed": seed,
               "run_name": run_name, "git_commit": git["commit"], "git_tag": require_tag or "",
               "kaggle_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")}

    def fail(msg: str, status: str = "guard_failed") -> Dict[str, Any]:
        attempt.update(utc_end=utc_now(), status=status, wall_clock_s=round(time.time() - t0, 1),
                       error=msg.replace("\n", " | ")[:2000])
        _append_attempt(subj_dir, attempt)
        with open(subj_dir / f"{run_name}.error.txt", "a", encoding="utf-8") as f:
            f.write(f"===== {attempt['utc_end']} {status} (commit {git['commit']})\n{msg}\n")
        print(f"   FAILED ({status}): {msg}")
        return {"status": "failed", "run_name": run_name, "error": msg}

    # Guard: one commit per subject folder (completed runs are never mixed across commits).
    if not git["commit"]:
        return fail("git commit could not be determined (run from a git clone of the repo)")
    other = {n: c for n, c in _completed_commits(subj_dir).items() if c != git["commit"]}
    if other:
        return fail(f"completed runs in {subj_dir} were made with another commit: {other}; "
                    f"this checkout is {git['commit']}. Do not mix commits within a subject.")
    if not validate_run(run_dir, subject, variant, seed, ckpt_dir):
        print(f"   {subject} {run_name}: already complete - skipping")
        return {"status": "skipped", "run_name": run_name, "run_dir": run_dir}

    # Guards: code state, environment, inputs.
    if require_tag and git["tag_commit"] != git["commit"]:
        return fail(f"HEAD {git['commit']} is not tag {require_tag} ({git['tag_commit']})")
    if git["dirty"] and not allow_dirty:
        return fail("git tree is dirty (uncommitted changes); Phase 4 runs need a clean checkout")
    env = observed_environment()
    cache_sha: Dict[str, Optional[str]] = {}
    prep_sha = None
    if not synthetic:
        if env["kaggle_run_type"] != "Batch":
            return fail(f"KAGGLE_KERNEL_RUN_TYPE={env['kaggle_run_type']!r}: real runs need a committed Kaggle "
                        "version (Save Version -> Save & Run All).")
        bad = check_environment(env, read_pins())
        if bad:
            return fail("environment mismatch: " + "; ".join(bad))
        cache_sha, bad = check_visual_cache(Path(embeddings_dir))
        if bad:
            return fail("visual feature cache mismatch: " + "; ".join(bad))
        prep = Path(preprocessing_manifest) if preprocessing_manifest else subj_dir / "preprocessing_manifest.json"
        bad = check_processed(Path(processed_dir), subject, prep)
        if bad:
            return fail("processed data do not match the preprocessing manifest: " + "; ".join(bad))
        prep_sha = sha256_file(prep)

    try:
        cfg, diff = build_phase4_config(subject, config_id, seed, processed_dir=str(processed_dir),
                                        embeddings_dir=str(embeddings_dir), raw_root=str(raw_root),
                                        results_dir=str(staging_root), checkpoint_dir=str(ck_subj),
                                        epochs=epochs if synthetic else None)
    except Phase4Error as e:
        return fail(str(e))

    # Move anything half-finished aside, then run into .staging/<run_name>.
    for path, root, why in ((run_dir, subj_dir / ".invalid", "invalid run"),
                            (staging_root / run_name, subj_dir / ".invalid", "half-finished staging"),
                            (ckpt_dir, ck_subj / ".invalid", "stale checkpoint dir")):
        _quarantine(path, root, why)
    staging = staging_root / run_name
    staging.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(staging / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s"))
    handler.setLevel(logging.INFO)
    nv_logger = logging.getLogger("neurovision")
    nv_logger.addHandler(handler)
    try:
        nv_logger.info(f"phase4 {subject} {run_name} commit={git['commit']} tag={require_tag} "
                       f"config keys overridden: {diff}")
        if runner is None:
            from src.training.train_alignment import run_training as runner  # noqa: N806
        res = runner(cfg, synthetic)
        # Exactly as src.training.ablation.run_study: inject the best validation score.
        tm_path = staging / "test_metrics.json"
        test_json = json.loads(tm_path.read_text())
        test_json["best_val_score"] = float(res.get("best_score", float("nan")))
        tm_path.write_text(json.dumps(test_json, indent=2))
        for fn in ("config.yaml", "history.csv"):
            shutil.copy2(ckpt_dir / fn, staging / fn)
        history = res.get("history") or []
        saved_cfg = yaml.safe_load((staging / "config.yaml").read_text(encoding="utf-8"))
        record = {
            "schema": RECORD_SCHEMA, "status": "ok",
            "subject": subject, "config_id": config_id, "variant": variant, "seed": seed, "run_name": run_name,
            "pilot": bool(pilot), "synthetic": bool(synthetic),
            "utc_start": start, "utc_end": utc_now(), "wall_clock_s": round(time.time() - t0, 1),
            "epochs_trained": len(history), "best_epoch": test_json.get("best_epoch"),
            "best_val_mrr": test_json["best_val_score"],
            "git_commit": git["commit"], "git_dirty": git["dirty"], "git_tag": require_tag,
            "git_tag_commit": git["tag_commit"], "git_tags_at_head": git["tags_at_head"],
            "kaggle_run_type": env["kaggle_run_type"], "environment": env,
            "best_pt_sha256": sha256_file(ckpt_dir / "best.pt"),
            "mvnn_whitening_sha256": sha256_file(ckpt_dir / "mvnn_whitening.npz"),
            "config_yaml_sha256": sha256_file(staging / "config.yaml"),
            "resolved_config_sha256": sha256_json(saved_cfg),
            "config_keys_overridden": diff,
            "visual_feature_cache_sha256": cache_sha,
            "preprocessing_manifest_sha256": prep_sha,
            "paths": {"processed_dir": str(processed_dir), "embeddings_dir": str(embeddings_dir),
                      "results_dir": str(run_dir), "checkpoint_dir": str(ckpt_dir)},
            "command": sys.argv,
        }
        write_json(staging / "run_record.json", record)       # written last: marks the staging dir complete
    except Exception:  # noqa: BLE001 - every failure is recorded, the half-finished run stays in .staging
        return fail(traceback.format_exc(), status="failed")
    finally:
        nv_logger.removeHandler(handler)
        handler.close()

    os.replace(staging, run_dir)                              # atomic within one filesystem
    problems = validate_run(run_dir, subject, variant, seed, ckpt_dir)
    if problems:
        return fail(f"finalised run failed validation: {problems}", status="failed")
    attempt.update(utc_end=record["utc_end"], status="ok", wall_clock_s=record["wall_clock_s"], error="")
    _append_attempt(subj_dir, attempt)
    print(f"   {subject} {run_name}: done in {record['wall_clock_s'] / 60:.1f} min -> {run_dir}")
    return {"status": "ok", "run_name": run_name, "run_dir": run_dir, "record": record}


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------
def _print_env(env: Dict[str, Any], pins: Dict[str, Any], bad: List[str]) -> None:
    print(f"python {env['python']} | torch {env['torch']} | CUDA {env['cuda']} | cuDNN {env['cudnn']} | "
          f"GPU {env['gpu']} ({env['gpu_memory_gb']} GB, driver {env['gpu_driver']}) | "
          f"run type {env['kaggle_run_type']}")
    print("packages: " + ", ".join(f"{k} {v}" for k, v in env["packages"].items()))
    print("pins:     " + ", ".join(f"{k}=={v}" for k, v in pins["assert"].items()))
    print("ENVIRONMENT OK" if not bad else "ENVIRONMENT MISMATCH:\n  " + "\n  ".join(bad))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", help="01 ... 10 or sub-01 ... sub-10")
    ap.add_argument("--config", help="C0, A1, A3, B1, B2, C2, D2, D3")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pilot", action="store_true", help="sub-01 / C0 / seed 42 into <results-root>/pilot/")
    ap.add_argument("--processed-dir", default="/tmp/nv/processed_wide")
    ap.add_argument("--embeddings-dir", default="/tmp/nv/emb/b32q")
    ap.add_argument("--raw-root", default="/tmp/nv/raw", help="where phase4_prepare_subject.py put the raw BIDS files")
    ap.add_argument("--results-root", default="results/phase4")
    ap.add_argument("--checkpoint-root", default="checkpoints/phase4")
    ap.add_argument("--preprocessing-manifest", help="default: <results-root>/[pilot/]sub-XX/preprocessing_manifest.json")
    ap.add_argument("--require-tag", help="stop unless HEAD is this tag (phase4-frozen for the pilot, phase4-go after)")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved config vs Phase 3; run nothing")
    ap.add_argument("--check-env", action="store_true", help="only check the environment against the pins")
    ap.add_argument("--env-json", help="with --check-env: also write the observed environment here")
    ap.add_argument("--status", action="store_true", help="print the subjects x configs status grid")
    ap.add_argument("--subjects", nargs="+", help="with --status")
    t = ap.add_argument_group("local tests only")
    t.add_argument("--synthetic", action="store_true", help="synthetic data (no dataset, no GPU, no env gate)")
    t.add_argument("--epochs", type=int, help="with --synthetic: override training.epochs")
    t.add_argument("--allow-dirty", action="store_true", help="allow uncommitted changes (local tests)")
    a = ap.parse_args(argv)

    if a.check_env:
        pins, env = read_pins(), observed_environment()
        bad = check_environment(env, pins)
        _print_env(env, pins, bad)
        if a.env_json:
            write_json(Path(a.env_json), {"environment": env, "pins": pins, "mismatches": bad})
        return 1 if bad else 0
    if a.status:
        subs = [parse_subject(s) for s in (a.subjects or NEW_SUBJECTS)]
        grid = status_grid(Path(a.results_root), Path(a.checkpoint_root), subs, pilot=a.pilot,
                           configs=["C0"] if a.pilot else None)
        print(format_grid(grid))
        return 0
    if not (a.subject and a.config):
        ap.error("--subject and --config are required (or use --check-env / --status)")
    if a.dry_run:
        sub, (cid, variant) = parse_subject(a.subject), parse_config(a.config)
        subj_dir, ck_subj = subject_dirs(Path(a.results_root), Path(a.checkpoint_root), sub, a.pilot)
        cfg, diff = build_phase4_config(sub, cid, a.seed, processed_dir=a.processed_dir,
                                        embeddings_dir=a.embeddings_dir, raw_root=a.raw_root,
                                        results_dir=str(subj_dir / ".staging"), checkpoint_dir=str(ck_subj),
                                        epochs=a.epochs if a.synthetic else None)
        fc, fr = flatten(_plain(cfg)), flatten(_plain(phase3_config(variant, a.seed)))
        print(f"{sub} {cid} ({variant}) seed {a.seed} -> {subj_dir / run_name_for(variant, a.seed)}")
        print("config keys that differ from the Phase 3 build (all allow-listed):")
        for k in diff:
            print(f"  {k}: {fr.get(k, '<missing>')!r} -> {fc.get(k, '<missing>')!r}")
        print("status:", run_status(Path(a.results_root), Path(a.checkpoint_root), sub, cid, a.seed, a.pilot))
        return 0
    out = execute_run(a.subject, a.config, a.seed, results_root=Path(a.results_root),
                      checkpoint_root=Path(a.checkpoint_root), processed_dir=Path(a.processed_dir),
                      embeddings_dir=Path(a.embeddings_dir), raw_root=Path(a.raw_root), pilot=a.pilot,
                      synthetic=a.synthetic, epochs=a.epochs, allow_dirty=a.allow_dirty,
                      require_tag=a.require_tag,
                      preprocessing_manifest=Path(a.preprocessing_manifest) if a.preprocessing_manifest else None)
    return 0 if out["status"] in ("ok", "skipped") else 1


if __name__ == "__main__":
    sys.exit(main())
