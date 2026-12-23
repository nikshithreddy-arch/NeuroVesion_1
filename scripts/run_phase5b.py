#!/usr/bin/env python3
"""
Phase 5B: run ONE (subject, V3, V4 or V5, seed 42) training run with the unchanged Phase 3/4 code, changing only the
visual-feature cache (docs/PHASE5B_PLAN.md). Derived from the frozen 5A wrapper, scripts/run_phase5.py.

    python scripts/run_phase5b.py --subject 02 --config V3 --processed-dir /tmp/nv/processed_wide/sub-02 \\
        --embeddings-dir /tmp/nv/emb/h14b11cls --results-root /kaggle/working/results/phase5b \\
        --checkpoint-root /kaggle/working/checkpoints/phase5b --require-tag phase5b-go
    python scripts/run_phase5b.py --subject 01 --config V2 --pilot --embeddings-dir /tmp/nv/emb/h14b11mean ... \\
        --require-tag phase5b-frozen                                         # the pilot, into results/phase5b/pilot/
    python scripts/run_phase5b.py --subject 02 --config V4 --dry-run ...     # resolved config vs B1, runs nothing
    python scripts/run_phase5b.py --check-env [--env-json logs/env.json]     # environment gate only
    python scripts/run_phase5b.py --status --subjects sub-02 sub-03 --results-root ... --checkpoint-root ...
    # local smoke test only (synthetic data, no GPU):
    python scripts/run_phase5b.py --subject 02 --config V5 --synthetic --epochs 1 --allow-dirty ...

A thin wrapper around scripts/run_phase4.py, as 5A. What differs from 5A:
  * variants (configs/phase5b/*.yaml): V3 (B11-CLS), V4 (B32-patch) and V5 (B32-CLS) are the Phase 3/4 B1_clip_only
    config with dataset.embeddings_dir pointed at the new 1280-D cache. 5A V2 runs only as the sub-01 pilot, on the
    frozen h14b11mean cache (wrapper-equivalence gate, never analysed);
  * the visual cache is checked against PHASE5B_CACHE_SHA256 below (section 4.6; the pilot: 5A section 4.6);
  * the trainable parameter count must be 4,534,545: asserted at startup from the resolved config, and again on the
    "params=" line the training code logs;
  * kaggle/requirements_phase5.txt is reused unchanged; its SHA-256 is checked;
  * subject runs need tag phase5b-go on the phase5b-frozen commit, and the Phase 4 validation-concept split;
  * real runs need --kaggle-account (the notebook's KAGGLE_ACCOUNT), stored in run_record.json;
  * a finished run counts (skip on resume, status "ok") only if its best.pt exists and matches the recorded SHA-256
    (run_phase4.validate_run alone accepts a run whose best.pt is missing).

While any section 4.6 hash is TBD, every run except --synthetic stops immediately.
Output layout as Phase 4: <results-root>/[pilot/]sub-XX/<variant>_s42/.
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import logging
import os
import re
import shutil
import sys
import time
import traceback
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml  # noqa: E402

import run_phase4 as rp  # noqa: E402
import run_phase5 as r5  # noqa: E402  (frozen 5A: the pilot's h14b11mean hashes)
from src.training.ablation import set_dotted  # noqa: E402
from src.utils.config import ConfigDict  # noqa: E402

REQUIREMENTS = ROOT / "kaggle/requirements_phase5.txt"               # reused unchanged (docs/PHASE5B_PLAN.md, D5)
REQUIREMENTS_SHA256 = "86d15201c5d967cac575ec219d8cc055e202431513d21c1087142900f196a389"
CONFIG_DIR = ROOT / "configs/phase5b"
FROZEN_TAG, GO_TAG = "phase5b-frozen", "phase5b-go"
SEED = rp.SEED
BASE_VARIANT = rp.CONFIG_IDS["B1"]                                   # V3, V4 and V5 are this config on another cache
EXPECTED_PARAMS = 4_534_545                                          # trainable parameters at clip_dim 1280 (5A V2)
KAGGLE_ACCOUNT_RE = r"[a-z0-9][a-z0-9_-]{2,49}"                       # a Kaggle username, as in its profile URL


def load_specs(config_dir: Path = CONFIG_DIR) -> Dict[str, Dict[str, Any]]:
    """configs/phase5b/*.yaml by config id: V3, V4, V5 (analysed) and V2 (pilot only)."""
    specs = {}
    for path in sorted(Path(config_dir).glob("*.yaml")):
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        specs[spec["config_id"]] = {**spec, "path": path.relative_to(ROOT).as_posix()}
    return specs


SPECS = load_specs()
CONFIG_IDS: Dict[str, str] = {c: SPECS[c]["variant"] for c in ("V3", "V4", "V5")}             # run order
PILOT_CONFIG, PILOT_SUBJECT = "V2", rp.PILOT_SUBJECT
VARIANTS: Dict[str, str] = {**CONFIG_IDS, PILOT_CONFIG: SPECS[PILOT_CONFIG]["variant"]}
# The only run names (training.run_name, folder names) Phase 5B accepts: these three for the analysed runs, and the 5A
# V2 name for the --pilot run, which is never analysed.
RUN_NAMES: Dict[str, str] = {c: SPECS[c]["run_name"] for c in CONFIG_IDS}
PILOT_RUN_NAME = SPECS[PILOT_CONFIG]["run_name"]
CACHE_OF = {c: SPECS[c]["visual_cache"] for c in VARIANTS}
CLIP_DIM = {c: int(SPECS[c]["clip_dim"]) for c in VARIANTS}
DINOV2_DIM = 384
ALL_SUBJECTS = rp.ALL_SUBJECTS
# The Phase 4 validation-concept split (83 concepts), section 3.
VAL_CONCEPTS_SHA256 = "f30773abf132114a2bb9774b5532772e60117318404ca7acd7e4f35297040424"

# docs/PHASE5B_PLAN.md, section 4.6 (tests/test_phase5b.py checks that the two agree). Filled in once from the cache
# build (G4), then frozen. image_metadata.csv is the b32q file and image_sha256.csv the 5A file (both known now). An
# entry equal to TBD, or anything else that is not a SHA-256, stops every real run.
TBD = "TBD"
_B32Q_METADATA = rp.phase3_cache_sha256()["image_metadata.csv"]
_IMAGE_SHA256_CSV = r5.PHASE5_CACHE_SHA256["h14b11mean"]["image_sha256.csv"]           # the same file in every folder
PHASE5B_CACHE_SHA256: Dict[str, Dict[str, str]] = {
    "h14b11cls": {
        "image_features.npz": "83e4c05364a6d75593eebd4490c08d5d10669a09a16bf83d9d04b96970ade619",
        "image_metadata.csv": _B32Q_METADATA,
        "cache_info.json": "e932e97213ba9b2148095002d26ae3aac468f410123af43123fc5c636afbe20b",
        "image_sha256.csv": _IMAGE_SHA256_CSV},
    "h14b32mean": {
        "image_features.npz": "b5cb3d3143ee0e1419781bdeb443afe36f19f82b5cd7dc65bdd8b0df394f7519",
        "image_metadata.csv": _B32Q_METADATA,
        "cache_info.json": "677c963434566d978ed45cbb93f621f75bd6b12262db5f10fd17d45f07c6b8fc",
        "image_sha256.csv": _IMAGE_SHA256_CSV},
    "h14b32cls": {
        "image_features.npz": "d2a7d809595906e32d3625be3e5d65ea985fde6fe942f9f72d225b7e1125e370",
        "image_metadata.csv": _B32Q_METADATA,
        "cache_info.json": "7f60e8d80db4e6570aace76dbd64dab01a1869981b2a921217af7c0fa9743295",
        "image_sha256.csv": _IMAGE_SHA256_CSV},
}

RUN_LABEL_KEYS = ("training.run_name",)                              # must be exactly run_name_of(config)
CACHE_RUNTIME_KEYS = ("vision.clip_dim",)                            # set by match_vision_to_cache
RECORD_SCHEMA = "neurovision-phase5b-run-record/1"


class Phase5bError(rp.Phase4Error):
    """A Phase 5B guard failed. The message says what to do."""


def check_kaggle_account(account: Optional[str]) -> str:
    """The notebook's KAGGLE_ACCOUNT: required for every real run and for the cache build (no default)."""
    if not isinstance(account, str) or not re.fullmatch(KAGGLE_ACCOUNT_RE, account):
        raise Phase5bError(f"Kaggle account {account!r} is missing or invalid: set KAGGLE_ACCOUNT in the first code "
                           "cell to the Kaggle username that runs this notebook (docs/PHASE5B_ROSTER.md).")
    return account


# --------------------------------------------------------------------------------------------------------------
# Section 4.6 hashes
# --------------------------------------------------------------------------------------------------------------
def unfrozen_hashes() -> List[str]:
    """Section 4.6 entries that are still TBD (or not a SHA-256)."""
    return [f"{cache}/{fn}" for cache, files in PHASE5B_CACHE_SHA256.items() for fn, h in files.items()
            if not re.fullmatch(r"[0-9a-f]{64}", h)]


def require_frozen_hashes() -> None:
    missing = unfrozen_hashes()
    if missing:
        raise Phase5bError(f"The Phase 5B cache hashes are not filled in yet: {missing}. Build the caches, then fill in "
                           "docs/PHASE5B_PLAN.md section 4.6 and PHASE5B_CACHE_SHA256 in scripts/run_phase5b.py. Until "
                           "then only --synthetic smoke tests run.")


def expected_cache_sha256(config_id: str) -> Dict[str, str]:
    """The pilot (V2): the frozen 5A h14b11mean hashes. V3-V5: section 4.6."""
    if config_id == PILOT_CONFIG:
        return r5.PHASE5_CACHE_SHA256[CACHE_OF[config_id]]
    return PHASE5B_CACHE_SHA256[CACHE_OF[config_id]]


def check_cache(emb_dir: Path, config_id: str) -> Tuple[Dict[str, Optional[str]], List[str]]:
    want = expected_cache_sha256(config_id)
    got = {fn: rp.sha256_file(Path(emb_dir) / fn) for fn in want}
    return got, [f"{CACHE_OF[config_id]}/{fn}: sha256 {got[fn]} != {w}" for fn, w in want.items() if got[fn] != w]


# --------------------------------------------------------------------------------------------------------------
# Parsing and config
# --------------------------------------------------------------------------------------------------------------
def parse_config(s: str) -> Tuple[str, str]:
    """'V3' or 'V3_h14_b11cls' -> ('V3', 'V3_h14_b11cls'); also V2 (the pilot)."""
    t = str(s).strip()
    for cid, variant in VARIANTS.items():
        if t.upper() == cid or t == variant:
            return cid, variant
    raise ValueError(f"Invalid config {s!r}: use one of {', '.join(VARIANTS)} (V2 only with --pilot).")


def run_name_of(config_id: str) -> str:
    """The one accepted run name of a configuration."""
    return PILOT_RUN_NAME if config_id == PILOT_CONFIG else RUN_NAMES[config_id]


def read_pins() -> Dict[str, Any]:
    """The 5A pins file, unchanged: its SHA-256 must be the one recorded in the plan (D5)."""
    got = rp.sha256_file(REQUIREMENTS)
    if got != REQUIREMENTS_SHA256:
        raise Phase5bError(f"{REQUIREMENTS.relative_to(ROOT)} sha256 {got} != {REQUIREMENTS_SHA256} (Phase 5B reuses "
                           "the 5A pins file unchanged)")
    return rp.read_pins(REQUIREMENTS)


def b1_reference() -> ConfigDict:
    """The B1 rebuild every Phase 5B config is compared with (Phase 3 code path, seed 42)."""
    return rp.phase3_config(BASE_VARIANT, SEED)


def trainable_params(config_id: str, num_subjects: int = 1) -> int:
    """Trainable parameters of the model run_training builds for this config: the B1 rebuild at the variant's clip_dim
    (as match_vision_to_cache sets it), counted as train_model logs them (the fixed temperature excluded)."""
    from src.models.aligner import build_model

    config_id, _ = parse_config(config_id)
    cfg = b1_reference().to_dict()
    cfg["vision"]["clip_dim"] = CLIP_DIM[config_id]
    model = build_model(ConfigDict(cfg), num_subjects=num_subjects)
    if not bool(cfg["training"].get("learnable_temperature", False)):
        model.logit_scale.requires_grad_(False)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def require_expected_params(config_id: str) -> int:
    """Startup assert: the variant's model has exactly EXPECTED_PARAMS trainable parameters (and the config file says so)."""
    config_id, _ = parse_config(config_id)
    n, want = trainable_params(config_id), int(SPECS[config_id]["expected_trainable_params"])
    if not n == want == EXPECTED_PARAMS:
        raise Phase5bError(f"{config_id}: {n:,} trainable parameters (config file {want:,}; need {EXPECTED_PARAMS:,}).")
    return n


def logged_params(run_log: Path) -> List[int]:
    """Every 'params=N' value the training code logged in run.log."""
    text = Path(run_log).read_text(encoding="utf-8") if Path(run_log).is_file() else ""
    return [int(m.replace(",", "")) for m in re.findall(r"\| params=([\d,]+) \|", text)]


def build_phase5_config(subject: str, config_id: str, *, processed_dir: str, embeddings_dir: str, raw_root: str,
                        results_dir: str, checkpoint_dir: str, epochs: Optional[int] = None) -> Tuple[ConfigDict, List[str]]:
    """The B1 rebuild + the Phase 4 path overrides + the run's own label. Returns (cfg, differing keys)."""
    config_id, _ = parse_config(config_id)
    ref = b1_reference()
    cfg = copy.deepcopy(ref.to_dict())
    over = rp.phase4_overrides(subject, processed_dir=processed_dir, embeddings_dir=embeddings_dir, raw_root=raw_root,
                               results_dir=results_dir, checkpoint_dir=checkpoint_dir)
    over["training.run_name"] = run_name_of(config_id)
    if epochs:
        over["training.epochs"] = int(epochs)
    for k, v in over.items():
        set_dotted(cfg, k, v)
    allowed = set(rp.PATH_KEYS) | set(RUN_LABEL_KEYS) | (set(rp.SYNTHETIC_KEYS) if epochs else set())
    return ConfigDict(cfg), rp.assert_config_equivalent(cfg, ref, allowed)


def saved_config_problems(saved: Dict[str, Any], config_id: str, subject: str, synthetic: bool = False) -> List[str]:
    """The config.yaml a run saved vs the B1 rebuild: only the section 3 keys differ, with the right values."""
    allowed = {*rp.PATH_KEYS, *rp.RUNTIME_KEYS, *RUN_LABEL_KEYS, *CACHE_RUNTIME_KEYS,
               *(rp.SYNTHETIC_KEYS if synthetic else ())}
    bad = [f"config key {k} differs from the B1 rebuild" for k in rp.config_diff(saved, b1_reference())
           if k not in allowed]
    want = {("vision", "clip_dim"): CLIP_DIM[config_id], ("vision", "dinov2_dim"): DINOV2_DIM,
            ("training", "run_name"): run_name_of(config_id),
            ("dataset", "subject"): subject, ("dataset", "subjects"): [subject]}
    for (sec, key), w in want.items():
        got = (saved.get(sec) or {}).get(key)
        if got != w:
            bad.append(f"config {sec}.{key} = {got!r} (need {w!r})")
    return bad


# --------------------------------------------------------------------------------------------------------------
# Status
# --------------------------------------------------------------------------------------------------------------
def configs_for(pilot: bool) -> List[str]:
    return [PILOT_CONFIG] if pilot else list(CONFIG_IDS)


def validate_run(run_dir: Path, subject: str, variant: str, ckpt_dir: Path) -> List[str]:
    """run_phase4.validate_run, plus: best.pt must exist (Phase 4 checks its SHA-256 only when the file is there) and
    the record must carry the Kaggle account (except --synthetic). Used for skip-on-resume and the status grid, so a
    run restored without its checkpoint (e.g. on a standby account, plan section 14) is not "ok"."""
    problems = rp.validate_run(run_dir, subject, variant, SEED, ckpt_dir)
    if problems:
        return problems
    rec = rp.read_json(Path(run_dir) / "run_record.json")
    if not (Path(ckpt_dir) / "best.pt").is_file():
        problems.append(f"best.pt missing in {ckpt_dir}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(rec.get("best_pt_sha256"))):
        problems.append("run_record best_pt_sha256 missing")
    if not rec.get("synthetic") and not re.fullmatch(KAGGLE_ACCOUNT_RE, str(rec.get("kaggle_account"))):
        problems.append(f"run_record kaggle_account={rec.get('kaggle_account')!r}")
    return problems


def run_status(results_root: Path, checkpoint_root: Path, subject: str, config_id: str, pilot: bool = False) -> str:
    _, variant = parse_config(config_id)
    subj, ck = rp.subject_dirs(results_root, checkpoint_root, subject, pilot)
    name = run_name_of(parse_config(config_id)[0])
    problems = validate_run(subj / name, subject, variant, ck / name)
    return "ok" if not problems else ("missing" if problems == ["missing"] else "invalid")


def restored_subject_problems(results_root: Path, checkpoint_root: Path, subject: str,
                              pilot: bool = False) -> List[str]:
    """Plan section 14 (a): a restored subject is kept only if every run present in it verifies (run_record.json and
    best.pt SHA-256). Any run present but not "ok" -> the whole subject is rerun (the notebook moves it aside)."""
    grid = status_grid(results_root, checkpoint_root, [subject], pilot)[subject]
    return [f"{subject} {cid}: {v}" for cid, v in grid.items() if v == "invalid"]


def status_grid(results_root: Path, checkpoint_root: Path, subjects: List[str],
                pilot: bool = False) -> Dict[str, Dict[str, str]]:
    return {s: {c: run_status(results_root, checkpoint_root, s, c, pilot) for c in configs_for(pilot)}
            for s in subjects}


# --------------------------------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------------------------------
def tag_problems(git: Dict[str, Any], pilot: bool) -> List[str]:
    """Pilot: HEAD is phase5b-frozen. Subjects: HEAD is phase5b-go, which is phase5b-frozen (section 8)."""
    need, frozen = (FROZEN_TAG if pilot else GO_TAG), rp.resolve_tag(FROZEN_TAG)
    bad = []
    if git["tag"] != need:
        bad.append(f"--require-tag is {git['tag']!r} (need {need})")
    elif git["tag_commit"] != git["commit"]:
        bad.append(f"HEAD {git['commit']} is not tag {need} ({git['tag_commit']})")
    if frozen != git["commit"]:
        bad.append(f"HEAD {git['commit']} is not tag {FROZEN_TAG} ({frozen})")
    return bad


def val_concept_problems(manifest: Path) -> List[str]:
    got = rp.read_json(manifest).get("val_concepts_sha256")
    return [] if got == VAL_CONCEPTS_SHA256 else [f"validation-concept sha256 {got} != Phase 4 {VAL_CONCEPTS_SHA256}"]


@contextmanager
def synthetic_clip_dim(dim: int):
    """--synthetic only: make the synthetic image features dim-D, so the image head gets the variant's input width."""
    import src.data.synthetic as syn

    original = syn.make_synthetic_alignment_data
    syn.make_synthetic_alignment_data = functools.partial(original, clip_dim=dim)
    try:
        yield
    finally:
        syn.make_synthetic_alignment_data = original


def execute_run(subject: str, config_id: str, *, results_root: Path, checkpoint_root: Path, processed_dir: Path,
                embeddings_dir: Path, raw_root: Path = Path("/tmp/nv/raw"), pilot: bool = False,
                synthetic: bool = False, epochs: Optional[int] = None, allow_dirty: bool = False,
                require_tag: Optional[str] = None, preprocessing_manifest: Optional[Path] = None,
                kaggle_account: Optional[str] = None,
                runner: Optional[Callable[[Any, bool], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Guards -> (skip if valid) -> run_training into .staging -> run_record.json -> atomic rename (as Phase 4)."""
    if not synthetic:
        require_frozen_hashes()
    subject = rp.parse_subject(subject)
    config_id, variant = parse_config(config_id)
    if pilot != (config_id == PILOT_CONFIG):
        raise Phase5bError("V2 runs only as the pilot (--pilot), and the pilot runs only V2.")
    if pilot and subject != PILOT_SUBJECT:
        raise Phase5bError("The pilot is sub-01 / V2 / seed 42 only.")
    if (epochs or allow_dirty) and not synthetic:
        raise Phase5bError("--epochs and --allow-dirty are for local --synthetic tests only.")
    if not synthetic or kaggle_account is not None:
        kaggle_account = check_kaggle_account(kaggle_account)       # required for real runs, before any I/O
    n_params = require_expected_params(config_id)                    # startup assert, before any guard or I/O
    print(f"   {subject} {config_id}: {n_params:,} trainable parameters (startup check)", flush=True)

    run_name = run_name_of(config_id)
    subj_dir, ck_subj = rp.subject_dirs(results_root, checkpoint_root, subject, pilot)
    run_dir, staging_root, ckpt_dir = subj_dir / run_name, subj_dir / ".staging", ck_subj / run_name
    t0, start = time.time(), rp.utc_now()
    git = rp.git_state(require_tag)
    attempt = {"utc_start": start, "subject": subject, "config_id": config_id, "variant": variant, "seed": SEED,
               "run_name": run_name, "git_commit": git["commit"], "git_tag": require_tag or "",
               "kaggle_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")}

    def fail(msg: str, status: str = "guard_failed") -> Dict[str, Any]:
        attempt.update(utc_end=rp.utc_now(), status=status, wall_clock_s=round(time.time() - t0, 1),
                       error=msg.replace("\n", " | ")[:2000])
        rp._append_attempt(subj_dir, attempt)
        with open(subj_dir / f"{run_name}.error.txt", "a", encoding="utf-8") as f:
            f.write(f"===== {attempt['utc_end']} {status} (commit {git['commit']})\n{msg}\n")
        print(f"   FAILED ({status}): {msg}")
        return {"status": "failed", "run_name": run_name, "error": msg}

    # Guard: one commit per subject folder (completed runs are never mixed across commits).
    if not git["commit"]:
        return fail("git commit could not be determined (run from a git clone of the repo)")
    other = {n: c for n, c in rp._completed_commits(subj_dir).items() if c != git["commit"]}
    if other:
        return fail(f"completed runs in {subj_dir} were made with another commit: {other}; "
                    f"this checkout is {git['commit']}. Do not mix commits within a subject.")
    if not validate_run(run_dir, subject, variant, ckpt_dir):
        print(f"   {subject} {run_name}: already complete - skipping")
        return {"status": "skipped", "run_name": run_name, "run_dir": run_dir}

    # Guards: code state, environment, inputs.
    if git["dirty"] and not allow_dirty:
        return fail("git tree is dirty (uncommitted changes); Phase 5B runs need a clean checkout")
    env = rp.observed_environment()
    cache_sha: Dict[str, Optional[str]] = {}
    prep_sha = None
    if not synthetic:
        if env["kaggle_run_type"] != "Batch":
            return fail(f"KAGGLE_KERNEL_RUN_TYPE={env['kaggle_run_type']!r}: real runs need a committed Kaggle "
                        "version (Save Version -> Save & Run All).")
        bad = tag_problems(git, pilot)
        if bad:
            return fail("code tag: " + "; ".join(bad))
        bad = rp.check_environment(env, read_pins())
        if bad:
            return fail("environment mismatch: " + "; ".join(bad))
        cache_sha, bad = check_cache(Path(embeddings_dir), config_id)
        if bad:
            return fail("visual feature cache mismatch: " + "; ".join(bad))
        prep = Path(preprocessing_manifest) if preprocessing_manifest else subj_dir / "preprocessing_manifest.json"
        bad = rp.check_processed(Path(processed_dir), subject, prep) or val_concept_problems(prep)
        if bad:
            return fail("processed data do not match the preprocessing manifest or the Phase 4 split: " + "; ".join(bad))
        prep_sha = rp.sha256_file(prep)

    try:
        cfg, diff = build_phase5_config(subject, config_id, processed_dir=str(processed_dir),
                                        embeddings_dir=str(embeddings_dir), raw_root=str(raw_root),
                                        results_dir=str(staging_root), checkpoint_dir=str(ck_subj), epochs=epochs)
    except rp.Phase4Error as e:
        return fail(str(e))

    # Move anything half-finished aside, then run into .staging/<run_name>.
    for path, root, why in ((run_dir, subj_dir / ".invalid", "invalid run"),
                            (staging_root / run_name, subj_dir / ".invalid", "half-finished staging"),
                            (ckpt_dir, ck_subj / ".invalid", "stale checkpoint dir")):
        rp._quarantine(path, root, why)
    staging = staging_root / run_name
    staging.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(staging / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s"))
    handler.setLevel(logging.INFO)
    nv_logger = logging.getLogger("neurovision")
    nv_logger.addHandler(handler)
    try:
        nv_logger.info(f"phase5b {subject} {run_name} commit={git['commit']} tag={require_tag} "
                       f"cache={CACHE_OF[config_id]} config keys overridden: {diff}")
        if runner is None:
            from src.training.train_alignment import run_training as runner  # noqa: N806
        with synthetic_clip_dim(CLIP_DIM[config_id]) if synthetic else nullcontext():
            res = runner(cfg, synthetic)
        # Exactly as src.training.ablation.run_study: inject the best validation score.
        tm_path = staging / "test_metrics.json"
        test_json = json.loads(tm_path.read_text())
        test_json["best_val_score"] = float(res.get("best_score", float("nan")))
        tm_path.write_text(json.dumps(test_json, indent=2))
        for fn in ("config.yaml", "history.csv"):
            shutil.copy2(ckpt_dir / fn, staging / fn)
        saved_cfg = yaml.safe_load((staging / "config.yaml").read_text(encoding="utf-8"))
        bad = saved_config_problems(saved_cfg, config_id, subject, synthetic)
        if bad:
            raise Phase5bError("the saved config is not the B1 config on the new cache: " + "; ".join(bad))
        params = logged_params(staging / "run.log")
        if params != [EXPECTED_PARAMS]:
            raise Phase5bError(f"run.log params={params} (need exactly one params={EXPECTED_PARAMS:,})")
        record = {
            "schema": RECORD_SCHEMA, "status": "ok",
            "subject": subject, "config_id": config_id, "variant": variant, "seed": SEED, "run_name": run_name,
            "pilot": bool(pilot), "synthetic": bool(synthetic), "visual_cache": CACHE_OF[config_id],
            "clip_dim": saved_cfg["vision"]["clip_dim"], "trainable_params": params[0],
            "config_file": SPECS[config_id]["path"], "config_file_sha256": rp.sha256_file(ROOT / SPECS[config_id]["path"]),
            "utc_start": start, "utc_end": rp.utc_now(), "wall_clock_s": round(time.time() - t0, 1),
            "epochs_trained": len(res.get("history") or []), "best_epoch": test_json.get("best_epoch"),
            "best_val_mrr": test_json["best_val_score"],
            "git_commit": git["commit"], "git_dirty": git["dirty"], "git_tag": require_tag,
            "git_tag_commit": git["tag_commit"], "git_tags_at_head": git["tags_at_head"],
            "kaggle_run_type": env["kaggle_run_type"], "kaggle_account": kaggle_account, "environment": env,
            "best_pt_sha256": rp.sha256_file(ckpt_dir / "best.pt"),
            "mvnn_whitening_sha256": rp.sha256_file(ckpt_dir / "mvnn_whitening.npz"),
            "config_yaml_sha256": rp.sha256_file(staging / "config.yaml"),
            "resolved_config_sha256": rp.sha256_json(saved_cfg),
            "config_keys_overridden": diff,
            "visual_feature_cache_sha256": cache_sha,
            "preprocessing_manifest_sha256": prep_sha,
            "paths": {"processed_dir": str(processed_dir), "embeddings_dir": str(embeddings_dir),
                      "results_dir": str(run_dir), "checkpoint_dir": str(ckpt_dir)},
            "command": sys.argv,
        }
        rp.write_json(staging / "run_record.json", record)    # written last: marks the staging dir complete
    except Exception:  # noqa: BLE001 - every failure is recorded, the half-finished run stays in .staging
        return fail(traceback.format_exc(), status="failed")
    finally:
        nv_logger.removeHandler(handler)
        handler.close()

    os.replace(staging, run_dir)                              # atomic within one filesystem
    problems = validate_run(run_dir, subject, variant, ckpt_dir)
    if problems:
        return fail(f"finalised run failed validation: {problems}", status="failed")
    attempt.update(utc_end=record["utc_end"], status="ok", wall_clock_s=record["wall_clock_s"], error="")
    rp._append_attempt(subj_dir, attempt)
    print(f"   {subject} {run_name}: done in {record['wall_clock_s'] / 60:.1f} min -> {run_dir}")
    return {"status": "ok", "run_name": run_name, "run_dir": run_dir, "record": record}


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", help="01 ... 10 or sub-01 ... sub-10")
    ap.add_argument("--config", help="V3, V4 or V5 (V2 only with --pilot)")
    ap.add_argument("--pilot", action="store_true", help="sub-01 / V2 / seed 42 into <results-root>/pilot/")
    ap.add_argument("--processed-dir", default="/tmp/nv/processed_wide")
    ap.add_argument("--embeddings-dir", help="folder of the variant's cache (default /tmp/nv/emb/<cache name>)")
    ap.add_argument("--raw-root", default="/tmp/nv/raw", help="where phase4_prepare_subject.py put the raw BIDS files")
    ap.add_argument("--results-root", default="results/phase5b")
    ap.add_argument("--checkpoint-root", default="checkpoints/phase5b")
    ap.add_argument("--preprocessing-manifest", help="default: <results-root>/[pilot/]sub-XX/preprocessing_manifest.json")
    ap.add_argument("--require-tag", help=f"{FROZEN_TAG} for the pilot, {GO_TAG} for subjects (required for real runs)")
    ap.add_argument("--kaggle-account", help="the Kaggle username running this (the notebook's KAGGLE_ACCOUNT; "
                                             "required for real runs, stored in run_record.json)")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved config vs the B1 rebuild; run nothing")
    ap.add_argument("--check-env", action="store_true", help="only check the environment against the pins")
    ap.add_argument("--env-json", help="with --check-env: also write the observed environment here")
    ap.add_argument("--status", action="store_true", help="print the subjects x configs status grid")
    ap.add_argument("--subjects", nargs="+", help="with --status")
    t = ap.add_argument_group("local smoke tests only")
    t.add_argument("--synthetic", action="store_true", help="synthetic data (no dataset, no GPU, no env or hash gate)")
    t.add_argument("--epochs", type=int, help="with --synthetic: override training.epochs")
    t.add_argument("--allow-dirty", action="store_true", help="with --synthetic: allow uncommitted changes")
    a = ap.parse_args(argv)

    if a.check_env:
        pins, env = read_pins(), rp.observed_environment()
        bad = rp.check_environment(env, pins)
        rp._print_env(env, pins, bad)
        if a.env_json:
            rp.write_json(Path(a.env_json), {"environment": env, "pins": pins, "mismatches": bad})
        return 1 if bad else 0
    if a.status:
        subs = [PILOT_SUBJECT] if a.pilot else [rp.parse_subject(s) for s in (a.subjects or ALL_SUBJECTS)]
        print(rp.format_grid(status_grid(Path(a.results_root), Path(a.checkpoint_root), subs, pilot=a.pilot)))
        return 0
    if not (a.subject and a.config):
        ap.error("--subject and --config are required (or use --check-env / --status)")
    cid, variant = parse_config(a.config)
    emb = a.embeddings_dir or f"/tmp/nv/emb/{CACHE_OF[cid]}"
    if a.dry_run:
        sub = rp.parse_subject(a.subject)
        subj_dir, ck_subj = rp.subject_dirs(Path(a.results_root), Path(a.checkpoint_root), sub, a.pilot)
        cfg, diff = build_phase5_config(sub, cid, processed_dir=a.processed_dir, embeddings_dir=emb,
                                        raw_root=a.raw_root, results_dir=str(subj_dir / ".staging"),
                                        checkpoint_dir=str(ck_subj), epochs=a.epochs if a.synthetic else None)
        fc, fr = rp.flatten(cfg.to_dict()), rp.flatten(b1_reference().to_dict())
        print(f"{sub} {cid} ({variant}) seed {SEED} -> {subj_dir / run_name_of(cid)}")
        print("config keys that differ from the B1 rebuild (all allow-listed):")
        for k in diff:
            print(f"  {k}: {fr.get(k, '<missing>')!r} -> {fc.get(k, '<missing>')!r}")
        print(f"at runtime: vision.clip_dim -> {CLIP_DIM[cid]}; trainable params {require_expected_params(cid):,}")
        print("section 4.6 hashes still TBD:", unfrozen_hashes() or "none")
        return 0
    try:
        out = execute_run(a.subject, a.config, results_root=Path(a.results_root),
                          checkpoint_root=Path(a.checkpoint_root), processed_dir=Path(a.processed_dir),
                          embeddings_dir=Path(emb), raw_root=Path(a.raw_root), pilot=a.pilot, synthetic=a.synthetic,
                          epochs=a.epochs, allow_dirty=a.allow_dirty, require_tag=a.require_tag,
                          preprocessing_manifest=Path(a.preprocessing_manifest) if a.preprocessing_manifest else None,
                          kaggle_account=a.kaggle_account)
    except Phase5bError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    return 0 if out["status"] in ("ok", "skipped") else 1


if __name__ == "__main__":
    sys.exit(main())
