#!/usr/bin/env python3
"""
Phase 4: download one THINGS-EEG2 subject from NEMAR (HTTPS only), preprocess it with the UNCHANGED
scripts/build_epochs.py one session at a time, and delete the raw files after each session.

    python scripts/phase4_prepare_subject.py --subject sub-02 --work-dir /tmp/nv \\
        --processed-dir /kaggle/working/processed/sub-02 \\
        --manifest-out /kaggle/working/results/phase4/sub-02/preprocessing_manifest.json
    python scripts/phase4_prepare_subject.py --subject sub-01 ... \\
        --raw-hash-csv /kaggle/working/results/phase4/pilot/sub-01_raw_sha256.csv [--compare-to <Phase 3 processed_wide>]
    python scripts/phase4_prepare_subject.py --subject sub-02 --list-only     # paths + sizes, one small test download

Per session ses-01 ... ses-04:
  1. download sub-XX/ses-YY/eeg/*_task-{train,test}*_{eeg.bdf,events.tsv} (12 files; stimuli/stimuli.tsv once) from
     the NEMAR nm000232 v1.1.1 HTTPS manifest (bytes_url, resumable with HTTP Range, retried) into <work-dir>/raw,
  2. verify each file's size and NEMAR checksum (git blob SHA-1) and record its SHA-256 (+ LF-normalised SHA-256
     for .tsv, the rules of scripts/phase4_hash_raw.py),
  3. run scripts/build_epochs.py --subjects sub-XX --sessions ses-YY --epoch-start -0.2 --epoch-end 1.0
     --normalization none (the Phase 3 command; per-session calls write the same files as one multi-session call),
  4. delete that session's raw files.
Then it hashes every processed file, recomputes the concept-level train/val split exactly as
src.training.train_alignment.run_training does (split_by_stimulus, val_fraction and split_seed from the C0 config),
checks the dataset structure, and writes preprocessing_manifest.json.

Resume in a new Kaggle session (--manifest-out already holds a completed manifest):
  * restore: if the subject's processed files are present in --processed-dir (the notebook copies them from the
    previous committed version's /kaggle/working/processed/<sub>), every file is checked against the manifest (same
    file set, sizes and the SHA-256 of every file, EEG arrays included). If all match, the script records a
    "restores" entry and exits 0: nothing is downloaded or rebuilt.
  * rebuild: only if the processed files are missing or fail that check. The rebuilt files must then be
    byte-identical to the recorded ones; otherwise the script records the mismatch and exits 1, and the subject stops.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import yaml  # noqa: E402

import run_phase4 as rp  # noqa: E402
from phase4_hash_raw import NEEDED, STIMULI_TSV  # noqa: E402  (same file selection as the local hash script)
from src.training.ablation import set_dotted  # noqa: E402

NEMAR_BASE = "https://data.nemar.org/nm000232/v1.1.1"
USER_AGENT = "neurovision-phase4"
SESSIONS = ("ses-01", "ses-02", "ses-03", "ses-04")
FILES_PER_SESSION = 12                     # task-test + task-train_run-01..05, each _eeg.bdf + _events.tsv
BUILD_BASE_CONFIG = ROOT / "configs/phase1_repro.yaml"
BUILD_SCRIPT = ROOT / "scripts/build_epochs.py"
BUILD_ARGS = ["--epoch-start", "-0.2", "--epoch-end", "1.0", "--normalization", "none"]   # Phase 3 superset build
BUILD_DATASET_KEYS = ("dataset.subject", "dataset.subjects", "dataset.bids_root", "dataset.stimuli_dir",
                      "dataset.stimuli_tsv", "dataset.training_zip", "dataset.training_images_dir",
                      "dataset.test_images_dir", "dataset.processed_dir")
# THINGS-EEG2 structure every subject must have (Table I): otherwise the concept split would differ from sub-01's.
EXPECTED_STRUCTURE = {"n_pool_images": 16540, "n_pool_concepts": 1654, "n_val_concepts": 83,
                      "n_train_concepts": 1571, "n_test_images": 200}
SCHEMA = "neurovision-phase4-preprocessing/1"
_REL = re.compile(r"(?:^|/)((?:sourcedata/)?sub-[^/]+/ses-[^/]+/eeg/[^/]+|stimuli/stimuli\.tsv)$")


# --------------------------------------------------------------------------------------------------------------
# NEMAR manifest
# --------------------------------------------------------------------------------------------------------------
def http_get(url: str, rng: Optional[str] = None, timeout: int = 120):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if rng:
        req.add_header("Range", rng)
    return urllib.request.urlopen(req, timeout=timeout)


def manifest_entries(obj: Any) -> List[Dict[str, Any]]:
    """File records (dicts with a str 'path' and an int 'size') from any nesting of the NEMAR manifest.json."""
    out: List[Dict[str, Any]] = []
    stack = [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if isinstance(x.get("path"), str) and isinstance(x.get("size"), int):
                out.append(x)
            else:
                stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
    return sorted(out, key=lambda e: e["path"])


def bids_relpath(path: str) -> Optional[Tuple[str, str]]:
    """'<prefix>sub-01/ses-01/eeg/x' -> (prefix, 'sub-01/ses-01/eeg/x'); also stimuli/stimuli.tsv. Else None."""
    m = _REL.search(path)
    return (path[:m.start(1)], m.group(1)) if m else None


def select_files(entries: List[Dict[str, Any]], subject: str, sessions=SESSIONS,
                 per_session: int = FILES_PER_SESSION) -> Dict[str, Any]:
    """The files build_epochs.py needs for one subject: {'stimuli': entry, 'sessions': {ses: [entry, ...]}}.

    Same matching as scripts/phase4_hash_raw.py (NEEDED, STIMULI_TSV). Only the primary BIDS location is used
    (sourcedata/ and derivatives/ copies are ignored); every session must have `per_session` files, each BDF with
    its events.tsv. Raises ValueError otherwise.
    """
    picked: Dict[str, List[Dict[str, Any]]] = {s: [] for s in sessions}
    stimuli, prefixes = [], set()
    for e in entries:
        hit = bids_relpath(e["path"])
        if not hit:
            continue
        prefix, rel = hit
        if "derivatives" in prefix.split("/") or "sourcedata" in prefix.split("/") or rel.startswith("sourcedata/"):
            continue
        if rel == STIMULI_TSV:
            stimuli.append(e)
            prefixes.add(prefix)
            continue
        m = NEEDED.match(rel)
        if not (m and m.group(1) == subject):
            continue
        ses = rel.split("/")[1]
        if not rel.split("/")[-1].startswith(f"{subject}_{ses}_task-"):
            continue
        if ses in picked:
            picked[ses].append(dict(e, relpath=rel))
            prefixes.add(prefix)
    if len(stimuli) != 1:
        raise ValueError(f"expected exactly one stimuli/stimuli.tsv in the manifest, found {len(stimuli)}")
    if len(prefixes) != 1:
        raise ValueError(f"selected files do not share one path prefix: {sorted(prefixes)}")
    for ses, files in picked.items():
        names = [f["relpath"].rsplit("/", 1)[-1] for f in files]
        bdf = {n[: -len("_eeg.bdf")] for n in names if n.endswith("_eeg.bdf")}
        ev = {n[: -len("_events.tsv")] for n in names if n.endswith("_events.tsv")}
        if len(files) != per_session or bdf != ev or not any("_task-test" in n for n in names):
            raise ValueError(f"{subject}/{ses}: expected {per_session} files (each _eeg.bdf with its _events.tsv, "
                             f"incl. task-test), found {len(files)}: {sorted(names)}")
        files.sort(key=lambda f: f["relpath"])
    return {"stimuli": dict(stimuli[0], relpath=STIMULI_TSV), "sessions": picked, "prefix": prefixes.pop()}


def entry_url(e: Dict[str, Any], base: str) -> str:
    return e.get("bytes_url") or e.get("url") or f"{base.rstrip('/')}/{e['path'].lstrip('/')}"


# --------------------------------------------------------------------------------------------------------------
# Download + verification
# --------------------------------------------------------------------------------------------------------------
def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def file_hashes(path: Path) -> Dict[str, Any]:
    """size, git blob SHA-1, SHA-256 (one pass) and the LF-normalised SHA-256 for .tsv (phase4_hash_raw.py rules)."""
    size = path.stat().st_size
    g, s = hashlib.sha1(b"blob %d\0" % size), hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            g.update(chunk)
            s.update(chunk)
    lf = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if path.suffix == ".tsv" else ""
    return {"size_bytes": size, "git_sha1": g.hexdigest(), "sha256": s.hexdigest(), "sha256_lf": lf}


def verify(entry: Dict[str, Any], h: Dict[str, Any], path: Path) -> List[str]:
    bad = []
    if h["size_bytes"] != entry["size"]:
        bad.append(f"size {h['size_bytes']} != manifest {entry['size']}")
    algo, want = str(entry.get("checksum_algorithm", "")).lower(), entry.get("checksum")
    if algo == "git":
        got = h["git_sha1"]
    elif algo in ("sha256", "sha1", "md5"):
        got = hashlib.new(algo, path.read_bytes()).hexdigest()
    else:
        return bad + [f"unsupported checksum_algorithm {algo!r}"]
    if not want or got != str(want).lower():
        bad.append(f"{algo} checksum {got} != manifest {want}")
    return bad


def download(url: str, dest: Path, size: int, retries: int = 8, timeout: int = 120) -> None:
    """Resumable download (HTTP Range on a .part file), retried with back-off. Raises on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: Optional[BaseException] = None
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        try:
            with http_get(url, f"bytes={have}-" if have else None, timeout) as r:
                if have and r.status != 206:        # server ignored the Range header: start over
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(8 << 20):
                        f.write(chunk)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:   # incl. IncompleteRead
            last = e
            wait = min(60, 2 ** attempt)
            print(f"      retry {attempt + 1}/{retries} for {dest.name} in {wait}s ({type(e).__name__}: {e})")
            time.sleep(wait)
    if not part.exists() or part.stat().st_size != size:
        got = part.stat().st_size if part.exists() else 0
        raise RuntimeError(f"download failed for {url}: {got} of {size} bytes ({last!r})")
    os.replace(part, dest)


def fetch_verified(entry: Dict[str, Any], dest: Path, base: str, tries: int = 2) -> Dict[str, Any]:
    """Download, verify size + NEMAR checksum (one full re-download on mismatch), return the hash record."""
    url = entry_url(entry, base)
    for i in range(tries):
        t0 = time.time()
        download(url, dest, int(entry["size"]))
        h = file_hashes(dest)
        bad = verify(entry, h, dest)
        if not bad:
            mb = h["size_bytes"] / 2**20
            dt = max(time.time() - t0, 1e-6)
            print(f"   {mb:9.1f} MB  {dt:6.1f}s  sha256 {h['sha256']}  {entry['relpath']}")
            return {"relpath": entry["relpath"], "nemar_path": entry["path"], "url": url,
                    "checksum_algorithm": entry.get("checksum_algorithm"), "checksum": entry.get("checksum"), **h}
        print(f"   verification failed for {entry['relpath']} (try {i + 1}/{tries}): {bad}")
        dest.unlink()
    raise RuntimeError(f"{entry['relpath']}: verification failed after {tries} downloads")


# --------------------------------------------------------------------------------------------------------------
# Build (unchanged build_epochs.py)
# --------------------------------------------------------------------------------------------------------------
def write_build_config(subject: str, raw_root: Path, processed_dir: Path, out: Path) -> List[str]:
    """configs/phase1_repro.yaml with only the dataset paths changed (asserted). Returns the changed keys."""
    base = yaml.safe_load(BUILD_BASE_CONFIG.read_text(encoding="utf-8"))
    cfg = json.loads(json.dumps(base))
    over = {"dataset.subject": subject, "dataset.subjects": [subject], "dataset.bids_root": str(raw_root),
            "dataset.stimuli_dir": str(raw_root / "stimuli"), "dataset.stimuli_tsv": str(raw_root / STIMULI_TSV),
            "dataset.training_zip": None, "dataset.training_images_dir": None, "dataset.test_images_dir": None,
            "dataset.processed_dir": str(processed_dir)}
    for k, v in over.items():
        set_dotted(cfg, k, v)
    diff = rp.assert_config_equivalent(cfg, base, BUILD_DATASET_KEYS)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return diff


def build_command(cfg_path: Path, subject: str, sessions: List[str], processed_dir: Path) -> List[str]:
    return [sys.executable, "-u", str(BUILD_SCRIPT), "--config", str(cfg_path), "--subjects", subject,
            "--sessions", *sessions, *BUILD_ARGS, "--processed-dir", str(processed_dir)]


def processed_names(subject: str, session: str) -> List[str]:
    return [f"{subject}_{session}_{split}_{kind}" for split in ("train", "test")
            for kind in ("eeg.npy", "meta.csv", "info.json")]


def run_build(cfg_path: Path, subject: str, session: str, processed_dir: Path, log_path: Path) -> None:
    cmd = build_command(cfg_path, subject, [session], processed_dir)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"build_epochs.py failed for {subject}/{session} (exit {r.returncode}); see {log_path}")
    missing = [n for n in processed_names(subject, session) if not (processed_dir / n).is_file()]
    if missing:
        raise RuntimeError(f"build_epochs.py did not write {missing} (recordings skipped?); see {log_path}")


# --------------------------------------------------------------------------------------------------------------
# Summary of the processed subject
# --------------------------------------------------------------------------------------------------------------
def to_crlf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def processed_file_records(processed_dir: Path, subject: str) -> List[Dict[str, Any]]:
    out = []
    for p in sorted(processed_dir.glob(f"{subject}_ses-*_*")):
        if not p.is_file():
            continue
        rec = {"name": p.name, "size_bytes": p.stat().st_size, "sha256": rp.sha256_file(p)}
        if p.name.endswith("_meta.csv"):
            rec["sha256_crlf"] = hashlib.sha256(to_crlf(p.read_bytes())).hexdigest()
        out.append(rec)
    return out


def subject_files(processed_dir: Path, subject: str) -> List[Path]:
    return sorted(p for p in Path(processed_dir).glob(f"{subject}_ses-*_*") if p.is_file())


def verify_processed(processed_dir: Path, subject: str, records: List[Dict[str, Any]]) -> List[str]:
    """Full check of persisted processed files against the manifest: file set, sizes and SHA-256 of EVERY file
    (EEG arrays included; run_phase4.check_processed skips the array hashes for speed, this check does not)."""
    want = {r["name"]: r for r in records}
    have = {p.name for p in subject_files(processed_dir, subject)}
    problems = []
    if have != set(want):
        problems.append(f"file set differs from the manifest: missing {sorted(set(want) - have)}, "
                        f"extra {sorted(have - set(want))}")
    for name in sorted(set(want) & have):
        p, rec = Path(processed_dir) / name, want[name]
        if p.stat().st_size != rec["size_bytes"]:
            problems.append(f"{name}: size {p.stat().st_size} != manifest {rec['size_bytes']}")
        elif rp.sha256_file(p) != rec["sha256"]:
            problems.append(f"{name}: sha256 differs from the manifest")
    return problems


def try_restore(previous: Dict[str, Any], processed: Path, subject: str, out: Path,
                restored_from: Optional[str]) -> str:
    """Resume without rebuilding. Returns "restored" (persisted files verify against the manifest), "missing" or
    "failed_verification". Every verification is appended to the manifest's "restores" list (written at once)."""
    files = subject_files(processed, subject)
    if not files:
        print(f"{subject}: no persisted processed files in {processed}: rebuilding from NEMAR "
              "(the rebuild must be byte-identical to the recorded build)")
        return "missing"
    t0 = time.time()
    problems = verify_processed(processed, subject, previous["processed_files"])
    previous.setdefault("restores", []).append({
        "utc": rp.utc_now(), "verified": not problems, "problems": problems, "processed_dir": str(processed),
        "restored_from": restored_from, "n_files": len(files), "bytes": sum(p.stat().st_size for p in files),
        "verify_seconds": round(time.time() - t0, 1), "git": rp.git_state()})
    rp.write_json(out, previous)
    if problems:
        print(f"WARNING: {subject}: persisted processed files fail verification ({len(problems)} problems: "
              f"{problems[:3]}); deleting them and rebuilding from NEMAR (the rebuild must be byte-identical)")
        return "failed_verification"
    print(f"{subject}: restored {len(files)} processed files ({sum(p.stat().st_size for p in files) / 2**30:.2f} GB) "
          f"in {processed}; size and SHA-256 of every file match {out.name}. Nothing downloaded or rebuilt.")
    _print_counts(previous)
    return "restored"


def load_meta(processed_dir: Path, subject: str, split: str):
    import pandas as pd

    files = sorted(processed_dir.glob(f"{subject}_ses-*_{split}_meta.csv"))   # = resolve_sessions order
    if not files:
        raise FileNotFoundError(f"no {split} meta CSVs for {subject} in {processed_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def split_summary(processed_dir: Path, subject: str) -> Dict[str, Any]:
    """Counts and validation concepts, using the same split call as run_training (val_split: concept)."""
    from src.training.train_alignment import split_by_stimulus

    t = rp.phase3_config(rp.CONFIG_IDS["C0"])["training"]
    if t["val_split"] != "concept":
        raise RuntimeError("Phase 3 C0 config no longer uses val_split: concept")
    train, test = load_meta(processed_dir, subject, "train"), load_meta(processed_dir, subject, "test")
    groups = train["category_name"].astype(str).tolist()
    tr, va = split_by_stimulus(train["stimulus_id"].astype(str).tolist(), float(t["val_fraction"]),
                               int(t["split_seed"]), groups)
    val_concepts = sorted(set(train["category_name"].astype(str).iloc[va]))
    reps = test.groupby("stimulus_id").size()
    return {
        "split": {"val_split": "concept", "val_fraction": float(t["val_fraction"]), "split_seed": int(t["split_seed"])},
        "counts": {
            "pool_trials": int(len(train)), "train_trials": int(len(tr)), "val_trials": int(len(va)),
            "test_trials": int(len(test)),
            "n_pool_images": int(train["stimulus_id"].nunique()),
            "n_pool_concepts": int(train["category_name"].astype(str).nunique()),
            "n_train_images": int(train["stimulus_id"].iloc[tr].nunique()),
            "n_val_images": int(train["stimulus_id"].iloc[va].nunique()),
            "n_train_concepts": int(train["category_name"].astype(str).iloc[tr].nunique()),
            "n_val_concepts": len(val_concepts),
            "n_test_images": int(test["stimulus_id"].nunique()),
            "test_repeats_min": int(reps.min()), "test_repeats_max": int(reps.max()),
        },
        "val_concepts": val_concepts,
        "val_concepts_sha256": hashlib.sha256("\n".join(val_concepts).encode()).hexdigest(),
    }


def structure_checks(counts: Dict[str, int]) -> Dict[str, Dict[str, Any]]:
    return {k: {"expected": v, "observed": counts[k], "ok": counts[k] == v} for k, v in EXPECTED_STRUCTURE.items()}


def compare_to_phase3(processed_dir: Path, ref_dir: Path, subject: str) -> Dict[str, Any]:
    """Reported, not gating: rebuilt arrays/meta vs a Phase 3 processed_wide copy (e.g. the neurovision-data dataset)."""
    import numpy as np

    out: Dict[str, Any] = {"reference_dir": str(ref_dir), "files": {}}
    for p in sorted(processed_dir.glob(f"{subject}_ses-*_*")):
        q = ref_dir / p.name
        if not q.is_file():
            out["files"][p.name] = {"status": "absent in reference"}
            continue
        if p.suffix == ".npy":
            a, b = np.load(p, mmap_mode="r"), np.load(q, mmap_mode="r")
            if a.shape != b.shape:
                out["files"][p.name] = {"status": "shape differs", "shape": list(a.shape), "ref_shape": list(b.shape)}
                continue
            mx, sm, ref_mx, n = 0.0, 0.0, 0.0, 0
            for i in range(0, a.shape[0], 512):
                d = np.abs(np.asarray(a[i:i + 512], np.float64) - np.asarray(b[i:i + 512], np.float64))
                mx, sm, n = max(mx, float(d.max())), sm + float(d.sum()), n + d.size
                ref_mx = max(ref_mx, float(np.abs(np.asarray(b[i:i + 512])).max()))
            out["files"][p.name] = {"status": "identical" if mx == 0 else "differs", "shape": list(a.shape),
                                    "max_abs_diff": mx, "mean_abs_diff": sm / max(n, 1), "ref_max_abs": ref_mx}
        else:
            da, db = p.read_bytes(), q.read_bytes()
            same = da == db or to_crlf(da) == db or da.replace(b"\r\n", b"\n") == db.replace(b"\r\n", b"\n")
            out["files"][p.name] = {"status": "identical (up to line endings)" if same else "differs"}
    if any(ref_dir.glob(f"{subject}_ses-*_train_meta.csv")):
        try:
            out["phase3_val_concepts_sha256"] = split_summary(ref_dir, subject)["val_concepts_sha256"]
        except Exception as e:  # noqa: BLE001 - reported only
            out["phase3_val_concepts_error"] = repr(e)
    return out


# --------------------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------------------
def disk_report(paths: List[Path]) -> Dict[str, Any]:
    rep = {}
    for p in paths:
        q = p
        while not q.exists() and q != q.parent:
            q = q.parent
        u = shutil.disk_usage(q)
        rep[str(p)] = {"free_gb": round(u.free / 2**30, 2), "total_gb": round(u.total / 2**30, 2)}
    return rep


def env_versions() -> Dict[str, Any]:
    import platform
    return {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
            **{p: rp.package_version(p) for p in ("mne", "scipy", "numpy", "pandas", "PyYAML")}}


def fetch_manifest(base: str, cache: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    url = f"{base.rstrip('/')}/manifest.json"
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with http_get(url, timeout=600) as r:
            data = r.read()
        cache.write_bytes(data)
    raw = cache.read_bytes()
    entries = manifest_entries(json.loads(raw))
    return entries, {"base": base, "manifest_url": url, "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                     "manifest_bytes": len(raw), "n_entries": len(entries)}


def write_raw_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["relpath", "size_bytes", "sha256", "sha256_lf"])
        w.writeheader()
        w.writerows({k: r[k] for k in ("relpath", "size_bytes", "sha256", "sha256_lf")} for r in rows)


def list_only(subject: str, base: str, work: Path) -> int:
    entries, info = fetch_manifest(base, work / "nemar_manifest.json")
    sel = select_files(entries, subject)
    print(f"NEMAR manifest {info['manifest_url']}: {info['n_entries']} entries, sha256 {info['manifest_sha256']}")
    total = sel["stimuli"]["size"]
    print(f"{sel['stimuli']['size'] / 2**20:10.1f} MB  {sel['stimuli']['path']}")
    for ses, files in sel["sessions"].items():
        n = sum(f["size"] for f in files)
        total += n
        print(f"--- {subject}/{ses}: {len(files)} files, {n / 2**30:.3f} GB")
        for f in files:
            print(f"{f['size'] / 2**20:10.1f} MB  {f['path']}")
    print(f"TOTAL {subject}: {sum(len(v) for v in sel['sessions'].values())} files + stimuli.tsv, {total / 2**30:.3f} GB")
    smallest = min((f for v in sel["sessions"].values() for f in v), key=lambda f: f["size"])
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        fetch_verified(smallest, Path(tmp) / Path(smallest["relpath"]).name, base)
    print("download check: OK (smallest file downloaded and verified, then deleted)")
    return 0


def prepare(a: argparse.Namespace) -> int:
    subject = rp.parse_subject(a.subject)
    work, base = Path(a.work_dir), a.nemar_base
    raw_root = Path(a.raw_root) if a.raw_root else work / "raw"
    processed = Path(a.processed_dir) if a.processed_dir else work / "processed_wide"
    out = Path(a.manifest_out)
    log_path = Path(a.log) if a.log else out.parent / f"{subject}_build_epochs.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    previous = rp.read_json(out) if out.is_file() else None
    if previous and previous.get("status") != "ok":
        shutil.move(str(out), str(out.with_name(f"{out.stem}.failed_{rp.utc_now().replace(':', '')}.json")))
        previous = None
    if a.skip_structure_check and os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        raise SystemExit("--skip-structure-check is for local tests only.")
    restore = try_restore(previous, processed, subject, out, a.restored_from) if previous is not None else None
    if restore == "restored":
        return 0                                                      # resume: verified persisted data, no rebuild

    man: Dict[str, Any] = {"schema": SCHEMA, "status": "running", "subject": subject, "utc_start": rp.utc_now(),
                           "git": rp.git_state(), "environment": env_versions(),
                           "disk_start": disk_report([work, processed, out.parent]), "timings_s": {}}
    t_all = time.time()
    try:
        for stale in subject_files(processed, subject):
            stale.unlink()               # fresh build or rebuild only: partial, unverified or failed earlier data
        entries, man["nemar"] = fetch_manifest(base, work / "nemar_manifest.json")
        sel = select_files(entries, subject)
        man["nemar"]["prefix"] = sel["prefix"]
        cfg_path = work / f"build_config_{subject}.yaml"
        man["build"] = {"base_config": str(BUILD_BASE_CONFIG.relative_to(ROOT)),
                        "base_config_sha256": rp.sha256_file(BUILD_BASE_CONFIG),
                        "build_epochs_sha256": rp.sha256_file(BUILD_SCRIPT),
                        "config_keys_changed": write_build_config(subject, raw_root, processed, cfg_path),
                        "args": BUILD_ARGS, "per_session_calls": True}
        print(f"{subject}: {sum(len(v) for v in sel['sessions'].values())} files + stimuli.tsv, "
              f"{(sel['stimuli']['size'] + sum(f['size'] for v in sel['sessions'].values() for f in v)) / 2**30:.2f} GB")
        raw_rows = [fetch_verified(sel["stimuli"], raw_root / STIMULI_TSV, base)]
        for ses, files in sel["sessions"].items():
            t0 = time.time()
            for e in files:
                raw_rows.append(fetch_verified(e, raw_root / e["relpath"], base))
            t1 = time.time()
            run_build(cfg_path, subject, ses, processed, log_path)
            t2 = time.time()
            if not a.keep_raw:
                shutil.rmtree(raw_root / subject / ses)
            man["timings_s"][ses] = {"download": round(t1 - t0, 1), "build": round(t2 - t1, 1)}
            print(f"{subject}/{ses}: download {t1 - t0:.0f}s, build {t2 - t1:.0f}s; "
                  f"free {disk_report([processed])[str(processed)]['free_gb']} GB")
        man["raw_files"] = raw_rows
        if a.raw_hash_csv:
            write_raw_csv(raw_rows, Path(a.raw_hash_csv))
        man["processed_files"] = processed_file_records(processed, subject)
        man.update(split_summary(processed, subject))
        man["structure_checks"] = structure_checks(man["counts"])
        if a.compare_to:
            man["phase3_comparison"] = compare_to_phase3(processed, Path(a.compare_to), subject)
        if not a.keep_raw:
            shutil.rmtree(raw_root / subject, ignore_errors=True)
        man["timings_s"]["total"] = round(time.time() - t_all, 1)
        man["disk_end"] = disk_report([work, processed, out.parent])
        man["df_h"] = subprocess.run(["df", "-h"], capture_output=True, text=True).stdout
        man["utc_end"] = rp.utc_now()
        failed = [k for k, v in man["structure_checks"].items() if not v["ok"]]
        if failed and not a.skip_structure_check:
            raise RuntimeError(f"dataset structure differs from THINGS-EEG2 sub-01: {failed} "
                               f"{ {k: man['structure_checks'][k] for k in failed} }")
        man["status"] = "ok"
    except BaseException as e:  # noqa: BLE001 - record the failure, then re-raise
        man.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(),
                   utc_end=rp.utc_now())
        if previous is None:
            rp.write_json(out, man)
        else:
            rp.write_json(out.with_name(f"{out.stem}.rebuild_failed_{rp.utc_now().replace(':', '')}.json"), man)
        raise

    if previous is None:
        rp.write_json(out, man)
        print(f"{subject}: preprocessing manifest -> {out}")
        _print_counts(man)
        return 0

    # Resume: rebuilt files must be byte-identical to the first build of this subject.
    want = {r["name"]: r["sha256"] for r in previous["processed_files"]}
    got = {r["name"]: r["sha256"] for r in man["processed_files"]}
    mismatches = sorted(n for n in set(want) | set(got) if want.get(n) != got.get(n))
    previous.setdefault("rebuilds", []).append({
        "utc": man["utc_end"], "reason": f"persisted processed files {restore.replace('_', ' ')}",
        "identical": not mismatches, "mismatches": mismatches, "git": man["git"],
        "environment": man["environment"], "timings_s": man["timings_s"],
        "raw_files_identical": [(r["relpath"], r["sha256"]) for r in man["raw_files"]]
                               == [(r["relpath"], r["sha256"]) for r in previous["raw_files"]]})
    rp.write_json(out, previous)
    if mismatches:
        print(f"ERROR: {subject} rebuild differs from the recorded build in {len(mismatches)} files: {mismatches}")
        return 1
    print(f"{subject}: rebuild is byte-identical to the recorded build ({len(got)} files) -> {out}")
    _print_counts(previous)
    return 0


def _print_counts(man: Dict[str, Any]) -> None:
    c = man["counts"]
    print(f"   trials train/val/test = {c['train_trials']}/{c['val_trials']}/{c['test_trials']}; images pool/val/test = "
          f"{c['n_pool_images']}/{c['n_val_images']}/{c['n_test_images']}; concepts pool/val = "
          f"{c['n_pool_concepts']}/{c['n_val_concepts']}; test repeats {c['test_repeats_min']}-{c['test_repeats_max']}; "
          f"val-concept sha256 {man['val_concepts_sha256']}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True, help="sub-01 ... sub-10")
    ap.add_argument("--work-dir", default="/tmp/nv", help="raw downloads, build config, NEMAR manifest cache")
    ap.add_argument("--raw-root", help="default <work-dir>/raw (the BIDS root build_epochs.py reads)")
    ap.add_argument("--processed-dir", help="default <work-dir>/processed_wide")
    ap.add_argument("--manifest-out", help="preprocessing_manifest.json to write (required unless --list-only)")
    ap.add_argument("--raw-hash-csv", help="also write relpath,size_bytes,sha256,sha256_lf (phase4_hash_raw.py format)")
    ap.add_argument("--compare-to", help="Phase 3 processed_wide folder to compare with (reported, not gating)")
    ap.add_argument("--log", help="build_epochs.py output log (default next to the manifest)")
    ap.add_argument("--nemar-base", default=NEMAR_BASE)
    ap.add_argument("--keep-raw", action="store_true", help="do not delete raw files (local tests)")
    ap.add_argument("--list-only", action="store_true", help="list paths and sizes, download-check one small file")
    ap.add_argument("--skip-structure-check", action="store_true", help="local tests with fake data only")
    ap.add_argument("--restored-from", help="where the notebook copied the persisted processed files from (recorded)")
    a = ap.parse_args(argv)
    Path(a.work_dir).mkdir(parents=True, exist_ok=True)
    if a.list_only:
        return list_only(rp.parse_subject(a.subject), a.nemar_base, Path(a.work_dir))
    if not a.manifest_out:
        ap.error("--manifest-out is required")
    return prepare(a)


if __name__ == "__main__":
    sys.exit(main())
