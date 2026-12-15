#!/usr/bin/env python3
"""
Hash the raw THINGS-EEG2 files that Phase 4 downloads, from a LOCAL BIDS copy, so they can be compared with
the Kaggle pilot's results/phase4/pilot/sub-01_raw_sha256.csv (same CSV format).

    python scripts/phase4_hash_raw.py C:/things_eeg2 --subject sub-01 --out sub01_local_raw_sha256.csv
    python scripts/phase4_hash_raw.py C:/things_eeg2/sub-01 --subject sub-01 --out sub01_local_raw_sha256.csv

Either path works: the BIDS root (the folder that contains <subject>/ses-*/eeg and stimuli/) is detected as
the given folder or one of its direct sub-folders. On the Phase 3 PC the BIDS root was C:/things_eeg2/sub-01
(layout C:/things_eeg2/sub-01/sub-01/ses-01/eeg, stimuli at C:/things_eeg2/sub-01/stimuli; see
configs/phase1_repro.yaml), so passing C:/things_eeg2 finds it one level down.

Files hashed (paths relative to the BIDS root; the same selection the Phase 4 download uses):
    <subject>/ses-*/eeg/*_task-{train,test}*_{events.tsv,eeg.bdf}   (also under sourcedata/, which build_epochs.py
                                                                      accepts as a fallback location for BDFs)
    stimuli/stimuli.tsv
Output CSV columns: relpath, size_bytes, sha256, sha256_lf (LF-normalised hash, .tsv only: git on Windows may
have converted text files to CRLF, which changes sha256 but not sha256_lf). git-annex placeholders (BDFs of
<= 1000 bytes) are listed with sha256 = ANNEX-STUB.

Read-only: writes nothing except --out. Exits with an error if no files match.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

NEEDED = re.compile(r"^(?:sourcedata/)?(sub-[^/]+)/ses-[^/]+/eeg/[^/]*_task-(?:train|test)[^/]*_(?:events\.tsv|eeg\.bdf)$")
STIMULI_TSV = "stimuli/stimuli.tsv"
STUB_MAX_BYTES = 1000          # same threshold as scripts/build_epochs.py:find_bdf


def find_bids_root(given: Path, subject: str) -> Path | None:
    """The given folder or a direct sub-folder that contains <subject>/ses-*/eeg."""
    candidates = [given] + sorted(p for p in given.iterdir() if p.is_dir())
    for c in candidates:
        if any((c / subject).glob("ses-*/eeg")) or any((c / "sourcedata" / subject).glob("ses-*/eeg")):
            return c
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="BIDS root, or the folder directly above it (e.g. C:/things_eeg2)")
    ap.add_argument("--subject", default="sub-01")
    ap.add_argument("--out", default="local_raw_sha256.csv")
    a = ap.parse_args()

    given = Path(a.root)
    if not given.is_dir():
        sys.exit(f"ERROR: {given} is not a folder.")
    root = find_bids_root(given, a.subject)
    if root is None:
        sys.exit(f"ERROR: no '{a.subject}/ses-*/eeg' folder found in {given} or its direct sub-folders. "
                 f"Pass the folder that contains {a.subject}/ (on the Phase 3 PC: C:/things_eeg2/sub-01).")
    print(f"BIDS root: {root}")

    rows = []
    search = [root / a.subject, root / "sourcedata" / a.subject, root / "stimuli"]   # never walks the image folders' parents
    for base in search:
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            m = NEEDED.match(rel)
            if not ((m and m.group(1) == a.subject) or rel == STIMULI_TSV):
                continue
            size = p.stat().st_size
            stub = rel.endswith(".bdf") and size <= STUB_MAX_BYTES
            digest = "ANNEX-STUB" if stub else sha256_file(p)
            lf = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if rel.endswith(".tsv") else ""
            rows.append({"relpath": rel, "size_bytes": size, "sha256": digest, "sha256_lf": lf})
            print(f"{size / 2**20:10.1f} MB  {digest[:16]}  {rel}")

    if not rows:
        sys.exit(f"ERROR: 0 files matched under {root} for {a.subject} "
                 f"(expected {a.subject}/ses-*/eeg/*_task-{{train,test}}*_{{events.tsv,eeg.bdf}} and {STIMULI_TSV}).")
    n_bdf = sum(r["relpath"].endswith(".bdf") for r in rows)
    n_stub = sum(r["sha256"] == "ANNEX-STUB" for r in rows)
    if not any(r["relpath"] == STIMULI_TSV for r in rows):
        print(f"WARNING: {STIMULI_TSV} not found under {root}.")
    if n_bdf == 0:
        print("WARNING: no BDF files matched (only events/stimuli .tsv files).")

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["relpath", "size_bytes", "sha256", "sha256_lf"])
        w.writeheader()
        w.writerows(rows)
    total_gb = sum(r["size_bytes"] for r in rows) / 2**30
    print(f"\n{len(rows)} files ({n_bdf} BDF, {n_stub} git-annex stubs), {total_gb:.2f} GB -> {a.out}")


if __name__ == "__main__":
    main()
