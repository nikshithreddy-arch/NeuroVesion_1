"""
Pack the two Kaggle datasets for kaggle/neurovision_step1.ipynb.

    python scripts/make_kaggle_upload.py            # both zips
    python scripts/make_kaggle_upload.py --code     # code only (after code changes; small)
    python scripts/make_kaggle_upload.py --stimuli  # stimulus images for Step 2 (~0.7 GB)

Writes to kaggle_upload/:
    neurovision-code.zip   src/, scripts/, configs/, tests/, kaggle/, requirements.txt, README.md, pytest.ini
    neurovision-data.zip   data/processed_wide/  +  data/embeddings/   (~6 GB, stored without compression:
                           float EEG barely compresses and stored zips are much faster to create)
    neurovision-stimuli.zip  stimuli/stimuli.tsv + test images + training images (paths from the config)

Upload each zip as its own Kaggle dataset (kaggle.com -> Datasets -> New Dataset). Kaggle unpacks zips.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_ITEMS = ["src", "scripts", "configs", "tests", "kaggle", "requirements.txt", "README.md", "pytest.ini"]
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def add_tree(z: zipfile.ZipFile, path: Path, base: Path) -> int:
    n = 0
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for f in files:
        if SKIP_PARTS & set(f.parts):
            continue
        z.write(f, f.relative_to(base).as_posix())
        n += 1
    return n


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def make_stimuli_zip(out: Path, config: str) -> None:
    sys.path.insert(0, str(ROOT))
    from src.utils.config import load_config

    d = load_config(ROOT / config if not Path(config).is_absolute() else config)["dataset"]
    tsv = Path(d["stimuli_tsv"])
    if not tsv.exists():
        sys.exit(f"stimuli.tsv not found: {tsv}")
    folders = [Path(p) for p in (d.get("training_images_dir"), d.get("test_images_dir")) if p]
    p = out / "neurovision-stimuli.zip"
    n = 0
    with zipfile.ZipFile(p, "w", zipfile.ZIP_STORED, allowZip64=True) as z:   # JPEGs don't compress
        z.write(tsv, "stimuli/stimuli.tsv")
        for folder in folders:
            if not folder.is_dir():
                sys.exit(f"Image folder not found: {folder}")
            for f in sorted(folder.rglob("*")):
                if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES and not (SKIP_PARTS & set(f.parts)):
                    z.write(f, f"stimuli/{folder.name}/{f.relative_to(folder).as_posix()}")
                    n += 1
    print(f"{p}  ({n} images, {p.stat().st_size / 2**20:.0f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", action="store_true", help="Only the code zip.")
    ap.add_argument("--data", action="store_true", help="Only the data zip.")
    ap.add_argument("--stimuli", action="store_true", help="Only the stimulus-image zip (Step 2).")
    ap.add_argument("--config", default="configs/phase1_repro.yaml", help="Where the stimuli are (dataset.*).")
    a = ap.parse_args()
    out = ROOT / "kaggle_upload"
    out.mkdir(exist_ok=True)
    if a.stimuli:
        make_stimuli_zip(out, a.config)
        if not (a.code or a.data):
            return
    do_code = a.code or not a.data
    do_data = a.data or (not a.code and not a.stimuli)

    if do_code:
        p = out / "neurovision-code.zip"
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            n = sum(add_tree(z, ROOT / item, ROOT) for item in CODE_ITEMS if (ROOT / item).exists())
        print(f"{p}  ({n} files, {p.stat().st_size / 2**20:.1f} MB)")

    if do_data:
        wide, emb = ROOT / "data" / "processed_wide", ROOT / "data" / "embeddings"
        missing = [str(d) for d in (wide, emb) if not d.is_dir()]
        if missing:
            sys.exit(f"Missing {missing}. Build them first (see kaggle/README_KAGGLE.md, step A).")
        if not list(wide.glob("*_info.json")):
            sys.exit(f"{wide} has no *_info.json - rebuild it with the current build_epochs.py.")
        p = out / "neurovision-data.zip"
        with zipfile.ZipFile(p, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            n = add_tree(z, wide, ROOT / "data") + add_tree(z, emb, ROOT / "data")
        print(f"{p}  ({n} files, {p.stat().st_size / 2**30:.2f} GB)")


if __name__ == "__main__":
    main()
