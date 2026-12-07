"""Export a lightweight (~54 MB) benchmark artifact from data/test_eeg.npy for cloud deployment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import pipeline as nv
from src.inference.insights import averaged_whitened_epochs

DATA = ROOT / "data"
EEG_PATH = DATA / "test_eeg.npy"
MAPPING_PATH = DATA / "test_trial_image_mapping.csv"
OUT_PATH = DATA / "benchmark_lite.npz"


def main() -> None:
    if not (EEG_PATH.exists() and MAPPING_PATH.exists()):
        raise SystemExit("Missing data/test_eeg.npy or data/test_trial_image_mapping.csv.")

    W, sess_idx = nv.load_mvnn()
    eeg = np.load(EEG_PATH, mmap_mode="r")
    mapping = pd.read_csv(MAPPING_PATH)
    mapping["image_filename"] = mapping["image_filename"].astype(str)
    mapping["session"] = mapping["session"].astype(str)

    names = list(dict.fromkeys(mapping["image_filename"]))
    reps = {f: np.sort(v) for f, v in mapping.groupby("image_filename").indices.items()}
    concept_map = mapping.drop_duplicates("image_filename").set_index("image_filename")["image_concept"].to_dict()
    concepts = [str(concept_map[n]) for n in names]
    full_counts = np.array([len(reps[n]) for n in names], dtype=np.int32)

    # 1. Exact whitened average across all ~80+ repeats per image (200, 63, 225)
    avg_whitened = averaged_whitened_epochs(
        eeg, mapping["session"].values, reps, names, W, sess_idx
    ).astype(np.float32)

    # 2. Stratified subset: 1 real trial per session per image (4 x 200 = 800 trials)
    sample_rows = []
    for name in names:
        rows = reps[name]
        seen_sessions = set()
        for r in rows:
            sess = mapping["session"].iloc[r]
            if sess not in seen_sessions:
                seen_sessions.add(sess)
                sample_rows.append(int(r))
    sample_rows_arr = np.array(sample_rows, dtype=np.int64)

    sample_eeg = np.asarray(eeg[sample_rows_arr], dtype=np.float32)
    sample_image = mapping["image_filename"].values[sample_rows_arr].astype(str)
    sample_session = mapping["session"].values[sample_rows_arr].astype(str)

    np.savez(
        OUT_PATH,
        names=np.asarray(names, dtype=str),
        concepts=np.asarray(concepts, dtype=str),
        full_counts=full_counts,
        avg_whitened=avg_whitened,
        sample_eeg=sample_eeg,
        sample_image=sample_image,
        sample_session=sample_session,
    )
    size_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT_PATH} ({size_mb:.2f} MB) | avg_whitened={avg_whitened.shape} | sample_eeg={sample_eeg.shape}")


if __name__ == "__main__":
    main()
