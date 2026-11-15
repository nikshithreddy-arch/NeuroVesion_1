"""
Preprocess THINGS-EEG2 BDF recordings into model-ready epochs (README Phase 1).

For each subject/session it finds ``*_task-train_run-*_events.tsv`` and ``*_task-test_events.tsv``
next to their ``*_eeg.bdf``, then: parse events -> filter/notch/resample -> epoch -> baseline ->
z-score, and writes

    <processed_dir>/<sub>_<ses>_<split>_eeg.npy    float32 (n_trials, 63, 225)  [memmap-loadable]
    <processed_dir>/<sub>_<ses>_<split>_meta.csv   one row per retained trial, same order

Only one run's recording is held in memory at a time.

    python scripts/build_epochs.py --config configs/phase1.yaml
    python scripts/build_epochs.py --subjects sub-01 sub-02 --sessions ses-01 ses-02
    python scripts/build_epochs.py --max-trials 200        # quick smoke run

    # Step 1 "superset" build (one rebuild serves every preprocessing ablation; see
    # src/data/epoch_view.py and configs/ablations/step1_preprocessing.yaml):
    python scripts/build_epochs.py --config configs/phase1_repro.yaml \
        --epoch-start -0.2 --epoch-end 1.0 --normalization none --processed-dir data/processed_wide

Each split also gets ``<sub>_<ses>_<split>_info.json`` (window, sfreq, channel names,
normalisation, units) so loaders can crop / re-normalise without guessing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.channels import EXPECTED_63_CHANNELS  # noqa: E402
from src.data.event_parser import is_annex_stub, parse_events_and_stimuli  # noqa: E402
from src.data.preprocessing import extract_epochs_from_events, preprocess_raw  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger("neurovision.build_epochs")


def find_bdf(events_path: Path, bids_root: Path, sub: str, ses: str):
    """
    The BDF for an events.tsv: next to it (BIDS layout), else the same file name under
    ``<bids_root>/sourcedata/<sub>/<ses>/eeg``. Returns (path or None, reason).
    Files of <= 1 kB or git-annex placeholders are rejected (data not fetched).
    """
    name = events_path.name.replace("_events.tsv", "_eeg.bdf")
    candidates = [events_path.with_name(name), Path(bids_root) / "sourcedata" / sub / ses / "eeg" / name]
    reasons = []
    for c in candidates:
        if not c.exists():
            reasons.append(f"{c} missing")
        elif is_annex_stub(c) or c.stat().st_size <= 1000:
            reasons.append(f"{c} is a git-annex placeholder ({c.stat().st_size} bytes) - fetch the real file")
        else:
            return c, "ok"
    return None, "; ".join(reasons)


def process_recording(bdf_path: Path, events_path: Path, cfg, max_trials=None):
    p, d = cfg["preprocessing"], cfg["dataset"]
    df_trials, resolver = parse_events_and_stimuli(
        events_tsv_path=events_path,
        stimuli_tsv_path=d["stimuli_tsv"],
        stimuli_dir=d["stimuli_dir"],
        training_zip_path=d.get("training_zip"),
        training_images_dir=d.get("training_images_dir"),
        test_images_dir=d.get("test_images_dir"),
        max_trials=max_trials,
    )
    resolver.close()
    raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose=False)
    if abs(raw.info["sfreq"] - p["original_sfreq"]) > 1e-6:
        raise ValueError(f"{bdf_path.name}: sfreq {raw.info['sfreq']} != config {p['original_sfreq']}")
    raw = preprocess_raw(
        raw, l_freq=p["filter_low"], h_freq=p["filter_high"], notch_freq=p["notch_freq"],
        target_sfreq=p["target_sfreq"], copy=False,
    )
    epochs, kept = extract_epochs_from_events(
        raw, df_trials, epoch_start=p["epoch_start"], epoch_end=p["epoch_end"],
        baseline_start=p["baseline_start"], baseline_end=p["baseline_end"],
        normalization=p["normalization"], expected_channels=p["expected_channels"],
    )
    if len(kept) < len(df_trials):
        logger.warning(f"{bdf_path.name}: dropped {len(df_trials) - len(kept)} / {len(df_trials)} trials (out of bounds / non-finite).")
    return epochs, kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--subjects", nargs="+")
    ap.add_argument("--sessions", nargs="+")
    ap.add_argument("--max-trials", type=int, default=None, help="Limit trials per recording (smoke tests).")
    ap.add_argument("--epoch-start", type=float, help="Override preprocessing.epoch_start (s).")
    ap.add_argument("--epoch-end", type=float, help="Override preprocessing.epoch_end (s).")
    ap.add_argument("--normalization", choices=["trial_zscore", "none"], help="Override preprocessing.normalization.")
    ap.add_argument("--processed-dir", help="Override dataset.processed_dir (write somewhere else).")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epoch_start is not None: cfg["preprocessing"]["epoch_start"] = args.epoch_start
    if args.epoch_end is not None: cfg["preprocessing"]["epoch_end"] = args.epoch_end
    if args.normalization: cfg["preprocessing"]["normalization"] = args.normalization
    if args.processed_dir: cfg["dataset"]["processed_dir"] = args.processed_dir
    p = cfg["preprocessing"]
    if not p["epoch_start"] <= p["baseline_start"] < p["baseline_end"] <= p["epoch_end"]:
        raise SystemExit("The baseline window must lie inside the epoch window.")
    d = cfg["dataset"]
    subjects = args.subjects or d.get("subjects") or [d["subject"]]
    fixed_sessions = args.sessions or d.get("sessions") or ([d["session"]] if d.get("session") else None)
    out_dir = Path(d["processed_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

    for sub in subjects:
        # No session configured -> process every ses-* folder found for this subject.
        sessions = fixed_sessions or sorted(p.name for p in (Path(d["bids_root"]) / sub).glob("ses-*") if p.is_dir())
        if not sessions:
            logger.warning(f"No sessions found under {Path(d['bids_root']) / sub} - skipping {sub}.")
        for ses in sessions:
            eeg_dir = Path(d["bids_root"]) / sub / ses / "eeg"
            if not eeg_dir.is_dir():
                logger.warning(f"{eeg_dir} does not exist - check dataset.bids_root (expects <bids_root>/{sub}/{ses}/eeg).")
                continue
            for split in ("train", "test"):
                events = sorted(eeg_dir.glob(f"{sub}_{ses}_task-{split}*_events.tsv"))
                if not events:
                    logger.warning(f"No {split} events in {eeg_dir} - skipping.")
                    continue
                all_epochs, all_meta = [], []
                for ev in events:
                    bdf, why = find_bdf(ev, Path(d["bids_root"]), sub, ses)
                    if bdf is None:
                        logger.warning(f"Skipping {ev.name}: {why}")
                        continue
                    logger.info(f"Processing {bdf.name}")
                    epochs, meta = process_recording(bdf, ev, cfg, args.max_trials)
                    meta["run_file"] = bdf.name
                    all_epochs.append(epochs); all_meta.append(meta)
                if not all_epochs:
                    continue
                eeg = np.concatenate(all_epochs, axis=0).astype(np.float32)
                meta = pd.concat(all_meta, ignore_index=True)
                meta["trial_idx"] = np.arange(len(meta))  # global index within this file
                base = out_dir / f"{sub}_{ses}_{split}"
                np.save(f"{base}_eeg.npy", eeg)
                meta.to_csv(f"{base}_meta.csv", index=False)
                with open(f"{base}_info.json", "w", encoding="utf-8") as f:
                    json.dump({
                        "tmin": float(p["epoch_start"]), "tmax": float(p["epoch_end"]),
                        "sfreq": float(p["target_sfreq"]), "n_samples": int(eeg.shape[2]),
                        "ch_names": list(EXPECTED_63_CHANNELS),
                        "baseline": [float(p["baseline_start"]), float(p["baseline_end"])],
                        "normalization": str(p["normalization"]), "units": "V",
                        "filter": [float(p["filter_low"]), float(p["filter_high"])], "notch": float(p["notch_freq"]),
                    }, f, indent=2)
                logger.info(f"Saved {eeg.shape} -> {base}_eeg.npy")


if __name__ == "__main__":
    main()
