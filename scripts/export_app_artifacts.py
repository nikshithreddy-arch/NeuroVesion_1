"""
Export a repo training run into the files the Streamlit app reads, so the app always shows a
model that this repository can reproduce (no more notebook-only artifacts).

    python scripts/export_app_artifacts.py --checkpoint checkpoints/<run>/best.pt \
        --config configs/phase1_repro.yaml --out artifacts_export
    # add --with-test-data to also write data/test_eeg.npy + mapping CSV for the Evaluation tab

Writes to --out:
    best.pt                              the checkpoint (copied)
    mvnn_whitening.npz                   W per session, keys "ses-XX" (app layout)
    gallery_features.npz                 names / dino / clip of the test images
    test_metrics_signal_averaged.json    {"run_name", "switches", "all_repeats", "curve"}
and with --with-test-data, to --data-out (default data/):
    test_eeg.npy                         raw (unwhitened) test epochs (n, 63, 225) - the app whitens
    test_trial_image_mapping.csv         session, image_filename, image_concept per row

Review the export, then copy it over artifacts/ yourself (this script never overwrites artifacts/).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.eeg_dataset import ThingsEEGDataset  # noqa: E402
from src.data.mvnn import save_whitening  # noqa: E402
from src.evaluation.signal_averaged import evaluate_signal_averaged  # noqa: E402
from src.training.train_alignment import load_checkpoint, load_processed_split, resolve_device  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.vision.cache_embeddings import ImageFeatureCache  # noqa: E402


def concept_name(concept: str) -> str:
    """'00012_golf_cart' -> 'golf cart'."""
    return re.sub(r"^\d+_", "", str(concept)).replace("_", " ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True, help="Data locations (processed_dir, embeddings_dir).")
    ap.add_argument("--out", default="artifacts_export")
    ap.add_argument("--with-test-data", action="store_true")
    ap.add_argument("--data-out", default="data")
    ap.add_argument("--n-draws", type=int, default=10)
    ap.add_argument("--embeddings-dir", help="Feature cache the model was trained with (e.g. data/emb/b32q); "
                                             "default: dataset.embeddings_dir of --config.")
    ap.add_argument("--processed-dir", help="Processed epochs (default: dataset.processed_dir of --config).")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if out == (Path(__file__).resolve().parents[1] / "artifacts"):
        raise SystemExit("Refusing to write into artifacts/ directly; export elsewhere and copy after review.")
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    if args.embeddings_dir:
        cfg["dataset"]["embeddings_dir"] = args.embeddings_dir
    if args.processed_dir:
        cfg["dataset"]["processed_dir"] = args.processed_dir
    device = resolve_device(cfg)
    model, train_cfg, ckpt = load_checkpoint(args.checkpoint, device)
    mvnn = ckpt.get("mvnn")
    # Data *locations* come from --config, but the epoch view (window / channels / normalisation)
    # must be the one the model was trained with.
    cfg["preprocessing"]["view"] = (train_cfg.get("preprocessing") or {}).get("view")
    if not mvnn:
        raise SystemExit("This checkpoint was trained without MVNN; the app requires whitening matrices.")

    m = train_cfg["eeg_model"]
    if (int(m["in_channels"]), int(m["in_samples"])) != (63, 225):
        raise SystemExit("The app expects 63 x 225 epochs (-0.1..0.8 s); this run used "
                         f"{m['in_channels']} x {m['in_samples']}. Update app.py before exporting it.")
    eeg, meta, n_sub = load_processed_split(cfg, "test")
    if n_sub != 1:
        raise SystemExit("The app shows one subject; set dataset.subjects to a single subject for export.")
    sub = meta["subject"].iloc[0]

    # 1. checkpoint + whitening keyed by session name (the app's convention)
    shutil.copy2(args.checkpoint, out / "best.pt")
    per_session = {g.split("/", 1)[1]: W for g, W in mvnn.items() if g.startswith(f"{sub}/")}
    shrink = (train_cfg.get("preprocessing") or {}).get("mvnn", {}).get("shrinkage", "auto")
    save_whitening(out / "mvnn_whitening.npz", per_session, shrink)

    # 2. gallery features for the test images, named by original filename
    emb = Path(cfg["dataset"]["embeddings_dir"])
    cache = ImageFeatureCache(emb / "image_features.npz", emb / "image_metadata.csv")
    test_ids = sorted(meta["stimulus_id"].astype(str).unique())
    cm = cache.metadata_df.set_index("stimulus_id")
    names = [str(cm.loc[s, "orig_filename"]) for s in test_ids]
    if len(set(names)) != len(names):
        raise SystemExit("Test image filenames are not unique; cannot key the gallery by filename.")
    dino, clip = cache.get_features(test_ids)
    v = train_cfg["vision"]
    if (dino.shape[1], clip.shape[1]) != (int(v.get("dinov2_dim", 384)), int(v.get("clip_dim", 512))):
        raise SystemExit(f"Feature cache {emb} has DINOv2/CLIP sizes {dino.shape[1]}/{clip.shape[1]} but the model "
                         f"expects {v.get('dinov2_dim')}/{v.get('clip_dim')} - pass the cache it was trained with "
                         "(--embeddings-dir).")
    np.savez(out / "gallery_features.npz", names=np.array(names), dino=dino.numpy(), clip=clip.numpy())

    # 3. signal-averaged metrics in the app's JSON layout
    ds = ThingsEEGDataset(eeg, meta, whitening=mvnn)
    sig = evaluate_signal_averaged(model, ds, cache, tuple(cfg["retrieval"]["top_k"]), device,
                                   n_draws=args.n_draws, seed=int(cfg.get("seed", 42)))
    t = train_cfg["training"]
    switches = {
        "USE_MVNN": True,
        "TRAIN_AVG_PROB": t.get("train_avg_prob", 0.0),
        "TRAIN_AVG_MAX_K": t.get("train_avg_max_k", 1),
        "LABEL_SMOOTHING": t.get("label_smoothing", 0.0),
        "SPATIAL_DEPTHWISE": (train_cfg["eeg_model"].get("conformer") or {}).get("depthwise_spatial", True),
        "AUGMENT_EEG": t.get("augment_eeg", False),
        "LEARNABLE_TEMPERATURE": t.get("learnable_temperature", False),
    }
    run_name = Path(args.checkpoint).parent.name
    (out / "test_metrics_signal_averaged.json").write_text(json.dumps(
        {"run_name": run_name, "epoch": ckpt.get("epoch"), "n_images": sig["n_images"],
         "min_repeats": sig["min_repeats"], "switches": switches,
         "all_repeats": sig["all_repeats"], "curve": sig["curve"]}, indent=2))
    print(f"Exported app artifacts to {out}")
    print(json.dumps(sig["all_repeats"], indent=2))

    # 4. optional: raw test epochs + mapping for the app's Evaluation tab
    if args.with_test_data:
        d = Path(args.data_out); d.mkdir(parents=True, exist_ok=True)
        arr = np.lib.format.open_memmap(d / "test_eeg.npy", mode="w+", dtype=np.float32, shape=(len(meta),) + tuple(eeg.shape[1:]))
        for i in range(len(meta)):
            arr[i] = eeg[i]
        arr.flush()
        fname = dict(zip(test_ids, names))
        concept = {s: concept_name(cm.loc[s, "concept"]) for s in test_ids}
        pd.DataFrame({
            "session": meta["session"].astype(str),
            "image_filename": meta["stimulus_id"].astype(str).map(fname),
            "image_concept": meta["stimulus_id"].astype(str).map(concept),
        }).to_csv(d / "test_trial_image_mapping.csv", index=False)
        print(f"Wrote {len(meta)} test epochs + mapping to {d} (point data/test_images at your stimuli test_images folder).")


if __name__ == "__main__":
    main()
