"""
Evaluate a trained checkpoint on the held-out test images (EEG->image and image->EEG).

    python scripts/evaluate.py --checkpoint checkpoints/<run>/best.pt --config configs/phase1.yaml
    python scripts/evaluate.py --checkpoint ... --topk-demo 5     # FAISS top-K retrieved images

Uses the MVNN whitening stored in the checkpoint (if the run used it), and reports
  * embedding-averaged metrics (``e2i_*`` / ``i2e_*`` / ``trial_e2i_*``), and
  * signal-averaged metrics (``signal_averaged.all_repeats`` + k-curve) - the protocol the
    Streamlit app's benchmark tab shows.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.eeg_dataset import ThingsEEGDataset  # noqa: E402
from src.evaluation.faiss_index import ImageIndex  # noqa: E402
from src.evaluation.retrieval import embed_eeg_dataset, embed_images, evaluate_retrieval  # noqa: E402
from src.evaluation.signal_averaged import evaluate_signal_averaged  # noqa: E402
from src.training.train_alignment import load_checkpoint, load_processed_split, resolve_device  # noqa: E402
from src.utils.config import ConfigDict, load_config  # noqa: E402
from src.vision.cache_embeddings import ImageFeatureCache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None,
                    help="Data locations only (processed_dir, embeddings_dir). Default: the checkpoint's own config.")
    ap.add_argument("--topk-demo", type=int, default=0, help="Print FAISS top-K images for the first test images.")
    ap.add_argument("--n-draws", type=int, default=10, help="Random draws per k for the signal-averaged k-curve.")
    ap.add_argument("--out", help="Optional path to write the metrics JSON.")
    args = ap.parse_args()

    model, train_cfg, ckpt = load_checkpoint(args.checkpoint, "cpu")
    cfg = load_config(args.config) if args.config else ConfigDict(copy.deepcopy(train_cfg.to_dict()))
    device = resolve_device(cfg)
    model = model.to(device)
    mvnn = ckpt.get("mvnn")
    # Data *locations* come from --config, but the epoch view (window / channels / normalisation)
    # must be the one the model was trained with.
    cfg["preprocessing"]["view"] = (train_cfg.get("preprocessing") or {}).get("view")
    emb = Path(cfg["dataset"]["embeddings_dir"])
    cache = ImageFeatureCache(emb / "image_features.npz", emb / "image_metadata.csv")
    eeg, meta, _ = load_processed_split(cfg, "test")
    ds = ThingsEEGDataset(eeg, meta, whitening=mvnn)
    ks = tuple(cfg["retrieval"]["top_k"])

    metrics = {
        "checkpoint": str(args.checkpoint),
        "epoch": ckpt.get("epoch"),
        "mvnn": mvnn is not None,
        "metrics": evaluate_retrieval(model, ds, cache, ks, device),
        "signal_averaged": evaluate_signal_averaged(model, ds, cache, ks, device, n_draws=args.n_draws,
                                                    seed=int(cfg.get("seed", 42))),
    }
    print(json.dumps(metrics, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(metrics, indent=2))

    if args.topk_demo:
        z_eeg, ids = embed_eeg_dataset(model, ds, device)
        gallery = sorted(set(ids))
        index = ImageIndex(embed_images(model, cache, gallery, device).numpy(), gallery)
        _, top = index.search(z_eeg[: args.topk_demo].numpy(), k=5)
        print(f"\nFAISS backend: {index.backend}")
        for true_id, retrieved in zip(ids[: args.topk_demo], top):
            print(f"  true={true_id}  top5={retrieved}")


if __name__ == "__main__":
    main()
