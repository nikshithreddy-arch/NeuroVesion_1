"""
Cache frozen DINOv2 + CLIP features for every stimulus image (README Phase 5).

    python scripts/cache_features.py --config configs/phase1.yaml [--split train|test|both]

Reads stimulus ids from the stimuli manifest, so it does not need the EEG to be processed
first. Output: <embeddings_dir>/image_features.npz + image_metadata.csv. NOTE: first run
downloads DINOv2 (torch.hub / GitHub) and CLIP (Hugging Face) weights.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.event_parser import StimuliResolver  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.vision.cache_embeddings import cache_image_features  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--split", choices=["train", "test", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None, help="Only the first N ids (smoke test).")
    # Step 2: build several feature sets side by side without editing the config.
    ap.add_argument("--embeddings-dir", help="Override dataset.embeddings_dir (output folder).")
    ap.add_argument("--clip-model", help="e.g. ViT-B-32, ViT-L-14, ViT-H-14")
    ap.add_argument("--clip-pretrained", help="e.g. openai, laion2b_s32b_b79k")
    ap.add_argument("--quickgelu", action="store_true", help="Force QuickGELU (correct for OpenAI weights).")
    ap.add_argument("--dinov2-model", help="e.g. dinov2_vits14, dinov2_vitb14")
    ap.add_argument("--batch-size", type=int)
    args = ap.parse_args()

    cfg = load_config(args.config)
    d, v = cfg["dataset"], cfg["vision"]
    if args.embeddings_dir: d["embeddings_dir"] = args.embeddings_dir
    if args.clip_model: v["clip_model"] = args.clip_model
    if args.clip_pretrained: v["clip_pretrained"] = args.clip_pretrained
    if args.quickgelu: v["clip_force_quick_gelu"] = True
    if args.dinov2_model: v["dinov2_model"] = args.dinov2_model
    if args.batch_size: v["cache_batch_size"] = args.batch_size
    resolver = StimuliResolver(
        d["stimuli_tsv"], d["stimuli_dir"], d.get("training_zip"),
        training_images_dir=d.get("training_images_dir"), test_images_dir=d.get("test_images_dir"),
    )
    ids = resolver.df_stimuli["stimulus_id"].astype(str).tolist()
    if args.split != "both":
        ids = [i for i in ids if i.startswith(f"stim-{args.split}")]
    if args.limit:
        ids = ids[: args.limit]

    cache_image_features(
        ids, resolver, output_dir=d["embeddings_dir"], batch_size=int(v["cache_batch_size"]),
        device="cuda" if cfg["training"].get("device_auto", True) and __import__("torch").cuda.is_available() else cfg["training"]["device"],
        dinov2_model=v["dinov2_model"], clip_model=v["clip_model"], clip_pretrained=v["clip_pretrained"],
        clip_force_quick_gelu=bool(v.get("clip_force_quick_gelu", False)),
    )
    resolver.close()

    # Fail loudly instead of training later on a partial cache.
    import pandas as pd
    try:
        n_cached = len(pd.read_csv(Path(d["embeddings_dir"]) / "image_metadata.csv"))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        n_cached = 0
    if n_cached < len(ids):
        raise SystemExit(f"Only {n_cached} / {len(ids)} images were cached - see the warnings above "
                         "(wrong image folder, missing files or git-annex placeholders). "
                         "Run: python scripts/check_dataset.py --config <cfg>")
    print(f"All {n_cached} images cached.")


if __name__ == "__main__":
    main()
