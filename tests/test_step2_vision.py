"""Configurable image head + feature-size auto-detection (needs torch)."""

import numpy as np
import pytest
import torch

from src.models.aligner import build_model
from src.training.train_alignment import match_vision_to_cache
from src.utils.config import load_config
from src.vision.cache_embeddings import ImageFeatureCache
from src.vision.image_projection import ImageProjectionHead


def test_default_head_keeps_the_original_parameter_names():
    keys = set(ImageProjectionHead().state_dict())
    assert keys == {"net.0.weight", "net.0.bias", "net.1.weight", "net.1.bias", "net.4.weight", "net.4.bias"}


@pytest.mark.parametrize("head", ["mlp", "linear"])
@pytest.mark.parametrize("features", ["both", "clip", "dino"])
def test_head_variants_shapes_and_feature_selection(head, features):
    h = ImageProjectionHead(dinov2_dim=384, clip_dim=1024, embed_dim=512, head=head, features=features).eval()
    d, c = torch.randn(3, 384), torch.randn(3, 1024)
    z = h(d, c)
    assert z.shape == (3, 512)
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(3))
    if features == "clip":
        torch.testing.assert_close(h(torch.randn(3, 384), c), z)       # DINO input ignored
    if features == "dino":
        torch.testing.assert_close(h(d, torch.randn(3, 1024)), z)      # CLIP input ignored


def test_invalid_head_options():
    with pytest.raises(ValueError):
        ImageProjectionHead(head="transformer")
    with pytest.raises(ValueError):
        ImageProjectionHead(features="text")


def test_vision_dims_follow_the_cache_and_model_builds():
    cfg = load_config("configs/phase1_repro.yaml")
    cfg["eeg_model"]["conformer"].update(d_model=32, depth=1, num_heads=4)
    cache = ImageFeatureCache.from_arrays(["a", "b"], np.zeros((2, 768), np.float32), np.zeros((2, 1024), np.float32))
    match_vision_to_cache(cfg, cache)
    assert (cfg["vision"]["dinov2_dim"], cfg["vision"]["clip_dim"]) == (768, 1024)
    cfg["vision"]["image_head"] = "linear"
    model = build_model(cfg).eval()
    d, c = cache.get_features(["a", "b"])
    assert model.encode_image(d, c).shape == (2, cfg["vision"]["image_embed_dim"])


def test_existing_artifact_checkpoint_still_loads():
    from pathlib import Path
    ckpt = Path("artifacts/best.pt")
    if not ckpt.exists():
        pytest.skip("artifacts/best.pt not present")
    from src.training.train_alignment import load_checkpoint
    model, cfg, _ = load_checkpoint(ckpt)
    assert model.image_head.features == "both"


def test_concept_split_keeps_concepts_disjoint_and_is_deterministic():
    from src.training.train_alignment import split_by_stimulus

    concepts = [f"c{i:03d}" for i in range(100)]
    stims, groups = [], []
    for c in concepts:
        for j in range(10):                          # 10 images per concept
            for rep in range(4):                     # 4 repetitions per image
                stims.append(f"{c}_img{j}"); groups.append(c)
    tr, va = split_by_stimulus(stims, 0.05, 7, groups)
    g = np.array(groups)
    assert set(g[tr]).isdisjoint(set(g[va]))         # no concept on both sides
    assert len(set(g[va])) == 5                       # 5% of 100 concepts
    assert len(va) == 5 * 10 * 4                      # every trial of those concepts
    tr2, va2 = split_by_stimulus(stims, 0.05, 7, groups)
    assert np.array_equal(va, va2)
    # by-image (default) split leaves validation concepts in training - the Step 1 problem
    tr_i, va_i = split_by_stimulus(stims, 0.05, 7)
    assert not set(g[tr_i]).isdisjoint(set(g[va_i]))
