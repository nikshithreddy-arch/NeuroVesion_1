"""Lightweight tests for Phase 3 seed isolation and provenance generation."""

from __future__ import annotations

import hashlib
import json
import numpy as np
import pandas as pd
import torch

from src.training.train_alignment import (
    collect_provenance,
    fit_mvnn_for_run,
    mvnn_settings,
    split_by_stimulus,
)


def _independent_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_split_seed_isolated_from_training_seed():
    stim_ids = [f"img_{i:03d}" for i in range(40) for _ in range(2)]
    concepts = [f"c_{i // 2:02d}" for i in range(40) for _ in range(2)]

    tr1, va1 = split_by_stimulus(stim_ids, val_fraction=0.2, seed=42, groups=concepts)
    tr2, va2 = split_by_stimulus(stim_ids, val_fraction=0.2, seed=42, groups=concepts)
    tr3, va3 = split_by_stimulus(stim_ids, val_fraction=0.2, seed=123, groups=concepts)

    assert np.array_equal(tr1, tr2) and np.array_equal(va1, va2)
    assert not np.array_equal(va1, va3)


def test_mvnn_seed_independent_and_preserves_global_rng():
    rng = np.random.default_rng(7)
    eeg = rng.standard_normal((20, 4, 25)).astype(np.float32)
    meta = pd.DataFrame({"mvnn_group": ["sub-01/ses-01"] * 20})
    train_idx = np.arange(20)

    cfg_a = {"seed": 42, "preprocessing": {"mvnn": {"enabled": True, "shrinkage": "auto", "max_epochs_per_session": 10, "seed": 0}}}
    cfg_b = {"seed": 2026, "preprocessing": {"mvnn": {"enabled": True, "shrinkage": "auto", "max_epochs_per_session": 10, "seed": 0}}}

    assert mvnn_settings(cfg_a)["seed"] == 0
    assert mvnn_settings(cfg_b)["seed"] == 0

    np.random.seed(999)
    torch.manual_seed(999)
    np_state_before = np.random.get_state()[1].copy()
    torch_state_before = torch.get_rng_state().clone()

    mats_a = fit_mvnn_for_run(cfg_a, eeg, meta, train_idx)
    mats_b = fit_mvnn_for_run(cfg_b, eeg, meta, train_idx)

    assert np.allclose(mats_a["sub-01/ses-01"], mats_b["sub-01/ses-01"])
    assert np.array_equal(np.random.get_state()[1], np_state_before)
    assert torch.equal(torch.get_rng_state(), torch_state_before)


def test_collect_provenance_hashes_exact_manifests_and_cache(tmp_path):
    proc_dir = tmp_path / "processed"
    emb_dir = tmp_path / "emb"
    proc_dir.mkdir()
    emb_dir.mkdir()

    # Create mock processed split files and manifests
    tr_eeg = proc_dir / "sub-01_ses-01_train_eeg.npy"
    te_eeg = proc_dir / "sub-01_ses-01_test_eeg.npy"
    tr_meta = proc_dir / "sub-01_ses-01_train_meta.csv"
    te_meta = proc_dir / "sub-01_ses-01_test_meta.csv"
    tr_eeg.write_bytes(b"train_eeg")
    te_eeg.write_bytes(b"test_eeg")
    tr_meta.write_text("stimulus_id,category_name\nimg_0,cat_0\n", encoding="utf-8")
    te_meta.write_text("stimulus_id,category_name\nimg_1,cat_1\n", encoding="utf-8")

    # Create mock visual feature cache
    feat_npz = emb_dir / "image_features.npz"
    feat_meta = emb_dir / "image_metadata.csv"
    feat_npz.write_bytes(b"npz_bytes")
    feat_meta.write_text("stimulus_id\nimg_0\nimg_1\n", encoding="utf-8")

    cfg = {
        "dataset": {
            "processed_dir": str(proc_dir),
            "embeddings_dir": str(emb_dir),
            "subjects": ["sub-01"],
            "sessions": ["ses-01"],
        }
    }
    prov = collect_provenance(cfg, training_seed=123, split_seed=42, mvnn_seed=0, eval_seed=42, synthetic=False)

    assert prov["seeds"] == {"training_seed": 123, "split_seed": 42, "mvnn_seed": 0, "eval_seed": 42}
    assert prov["hashes"]["dataset_manifests"]["sub-01_ses-01_train_meta.csv"]["sha256"] == _independent_sha256(tr_meta)
    assert prov["hashes"]["dataset_manifests"]["sub-01_ses-01_test_meta.csv"]["sha256"] == _independent_sha256(te_meta)
    assert prov["hashes"]["visual_feature_cache"]["image_features.npz"]["sha256"] == _independent_sha256(feat_npz)
    assert prov["hashes"]["visual_feature_cache"]["image_metadata.csv"]["sha256"] == _independent_sha256(feat_meta)
    assert prov["hashes"]["eval_retrieval_py"] is not None
    assert prov["hashes"]["eval_signal_averaged_py"] is not None
    json.dumps(prov)

    # Missing required manifest must raise FileNotFoundError instead of silently returning {}
    tr_meta.unlink()
    try:
        collect_provenance(cfg, training_seed=123, split_seed=42, mvnn_seed=0, eval_seed=42, synthetic=False)
        assert False, "Expected FileNotFoundError when required manifest is missing"
    except FileNotFoundError:
        pass


def test_run_training_wires_split_seed_not_training_seed(tmp_path):
    """Integration test: verify run_training() passes training.split_seed (not cfg['seed']) to split_by_stimulus."""
    import src.training.train_alignment as ta

    recorded_seeds = []
    orig_split = ta.split_by_stimulus

    class _StopAfterSplit(Exception):
        pass

    def _spy_split(stimulus_ids, val_fraction, seed, groups=None):
        recorded_seeds.append(seed)
        raise _StopAfterSplit()

    def _make_cfg(train_seed: int, split_seed: int):
        return {
            "seed": train_seed,
            "eeg_model": {"encoder_type": "conformer", "in_channels": 63, "in_samples": 225, "eeg_rep_dim": 512},
            "vision": {"dinov2_dim": 384, "clip_dim": 512, "image_embed_dim": 512},
            "training": {
                "run_name": f"spy_s{train_seed}",
                "checkpoint_dir": str(tmp_path / "ckpts"),
                "val_fraction": 0.2,
                "val_split": "image",
                "split_seed": split_seed,
            },
            "retrieval": {"results_dir": str(tmp_path / "res"), "top_k": [1, 5]},
        }

    ta.split_by_stimulus = _spy_split
    try:
        for s in (42, 123, 2026):
            try:
                ta.run_training(_make_cfg(train_seed=s, split_seed=42), synthetic=True)
                assert False, "Expected _StopAfterSplit"
            except _StopAfterSplit:
                pass
    finally:
        ta.split_by_stimulus = orig_split

    assert recorded_seeds == [42, 42, 42], f"Expected [42, 42, 42], got {recorded_seeds}"
