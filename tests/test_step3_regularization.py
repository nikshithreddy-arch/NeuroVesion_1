"""Step 3 options: EMA weights and image-head dropout (needs torch)."""

import logging

import numpy as np
import pytest
import torch
from torch.utils.data import Subset

from src.data.eeg_dataset import ThingsEEGDataset
from src.data.synthetic import make_synthetic_alignment_data
from src.models.aligner import build_model
from src.training.train_alignment import load_checkpoint, split_by_stimulus, train_model
from src.utils.config import load_config

logging.getLogger("neurovision.train").setLevel(logging.WARNING)


def small_cfg(tmp_path, **training):
    cfg = load_config("configs/phase1.yaml")
    cfg["eeg_model"]["encoder_type"] = "eegnet"
    cfg["training"].update(epochs=3, batch_size=16, learning_rate=1e-3, num_workers=0, device_auto=False,
                           device="cpu", mixed_precision=False, checkpoint_dir=str(tmp_path), patience=99, **training)
    return cfg


def data():
    syn = make_synthetic_alignment_data(n_train_images=24, n_test_images=8, reps_train=2, reps_test=2, seed=0)
    full = ThingsEEGDataset(syn.train_eeg, syn.train_meta)
    tr, va = split_by_stimulus(syn.train_meta["stimulus_id"].tolist(), 0.2, 0)
    return syn, Subset(full, tr.tolist()), Subset(full, va.tolist())


def test_ema_run_saves_smoothed_weights(tmp_path):
    syn, tr, va = data()
    plain = train_model(small_cfg(tmp_path / "a", save_last=True), tr, va, syn.cache, 1, tmp_path / "a")
    ema = train_model(small_cfg(tmp_path / "b", save_last=True, ema_decay=0.9), tr, va, syn.cache, 1, tmp_path / "b")
    assert all(np.isfinite(h["train_loss"]) for h in ema["history"])
    # identical seed + data: the raw training trajectory is the same, so the saved weights differ only by EMA
    m_plain, _, _ = load_checkpoint(plain["last_checkpoint"])
    m_ema, _, _ = load_checkpoint(ema["last_checkpoint"])
    diffs = [(a - b).abs().max().item() for a, b in zip(m_plain.parameters(), m_ema.parameters())]
    assert max(diffs) > 0
    torch.testing.assert_close(torch.tensor(plain["history"][-1]["train_loss"]),
                               torch.tensor(ema["history"][-1]["train_loss"]))


def test_invalid_ema_decay(tmp_path):
    syn, tr, va = data()
    with pytest.raises(ValueError, match="ema_decay"):
        train_model(small_cfg(tmp_path, ema_decay=1.0), tr, va, syn.cache, 1, tmp_path)


def test_image_dropout_reaches_the_head():
    cfg = load_config("configs/phase1.yaml")
    cfg["eeg_model"]["encoder_type"] = "eegnet"
    cfg["vision"]["image_dropout"] = 0.5
    head = build_model(cfg).image_head
    assert [m.p for m in head.modules() if isinstance(m, torch.nn.Dropout)] == [0.5]
