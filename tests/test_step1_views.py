"""Epoch views through the real loading path + model auto-sizing (needs torch)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.channels import EXPECTED_63_CHANNELS, POSTERIOR_17
from src.data.eeg_dataset import ConcatArray, ThingsEEGDataset
from src.data.mvnn import fit_groups
from src.models.aligner import build_model
from src.training.train_alignment import load_processed_split, match_model_to_data
from src.utils.config import load_config


def write_processed(d, sub="sub-01", sessions=("ses-01", "ses-02"), n=12, n_samples=300):
    rng = np.random.default_rng(0)
    for ses in sessions:
        base = d / f"{sub}_{ses}_train"
        np.save(f"{base}_eeg.npy", (rng.normal(scale=1e-5, size=(n, 63, n_samples))).astype(np.float32))
        pd.DataFrame({"stimulus_id": [f"stim-train{i % 4:05d}" for i in range(n)],
                      "tot_img_number": range(n), "category_name": "c"}).to_csv(f"{base}_meta.csv", index=False)
        (d / f"{sub}_{ses}_train_info.json").write_text(json.dumps({
            "tmin": -0.2, "sfreq": 250.0, "n_samples": n_samples, "ch_names": EXPECTED_63_CHANNELS,
            "normalization": "none", "units": "V"}))


@pytest.fixture
def cfg(tmp_path):
    write_processed(tmp_path)
    c = load_config("configs/phase1_repro.yaml")
    c["dataset"]["processed_dir"] = str(tmp_path)
    c["dataset"]["session"] = None
    c["preprocessing"]["view"] = {"tmin": 0.0, "tmax": 1.0, "channels": "posterior17", "normalization": "none"}
    return c


def test_view_applies_through_load_processed_split(cfg):
    eeg, meta, n_sub = load_processed_split(cfg, "train")
    assert isinstance(eeg, ConcatArray) and eeg.shape == (24, 17, 250)
    assert set(meta["mvnn_group"]) == {"sub-01/ses-01", "sub-01/ses-02"}
    assert 1 < np.abs(eeg[0]).mean() < 100                         # microvolts after the 'none' view


def test_model_is_sized_from_the_view_and_whitening_matches(cfg):
    eeg, meta, n_sub = load_processed_split(cfg, "train")
    match_model_to_data(cfg, eeg)
    m = cfg["eeg_model"]
    assert (m["in_channels"], m["in_samples"]) == (17, 250)
    assert set(m["ch_names"]) == set(POSTERIOR_17)
    mvnn = fit_groups(eeg, meta["mvnn_group"].tolist(), shrinkage="auto")
    assert next(iter(mvnn.values())).shape == (17, 17)
    ds = ThingsEEGDataset(eeg, meta, whitening=mvnn)
    cfg["eeg_model"]["conformer"].update(d_model=32, depth=1, num_heads=4)
    model = build_model(cfg).eval()
    with torch.no_grad():
        z = model.encode_eeg(torch.stack([ds[i]["eeg"] for i in range(3)]))
    assert z.shape == (3, cfg["eeg_model"]["eeg_embed_dim"]) and torch.isfinite(z).all()


def test_gnn_uses_the_viewed_channel_names(cfg):
    pytest.importorskip("torch_geometric")
    eeg, _, _ = load_processed_split(cfg, "train")
    match_model_to_data(cfg, eeg)
    cfg["eeg_model"]["encoder_type"] = "gnn_conformer"
    cfg["eeg_model"]["conformer"].update(d_model=32, depth=1, num_heads=4)
    model = build_model(cfg).eval()
    with torch.no_grad():
        z = model.encode_eeg(torch.randn(2, 17, 250))
    assert torch.isfinite(z).all()
