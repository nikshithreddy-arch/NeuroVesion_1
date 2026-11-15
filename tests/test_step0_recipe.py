"""Tests for the reproduction-recipe pieces: loss options, whitening in the dataset, repeat
averaging, augmentation, LR schedule, signal-averaged evaluation and an end-to-end recipe run."""

import copy
import json
import logging

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.data.eeg_dataset import RepeatAveragingDataset, ThingsEEGDataset
from src.evaluation.signal_averaged import evaluate_signal_averaged
from src.training.losses import info_nce_loss
from src.training.train_alignment import augment_batch, load_checkpoint, lr_lambda_factory, run_training
from src.utils.config import load_config
from src.vision.cache_embeddings import ImageFeatureCache

logging.getLogger("neurovision.train").setLevel(logging.WARNING)


def unit(n, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g), dim=-1)


# ---- loss -----------------------------------------------------------------------------------
def test_label_smoothing_matches_torch_without_duplicates():
    a, b = unit(8, seed=1), unit(8, seed=2)
    ours = info_nce_loss(a, b, 0.1, symmetric=False, stimulus_ids=list("abcdefgh"), label_smoothing=0.1)
    ref = F.cross_entropy((a @ b.t()) / 0.1, torch.arange(8), label_smoothing=0.1)
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)


def test_label_smoothing_stays_finite_with_masked_false_negatives():
    a = unit(6, seed=3).requires_grad_(True)
    b = unit(6, seed=4)
    ids = ["x", "x", "y", "z", "z", "w"]
    loss = info_nce_loss(a, b, 0.07, stimulus_ids=ids, label_smoothing=0.1)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(a.grad).all()
    # torch's built-in smoothing would hit the -inf entries
    logits = ((a @ b.t()) / 0.07).detach().masked_fill(torch.tensor(
        [[i != j and ids[i] == ids[j] for j in range(6)] for i in range(6)]), float("-inf"))
    assert not torch.isfinite(F.cross_entropy(logits, torch.arange(6), label_smoothing=0.1))


def test_logit_scale_overrides_temperature():
    a, b = unit(5, seed=5), unit(5, seed=6)
    via_scale = info_nce_loss(a, b, temperature=123.0, logit_scale=torch.tensor(10.0))
    via_temp = info_nce_loss(a, b, temperature=0.1)
    torch.testing.assert_close(via_scale, via_temp)
    with pytest.raises(ValueError):
        info_nce_loss(a, b, label_smoothing=1.0)


# ---- dataset: whitening + repeat averaging ---------------------------------------------------
def make_meta(stims, subjects=None, groups=None):
    n = len(stims)
    return pd.DataFrame({
        "stimulus_id": stims, "tot_img_number": range(n), "category_name": "c",
        "subject_idx": subjects if subjects is not None else [0] * n,
        "mvnn_group": groups if groups is not None else ["s/ses-01"] * n,
    })


def test_dataset_applies_the_matrix_of_each_trials_session():
    x = np.random.default_rng(0).normal(size=(4, 3, 5)).astype(np.float32)
    W = {"s/ses-01": np.eye(3, dtype=np.float32) * 2, "s/ses-02": np.diag([1, 2, 3]).astype(np.float32)}
    ds = ThingsEEGDataset(x, make_meta(list("abcd"), groups=["s/ses-01", "s/ses-02"] * 2), whitening=W)
    torch.testing.assert_close(ds[0]["eeg"], torch.from_numpy(2 * x[0]))
    torch.testing.assert_close(ds[1]["eeg"], torch.from_numpy(np.diag([1., 2., 3.]).astype(np.float32) @ x[1]))
    with pytest.raises(KeyError, match="No MVNN matrix"):
        ThingsEEGDataset(x, make_meta(list("abcd"), groups=["s/ses-09"] * 4), whitening=W)


def test_repeat_averaging_only_mixes_same_image_and_subject():
    # every trial's value encodes (image, subject) so any wrong mix is visible
    stims = ["a", "a", "a", "a", "b", "b", "a", "a"]
    subj = [0, 0, 0, 0, 0, 0, 1, 1]
    val = {("a", 0): 1.0, ("b", 0): 2.0, ("a", 1): 3.0}
    x = np.stack([np.full((2, 4), val[(s, j)] + 0.01 * i, np.float32) for i, (s, j) in enumerate(zip(stims, subj))])
    ds = ThingsEEGDataset(x, make_meta(stims, subj))
    torch.manual_seed(0)
    avg = RepeatAveragingDataset(ds, range(8), prob=1.0, max_k=4)
    for _ in range(20):
        for j in range(8):
            v = avg[j]["eeg"].mean().item()
            assert abs(v - val[(stims[j], subj[j])]) < 0.1
    assert not torch.equal(avg[0]["eeg"], ds[0]["eeg"])           # it did average something
    plain = RepeatAveragingDataset(ds, range(8), prob=0.0, max_k=4)
    assert all(torch.equal(plain[j]["eeg"], ds[j]["eeg"]) for j in range(8))


def test_repeat_averaging_respects_the_index_subset():
    stims = ["a"] * 4
    x = np.arange(4, dtype=np.float32).reshape(4, 1, 1) * np.ones((4, 2, 3), np.float32)
    ds = ThingsEEGDataset(x, make_meta(stims))
    avg = RepeatAveragingDataset(ds, [0, 1], prob=1.0, max_k=4)    # trials 2, 3 are validation
    for _ in range(20):
        assert avg[0]["eeg"].max().item() <= 1.0


# ---- augmentation / schedule ----------------------------------------------------------------
def test_augmentation_shapes_and_switches():
    x = torch.randn(6, 8, 50)
    off = augment_batch(x, {"augment_noise_std": 0, "augment_max_shift": 0, "augment_channel_drop_p": 0})
    assert torch.equal(off, x)
    drop = augment_batch(x, {"augment_channel_drop_p": 1.0, "augment_channel_drop_frac": 0.25})
    assert drop.shape == x.shape
    assert ((drop.abs().sum(-1) == 0).sum(1) == 2).all()            # exactly 25% of 8 channels per trial
    ramp = torch.arange(50.).expand(4, 3, 50).clone()
    sh = augment_batch(ramp, {"augment_max_shift": 5})
    for b in range(4):                                               # a shifted ramp, zero-padded
        nz = sh[b, 0][sh[b, 0] != 0]
        assert torch.all(nz[1:] - nz[:-1] == 1)


def test_warmup_then_cosine():
    f = lr_lambda_factory(total_steps=100, warmup_steps=10)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0) and f(55) == pytest.approx(0.5, abs=1e-6) and f(100) == pytest.approx(0.0, abs=1e-9)
    assert lr_lambda_factory(100, 0)(0) == pytest.approx(1.0)


# ---- signal-averaged evaluation ---------------------------------------------------------------
class IdentityModel(torch.nn.Module):
    def encode_eeg(self, x):
        return x[:, 0, :]

    def encode_image(self, dino, clip):
        return dino

    def eval(self):
        return self


def test_signal_averaging_beats_single_trials_and_reports_curve():
    g, d, reps = 30, 16, 12
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(g, d)).astype(np.float32)
    ids = [f"stim-test{i:03d}" for i in range(g)]
    x = np.stack([np.stack([emb[i] + 3.0 * rng.normal(size=d)]) for i in range(g) for _ in range(reps)]).astype(np.float32)
    meta = make_meta([ids[i] for i in range(g) for _ in range(reps)])
    ds = ThingsEEGDataset(x, meta)
    cache = ImageFeatureCache.from_arrays(ids, emb, np.zeros((g, 4), np.float32))
    out = evaluate_signal_averaged(IdentityModel(), ds, cache, (1, 5), k_curve=(1, 4, 50), n_draws=5)
    assert out["min_repeats"] == reps and set(out["curve"]) == {"1", "4"}       # k=50 > reps is skipped
    assert out["all_repeats"]["recall@1"] > out["curve"]["4"]["recall@1"] > out["curve"]["1"]["recall@1"]
    assert out["all_repeats"]["recall@1"] >= 0.9


# ---- end to end -------------------------------------------------------------------------------
@pytest.mark.slow
def test_repro_recipe_runs_end_to_end_on_synthetic_data(tmp_path):
    cfg = load_config("configs/phase1_repro.yaml")
    cfg["eeg_model"]["conformer"].update(d_model=32, depth=1, num_heads=4)
    cfg["eeg_model"].update(eeg_rep_dim=64)
    cfg["training"].update(epochs=3, batch_size=32, warmup_epochs=1, num_workers=0, device_auto=False, device="cpu",
                           mixed_precision=False, checkpoint_dir=str(tmp_path / "ckpt"), run_name="r", learnable_temperature=True)
    cfg["retrieval"]["results_dir"] = str(tmp_path / "res")
    res = run_training(cfg, synthetic=True)
    assert all(np.isfinite(h["train_loss"]) for h in res["history"])
    assert res["history"][0]["lr"] > 0
    assert (tmp_path / "ckpt" / "r" / "mvnn_whitening.npz").exists()
    model, _, ckpt = load_checkpoint(res["checkpoint"])
    assert set(ckpt["mvnn"]) == {"synthetic/ses-01"}
    saved = json.loads((tmp_path / "res" / "r" / "test_metrics.json").read_text())
    assert "all_repeats" in saved["signal_averaged"] and "1" in saved["signal_averaged"]["curve"]
