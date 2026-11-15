"""Load-time epoch views (src/data/epoch_view.py). NumPy only."""

import json

import numpy as np
import pytest

from src.data.channels import EXPECTED_63_CHANNELS, POSTERIOR_17
from src.data.epoch_view import EpochView, read_epoch_info

SF = 250.0


def epoch(continuous, onset, tmin, tmax, base=(-0.1, 0.0), zscore=True):
    """Reference implementation of build-time epoching (same arithmetic as preprocessing.py)."""
    n = int(round((tmax - tmin) * SF))
    s = int(round((onset + tmin) * SF))
    x = continuous[:, s:s + n].astype(np.float64).copy()
    b0, b1 = int(round((base[0] - tmin) * SF)), int(round((base[1] - tmin) * SF))
    x -= x[:, b0:b1].mean(-1, keepdims=True)
    if zscore:
        sd = x.std(-1, keepdims=True)
        x = (x - x.mean(-1, keepdims=True)) / np.where(sd < 1e-8, 1.0, sd)
    return x.astype(np.float32)


@pytest.fixture
def wide():
    rng = np.random.default_rng(0)
    cont = rng.normal(scale=2e-5, size=(63, 4000)) + 1e-5 * np.sin(np.arange(4000) / 9.0)
    onsets = [2.0, 5.5, 9.0]
    arr = np.stack([epoch(cont, o, -0.2, 1.0, zscore=False) for o in onsets])
    info = {"tmin": -0.2, "sfreq": SF, "n_samples": arr.shape[2], "ch_names": EXPECTED_63_CHANNELS,
            "normalization": "none", "units": "V"}
    return cont, onsets, arr, info


def test_view_of_superset_reproduces_a_direct_build(wide):
    cont, onsets, arr, info = wide
    v = EpochView(arr, info, {"tmin": -0.1, "tmax": 0.8, "normalization": "trial_zscore"})
    assert v.shape == (3, 63, 225)
    for i, o in enumerate(onsets):
        np.testing.assert_allclose(v[i], epoch(cont, o, -0.1, 0.8, zscore=True), atol=2e-4)


def test_no_zscore_view_keeps_baseline_and_converts_to_microvolts(wide):
    cont, onsets, arr, info = wide
    v = EpochView(arr, info, {"tmin": 0.0, "tmax": 1.0, "normalization": "none"})
    assert v.shape == (3, 63, 250)
    direct = epoch(cont, onsets[1], -0.1, 1.0, zscore=False)[:, 25:]   # baseline from -0.1..0
    np.testing.assert_allclose(v[1], direct * 1e6, rtol=1e-4, atol=1e-3)
    assert 0.1 < np.abs(v[1]).mean() < 100                             # microvolt scale


def test_channel_subset_keeps_canonical_order(wide):
    _, _, arr, info = wide
    v = EpochView(arr, info, {"channels": "posterior17"})
    assert len(v.ch_names) == 17 and set(v.ch_names) == set(POSTERIOR_17)
    order = [EXPECTED_63_CHANNELS.index(c) for c in v.ch_names]
    assert order == sorted(order)
    np.testing.assert_array_equal(v[0], arr[0][order])                  # 'stored' normalisation = untouched
    with pytest.raises(ValueError, match="Unknown channel set"):
        EpochView(arr, info, {"channels": "frontal"})
    with pytest.raises(ValueError, match="not in stored"):
        EpochView(arr, info, {"channels": ["Oz", "XYZ"]})


def test_invalid_views_fail_loudly(wide):
    _, _, arr, info = wide
    with pytest.raises(ValueError, match="outside the stored epochs"):
        EpochView(arr, info, {"tmin": -0.3, "tmax": 0.8})
    with pytest.raises(ValueError, match="outside the stored epochs"):
        EpochView(arr, info, {"tmin": 0.0, "tmax": 1.2})
    zinfo = dict(info, normalization="trial_zscore")
    with pytest.raises(ValueError, match="stored without normalisation"):
        EpochView(arr, zinfo, {"normalization": "none"})
    with pytest.raises(ValueError, match="must be one of"):
        EpochView(arr, info, {"normalization": "robust"})


def test_info_json_is_used_and_old_files_fall_back_to_config(tmp_path):
    npy = tmp_path / "sub-01_ses-01_test_eeg.npy"
    prep = {"epoch_start": -0.1, "target_sfreq": 250.0, "normalization": "trial_zscore"}
    old = read_epoch_info(npy, 225, prep)
    assert old["inferred"] and old["tmin"] == -0.1 and old["n_samples"] == 225
    (tmp_path / "sub-01_ses-01_test_info.json").write_text(json.dumps({"tmin": -0.2, "sfreq": 250.0, "normalization": "none"}))
    assert read_epoch_info(npy, 300, prep)["tmin"] == -0.2
