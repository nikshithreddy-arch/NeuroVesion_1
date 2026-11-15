"""MVNN whitening (src/data/mvnn.py). NumPy only - runs without torch."""

import numpy as np
import pytest

from src.data.mvnn import (
    _ledoit_wolf,
    fit_groups,
    fit_whitening,
    inverse_sqrt,
    load_whitening,
    noise_covariance,
    save_whitening,
)


def correlated_epochs(n=200, c=8, t=120, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(c, c)) * scale + np.eye(c) * 2
    return np.einsum("ij,njt->nit", mix, rng.normal(size=(n, c, t))), mix


def test_inverse_sqrt_is_symmetric_and_whitens_the_covariance():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 6))
    cov = a @ a.T + 0.5 * np.eye(6)
    w = inverse_sqrt(cov)
    np.testing.assert_allclose(w, w.T, atol=1e-10)
    np.testing.assert_allclose(w @ cov @ w.T, np.eye(6), atol=1e-8)


def test_whitened_epochs_have_identity_noise_covariance():
    x, _ = correlated_epochs()
    w, _ = fit_whitening(x, shrinkage=0.0)
    y = np.einsum("ij,njt->nit", w, x)
    cov, _ = noise_covariance(y, shrinkage=0.0)
    np.testing.assert_allclose(cov, np.eye(8), atol=1e-4)


def test_ledoit_wolf_matches_sklearn_when_available():
    sk = pytest.importorskip("sklearn.covariance")
    x = np.random.default_rng(2).normal(size=(50, 10)) @ np.random.default_rng(3).normal(size=(10, 10))
    ours, s_ours = _ledoit_wolf(x)
    ref, s_ref = sk.ledoit_wolf(x)
    assert s_ours == pytest.approx(s_ref, rel=1e-6)
    np.testing.assert_allclose(ours, ref, rtol=1e-6, atol=1e-10)


def test_ledoit_wolf_shrinks_more_when_samples_are_scarce():
    rng = np.random.default_rng(4)
    mix = rng.normal(size=(10, 10))        # non-identity truth (for white noise, full shrinkage is optimal)
    _, few = _ledoit_wolf(rng.normal(size=(12, 10)) @ mix)
    _, many = _ledoit_wolf(rng.normal(size=(5000, 10)) @ mix)
    assert 0.0 <= many < few <= 1.0


def test_fixed_shrinkage_validated():
    x, _ = correlated_epochs(n=5)
    with pytest.raises(ValueError):
        fit_whitening(x, shrinkage=1.5)


def test_fit_groups_uses_only_masked_trials_and_one_matrix_per_group():
    a, _ = correlated_epochs(n=60, seed=10)
    b, _ = correlated_epochs(n=60, seed=11, scale=3.0)       # very different noise
    eeg = np.concatenate([a, b])
    groups = ["s1/ses-01"] * 60 + ["s1/ses-02"] * 60
    # Train-only mask: the second half of each group is "test" and must not influence W.
    mask = np.array(([True] * 30 + [False] * 30) * 2)
    ref = fit_groups(eeg, groups, mask, shrinkage=0.0, max_epochs_per_group=None)
    eeg2 = eeg.copy()
    eeg2[~mask] *= 100.0                                      # corrupt the held-out trials
    again = fit_groups(eeg2, groups, mask, shrinkage=0.0, max_epochs_per_group=None)
    assert sorted(ref) == ["s1/ses-01", "s1/ses-02"]
    for g in ref:
        np.testing.assert_allclose(ref[g], again[g], rtol=1e-6)
    assert not np.allclose(ref["s1/ses-01"], ref["s1/ses-02"], atol=1e-2)


def test_fit_groups_errors_when_a_group_has_no_fitting_trials():
    x, _ = correlated_epochs(n=4)
    with pytest.raises(ValueError, match="No fitting trials"):
        fit_groups(x, ["a", "a", "b", "b"], np.array([True, True, False, False]))


def test_fit_groups_subsampling_is_deterministic():
    x, _ = correlated_epochs(n=100)
    g = ["s"] * 100
    w1 = fit_groups(x, g, max_epochs_per_group=20, seed=3)["s"]
    w2 = fit_groups(x, g, max_epochs_per_group=20, seed=3)["s"]
    np.testing.assert_array_equal(w1, w2)


def test_save_load_roundtrip_uses_the_app_layout(tmp_path):
    mats = {"ses-02": np.eye(3, dtype=np.float32) * 2, "ses-01": np.eye(3, dtype=np.float32)}
    path = save_whitening(tmp_path / "m.npz", mats, "auto")
    z = np.load(path)
    assert z["W"].shape == (2, 3, 3) and list(z["sessions"]) == ["ses-01", "ses-02"]
    loaded = load_whitening(path)
    np.testing.assert_array_equal(loaded["ses-02"], mats["ses-02"])
