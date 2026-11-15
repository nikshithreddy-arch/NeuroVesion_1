"""App benchmark insights (src/inference/insights.py). NumPy only."""

import numpy as np
import pytest

from src.inference.insights import averaged_whitened_epochs, curve_frame, rank_summary, rank_table


def test_averaging_whitens_each_trial_with_its_own_session():
    eeg = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
    W = np.stack([np.eye(2), 2 * np.eye(2)]).astype(np.float32)
    out = averaged_whitened_epochs(eeg, ["ses-01", "ses-02", "ses-01", "ses-02"],
                                   {"a": np.array([0, 1]), "b": np.array([3, 2])}, ["b", "a"],
                                   W, {"ses-01": 0, "ses-02": 1})
    np.testing.assert_allclose(out[1], (eeg[0] + 2 * eeg[1]) / 2)
    np.testing.assert_allclose(out[0], (eeg[2] + 2 * eeg[3]) / 2)


def test_rank_table_ranks_and_summary():
    names = ["a", "b", "c", "d"]
    g = np.eye(4, dtype=np.float32)
    # EEG embedding of "c" points at "a" -> c ranks 2nd; others are perfect
    eeg_z = np.eye(4, dtype=np.float32)
    eeg_z[2] = np.array([0.8, 0, 0.6, 0], np.float32)
    t = rank_table(np.zeros((4, 1, 1)), names, g, encode=lambda x: eeg_z[: len(x)] if len(x) == 4 else None,
                   concepts={"a": "apple"}, batch=4)
    ranks = dict(zip(t["image"], t["rank"]))
    assert ranks == {"a": 1, "b": 1, "c": 2, "d": 1}
    row = t.set_index("image").loc["c"]
    assert row["top1_concept"] == "apple" and row["top1_image"] == "a"
    s = rank_summary(t)
    assert s["recall@1"] == 0.75 and s["recall@5"] == 1.0 and s["median_rank"] == 1.0
    with pytest.raises(ValueError):
        rank_table(np.zeros((3, 1, 1)), names, g, encode=lambda x: x)


def test_curve_frame_includes_all_repeats_point():
    m = {"curve": {"10": {"recall@1": 0.14, "recall@5": 0.36}, "2": {"recall@1": 0.05}},
         "all_repeats": {"recall@1": 0.22, "recall@5": 0.46, "recall@10": 0.56}, "min_repeats": 80}
    df = curve_frame(m)
    r1 = df[df.metric == "recall@1"].sort_values("k")
    assert r1["k"].tolist() == [2, 10, 80] and r1["value"].tolist() == [0.05, 0.14, 0.22]
    assert curve_frame({}).empty
