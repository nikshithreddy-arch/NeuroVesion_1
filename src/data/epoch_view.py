"""
Load-time "view" over stored epochs: crop the time window, select channels, normalise.

Why: preprocessing ablations (README Step 1) need different windows / channel sets /
normalisations. Re-running ``build_epochs.py`` (filtering ~16k trials x 4 sessions) for each
variant is slow, so the data are built *once* as a wide superset (e.g. -0.2..1.0 s, all 63
channels, baseline-corrected, ``normalization: none``) and every variant is a cheap view of it.

Correctness: cropping a longer epoch cut from the same filtered/resampled recording gives the
exact samples a direct build would have produced (onsets are cut at integer sample offsets),
and per-trial z-scoring the cropped window equals z-scoring a directly built epoch. So the
view ``(-0.1, 0.8), all, trial_zscore`` on superset data reproduces the original pipeline.

Config (``preprocessing.view``; omit it to use the stored epochs unchanged):

    view:
      tmin: -0.1            # seconds, must lie inside the stored window
      tmax: 0.8             # exclusive end; n_samples = round((tmax - tmin) * sfreq)
      channels: all         # all | posterior17 | [list of names]
      normalization: trial_zscore   # trial_zscore | none | stored

``none`` keeps the baseline-corrected signal and converts volts to microvolts (so values are
O(1-10), not O(1e-5)); it requires epochs stored with ``normalization: none``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from src.data.channels import CHANNEL_SETS, EXPECTED_63_CHANNELS

NORMALIZATIONS = ("trial_zscore", "none", "stored")


def info_path(eeg_npy: Union[str, Path]) -> Path:
    p = str(eeg_npy)
    return Path(p[: -len("_eeg.npy")] + "_info.json") if p.endswith("_eeg.npy") else Path(p + ".info.json")


def read_epoch_info(eeg_npy: Union[str, Path], n_samples: int, prep_cfg: Any) -> Dict[str, Any]:
    """Stored-epoch description: the ``_info.json`` written by build_epochs, else the config."""
    p = info_path(eeg_npy)
    if p.exists():
        return json.loads(p.read_text())
    # Older processed files (no info.json): assume they were built with the current config.
    return {
        "tmin": float(prep_cfg["epoch_start"]),
        "sfreq": float(prep_cfg["target_sfreq"]),
        "n_samples": int(n_samples),
        "ch_names": list(EXPECTED_63_CHANNELS),
        "normalization": str(prep_cfg.get("normalization", "trial_zscore")),
        "units": "V",
        "inferred": True,
    }


def resolve_channels(spec: Union[str, Sequence[str], None], available: Sequence[str]) -> List[str]:
    if spec is None or spec == "all":
        return list(available)
    if isinstance(spec, str) and spec not in CHANNEL_SETS:
        raise ValueError(f"Unknown channel set '{spec}' (choose from {sorted(CHANNEL_SETS)} or give a list).")
    names = CHANNEL_SETS[spec] if isinstance(spec, str) else list(spec)
    missing = [c for c in names if c not in available]
    if missing:
        raise ValueError(f"Channels not in stored epochs: {missing}")
    keep = set(names)
    return [c for c in available if c in keep]        # keep the stored (canonical) order


class EpochView:
    """Array-like (supports ``len``, ``.shape``, int indexing) view over stored epochs."""

    def __init__(self, arr, info: Dict[str, Any], view: Optional[Dict[str, Any]] = None) -> None:
        view = dict(view or {})
        self.arr, self.info = arr, info
        sfreq, tmin0 = float(info["sfreq"]), float(info["tmin"])
        n0 = int(arr.shape[2])
        tmin = float(view.get("tmin", tmin0))
        tmax = float(view.get("tmax", tmin0 + n0 / sfreq))
        self.start = int(round((tmin - tmin0) * sfreq))
        self.n = int(round((tmax - tmin) * sfreq))
        if self.start < 0 or self.start + self.n > n0 or self.n <= 0:
            raise ValueError(
                f"View window [{tmin}, {tmax}) s is outside the stored epochs "
                f"[{tmin0}, {tmin0 + n0 / sfreq:.3f}) s - rebuild epochs with a wider window."
            )
        stored_ch = list(info.get("ch_names") or EXPECTED_63_CHANNELS)
        if len(stored_ch) != arr.shape[1]:
            raise ValueError(f"info lists {len(stored_ch)} channels but the array has {arr.shape[1]}.")
        self.ch_names = resolve_channels(view.get("channels", "all"), stored_ch)
        self.ch_idx = np.array([stored_ch.index(c) for c in self.ch_names])
        self.all_channels = len(self.ch_idx) == len(stored_ch)

        norm = str(view.get("normalization", "stored"))
        if norm not in NORMALIZATIONS:
            raise ValueError(f"view.normalization must be one of {NORMALIZATIONS}.")
        stored_norm = str(info.get("normalization", "trial_zscore"))
        if norm == "none" and stored_norm != "none":
            raise ValueError(
                f"view.normalization 'none' needs epochs stored without normalisation, but these were "
                f"stored with '{stored_norm}'. Rebuild with: python scripts/build_epochs.py --normalization none ..."
            )
        self.norm = norm
        self.scale = 1e6 if (norm == "none" and info.get("units", "V") == "V") else 1.0
        self.tmin, self.tmax, self.sfreq = tmin, tmin + self.n / sfreq, sfreq
        self.shape = (len(arr), len(self.ch_idx), self.n)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx: int) -> np.ndarray:
        x = np.asarray(self.arr[int(idx)], dtype=np.float32)
        x = x[:, self.start: self.start + self.n]
        if not self.all_channels:
            x = x[self.ch_idx]
        if self.norm == "trial_zscore":
            mu = x.mean(axis=1, keepdims=True)
            sd = x.std(axis=1, keepdims=True)
            x = (x - mu) / np.where(sd < 1e-8, 1.0, sd)       # same rule as build-time z-score
        elif self.scale != 1.0:
            x = x * self.scale
        return x.astype(np.float32, copy=False)

    def describe(self) -> str:
        return (f"window [{self.tmin:+.3f}, {self.tmax:+.3f}) s = {self.n} samples, "
                f"{len(self.ch_names)} channels, normalization={self.norm}")
