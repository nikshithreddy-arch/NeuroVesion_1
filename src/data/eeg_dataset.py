"""
PyTorch Dataset definition for paired THINGS-EEG2 trials.

Guarantees strict pairing between EEG trial signals and corresponding image stimuli identifiers.
The EEG array may be an in-memory ndarray, a ``np.load(..., mmap_mode="r")`` memmap, or a
``ConcatArray`` over several memmaps; trials are only read from disk when indexed, so the
full dataset is never required to fit in RAM.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ConcatArray:
    """Lazy concatenation of several arrays/memmaps along axis 0 (supports int indexing)."""

    def __init__(self, arrays: Sequence[np.ndarray]) -> None:
        if not arrays:
            raise ValueError("ConcatArray needs at least one array.")
        tail = arrays[0].shape[1:]
        if any(a.shape[1:] != tail for a in arrays):
            raise ValueError("All arrays must share the same trailing shape.")
        self.arrays = list(arrays)
        self._starts = np.cumsum([0] + [len(a) for a in arrays])
        self.shape = (int(self._starts[-1]),) + tuple(tail)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx: int) -> np.ndarray:
        idx = int(idx)
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        part = int(np.searchsorted(self._starts, idx, side="right") - 1)
        return self.arrays[part][idx - self._starts[part]]


class ThingsEEGDataset(Dataset):
    """
    PyTorch Dataset yielding paired (EEG trial, stimulus_id, metadata).

    Parameters
    ----------
    eeg_data : np.ndarray, np.memmap, ConcatArray or torch.Tensor
        Array of shape (n_trials, n_channels, n_samples).
    metadata_df : pd.DataFrame
        Trial metadata with 'stimulus_id', 'tot_img_number', 'category_name'.
        Optional columns: 'trial_idx', 'subject_idx' (int, for subject-adversarial training).
    transform : callable, optional
        Optional transformation applied to the EEG tensor.
    whitening : dict, optional
        MVNN matrices ``{group_label: W (C, C)}`` (see ``src.data.mvnn``). Each trial is
        whitened as ``W[group] @ x`` with its group taken from ``metadata_df[group_col]``.
    group_col : str
        Metadata column holding the MVNN group label (default ``"mvnn_group"``).
    """

    def __init__(
        self,
        eeg_data: Union[np.ndarray, torch.Tensor, ConcatArray],
        metadata_df: pd.DataFrame,
        transform: Optional[Any] = None,
        whitening: Optional[Dict[str, np.ndarray]] = None,
        group_col: str = "mvnn_group",
    ) -> None:
        if len(eeg_data) != len(metadata_df):
            raise ValueError(
                f"Length mismatch: eeg_data has {len(eeg_data)} trials, "
                f"metadata_df has {len(metadata_df)} rows."
            )

        self.eeg = eeg_data.float() if torch.is_tensor(eeg_data) else eeg_data
        self.metadata = metadata_df.reset_index(drop=True)
        self.transform = transform

        # Pre-extract columns once: per-item pandas .iloc is very slow at 10^5 trials.
        m = self.metadata
        self._stim_ids = m["stimulus_id"].astype(str).tolist()
        self._tot_img = m["tot_img_number"].astype(int).to_numpy()
        self._category = m["category_name"].astype(str).tolist()
        self._trial_idx = (
            m["trial_idx"].astype(int).to_numpy() if "trial_idx" in m else np.arange(len(m))
        )
        self._subject_idx = (
            m["subject_idx"].astype(int).to_numpy() if "subject_idx" in m else np.zeros(len(m), dtype=int)
        )

        self._W: Optional[torch.Tensor] = None
        self._w_idx: Optional[np.ndarray] = None
        if whitening:
            if group_col not in m:
                raise ValueError(f"Whitening requested but metadata has no '{group_col}' column.")
            labels = m[group_col].astype(str).tolist()
            names = sorted(whitening)
            missing = sorted(set(labels) - set(names))
            if missing:
                raise KeyError(f"No MVNN matrix for group(s) {missing[:5]}; available: {names}")
            pos = {n: i for i, n in enumerate(names)}
            self._W = torch.from_numpy(np.stack([np.asarray(whitening[n], dtype=np.float32) for n in names]))
            self._w_idx = np.array([pos[g] for g in labels], dtype=int)

    def __len__(self) -> int:
        return len(self.metadata)

    @property
    def eeg_tensor(self) -> torch.Tensor:
        """Backward-compatible full tensor view (materialises the data - avoid for large sets)."""
        return torch.stack([self._load(i) for i in range(len(self))])

    def _load(self, idx: int) -> torch.Tensor:
        item = self.eeg[idx]
        x = item.float() if torch.is_tensor(item) else torch.from_numpy(np.array(item, dtype=np.float32))  # copy: memmaps are read-only
        if self._W is not None:
            x = self._W[self._w_idx[idx]] @ x
        return x

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        eeg = self._load(idx)  # shape: (n_channels, n_samples)
        if self.transform is not None:
            eeg = self.transform(eeg)
        return {
            "eeg": eeg,
            "stimulus_id": self._stim_ids[idx],
            "tot_img_number": int(self._tot_img[idx]),
            "category_name": self._category[idx],
            "trial_idx": int(self._trial_idx[idx]),
            "subject_idx": int(self._subject_idx[idx]),
        }


class RepeatAveragingDataset(Dataset):
    """
    Training-time augmentation: with probability ``prob`` a trial is replaced by the mean of
    ``k`` (2..max_k) trials of the *same image and subject* drawn from ``indices``, so the
    encoder also sees the higher-SNR, repetition-averaged EEG it is evaluated on.

    Averaging happens after per-trial whitening (``base`` is whitened), because repetitions
    can come from different sessions with different MVNN matrices.

    Randomness uses ``torch`` (per-worker seeded by the DataLoader), so runs are reproducible
    and workers do not share streams.
    """

    def __init__(self, base: ThingsEEGDataset, indices: Sequence[int], prob: float = 0.5, max_k: int = 4) -> None:
        if not 0.0 <= prob <= 1.0:
            raise ValueError("prob must be in [0, 1].")
        if max_k < 1:
            raise ValueError("max_k must be >= 1.")
        self.base = base
        self.indices = [int(i) for i in indices]
        self.prob, self.max_k = float(prob), int(max_k)
        groups: Dict[tuple, List[int]] = defaultdict(list)
        for i in self.indices:
            groups[(base._stim_ids[i], int(base._subject_idx[i]))].append(i)
        self._group_of = {i: groups[(base._stim_ids[i], int(base._subject_idx[i]))] for i in self.indices}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, j: int) -> Dict[str, Any]:
        idx = self.indices[j]
        item = self.base[idx]
        peers = self._group_of[idx]
        if self.max_k < 2 or len(peers) < 2 or torch.rand(()).item() >= self.prob:
            return item
        k = int(torch.randint(2, min(self.max_k, len(peers)) + 1, ()).item())
        others = [p for p in peers if p != idx]
        pick = torch.randperm(len(others))[: k - 1].tolist()
        stack = [item["eeg"]] + [self.base[others[p]]["eeg"] for p in pick]
        item = dict(item)
        item["eeg"] = torch.stack(stack).mean(dim=0)
        return item
