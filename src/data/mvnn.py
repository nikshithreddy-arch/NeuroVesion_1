"""
Multivariate noise normalisation (MVNN) for THINGS-EEG2, after Guggenmos et al. (2018) and
Gifford et al. (2022), "epochs" variant.

For every recording session a channel x channel noise covariance is estimated by averaging
the (shrinkage-regularised) covariance of each epoch over time. The whitening matrix is the
inverse matrix square root of that covariance, ``W = Sigma^(-1/2)`` (symmetric), and each
epoch is whitened as ``W @ x``.

Leakage rule: ``W`` is fitted on *training-split* trials only (and, inside the training run,
only on trials of images used for training - never validation or test images). The same
matrix is then applied to every split of that session.

The saved file has the same layout the Streamlit app reads (``artifacts/mvnn_whitening.npz``):
``W`` (n_sessions, C, C) float32, ``sessions`` (n_sessions,) str, ``shrinkage`` float.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Union

import numpy as np


def _ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrunk covariance of ``x`` (n_samples, n_features). Same formula as sklearn."""
    n, p = x.shape
    x = x - x.mean(axis=0, keepdims=True)
    emp = x.T @ x / n
    mu = np.trace(emp) / p
    x2 = x ** 2
    beta_ = float((x2.T @ x2).sum() / n - (emp ** 2).sum())   # n * sum Var(x_i x_j)
    delta_ = float(((emp - mu * np.eye(p)) ** 2).sum())
    beta = min(beta_ / n, delta_) if delta_ > 0 else 0.0
    shrink = 0.0 if delta_ == 0 else beta / delta_
    return (1.0 - shrink) * emp + shrink * mu * np.eye(p), shrink


def _shrunk_cov(x: np.ndarray, shrinkage: Union[str, float]) -> tuple[np.ndarray, float]:
    """x: (n_samples, n_features)."""
    if shrinkage == "auto":
        return _ledoit_wolf(x)
    s = float(shrinkage)
    if not 0.0 <= s <= 1.0:
        raise ValueError("shrinkage must be 'auto' or a float in [0, 1].")
    xc = x - x.mean(axis=0, keepdims=True)
    emp = xc.T @ xc / len(xc)
    mu = np.trace(emp) / emp.shape[0]
    return (1.0 - s) * emp + s * mu * np.eye(emp.shape[0]), s


def noise_covariance(
    epochs: Union[np.ndarray, Sequence[np.ndarray]],
    shrinkage: Union[str, float] = "auto",
) -> tuple[np.ndarray, float]:
    """
    Average over epochs of the time-wise covariance of each epoch (C, T) -> (C, C).

    ``epochs`` may be an array / memmap (N, C, T) or any sequence of (C, T) arrays; it is
    iterated one epoch at a time, so memmaps are never fully loaded.
    Returns (covariance, mean shrinkage used).
    """
    total, shrinks, n = None, [], 0
    for ep in epochs:
        ep = np.asarray(ep, dtype=np.float64)
        if ep.ndim != 2:
            raise ValueError(f"Each epoch must be (channels, samples); got {ep.shape}.")
        cov, s = _shrunk_cov(ep.T, shrinkage)
        total = cov if total is None else total + cov
        shrinks.append(s)
        n += 1
    if n == 0:
        raise ValueError("Cannot estimate a noise covariance from zero epochs.")
    return total / n, float(np.mean(shrinks))


def inverse_sqrt(cov: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Symmetric inverse matrix square root of a symmetric PSD matrix."""
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    if vals.min() <= eps * max(vals.max(), eps):
        raise ValueError("Noise covariance is (near-)singular; increase shrinkage or check for flat channels.")
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def fit_whitening(
    epochs: Union[np.ndarray, Sequence[np.ndarray]],
    shrinkage: Union[str, float] = "auto",
) -> tuple[np.ndarray, float]:
    """Return (W, shrinkage) with ``W = Sigma^(-1/2)`` (C, C) float32."""
    cov, s = noise_covariance(epochs, shrinkage)
    return inverse_sqrt(cov).astype(np.float32), s


def subsample_indices(n: int, max_epochs: Optional[int], seed: int = 0) -> np.ndarray:
    """Deterministic subset of ``range(n)`` (sorted, so memmap reads stay sequential)."""
    if max_epochs is None or n <= max_epochs:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=int(max_epochs), replace=False))


class _Rows:
    """Lazy view of selected rows of an array/memmap/ConcatArray (avoids fancy-indexing a memmap)."""

    def __init__(self, arr, idx: Iterable[int]) -> None:
        self.arr, self.idx = arr, list(idx)

    def __iter__(self):
        for i in self.idx:
            yield self.arr[int(i)]

    def __len__(self) -> int:
        return len(self.idx)


def fit_groups(
    eeg,
    group_of_trial: Sequence[str],
    trial_mask: Optional[np.ndarray] = None,
    shrinkage: Union[str, float] = "auto",
    max_epochs_per_group: Optional[int] = 3000,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Fit one whitening matrix per group label (e.g. "sub-01/ses-02").

    eeg            : (N, C, T) array / memmap / ConcatArray.
    group_of_trial : length-N labels.
    trial_mask     : optional boolean (N,) - only these trials are used for fitting
                     (pass the *training* trials; validation/test trials must be excluded).
    """
    groups = np.asarray([str(g) for g in group_of_trial])
    if len(groups) != len(eeg):
        raise ValueError("group_of_trial must have one label per trial.")
    usable = np.ones(len(groups), bool) if trial_mask is None else np.asarray(trial_mask, bool)
    out: Dict[str, np.ndarray] = {}
    for g in sorted(set(groups.tolist())):
        rows = np.where((groups == g) & usable)[0]
        if len(rows) == 0:
            raise ValueError(f"No fitting trials for MVNN group '{g}'.")
        rows = rows[subsample_indices(len(rows), max_epochs_per_group, seed)]
        out[g], _ = fit_whitening(_Rows(eeg, rows), shrinkage)
    return out


def save_whitening(path: Union[str, Path], matrices: Dict[str, np.ndarray], shrinkage: Union[str, float] = "auto") -> Path:
    """Save in the app-compatible layout (W, sessions, shrinkage)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(matrices)
    np.savez(
        path,
        W=np.stack([matrices[n] for n in names]).astype(np.float32),
        sessions=np.array(names),
        shrinkage=np.float64(-1.0 if shrinkage == "auto" else float(shrinkage)),
    )
    return path


def load_whitening(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {str(n): z["W"][i].astype(np.float32) for i, n in enumerate(z["sessions"])}
