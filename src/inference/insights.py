"""
Benchmark insights for the app (NumPy only; the encoder is passed in as a function).

    averaged_whitened_epochs   all repeats of each test image, whitened per session, averaged
    rank_table                 where the true image lands among the gallery for every test image
    curve_frame                accuracy vs. number of trials averaged (from the metrics JSON)
    rank_summary               headline numbers from a rank table
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def _resolve_session_indices(sessions_arr, sess_idx):
    lookup = {str(k).split('/')[-1]: int(v) for k, v in sess_idx.items()}
    lookup.update({str(k): int(v) for k, v in sess_idx.items()})
    idxs = []
    for s in sessions_arr:
        sv = str(s)
        val = lookup.get(sv, lookup.get(sv.split('/')[-1]))
        if val is None:
            raise KeyError(f'Session {sv!r} not found in sess_idx keys {list(sess_idx.keys())}')
        idxs.append(val)
    return np.asarray(idxs, dtype=np.int64)


def averaged_whitened_epochs(
    eeg, sessions: Sequence[str], groups: Dict[str, np.ndarray], names: Sequence[str],
    W: np.ndarray, sess_idx: Dict[str, int],
) -> np.ndarray:
    """
    eeg      : (n_trials, C, T) array / memmap of raw test epochs
    sessions : session label per trial (e.g. "ses-01")
    groups   : image name -> trial row indices
    names    : image names, defines the output order
    Returns (len(names), C, T) float32: per image, mean over repeats of W[session] @ x.
    Reads one image's trials at a time, so a memmap is never fully loaded.
    """
    sessions = np.asarray(sessions)
    out = np.empty((len(names),) + tuple(eeg.shape[1:]), dtype=np.float32)
    for i, name in enumerate(names):
        rows = np.sort(np.asarray(groups[name]))
        x = np.asarray(eeg[rows], dtype=np.float32)
        k = _resolve_session_indices(sessions[rows], sess_idx)
        out[i] = np.matmul(W[k], x).mean(axis=0)
    return out


def rank_table(
    epochs: np.ndarray, names: Sequence[str], gallery_z: np.ndarray,
    encode: Callable[[np.ndarray], np.ndarray], concepts: Dict[str, str] | None = None,
    batch: int = 32,
) -> pd.DataFrame:
    """
    epochs[i] is the EEG for names[i]; gallery_z[i] is the (L2-normalised) embedding of names[i].
    encode(x: (B, C, T)) -> (B, D) L2-normalised EEG embeddings.
    """
    if len(epochs) != len(names) or len(gallery_z) != len(names):
        raise ValueError("epochs, names and gallery_z must line up one-to-one.")
    z = np.concatenate([encode(epochs[i:i + batch]) for i in range(0, len(epochs), batch)])
    sims = z @ np.asarray(gallery_z).T                       # (n, n): EEG rows x gallery cols
    true = np.diag(sims)
    rank = (sims > true[:, None]).sum(axis=1) + 1            # 1 = best
    top1 = sims.argmax(axis=1)
    concepts = concepts or {}
    return pd.DataFrame({
        "image": list(names),
        "concept": [concepts.get(n, n) for n in names],
        "rank": rank.astype(int),
        "true_score": true.astype(float),
        "top1_image": [names[j] for j in top1],
        "top1_concept": [concepts.get(names[j], names[j]) for j in top1],
        "top1_score": sims.max(axis=1).astype(float),
    }).sort_values(["rank", "true_score"], ascending=[True, False]).reset_index(drop=True)


def rank_summary(table: pd.DataFrame, ks: Iterable[int] = (1, 5, 10)) -> Dict[str, float]:
    r = table["rank"].to_numpy()
    out = {f"recall@{k}": float((r <= k).mean()) for k in ks}
    out["median_rank"] = float(np.median(r))
    out["n_images"] = int(len(r))
    return out


def curve_frame(metrics: Dict) -> pd.DataFrame:
    """Metrics JSON -> rows (k, metric, value) for recall@1/5/10, including k = all repeats."""
    rows: List[dict] = []
    for k, m in sorted((metrics.get("curve") or {}).items(), key=lambda kv: int(kv[0])):
        for name in ("recall@1", "recall@5", "recall@10"):
            if name in m:
                rows.append({"k": int(k), "metric": name, "value": float(m[name])})
    allr = metrics.get("all_repeats") or {}
    n = metrics.get("min_repeats")
    if allr and n:
        for name in ("recall@1", "recall@5", "recall@10"):
            if name in allr:
                rows.append({"k": int(n), "metric": name, "value": float(allr[name])})
    return pd.DataFrame(rows, columns=["k", "metric", "value"])
