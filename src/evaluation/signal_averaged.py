"""
Signal-averaged EEG->image retrieval: the protocol behind the Streamlit app's benchmark numbers.

For every test image, the (whitened) EEG of its repetitions is averaged *in signal space* and
the average is encoded once. This differs from ``evaluate_retrieval``'s ``e2i_*`` group, which
encodes every single trial and averages the *embeddings*. Both are reported so runs can be
compared with each other and with the app.

    all_repeats : average of every repetition of each image
    curve[k]    : average of k randomly drawn repetitions, metrics averaged over ``n_draws``

Each image's trials are read once (one image at a time), so memory stays at
~(reps x C x T) regardless of the test-set size.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.metrics import retrieval_metrics
from src.evaluation.retrieval import embed_images


@torch.no_grad()
def evaluate_signal_averaged(
    model,
    dataset,
    cache,
    ks: Sequence[int] = (1, 5, 10),
    device="cpu",
    k_curve: Sequence[int] = (1, 2, 5, 10, 20, 40),
    n_draws: int = 10,
    seed: int = 0,
) -> Dict[str, object]:
    """
    ``dataset`` must yield dicts with "eeg" (already whitened if MVNN is used) and
    "stimulus_id" - e.g. ``ThingsEEGDataset(..., whitening=W)``.
    Returns {"all_repeats": metrics, "curve": {str(k): metrics}, "n_images", "min_repeats"}.
    """
    model.eval()
    stim_ids = getattr(dataset, "_stim_ids", None)
    if stim_ids is None:
        stim_ids = [dataset[i]["stimulus_id"] for i in range(len(dataset))]
    rows_of: Dict[str, list] = defaultdict(list)
    for i, s in enumerate(stim_ids):
        rows_of[str(s)].append(i)
    gallery = sorted(rows_of)
    min_reps = min(len(v) for v in rows_of.values())
    k_curve = [int(k) for k in k_curve if 1 <= int(k) <= min_reps]
    rng = np.random.default_rng(seed)

    z_all = []
    z_curve = {k: [] for k in k_curve}            # k -> list over images of (n_draws, D)
    for sid in gallery:
        x = torch.stack([dataset[i]["eeg"] for i in rows_of[sid]]).float()   # (R, C, T)
        batch = [x.mean(0)]
        for k in k_curve:
            for _ in range(n_draws):
                pick = torch.as_tensor(rng.choice(len(x), size=k, replace=False))
                batch.append(x[pick].mean(0))
        z = F.normalize(model.encode_eeg(torch.stack(batch).to(device)).float(), dim=-1).cpu()
        z_all.append(z[0])
        for j, k in enumerate(k_curve):
            z_curve[k].append(z[1 + j * n_draws: 1 + (j + 1) * n_draws])

    z_img = F.normalize(embed_images(model, cache, gallery, device).float(), dim=-1)
    target = torch.arange(len(gallery))
    out: Dict[str, object] = {
        "n_images": len(gallery),
        "min_repeats": int(min_reps),
        "all_repeats": retrieval_metrics(torch.stack(z_all) @ z_img.t(), target, ks),
    }
    curve = {}
    for k in k_curve:
        zk = torch.stack(z_curve[k])              # (G, n_draws, D)
        per_draw = [retrieval_metrics(zk[:, d] @ z_img.t(), target, ks) for d in range(zk.shape[1])]
        curve[str(k)] = {m: float(np.mean([p[m] for p in per_draw])) for m in per_draw[0]}
    out["curve"] = curve
    return out
