"""
EEG-image contrastive alignment training (README Phases 2-8).

    python -m src.training.train_alignment --config configs/phase1.yaml
    python -m src.training.train_alignment --config configs/phase1_repro.yaml      # reproduces artifacts/best.pt recipe
    python -m src.training.train_alignment --config configs/phase1.yaml --encoder gnn_conformer
    python -m src.training.train_alignment --synthetic --epochs 5                  # no dataset needed

Every run writes, under ``<checkpoint_dir>/<run_name>/``: ``config.yaml`` (exact config used),
``history.csv`` (per-epoch loss / validation metrics), ``best.pt`` and - when MVNN is on -
``mvnn_whitening.npz``; and, under ``<results_dir>/<run_name>/``: ``test_metrics.json``.

Optional recipe switches (all off by default, see configs/phase1_repro.yaml):
    preprocessing.mvnn.enabled        per-session MVNN whitening fitted on training trials only
    training.warmup_epochs / _steps   linear LR warm-up, then cosine decay (per step); the longer of the two wins
    training.augment_eeg              gaussian noise / time shift / channel drop on each batch
    training.train_avg_prob/max_k     replace a trial by the mean of k repeats of the same image
    training.label_smoothing          InfoNCE label smoothing (false-negative-safe)
    training.learnable_temperature    learn 1/T (model.logit_scale) instead of a fixed T
    training.ema_decay                keep an exponential moving average of the weights (e.g. 0.999);
                                      validation, early stopping and best.pt use the EMA weights
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.eeg_dataset import ConcatArray, RepeatAveragingDataset, ThingsEEGDataset
from src.data.epoch_view import EpochView, read_epoch_info
from src.data.mvnn import fit_groups, save_whitening
from src.evaluation.retrieval import evaluate_retrieval
from src.models.aligner import NeuroVisionModel, build_model
from src.models.subject_adversary import dann_lambda
from src.training.losses import batch_retrieval_accuracy, info_nce_loss
from src.utils.config import ConfigDict, load_config
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger("neurovision.train")


# --------------------------------------------------------------------------------------
# Data helpers
# --------------------------------------------------------------------------------------
def resolve_sessions(ds: Any, sub: str, split: str) -> List[str]:
    """
    Sessions to load for one subject. Uses ``dataset.sessions`` if given, else
    ``dataset.session`` if given, else every ``<sub>_ses-*_<split>_eeg.npy`` found in
    ``processed_dir`` (so a config that only names subjects uses all of their sessions).
    """
    if ds.get("sessions"):
        return list(ds["sessions"])
    if ds.get("session"):
        return [ds["session"]]
    found = sorted(Path(ds["processed_dir"]).glob(f"{sub}_ses-*_{split}_eeg.npy"))
    sessions = [re.match(rf"{re.escape(sub)}_(ses-[^_]+)_{split}_eeg\.npy", p.name).group(1) for p in found]
    if not sessions:
        raise FileNotFoundError(
            f"No processed {split} epochs for {sub} in {ds['processed_dir']}. "
            f"Run: python scripts/build_epochs.py --config <cfg>"
        )
    return sessions


def load_processed_split(cfg: Any, split: str) -> Tuple[Any, pd.DataFrame, int]:
    """
    Load epochs written by ``scripts/build_epochs.py`` for every configured subject/session.

    Returns (eeg array [memmap / ConcatArray], metadata DataFrame, number of subjects). The
    metadata gains ``subject``, ``session``, ``subject_idx`` and ``mvnn_group``
    ("<sub>/<ses>") columns. Nothing is read into RAM until trials are indexed.
    """
    ds = cfg["dataset"]
    prep = cfg.get("preprocessing") or {}
    view_cfg = prep.get("view")
    subjects = ds.get("subjects") or [ds["subject"]]
    arrays, metas = [], []
    for s_idx, sub in enumerate(subjects):
        for ses in resolve_sessions(ds, sub, split):
            base = Path(ds["processed_dir"]) / f"{sub}_{ses}_{split}"
            eeg_path, meta_path = Path(f"{base}_eeg.npy"), Path(f"{base}_meta.csv")
            if not (eeg_path.exists() and meta_path.exists()):
                raise FileNotFoundError(
                    f"Processed epochs not found: {eeg_path}. "
                    f"Run: python scripts/build_epochs.py --config <cfg>"
                )
            arr = np.load(eeg_path, mmap_mode="r")
            if view_cfg:
                arr = EpochView(arr, read_epoch_info(eeg_path, arr.shape[2], prep), view_cfg)
            arrays.append(arr)
            meta = pd.read_csv(meta_path)
            meta["subject"], meta["session"], meta["subject_idx"] = sub, ses, s_idx
            meta["mvnn_group"] = f"{sub}/{ses}"
            metas.append(meta)
    eeg = arrays[0] if len(arrays) == 1 else ConcatArray(arrays)
    if view_cfg and split == "train":
        logger.info(f"Epoch view: {arrays[0].describe()}")
    return eeg, pd.concat(metas, ignore_index=True), len(subjects)


def match_vision_to_cache(cfg: Any, cache: Any) -> None:
    """Set vision.dinov2_dim / clip_dim from the cached feature arrays (any CLIP / DINOv2 size)."""
    v = cfg["vision"]
    if getattr(cache, "dinov2_feats", None) is None or getattr(cache, "clip_feats", None) is None:
        return
    d, c = int(cache.dinov2_feats.shape[1]), int(cache.clip_feats.shape[1])
    if (int(v.get("dinov2_dim", 384)), int(v.get("clip_dim", 512))) != (d, c):
        logger.info(f"Image features: DINOv2 {d}-d, CLIP {c}-d (config said {v.get('dinov2_dim')} / {v.get('clip_dim')}).")
    v["dinov2_dim"], v["clip_dim"] = d, c


def match_model_to_data(cfg: Any, eeg: Any) -> None:
    """Set eeg_model.in_channels / in_samples (and ch_names for the GNN) from the loaded epochs."""
    m = cfg["eeg_model"]
    c, t = int(eeg.shape[1]), int(eeg.shape[2])
    if (int(m["in_channels"]), int(m["in_samples"])) != (c, t):
        logger.info(f"Model input set to {c} channels x {t} samples (config said {m['in_channels']} x {m['in_samples']}).")
    m["in_channels"], m["in_samples"] = c, t
    first = eeg.arrays[0] if isinstance(eeg, ConcatArray) else eeg
    if isinstance(first, EpochView):
        m["ch_names"] = list(first.ch_names)


def split_by_stimulus(
    stimulus_ids: List[str], val_fraction: float, seed: int, groups: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split trial indices into train/val **by image**, never by trial, so every validation image
    is completely unseen during training (no repetition leakage across the split).

    groups : optional per-trial labels (e.g. the THINGS concept). When given, whole groups go to
        validation (~val_fraction of the groups), so validation concepts are never trained on -
        the same zero-shot situation as the THINGS-EEG2 test set, whose 200 concepts are disjoint
        from the training concepts. A by-image split instead validates on concepts the model has
        already seen, which overrates variants that learn concept identity (Step 1 finding).
    """
    if groups is not None:
        if len(groups) != len(stimulus_ids):
            raise ValueError("groups must have one label per trial.")
        g = np.asarray([str(x) for x in groups])
        unique_g = sorted(set(g.tolist()))
        if val_fraction <= 0 or len(unique_g) < 4:
            return np.arange(len(stimulus_ids)), np.array([], dtype=int)
        rng = np.random.default_rng(seed)
        n_val = int(min(max(2, round(val_fraction * len(unique_g))), len(unique_g) - 2))
        val_g = set(rng.choice(unique_g, size=n_val, replace=False).tolist())
        is_val = np.array([x in val_g for x in g])
        return np.where(~is_val)[0], np.where(is_val)[0]

    unique = sorted(set(stimulus_ids))
    if val_fraction <= 0 or len(unique) < 4:
        return np.arange(len(stimulus_ids)), np.array([], dtype=int)
    rng = np.random.default_rng(seed)
    n_val = int(min(max(2, round(val_fraction * len(unique))), len(unique) - 2))
    val_ids = set(rng.choice(unique, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_ids for s in stimulus_ids])
    return np.where(~is_val)[0], np.where(is_val)[0]


def resolve_device(cfg: Any) -> torch.device:
    t = cfg["training"]
    if t.get("device_auto", True) and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device(t.get("device", "cpu"))


def mvnn_settings(cfg: Any) -> Dict[str, Any]:
    m = (cfg.get("preprocessing") or {}).get("mvnn") or {}
    return {
        "enabled": bool(m.get("enabled", False)),
        "shrinkage": m.get("shrinkage", "auto"),
        "max_epochs_per_session": m.get("max_epochs_per_session", 3000),
        "seed": int(m.get("seed", (cfg.get("training") or {}).get("mvnn_seed", 0))),
    }


def fit_mvnn_for_run(cfg: Any, eeg: Any, meta: pd.DataFrame, train_idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Fit one MVNN matrix per (subject, session) on *training-image* trials only."""
    s = mvnn_settings(cfg)
    if "mvnn_group" not in meta:
        meta["mvnn_group"] = "all"
    mask = np.zeros(len(meta), bool)
    mask[train_idx] = True
    t0 = time.time()
    mats = fit_groups(eeg, meta["mvnn_group"].astype(str).tolist(), mask, s["shrinkage"],
                      s["max_epochs_per_session"], int(s["seed"]))
    logger.info(f"MVNN fitted for {len(mats)} session(s) on training trials only ({time.time() - t0:.1f}s).")
    return mats


# --------------------------------------------------------------------------------------
# Augmentation (applied to whole batches on the training device)
# --------------------------------------------------------------------------------------
def augment_batch(x: torch.Tensor, t_cfg: Any) -> torch.Tensor:
    """
    x: (B, C, T). All three operations are per-sample:
      * gaussian noise, std = augment_noise_std * (that trial's std)
      * time shift by an integer in [-augment_max_shift, +augment_max_shift], zero-padded
      * with probability augment_channel_drop_p, zero a random augment_channel_drop_frac of channels
    """
    b, c, t = x.shape
    noise = float(t_cfg.get("augment_noise_std", 0.0) or 0.0)
    max_shift = int(t_cfg.get("augment_max_shift", 0) or 0)
    drop_p = float(t_cfg.get("augment_channel_drop_p", 0.0) or 0.0)
    drop_frac = float(t_cfg.get("augment_channel_drop_frac", 0.1) or 0.1)

    if noise > 0:
        x = x + noise * x.std(dim=(1, 2), keepdim=True) * torch.randn_like(x)
    if max_shift > 0:
        shifts = torch.randint(-max_shift, max_shift + 1, (b,), device=x.device)
        idx = torch.arange(t, device=x.device).view(1, t) - shifts.view(b, 1)        # source index
        valid = (idx >= 0) & (idx < t)
        x = torch.gather(x, 2, idx.clamp(0, t - 1).unsqueeze(1).expand(b, c, t)) * valid.unsqueeze(1)
    if drop_p > 0:
        n_drop = max(1, int(round(drop_frac * c)))
        apply = torch.rand(b, device=x.device) < drop_p
        ranks = torch.rand(b, c, device=x.device).argsort(dim=1).argsort(dim=1)
        drop = (ranks < n_drop) & apply.view(b, 1)
        x = x.masked_fill(drop.unsqueeze(-1), 0.0)
    return x


def lr_lambda_factory(total_steps: int, warmup_steps: int):
    def f(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return f


# --------------------------------------------------------------------------------------
# Checkpoint IO
# --------------------------------------------------------------------------------------
def save_checkpoint(path: Path, model: NeuroVisionModel, cfg: Any, epoch: int, metrics: Dict,
                    num_subjects: int, mvnn: Optional[Dict[str, np.ndarray]] = None) -> None:
    cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    torch.save(
        {"model": model.state_dict(), "config": cfg_dict, "epoch": epoch, "metrics": metrics,
         "num_subjects": num_subjects, "mvnn": mvnn},
        path,
    )


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> Tuple[NeuroVisionModel, ConfigDict, Dict]:
    """Rebuild the model exactly as trained (from the config stored in the checkpoint).

    ``ckpt.get("mvnn")`` holds the whitening matrices ({"sub/ses": W}) when MVNN was used.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ConfigDict(ckpt["config"])
    model = build_model(cfg, num_subjects=ckpt["num_subjects"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, ckpt


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def train_model(
    cfg: Any,
    train_ds: Dataset,
    val_ds: Optional[Dataset],
    cache: Any,
    num_subjects: int,
    out_dir: Path,
    mvnn: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run contrastive training. Returns a dict with history, best epoch and checkpoint path."""
    t_cfg = cfg["training"]
    adv_cfg = cfg.get("subject_adversarial") or {}
    device = resolve_device(cfg)
    set_seed(int(cfg.get("seed", 42)))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg), f, sort_keys=False)

    model = build_model(cfg, num_subjects=num_subjects).to(device)
    ema_decay = float(t_cfg.get("ema_decay", 0.0) or 0.0)
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError("training.ema_decay must be in [0, 1).")
    ema = copy.deepcopy(model).eval() if ema_decay > 0 else None
    if ema is not None:
        for p_ in ema.parameters():
            p_.requires_grad_(False)
    adversarial = model.subject_classifier is not None
    learnable_t = bool(t_cfg.get("learnable_temperature", False))
    if not learnable_t:
        model.logit_scale.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"Encoder={cfg['eeg_model']['encoder_type']} | params={n_params:,} | device={device} | "
        f"train_trials={len(train_ds)} | val_trials={0 if val_ds is None else len(val_ds)} | "
        f"adversarial={adversarial} | mvnn={mvnn is not None}"
    )

    batch_size = min(int(t_cfg["batch_size"]), len(train_ds))
    gen = torch.Generator().manual_seed(int(cfg.get("seed", 42)))
    num_workers = int(t_cfg.get("num_workers", 0))
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds) > batch_size,
        num_workers=num_workers, generator=gen, persistent_workers=num_workers > 0,
    )
    epochs = int(t_cfg["epochs"])
    decay = [p for n, p in model.named_parameters() if p.requires_grad and n != "logit_scale"]
    groups = [{"params": decay}]
    if learnable_t:  # never weight-decay the temperature
        groups.append({"params": [model.logit_scale], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=float(t_cfg["learning_rate"]), weight_decay=float(t_cfg["weight_decay"]))
    total_steps = max(epochs * len(loader), 1)
    warmup_steps = max(int(t_cfg.get("warmup_epochs", 0) or 0) * len(loader), int(t_cfg.get("warmup_steps", 0) or 0))
    if warmup_steps == 0 and str(cfg["eeg_model"]["encoder_type"]).lower() in ("conformer", "gnn_conformer"):
        logger.warning(
            "Transformer encoder trained without LR warm-up. Adam's first updates are ~lr per weight "
            "regardless of gradient size (grad clipping does not limit them), which can push a fresh "
            "transformer into a worse region at the start. Set training.warmup_steps or warmup_epochs."
        )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total_steps, warmup_steps))
    use_amp = bool(t_cfg.get("mixed_precision", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    monitor = str(t_cfg.get("monitor", "e2i_mrr"))
    patience = int(t_cfg.get("patience", 7))
    ks = tuple(cfg["retrieval"]["top_k"])
    temperature = float(t_cfg["temperature"])
    symmetric = bool(t_cfg.get("symmetric_loss", True))
    smoothing = float(t_cfg.get("label_smoothing", 0.0) or 0.0)
    grad_clip = float(t_cfg.get("grad_clip", 0.0) or 0.0)
    do_aug = bool(t_cfg.get("augment_eeg", False))

    history: List[Dict[str, float]] = []
    best_val, best_epoch, bad_epochs = -float("inf"), -1, 0
    ckpt_path = out_dir / "best.pt"
    step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        agg = {"loss": 0.0, "nce": 0.0, "adv": 0.0, "acc": 0.0, "subj_acc": 0.0}
        n_batches = 0
        for batch in loader:
            eeg = batch["eeg"].to(device, non_blocking=True)
            if do_aug:
                eeg = augment_batch(eeg, t_cfg)
            dino, clip = (t.to(device) for t in cache.get_features(batch["stimulus_id"]))
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(eeg, dino, clip)
            nce = info_nce_loss(
                out["z_eeg"].float(), out["z_img"].float(), temperature, symmetric, batch["stimulus_id"],
                label_smoothing=smoothing, logit_scale=out["logit_scale"] if learnable_t else None,
            )
            loss = nce
            if adversarial:
                model.subject_classifier.set_lambda(dann_lambda(step / total_steps, max_lambda=float(adv_cfg["lambda_max"])))
                subj = batch["subject_idx"].to(device)
                adv = F.cross_entropy(out["subject_logits"].float(), subj)
                loss = nce + float(adv_cfg["weight"]) * adv
                agg["adv"] += adv.item()
                agg["subj_acc"] += (out["subject_logits"].argmax(1) == subj).float().mean().item()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(ema_decay).add_(pm.detach(), alpha=1.0 - ema_decay)
                    for be, bm in zip(ema.buffers(), model.buffers()):   # BatchNorm statistics
                        be.copy_(bm)

            agg["loss"] += loss.item(); agg["nce"] += nce.item()
            agg["acc"] += batch_retrieval_accuracy(out["z_eeg"].detach(), out["z_img"].detach(), batch["stimulus_id"])
            n_batches += 1
            step += 1

        row: Dict[str, float] = {"epoch": epoch, "lr": opt.param_groups[0]["lr"],
                                 "temperature": float(1.0 / model.logit_scale.exp().item()) if learnable_t else temperature}
        row.update({f"train_{k}": v / max(n_batches, 1) for k, v in agg.items()})
        if val_ds is not None and len(val_ds) > 0:
            val = evaluate_retrieval(ema if ema is not None else model, val_ds, cache, ks, device)
            row.update({f"val_{k}": v for k, v in val.items()})
            score = val[monitor]
        else:
            score = -row["train_nce"]  # no validation split: track training loss
        row["seconds"] = time.time() - t0
        history.append(row)

        logger.info(
            f"epoch {epoch:03d}/{epochs} loss={row['train_loss']:.4f} batch_acc={row['train_acc']:.3f} "
            + (f"val_{monitor}={score:.4f} val_e2i_R@1={row.get('val_e2i_recall@1', float('nan')):.3f} " if val_ds is not None else "")
            + f"({row['seconds']:.1f}s)"
        )

        if score > best_val:
            best_val, best_epoch, bad_epochs = score, epoch, 0
            save_checkpoint(ckpt_path, ema if ema is not None else model, cfg, epoch, {monitor: score}, num_subjects, mvnn)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break

    last_path = None
    if bool(t_cfg.get("save_last", False)):
        last_path = out_dir / "last.pt"
        save_checkpoint(last_path, ema if ema is not None else model, cfg, history[-1]["epoch"], {monitor: score}, num_subjects, mvnn)

    keys = sorted({k for r in history for k in r}, key=lambda k: (k != "epoch", k))
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(history)

    return {"history": history, "best_epoch": best_epoch, "best_score": best_val, "checkpoint": ckpt_path,
            "last_checkpoint": last_path, "out_dir": out_dir}


def _sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info(repo_dir: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"commit": None, "dirty": None}
    try:
        rc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True, capture_output=True, timeout=10)
        if rc.returncode == 0:
            info["commit"] = rc.stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain"], cwd=repo_dir, text=True, capture_output=True, timeout=10)
        if st.returncode == 0:
            info["dirty"] = bool(st.stdout.strip())
    except Exception:
        pass
    return info


def resolve_manifest_paths(cfg: Any) -> List[Path]:
    """Resolve the exact per-session train/test manifest CSV paths loaded by load_processed_split."""
    ds = cfg.get("dataset") or {}
    proc_dir = Path(ds.get("processed_dir", ""))
    subjects = ds.get("subjects") or ([ds["subject"]] if ds.get("subject") else [])
    paths: List[Path] = []
    for split in ("train", "test"):
        for sub in subjects:
            for ses in resolve_sessions(ds, sub, split):
                meta_path = proc_dir / f"{sub}_{ses}_{split}_meta.csv"
                if not meta_path.exists():
                    raise FileNotFoundError(f"Required dataset manifest not found: {meta_path}")
                paths.append(meta_path)
    if not paths:
        raise FileNotFoundError(f"No dataset manifests resolved from processed_dir={proc_dir}")
    return paths


def collect_provenance(
    cfg: Any,
    training_seed: int,
    split_seed: int,
    mvnn_seed: int,
    eval_seed: int,
    synthetic: bool = False,
    repo_root: Optional[Path] = None,
    git_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Collect reproducibility metadata and artifact SHA-256 hashes for a run."""
    root = repo_root or Path(__file__).resolve().parents[2]
    git = git_info if git_info is not None else _git_info(root)
    cuda_avail = torch.cuda.is_available()

    hashes: Dict[str, Any] = {
        "eval_retrieval_py": _sha256_file(root / "src/evaluation/retrieval.py"),
        "eval_signal_averaged_py": _sha256_file(root / "src/evaluation/signal_averaged.py"),
        "dataset_manifests": {},
        "visual_feature_cache": {},
    }
    if not synthetic:
        for mf in resolve_manifest_paths(cfg):
            hashes["dataset_manifests"][mf.name] = {
                "path": str(mf),
                "sha256": _sha256_file(mf),
            }
        ds = cfg.get("dataset") or {}
        emb_dir = Path(ds.get("embeddings_dir", ""))
        for fn in ("image_features.npz", "image_metadata.csv"):
            fp = emb_dir / fn
            if not fp.exists():
                raise FileNotFoundError(f"Required visual feature cache file not found: {fp}")
            hashes["visual_feature_cache"][fn] = {
                "path": str(fp),
                "sha256": _sha256_file(fp),
            }
        opt_info = emb_dir / "cache_info.json"
        if opt_info.exists():
            hashes["visual_feature_cache"]["cache_info.json"] = {
                "path": str(opt_info),
                "sha256": _sha256_file(opt_info),
            }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "gpu_model": torch.cuda.get_device_name(0) if cuda_avail else None,
        "seeds": {
            "training_seed": int(training_seed),
            "split_seed": int(split_seed),
            "mvnn_seed": int(mvnn_seed),
            "eval_seed": int(eval_seed),
        },
        "determinism": {
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        },
        "hashes": hashes,
    }

def run_training(cfg: Any, synthetic: bool = False) -> Dict[str, Any]:
    """Full pipeline: load data -> split by image -> (MVNN) -> train -> evaluate best checkpoint on test set."""
    from src.evaluation.signal_averaged import evaluate_signal_averaged

    initial_git = _git_info(Path(__file__).resolve().parents[2])
    set_seed(int(cfg.get("seed", 42)))
    run_name = cfg["training"].get("run_name") or f"{cfg['eeg_model']['encoder_type']}_{datetime.now():%Y%m%d_%H%M%S}"
    ckpt_dir = Path(cfg["training"]["checkpoint_dir"]) / run_name
    res_dir = Path(cfg["retrieval"]["results_dir"]) / run_name
    seed = int(cfg.get("seed", 42))
    split_seed = int((cfg.get("training") or {}).get("split_seed", 42))
    mvnn_seed = int(mvnn_settings(cfg)["seed"])
    eval_seed = int((cfg.get("retrieval") or {}).get("eval_seed", (cfg.get("training") or {}).get("eval_seed", 42)))

    if synthetic:
        from src.data.synthetic import make_synthetic_alignment_data

        adv_on = bool((cfg.get("subject_adversarial") or {}).get("enabled", False))
        syn = make_synthetic_alignment_data(n_subjects=2 if adv_on else 1, seed=seed)
        train_eeg, train_meta, test_eeg, test_meta, cache, num_subjects = (
            syn.train_eeg, syn.train_meta, syn.test_eeg, syn.test_meta, syn.cache, syn.num_subjects,
        )
        for m in (train_meta, test_meta):
            m["mvnn_group"] = "synthetic/ses-01"
    else:
        from src.vision.cache_embeddings import ImageFeatureCache

        emb = Path(cfg["dataset"]["embeddings_dir"])
        cache = ImageFeatureCache(emb / "image_features.npz", emb / "image_metadata.csv")
        if len(cache) == 0:
            raise FileNotFoundError(f"No cached image features in {emb}. Run: python scripts/cache_features.py")
        train_eeg, train_meta, num_subjects = load_processed_split(cfg, "train")
        test_eeg, test_meta, _ = load_processed_split(cfg, "test")
        match_model_to_data(cfg, train_eeg)

    match_vision_to_cache(cfg, cache)
    val_split = str(cfg["training"].get("val_split", "image"))
    if val_split not in ("image", "concept"):
        raise ValueError("training.val_split must be 'image' or 'concept'.")
    groups = None
    if val_split == "concept":
        if "category_name" not in train_meta:
            raise ValueError("training.val_split: concept needs a 'category_name' column in the processed metadata.")
        groups = train_meta["category_name"].astype(str).tolist()
    tr_idx, va_idx = split_by_stimulus(train_meta["stimulus_id"].astype(str).tolist(),
                                       float(cfg["training"]["val_fraction"]), split_seed, groups)
    logger.info(f"Validation split: by {val_split}")

    mvnn = None
    if mvnn_settings(cfg)["enabled"]:
        mvnn = fit_mvnn_for_run(cfg, train_eeg, train_meta, tr_idx)
        save_whitening(ckpt_dir / "mvnn_whitening.npz", mvnn, mvnn_settings(cfg)["shrinkage"])

    full_train = ThingsEEGDataset(train_eeg, train_meta, whitening=mvnn)
    t_cfg = cfg["training"]
    avg_prob = float(t_cfg.get("train_avg_prob", 0.0) or 0.0)
    if avg_prob > 0:
        train_ds: Dataset = RepeatAveragingDataset(full_train, tr_idx.tolist(), avg_prob, int(t_cfg.get("train_avg_max_k", 4)))
    else:
        train_ds = Subset(full_train, tr_idx.tolist())
    val_ds = Subset(full_train, va_idx.tolist()) if len(va_idx) else None
    test_ds = ThingsEEGDataset(test_eeg, test_meta, whitening=mvnn)
    logger.info(f"Images: train={train_meta.iloc[tr_idx]['stimulus_id'].nunique()} "
                f"val={0 if not len(va_idx) else train_meta.iloc[va_idx]['stimulus_id'].nunique()} "
                f"test={test_meta['stimulus_id'].nunique()}")

    result = train_model(cfg, train_ds, val_ds, cache, num_subjects, ckpt_dir, mvnn=mvnn)

    # Final evaluation on the held-out test images with the best checkpoint.
    device = resolve_device(cfg)
    model, _, _ = load_checkpoint(result["checkpoint"], device)
    ks = tuple(cfg["retrieval"]["top_k"])
    test_metrics = evaluate_retrieval(model, test_ds, cache, ks, device)
    sig = evaluate_signal_averaged(model, test_ds, cache, ks, device,
                                   k_curve=tuple(cfg["retrieval"].get("k_curve", (1, 2, 5, 10, 20, 40))),
                                   n_draws=int(cfg["retrieval"].get("n_draws", 10)), seed=eval_seed)
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"run_name": run_name, "best_epoch": result["best_epoch"], "metrics": test_metrics,
                   "signal_averaged": sig}, f, indent=2)
    prov = collect_provenance(cfg, training_seed=seed, split_seed=split_seed, mvnn_seed=mvnn_seed,
                              eval_seed=eval_seed, synthetic=synthetic, git_info=initial_git)
    for target_dir in (ckpt_dir, res_dir):
        target_dir.mkdir(parents=True, exist_ok=True)
        with open(target_dir / "provenance.json", "w", encoding="utf-8") as f:
            json.dump(prov, f, indent=2)
    logger.info("TEST " + " | ".join(f"{k}={v:.4f}" for k, v in test_metrics.items() if k.startswith("e2i_") and ("recall" in k or "mrr" in k)))
    logger.info("TEST signal-averaged " + " | ".join(f"{k}={v:.4f}" for k, v in sig["all_repeats"].items() if "recall" in k or k == "median_rank"))
    result["test_metrics"] = test_metrics
    result["signal_averaged"] = sig
    result["results_dir"] = res_dir
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Train EEG-image contrastive alignment.")
    p.add_argument("--config", default="configs/phase1.yaml")
    p.add_argument("--synthetic", action="store_true", help="Use synthetic data (pipeline check; no dataset needed).")
    p.add_argument("--encoder", choices=["eegnet", "conformer", "gnn_conformer"])
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--adversarial", action="store_true", help="Enable subject-adversarial learning.")
    p.add_argument("--seed", type=int)
    p.add_argument("--run-name")
    a = p.parse_args()

    cfg = load_config(a.config)
    if a.encoder: cfg["eeg_model"]["encoder_type"] = a.encoder
    if a.epochs: cfg["training"]["epochs"] = a.epochs
    if a.batch_size: cfg["training"]["batch_size"] = a.batch_size
    if a.run_name: cfg["training"]["run_name"] = a.run_name
    if a.seed is not None: cfg["seed"] = a.seed
    if a.adversarial: cfg["subject_adversarial"]["enabled"] = True
    run_training(cfg, synthetic=a.synthetic)


if __name__ == "__main__":
    main()
