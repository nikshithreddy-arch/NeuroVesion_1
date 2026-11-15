"""
Diagnose early-training loss increases (e.g. the failing
``test_advanced_encoders_train_a_few_steps_without_nan`` cases).

Re-creates that test's exact setup (synthetic data, 38 training trials, batch 16, 2 batches per
epoch) and trains each variant below, changing ONE setting at a time. For every optimiser step
it prints:

    lr          learning rate used for the step
    batch       training-batch InfoNCE (train mode, dropout on) - what the test averages
    chance      ln(#valid candidates) for that batch: the loss of an uninformative model
    probe       InfoNCE on ALL training trials in eval mode (deterministic, no dropout)
    probe_ch    chance level of the probe
    logit_sd    std of the probe logits (cos / T): growth with a flat/worse probe = overconfidence
    gnorm       gradient norm before clipping
    rel_upd     ||delta theta|| / ||theta|| for the step (how far one Adam step moves the weights)

    python scripts/diagnose_training.py                     # conformer, the test's 2 epochs
    python scripts/diagnose_training.py --encoder gnn_conformer
    python scripts/diagnose_training.py --epochs 8          # longer view

Reading it: if variant A's probe loss rises above probe_ch while logit_sd grows and B/C (warm-up
or a 10x lower LR) do not, the cause is optimiser overshoot in the first steps, not a bug in the
encoder or the loss. If D (no dropout) alone removes the rise, it is dropout noise in the metric.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.eeg_dataset import ThingsEEGDataset  # noqa: E402
from src.data.synthetic import make_synthetic_alignment_data  # noqa: E402
from src.models.aligner import build_model  # noqa: E402
from src.training.losses import info_nce_loss  # noqa: E402
from src.training.train_alignment import lr_lambda_factory, split_by_stimulus  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

VARIANTS = {
    "A_test_as_is": dict(),                                   # lr 1e-3, no warm-up (the failing test)
    "B_warmup": dict(warmup_steps=4),
    "C_lr_1e-4": dict(learning_rate=1e-4),                    # the value configs/phase1.yaml uses
    "D_no_dropout": dict(dropout=0.0),
    "E_eegnet_control": dict(encoder="eegnet"),               # passes in your run
}


@torch.no_grad()
def probe(model, eeg, dino, clip, ids, temperature):
    model.eval()
    z_e, z_i = model.encode_eeg(eeg), model.encode_image(dino, clip)
    loss = info_nce_loss(z_e, z_i, temperature, True, ids).item()
    sd = ((z_e @ z_i.t()) / temperature).std().item()
    model.train()
    return loss, sd


def run(variant, overrides, encoder, epochs, seed):
    cfg = load_config("configs/phase1.yaml")
    enc = overrides.get("encoder", encoder)
    cfg["eeg_model"]["encoder_type"] = enc
    t = cfg["training"]
    t.update(epochs=epochs, batch_size=16, learning_rate=overrides.get("learning_rate", 1e-3), patience=99)
    if "dropout" in overrides:
        cfg["eeg_model"]["dropout"] = overrides["dropout"]
        cfg["eeg_model"]["conformer"]["dropout"] = overrides["dropout"]
    set_seed(seed)

    syn = make_synthetic_alignment_data(n_train_images=24, n_test_images=8, reps_train=2, reps_test=2, seed=0)
    full = ThingsEEGDataset(syn.train_eeg, syn.train_meta)
    tr, _ = split_by_stimulus(syn.train_meta["stimulus_id"].tolist(), 0.2, 0)
    ds = Subset(full, tr.tolist())
    all_eeg = torch.stack([ds[i]["eeg"] for i in range(len(ds))])
    all_ids = [ds[i]["stimulus_id"] for i in range(len(ds))]
    all_dino, all_clip = syn.cache.get_features(all_ids)
    _, inv = np.unique(all_ids, return_inverse=True)
    probe_chance = float(np.mean([math.log(len(all_ids) - (inv == k).sum() + 1) for k in inv]))

    model = build_model(cfg, 1)
    model.logit_scale.requires_grad_(False)
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(t["learning_rate"]), weight_decay=float(t["weight_decay"]))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=16, shuffle=True, drop_last=len(ds) > 16, generator=gen)
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total, int(overrides.get("warmup_steps", 0))))
    T = float(t["temperature"])

    p0, sd0 = probe(model, all_eeg, all_dino, all_clip, all_ids, T)
    print(f"\n=== {variant}  ({enc}, lr={t['learning_rate']}, warmup={overrides.get('warmup_steps', 0)}, "
          f"{len(ds)} trials, {len(loader)} batches/epoch) ===")
    print(f"init                                            probe={p0:.3f} probe_ch={probe_chance:.3f} logit_sd={sd0:.2f}")
    epoch_means, step = [], 0
    model.train()
    for ep in range(epochs):
        losses = []
        for batch in loader:
            dino, clip = syn.cache.get_features(batch["stimulus_id"])
            out = model(batch["eeg"], dino, clip)
            loss = info_nce_loss(out["z_eeg"], out["z_img"], T, True, batch["stimulus_id"])
            before = [p.detach().clone() for p in params]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(params, float(t.get("grad_clip", 0) or 1e9)).item()
            lr = opt.param_groups[0]["lr"]
            opt.step(); sched.step()
            num = math.sqrt(sum(((p.detach() - b) ** 2).sum().item() for p, b in zip(params, before)))
            den = math.sqrt(sum((b ** 2).sum().item() for b in before))
            ids = batch["stimulus_id"]
            _, binv = np.unique(ids, return_inverse=True)
            ch = float(np.mean([math.log(len(ids) - (binv == k).sum() + 1) for k in binv]))
            pl, sd = probe(model, all_eeg, all_dino, all_clip, all_ids, T)
            losses.append(loss.item())
            step += 1
            print(f"ep{ep + 1} step{step:02d} lr={lr:.1e} batch={loss.item():.3f} chance={ch:.3f} "
                  f"probe={pl:.3f} probe_ch={probe_chance:.3f} logit_sd={sd:.2f} gnorm={gnorm:.2f} rel_upd={num / den:.4f}")
        epoch_means.append(float(np.mean(losses)))
    rise = epoch_means[-1] - epoch_means[0]
    print(f"epoch-mean train loss: {[round(x, 3) for x in epoch_means]}  (last - first = {rise:+.3f}; test allows < +0.5)")
    return {"variant": variant, "first": epoch_means[0], "last": epoch_means[-1], "probe_init": p0, "probe_final": pl,
            "probe_chance": probe_chance}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="conformer", choices=["conformer", "gnn_conformer", "eegnet"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", nargs="+", choices=list(VARIANTS))
    a = ap.parse_args()
    rows = [run(v, o, a.encoder, a.epochs, a.seed) for v, o in VARIANTS.items() if not a.only or v in a.only]
    print("\nSUMMARY (lower is better; chance = uninformative model)")
    print(f"{'variant':18s} {'epoch1':>7s} {'last':>7s} {'probe0':>7s} {'probeN':>7s} {'chance':>7s}")
    for r in rows:
        print(f"{r['variant']:18s} {r['first']:7.3f} {r['last']:7.3f} {r['probe_init']:7.3f} {r['probe_final']:7.3f} {r['probe_chance']:7.3f}")


if __name__ == "__main__":
    main()
