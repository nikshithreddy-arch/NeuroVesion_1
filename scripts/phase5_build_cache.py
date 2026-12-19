#!/usr/bin/env python3
"""
Phase 5A: build the two ViT-H/14 visual-target caches, once (docs/PHASE5_PLAN.md, section 4).

    python scripts/phase5_build_cache.py --b32q-dir <b32q cache> --stimuli-dir <.../stimuli> \\
        --out-root /kaggle/working/phase5_cache --commit-sha <full SHA of the checked-out code> \\
        [--preinstalled-json versions_before_pip.json]

Normally run by kaggle/neurovision_phase5_cache.ipynb. Backbone: OpenCLIP ViT-H-14, laion2b_s32b_b79k, fp32. One
forward pass per batch gives both targets, through the top-level CLIP.forward_intermediates of open_clip 4.3.0:
    V1  h14final     out["image_features"]                          1024-D, not L2-normalized (as CLIPExtractor / b32q)
    V2  h14b11mean   mean of the 256 patch tokens after block 11    1280-D (0-based block index 10), not normalized

Order of checks (nothing is downloaded before the first four pass):
  1. code: HEAD is --commit-sha, clean tree; torch, open_clip_torch and the Phase 4 packages are at their pins;
  2. inspect.signature of CLIP.forward_intermediates has every argument this script passes;
  3. the b32q cache matches the Phase 3 SHA-256s;
  4. every b32q stimulus id resolves to exactly one image file; SHA-256 of every image -> image_sha256.csv;
  5. b32q provenance: CLIP ViT-B/32 re-extracted for 64 training images must reproduce b32q's rows (cosine >= 0.9999
     for every image). This ties the attached images, their order and the preprocessing to b32q. The model is then freed;
  6. ViT-H/14 weights: download, SHA-256, architecture (plain GELU, no QuickGELU), indexing guard on 32 images;
  7. extraction, finite-value check, diagnostics (logged only), write, read back.

Output, per cache: <out-root>/<h14final|h14b11mean>/{image_features.npz, image_metadata.csv, image_sha256.csv,
cache_info.json}; plus <out-root>/phase5_cache_hashes.json and the rows for section 4.6 on stdout. Existing cache
folders are never overwritten. Uses only images, weights and the b32q cache: no EEG, no retrieval results.
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import io
import json
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import run_phase4 as rp  # noqa: E402

REQUIREMENTS = ROOT / "kaggle/requirements_phase5.txt"
MODEL_NAME = "ViT-H-14"
PRETRAINED = "laion2b_s32b_b79k"
LAYER = 10                       # 0-based index of block 11 of 32. Fixed a priori (section 4.3); never swept.
GUARD_BATCH = 32
BATCH_SIZE = 32
TOL_FINAL = 1e-5                 # image_features vs encode_image
TOL_LAST_BLOCK = 1e-4            # last block's class token through ln_post and proj vs encode_image
N_TRAIN_IMAGES, N_TEST_IMAGES = 16540, 200
N_DIAGNOSTIC = 1000
# How b32q's "clip" array was built (its cache_info.json; src/vision/clip_features.py; fp32 and preprocess_val are the
# create_model_and_transforms defaults). QuickGELU must be forced: open_clip's plain ViT-B-32 uses GELU, also in 4.3.0.
B32Q_CLIP: Dict[str, Any] = {"clip_model": "ViT-B-32", "clip_pretrained": "openai", "clip_force_quick_gelu": True,
                             "clip_dim": 512}
# QuickGELU is for the b32q identity check only. ViT-H-14 (LAION-2B) was trained with plain GELU and stays that way.
H14_FORCE_QUICK_GELU = False
QUICK_GELU: Dict[str, bool] = {"ViT-B-32 (openai, b32q identity check only)": B32Q_CLIP["clip_force_quick_gelu"],
                               "ViT-H-14 (laion2b_s32b_b79k, V1 and V2)": H14_FORCE_QUICK_GELU}
N_PROVENANCE = 64                # fixed training images, evenly spaced over the sorted training ids
MIN_PROVENANCE_COSINE = 0.9999   # for every image, not on average
CACHE_FILES = ("image_features.npz", "image_metadata.csv", "image_sha256.csv", "cache_info.json")
CACHES: Dict[str, Dict[str, Any]] = {
    "h14final": {"config_id": "V1", "clip_dim": 1024, "block_index": None, "block_number": None,
                 "pooling": "class token after ln_post and proj (out['image_features'])"},
    "h14b11mean": {"config_id": "V2", "clip_dim": 1280, "block_index": LAYER, "block_number": LAYER + 1,
                   "pooling": "mean of the patch tokens (class token excluded), before ln_post"},
}
SCHEMA = "neurovision-phase5-cache/1"

# Every keyword passed to model.forward_intermediates besides image and image_indices (section 4.1).
FORWARD_KWARGS: Dict[str, Any] = {
    "intermediates_only": False,          # True would return before image_features is computed
    "image_output_fmt": "NLC",
    "image_output_extra_tokens": True,    # adds out["image_intermediates_prefix"]
    "normalize": False,                   # the default True would L2-normalize image_features
    "normalize_intermediates": False,
}


class CacheBuildError(RuntimeError):
    """A cache-build check failed. Nothing usable was written."""


@dataclass(frozen=True)
class ArchSpec:
    """What the model must be. The default is ViT-H/14; tests pass smaller ones."""
    blocks: int = 32
    width: int = 1280
    patch: int = 14
    image: int = 224
    embed: int = 1024

    @property
    def tokens(self) -> int:
        return (self.image // self.patch) ** 2


H14 = ArchSpec()


# --------------------------------------------------------------------------------------------------------------
# Pins and versions
# --------------------------------------------------------------------------------------------------------------
def read_cache_pins(path: Path = REQUIREMENTS) -> Dict[str, str]:
    """{'open_clip_torch': '4.3.0'} from the '#cache NAME==VERSION' lines."""
    pins = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("#cache "):
            name, version = line.strip()[len("#cache "):].split("  ")[0].split("==", 1)
            pins[name.strip()] = version.strip()
    if "open_clip_torch" not in pins:
        raise CacheBuildError(f"{path}: missing '#cache open_clip_torch==...'")
    return pins


def cache_constraints_text(torchvision_version: Optional[str], path: Path = REQUIREMENTS) -> str:
    """pip constraints for the open_clip install: torch and the other asserted packages at their pins, and
    torchvision at the version preinstalled on the image."""
    if not torchvision_version:
        raise CacheBuildError("torchvision is not installed on this image, so it cannot be pinned.")
    return rp.constraints_text(rp.read_pins(path)) + f"torchvision=={torchvision_version}\n"


VERSION_PACKAGES = ("torch", "torchvision", "timm", "open_clip_torch", "huggingface-hub", "safetensors", "pillow",
                    *rp.PACKAGE_PINS)


def observed_versions() -> Dict[str, Optional[str]]:
    import torch

    v = {p: rp.package_version(p) for p in VERSION_PACKAGES}
    v["torch"] = torch.__version__                       # carries the +cu130 build tag
    v["python"] = sys.version.split()[0]
    return v


def version_problems(observed: Dict[str, Optional[str]], preinstalled: Optional[Dict[str, Optional[str]]] = None,
                     path: Path = REQUIREMENTS) -> List[str]:
    """torch and open_clip_torch at their pins; every other package Phase 4 asserts at its pin if it is installed (the
    cache build does not need torch_geometric); none of them, nor torchvision, changed by the pip install. Only timm
    may move, and only here: its versions are logged."""
    pins = rp.read_pins(path)["assert"]
    want = {"torch": pins["torch"], **read_cache_pins(path)}
    bad = [f"{k} {observed.get(k)} (need {w})" for k, w in want.items() if observed.get(k) != w]
    bad += [f"{k} {observed[k]} (need {pins[k]})" for k in rp.PACKAGE_PINS if observed.get(k) not in (None, pins[k])]
    for k in ("torch", "torchvision", *rp.PACKAGE_PINS):
        if preinstalled and preinstalled.get(k) != observed.get(k):
            bad.append(f"{k} changed from {preinstalled.get(k)} to {observed.get(k)} during the install")
    return bad


# --------------------------------------------------------------------------------------------------------------
# Model API: signature, architecture, the one forward call, the indexing guard
# --------------------------------------------------------------------------------------------------------------
def check_signature(fn: Callable[..., Any]) -> List[str]:
    """forward_intermediates must name every argument this script passes (a **kwargs catch-all does not count).
    Works on the class attribute, so it runs before any weights are downloaded."""
    params = inspect.signature(fn).parameters
    keyword = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    need = ["image", "image_indices", *FORWARD_KWARGS]
    missing = [n for n in need if n not in params or params[n].kind not in keyword]
    if missing:
        raise CacheBuildError(f"forward_intermediates has no argument(s) {missing}; its signature is "
                              f"{inspect.signature(fn)}. This script is written for open_clip 4.3.0.")
    return need


def activation_counts(model: Any) -> Dict[str, int]:
    """QuickGELU modules anywhere in the model (by class name), and nn.GELU modules in the visual tower."""
    from torch import nn

    return {"quick_gelu_modules": sum(type(m).__name__ == "QuickGELU" for m in model.modules()),
            "visual_gelu_modules": sum(isinstance(m, nn.GELU) for m in model.visual.modules())}


def gelu_problems(model: Any) -> List[str]:
    """ViT-H-14 must be plain GELU. Requiring nn.GELU in model.visual keeps the QuickGELU check from passing silently
    (for example if open_clip renamed the class)."""
    n = activation_counts(model)
    bad = []
    if n["quick_gelu_modules"]:
        bad.append(f"the model has {n['quick_gelu_modules']} QuickGELU modules (need none: plain GELU)")
    if not n["visual_gelu_modules"]:
        bad.append("model.visual has no nn.GELU module")
    return bad


def check_architecture(model: Any, spec: ArchSpec = H14) -> None:
    v = model.visual
    got = {"blocks": len(v.transformer.resblocks), "width": int(v.class_embedding.shape[0]),
           "patch": tuple(v.patch_size), "image": tuple(v.image_size),
           "proj": None if v.proj is None else tuple(v.proj.shape)}
    want = {"blocks": spec.blocks, "width": spec.width, "patch": (spec.patch,) * 2, "image": (spec.image,) * 2,
            "proj": (spec.width, spec.embed)}
    bad = [f"{k} {got[k]} (need {want[k]})" for k in want if got[k] != want[k]]
    if v.attn_pool is not None:
        bad.append("visual.attn_pool is set (need None)")
    bad += gelu_problems(model)
    if model.training:
        bad.append("the model is in training mode")
    dtypes = {str(p.dtype) for p in v.parameters()}
    if dtypes != {"torch.float32"}:
        bad.append(f"parameter dtypes {sorted(dtypes)} (need fp32)")
    if bad:
        raise CacheBuildError("model is not the expected architecture: " + "; ".join(bad))


def forward_targets(model: Any, batch: Any, layer: int = LAYER, spec: ArchSpec = H14) -> Tuple[Any, Any, Any]:
    """(tokens [B, 256, 1280], prefix [B, 1, 1280], final [B, 1024]) of one forward pass, shapes checked."""
    out = model.forward_intermediates(image=batch, image_indices=[layer], **FORWARD_KWARGS)
    for key in ("image_intermediates", "image_intermediates_prefix"):
        if key not in out or len(out[key]) != 1:
            raise CacheBuildError(f"forward_intermediates returned {sorted(out)}: need exactly one entry in {key!r}")
    tokens, prefix, final = out["image_intermediates"][0], out["image_intermediates_prefix"][0], out["image_features"]
    b = batch.shape[0]
    for name, t, want in (("tokens", tokens, (b, spec.tokens, spec.width)), ("prefix", prefix, (b, 1, spec.width)),
                          ("final", final, (b, spec.embed))):
        if tuple(t.shape) != want:
            raise CacheBuildError(f"{name} shape {tuple(t.shape)} (need {want})")
    return tokens, prefix, final


def extract_targets(model: Any, batch: Any, spec: ArchSpec = H14) -> Tuple[Any, Any]:
    """(V1 [B, 1024], V2 [B, 1280]) from one forward pass. Neither is L2-normalized."""
    tokens, _, final = forward_targets(model, batch, LAYER, spec)
    return final, tokens.mean(dim=1)


def indexing_guard(model: Any, batch: Any, spec: ArchSpec = H14) -> Dict[str, Any]:
    """Section 4.3: shapes; image_features == encode_image; last block + ln_post + proj == encode_image."""
    import torch

    visual = model.visual
    if visual.attn_pool is not None or visual.proj is None:
        raise CacheBuildError("indexing guard: need visual.attn_pool is None and visual.proj is not None")
    with torch.no_grad():
        reference = model.encode_image(batch, normalize=False)
        tokens, prefix, final = forward_targets(model, batch, LAYER, spec)
        shapes = {"tokens": list(tokens.shape), "prefix": list(prefix.shape), "final": list(final.shape)}
        d_final = float((final - reference).abs().max())
        _, last_prefix, _ = forward_targets(model, batch, spec.blocks - 1, spec)
        rebuilt = visual.ln_post(last_prefix[:, 0, :]) @ visual.proj
        d_last = float((rebuilt - reference).abs().max())
    res = {"batch": int(batch.shape[0]), "shapes": shapes,
           "max_abs_diff_final_vs_encode_image": d_final, "tolerance_final": TOL_FINAL,
           "last_block_index": spec.blocks - 1,
           "max_abs_diff_last_block_vs_encode_image": d_last, "tolerance_last_block": TOL_LAST_BLOCK,
           "reference_max_abs": float(reference.abs().max()),
           "pass": d_final <= TOL_FINAL and d_last <= TOL_LAST_BLOCK}     # NaN compares False
    if not res["pass"]:
        raise CacheBuildError(f"indexing guard failed: {json.dumps(res)}")
    return res


# --------------------------------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------------------------------
def read_stimulus_ids(metadata_csv: Path) -> List[str]:
    with open(metadata_csv, newline="", encoding="utf-8") as f:
        return [r["stimulus_id"] for r in csv.DictReader(f)]


def metadata_order_problems(metadata_csv: Path) -> List[str]:
    """Row i of image_metadata.csv must describe row i of the feature arrays (vector_id = 0, 1, 2, ...)."""
    with open(metadata_csv, newline="", encoding="utf-8") as f:
        vector_ids = [r.get("vector_id") for r in csv.DictReader(f)]
    wrong = [i for i, v in enumerate(vector_ids) if not (v or "").isdigit() or int(v) != i]
    return [f"vector_id is not the row number in {len(wrong)} rows (first: row {wrong[0]})"] if wrong else []


def id_problems(ids: Sequence[str], n_train: int = N_TRAIN_IMAGES, n_test: int = N_TEST_IMAGES) -> List[str]:
    tests = sum("test" in i for i in ids)
    bad = [] if len(set(ids)) == len(ids) else ["duplicate stimulus ids"]
    if (len(ids) - tests, tests) != (n_train, n_test):
        bad.append(f"{len(ids) - tests} training + {tests} test ids (need {n_train} + {n_test})")
    return bad


def resolve_images(ids: Sequence[str], resolver: Any) -> List[Path]:
    """One existing image file per stimulus id, all different, or stop."""
    paths, missing = [], []
    for sid in ids:
        path, ok = resolver.get_image_path(sid)
        paths.append(path)
        if not ok:
            missing.append(sid)
    if missing:
        raise CacheBuildError(f"{len(missing)} of {len(ids)} stimulus ids have no image file "
                              f"(first: {missing[:3]}). Attach the neurovision-stimuli dataset.")
    if len({str(p) for p in paths}) != len(paths):
        raise CacheBuildError("two stimulus ids resolve to the same image file")
    return paths


def write_image_hashes(ids: Sequence[str], paths: Sequence[Path], stimuli_dir: Path, out_csv: Path) -> None:
    root = Path(stimuli_dir).resolve()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["stimulus_id", "file", "size_bytes", "sha256"])
        for sid, p in zip(ids, paths):
            w.writerow([sid, Path(p).resolve().relative_to(root).as_posix(), Path(p).stat().st_size, rp.sha256_file(p)])


def load_batch(paths: Sequence[Path], preprocess: Callable[[Any], Any], device: str) -> Any:
    """preprocess_val on img.convert('RGB'), the path of src/vision/clip_features.py."""
    import torch
    from PIL import Image

    return torch.stack([preprocess(Image.open(io.BytesIO(Path(p).read_bytes())).convert("RGB")) for p in paths]).to(device)


def provenance_ids(ids: Sequence[str], n: int) -> List[str]:
    """n fixed training ids, evenly spaced over the sorted training ids (so a shift anywhere in the order shows)."""
    train = sorted(s for s in ids if "test" not in s)
    if len(train) < n:
        raise CacheBuildError(f"b32q provenance: only {len(train)} training ids (need {n})")
    return [train[i * len(train) // n] for i in range(n)]


def weights_record(open_clip: Any, model_name: str, pretrained: str) -> Dict[str, Any]:
    """Download (or find) the weights file and record what it is."""
    cfg = open_clip.get_pretrained_cfg(model_name, pretrained)
    path = Path(open_clip.download_pretrained(cfg))
    revision = re.search(r"/snapshots/([^/]+)/", path.as_posix())
    return {"file": path.name, "size_bytes": path.stat().st_size, "sha256": rp.sha256_file(path),
            "hf_hub": cfg.get("hf_hub"), "hf_revision": revision and revision.group(1)}


def b32q_provenance(open_clip: Any, ids: Sequence[str], paths: Sequence[Path], b32q_dir: Path,
                    device: str) -> Dict[str, Any]:
    """Section 4.1: re-extract CLIP ViT-B/32 exactly as b32q was built, for N_PROVENANCE training images, and require
    every cosine with the b32q row of the same stimulus_id to be >= MIN_PROVENANCE_COSINE. Frees the model on return."""
    import torch

    b32q_dir = Path(b32q_dir)
    info = rp.read_json(b32q_dir / "cache_info.json")
    bad = [f"b32q cache_info.json {k}={info.get(k)!r} (need {w!r})" for k, w in B32Q_CLIP.items() if info.get(k) != w]
    bad += metadata_order_problems(b32q_dir / "image_metadata.csv")
    if list(ids) != read_stimulus_ids(b32q_dir / "image_metadata.csv"):
        bad.append("the stimulus ids are not in image_metadata.csv row order")
    with np.load(b32q_dir / "image_features.npz") as z:
        stored = z["clip"]
    if stored.shape != (len(ids), B32Q_CLIP["clip_dim"]) or stored.dtype != np.float32:
        bad.append(f"b32q clip is {stored.shape} {stored.dtype} (need {(len(ids), B32Q_CLIP['clip_dim'])} float32)")
    if bad:
        raise CacheBuildError("b32q provenance: " + "; ".join(bad))

    subset, row = provenance_ids(ids, N_PROVENANCE), {sid: i for i, sid in enumerate(ids)}
    rows = [row[s] for s in subset]
    weights = weights_record(open_clip, B32Q_CLIP["clip_model"], B32Q_CLIP["clip_pretrained"])
    model, _, preprocess = open_clip.create_model_and_transforms(
        B32Q_CLIP["clip_model"], pretrained=B32Q_CLIP["clip_pretrained"], precision="fp32", device=device,
        force_quick_gelu=B32Q_CLIP["clip_force_quick_gelu"])
    try:
        model.eval()
        if not any(type(m).__name__ == "QuickGELU" for m in model.modules()):
            raise CacheBuildError("b32q provenance: force_quick_gelu=True did not give a QuickGELU model")
        if {str(p.dtype) for p in model.parameters()} != {"torch.float32"}:
            raise CacheBuildError("b32q provenance: the ViT-B/32 model is not fp32")
        with torch.no_grad():
            new = model.encode_image(load_batch([paths[i] for i in rows], preprocess, device), normalize=False)
        new = new.cpu().numpy().astype(np.float64)
    finally:
        del model                                         # freed before ViT-H/14 is loaded
        gc.collect()
        torch.cuda.empty_cache()
    old = stored[rows].astype(np.float64)
    cosine = (new * old).sum(axis=1) / (np.linalg.norm(new, axis=1) * np.linalg.norm(old, axis=1))
    low = [(s, float(c)) for s, c in zip(subset, cosine) if not c >= MIN_PROVENANCE_COSINE]          # NaN counts as low
    res = {"n": len(subset), "subset": "training stimulus ids, sorted, evenly spaced", "stimulus_ids": subset,
           "cosine_min": float(cosine.min()), "cosine_median": float(np.median(cosine)),
           "cosine_max": float(cosine.max()), "threshold": MIN_PROVENANCE_COSINE,
           "max_abs_diff": float(np.abs(new - old).max()), "n_below_threshold": len(low),
           "model": {**B32Q_CLIP, "precision": "fp32", "preprocess": str(preprocess), "weights": weights},
           "pass": not low}
    print(f"b32q provenance: {len(subset)} training images, cosine min {res['cosine_min']:.8f}, median "
          f"{res['cosine_median']:.8f}, max {res['cosine_max']:.8f} (need every one >= {MIN_PROVENANCE_COSINE}), "
          f"max |difference| {res['max_abs_diff']:.2e}", flush=True)
    if low:
        raise CacheBuildError(f"b32q provenance failed: {len(low)} of {len(subset)} images are below cosine "
                              f"{MIN_PROVENANCE_COSINE} (first: {low[:3]}). The images, their order or the preprocessing "
                              "differ from b32q.")
    return res


def extract_all(model: Any, paths: Sequence[Path], preprocess: Callable[[Any], Any], device: str,
                batch_size: int = BATCH_SIZE, spec: ArchSpec = H14) -> Tuple[np.ndarray, np.ndarray]:
    import torch

    v1 = np.empty((len(paths), spec.embed), dtype=np.float32)
    v2 = np.empty((len(paths), spec.width), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            a, b = extract_targets(model, load_batch(paths[i:i + batch_size], preprocess, device), spec)
            v1[i:i + len(a)], v2[i:i + len(b)] = a.cpu().numpy(), b.cpu().numpy()
            if (i // batch_size) % 50 == 0:
                print(f"   {i + len(a)}/{len(paths)} images, {time.time() - t0:.0f} s", flush=True)
    return v1, v2


# --------------------------------------------------------------------------------------------------------------
# Diagnostics (logged only; nothing is tuned on them)
# --------------------------------------------------------------------------------------------------------------
def diagnostics(features: np.ndarray, ids: Sequence[str], n: int = N_DIAGNOSTIC) -> Dict[str, Any]:
    """Section 4.4, on the first n training ids in sorted order. A non-finite value anywhere stops the build."""
    if not np.isfinite(features).all():
        raise CacheBuildError("non-finite feature values")
    row = {sid: i for i, sid in enumerate(ids)}
    subset = sorted(s for s in ids if "test" not in s)[:n]
    x = features[[row[s] for s in subset]].astype(np.float64)
    norms = np.linalg.norm(x, axis=1)
    m, total = len(x), (x / norms[:, None]).sum(axis=0)
    return {"subset": f"first {m} training stimulus ids in sorted order", "n": m, "all_finite": True,
            "l2_norm_mean": float(norms.mean()), "l2_norm_min": float(norms.min()), "l2_norm_max": float(norms.max()),
            "max_abs_value": float(np.abs(x).max()),
            "mean_pairwise_cosine": float((total @ total - m) / (m * (m - 1))) if m > 1 else None}


# --------------------------------------------------------------------------------------------------------------
# Cache folders
# --------------------------------------------------------------------------------------------------------------
def write_cache_dir(out_dir: Path, features: np.ndarray, b32q_dir: Path, image_hash_csv: Path,
                    info: Dict[str, Any]) -> None:
    """The existing cache format. image_metadata.csv is copied byte for byte; cache_info.json is written last."""
    out_dir, b32q_dir = Path(out_dir), Path(b32q_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise CacheBuildError(f"{out_dir} is not empty: a cache is built once and never overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(b32q_dir / "image_features.npz") as z:
        dinov2 = z["dinov2"]
    if len(dinov2) != len(features):
        raise CacheBuildError(f"{len(features)} feature rows, {len(dinov2)} b32q rows")
    np.savez_compressed(out_dir / "image_features.npz", dinov2=dinov2, clip=np.asarray(features, dtype=np.float32))
    shutil.copyfile(b32q_dir / "image_metadata.csv", out_dir / "image_metadata.csv")
    shutil.copyfile(image_hash_csv, out_dir / "image_sha256.csv")
    rp.write_json(out_dir / "cache_info.json", {
        **info, "clip_dim": int(features.shape[1]), "dinov2_dim": int(dinov2.shape[1]), "n_images": int(len(features)),
        "sha256": {fn: rp.sha256_file(out_dir / fn) for fn in CACHE_FILES if fn != "cache_info.json"}})


def cache_dir_problems(cache_dir: Path, name: str, b32q_dir: Path) -> List[str]:
    """Read a finished cache back with the training loader: shapes, N, order and the copied parts equal b32q."""
    from src.vision.cache_embeddings import ImageFeatureCache

    cache_dir, b32q_dir = Path(cache_dir), Path(b32q_dir)
    missing = [fn for fn in CACHE_FILES if not (cache_dir / fn).is_file()]
    if missing:
        return [f"{name}: missing {missing}"]
    bad = []
    new = ImageFeatureCache(cache_dir / "image_features.npz", cache_dir / "image_metadata.csv")
    ref = ImageFeatureCache(b32q_dir / "image_features.npz", b32q_dir / "image_metadata.csv")
    want = (len(ref), CACHES[name]["clip_dim"])
    if new.clip_feats.shape != want or new.clip_feats.dtype != np.float32:
        bad.append(f"{name}: clip {new.clip_feats.shape} {new.clip_feats.dtype} (need {want} float32)")
    if not np.isfinite(new.clip_feats).all():
        bad.append(f"{name}: non-finite clip values")
    if not np.array_equal(new.dinov2_feats, ref.dinov2_feats):
        bad.append(f"{name}: dinov2 differs from b32q")
    if (cache_dir / "image_metadata.csv").read_bytes() != (b32q_dir / "image_metadata.csv").read_bytes():
        bad.append(f"{name}: image_metadata.csv is not byte-identical to b32q")
    info = rp.read_json(cache_dir / "cache_info.json")
    if info.get("cache") != name or info.get("clip_dim") != want[1] or info.get("n_images") != want[0]:
        bad.append(f"{name}: cache_info.json describes {info.get('cache')} / {info.get('clip_dim')} / "
                   f"{info.get('n_images')}")
    if (info.get("indexing_guard") or {}).get("pass") is not True:
        bad.append(f"{name}: cache_info.json has no passed indexing guard")
    if info.get("quick_gelu") != QUICK_GELU:
        bad.append(f"{name}: cache_info.json quick_gelu is {info.get('quick_gelu')} (need {QUICK_GELU})")
    prov = info.get("b32q_provenance") or {}
    if prov.get("pass") is not True or prov.get("n") != N_PROVENANCE \
            or not (prov.get("cosine_min") or 0) >= MIN_PROVENANCE_COSINE:
        bad.append(f"{name}: cache_info.json has no passed b32q provenance check on {N_PROVENANCE} images")
    return bad


def hash_table(out_root: Path) -> Tuple[Dict[str, Dict[str, str]], str]:
    """The SHA-256s of both caches and the markdown rows for section 4.6."""
    h = {name: {fn: rp.sha256_file(Path(out_root) / name / fn) for fn in CACHE_FILES} for name in CACHES}
    rows = [f"| `{name}` ({CACHES[name]['config_id']}) | `{fn}` | `{h[name][fn]}`"
            + (" (= b32q) |" if fn == "image_metadata.csv" else " |")
            for name in CACHES for fn in ("image_features.npz", "image_metadata.csv", "cache_info.json")]
    images = {h[name]["image_sha256.csv"] for name in CACHES}
    if len(images) != 1:
        raise CacheBuildError("image_sha256.csv differs between the two caches")
    rows.append(f"| both | `image_sha256.csv` | `{images.pop()}` |")
    return h, "\n".join(rows)


# --------------------------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------------------------
def code_problems(git: Dict[str, Any], commit_sha: str) -> List[str]:
    bad = []
    if not re.fullmatch(r"[0-9a-f]{40}", commit_sha or ""):
        bad.append(f"--commit-sha {commit_sha!r} is not a full 40-character commit SHA")
    if git["commit"] != commit_sha:
        bad.append(f"HEAD is {git['commit']}, not {commit_sha}")
    if git["dirty"] is not False:
        bad.append("the git tree is not clean")
    return bad


def _stop_if(problems: List[str], what: str) -> None:
    if problems:
        raise CacheBuildError(f"{what}: " + "; ".join(problems))


def build(a: argparse.Namespace) -> Dict[str, Dict[str, str]]:
    from src.data.event_parser import StimuliResolver

    t0, b32q, stim, out_root = time.time(), Path(a.b32q_dir), Path(a.stimuli_dir), Path(a.out_root)
    git = rp.git_state()
    _stop_if(code_problems(git, a.commit_sha), "code")
    for name in CACHES:
        if (out_root / name).exists() and any((out_root / name).iterdir()):
            raise CacheBuildError(f"{out_root / name} is not empty: a cache is built once and never overwritten")

    import open_clip
    import torch

    preinstalled = rp.read_json(a.preinstalled_json) if a.preinstalled_json else None
    versions = observed_versions()
    _stop_if(version_problems(versions, preinstalled), "versions")
    checked = check_signature(open_clip.CLIP.forward_intermediates)
    print(f"code commit {git['commit']}, git_dirty {git['dirty']}")
    print(f"open_clip {versions['open_clip_torch']} with torch {versions['torch']}: forward_intermediates accepts {checked}")
    print(f"timm {versions.get('timm')} (before the open_clip install: {(preinstalled or {}).get('timm')})")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise CacheBuildError("no CUDA device")

    b32q_sha, bad = rp.check_visual_cache(b32q)
    _stop_if(bad, "b32q cache")
    ids = read_stimulus_ids(b32q / "image_metadata.csv")
    _stop_if(id_problems(ids), "b32q image_metadata.csv")
    resolver = StimuliResolver(stim / "stimuli.tsv", stim, None, training_images_dir=stim / "training_images_full",
                               test_images_dir=stim / "test_images")
    paths = resolve_images(ids, resolver)
    out_root.mkdir(parents=True, exist_ok=True)
    image_csv = out_root / "image_sha256.csv"
    write_image_hashes(ids, paths, stim, image_csv)
    print(f"{len(ids)} stimulus ids resolved and hashed ({time.time() - t0:.0f} s)", flush=True)

    provenance = b32q_provenance(open_clip, ids, paths, b32q, a.device)

    weights_info = weights_record(open_clip, MODEL_NAME, PRETRAINED)
    print("weights:", json.dumps(weights_info), flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED, precision="fp32",
                                                                 device=a.device, force_quick_gelu=H14_FORCE_QUICK_GELU)
    model.eval()
    check_signature(model.forward_intermediates)
    check_architecture(model)
    activations = activation_counts(model)
    print(f"ViT-H-14 force_quick_gelu={H14_FORCE_QUICK_GELU}: {json.dumps(activations)}", flush=True)
    guard = indexing_guard(model, load_batch(paths[:GUARD_BATCH], preprocess, a.device))
    print("indexing guard:", json.dumps(guard), flush=True)

    v1, v2 = extract_all(model, paths, preprocess, a.device)
    common = {
        "schema": SCHEMA, "dinov2_model": "dinov2_vits14 (array copied from b32q; unused under vision.features: clip)",
        "clip_model": MODEL_NAME, "clip_pretrained": PRETRAINED, "clip_force_quick_gelu": H14_FORCE_QUICK_GELU,
        "quick_gelu": QUICK_GELU, "activation_modules": activations,
        "normalization": "none (no L2 normalization, as src/vision/clip_features.py and b32q)",
        "architecture": {**asdict(H14), "tokens": H14.tokens},
        "forward_call": {"method": "model.forward_intermediates", "image_indices": [LAYER], **FORWARD_KWARGS},
        "precision": "fp32", "batch_size": BATCH_SIZE, "preprocess": str(preprocess),
        "weights": weights_info, "versions": versions, "versions_before_pip": preinstalled,
        "timm_version": versions.get("timm"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "code_commit": git["commit"], "git_dirty": git["dirty"], "b32q_sha256": b32q_sha,
        "b32q_provenance": provenance, "indexing_guard": guard, "utc": rp.utc_now(),
    }
    # Both arrays are checked before either folder is written.
    stats = {"h14final": diagnostics(v1, ids), "h14b11mean": diagnostics(v2, ids)}
    for name, feats in (("h14final", v1), ("h14b11mean", v2)):
        write_cache_dir(out_root / name, feats, b32q, image_csv,
                        {**common, "cache": name, **CACHES[name], "diagnostics": stats[name]})
        _stop_if(cache_dir_problems(out_root / name, name, b32q), "read-back")
        print(f"{name}: {feats.shape}, diagnostics (logged only) {json.dumps(stats[name])}")
    image_csv.unlink()                                   # each cache folder has its copy
    hashes, rows = hash_table(out_root)
    rp.write_json(out_root / "phase5_cache_hashes.json", {"code_commit": a.commit_sha, "sha256": hashes})
    print(f"\nboth caches built in {(time.time() - t0) / 60:.1f} min. Rows for docs/PHASE5_PLAN.md, section 4.6 "
          f"(also copy the values into PHASE5_CACHE_SHA256 in scripts/run_phase5.py):\n\n{rows}")
    return hashes


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b32q-dir", required=True, help="the Phase 3 cache (image order, metadata, DINOv2 array)")
    ap.add_argument("--stimuli-dir", required=True, help="folder with stimuli.tsv, training_images_full/, test_images/")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--commit-sha", required=True, help="full SHA of the checked-out code (section 12, step 2)")
    ap.add_argument("--preinstalled-json", help="package versions recorded before pip install (checked and logged)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    try:
        build(a)
    except CacheBuildError as e:
        print(f"CACHE BUILD STOPPED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
