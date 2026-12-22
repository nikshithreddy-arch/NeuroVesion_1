#!/usr/bin/env python3
"""
Phase 5B: build the three 1280-D ViT-H/14 control caches, once (docs/PHASE5B_PLAN.md, section 4).
Derived from the frozen Phase 5A builder, scripts/phase5_build_cache.py, with the smallest possible diff.

    python scripts/phase5b_build_cache.py --b32q-dir <b32q cache> --h14final-dir <5A V1 cache> \\
        --h14b11mean-dir <5A V2 cache> --stimuli-dir <.../stimuli> --out-root /kaggle/working/phase5b_cache \\
        --commit-sha <full SHA of the checked-out code> [--preinstalled-json versions_before_pip.json]

Normally run by kaggle/neurovision_phase5b_cache.ipynb. Backbone: OpenCLIP ViT-H-14, laion2b_s32b_b79k, fp32 (the 5A
weights, asserted). One forward pass per batch, image_indices=[10, 31] (0-based; blocks 11 and 32 of 32), gives:
    V3  h14b11cls    class token after block 11, before ln_post                     1280-D, not normalized
    V4  h14b32mean   mean of the 256 patch tokens after block 32, before ln_post    1280-D, not normalized
    V5  h14b32cls    class token after block 32, before ln_post                     1280-D, not normalized
and, for the gates only (never stored): B11-patch (= 5A V2) for G1, and ln_post + proj of B32-CLS (= 5A V1) for G2.

Order of checks (nothing is downloaded before the first five pass):
  1. code: HEAD is --commit-sha, clean tree; torch, open_clip_torch and the Phase 4 packages are at their pins;
  2. inspect.signature of CLIP.forward_intermediates has every argument this script passes;
  3. the b32q cache matches the Phase 3 SHA-256s; the 5A h14final and h14b11mean caches match 5A section 4.6;
  4. every b32q stimulus id resolves to exactly one image file; SHA-256 of every image -> image_sha256.csv, which must
     be byte-identical to 5A's (G3);
  5. b32q provenance: CLIP ViT-B/32 re-extracted for 64 training images must reproduce b32q's rows (cosine >= 0.9999
     for every image). This ties the attached images, their order and the preprocessing to b32q. The model is then freed;
  6. ViT-H/14 weights: download, SHA-256 = the 5A file, architecture (plain GELU, no QuickGELU), class-token pooling
     re-checked on the installed open_clip (pool_type 'tok', no attn_pool, final_ln_after_pool False), the 5A indexing
     guard and the two-index guard (G3) on 32 images;
  7. extraction; gates G1 (B11-patch vs 5A h14b11mean) and G2 (ln_post + proj of B32-CLS vs 5A h14final) on all
     images: every row cosine >= 0.9999 and max |difference| <= max(1e-4, 1e-5 * max |reference|);
  8. finite-value check, diagnostics and activation statistics (logged only), write, read back, G4 hash manifest.

Output, per cache: <out-root>/<h14b11cls|h14b32mean|h14b32cls>/{image_features.npz, image_metadata.csv,
image_sha256.csv, cache_info.json}; plus <out-root>/phase5b_cache_hashes.json, <out-root>/phase5b_gates.json and the rows
for section 4.6 on stdout. On a gate failure only <out-root>/phase5b_gates_FAILED.json is written and the exit code is
1. Existing cache folders are never overwritten. Uses only images, weights and the existing caches: no EEG, no
retrieval results.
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

import phase5_build_cache as pb5a  # noqa: E402  (frozen 5A builder: the single-index forward call of gate G3)
import run_phase4 as rp  # noqa: E402
import run_phase5 as r5  # noqa: E402  (frozen 5A section 4.6 hashes of the G1/G2 reference caches)

REQUIREMENTS = ROOT / "kaggle/requirements_phase5.txt"   # reused unchanged (docs/PHASE5B_PLAN.md, D5)
MODEL_NAME = "ViT-H-14"
PRETRAINED = "laion2b_s32b_b79k"
KAGGLE_ACCOUNT_RE = r"[a-z0-9][a-z0-9_-]{2,49}"   # = run_phase5b.KAGGLE_ACCOUNT_RE (not imported: no training code here)
LAYER = 10                       # 0-based index of block 11 of 32 (label B11). As 5A; fixed a priori, never swept.
LAYER_LAST = 31                  # 0-based index of block 32 of 32 (label B32), the final block.
IMAGE_INDICES = [LAYER, LAYER_LAST]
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
                               "ViT-H-14 (laion2b_s32b_b79k, V3, V4 and V5)": H14_FORCE_QUICK_GELU}
N_PROVENANCE = 64                # fixed training images, evenly spaced over the sorted training ids
MIN_PROVENANCE_COSINE = 0.9999   # for every image, not on average
CACHE_FILES = ("image_features.npz", "image_metadata.csv", "image_sha256.csv", "cache_info.json")
CACHES: Dict[str, Dict[str, Any]] = {
    "h14b11cls": {"config_id": "V3", "label": "B11-CLS", "clip_dim": 1280, "block_index": LAYER,
                  "block_number": LAYER + 1, "pooling": "class token, before ln_post"},
    "h14b32mean": {"config_id": "V4", "label": "B32-patch", "clip_dim": 1280, "block_index": LAYER_LAST,
                   "block_number": LAYER_LAST + 1,
                   "pooling": "mean of the patch tokens (class token excluded), before ln_post"},
    "h14b32cls": {"config_id": "V5", "label": "B32-CLS", "clip_dim": 1280, "block_index": LAYER_LAST,
                  "block_number": LAYER_LAST + 1, "pooling": "class token, before ln_post"},
}
SCHEMA = "neurovision-phase5b-cache/1"
# The two frozen 5A caches the gates compare with (5A config id; hashes: run_phase5.PHASE5_CACHE_SHA256).
REFERENCE_CACHES: Dict[str, str] = {"h14b11mean": "V2", "h14final": "V1"}
# Gates G1 and G2 (docs/PHASE5B_PLAN.md, D2): PASS iff every row cosine >= GATE_MIN_COSINE and
# max |difference| <= max(GATE_ABS_TOL, GATE_REL_TOL * max |reference|). Expected: 0.0 and 1.0.
GATE_MIN_COSINE = 0.9999
GATE_ABS_TOL = 1e-4
GATE_REL_TOL = 1e-5
# G3: the files every cache folder must carry, byte for byte (5A section 4.6; b32q = Phase 3).
IMAGE_SHA256_CSV = r5.PHASE5_CACHE_SHA256["h14b11mean"]["image_sha256.csv"]
METADATA_SHA256 = rp.phase3_cache_sha256()["image_metadata.csv"]
# The 5A ViT-H/14 weights file (docs/PHASE5_PLAN.md, section 4.1). 5B must use the same file.
H14_WEIGHTS: Dict[str, Any] = {"file": "open_clip_model.safetensors", "size_bytes": 3944517836,
                               "sha256": "0084e75319a50ad85ef45377bad5bc38f2f58824459eb690048d51c9f8863be5",
                               "hf_revision": "1c2b8495b28150b8a4922ee1c8edee224c284c0c"}
# Class-token pooling of the final embedding (ViT-H-14.json leaves the CLIPVisionCfg defaults), re-checked on the
# installed open_clip before extraction.
POOLING: Dict[str, Any] = {"pool_type": "tok", "attn_pool": None, "final_ln_after_pool": False}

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


def pooling_record(model: Any, open_clip_version: Optional[str] = None) -> Dict[str, Any]:
    """Section 4.1: the final embedding is the class token (pool_type 'tok'), ln_post applied before pooling, no
    attentional pooler. Read from the model the installed open_clip built; stops the build otherwise."""
    v = model.visual
    got = {"pool_type": getattr(v, "pool_type", None), "attn_pool": None if v.attn_pool is None else type(v.attn_pool).__name__,
           "final_ln_after_pool": getattr(v, "final_ln_after_pool", None)}
    bad = [f"visual.{k} is {got[k]!r} (need {w!r})" for k, w in POOLING.items() if got[k] != w]
    if bad:
        raise CacheBuildError("the final embedding is not class-token pooling: " + "; ".join(bad))
    return {**got, "open_clip_version": open_clip_version, "pass": True}


def forward_targets_5b(model: Any, batch: Any, spec: ArchSpec = H14) -> Dict[str, Any]:
    """One forward pass, image_indices=[10, 31]: block-11 and block-32 tokens [B, 256, W] and class tokens [B, W],
    all before ln_post, and image_features [B, E]; shapes checked."""
    out = model.forward_intermediates(image=batch, image_indices=list(IMAGE_INDICES), **FORWARD_KWARGS)
    for key in ("image_intermediates", "image_intermediates_prefix"):
        if key not in out or len(out[key]) != len(IMAGE_INDICES):
            raise CacheBuildError(f"forward_intermediates returned {sorted(out)}: need {len(IMAGE_INDICES)} entries "
                                  f"in {key!r}")
    (t11, t32), (p11, p32) = out["image_intermediates"], out["image_intermediates_prefix"]
    final, b = out["image_features"], batch.shape[0]
    for name, t, want in (("tokens[10]", t11, (b, spec.tokens, spec.width)), ("tokens[31]", t32, (b, spec.tokens, spec.width)),
                          ("prefix[10]", p11, (b, 1, spec.width)), ("prefix[31]", p32, (b, 1, spec.width)),
                          ("final", final, (b, spec.embed))):
        if tuple(t.shape) != want:
            raise CacheBuildError(f"{name} shape {tuple(t.shape)} (need {want})")
    return {"t11": t11, "t32": t32, "cls11": p11[:, 0, :], "cls32": p32[:, 0, :], "final": final}


def extract_targets(model: Any, batch: Any, spec: ArchSpec = H14) -> Dict[str, Any]:
    """The three stored targets and the two gate-only arrays from one forward pass. Nothing is L2-normalized."""
    f = forward_targets_5b(model, batch, spec)
    return {"h14b11cls": f["cls11"], "h14b32mean": f["t32"].mean(dim=1), "h14b32cls": f["cls32"],
            "b11mean": f["t11"].mean(dim=1),                                         # G1 vs the frozen h14b11mean
            "v1_rebuilt": model.visual.ln_post(f["cls32"]) @ model.visual.proj,     # G2 vs the frozen h14final
            "final": f["final"]}                                                     # reported vs h14final


def two_index_guard(model: Any, batch: Any, spec: ArchSpec = H14) -> Dict[str, Any]:
    """G3: tokens and class tokens of the two-index call equal those of the frozen 5A single-index call
    (phase5_build_cache.forward_targets) for both blocks, exactly."""
    import torch

    with torch.no_grad():
        f = forward_targets_5b(model, batch, spec)
        diffs = {}
        for layer, tok, cls in ((LAYER, f["t11"], f["cls11"]), (LAYER_LAST, f["t32"], f["cls32"])):
            t1, p1, _ = pb5a.forward_targets(model, batch, layer, spec)
            diffs[f"tokens_{layer}"] = float((tok - t1).abs().max())
            diffs[f"class_token_{layer}"] = float((cls - p1[:, 0, :]).abs().max())
    res = {"batch": int(batch.shape[0]), "image_indices": list(IMAGE_INDICES), "max_abs_diff_vs_5a_call": diffs,
           "pass": all(d == 0.0 for d in diffs.values())}
    if not res["pass"]:
        raise CacheBuildError(f"two-index guard failed: {json.dumps(res)}")
    return res


def equivalence_gate(new: np.ndarray, ref: np.ndarray) -> Dict[str, Any]:
    """G1 / G2 (D2): PASS iff every row's cosine >= GATE_MIN_COSINE and max |new - ref| <= max(GATE_ABS_TOL,
    GATE_REL_TOL * max |ref|). Computed in float64; NaN or a shape mismatch fails."""
    a, b = np.asarray(new, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    if a.shape != b.shape:
        return {"pass": False, "shape": list(a.shape), "reference_shape": list(b.shape)}
    ref_max = float(np.abs(b).max())
    tol = max(GATE_ABS_TOL, GATE_REL_TOL * ref_max)
    diff = float(np.abs(a - b).max())
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    low = int((~(cos >= GATE_MIN_COSINE)).sum())                                     # NaN counts as low
    return {"n_rows": int(len(a)), "max_abs_diff": diff, "reference_max_abs": ref_max, "tolerance_abs": tol,
            "rule": f"every row cosine >= {GATE_MIN_COSINE} and max|diff| <= max({GATE_ABS_TOL}, "
                    f"{GATE_REL_TOL} * max|ref|)",
            "min_row_cosine": float(cos.min()), "min_cosine": GATE_MIN_COSINE, "n_rows_below": low,
            "pass": bool(diff <= tol and low == 0)}                                   # NaN compares False


def activation_stats(x: np.ndarray) -> Dict[str, float]:
    """D2: min, max, mean |x| and mean row L2 norm over every row (logged in cache_info.json; nothing is tuned on them)."""
    x = np.asarray(x, dtype=np.float64)
    return {"n_rows": int(len(x)), "min": float(x.min()), "max": float(x.max()), "mean_abs": float(np.abs(x).mean()),
            "mean_row_l2_norm": float(np.linalg.norm(x, axis=1).mean())}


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
                batch_size: int = BATCH_SIZE, spec: ArchSpec = H14) -> Dict[str, np.ndarray]:
    import torch

    dims = {"h14b11cls": spec.width, "h14b32mean": spec.width, "h14b32cls": spec.width, "b11mean": spec.width,
            "v1_rebuilt": spec.embed, "final": spec.embed}
    out = {k: np.empty((len(paths), d), dtype=np.float32) for k, d in dims.items()}
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            got = extract_targets(model, load_batch(paths[i:i + batch_size], preprocess, device), spec)
            n = len(got["final"])
            for k in out:
                out[k][i:i + n] = got[k].cpu().numpy()
            if (i // batch_size) % 50 == 0:
                print(f"   {i + n}/{len(paths)} images, {time.time() - t0:.0f} s", flush=True)
    return out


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
    return bad + info_problems(rp.read_json(cache_dir / "cache_info.json"), name, want[0])


def info_problems(info: Dict[str, Any], name: str, n_images: Optional[int] = None) -> List[str]:
    """What a finished cache's cache_info.json must record (no arrays needed; the pilot gate uses this alone).
    n_images defaults to all 16,740 stimulus images."""
    bad = []
    n_images = N_TRAIN_IMAGES + N_TEST_IMAGES if n_images is None else n_images
    want = (n_images, CACHES[name]["clip_dim"])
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
    gates = info.get("gates") or {}
    failed = [g for g in ("G1", "G2", "G3") if (gates.get(g) or {}).get("pass") is not True]
    if failed:
        bad.append(f"{name}: cache_info.json has no passed gate(s) {failed}")
    if (info.get("pooling_check") or {}).get("pass") is not True:
        bad.append(f"{name}: cache_info.json has no passed class-token pooling check")
    for key in ("min", "max", "mean_abs", "mean_row_l2_norm"):
        if not isinstance((info.get("activation_stats") or {}).get(key), (int, float)):
            bad.append(f"{name}: cache_info.json activation_stats lacks {key}")
            break
    return bad


def hash_table(out_root: Path) -> Tuple[Dict[str, Dict[str, str]], str]:
    """The SHA-256s of the three caches and the markdown rows for section 4.6."""
    h = {name: {fn: rp.sha256_file(Path(out_root) / name / fn) for fn in CACHE_FILES} for name in CACHES}
    rows = [f"| `{name}` ({CACHES[name]['config_id']}) | `{fn}` | `{h[name][fn]}` |"
            for name in CACHES for fn in ("image_features.npz", "cache_info.json")]
    for fn, want, what in (("image_metadata.csv", METADATA_SHA256, "b32q"), ("image_sha256.csv", IMAGE_SHA256_CSV, "5A")):
        got = {h[name][fn] for name in CACHES}
        if got != {want}:
            raise CacheBuildError(f"G4: {fn} SHA-256s {sorted(got)} (need {want}, = {what}, in every folder)")
        rows.append(f"| all three | `{fn}` | `{want}` (= {what}) |")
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


def reference_problems(a: argparse.Namespace) -> List[str]:
    """The two frozen 5A caches the gates compare with: every file equals 5A section 4.6."""
    dirs = {"h14b11mean": a.h14b11mean_dir, "h14final": a.h14final_dir}
    return [p for name, cid in REFERENCE_CACHES.items() for p in r5.check_cache(Path(dirs[name]), cid)[1]]


def weights_problems(weights: Dict[str, Any]) -> List[str]:
    return [f"weights {k} {weights.get(k)!r} (need {w!r}, the 5A file)" for k, w in H14_WEIGHTS.items()
            if weights.get(k) != w]


def load_reference(cache_dir: Path) -> np.ndarray:
    with np.load(Path(cache_dir) / "image_features.npz") as z:
        return z["clip"]


def run_gates(feats: Dict[str, np.ndarray], a: argparse.Namespace) -> Dict[str, Any]:
    """G1 and G2 on every image; image_features vs h14final is reported (same rule), not gating."""
    v2, v1 = load_reference(Path(a.h14b11mean_dir)), load_reference(Path(a.h14final_dir))
    gates = {"G1": {"what": "B11-patch (mean of block-11 patch tokens) vs frozen 5A h14b11mean clip",
                    **equivalence_gate(feats["b11mean"], v2)},
             "G2": {"what": "ln_post + proj of B32-CLS vs frozen 5A h14final clip",
                    **equivalence_gate(feats["v1_rebuilt"], v1)}}
    gates["G2"]["reported_image_features_vs_h14final"] = equivalence_gate(feats["final"], v1)
    return gates


def build(a: argparse.Namespace) -> Dict[str, Dict[str, str]]:
    from src.data.event_parser import StimuliResolver

    t0, b32q, stim, out_root = time.time(), Path(a.b32q_dir), Path(a.stimuli_dir), Path(a.out_root)
    if not re.fullmatch(KAGGLE_ACCOUNT_RE, a.kaggle_account or ""):     # before any I/O; stored in phase5b_gates.json
        raise CacheBuildError(f"--kaggle-account {a.kaggle_account!r} is missing or invalid: set KAGGLE_ACCOUNT in the "
                              "notebook's first code cell to the Kaggle username that runs it.")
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
    _stop_if(reference_problems(a), "5A reference caches (G1/G2)")
    ids = read_stimulus_ids(b32q / "image_metadata.csv")
    _stop_if(id_problems(ids), "b32q image_metadata.csv")
    resolver = StimuliResolver(stim / "stimuli.tsv", stim, None, training_images_dir=stim / "training_images_full",
                               test_images_dir=stim / "test_images")
    paths = resolve_images(ids, resolver)
    out_root.mkdir(parents=True, exist_ok=True)
    image_csv = out_root / "image_sha256.csv"
    write_image_hashes(ids, paths, stim, image_csv)
    files_g3 = {"image_sha256.csv": rp.sha256_file(image_csv), "image_metadata.csv": rp.sha256_file(b32q / "image_metadata.csv")}
    _stop_if([f"{fn} sha256 {got} (need {w})" for (fn, got), w in zip(files_g3.items(), (IMAGE_SHA256_CSV, METADATA_SHA256))
              if got != w], "G3 inputs")
    print(f"{len(ids)} stimulus ids resolved and hashed; image_sha256.csv = 5A, image_metadata.csv = b32q "
          f"({time.time() - t0:.0f} s)", flush=True)

    provenance = b32q_provenance(open_clip, ids, paths, b32q, a.device)

    weights_info = weights_record(open_clip, MODEL_NAME, PRETRAINED)
    print("weights:", json.dumps(weights_info), flush=True)
    _stop_if(weights_problems(weights_info), "ViT-H/14 weights")
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED, precision="fp32",
                                                                 device=a.device, force_quick_gelu=H14_FORCE_QUICK_GELU)
    model.eval()
    check_signature(model.forward_intermediates)
    check_architecture(model)
    pooling = pooling_record(model, versions.get("open_clip_torch"))
    print(f"open_clip {versions.get('open_clip_torch')} pooling re-checked: {json.dumps(pooling)}", flush=True)
    activations = activation_counts(model)
    print(f"ViT-H-14 force_quick_gelu={H14_FORCE_QUICK_GELU}: {json.dumps(activations)}", flush=True)
    guard_batch = load_batch(paths[:GUARD_BATCH], preprocess, a.device)
    guard = indexing_guard(model, guard_batch)
    print("indexing guard:", json.dumps(guard), flush=True)
    two_index = two_index_guard(model, guard_batch)
    print("two-index guard:", json.dumps(two_index), flush=True)

    feats = extract_all(model, paths, preprocess, a.device)
    gates = run_gates(feats, a)
    gates["G3"] = {"indexing_guard": guard, "two_index_guard": two_index, "pooling": pooling, "input_files": files_g3,
                   "pass": bool(guard["pass"] and two_index["pass"] and pooling["pass"])}
    print("gates:", json.dumps({g: {k: v for k, v in r.items() if k != "indexing_guard"} for g, r in gates.items()}),
          flush=True)
    failed = [g for g, r in gates.items() if r.get("pass") is not True]
    if failed:
        rp.write_json(out_root / "phase5b_gates_FAILED.json", {"code_commit": a.commit_sha,
                                                               "kaggle_account": a.kaggle_account, "gates": gates})
        image_csv.unlink()
        raise CacheBuildError(f"gate(s) {failed} failed; no cache folder was written. See "
                              f"{out_root / 'phase5b_gates_FAILED.json'}. A tolerance is never relaxed after a build.")
    common = {
        "schema": SCHEMA, "dinov2_model": "dinov2_vits14 (array copied from b32q; unused under vision.features: clip)",
        "clip_model": MODEL_NAME, "clip_pretrained": PRETRAINED, "clip_force_quick_gelu": H14_FORCE_QUICK_GELU,
        "quick_gelu": QUICK_GELU, "activation_modules": activations,
        "normalization": "none (no L2 normalization, no ln_post: pre-ln_post block outputs)",
        "architecture": {**asdict(H14), "tokens": H14.tokens},
        "forward_call": {"method": "model.forward_intermediates", "image_indices": list(IMAGE_INDICES), **FORWARD_KWARGS},
        "precision": "fp32", "batch_size": BATCH_SIZE, "preprocess": str(preprocess),
        "weights": weights_info, "versions": versions, "versions_before_pip": preinstalled,
        "timm_version": versions.get("timm"), "pooling_check": pooling,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "code_commit": git["commit"], "git_dirty": git["dirty"], "b32q_sha256": b32q_sha,
        "reference_caches_sha256": {n: r5.PHASE5_CACHE_SHA256[n] for n in REFERENCE_CACHES},
        "b32q_provenance": provenance, "indexing_guard": guard, "gates": gates, "utc": rp.utc_now(),
    }
    # All three arrays are checked before any folder is written.
    stats = {name: diagnostics(feats[name], ids) for name in CACHES}
    act = {name: activation_stats(feats[name]) for name in CACHES}
    for name in CACHES:
        write_cache_dir(out_root / name, feats[name], b32q, image_csv,
                        {**common, "cache": name, **CACHES[name], "diagnostics": stats[name], "activation_stats": act[name]})
        _stop_if(cache_dir_problems(out_root / name, name, b32q), "read-back")
        print(f"{name}: {feats[name].shape}, activation stats {json.dumps(act[name])}, diagnostics (logged only) "
              f"{json.dumps(stats[name])}")
    image_csv.unlink()                                   # each cache folder has its copy
    hashes, rows = hash_table(out_root)                  # G4 (also checks image_metadata.csv and image_sha256.csv)
    gates["G4"] = {"sha256": hashes, "pass": True}
    rp.write_json(out_root / "phase5b_cache_hashes.json", {"code_commit": a.commit_sha, "sha256": hashes})
    rp.write_json(out_root / "phase5b_gates.json", {"code_commit": a.commit_sha, "kaggle_account": a.kaggle_account,
                                                    "gates": gates,
                                                    "activation_stats": act, "utc": rp.utc_now()})
    print(f"\nall three caches built in {(time.time() - t0) / 60:.1f} min; gates G1-G4 PASS. Rows for "
          f"docs/PHASE5B_PLAN.md, section 4.6 (also copy the values into PHASE5B_CACHE_SHA256 in "
          f"scripts/run_phase5b.py):\n\n{rows}\n\nCommit a copy of every cache_info.json, phase5b_cache_hashes.json "
          "and phase5b_gates.json under results/phase5b/cache/ (git add -f: /results/ is in .gitignore).")
    return hashes


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b32q-dir", required=True, help="the Phase 3 cache (image order, metadata, DINOv2 array)")
    ap.add_argument("--h14final-dir", required=True, help="the frozen 5A V1 cache (gate G2)")
    ap.add_argument("--h14b11mean-dir", required=True, help="the frozen 5A V2 cache (gate G1)")
    ap.add_argument("--stimuli-dir", required=True, help="folder with stimuli.tsv, training_images_full/, test_images/")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--commit-sha", required=True, help="full SHA of the checked-out code (section 12, step 2)")
    ap.add_argument("--kaggle-account", required=True,
                    help="the Kaggle username running the build (the notebook's KAGGLE_ACCOUNT; in phase5b_gates.json)")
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
