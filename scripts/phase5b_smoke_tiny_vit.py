#!/usr/bin/env python3
"""
Phase 5B: smoke test of the cache builder's tensor logic on open_clip's OWN vision tower, without ViT-H/14 weights.

    python scripts/phase5b_smoke_tiny_vit.py [--json-out report.json] [--allow-torchvision-stub]

Builds open_clip's CLIP from the ViT-H-14.json model config (open_clip.get_model_config: image 224, patch 14, 32 blocks,
GELU, the CLIPVisionCfg pooling defaults) with only the width shrunk (vision width 64, 4 heads; a 1-layer text tower),
random init, fp32, CPU, 2 random images. Never downloads or loads weights and never calls create_model('ViT-H-14').
Asserts, with the functions of scripts/phase5b_build_cache.py:
  * class-token pooling (pool_type 'tok', no attn_pool, final_ln_after_pool False) on the installed open_clip;
  * every block outputs 257 tokens (1 class + 256 patch);
  * the two-index call (image_indices=[10, 31]) returns block 11's and block 32's outputs, as forward hooks see them;
  * B11-patch and B32-patch = mean of tokens 1..256 before ln_post; B11-CLS and B32-CLS = token 0 before ln_post;
  * ln_post + proj of B32-CLS equals the model's own encode_image(normalize=False) exactly;
  * the 5A indexing guard and the G3 two-index guard pass;
  * the G1/G2 gate math passes on identical inputs and fails on perturbed copies.
Exit 0 iff every check passes. The cache notebook runs it on the pinned open_clip 4.3.0; locally it runs on whatever
open_clip is installed (the version is reported).

--allow-torchvision-stub (local WSL only): if `import open_clip` fails because the installed torchvision does not
match torch, replace torchvision by an inert stub before importing open_clip. Only open_clip's image transforms and
FrozenBatchNorm2d come from torchvision; the vision tower tested here does not use them. The report records whether
the stub was used.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

TINY = {"width": 64, "head_width": 16}           # 4 heads; every other vision key from ViT-H-14.json
TINY_EMBED = 48
TINY_TEXT = {"width": 32, "heads": 2, "layers": 1, "context_length": 8, "vocab_size": 64}
N_IMAGES = 2


class _InertMeta(type):
    def __getattr__(cls, name: str) -> Any:                               # class attributes (InterpolationMode.BICUBIC)
        if name.startswith("__"):
            raise AttributeError(name)
        return cls


class _Inert(metaclass=_InertMeta):
    """Stands in for any torchvision object: attributes and calls give more of the same."""
    def __init__(self, *a: Any, **k: Any) -> None:
        pass

    def __getattr__(self, name: str) -> "_Inert":
        if name.startswith("__"):
            raise AttributeError(name)
        return _Inert()

    def __call__(self, *a: Any, **k: Any) -> "_Inert":
        return _Inert()


class _StubModule(types.ModuleType):
    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Inert


def _install_torchvision_stub() -> None:
    for name in [m for m in sys.modules if m == "torchvision" or m.startswith(("torchvision.", "open_clip"))]:
        del sys.modules[name]
    names = ["torchvision", "torchvision.ops", "torchvision.ops.misc", "torchvision.transforms",
             "torchvision.transforms.functional", "torchvision.transforms.v2"]
    mods = {n: _StubModule(n) for n in names}
    for n, m in mods.items():
        m.__path__ = []                                                   # a package, so submodules resolve
        sys.modules[n] = m
        if "." in n:
            parent, child = n.rsplit(".", 1)
            setattr(mods[parent], child, m)


def import_open_clip(allow_stub: bool) -> tuple:
    try:
        import open_clip
        return open_clip, False, None
    except Exception as e:  # noqa: BLE001 - a broken torchvision raises RuntimeError, not ImportError
        if not allow_stub:
            raise
        error = f"{type(e).__name__}: {e}"
    _install_torchvision_stub()
    import open_clip
    return open_clip, True, error


def tiny_h14(open_clip: Any) -> Any:
    from open_clip.model import CLIP

    cfg = open_clip.get_model_config("ViT-H-14")                          # the JSON only: no weights
    vision = {**cfg["vision_cfg"], **TINY}
    text = {**cfg["text_cfg"], **TINY_TEXT}
    return CLIP(embed_dim=TINY_EMBED, vision_cfg=vision, text_cfg=text, quick_gelu=False).eval(), cfg


def run(allow_stub: bool) -> Dict[str, Any]:
    import torch

    open_clip, stubbed, import_error = import_open_clip(allow_stub)
    import phase5_build_cache as pb5a
    import phase5b_build_cache as pb

    torch.manual_seed(0)
    model, h14_cfg = tiny_h14(open_clip)
    spec = pb.ArchSpec(blocks=h14_cfg["vision_cfg"]["layers"], width=TINY["width"],
                       patch=h14_cfg["vision_cfg"]["patch_size"], image=h14_cfg["vision_cfg"]["image_size"],
                       embed=TINY_EMBED)
    x = torch.randn(N_IMAGES, 3, spec.image, spec.image, generator=torch.Generator().manual_seed(1))
    checks: Dict[str, Dict[str, Any]] = {}

    def check(name: str, ok: bool, **detail: Any) -> None:
        checks[name] = {"pass": bool(ok), **detail}

    check("vit_h14_json_geometry", (spec.blocks, spec.patch, spec.image) == (32, 14, 224)
          and "pool_type" not in h14_cfg["vision_cfg"],
          blocks=spec.blocks, patch=spec.patch, image=spec.image, vision_cfg_keys=sorted(h14_cfg["vision_cfg"]))
    check("pooling_is_class_token", True, **pb.pooling_record(model, getattr(open_clip, "__version__", None)))
    pb.check_architecture(model, spec)
    check("architecture_plain_gelu_fp32", True, **pb.activation_counts(model))
    check("forward_intermediates_signature", bool(pb.check_signature(type(model).forward_intermediates)))

    blocks = model.visual.transformer.resblocks
    seen: Dict[int, Any] = {}
    hooks = [blk.register_forward_hook(lambda m, i, o, k=k: seen.__setitem__(k, o.detach().clone()))
             for k, blk in enumerate(blocks)]
    try:
        with torch.no_grad():
            f = pb.forward_targets_5b(model, x, spec)
            t = pb.extract_targets(model, x, spec)
            reference = model.encode_image(x, normalize=False)
            ln = model.visual.ln_post
    finally:
        for h in hooks:
            h.remove()
    shapes = sorted({tuple(o.shape) for o in seen.values()})
    check("257_tokens_per_block", shapes == [(N_IMAGES, spec.tokens + 1, spec.width)] and len(seen) == spec.blocks,
          block_output_shapes=[list(s) for s in shapes], blocks_seen=len(seen))
    h10, h31 = seen[pb.LAYER], seen[pb.LAYER_LAST]
    check("hook_layer_10_is_block_11", torch.equal(f["t11"], h10[:, 1:]) and torch.equal(f["cls11"], h10[:, 0])
          and not torch.equal(f["t11"], seen[pb.LAYER - 1][:, 1:]) and not torch.equal(f["t11"], seen[pb.LAYER + 1][:, 1:]),
          layer=pb.LAYER, block_number=pb.LAYER + 1)
    check("hook_layer_31_is_block_32", torch.equal(f["t32"], h31[:, 1:]) and torch.equal(f["cls32"], h31[:, 0])
          and not torch.equal(f["t32"], seen[pb.LAYER_LAST - 1][:, 1:]), layer=pb.LAYER_LAST, block_number=pb.LAYER_LAST + 1)
    for name, got, block in (("B11-patch", t["b11mean"], h10), ("B32-patch", t["h14b32mean"], h31)):
        check(f"{name}_is_mean_of_tokens_1_to_256_pre_ln_post", torch.equal(got, block[:, 1:].mean(dim=1))
              and not torch.allclose(got, block.mean(dim=1), atol=1e-6)
              and not torch.allclose(got, ln(block)[:, 1:].mean(dim=1), atol=1e-3))
    for name, got, block in (("B11-CLS", t["h14b11cls"], h10), ("B32-CLS", t["h14b32cls"], h31)):
        check(f"{name}_is_token_0_pre_ln_post", torch.equal(got, block[:, 0])
              and not torch.allclose(got, ln(block)[:, 0], atol=1e-3))
    d_enc = float((t["v1_rebuilt"] - reference).abs().max())
    d_fin = float((t["final"] - reference).abs().max())
    check("B32-CLS_ln_post_proj_equals_encode_image_exactly", d_enc == 0.0 and d_fin == 0.0,
          max_abs_diff_vs_encode_image=d_enc, image_features_vs_encode_image=d_fin)
    guard = pb.indexing_guard(model, x, spec)
    check("5a_indexing_guard", guard["pass"], last_block_index=guard["last_block_index"],
          max_abs_diff_last_block_vs_encode_image=guard["max_abs_diff_last_block_vs_encode_image"])
    check("5a_indexing_guard_is_the_frozen_function", pb.indexing_guard.__code__.co_code
          == pb5a.indexing_guard.__code__.co_code)
    check("g3_two_index_guard", pb.two_index_guard(model, x, spec)["pass"])

    ref = np.concatenate([t["b11mean"].numpy(), t["h14b11cls"].numpy()]).astype(np.float32)
    same = pb.equivalence_gate(ref.copy(), ref)
    bump = ref.copy()
    bump[0, 0] += 0.05 * float(np.abs(ref).max())
    perturbed = pb.equivalence_gate(bump, ref)
    swapped = pb.equivalence_gate(ref[[1, 0, 2, 3]], ref)
    check("g1_g2_gate_passes_on_identical_inputs", same["pass"] and same["max_abs_diff"] == 0.0
          and same["min_row_cosine"] >= 1 - 1e-12, **{k: same[k] for k in ("max_abs_diff", "min_row_cosine", "tolerance_abs")})
    check("g1_g2_gate_fails_on_a_perturbed_copy", not perturbed["pass"] and not swapped["pass"],
          perturbed={k: perturbed[k] for k in ("max_abs_diff", "tolerance_abs", "min_row_cosine", "pass")},
          rows_swapped={k: swapped[k] for k in ("max_abs_diff", "min_row_cosine", "n_rows_below", "pass")})
    versions = {"open_clip_torch": getattr(open_clip, "__version__", None), "torch": torch.__version__,
                "python": sys.version.split()[0], "torchvision_stub": stubbed, "open_clip_import_error": import_error,
                "pinned_open_clip_for_the_real_build": pb.read_cache_pins()["open_clip_torch"]}
    return {"pass": all(c["pass"] for c in checks.values()), "versions": versions,
            "model": {"source": "open_clip.get_model_config('ViT-H-14') with vision width/head_width and the text tower "
                                "shrunk; random init, fp32, CPU, eval",
                      "vision_cfg": {**h14_cfg["vision_cfg"], **TINY}, "embed_dim": TINY_EMBED, "n_images": N_IMAGES},
            "checks": checks}


def main(argv: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json-out")
    ap.add_argument("--allow-torchvision-stub", action="store_true")
    a = ap.parse_args(argv)
    try:
        res = run(a.allow_torchvision_stub)
    except Exception as e:  # noqa: BLE001 - a builder check raised: report it as a failure
        res = {"pass": False, "error": f"{type(e).__name__}: {e}"}
    text = json.dumps(res, indent=2, default=str)
    print(text)
    if a.json_out:
        Path(a.json_out).write_text(text + "\n", encoding="utf-8")
    print(f"\nSMOKE {'PASS' if res['pass'] else 'FAIL'}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
