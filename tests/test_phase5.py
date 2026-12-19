"""
Phase 5A tests (CPU only, no real data, no network, no weights).

Covers scripts/phase5_build_cache.py, scripts/run_phase5.py, scripts/aggregate_phase5.py, kaggle/requirements_phase5.txt
and the two Phase 5 notebooks:
  * the forward_intermediates contract, shapes, axes and the indexing guard, on a lightweight mock of open_clip 4.3.0's
    CLIP (no open_clip needed), including broken variants the guard must reject; the same checks on a small real
    open_clip model when open_clip is installed (pytest.importorskip)
  * the cache build end to end with a fake open_clip module; byte-for-byte metadata copy; read-back checks
  * the b32q provenance check: passes on matching rows, stops on shuffled rows, one bad row, GELU or wrong settings
  * pins; section 4.6 of the plan equals PHASE5_CACHE_SHA256; TBD hashes stop every non-synthetic run
  * configs differ from the B1 rebuild only in the section 3 keys; run guards; resume
  * statistics vs scipy; aggregator (PASS / INCOMPLETE / FAIL); pilot gate; notebook constants and main loop
  * slow: synthetic 1-epoch runs on 1024-D and 1280-D caches written by the cache script

These tests also run on Kaggle at phase5-frozen, so none of them assumes that the hashes are still TBD.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aggregate_phase5 as agg5  # noqa: E402
import phase4_prepare_subject as prep  # noqa: E402
import phase5_build_cache as pb  # noqa: E402
import run_phase4 as rp  # noqa: E402
import run_phase5 as r5  # noqa: E402
import test_phase4 as t4  # noqa: E402  (helpers only)
from src.data.channels import EXPECTED_63_CHANNELS  # noqa: E402
from src.vision.cache_embeddings import ImageFeatureCache  # noqa: E402

SHA = "a" * 40
PLAN = ROOT / "docs/PHASE5_PLAN.md"


@pytest.fixture(autouse=True)
def _not_on_kaggle(monkeypatch):
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)


@pytest.fixture
def tbd(monkeypatch):
    """The state before the cache build."""
    monkeypatch.setattr(r5, "PHASE5_CACHE_SHA256", {c: {**f, "image_features.npz": r5.TBD}
                                                    for c, f in r5.PHASE5_CACHE_SHA256.items()})


@pytest.fixture
def frozen(monkeypatch):
    """Section 4.6 filled in (with fake values)."""
    fake = {c: {fn: hashlib.sha256(f"{'' if fn == 'image_sha256.csv' else c}{fn}".encode()).hexdigest() for fn in files}
            for c, files in r5.PHASE5_CACHE_SHA256.items()}
    for c in fake:
        fake[c]["image_metadata.csv"] = rp.phase3_cache_sha256()["image_metadata.csv"]
    monkeypatch.setattr(r5, "PHASE5_CACHE_SHA256", fake)
    return fake


# ==============================================================================================================
# A lightweight mock of open_clip 4.3.0's CLIP: same call signature, defaults, output keys and token layout
# ==============================================================================================================
class _Block(nn.Module):
    """Order-dependent and token-mixing, so a wrong block index or token axis changes the output."""
    def __init__(self, width):
        super().__init__()
        self.w = nn.Parameter(torch.randn(width))
        self.act = nn.GELU()                                               # as the real block's MLP; not used here

    def forward(self, x):
        return x + 0.2 * torch.tanh(x * self.w + x.mean(dim=1, keepdim=True))


class _Visual(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.image_size, self.patch_size = (spec.image,) * 2, (spec.patch,) * 2
        self.embed = nn.Linear(3, spec.width)
        self.class_embedding = nn.Parameter(torch.randn(spec.width))
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList(_Block(spec.width) for _ in range(spec.blocks))
        self.attn_pool = None
        self.ln_post = nn.LayerNorm(spec.width)
        self.proj = nn.Parameter(torch.randn(spec.width, spec.embed) * spec.width ** -0.5)

    def tokens(self, image):
        x = nn.functional.avg_pool2d(image, self.patch_size[0]).flatten(2).transpose(1, 2)       # [B, 256, 3]
        return torch.cat([self.class_embedding.expand(len(x), 1, -1), self.embed(x)], dim=1)     # class token first


class MockCLIP(nn.Module):
    def __init__(self, spec=pb.H14, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.visual = _Visual(spec)

    def _run(self, image, take=()):
        """(last block's output, {i: output of block i}) keeping only the requested blocks, as open_clip does (all 32
        blocks of a 32-image batch would take 1.3 GB)."""
        x, states = self.visual.tokens(image), {}
        for i, blk in enumerate(self.visual.transformer.resblocks):
            x = blk(x)
            if i in take:
                states[i] = x
        return x, states

    def encode_image(self, image, normalize: bool = False):
        x = self.visual.ln_post(self._run(image)[0])[:, 0] @ self.visual.proj
        return nn.functional.normalize(x, dim=-1) if normalize else x

    def forward_intermediates(
            self,
            image: Optional[torch.Tensor] = None,
            text: Optional[torch.Tensor] = None,
            image_indices: Optional[Union[int, List[int]]] = None,
            text_indices: Optional[Union[int, List[int]]] = None,
            stop_early: bool = False,
            normalize: bool = True,
            normalize_intermediates: bool = False,
            intermediates_only: bool = False,
            image_output_fmt: str = 'NCHW',
            image_output_extra_tokens: bool = False,
            text_output_fmt: str = 'NLC',
            text_output_extra_tokens: bool = False,
            output_logits: bool = False,
            output_logit_scale_bias: bool = False,
    ):
        n = len(self.visual.transformer.resblocks)
        take = range(n) if image_indices is None else (
            range(n - image_indices, n) if isinstance(image_indices, int) else image_indices)
        x, states = self._run(image, take)
        mids = [states[i] for i in sorted(take)]
        if normalize_intermediates:
            mids = [self.visual.ln_post(m) for m in mids]
        prefix, mids = [m[:, 0:1] for m in mids], [m[:, 1:] for m in mids]
        if image_output_fmt == 'NCHW':
            side = int(mids[0].shape[1] ** 0.5)
            mids = [m.reshape(len(m), side, side, -1).permute(0, 3, 1, 2) for m in mids]
        out = {'image_intermediates': mids}
        if image_output_extra_tokens:
            out['image_intermediates_prefix'] = prefix
        if not intermediates_only:
            f = self.visual.ln_post(x)[:, 0] @ self.visual.proj
            out['image_features'] = nn.functional.normalize(f, dim=-1) if normalize else f
        return out


# open_clip 4.3.0, CLIP.forward_intermediates (name -> default)
CONTRACT = {"image": None, "text": None, "image_indices": None, "text_indices": None, "stop_early": False,
            "normalize": True, "normalize_intermediates": False, "intermediates_only": False,
            "image_output_fmt": "NCHW", "image_output_extra_tokens": False, "text_output_fmt": "NLC",
            "text_output_extra_tokens": False, "output_logits": False, "output_logit_scale_bias": False}


def _contract(fn):
    return {n: p.default for n, p in inspect.signature(fn).parameters.items() if n != "self"}


def _batch(n=3, size=224, seed=1):
    return torch.randn(n, 3, size, size, generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module")
def mock_model():
    return MockCLIP().eval()


def test_mock_has_the_open_clip_430_contract():
    assert _contract(MockCLIP.forward_intermediates) == CONTRACT


def test_check_signature():
    assert pb.check_signature(MockCLIP.forward_intermediates)[:2] == ["image", "image_indices"]
    assert "return_prefix_tokens" not in pb.FORWARD_KWARGS

    def visual_tower(self, x, indices=None, stop_early=False, normalize_intermediates=False, intermediates_only=False,
                     output_fmt="NCHW", output_extra_tokens=False): ...

    def catch_all(self, image=None, image_indices=None, **kwargs): ...

    for fn in (visual_tower, catch_all):
        with pytest.raises(pb.CacheBuildError, match="no argument"):
            pb.check_signature(fn)


def test_forward_shapes_axes_and_targets(mock_model):
    pb.check_architecture(mock_model)
    x = _batch()
    with torch.no_grad():
        tokens, prefix, final = pb.forward_targets(mock_model, x)
        assert tokens.shape == (3, 256, 1280) and prefix.shape == (3, 1, 1280) and final.shape == (3, 1024)
        v1, v2 = pb.extract_targets(mock_model, x)
        h = mock_model.visual.tokens(x)                                    # block 11 = after 11 blocks, by hand
        for blk in mock_model.visual.transformer.resblocks[:11]:
            h = blk(h)
        assert v1.shape == (3, 1024) and v2.shape == (3, 1280)
        assert torch.equal(v2, h[:, 1:].mean(dim=1))                       # the 256 patches, without the class token
        assert not torch.allclose(v2, h.mean(dim=1), atol=1e-4)
        assert torch.equal(prefix[:, 0], h[:, 0])
        assert torch.allclose(v1, mock_model.encode_image(x, normalize=False), atol=1e-5)
        assert (v1.norm(dim=-1) - 1).abs().min() > 1e-2                    # not L2-normalized
    assert pb.LAYER == 10


def test_indexing_guard_passes_on_the_mock(mock_model):
    res = pb.indexing_guard(mock_model, _batch())
    assert res["pass"] and res["last_block_index"] == 31
    assert res["shapes"] == {"tokens": [3, 256, 1280], "prefix": [3, 1, 1280], "final": [3, 1024]}


class _OffByOne(MockCLIP):
    def _run(self, image, take=()):                                        # states[i] = output of block i - 1
        x, states = super()._run(image, [i - 1 for i in take])
        return x, {i + 1: s for i, s in states.items()}


class _ClassTokenLast(MockCLIP):
    def forward_intermediates(self, *a, **k):
        out = super().forward_intermediates(*a, **k)
        whole = torch.cat([out["image_intermediates_prefix"][0], out["image_intermediates"][0]], dim=1)
        return {**out, "image_intermediates": [whole[:, :-1]], "image_intermediates_prefix": [whole[:, -1:]]}


class _AlwaysNormalizes(MockCLIP):
    def forward_intermediates(self, *a, **k):
        return super().forward_intermediates(*a, **{**k, "normalize": True})


class _NoSplit(MockCLIP):
    def forward_intermediates(self, *a, **k):
        out = super().forward_intermediates(*a, **k)
        return {**out, "image_intermediates": [torch.cat([out["image_intermediates_prefix"][0],
                                                          out["image_intermediates"][0]], dim=1)]}


class _NoPrefix(MockCLIP):
    def forward_intermediates(self, *a, **k):
        return super().forward_intermediates(*a, **{**k, "image_output_extra_tokens": False})


class _NCHW(MockCLIP):
    def forward_intermediates(self, *a, **k):
        return super().forward_intermediates(*a, **{**k, "image_output_fmt": "NCHW"})


@pytest.mark.parametrize("cls,needle", [(_OffByOne, "guard failed"), (_ClassTokenLast, "guard failed"),
                                        (_AlwaysNormalizes, "guard failed"), (_NoSplit, "tokens shape"),
                                        (_NoPrefix, "image_intermediates_prefix"), (_NCHW, "tokens shape")])
def test_indexing_guard_rejects_wrong_indexing_layout_or_normalization(cls, needle):
    with pytest.raises(pb.CacheBuildError, match=needle):
        pb.indexing_guard(cls().eval(), _batch(2))


def test_guard_and_architecture_preconditions():
    m = MockCLIP().eval()
    m.visual.attn_pool = nn.Identity()
    with pytest.raises(pb.CacheBuildError, match="attn_pool"):
        pb.indexing_guard(m, _batch(1))
    with pytest.raises(pb.CacheBuildError, match="attn_pool"):
        pb.check_architecture(m)
    m.visual.attn_pool, m.visual.proj = None, None
    with pytest.raises(pb.CacheBuildError, match="proj"):
        pb.indexing_guard(m, _batch(1))
    with pytest.raises(pb.CacheBuildError, match="blocks 31"):
        pb.check_architecture(MockCLIP(pb.ArchSpec(blocks=31)).eval())
    with pytest.raises(pb.CacheBuildError, match="training mode"):
        pb.check_architecture(MockCLIP().train())
    with pytest.raises(pb.CacheBuildError, match="fp32"):
        pb.check_architecture(MockCLIP().eval().half())


def test_h14_must_be_plain_gelu():
    assert pb.H14_FORCE_QUICK_GELU is False and list(pb.QUICK_GELU.values()) == [True, False]
    m = MockCLIP().eval()
    assert pb.activation_counts(m) == {"quick_gelu_modules": 0, "visual_gelu_modules": 32}
    assert pb.gelu_problems(m) == []                                       # only nn.GELU: passes
    pb.check_architecture(m)
    m.visual.transformer.resblocks[7].act = QuickGELU()                    # one QuickGELU in the visual tower
    with pytest.raises(pb.CacheBuildError, match="1 QuickGELU modules"):
        pb.check_architecture(m)
    m = MockCLIP().eval()
    m.text_act = QuickGELU()                                               # or anywhere else in the model
    with pytest.raises(pb.CacheBuildError, match="1 QuickGELU modules"):
        pb.check_architecture(m)
    m = MockCLIP().eval()
    for block in m.visual.transformer.resblocks:
        block.act = nn.SiLU()                                              # neither: must not pass silently
    m.text_act = nn.GELU()                                                 # GELU outside model.visual does not count
    with pytest.raises(pb.CacheBuildError, match="no nn.GELU"):
        pb.check_architecture(m)


def test_real_open_clip_contract_and_guard():
    """Only where open_clip is installed (the cache notebook: 4.3.0). A small random model: nothing is downloaded."""
    try:
        open_clip = pytest.importorskip("open_clip")
    except RuntimeError as e:                                              # installed, but broken with this torchvision
        if rp.package_version("open_clip_torch") == pb.read_cache_pins()["open_clip_torch"]:
            raise                                                          # the pinned version must work
        pytest.skip(f"the local open_clip cannot be imported: {e}")
    assert _contract(open_clip.CLIP.forward_intermediates) == CONTRACT
    pb.check_signature(open_clip.CLIP.forward_intermediates)
    cfg = open_clip.get_model_config(pb.MODEL_NAME)
    v = cfg["vision_cfg"]
    assert (v["layers"], v["width"], v["patch_size"], v["image_size"], cfg["embed_dim"]) == (32, 1280, 14, 224, 1024)
    assert "CLIP-ViT-H-14-laion2B-s32B-b79K" in open_clip.get_pretrained_cfg(pb.MODEL_NAME, pb.PRETRAINED)["hf_hub"]

    spec = pb.ArchSpec(blocks=12, width=64, patch=16, image=64, embed=32)
    torch.manual_seed(0)
    model = open_clip.CLIP(
        spec.embed, open_clip.CLIPVisionCfg(layers=12, width=64, head_width=16, patch_size=16, image_size=64),
        open_clip.CLIPTextCfg(context_length=8, vocab_size=64, width=32, heads=2, layers=1)).eval()
    pb.check_architecture(model, spec)
    assert pb.activation_counts(model) == {"quick_gelu_modules": 0, "visual_gelu_modules": 12}
    quick = open_clip.CLIP(
        spec.embed, open_clip.CLIPVisionCfg(layers=12, width=64, head_width=16, patch_size=16, image_size=64),
        open_clip.CLIPTextCfg(context_length=8, vocab_size=64, width=32, heads=2, layers=1), quick_gelu=True).eval()
    with pytest.raises(pb.CacheBuildError, match="QuickGELU"):             # the real class has the name we look for
        pb.check_architecture(quick, spec)
    x, seen = _batch(4, 64), {}
    assert pb.indexing_guard(model, x, spec)["pass"]
    hook = model.visual.transformer.resblocks[pb.LAYER].register_forward_hook(lambda m, i, o: seen.update(out=o))
    with torch.no_grad():
        tokens, prefix, final = pb.forward_targets(model, x, spec=spec)
        assert torch.equal(torch.cat([prefix, tokens], dim=1), seen["out"])          # index 10 = the 11th block's output
        assert torch.allclose(final, model.encode_image(x), atol=1e-5)               # encode_image: normalize=False
    hook.remove()


# ==============================================================================================================
# Cache files
# ==============================================================================================================
def _b32q(d, ids, seed=0):
    """A small b32q-format folder; the CSV has CRLF and a quoted field, which a pandas round trip would change."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    np.savez_compressed(d / "image_features.npz", dinov2=rng.normal(size=(len(ids), 384)).astype(np.float32),
                        clip=rng.normal(size=(len(ids), 512)).astype(np.float32))
    rows = ["stimulus_id,concept,is_test,vector_id"] + [f'{s},"c{i}",{"test" in s},{i:03d}' for i, s in enumerate(ids)]
    (d / "image_metadata.csv").write_bytes(("\r\n".join(rows) + "\r\n").encode())
    (d / "cache_info.json").write_text("{}")
    return d


PROVENANCE_OK = {"pass": True, "n": pb.N_PROVENANCE, "cosine_min": 1.0}


def _ids(n_train, n_test):
    return [f"stim-test{i + 1:05d}" for i in range(n_test)] + [f"stim-train{i + 1:05d}" for i in range(n_train)]


def _write_cache(tmp_path, name, ids, b32q, guard=True, dim=None, provenance=None):
    img = tmp_path / "images.csv"
    tmp_path.mkdir(exist_ok=True)
    img.write_text("stimulus_id,file,size_bytes,sha256\n")
    feats = np.random.default_rng(1).normal(size=(len(ids), dim or pb.CACHES[name]["clip_dim"])).astype(np.float32)
    pb.write_cache_dir(tmp_path / "emb" / name, feats, b32q, img,
                       {"cache": name, "quick_gelu": pb.QUICK_GELU, "indexing_guard": {"pass": guard}, "b32q_provenance": provenance or PROVENANCE_OK})
    return tmp_path / "emb" / name, feats


@pytest.mark.parametrize("name", list(pb.CACHES))
def test_cache_dir_is_a_drop_in_for_the_existing_loader(tmp_path, name):
    ids = _ids(20, 4)
    b32q = _b32q(tmp_path / "b32q", ids)
    d, feats = _write_cache(tmp_path, name, ids, b32q)
    assert sorted(p.name for p in d.iterdir()) == sorted(pb.CACHE_FILES)
    assert (d / "image_metadata.csv").read_bytes() == (b32q / "image_metadata.csv").read_bytes()
    assert pb.cache_dir_problems(d, name, b32q) == []
    dino, clip = ImageFeatureCache(d / "image_features.npz", d / "image_metadata.csv").get_features([ids[7], ids[0]])
    assert np.array_equal(clip.numpy(), feats[[7, 0]])
    with np.load(b32q / "image_features.npz") as z:
        assert np.array_equal(dino.numpy(), z["dinov2"][[7, 0]])
    info = rp.read_json(d / "cache_info.json")
    assert (info["clip_dim"], info["dinov2_dim"], info["n_images"]) == (pb.CACHES[name]["clip_dim"], 384, 24)
    with pytest.raises(pb.CacheBuildError, match="never overwritten"):
        _write_cache(tmp_path, name, ids, b32q)

    (d / "image_metadata.csv").write_bytes((b32q / "image_metadata.csv").read_bytes().replace(b"\r\n", b"\n"))
    assert any("byte-identical" in p for p in pb.cache_dir_problems(d, name, b32q))


def test_cache_dir_problems_reports_wrong_dims_and_missing_guard(tmp_path):
    ids = _ids(10, 2)
    b32q = _b32q(tmp_path / "b32q", ids)
    d, _ = _write_cache(tmp_path, "h14final", ids, b32q, guard=False, dim=1280)
    text = " | ".join(pb.cache_dir_problems(d, "h14final", b32q))
    assert "(12, 1280)" in text and "guard" in text
    assert "missing" in pb.cache_dir_problems(tmp_path / "nope", "h14final", b32q)[0]
    info = rp.read_json(d / "cache_info.json")
    rp.write_json(d / "cache_info.json", {**info, "quick_gelu": {k: True for k in pb.QUICK_GELU}})
    assert any("quick_gelu is" in p for p in pb.cache_dir_problems(d, "h14final", b32q))
    for i, bad in enumerate(({"pass": False}, {"n": 63}, {"cosine_min": 0.99989}, {"cosine_min": None})):
        d, _ = _write_cache(tmp_path / str(i), "h14final", ids, b32q, provenance={**PROVENANCE_OK, **bad})
        assert pb.cache_dir_problems(d, "h14final", b32q) == [
            "h14final: cache_info.json has no passed b32q provenance check on 64 images"], bad


def test_metadata_is_copied_with_copyfile_not_pandas():
    src = inspect.getsource(pb)
    assert 'shutil.copyfile(b32q_dir / "image_metadata.csv", out_dir / "image_metadata.csv")' in src
    assert "to_csv" not in src and "import pandas" not in src


def test_diagnostics():
    ids = ["stim-test00001", "stim-train00003", "stim-train00001", "stim-train00002"]
    x = np.array([[9, 9], [0, 2], [3, 0], [0, 1]], dtype=np.float32)
    d = pb.diagnostics(x, ids, n=2)                                        # train00001 and train00002, not the test row
    assert d["n"] == 2 and d["l2_norm_max"] == 3 and d["l2_norm_min"] == 1 and d["mean_pairwise_cosine"] == pytest.approx(0)
    assert pb.diagnostics(x, ids, n=3)["mean_pairwise_cosine"] == pytest.approx(1 / 3)
    x[0, 0] = np.nan                                                       # anywhere, also outside the subset
    with pytest.raises(pb.CacheBuildError, match="non-finite"):
        pb.diagnostics(x, ids, n=2)


def test_ids_and_images_must_all_resolve(tmp_path):
    ids = _ids(3, 1)
    assert pb.id_problems(ids, 3, 1) == [] and pb.id_problems(ids) and pb.id_problems([*ids, ids[0]], 4, 1)
    files = {s: tmp_path / f"{s}.jpg" for s in ids}
    ok = SimpleNamespace(get_image_path=lambda s: (files[s], True))
    assert pb.resolve_images(ids, ok) == [files[s] for s in ids]
    with pytest.raises(pb.CacheBuildError, match="1 of 4 stimulus ids"):
        pb.resolve_images(ids, SimpleNamespace(get_image_path=lambda s: (files[s], s != ids[2])))
    with pytest.raises(pb.CacheBuildError, match="same image"):
        pb.resolve_images(ids, SimpleNamespace(get_image_path=lambda s: (files[ids[0]], True)))


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class MockB32(nn.Module):
    """A fixed image -> 512-D map. Without QuickGELU it uses ReLU: one layer of GELU would be within cosine 0.9999 of
    QuickGELU, whereas over the real model's 12 blocks GELU gives 0.95 to 0.99 against b32q."""
    def __init__(self, quick):
        super().__init__()
        g = torch.Generator().manual_seed(5)
        self.a = nn.Parameter(torch.randn(3 * 14 * 14, 64, generator=g))
        self.b = nn.Parameter(torch.randn(64, 512, generator=g))
        self.act = QuickGELU() if quick else nn.ReLU()

    def encode_image(self, image, normalize: bool = False):
        x = self.act((nn.functional.avg_pool2d(image, 16).flatten(1) - 0.5) @ self.a) @ self.b
        return nn.functional.normalize(x, dim=-1) if normalize else x


def _fake_preprocess(img):
    return torch.from_numpy(np.asarray(img.resize((224, 224)), np.float32) / 255).permute(2, 0, 1)


def _fake_open_clip(calls, model_cls=MockCLIP, weights=None, quick_works=True):
    def download(cfg):
        calls.append(("download", cfg["tag"]))
        return str(weights)

    def create(name, pretrained, precision, device, force_quick_gelu=False):
        calls.append(("create", name, pretrained, precision, force_quick_gelu))
        model = MockB32(force_quick_gelu and quick_works) if name == "ViT-B-32" else model_cls()
        return model, None, _fake_preprocess

    return SimpleNamespace(CLIP=model_cls, get_pretrained_cfg=lambda name, tag: {"hf_hub": f"x/{name}", "tag": tag},
                           download_pretrained=download, create_model_and_transforms=create)


def _set_b32q(d, clip=None, **info):
    """Rewrite parts of a small b32q folder."""
    if clip is not None:
        with np.load(d / "image_features.npz") as z:
            dinov2 = z["dinov2"]
        np.savez_compressed(d / "image_features.npz", dinov2=dinov2, clip=clip)
    rp.write_json(d / "cache_info.json", {**pb.B32Q_CLIP, **info})


@pytest.fixture
def build_inputs(tmp_path, monkeypatch):
    """34 fake stimuli, a small b32q cache, and the pinned versions; returns the CLI namespace."""
    from PIL import Image

    ids, stim, files = _ids(31, 3), tmp_path / "stimuli", []
    rng, rows = np.random.default_rng(0), ["stimulus_id\tfilename\tdescription"]
    for i, s in enumerate(ids):
        folder = stim / ("test_images" if "test" in s else "training_images_full") / f"c{i}"
        folder.mkdir(parents=True)
        files.append(folder / f"im{i}.png")
        Image.fromarray(rng.integers(0, 255, (40, 50, 3), dtype=np.uint8)).save(files[-1])
        rows.append(f'{s}\tnone/{i}.jpg\tx; concept "c{i}"; original filename "im{i}.png"')
    (stim / "stimuli.tsv").write_text("\n".join(rows) + "\n")
    weights = tmp_path / "hf" / "snapshots" / "rev123" / "w.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    monkeypatch.setattr(rp, "git_state", lambda *a: {"commit": SHA, "dirty": False})
    monkeypatch.setattr(rp, "check_visual_cache", lambda d: ({"image_features.npz": "x"}, []))
    original = pb.id_problems
    monkeypatch.setattr(pb, "id_problems", lambda i: original(i, 31, 3))
    pins = {"torch": rp.read_pins(pb.REQUIREMENTS)["assert"]["torch"], "torchvision": "0.26.0+cu130"}
    monkeypatch.setattr(pb, "observed_versions", lambda: {**pins, **pb.read_cache_pins(), "timm": "1.0.31"})
    rp.write_json(tmp_path / "before.json", {**pins, "timm": "1.0.20"})
    monkeypatch.setattr(pb, "N_PROVENANCE", 16)                            # 31 training images here, not 16,540
    b32q = _b32q(tmp_path / "b32q", ids)
    with torch.no_grad():
        clip = MockB32(True).encode_image(pb.load_batch(files, _fake_preprocess, "cpu")).numpy()
    _set_b32q(b32q, clip)
    return SimpleNamespace(weights=weights, ids=ids, files=files, b32q=b32q, clip=clip, args=argparse.Namespace(
        b32q_dir=str(b32q), stimuli_dir=str(stim), out_root=str(tmp_path / "out"),
        commit_sha=SHA, preinstalled_json=str(tmp_path / "before.json"), device="cpu"))


def test_provenance_subset_is_fixed_and_training_only():
    ids = _ids(16540, 200)
    sub = pb.provenance_ids(ids, 64)
    assert len(set(sub)) == 64 and not any("test" in s for s in sub)
    assert sub == pb.provenance_ids(ids[::-1], 64)                         # does not depend on the order of the ids
    assert sub[0] == "stim-train00001" and sub[-1] > "stim-train16000"     # spread over the whole cache
    assert (pb.N_PROVENANCE, pb.MIN_PROVENANCE_COSINE) == (64, 0.9999)
    with pytest.raises(pb.CacheBuildError, match="only 10 training ids"):
        pb.provenance_ids(_ids(10, 2), 64)


def test_b32q_provenance(build_inputs, monkeypatch, capsys):
    b, calls = build_inputs, []

    def check(ids=None, **kw):
        return pb.b32q_provenance(_fake_open_clip(calls, weights=b.weights, **kw), ids or b.ids, b.files, b.b32q, "cpu")

    res = check()                                                          # pass
    assert res["pass"] and res["n"] == 16 and res["cosine_min"] > 0.999999 and res["n_below_threshold"] == 0
    assert calls == [("download", "openai"), ("create", "ViT-B-32", "openai", "fp32", True)]
    assert res["model"]["clip_force_quick_gelu"] is True and res["model"]["weights"]["sha256"]
    assert re.search(r"cosine min 1\.0+, median 1\.0+, max 1\.0+", capsys.readouterr().out)

    train = [i for i, s in enumerate(b.ids) if "train" in s]
    shuffled = b.clip.copy()
    shuffled[train] = np.roll(b.clip[train], 1, axis=0)
    _set_b32q(b.b32q, shuffled)
    with pytest.raises(pb.CacheBuildError, match="16 of 16 images are below"):        # every row is another image's
        check()
    assert "cosine min" in capsys.readouterr().out                         # logged before it stops

    for value in (b.clip[b.ids.index("stim-train00002")], np.nan):         # one bad row is enough: every image counts
        one = b.clip.copy()
        one[b.ids.index("stim-train00001")] = value
        _set_b32q(b.b32q, one)
        with pytest.raises(pb.CacheBuildError, match="1 of 16 images .*stim-train00001"):
            check()

    with torch.no_grad():
        other = MockB32(False).encode_image(pb.load_batch(b.files, _fake_preprocess, "cpu")).numpy()
    _set_b32q(b.b32q, other)                                               # a cache built without QuickGELU
    with pytest.raises(pb.CacheBuildError, match="below cosine"):
        check()
    _set_b32q(b.b32q, b.clip)
    with pytest.raises(pb.CacheBuildError, match="QuickGELU"):             # the flag had no effect
        check(quick_works=False)

    calls.clear()                                                          # these stop before any download
    with pytest.raises(pb.CacheBuildError, match="row order"):
        check(ids=[b.ids[1], b.ids[0], *b.ids[2:]])
    _set_b32q(b.b32q, b.clip, clip_force_quick_gelu=False)
    with pytest.raises(pb.CacheBuildError, match="clip_force_quick_gelu=False"):
        check()
    _set_b32q(b.b32q, b.clip.astype(np.float16))
    with pytest.raises(pb.CacheBuildError, match="float16"):
        check()
    _set_b32q(b.b32q, b.clip)
    meta = b.b32q / "image_metadata.csv"
    lines = meta.read_bytes().split(b"\r\n")
    meta.write_bytes(b"\r\n".join([lines[0], lines[2], lines[1], *lines[3:]]))        # rows moved: vector_id shows it
    with pytest.raises(pb.CacheBuildError, match="vector_id is not the row number in 2 rows"):
        check(ids=pb.read_stimulus_ids(meta))
    assert calls == []


def test_build_stops_on_failed_provenance_before_vit_h14(build_inputs, monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "open_clip", _fake_open_clip(calls, weights=build_inputs.weights))
    _set_b32q(build_inputs.b32q, np.roll(build_inputs.clip, 1, axis=0))
    with pytest.raises(pb.CacheBuildError, match="b32q provenance failed"):
        pb.build(build_inputs.args)
    assert not any("ViT-H-14" in c for c in calls)
    assert not any((Path(build_inputs.args.out_root) / n).exists() for n in pb.CACHES)


def test_build_end_to_end_with_a_fake_open_clip(build_inputs, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setitem(sys.modules, "open_clip", _fake_open_clip(calls, weights=build_inputs.weights))
    a = build_inputs.args
    hashes = pb.build(a)
    assert calls == [("download", "openai"), ("create", "ViT-B-32", "openai", "fp32", True), "empty_cache",
                     ("download", "laion2b_s32b_b79k"), ("create", "ViT-H-14", "laion2b_s32b_b79k", "fp32", False)]
    out, b32q = Path(a.out_root), Path(a.b32q_dir)
    for name, spec in pb.CACHES.items():
        assert pb.cache_dir_problems(out / name, name, b32q) == []
        assert hashes[name] == {fn: rp.sha256_file(out / name / fn) for fn in pb.CACHE_FILES}
        info = rp.read_json(out / name / "cache_info.json")
        assert info["git_dirty"] is False and info["timm_version"] == "1.0.31" and info["versions_before_pip"]["timm"] == "1.0.20"
        assert info["b32q_provenance"]["pass"] and info["b32q_provenance"]["n"] == 16
        assert info["quick_gelu"] == {"ViT-B-32 (openai, b32q identity check only)": True,
                                      "ViT-H-14 (laion2b_s32b_b79k, V1 and V2)": False}
        assert info["activation_modules"] == {"quick_gelu_modules": 0, "visual_gelu_modules": 32}
        assert info["code_commit"] == SHA and info["config_id"] == spec["config_id"] and info["indexing_guard"]["pass"]
        assert info["weights"]["sha256"] == hashlib.sha256(b"weights").hexdigest()
        assert info["weights"]["hf_revision"] == "rev123" and info["versions"]["open_clip_torch"] == "4.3.0"
        assert info["diagnostics"]["n"] == 31 and info["normalization"].startswith("none")
    assert rp.read_json(out / "h14b11mean/cache_info.json")["block_number"] == 11
    img = pd.read_csv(out / "h14final/image_sha256.csv")
    assert list(img["stimulus_id"]) == build_inputs.ids and img["file"].str.contains("images").all()
    assert img["sha256"][0] == rp.sha256_file(Path(a.stimuli_dir) / img["file"][0])
    assert not (out / "image_sha256.csv").exists()
    printed = capsys.readouterr().out
    assert all(h in printed for files in hashes.values() for h in files.values())
    assert "timm 1.0.31 (before the open_clip install: 1.0.20)" in printed and f"code commit {SHA}, git_dirty False" in printed
    with pytest.raises(pb.CacheBuildError, match="never overwritten"):
        pb.build(a)


class _OldAPI(MockCLIP):
    def forward_intermediates(self, image=None, image_indices=None, **kwargs):
        raise AssertionError("must not be called")


def test_build_stops_before_any_download(build_inputs, monkeypatch, capsys):
    calls = []
    monkeypatch.setitem(sys.modules, "open_clip", _fake_open_clip(calls, _OldAPI))
    with pytest.raises(pb.CacheBuildError, match="no argument"):                      # signature
        pb.build(build_inputs.args)
    monkeypatch.setitem(sys.modules, "open_clip", _fake_open_clip(calls))
    next((Path(build_inputs.args.stimuli_dir) / "test_images/c0").iterdir()).unlink()
    with pytest.raises(pb.CacheBuildError, match="no image file"):                    # a missing image
        pb.build(build_inputs.args)
    monkeypatch.setattr(pb, "observed_versions", lambda: {"torch": "2.12.0", "torchvision": "0.27.0", "open_clip_torch": "4.3.0"})
    with pytest.raises(pb.CacheBuildError, match="torch 2.12.0"):                     # versions
        pb.build(build_inputs.args)
    build_inputs.args.commit_sha = "b" * 40
    with pytest.raises(pb.CacheBuildError, match="HEAD is"):                          # code
        pb.build(build_inputs.args)
    assert calls == [] and not any((Path(build_inputs.args.out_root) / n).exists() for n in pb.CACHES)
    assert pb.code_problems({"commit": SHA, "dirty": True}, SHA) == ["the git tree is not clean"]
    assert any("40-character" in p for p in pb.code_problems({"commit": "abc1234", "dirty": False}, "abc1234"))


# ==============================================================================================================
# Pins, plan and TBD hashes
# ==============================================================================================================
def test_requirements():
    p4, p5 = rp.read_pins(), r5.read_pins()
    assert p5["assert"] == p4["assert"] and p5["install"] == p4["install"]           # subject runs: identical to Phase 4
    assert pb.read_cache_pins() == {"open_clip_torch": "4.3.0"}
    cons = pb.cache_constraints_text("0.26.0+cu130").splitlines()
    assert "torch==2.11.0+cu130" in cons and "torchvision==0.26.0+cu130" in cons and "numpy==2.1.3" in cons
    assert not any(c.startswith(("open_clip", "timm", "python", "gpu")) for c in cons)
    phase4 = {n: v for n, v in p4["assert"].items() if n not in ("python", "cuda", "gpu")}
    assert set(phase4) == {"torch", *rp.PACKAGE_PINS}                      # every package Phase 4 asserts is constrained
    assert cons == [*(f"{n}=={v}" for n, v in phase4.items()), "torchvision==0.26.0+cu130"]
    assert "timm" not in p5["install"] and "timm" not in p5["assert"]      # its upgrade is the cache notebook's only
    with pytest.raises(pb.CacheBuildError, match="torchvision"):
        pb.cache_constraints_text(None)
    good = {"torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130", "open_clip_torch": "4.3.0"}
    assert pb.version_problems(good, {"torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130"}) == []
    assert pb.version_problems(good, {"torch": "2.11.0+cu130", "torchvision": "0.25.0+cu130"})
    assert pb.version_problems({**good, "open_clip_torch": "4.2.2"})
    full = {**good, **{p: p4["assert"][p] for p in rp.PACKAGE_PINS}}
    assert pb.version_problems({**full, "timm": "1.0.31"}, {**full, "timm": "1.0.20", "open_clip_torch": None}) == []
    assert pb.version_problems({**full, "torch_geometric": None}, {**full, "torch_geometric": None}) == []
    for p in rp.PACKAGE_PINS:
        assert any(p in x for x in pb.version_problems({**full, p: "0.1"}, full)), p


def _plan():
    if not PLAN.is_file():
        pytest.skip("docs/PHASE5_PLAN.md not present")
    return PLAN.read_text(encoding="utf-8")


def test_plan_section_46_equals_the_code():
    rows = re.findall(r"^\| (`h14final` \(V1\)|`h14b11mean` \(V2\)|both) \| `([\w.]+)` \| `?(TBD|[0-9a-f]{64})`?", _plan(), re.M)
    assert len(rows) == 7
    got = {}
    for who, fn, h in rows:
        for c in (pb.CACHES if who == "both" else [who.split("`")[1]]):
            got.setdefault(c, {})[fn] = h
    assert got == r5.PHASE5_CACHE_SHA256
    for h in rp.phase3_cache_sha256().values():                            # the full b32q hashes are in the plan
        assert h in _plan()
    assert r5.VAL_CONCEPTS_SHA256 in _plan()
    assert rp.read_json(ROOT / "results/phase4/pilot/sub-01/preprocessing_manifest.json")["val_concepts_sha256"] \
        == r5.VAL_CONCEPTS_SHA256


def test_plan_uses_the_top_level_call():
    plan = _plan()
    assert "return_prefix_tokens" not in plan and "model.visual.forward_intermediates" not in plan
    call = re.search(r"model\.forward_intermediates\((.*?)\)\n", plan, re.S).group(1)
    kw = {k.arg: ast.literal_eval(k.value) for k in ast.parse(f"f({call})").body[0].value.keywords if k.arg != "image"}
    assert kw == {"image_indices": [pb.LAYER], **pb.FORWARD_KWARGS}


def test_live_hashes_are_frozen():
    assert r5.unfrozen_hashes() == []
    r5.require_frozen_hashes()
    for cid in ("V1", "V2"):                                               # all four files of each cache are checked
        want = r5.expected_cache_sha256(cid)
        assert set(want) == set(pb.CACHE_FILES) and want["image_metadata.csv"] == rp.phase3_cache_sha256()["image_metadata.csv"]
        assert len(r5.check_cache(ROOT / "no-such-folder", cid)[1]) == 4
    assert len({h for f in r5.PHASE5_CACHE_SHA256.values() for h in f.values()}) == 6      # 2 + 2, and two shared files


def test_tbd_hashes_stop_every_real_run(tmp_path, tbd, capsys):
    common = ["--results-root", str(tmp_path / "res"), "--checkpoint-root", str(tmp_path / "ck")]
    assert r5.main(["--subject", "02", "--config", "V1", "--require-tag", "phase5-go", *common]) == 1
    assert r5.main(["--subject", "01", "--config", "B1", "--pilot", "--require-tag", "phase5-frozen", *common]) == 1
    assert agg5.main(["--phase5-root", str(tmp_path / "res")]) == 1
    assert agg5.main(["--pilot-check", str(tmp_path / "res/pilot")]) == 1
    assert capsys.readouterr().err.count("not filled in yet") == 4
    assert not (tmp_path / "res").exists() and not (tmp_path / "ck").exists()        # nothing was written
    assert r5.main(["--subject", "02", "--config", "V1", "--dry-run", *common]) == 0
    assert r5.main(["--status", *common]) == 0


# ==============================================================================================================
# Config and run wrapper
# ==============================================================================================================
def _cfg(subject, cid, results="/r", ck="/c"):
    return r5.build_phase5_config(subject, cid, processed_dir="/p", embeddings_dir=f"/e/{r5.CACHE_OF[cid]}", raw_root="/raw",
                                  results_dir=results, checkpoint_dir=ck)


@pytest.mark.parametrize("cid", ["V1", "V2", "B1"])
def test_config_is_b1_on_another_cache(cid):
    cfg, diff = _cfg("sub-01", cid)
    assert set(diff) <= set(rp.PATH_KEYS) | {"training.run_name"} and "dataset.embeddings_dir" in diff
    assert cfg["training"]["run_name"] == f"{r5.VARIANTS[cid]}_s42"
    assert cfg["vision"]["features"] == "clip" and cfg["vision"]["image_head"] == "linear"
    assert cfg["eeg_model"]["encoder_type"] == "conformer" and cfg["preprocessing"]["mvnn"]["shrinkage"] == "auto"

    saved = cfg.to_dict()                                                  # as run_training saves it
    saved["vision"]["clip_dim"] = r5.CLIP_DIM[cid]
    saved["eeg_model"]["ch_names"] = list(EXPECTED_63_CHANNELS)
    assert r5.saved_config_problems(saved, cid, "sub-01") == []
    for sec, key, value in (("training", "learning_rate", 3e-4), ("vision", "clip_dim", 768), ("vision", "dinov2_dim", 768),
                            ("vision", "features", "both"), ("training", "run_name", "x"), ("training", "epochs", 1)):
        broken = json.loads(json.dumps(saved))
        broken[sec][key] = value
        assert any(key in p for p in r5.saved_config_problems(broken, cid, "sub-01")), key


def test_only_the_exact_run_names_are_accepted():
    assert r5.RUN_NAMES == {"V1": "V1_h14_final_s42", "V2": "V2_h14_b11mean_s42"}
    assert r5.PILOT_RUN_NAME == "B1_clip_only_s42"
    for cid, variant in r5.VARIANTS.items():                               # the names the Phase 4 helpers build
        assert r5.run_name_of(cid) == rp.run_name_for(variant, r5.SEED)
    for cid in ("V1", "V2", "B1"):
        saved = _cfg("sub-01", cid)[0].to_dict()
        saved["vision"]["clip_dim"], saved["eeg_model"]["ch_names"] = r5.CLIP_DIM[cid], list(EXPECTED_63_CHANNELS)
        for name in ("V1_h14_final_s42", "V2_h14_b11mean_s42", "B1_clip_only_s42", "V1_h14_final_s43", "V1_h14_final",
                     "v1_h14_final_s42", "V1_h14_final_s42 "):
            saved["training"]["run_name"] = name
            assert bool(r5.saved_config_problems(saved, cid, "sub-01")) == (name != r5.run_name_of(cid)), (cid, name)


def test_parse_config():
    assert r5.parse_config("v1") == ("V1", "V1_h14_final") and r5.parse_config("V2_h14_b11mean") == ("V2", "V2_h14_b11mean")
    for bad in ("C0", "V3", ""):
        with pytest.raises(ValueError):
            r5.parse_config(bad)


def _fake_runner(calls, clip_dim=None):
    """What run_training writes, with the cache's clip_dim in the saved config (match_vision_to_cache)."""
    def run(cfg, synthetic):
        name = cfg["training"]["run_name"]
        cid = r5.parse_config(name[:-len("_s42")])[0]
        calls.append((cfg["dataset"]["subject"], name))
        cfg["vision"]["clip_dim"] = clip_dim or r5.CLIP_DIM[cid]
        ck, res = Path(cfg["training"]["checkpoint_dir"]) / name, Path(cfg["retrieval"]["results_dir"]) / name
        ck.mkdir(parents=True)
        res.mkdir(parents=True, exist_ok=True)
        (ck / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        (ck / "best.pt").write_bytes(name.encode())
        (ck / "history.csv").write_text("epoch,val_n_trials\n1,3360\n")
        rp.write_json(res / "test_metrics.json", t4._test_metrics(name, best_epoch=1))
        rp.write_json(res / "provenance.json", {"seeds": {"training_seed": cfg["seed"]}})
        return {"best_score": 0.12, "history": [{"epoch": 1}]}
    return run


def _exec(tmp_path, subject, cid, calls, **kw):
    kw = {"synthetic": True, "allow_dirty": True, "runner": _fake_runner(calls), "embeddings_dir": tmp_path / "emb",
          **kw}
    return r5.execute_run(subject, cid, results_root=tmp_path / "res", checkpoint_root=tmp_path / "ck",
                          processed_dir=tmp_path / "proc", **kw)


def test_execute_run_layout_resume_and_rules(tmp_path, tbd):
    calls = []                                                             # synthetic runs work while hashes are TBD
    assert _exec(tmp_path, "sub-01", "V1", calls)["status"] == "ok"        # sub-01 is a normal subject for V1 and V2
    d = tmp_path / "res/sub-01/V1_h14_final_s42"
    rec = rp.read_json(d / "run_record.json")
    assert rec["clip_dim"] == 1024 and rec["visual_cache"] == "h14final" and rec["best_val_mrr"] == 0.12
    assert _exec(tmp_path, "sub-01", "V1", calls)["status"] == "skipped" and len(calls) == 1
    assert _exec(tmp_path, "sub-01", "B1", calls, pilot=True)["status"] == "ok"
    assert (tmp_path / "res/pilot/sub-01/B1_clip_only_s42").is_dir() and not (tmp_path / "res/sub-01/B1_clip_only_s42").exists()
    grid = r5.status_grid(tmp_path / "res", tmp_path / "ck", ["sub-01", "sub-02"])
    assert grid == {"sub-01": {"V1": "ok", "V2": "missing"}, "sub-02": {"V1": "missing", "V2": "missing"}}
    assert r5.status_grid(tmp_path / "res", tmp_path / "ck", ["sub-01"], pilot=True) == {"sub-01": {"B1": "ok"}}

    for args, kw in ((("sub-01", "B1"), {}), (("sub-01", "V1"), {"pilot": True}), (("sub-02", "B1"), {"pilot": True})):
        with pytest.raises(r5.Phase5Error, match="pilot"):
            _exec(tmp_path, *args, calls, **kw)
    out = _exec(tmp_path, "sub-03", "V2", calls, runner=_fake_runner(calls, clip_dim=512))     # wrong cache width
    assert out["status"] == "failed" and "vision.clip_dim = 512" in out["error"]
    assert not (tmp_path / "res/sub-03/V2_h14_b11mean_s42").exists()


@pytest.fixture
def real_run(tmp_path, monkeypatch, frozen):
    """Everything a real Kaggle run needs, faked; V1's cache files have the section 4.6 hashes."""
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    tags = {"phase5-frozen": SHA, "phase5-go": SHA}
    state = {"commit": SHA, "dirty": False, "tags_at_head": sorted(tags)}
    monkeypatch.setattr(rp, "resolve_tag", tags.get)
    monkeypatch.setattr(rp, "git_state", lambda tag=None: {**state, "tag": tag, "tag_commit": tags.get(tag)})
    monkeypatch.setattr(rp, "observed_environment", t4._pinned_env)
    emb, proc = tmp_path / "emb", tmp_path / "proc"
    emb.mkdir()
    proc.mkdir()
    for fn in frozen["h14final"]:
        (emb / fn).write_bytes(fn.encode())
        frozen["h14final"][fn] = rp.sha256_file(emb / fn)
    for n in prep.processed_names("sub-02", "ses-01"):
        (proc / n).write_bytes(n.encode())
    man = {"subject": "sub-02", "status": "ok", "processed_files": prep.processed_file_records(proc, "sub-02"),
           "val_concepts_sha256": r5.VAL_CONCEPTS_SHA256}
    rp.write_json(tmp_path / "res/sub-02/preprocessing_manifest.json", man)
    return SimpleNamespace(tags=tags, state=state, emb=emb, manifest=tmp_path / "res/sub-02/preprocessing_manifest.json")


def test_real_run_guards(tmp_path, real_run, monkeypatch):
    calls = []

    def go(**kw):
        kw = {"synthetic": False, "allow_dirty": False, "require_tag": "phase5-go", **kw}
        return _exec(tmp_path, "sub-02", "V1", calls, **kw)

    def refused(needle, **kw):
        out = go(**kw)
        assert out["status"] == "failed" and needle in out["error"], out
        assert calls == []

    with pytest.raises(r5.Phase5Error, match="--synthetic"):
        go(allow_dirty=True)
    refused("--require-tag", require_tag=None)
    refused("--require-tag", require_tag="phase5-frozen")                  # subjects run at phase5-go
    real_run.tags["phase5-frozen"] = "b" * 40                              # phase5-go is not on the frozen commit
    refused("phase5-frozen")
    real_run.tags.update({"phase5-frozen": SHA, "phase5-go": None})        # the pilot has not passed yet
    refused("phase5-go")
    real_run.tags["phase5-go"] = SHA
    real_run.state["dirty"] = True
    refused("dirty")
    real_run.state["dirty"] = False
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setattr(rp, "observed_environment", lambda: {**t4._pinned_env(), "kaggle_run_type": "Interactive"})
    refused("committed Kaggle version")
    monkeypatch.setattr(rp, "observed_environment", lambda: {**t4._pinned_env(), "gpu": "Tesla P100-PCIE-16GB"})
    refused("environment mismatch")
    monkeypatch.setattr(rp, "observed_environment", t4._pinned_env)
    image_csv = real_run.emb / "image_sha256.csv"
    image_csv.write_bytes(b"tampered")
    refused("h14final/image_sha256.csv")
    image_csv.write_bytes(b"image_sha256.csv")
    man = rp.read_json(real_run.manifest)
    rp.write_json(real_run.manifest, {**man, "val_concepts_sha256": "0" * 64})
    refused("validation-concept")
    rp.write_json(real_run.manifest, man)
    out = go()
    assert out["status"] == "ok" and out["record"]["git_tag"] == "phase5-go"
    assert out["record"]["visual_feature_cache_sha256"] == r5.PHASE5_CACHE_SHA256["h14final"]


# ==============================================================================================================
# Statistics
# ==============================================================================================================
def test_exact_tests_and_bca_match_scipy():
    from scipy import stats

    rng = np.random.default_rng(3)
    cases = [np.round(rng.normal(1, 2, 10) * 2) / 2 for _ in range(5)]      # multiples of 0.5 pp: ties and zeros
    cases.append(rng.normal(0.5, 1, 10))                                   # no ties, no zeros
    assert sum((c == 0).sum() for c in cases) >= 2
    for d in cases:
        ref = stats.wilcoxon(d, zero_method="pratt", method=stats.PermutationMethod(n_resamples=10_000))
        assert agg5.wilcoxon_pratt(d)["p"] == pytest.approx(ref.pvalue)
        means = np.array([np.mean(d * s) for s in np.array(np.meshgrid(*[[1, -1]] * 10)).reshape(10, -1).T])
        assert agg5.sign_flip_p(d) == pytest.approx(np.mean(np.abs(means) >= abs(d.mean()) - 1e-12))
        lo, hi = agg5.bca_ci(d, 4000)
        ref = stats.bootstrap((d,), np.mean, n_resamples=50_000, method="BCa").confidence_interval
        assert lo == pytest.approx(ref.low, abs=0.12) and hi == pytest.approx(ref.high, abs=0.12)
    assert agg5.wilcoxon_pratt(cases[-1])["p"] == pytest.approx(stats.wilcoxon(cases[-1], method="exact").pvalue)


def test_statistics_edge_cases():
    up = [1.0] * 10
    assert agg5.sign_flip_p(up) == 2 / 1024 == agg5.wilcoxon_pratt(up)["p"]          # the smallest p at n = 10
    assert agg5.sign_flip_p([0.0] * 10) == 1.0 == agg5.wilcoxon_pratt([0.0] * 10)["p"]
    assert all(np.isnan(agg5.bca_ci(up)))
    w = agg5.wilcoxon_pratt([0, 0, 1, -2, 3])                              # Pratt: ranks 3, 4, 5, not 1, 2, 3
    assert (w["w_plus"], w["w_minus"], w["n_zero"]) == (8.0, 4.0, 2)
    assert agg5.bca_ci([1, 2, 3, 4.5]) == agg5.bca_ci([1, 2, 3, 4.5])      # fixed seed
    v = {s: {"V1": 0.1 + 0.2, "V2": 0.3} for s in r5.ALL_SUBJECTS}
    assert agg5.deltas(v, "V2", "V1") == [0.0] * 10                        # float noise is not a difference
    assert (agg5.N_BOOT, agg5.BOOT_SEED) == (20000, 1)
    assert [c[:2] for c in agg5.CONTRASTS] == [("V2", "V1"), ("V1", "B1"), ("V2", "C0")]
    assert [c[2] for c in agg5.CONTRASTS] == ["primary", "secondary", "secondary"]


def test_reading_never_claims_equivalence():
    r = {"contrast": "V2 - V1", "mean_delta": 2.0, "significant_holm_0.05": False}
    assert agg5.reading(r) == "no evidence of a difference"
    assert agg5.reading({**r, "significant_holm_0.05": True}) == "consistent with V2 higher than V1"
    assert "lower" in agg5.reading({**r, "mean_delta": -2.0, "significant_holm_0.05": True})


# ==============================================================================================================
# Aggregator on a fake 10 x 2 matrix, next to the real Phase 4 comparators
# ==============================================================================================================
def _run(root, sub, cid, r1, *, pilot=False, tag="phase5-go", val=0.125):
    """One finished run as run_phase5.py leaves it on Kaggle."""
    subj = root / ("pilot" if pilot else "") / sub
    man = rp.read_json(subj / "preprocessing_manifest.json")
    name, want, h3 = f"{r5.VARIANTS[cid]}_s42", r5.expected_cache_sha256(cid), rp.phase3_hashes()
    cfg = _cfg(sub, cid)[0].to_dict()
    cfg["vision"]["clip_dim"], cfg["eeg_model"]["ch_names"] = r5.CLIP_DIM[cid], list(EXPECTED_63_CHANNELS)
    d = subj / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "history.csv").write_text("epoch,val_n_trials\n1,3360\n")
    tm = t4._test_metrics(name, r1, best_val=val)
    tm["metrics"]["n_trials"] = 16224
    rp.write_json(d / "test_metrics.json", tm)
    rp.write_json(d / "provenance.json", {
        "git_commit": SHA, "git_dirty": False, "seeds": {"training_seed": 42},
        "hashes": {**{k: h3[k] for k in ("eval_retrieval_py", "eval_signal_averaged_py")},
                   "visual_feature_cache": {fn: {"sha256": s} for fn, s in want.items() if fn != "image_sha256.csv"},
                   "dataset_manifests": {r["name"]: {"sha256": r["sha256"]} for r in man["processed_files"]
                                         if r["name"].endswith("_meta.csv")}}})
    rp.write_json(d / "run_record.json", {
        "status": "ok", "subject": sub, "variant": r5.VARIANTS[cid], "config_id": cid, "seed": 42, "run_name": name,
        "git_commit": SHA, "git_dirty": False, "git_tag": tag, "kaggle_run_type": "Batch", "synthetic": False,
        "pilot": pilot, "environment": t4._pinned_env(), "best_pt_sha256": "b" * 64, "visual_feature_cache_sha256": want})


@pytest.fixture
def tree(tmp_path, monkeypatch, frozen):
    monkeypatch.setattr(rp, "resolve_tag", {"phase5-frozen": SHA, "phase5-go": SHA}.get)
    monkeypatch.setattr(agg5, "comparator_problems", lambda: [])           # its own test below needs the tag
    root, rng = tmp_path / "phase5", np.random.default_rng(0)
    rp.write_json(root / "pilot/pilot_report.json", {"pass": True, "sha": SHA})
    for sub in r5.ALL_SUBJECTS:
        rp.write_json(root / sub / "preprocessing_manifest.json", t4._fake_manifest(sub, r5.VAL_CONCEPTS_SHA256))
        base = rng.normal(0.22, 0.03)
        for cid, gain in (("V1", 0.0), ("V2", 0.06)):
            _run(root, sub, cid, round((base + gain + rng.normal(0, 0.01)) * 200) / 200)
    return root


def test_aggregate_pass(tree):
    pytest.importorskip("matplotlib")
    out = tree / "summary"
    assert agg5.main(["--phase5-root", str(tree)]) == 0
    report = (out / "validation_report.txt").read_text()
    assert "STATUS: PASS" in report and "20 expected, 20 present" in report
    master = pd.read_csv(out / "phase5_master_runs.csv")
    assert len(master) == 40 and set(master["config_id"]) == {"C0", "B1", "V1", "V2"}
    p4 = pd.read_csv(agg5.P4_MASTER).set_index(["subject", "config_id"])   # comparators unchanged
    mine = master[master["config_id"].isin(["B1", "C0"])].set_index(["subject", "config_id"])
    for f in agg5.MASTER_FIELDS:
        assert (mine[f] == p4.loc[mine.index, f]).all()
    assert len(pd.read_csv(out / "phase5_repeat_curve.csv")) == 40 * 6

    tests, r1 = pd.read_csv(out / "contrasts.csv"), pd.read_csv(out / "per_subject_sig_avg_r1.csv")
    assert len(tests) == 3 * 12 and (tests["n"] == 10).all() and (tests["df"] == 9).all()
    prim = tests[tests["metric"] == "sig_avg_r1"].set_index("contrast")
    assert list(prim["contrast_role"]) == ["primary", "secondary", "secondary"]
    from scipy import stats
    ref = stats.ttest_rel(r1["V2"], r1["V1"])
    assert prim.loc["V2 - V1", "p"] == pytest.approx(ref.pvalue) and prim.loc["V2 - V1", "t"] == pytest.approx(ref.statistic)
    assert prim.loc["V2 - C0", "mean_delta"] == pytest.approx((r1["V2"] - r1["C0"]).mean())
    for _, block in tests.groupby("metric"):                               # Holm over all three contrasts together
        assert list(block["p_holm"]) == pytest.approx(agg5.agg4.holm(list(block["p"])))
    rob = pd.read_csv(out / "robustness.csv")
    assert len(rob) == 3 and (rob["p_sign_flip_holm"] >= rob["p_sign_flip"]).all() and (rob["bca_resamples"] == 20000).all()
    assert (out / "paired_sig_avg_r1.png").stat().st_size > 5000 and (out / "paired_sig_avg_r1.pdf").is_file()
    assert "equivalence" in (out / "summary.md").read_text()


def _edit(path, fn):
    obj = yaml.safe_load(path.read_text()) if path.suffix == ".yaml" else rp.read_json(path)
    fn(obj)
    path.write_text(yaml.safe_dump(obj) if path.suffix == ".yaml" else json.dumps(obj))


V1, V2 = "V1_h14_final_s42", "V2_h14_b11mean_s42"


@pytest.mark.parametrize("path,edit,needle", [
    (f"sub-03/{V1}/run_record.json", lambda o: o.update(git_tag="phase5-frozen"), "checked out as tag"),
    (f"sub-03/{V1}/run_record.json", lambda o: o.update(git_commit="c" * 40), "run commit"),
    (f"sub-04/{V2}/run_record.json", lambda o: o.update(kaggle_run_type="Interactive"), "Batch"),
    (f"sub-04/{V2}/run_record.json", lambda o: o["environment"].update(gpu="Tesla P100"), "GPU"),
    (f"sub-05/{V2}/run_record.json", lambda o: o["visual_feature_cache_sha256"].update({"image_sha256.csv": "0"}), "section 4.6"),
    (f"sub-05/{V1}/provenance.json", lambda o: o["hashes"]["visual_feature_cache"]["image_features.npz"].update(sha256="0"), "section 4.6"),
    (f"sub-06/{V1}/provenance.json", lambda o: o["hashes"].update(eval_retrieval_py="0"), "eval_retrieval_py"),
    (f"sub-07/{V1}/config.yaml", lambda o: o["training"].update(learning_rate=3e-4), "training.learning_rate"),
    (f"sub-07/{V1}/config.yaml", lambda o: o["vision"].update(clip_dim=1280), "vision.clip_dim"),
    ("sub-08/preprocessing_manifest.json", lambda o: o.update(val_concepts_sha256="0"), "validation-concept"),
    (f"sub-07/{V2}/config.yaml", lambda o: o["training"].update(run_name=V1), "training.run_name"),
    (f"sub-07/{V2}/run_record.json", lambda o: o.update(run_name="V2_h14_b11mean_s43"), "run_name"),
    (f"sub-07/{V2}/run_record.json", lambda o: o.update(config_id="V1"), "config_id='V1'"),
    ("pilot/pilot_report.json", lambda o: o.update({"pass": False}), "pilot_report"),
])
def test_aggregate_refuses_on_integrity_failures(tree, path, edit, needle):
    _edit(tree / path, edit)
    assert agg5.main(["--phase5-root", str(tree)]) == 1
    report = (tree / "summary/validation_report.txt").read_text()
    assert "STATUS: FAIL" in report and needle in report
    assert sorted(p.name for p in (tree / "summary").iterdir()) == ["validation_report.txt"]


def test_aggregate_refuses_any_other_run_folder(tree):
    for name in ("B1_clip_only_s42", "V1_h14_final_s43"):                  # B1 belongs in pilot/ only
        shutil.copytree(tree / "sub-02" / V1, tree / "sub-02" / name)
        assert agg5.main(["--phase5-root", str(tree)]) == 1
        assert f"sub-02: run folders ['{name}'] are not Phase 5A runs" in (tree / "summary/validation_report.txt").read_text()
        shutil.rmtree(tree / "sub-02" / name)
    (tree / "sub-02/.invalid/x").mkdir(parents=True)                       # run_phase5.py's own quarantine folder
    assert agg5.validate(tree, "phase5-frozen")["status"] == "PASS"


def test_aggregate_refuses_an_incomplete_matrix_and_changed_comparators(tree, monkeypatch):
    shutil.rmtree(tree / "sub-09" / V2)
    assert agg5.main(["--phase5-root", str(tree)]) == 2
    assert "sub-09 V2: missing" in (tree / "summary/validation_report.txt").read_text()
    assert not (tree / "summary/contrasts.csv").exists()
    monkeypatch.setattr(agg5, "comparator_problems", lambda: ["phase4_master_runs.csv: changed"])
    assert agg5.main(["--phase5-root", str(tree)]) == 1


def test_comparators_equal_the_phase4_results_tag(tmp_path, monkeypatch):
    if not rp.resolve_tag("phase4-results"):
        pytest.skip("tag phase4-results is not in this clone")
    assert agg5.comparator_problems() == []
    assert len(agg5.comparator_problems("phase4-frozen")) == 2             # the files did not exist at that tag
    master, curve = agg5.load_comparators()
    assert len(master) == 20 and len(curve) == 120


# ==============================================================================================================
# Pilot gate
# ==============================================================================================================
def _pilot(root, r1, val=0.1257):
    meta = {fn: r["sha256"] for fn, r in rp.phase3_hashes()["dataset_manifests"].items()}
    files = [{"name": fn, "size_bytes": 1, "sha256": "0" * 64, "sha256_crlf": s} for fn, s in meta.items()]
    rp.write_json(root / "pilot/sub-01/preprocessing_manifest.json", t4._fake_manifest(
        "sub-01", r5.VAL_CONCEPTS_SHA256, processed_files=files, counts={**agg5.agg4.PILOT_TRIALS, "n_val_concepts": 83}))
    _run(root, "sub-01", "B1", r1, pilot=True, tag="phase5-frozen", val=val)
    return root / "pilot"


def test_pilot_gate(tmp_path, monkeypatch, frozen):
    monkeypatch.setattr(rp, "resolve_tag", {"phase5-frozen": SHA}.get)
    monkeypatch.setattr(agg5, "cache_gate_problems", lambda d: [])
    ok = _pilot(tmp_path / "ok", r1=0.20)                                  # Phase 3 B1 seed 42: 18.5 %, 0.125729
    assert agg5.main(["--pilot-check", str(ok)]) == 0
    rep = rp.read_json(ok / "pilot_report.json")
    assert rep["pass"] is True and rep["sha"] == SHA and len(rep["gates"]) == 8
    assert "git tag -a phase5-go" in (ok / "pilot_report.md").read_text()

    def failed(d):
        assert agg5.main(["--pilot-check", str(d)]) == 1
        assert "phase5-go" not in (d / "pilot_report.md").read_text()
        return " | ".join(g["gate"] for g in rp.read_json(d / "pilot_report.json")["gates"] if not g["pass"])

    assert failed(_pilot(tmp_path / "r1", r1=0.21)).startswith("signal-averaged R@1")          # +2.5 pp
    assert failed(_pilot(tmp_path / "mrr", r1=0.185, val=0.14)).startswith("best validation MRR")
    assert failed(tmp_path / "nothing/pilot")
    monkeypatch.setattr(agg5, "cache_gate_problems", lambda d: ["h14final/image_features.npz: sha256"])
    shutil.rmtree(tmp_path / "ok")
    assert failed(_pilot(tmp_path / "ok", r1=0.20)).startswith("cache gate")


def test_pilot_report_is_written_where_the_aggregator_reads_it(tree, monkeypatch):
    """Notebook -> run_phase5.py --pilot -> --pilot-check -> aggregate: one path, results/phase5/pilot/."""
    (tree / "pilot/pilot_report.json").unlink()
    assert any("pilot_report.json" in f for f in agg5.validate(tree, "phase5-frozen")["failures"])
    monkeypatch.setattr(agg5, "cache_gate_problems", lambda d: [])
    _pilot(tree, r1=0.20)                                                  # the run itself is B1_clip_only_s42
    assert rp.subject_dirs(tree, tree, "sub-01", True)[0] == tree / "pilot/sub-01"
    assert agg5.main(["--pilot-check", str(tree / "pilot")]) == 0
    v = agg5.validate(tree, "phase5-frozen")
    assert v["status"] == "PASS", v["failures"]
    joined = "\n".join(_cells("neurovision_phase5.ipynb"))
    assert 'RESULTS = "/kaggle/working/results/phase5"' in joined and '"--pilot-check", f"{RESULTS}/pilot"' in joined
    assert "os.path.relpath(full, OUT)" in joined                          # the zip keeps results/phase5/pilot/


def test_cache_gate(tmp_path, monkeypatch):
    ids = _ids(10, 2)
    b32q = _b32q(tmp_path / "emb/b32q", ids)
    dirs = {"b32q": b32q, **{n: _write_cache(tmp_path, n, ids, b32q, guard=n == "h14final")[0] for n in pb.CACHES}}
    sha = {n: {p.name: rp.sha256_file(p) for p in d.iterdir()} for n, d in dirs.items()}
    monkeypatch.setattr(r5, "expected_cache_sha256", lambda cid: sha[r5.CACHE_OF[cid]])
    assert agg5.cache_gate_problems(tmp_path / "emb") == ["h14b11mean: cache_info.json has no passed indexing guard"]
    (dirs["h14final"] / "image_sha256.csv").write_text("x")
    assert "h14final/image_sha256.csv" in agg5.cache_gate_problems(tmp_path / "emb")[0]


# ==============================================================================================================
# Notebooks
# ==============================================================================================================
def _cells(name):
    nb = json.loads((ROOT / "kaggle" / name).read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["cells"][0]["cell_type"] == "markdown"
    assert "Save & Run All" in "".join(nb["cells"][0]["source"])
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse(src)                                                     # no shell magics, every cell is Python
    return code


def _consts(src):
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def test_subject_notebook_constants():
    cells = _cells("neurovision_phase5.ipynb")
    c, a, joined = _consts(cells[0]), r5.read_pins()["assert"], "\n".join(cells)
    assert c["GATE"] == {k: a[k] for k in ("python", "torch", "cuda", "gpu")}
    assert c["CONFIG_ORDER"] == list(r5.CONFIG_IDS) and c["PILOT"] is False and c["TIME_LIMIT_H"] == 11.0
    assert (c["FROZEN_TAG"], c["GO_TAG"]) == (r5.FROZEN_TAG, r5.GO_TAG)
    assert c["RESULTS"].endswith("results/phase5") and c["CKPTS"].endswith("checkpoints/phase5")
    assert all(s in rp.ALL_SUBJECTS for s in c["SUBJECTS"])
    assert cells[1].index("KAGGLE_KERNEL_RUN_TYPE") < cells[1].index("import torch")
    assert "open_clip" not in joined and "timm" not in joined              # subject runs never install or import it
    assert "unfrozen_hashes" in cells[3] and cells[3].index("unfrozen_hashes") < cells[3].index('"pip"')


def test_cache_notebook_builds_from_the_step_2_commit():
    cells = _cells("neurovision_phase5_cache.ipynb")
    c, a, joined = _consts(cells[0]), r5.read_pins()["assert"], "\n".join(cells)
    assert c["GATE"] == {k: a[k] for k in ("python", "torch", "cuda", "gpu")}
    assert "CODE_SHA" in c and '"fetch", "--quiet", "--depth", "1", "origin", CODE_SHA' in cells[2]
    assert "ls-remote" not in joined and "FROZEN_TAG" not in joined and "--branch" not in joined
    assert '"--commit-sha", CODE_SHA' in cells[6]                          # logged to cache_info.json by the script
    assert "BEFORE = pb.observed_versions()" in cells[3] and "AFTER['timm']" in cells[3]
    assert cells[3].index("cache_constraints_text") < cells[3].index('"pip", "install"') and '"-c", f"{LOGS}/constraints' in cells[3]
    ns = {"__name__": "nb"}
    exec(cells[0], ns)
    ns["os"] = SimpleNamespace(environ={"KAGGLE_KERNEL_RUN_TYPE": "Batch"})
    ns["CODE_SHA"] = "TBD"
    with pytest.raises(RuntimeError, match="CODE_SHA"):                    # stops before anything is imported or cloned
        exec(cells[1], ns)
    ns["os"].environ["KAGGLE_KERNEL_RUN_TYPE"] = "Interactive"
    with pytest.raises(RuntimeError, match="Interactive"):
        exec(cells[1], ns)


def test_subject_notebook_cache_cell(tmp_path, frozen):
    """Subjects need the V1 and V2 datasets; the pilot also needs b32q, and stops at once if any of the three is missing."""
    cell, dirs = _cells("neurovision_phase5.ipynb")[4], {}
    for cid, name in r5.CACHE_OF.items():
        dirs[cid] = tmp_path / "input" / name
        dirs[cid].mkdir(parents=True)
        for fn in r5.expected_cache_sha256(cid):
            (dirs[cid] / fn).write_bytes(f"{name}/{fn}".encode())
    sha = {cid: {f.name: rp.sha256_file(f) for f in d.iterdir()} for cid, d in dirs.items()}

    def run(pilot, attached):
        ns = {"__name__": "nb"}
        exec(_cells("neurovision_phase5.ipynb")[0], ns)
        ns.update(PILOT=pilot, EMB_ROOT=str(tmp_path / "emb"), rp=rp, r5=SimpleNamespace(
            CACHE_OF=r5.CACHE_OF, expected_cache_sha256=sha.get, check_cache=lambda d, cid: (
                None, [fn for fn, h in sha[cid].items() if rp.sha256_file(Path(d) / fn) != h])), shutil=shutil, Path=Path)
        hits = [str(dirs[c] / "image_features.npz") for c in attached]
        exec(cell.replace("cands = sorted(", "find_under_input = FIND\ncands = sorted("), {**ns, "FIND": lambda *a: hits})

    run(False, ["V1", "V2"])
    run(True, ["B1", "V1", "V2"])
    assert sorted(p.name for p in (tmp_path / "emb").iterdir()) == ["b32q", "h14b11mean", "h14final"]
    for pilot, attached, dataset in ((True, ["B1"], "sainikshithreddy/neurovision-h14final-cache"),
                                     (True, ["V1", "V2"], "neurovision-b32q-cache"),
                                     (False, ["V1"], "sainikshithreddy/neurovision-h14b11mean-cache")):
        with pytest.raises(RuntimeError, match=f"Add Input -> {dataset}"):
            run(pilot, attached)
    (dirs["V1"] / "image_sha256.csv").write_bytes(b"changed")              # every file counts, not only the features
    with pytest.raises(RuntimeError, match="h14final"):
        run(False, ["V1", "V2"])


def _notebook_session(tmp_path, subjects, pilot, fail=()):
    """The subject notebook's restore cell and main loop, against tmp folders, with a fake subprocess.Popen."""
    cells, calls = _cells("neurovision_phase5.ipynb"), []
    ns = {"__name__": "nb"}
    exec(cells[0], ns)
    w = tmp_path / "working"
    ns.update(SUBJECTS=subjects, PILOT=pilot, CONFIGS=["B1"] if pilot else ["V1", "V2"], TAG="t", OUT=str(w),
              RESULTS=str(w / "results/phase5"), CKPTS=str(w / "checkpoints/phase5"), LOGS=str(w / "logs"),
              PROCESSED_ROOT=str(w / "processed"), WORK=str(tmp_path / "nv"), RAW=str(tmp_path / "nv/raw"),
              EMB_ROOT=str(tmp_path / "nv/emb"), PROCESSED_TMP=str(tmp_path / "nv/proc"), REPO=str(ROOT), rp=rp, r5=r5,
              prep=prep, shutil=SimpleNamespace(**{n: getattr(shutil, n) for n in ("rmtree", "copytree", "copyfile")},
                                                disk_usage=lambda p: SimpleNamespace(free=20 * 2**30)),
              subprocess=subprocess, Path=Path, find_under_input=lambda *a, **k: [str(p) for p in tmp_path.glob("input/*/results/phase5")])
    Path(ns["LOGS"]).mkdir(parents=True, exist_ok=True)
    exec(cells[5], ns)

    def popen(cmd, **kw):
        opt = lambda k: cmd[cmd.index(k) + 1] if k in cmd else None   # noqa: E731
        script, sub, cid = Path(cmd[2]).name, opt("--subject"), opt("--config")
        calls.append((script, sub, cid))
        if (script, sub, cid) in fail:
            return SimpleNamespace(stdout=iter([]), wait=lambda: 1)
        if script == "phase4_prepare_subject.py":
            d = Path(opt("--processed-dir"))
            d.mkdir(parents=True, exist_ok=True)
            for n in prep.processed_names(sub, "ses-01"):
                (d / n).write_bytes(n.encode())
            rp.write_json(Path(opt("--manifest-out")), {"status": "ok", "subject": sub,
                                                        "processed_files": prep.processed_file_records(d, sub)})
        else:
            assert opt("--embeddings-dir") == f"{ns['EMB_ROOT']}/{r5.CACHE_OF[cid]}" and ("--pilot" in cmd) == pilot
            r5.execute_run(sub, cid, results_root=Path(opt("--results-root")), checkpoint_root=Path(opt("--checkpoint-root")),
                           processed_dir=Path(opt("--processed-dir")), embeddings_dir=Path(opt("--embeddings-dir")),
                           pilot="--pilot" in cmd, synthetic=True, allow_dirty=True, runner=_fake_runner([]))
        return SimpleNamespace(stdout=iter([]), wait=lambda: 0)

    ns["subprocess"] = SimpleNamespace(Popen=popen, PIPE=-1, STDOUT=-2)
    exec(cells[7], ns)
    return ns, calls, w


def test_subject_notebook_main_loop(tmp_path):
    P, R = "phase4_prepare_subject.py", "run_phase5.py"
    ns, calls, w = _notebook_session(tmp_path, ["sub-01"], pilot=True)
    assert calls == [(P, "sub-01", None), (R, "sub-01", "B1")] and not ns["PROBLEMS"]
    assert (w / "results/phase5/pilot/sub-01/B1_clip_only_s42").is_dir() and not (w / "results/phase5/sub-01").exists()

    ns, calls, w = _notebook_session(tmp_path, ["sub-05", "sub-06"], pilot=False, fail={(R, "sub-06", "V2")})
    assert calls == [(P, "sub-05", None), (R, "sub-05", "V1"), (R, "sub-05", "V2"),
                     (P, "sub-06", None), (R, "sub-06", "V1"), (R, "sub-06", "V2")]
    assert "sub-06 V2: run failed" in ns["PROBLEMS"][0]
    assert not (w / "processed/sub-05").exists() and (w / "processed/sub-06").is_dir()   # kept until its runs are complete
    _, calls, w = _notebook_session(tmp_path, ["sub-05", "sub-06"], pilot=False)         # resume: only what is missing
    assert calls == [(P, "sub-06", None), (R, "sub-06", "V2")] and not (w / "processed/sub-06").exists()


def test_subject_notebook_ignores_processed_data_from_the_pilot(tmp_path):
    prev = tmp_path / "input/pilot-version"
    for f in ("results/phase5/pilot/sub-01/preprocessing_manifest.json", "processed/sub-01/sub-01_ses-01_test_eeg.npy"):
        (prev / f).parent.mkdir(parents=True, exist_ok=True)
        (prev / f).write_text("{}")
    ns, calls, _ = _notebook_session(tmp_path, ["sub-01"], pilot=False)
    assert ns["RESTORED_FROM"] == {} and len(calls) == 3                   # rebuilt: the subject has its own manifest


# ==============================================================================================================
# Slow: 1-epoch synthetic training on 1024-D and 1280-D caches
# ==============================================================================================================
@pytest.mark.slow
@pytest.mark.parametrize("cid,dim", [("V1", 1024), ("V2", 1280)])
def test_synthetic_one_epoch_run_on_a_native_width_cache(tmp_path, monkeypatch, tbd, cid, dim):
    """The real run_training, with image features read back from a cache folder written by the cache script."""
    import src.data.synthetic as syn

    original, name = syn.make_synthetic_alignment_data, r5.CACHE_OF[cid]

    def from_disk(**kw):
        assert kw["clip_dim"] == dim                                       # run_phase5.py asks for the variant's width
        data = original(**{**kw, "n_train_images": 40, "n_test_images": 10})   # small: 1 step of ~100 trials, < 2 GB
        ids = list(data.cache.metadata_df["stimulus_id"])
        b32q, img = _b32q(tmp_path / "b32q", ids), tmp_path / "images.csv"
        img.write_text("")
        pb.write_cache_dir(tmp_path / name, data.cache.clip_feats, b32q, img,
                           {"cache": name, "quick_gelu": pb.QUICK_GELU, "indexing_guard": {"pass": True},
                            "b32q_provenance": PROVENANCE_OK})
        assert pb.cache_dir_problems(tmp_path / name, name, b32q) == []
        data.cache = ImageFeatureCache(tmp_path / name / "image_features.npz", tmp_path / name / "image_metadata.csv")
        return data

    monkeypatch.setattr(syn, "make_synthetic_alignment_data", from_disk)
    t0 = time.time()
    assert r5.main(["--subject", "02", "--config", cid, "--synthetic", "--epochs", "1", "--allow-dirty",
                    "--results-root", str(tmp_path / "res"), "--checkpoint-root", str(tmp_path / "ck")]) == 0
    run = f"{r5.CONFIG_IDS[cid]}_s42"
    rec = rp.read_json(tmp_path / "res/sub-02" / run / "run_record.json")
    assert rec["synthetic"] and rec["epochs_trained"] == 1 and rec["clip_dim"] == dim
    ckpt = torch.load(tmp_path / "ck/sub-02" / run / "best.pt", map_location="cpu", weights_only=False)
    weights = next(v for v in ckpt.values() if isinstance(v, dict) and any(torch.is_tensor(t) for t in v.values()))
    head = [tuple(t.shape) for n, t in weights.items() if n.startswith("image_head.") and t.ndim == 2]
    assert head == [(512, dim)], (head, time.time() - t0)                  # LayerNorm(dim) -> Linear(dim, 512)
