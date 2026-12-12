"""
NeuroVision: EEG-based visual concept retrieval (THINGS-EEG2 zero-shot gallery).

Run from the project root:
    streamlit run app.py

Tabs:
    "Overview"            - plain-language explanation, headline results, comparison with published methods
    "Try it"              - upload a processed EEG epoch (.npy, 63 x 225 @ 250 Hz) and retrieve visual concepts
    "Benchmark explorer"  - pick a THINGS-EEG2 test image, average k trials, see what the model retrieves
    "Insights"            - accuracy vs. trials averaged; rank of every test image; easiest / hardest concepts

Artifacts used (read-only): artifacts/best.pt, artifacts/mvnn_whitening.npz,
artifacts/gallery_features.npz, artifacts/test_metrics_signal_averaged.json
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.inference import pipeline as nv
from src.inference.insights import averaged_whitened_epochs, curve_frame, rank_summary, rank_table
from src.inference.eeg_input import (EEGValidationError, N_CHANNELS, N_SAMPLES, SFREQ, T_START_MS,
                                     load_npy_bytes, validate_eeg)

# ----------------------------------------------------------------- paths
ARTIFACTS = nv.ARTIFACTS
DATA = ROOT / "data"
METRICS_PATH = ARTIFACTS / "test_metrics_signal_averaged.json"
EEG_PATH = DATA / "test_eeg.npy"
LITE_PATH = DATA / "benchmark_lite.npz"
MAPPING_PATH = DATA / "test_trial_image_mapping.csv"
IMAGE_DIR = DATA / "test_images"

st.set_page_config(page_title="NeuroVision", page_icon="🧠", layout="wide")

ASSETS_URL = "https://github.com/nikshithreddy-arch/NeuroVesion_1/releases/download/v1.0-assets/neurovision_assets.zip"
INSIGHTS_CACHE_PATH = ARTIFACTS / "insights_rank_table.csv"


def ensure_runtime_assets() -> None:
    if (ARTIFACTS / "best.pt").exists() and (DATA / "benchmark_lite.npz").exists():
        return
    import urllib.request
    import zipfile
    tmp_zip = ROOT / ".neurovision_assets.zip"
    with st.spinner("First-time setup: downloading NeuroVision runtime assets (~83 MB)..."):
        urllib.request.urlretrieve(ASSETS_URL, tmp_zip)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(ROOT)
        tmp_zip.unlink(missing_ok=True)


ensure_runtime_assets()

st.markdown(
    """
    <style>
    .nv-badge {display:inline-block; padding: 0.15rem 0.6rem; border-radius: 999px;
               font-weight: 700; font-size: 0.85rem; color: white;}
    .nv-ok {background: #16a34a;} .nv-bad {background: #dc2626;} .nv-rank {background: #4b5563;}
    .nv-true {background: #2563eb;}
    .nv-sub {opacity: 0.75; font-size: 0.85rem;}
    .nv-flow {text-align:center; opacity:0.8; font-size:0.9rem; padding:0.4rem 0;}
    .nv-step {border:1px solid rgba(128,128,128,0.25); border-radius:12px; padding:0.9rem 1rem; height:100%;}
    .nv-step .num {font-size:0.75rem; font-weight:700; letter-spacing:0.08em; opacity:0.6;}
    .nv-step .ttl {font-size:1.05rem; font-weight:700; margin:0.15rem 0 0.35rem 0;}
    .nv-step .txt {font-size:0.88rem; opacity:0.85; line-height:1.4;}
    .nv-tag {font-size:0.85rem; opacity:0.75; margin-top:-0.6rem;}
    .block-container {padding-top: 2.2rem;}

    /* ---- bigger tab bar ---- */
    .stTabs [data-baseweb="tab-list"] {gap: 2.2rem; border-bottom: 1px solid #E5E7EB;}
    .stTabs [data-baseweb="tab"] {height: 3.4rem; padding: 0 0.2rem;}
    .stTabs [data-baseweb="tab"] p,
    .stTabs [data-baseweb="tab"] [data-testid="stMarkdownContainer"] p {
        font-size: 1.25rem; font-weight: 600;
    }
    .stTabs [data-baseweb="tab-highlight"] {height: 3px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------- cached loaders (shared pipeline)
@st.cache_resource(show_spinner="Loading NeuroVision model...")
def get_model():
    return nv.load_model()


@st.cache_resource(show_spinner="Loading whitening matrices...")
def get_mvnn():
    return nv.load_mvnn()


@st.cache_resource(show_spinner="Loading gallery embeddings...")
def get_gallery():
    model, _, _ = get_model()
    return nv.load_gallery(model)


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return {}
    data = json.loads(METRICS_PATH.read_text())
    out = dict(data.get("all_repeats", data))
    if "min_repeats" in data:
        out["min_repeats"] = data["min_repeats"]
    return out


@st.cache_data
def load_metrics_raw() -> dict:
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


@st.cache_resource(show_spinner=False)
def get_image_lookup():
    if not IMAGE_DIR.exists():
        return {}
    return {p.name: p for p in IMAGE_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


@st.cache_data(show_spinner=False, max_entries=60, ttl=600)
def load_thumb(path: str, size: int = 384):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    return im


def benchmark_source() -> str | None:
    if EEG_PATH.exists() and MAPPING_PATH.exists() and IMAGE_DIR.exists():
        return "full"
    if LITE_PATH.exists() and IMAGE_DIR.exists():
        return "lite"
    return None


@st.cache_resource(show_spinner="Loading EEG data and mapping...")
def load_benchmark_data(source: str):
    if source == "full":
        eeg = np.load(EEG_PATH, mmap_mode="r")
        mapping = pd.read_csv(MAPPING_PATH)
        missing = {"session", "image_filename", "image_concept"} - set(mapping.columns)
        if missing:
            raise ValueError(f"{MAPPING_PATH.name} is missing columns: {missing}")
        if len(mapping) != len(eeg):
            raise ValueError(f"Row mismatch: {len(mapping)} mapping rows vs {len(eeg)} EEG trials")
        mapping["image_filename"] = mapping["image_filename"].astype(str)
        mapping["session"] = mapping["session"].astype(str)
        gallery_names = list(dict.fromkeys(mapping["image_filename"]))
        reps = {f: np.sort(v) for f, v in mapping.groupby("image_filename").indices.items()}
        concept = mapping.drop_duplicates("image_filename").set_index("image_filename")["image_concept"].to_dict()
        full_counts = {f: len(v) for f, v in reps.items()}
        return eeg, mapping, gallery_names, reps, concept, None, full_counts

    z = np.load(LITE_PATH, allow_pickle=True)
    gallery_names = [str(s) for s in z["names"]]
    concepts = [str(s) for s in z["concepts"]]
    concept = dict(zip(gallery_names, concepts))
    full_counts = {n: int(c) for n, c in zip(gallery_names, z["full_counts"])}
    avg_whitened = {n: z["avg_whitened"][i] for i, n in enumerate(gallery_names)}
    eeg = z["sample_eeg"]
    sample_img = [str(s) for s in z["sample_image"]]
    sample_sess = [str(s) for s in z["sample_session"]]
    mapping = pd.DataFrame({
        "session": sample_sess,
        "image_filename": sample_img,
        "image_concept": [concept[n] for n in sample_img],
    })
    reps = {f: np.sort(v) for f, v in mapping.groupby("image_filename").indices.items()}
    return eeg, mapping, gallery_names, reps, concept, avg_whitened, full_counts


# ----------------------------------------------------------------- plots
def eeg_figure(x: np.ndarray, view: str, channel: int | None) -> go.Figure:
    t = T_START_MS + np.arange(x.shape[1]) * 1000.0 / SFREQ
    fig = go.Figure()
    if view == "Single channel":
        fig.add_trace(go.Scatter(x=t, y=x[channel], mode="lines", name=f"Channel {channel + 1}"))
    elif view == "All channels (butterfly)":
        for ch in range(x.shape[0]):
            fig.add_trace(go.Scattergl(x=t, y=x[ch], mode="lines", line=dict(width=0.8), opacity=0.5,
                                       showlegend=False, hovertemplate=f"ch {ch + 1}<br>%{{x:.0f}} ms: %{{y:.2f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=t, y=x.std(axis=0), mode="lines", line=dict(width=2.5, color="black"),
                                 name="Global field power"))
    else:  # average
        fig.add_trace(go.Scatter(x=t, y=x.mean(axis=0), mode="lines", name="Mean across channels"))
        fig.add_trace(go.Scatter(x=t, y=x.std(axis=0), mode="lines", line=dict(dash="dot"),
                                 name="Global field power (std across channels)"))
    fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="stimulus onset")
    fig.update_layout(title="EEG Signal", height=340, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis_title="Time (ms)", yaxis_title="Amplitude (a.u.)",
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right"))
    return fig


# ================================================================= TAB 1: upload inference
def render_inference_tab():
    st.markdown("Upload a processed EEG epoch and NeuroVision retrieves the visual concepts from its "
                "200-image THINGS gallery whose representation is closest to the EEG representation.")
    st.info("NeuroVision estimates visual concepts associated with the EEG representation. "
            "It does not decode unrestricted thoughts.")

    try:
        model, best_epoch, _ = get_model()
        W, sess_idx = get_mvnn()
        gallery = get_gallery()
    except (nv.ArtifactError, FileNotFoundError) as e:
        st.error(f"{e}. Check the artifacts/ folder.")
        return
    except Exception as e:
        st.error(f"Could not load the NeuroVision model/artifacts: {type(e).__name__}: {e}")
        return

    st.subheader("1 · Upload EEG Signal")
    up = st.file_uploader("Upload EEG Signal", type=["npy"],
                          help=f"Processed epoch, .npy, shape ({N_CHANNELS}, {N_SAMPLES}): 63 channels, 225 samples, "
                               "250 Hz, -0.1 to 0.8 s, baseline-corrected and channel z-scored per trial "
                               "(same format as the THINGS-EEG2 test epochs).")
    c1, c2 = st.columns(2)
    sessions = list(sess_idx)
    session = c1.selectbox("Whitening session", sessions, index=0,
                           help="The MVNN whitening matrix is fitted per recording session. An uploaded epoch has no "
                                "session label, so choose the matrix to apply (ses-01 by default).")
    top_k = c2.slider("Top-K candidates", 1, 10, 5)

    if up is None:
        st.caption("Supported format: .npy · expected single-trial shape (63, 225).")
        return

    raw = up.getvalue()
    try:
        eeg = validate_eeg(load_npy_bytes(raw, up.name))
    except EEGValidationError as e:
        st.error(str(e))
        return
    x = eeg.data

    # ---- EEG information
    st.subheader("2 · EEG information")
    m = st.columns(6)
    m[0].metric("Filename", up.name if len(up.name) < 22 else up.name[:19] + "...")
    m[1].metric("Channels", x.shape[0])
    m[2].metric("Samples", x.shape[1])
    m[3].metric("Sampling rate", f"{SFREQ:.0f} Hz")
    m[4].metric("Duration", f"{eeg.duration_s:.2f} s")
    m[5].metric("Shape", str(tuple(x.shape)))
    notes = ["Sampling rate is fixed by the processed-epoch format (a .npy carries no metadata)."]
    if eeg.transposed:
        notes.append(f"Input shape {eeg.original_shape} was transposed to (channels, samples).")
    if eeg.n_trials_averaged > 1:
        notes.append(f"{eeg.n_trials_averaged} trials in the file were averaged into one epoch.")
    st.caption(" ".join(notes))

    # ---- waveform
    st.subheader("3 · EEG Signal")
    v1, v2 = st.columns([3, 1])
    view = v1.radio("View", ["Average across channels", "Single channel", "All channels (butterfly)"], horizontal=True)
    ch = None
    if view == "Single channel":
        ch = int(v2.number_input("Channel", 1, N_CHANNELS, 1)) - 1
    st.plotly_chart(eeg_figure(x, view, ch), width="stretch")

    # ---- process
    st.markdown("<div class='nv-flow'>EEG Signal ↓ NeuroVision model (MVNN whitening → EEG encoder) ↓ "
                "EEG representation ↓ cosine retrieval over gallery ↓ Top-K predictions</div>",
                unsafe_allow_html=True)
    key = hashlib.sha1(raw).hexdigest() + "|" + session
    if st.button("Process EEG", type="primary"):
        try:
            with st.spinner("Running NeuroVision..."):
                scores, order, whitened = nv.predict_from_eeg(x, model, gallery, W, sess_idx[session])
            st.session_state["result"] = dict(key=key, scores=scores, order=order)
        except Exception as e:
            st.session_state.pop("result", None)
            st.error(f"Inference failed: {type(e).__name__}: {e}")
            return

    res = st.session_state.get("result")
    if not res or res["key"] != key:
        st.caption("Click **Process EEG** to run inference on this signal.")
        return

    # ---- prediction
    scores, order = res["scores"], res["order"]
    images = get_image_lookup()
    st.subheader("NeuroVision Prediction")
    top1 = int(order[0])
    st.markdown(f"**Predicted visual concept (Top-1):** &nbsp; <span style='font-size:1.6rem'>"
                f"{gallery.concept(top1).title()}</span> &nbsp; "
                f"<span class='nv-sub'>retrieval score {scores[top1]:.3f}</span>", unsafe_allow_html=True)

    cols = st.columns(top_k)
    for r, (col, gi) in enumerate(zip(cols, order[:top_k]), start=1):
        gi = int(gi)
        with col:
            if gallery.names[gi] in images:
                st.image(load_thumb(str(images[gallery.names[gi]]), 256), width="stretch")
            st.markdown(f"<span class='nv-badge nv-rank'>#{r}</span> **{gallery.concept(gi).title()}**<br>"
                        f"<span class='nv-sub'>Retrieval score {scores[gi]:.3f}</span>", unsafe_allow_html=True)
    if not images:
        st.caption("Gallery thumbnails unavailable (data/test_images/ not found); concepts are shown by name.")

    st.dataframe(pd.DataFrame({"Rank": range(1, top_k + 1),
                               "Predicted visual concept": [gallery.concept(int(i)).title() for i in order[:top_k]],
                               "Gallery image": [gallery.names[int(i)] for i in order[:top_k]],
                               "Similarity score (cosine)": [round(float(scores[i]), 4) for i in order[:top_k]]}),
                 hide_index=True, width="stretch")
    st.caption(f"Scores are cosine similarities between the EEG and image embeddings, not calibrated probabilities. "
               f"Gallery: {len(gallery.names)} images · checkpoint epoch {best_epoch}. "
               f"The model's benchmark accuracy is modest (see Evaluation tab); a prediction is not evidence of correctness.")


# ================================================================= TAB 2: original benchmark
def _set_target(name: str):
    st.session_state["target_sel"] = name


def _map_sessions(series, sess_idx):
    norm_idx = {str(k).split('/', 1)[-1]: int(v) for k, v in sess_idx.items()}
    norm_idx.update({str(k): int(v) for k, v in sess_idx.items()})
    out = []
    for s in series:
        sv = str(s)
        idx = norm_idx.get(sv, norm_idx.get(sv.split('/', 1)[-1]))
        if idx is None:
            raise KeyError(f'Session {sv!r} not found in MVNN keys {list(sess_idx.keys())}')
        out.append(idx)
    return np.asarray(out, dtype=np.int64)


def render_evaluation_tab():
    src = benchmark_source()
    if src is None:
        st.warning("The Evaluation tab needs either the full THINGS-EEG2 test data in `data/` "
                   "(test_eeg.npy, test_trial_image_mapping.csv, test_images/) or `data/benchmark_lite.npz` "
                   "with `data/test_images/`. Only the stored benchmark metrics are shown.")
    try:
        model, best_epoch, _ = get_model()
        W, sess_idx = get_mvnn()
        gal = get_gallery()
    except Exception as e:
        st.error(f"Could not load the model/artifacts: {type(e).__name__}: {e}")
        return

    m = load_metrics()
    n_gal = len(gal.names)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Recall@1", f"{m.get('recall@1', float('nan')):.1%}")
    k2.metric("Recall@5", f"{m.get('recall@5', float('nan')):.1%}")
    k3.metric("Recall@10", f"{m.get('recall@10', float('nan')):.1%}")
    k4.metric("Median rank", f"{m.get('median_rank', float('nan')):.0f} / {n_gal}")
    k5.metric("Chance Recall@1", f"{1 / n_gal:.1%}")
    n_reps = m.get("min_repeats")
    reps_txt = f"all {n_reps}+" if n_reps else "all available"
    st.caption(f"Benchmark metrics: EEG averaged over {reps_txt} test repeats per image before encoding. "
               f"THINGS-EEG2 subject 01 · checkpoint epoch {best_epoch}.")

    if src is None:
        return
    try:
        eeg, mapping, names, reps, concept, avg_whitened, full_counts = load_benchmark_data(src)
    except Exception as e:
        st.error(f"Could not load benchmark data: {type(e).__name__}: {e}")
        return

    image_lookup = get_image_lookup()
    names = [n for n in names if n in image_lookup]
    pos = {n: i for i, n in enumerate(gal.names)}
    if any(n not in pos for n in names):
        st.error("Benchmark images are not all present in artifacts/gallery_features.npz.")
        return
    idx = np.array([pos[n] for n in names])
    z_gallery = gal.z[idx]
    options = sorted(names, key=lambda f: (str(concept.get(f, "")).lower(), f))
    if st.session_state.get("target_sel") not in options:
        st.session_state["target_sel"] = options[0]

    st.divider()
    with st.expander(f"🖼️ Visual Gallery — select from all {len(options)} candidate test images", expanded=True):
        f1, f2, f3 = st.columns([2, 1.5, 1])
        query = f1.text_input("Filter concepts or filename", placeholder="e.g. sailboat, dog, guitar...", key="gal_search")
        view_mode = f2.radio("View", ["25 per page", "All 200"], horizontal=True, key="gal_view")
        filtered = [f for f in options if query.strip().lower() in f"{concept.get(f, '')} {f}".lower()] if query.strip() else options
        if not filtered:
            st.info("No test images match that filter.")
        else:
            if view_mode == "25 per page":
                per_page = 25
                n_pages = max(1, (len(filtered) + per_page - 1) // per_page)
                page = int(f3.number_input("Page", 1, n_pages, 1, key="gal_page"))
                shown = filtered[(page - 1) * per_page : page * per_page]
                st.caption(f"Showing {len(shown)} of {len(filtered)} images (page {page}/{n_pages}).")
            else:
                shown = filtered
                f3.caption(f"{len(shown)} images")

            with st.container(height=360):
                n_cols = 5
                for start in range(0, len(shown), n_cols):
                    row_imgs = shown[start : start + n_cols]
                    for col, img_name in zip(st.columns(n_cols), row_imgs):
                        lbl = str(concept.get(img_name, img_name))
                        is_sel = (img_name == st.session_state.get("target_sel"))
                        with col:
                            st.image(load_thumb(str(image_lookup[img_name]), 160), width="stretch")
                            st.button(
                                f"✓ {lbl}" if is_sel else lbl,
                                key=f"gal_btn_{img_name}",
                                type="primary" if is_sel else "secondary",
                                on_click=_set_target,
                                args=(img_name,),
                            )

    left_c, right_c = st.columns([1, 2])
    with left_c:
        def _pick_random():
            st.session_state["target_sel"] = str(np.random.choice(names))
        st.button("🎲 Random image", on_click=_pick_random)
        target = st.selectbox("Selected test image (concept)", options, key="target_sel",
                              format_func=lambda f: f"{concept.get(f, '?')}  ·  {f}")
        target_rows = reps[target]
        n_full = full_counts.get(target, len(target_rows))
        mode = st.radio(
            "Mode",
            ["All-Repeats (Exact)", "Signal-Averaged", "Single-Trial"],
            horizontal=True,
        )
        if mode == "All-Repeats (Exact)":
            st.caption(f"Averaging all {n_full} recorded repeats for **{concept.get(target, '?')}** "
                       "(matches headline benchmark metrics).")
        elif mode == "Single-Trial":
            rep_i = st.selectbox(f"Repetition ({len(target_rows)} available)", range(len(target_rows)),
                                 format_func=lambda i: f"#{i + 1}  ·  row {target_rows[i]}  ·  {mapping['session'].iloc[target_rows[i]]}")
            rows = target_rows[[rep_i]]
        else:
            k_max = len(target_rows)
            k = st.slider("Trials averaged (k)", 2, k_max, min(20, k_max))
            seed = st.session_state.setdefault("seed", 0)
            if st.button("🔀 Resample trials"):
                st.session_state["seed"] = seed = seed + 1
            digest = hashlib.sha256(f"{target}|{k}|{seed}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            rows = np.sort(rng.choice(target_rows, size=k, replace=False))
            if src == "lite":
                st.caption("Cloud-lite subset: 4 representative trials (1 per session). "
                           "Use **All-Repeats (Exact)** for the full ~80+ trial average.")
        top_k = st.slider("Top-K candidates", 1, 10, 5, key="bench_topk")

    if mode == "All-Repeats (Exact)":
        if avg_whitened is not None:
            raw = None
            model_input = avg_whitened[target]
        else:
            raw = np.asarray(eeg[target_rows], dtype=np.float32)
            ks = _map_sessions(mapping["session"].values[target_rows], sess_idx)
            model_input = nv.whiten(raw, W, ks).mean(axis=0)
    else:
        raw = np.asarray(eeg[rows], dtype=np.float32)
        ks = _map_sessions(mapping["session"].values[rows], sess_idx)
        whitened = nv.whiten(raw, W, ks)
        model_input = whitened.mean(axis=0)

    scores = nv.retrieve(model_input, z_gallery, model)
    order = np.argsort(-scores)
    true_idx = names.index(target)
    true_rank = int(np.where(order == true_idx)[0][0]) + 1
    top1 = names[order[0]]

    with right_c:
        a, b = st.columns(2)
        with a.container(border=True):
            st.subheader("Ground truth")
            st.image(load_thumb(str(image_lookup[target])), width="stretch")
            st.markdown(f"**{concept.get(target, '?')}**")
        with b.container(border=True):
            st.subheader("Top-1 retrieved")
            st.image(load_thumb(str(image_lookup[top1])), width="stretch")
            badge = "<span class='nv-badge nv-ok'>✓ CORRECT</span>" if top1 == target else "<span class='nv-badge nv-bad'>✗ WRONG</span>"
            st.markdown(f"{badge} **{concept.get(top1, '?')}** · cosine {scores[order[0]]:.3f}  \n"
                        f"<span class='nv-sub'>True image ranked <b>{true_rank} / {len(names)}</b></span>",
                        unsafe_allow_html=True)
            ins = st.session_state.get("insights")
            if ins is not None:
                r_all = int(ins.set_index("image").loc[target, "rank"]) if target in set(ins["image"]) else None
                if r_all is not None:
                    st.markdown(f"<span class='nv-sub'>With <b>all</b> repeats averaged this image ranks "
                                f"<b>{r_all} / {len(names)}</b> (Insights tab).</span>", unsafe_allow_html=True)

    st.subheader(f"Top-{top_k} candidates")
    for r, (col, gi) in enumerate(zip(st.columns(top_k), order[:top_k]), start=1):
        name = names[gi]
        with col:
            st.image(load_thumb(str(image_lookup[name]), 256), width="stretch")
            cls, tag = ("nv-true", " · target") if name == target else ("nv-rank", "")
            st.markdown(f"<span class='nv-badge {cls}'>#{r}{tag}</span> <span class='nv-sub'>{scores[gi]:.3f}</span>"
                        f"<br><span class='nv-sub'>{concept.get(name, '?')}</span>", unsafe_allow_html=True)

    with st.expander("Electrophysiology & MVNN Diagnostics"):
        if raw is not None:
            view = st.radio("Signal", ["Raw scalp EEG", "Whitened EEG (W · x)"], horizontal=True)
            sig = raw.mean(axis=0) if view.startswith("Raw") else model_input
        else:
            st.caption("Showing pre-whitened EEG averaged across all repeats.")
            sig = model_input
        st.plotly_chart(eeg_figure(sig, "All channels (butterfly)", None), width="stretch")


# ================================================================= TAB: overview (demo)
PUBLISHED_SUB01 = [  # 200-way zero-shot top-1 / top-5 on THINGS-EEG2 subject 1 (UBP paper, Table 1)
    ("NICE", 0.132, 0.395), ("ATM-S", 0.256, 0.604), ("UBP", 0.412, 0.705),
]


def render_overview_tab():
    m = load_metrics()
    raw = load_metrics_raw()
    r1, r5 = m.get("recall@1"), m.get("recall@5")
    st.markdown(
        "#### Can a computer tell what you are looking at from your brain waves?\n"
        "A person looks at pictures while **EEG** records the electrical activity on their scalp. NeuroVision learns "
        "to turn a short EEG snippet into the same kind of description a vision model gives the picture, then "
        "picks the matching image out of **200 photos of objects it was never trained on**."
    )
    steps = [
        ("1", "Record", "63 scalp electrodes record 0.9 s of brain activity while an image is on screen "
                        "(THINGS-EEG2 dataset)."),
        ("2", "Clean", "Filter and resample the signal, then whiten it per recording session (MVNN) so noise "
                       "shared across electrodes is removed."),
        ("3", "Encode", "A Conformer neural network (convolutions + attention) turns the EEG into a "
                        "512-number brain embedding."),
        ("4", "Match", "Images are described by CLIP + DINOv2. The closest image embedding is the prediction - "
                       "200 candidates, chance = 0.5 %."),
    ]
    for col, (n, t, txt) in zip(st.columns(4), steps):
        col.markdown(f"<div class='nv-step'><div class='num'>STEP {n}</div><div class='ttl'>{t}</div>"
                     f"<div class='txt'>{txt}</div></div>", unsafe_allow_html=True)

    st.markdown("&nbsp;")
    left, right = st.columns([1, 1.3])
    with left:
        st.markdown("#### Results on unseen images")
        if r1 is not None:
            a, b = st.columns(2)
            a.metric("Correct on 1st guess", f"{r1:.0%}", f"{r1 / 0.005:.0f}x chance", delta_color="off")
            b.metric("Correct within top 5", f"{r5:.0%}", "chance 2.5 %", delta_color="off")
            st.caption(f"EEG averaged over all repeats of each test image (≈{m.get('min_repeats', 80)}), "
                       "THINGS-EEG2 subject 01. A single 0.9 s trial is much harder: see Insights.")
        else:
            st.info("No benchmark metrics found in artifacts/.")
        st.markdown("#### What it can and cannot do")
        st.markdown(
            "- ✅ Recognises *which of 200 known candidate images* best matches a brain response.\n"
            "- ✅ Works on object concepts it never saw during training (zero-shot).\n"
            "- ❌ Does not read free-form thoughts or reconstruct images.\n"
            "- ❌ Trained on one person: it is not expected to work on someone else's EEG."
        )
    with right:
        st.markdown("#### Compared with published methods (same subject, same test set)")
        rows = [("Chance", 0.005)] + [(n, v1) for n, v1, _ in PUBLISHED_SUB01]
        if r1 is not None:
            rows.append(("NeuroVision (this model)", float(r1)))
        rows.sort(key=lambda r: r[1])
        colors = ["#2563eb" if n.startswith("NeuroVision") else "#9ca3af" for n, _ in rows]
        fig = go.Figure(go.Bar(x=[v for _, v in rows], y=[n for n, _ in rows], orientation="h",
                               marker_color=colors, text=[f"{v:.1%}" for _, v in rows], textposition="outside"))
        fig.update_layout(height=300, margin=dict(l=10, r=40, t=10, b=10), xaxis_tickformat=".0%",
                          xaxis_title="Top-1 accuracy (200 images)", xaxis_range=[0, max(v for _, v in rows) * 1.25])
        st.plotly_chart(fig, width="stretch")
        st.caption("Published numbers: subject-1 results reported in 'Bridging the Vision-Brain Gap with an "
                   "Uncertainty-Aware Blur Prior' (arXiv:2503.04207), Table 1. Training details differ between methods.")

    with st.expander("Dataset & model details"):
        st.markdown(
            "- **Data:** THINGS-EEG2, subject 01, 4 sessions. 16,540 training images (4 repeats each) and "
            "200 test images from *different* object concepts (about 80 repeats each). 63 channels, "
            "resampled to 250 Hz, epochs -0.1 to 0.8 s.\n"
            "- **EEG model:** EEG Conformer (temporal + depthwise spatial convolutions, 4 transformer layers), "
            "trained contrastively (InfoNCE) against frozen image features, with EEG augmentation and dropout.\n"
            "- **Image features:** CLIP ViT-B/32 (QuickGELU) + DINOv2 ViT-S/14, combined by a linear projection.\n"
            "- **How it was chosen:** four rounds of controlled experiments (preprocessing, image features, "
            "regularisation, encoder architecture) on Kaggle GPUs; the final recipe was confirmed over 3 random seeds "
            "and selected on held-out *concepts*, never on the test set."
        )
        if raw.get("run_name"):
            st.caption(f"Loaded model: run `{raw.get('run_name')}` · best epoch {raw.get('epoch', '?')} · "
                       + " · ".join(f"{k}={v}" for k, v in (raw.get("switches") or {}).items()))


# ================================================================= TAB: insights
@st.cache_resource(show_spinner=False)
def compute_rank_table(ckpt_mtime: float, src: str):
    """Rank of the true image for every test image (all repeats averaged). Cached per checkpoint."""
    model, _, _ = get_model()
    W, sess_idx = get_mvnn()
    gal = get_gallery()
    eeg, mapping, names, reps, concept, avg_whitened, _ = load_benchmark_data(src)
    lookup = get_image_lookup()
    names = [n for n in names if n in lookup] if lookup else list(names)
    pos = {n: i for i, n in enumerate(gal.names)}
    names = [n for n in names if n in pos]
    z_gallery = gal.z[np.array([pos[n] for n in names])].cpu().numpy()
    if avg_whitened is not None:
        epochs = np.stack([avg_whitened[n] for n in names], axis=0)
    else:
        epochs = averaged_whitened_epochs(eeg, mapping["session"].values, reps, names, W, sess_idx)
    return rank_table(epochs, names, z_gallery, lambda x: nv.embed_eeg_batch(x, model), concept)


def render_insights_tab():
    raw = load_metrics_raw()
    st.markdown("#### More trials, better decoding")
    cf = curve_frame(raw)
    if cf.empty:
        st.info("The metrics file has no k-curve (re-export the model with scripts/export_app_artifacts.py).")
    else:
        fig = go.Figure()
        for name, color in (("recall@1", "#2563eb"), ("recall@5", "#16a34a"), ("recall@10", "#9333ea")):
            d = cf[cf.metric == name].sort_values("k")
            fig.add_trace(go.Scatter(x=d.k, y=d.value, mode="lines+markers", name=name.replace("recall@", "top-"),
                                     line=dict(color=color), hovertemplate="k=%{x}: %{y:.1%}<extra></extra>"))
        fig.add_hline(y=0.005, line_dash="dot", line_color="gray", annotation_text="chance (top-1)")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), xaxis_type="log",
                          xaxis_title="EEG trials averaged per image (log scale)", yaxis_title="accuracy",
                          yaxis_tickformat=".0%", legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Each EEG trial is very noisy; averaging repeats of the same image cancels the noise. "
                   "Points below the last one are averages over random draws of k trials.")

    st.divider()
    st.markdown("#### How every test image fares")
    src = benchmark_source()
    if src is None:
        st.info("Needs data/test_eeg.npy + mapping CSV, or data/benchmark_lite.npz + data/test_images/.")
        return
    if st.session_state.get("insights") is None and INSIGHTS_CACHE_PATH.exists():
        st.session_state["insights"] = pd.read_csv(INSIGHTS_CACHE_PATH)
    if st.session_state.get("insights") is None:
        st.caption("Encodes the averaged EEG of all 200 test images (once per session).")
        if not st.button("Analyse all test images", type="primary"):
            return
        try:
            with st.spinner("Averaging and encoding the EEG of every test image..."):
                st.session_state["insights"] = compute_rank_table(nv.CKPT_PATH.stat().st_mtime, src)
        except Exception as e:
            st.error(f"Could not compute insights: {type(e).__name__}: {e}")
            return
    t = st.session_state["insights"]
    s = rank_summary(t)
    c = st.columns(4)
    c[0].metric("Top-1", f"{s['recall@1']:.1%}")
    c[1].metric("Top-5", f"{s['recall@5']:.1%}")
    c[2].metric("Top-10", f"{s['recall@10']:.1%}")
    c[3].metric("Median rank", f"{s['median_rank']:.0f} / {s['n_images']}")

    hist = go.Figure(go.Histogram(x=t["rank"], xbins=dict(start=0.5, end=s["n_images"] + 0.5, size=5),
                                  marker_color="#2563eb"))
    hist.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), bargap=0.05,
                       xaxis_title="rank of the correct image (1 = first guess)", yaxis_title="test images")
    st.plotly_chart(hist, width="stretch")

    lookup = get_image_lookup()

    def strip(df, label_fn):
        cols = st.columns(len(df))
        for col, (_, r) in zip(cols, df.iterrows()):
            with col:
                if r["image"] in lookup:
                    st.image(load_thumb(str(lookup[r["image"]]), 200), width="stretch")
                st.markdown(label_fn(r), unsafe_allow_html=True)

    n_show = 6
    st.markdown("**Easiest concepts** (correct image ranked first, most confident)")
    strip(t.head(n_show), lambda r: f"<span class='nv-badge nv-ok'>#{r['rank']}</span> {r['concept']}")
    st.markdown("**Hardest concepts** (correct image ranked lowest) and what the model picked instead")
    hard = t.sort_values("rank", ascending=False).head(n_show)
    strip(hard, lambda r: f"<span class='nv-badge nv-bad'>#{r['rank']}</span> {r['concept']}"
                          f"<br><span class='nv-sub'>picked: {r['top1_concept']}</span>")
    with st.expander("Full table"):
        st.dataframe(t, hide_index=True, width="stretch")
        st.download_button("Download CSV", t.to_csv(index=False), "neurovision_test_ranks.csv", "text/csv")


# ================================================================= main
st.title("🧠 NeuroVision")
st.markdown("<div class='nv-tag'>Decoding which image a person is looking at from their EEG · THINGS-EEG2 · "
            "EEG Conformer (Step 3, s42) + CLIP/DINOv2 · MVNN whitening</div>", unsafe_allow_html=True)
tab_over, tab_infer, tab_eval, tab_ins = st.tabs(["Overview", "Try it: upload EEG", "Benchmark explorer", "Insights"])
with tab_over:
    render_overview_tab()
with tab_infer:
    render_inference_tab()
with tab_eval:
    render_evaluation_tab()
with tab_ins:
    render_insights_tab()
