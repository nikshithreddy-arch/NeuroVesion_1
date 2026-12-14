# `NOVELTY_AND_RELATED_WORK.md` — Literature Positioning & Novelty Assessment

**Project:** NeuroVision (**Within-subject, concept-held-out, zero-shot image retrieval** on THINGS-EEG2, Subject 01)  
**Baseline State:** `repo_master` `03e24ef` (Phase 1 audit & Option C deployment baseline complete; Phase 3 controlled ablations pending).

---

## 1. Purpose & Core Novelty Position

This document situates NeuroVision within recent EEG-to-image contrastive alignment and visual decoding literature by answering three questions:
1. **What have other researchers already demonstrated?**
2. **What does NeuroVision implement or investigate that is meaningfully different?**
3. **What controlled experiments are necessary before claiming a publishable research contribution?**

### Recommended Novelty Position (Defensible Scope)
NeuroVision does **not** claim that graph attention over EEG electrodes, dual CLIP–DINOv2 visual targets, or contrastive EEG-to-image retrieval is individually novel. Instead, its potential contribution is a **carefully audited, reproducible empirical investigation of how EEG encoder architecture, visual target representation, and trial repeat-aggregation strategy influence within-subject, concept-held-out, zero-shot image retrieval under a clearly specified single-subject protocol**, accompanied by an open, artifact-verified interactive diagnostic pipeline.

Whether this contribution reaches publication sufficiency depends on completing the controlled Phase 3 ablations rather than extrapolating from preliminary single-seed runs.

---

## 2. Related Work Comparison

> **Methodological Note on Literature Comparisons:** Across the EEG-to-image literature, studies vary substantially in subject count (within-subject vs. 10-subject training with per-subject or cross-subject evaluation), test repeat averaging (all-repeat averaging vs. $k$-trial subsets vs. single-trial), preprocessing windows, visual backbones, and gallery construction. Consequently, we distinguish **peer-reviewed publications** from **preprints** and avoid comparing headline Top-1 accuracy figures across papers as if they were evaluated under identical protocols.

### 2.1 Summary Comparison Table

| Work | Venue & Status | Core Method / Representation | Relevance & Relationship to NeuroVision |
|---|---|---|---|
| **NICE / NICE-GA** (*Decoding Natural Images from EEG for Object Recognition*, Song et al., ICLR 2024) | **Peer-reviewed** (ICLR 2024) | Contrastive EEG–image alignment on THINGS-EEG2 using spatial-temporal EEG encoders (both self-attention and graph-attention variants) aligned to frozen CLIP image embeddings with MVNN preprocessing. | Establishes the modern contrastive retrieval formulation on THINGS-EEG2. Notably, NICE reports that graph attention improves subject-dependent results, whereas its subject-independent performance is slightly lower than the NICE baseline—showing that graph attention does not universally improve retrieval and motivating NeuroVision's controlled test of `GATv2` + temporal Conformer vs. depthwise-spatial Conformer. |
| **ATM-S** (*Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion*, Li et al., NeurIPS 2024) | **Peer-reviewed** (NeurIPS 2024) | Adaptive Thinking Mapper (ATM / ATM-S) within a two-stage EEG-to-image decoding and guided-diffusion reconstruction pipeline using spatiotemporal EEG tokenization aligned to pretrained visual embeddings. | While ATM introduces a broader two-stage guided-diffusion reconstruction framework, its ATM-S encoder provides a standard peer-reviewed retrieval benchmark on THINGS-EEG2 and highlights the sensitivity of zero-shot retrieval to spatiotemporal tokenization and contrastive training recipes. |
| **UBP** (*Bridging the Vision-Brain Gap with an Uncertainty-Aware Blur Prior*, Wu et al., CVPR 2025) | **Peer-reviewed** (CVPR 2025) | Introduces an uncertainty-aware image blur prior to reduce the representational mismatch between raw visual stimuli and noisy neural responses during EEG–vision alignment, reporting `50.9%` Top-1 and `79.7%` Top-5 on its 200-way zero-shot retrieval benchmark. | Demonstrates that improving the visual target and alignment objective can yield substantial gains on 200-way zero-shot retrieval—reinforcing that visual target design matters at least as much as EEG encoder architecture. |
| **ECHO-Net** (*Dynamic Convolution and Graph-Coupled Attention for Cross-Subject EEG-Vision Decoding*, BMVC 2025) | **Peer-reviewed** (BMVC 2025) | Combines dynamic temporal convolutions with an EEG-GAT module operating on a **fully connected electrode graph** for multimodal contrastive EEG–vision decoding. | Directly relevant to NeuroVision's `GNNConformerEncoder`. Whereas ECHO-Net employs an EEG-GAT module over a fully connected electrode graph, NeuroVision's `GNNConformer` constructs a sparse 3-D coordinate $k$-nearest-neighbor graph ($k=6$) followed by a 4-layer pre-norm temporal Transformer. This architectural difference is concrete, though insufficient by itself to claim novelty without empirical validation. |
| **Human-Aligned Image Models Improve Visual Decoding from the Brain** | **Peer-reviewed / OpenReview** | Systematically evaluates different visual embedding backbones—including CLIP, DINOv2, and concatenated visual feature ensembles—paired with the NICE EEG encoder for brain-to-image decoding. | Directly establishes that combining CLIP and DINOv2 visual representations has already been explored in EEG decoding. NeuroVision therefore treats `ViT-B-32` + `DINOv2-S/14` concatenation not as a novel fusion invention, but as a target representation requiring controlled three-way isolation (`CLIP` vs. `DINOv2` vs. `fused`) in Phase 3. |
| **DTHA** (2026) | **Preprint** (2026, non-peer-reviewed) | Dual-teacher visual alignment framework using separate CLIP and DINOv2 teacher branches, incorporating multi-blur CLIP targets, shallow DINOv2 features, and adaptive fused retrieval. | Directly challenges any claim that dual CLIP–DINOv2 supervision is novel, though the fusion architectures differ: NeuroVision concatenates frozen `ViT-B/32` (`512`-D) and `DINOv2-ViT-S/14` (`384`-D) features (`896`-D) followed by a single projection head, whereas DTHA maintains separate teacher branches with multi-blur CLIP, shallow DINOv2 features, and adaptive retrieval fusion. |

---

## 3. What NeuroVision Implements & Investigates Differently

Within the boundaries verified in `PHASE1_AUDIT.md` and `RESEARCH_CONTRIBUTION_ASSESSMENT.md`, NeuroVision differentiates itself in four practical and analytical ways:

1. **Explicit Disentanglement of Retrieval Aggregation Regimes:** Many papers report a single headline 200-way accuracy (typically averaged over all $\approx 80$ test repeats per image), obscuring single-trial behavior. NeuroVision systematically separates and logs single-trial ($k=1$), $k$-shot curves ($k \in \{1,2,5,10,20,40\}$), signal-averaged (`i2e`), and embedding-averaged (`e2i`) retrieval under identical checkpoints.
2. **Hybrid 3-D $k$NN `GATv2` + Pre-Norm Temporal Conformer (`GNNConformerEncoder`):** Rather than relying purely on depthwise spatial convolutions (`EEGConformer`) or a fully connected electrode graph (`ECHO-Net`), NeuroVision pairs per-electrode temporal convolutions and a 2-layer `GATv2Conv` over a 3-D BIDS/10-05 $k=6$ electrode graph with a 4-layer pre-norm `TemporalTransformer`.
3. **Concatenated Dual-Backbone Target Projection (`ViT-B/32` + `DINOv2-S/14`):** Investigates whether simple feature concatenation (`896`-D) with a lightweight `LayerNorm + Linear` projection improves within-subject, concept-held-out retrieval over single-backbone targets (`CLIP-only` or `DINOv2-only`).
4. **End-to-End Reproducibility Audit & Interactive Error-Analysis Tooling:** Provides full split/repeat accounting (`66,840` train+val and `16,224` test epochs, `0` concept overlap), SHA-256 artifact verification (`03e24ef`), and a deployed diagnostic interface (`app.py`) exposing per-concept rank tables, nearest-neighbor gallery confusions, and single-trial vs. signal-averaged comparisons.

---

## 4. Required Experiments Before Claiming a Research Contribution (Phase 3 Gate)

Because the individual building blocks (MVNN, Conformers, electrode graph attention, and CLIP+DINOv2 dual targets) already appear in peer-reviewed venues (ICLR 2024, NeurIPS 2024, CVPR 2025, BMVC 2025) or recent preprints (DTHA 2026), **NeuroVision cannot claim architectural or representational novelty on component names alone.**

To address the central research question—*on a concept-held-out THINGS-EEG2 benchmark for Subject 01, how do EEG encoder architecture and visual target representation affect within-subject, concept-held-out, zero-shot image retrieval under single-trial, embedding-averaged, and signal-averaged evaluation?*—Phase 3 must complete the controlled multi-seed ablations specified in `PHASE3_EXPERIMENT_PLAN.md`.