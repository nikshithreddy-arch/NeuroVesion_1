# Phase 3 Controlled Ablation Study — Completion Report

**Status:** Completed. The controlled matrix contains 24 successful runs (8 configurations × 3 training seeds) plus three A3 attempts that failed before epoch 1 because `torch_geometric` was unavailable. The failed attempts are retained in the execution ledger and are not included in result summaries.

This report supersedes the proposed/pending execution status in the Phase 3 planning documents. Those documents are retained as historical audit records.

## 1. Final artifacts

- `results/phase3_final/master_runs.csv`: 24 successful run records and 3 `failed_pre_training` A3 attempts.
- `results/phase3_final/phase3_repeat_curve.csv`: 144 records (8 configurations × 3 seeds × 6 repeat levels); each record is the run-level mean over 10 deterministic draws. Draw-level standard deviations are not contained in this CSV.
- `results/phase3_final/reproducibility_manifest.json`: common provenance reconstructed from the 24 individual `provenance.json` files, with per-run training/split/MVNN/evaluation seeds, best epochs and checkpoint SHA-256 values.

## 2. Dataset and split accounting

The training–validation pool contains 16,540 images from 1,654 concepts (10 images per concept). The fixed 5% concept-level validation split selects `round(0.05 × 1,654) = 83` concepts, corresponding to 830 images; the remaining 1,571 concepts correspond to 15,710 training images. The processed arrays contain 63,480 training trials and 3,360 validation trials. The test set contains 200 images from 200 concepts and 16,224 EEG trials.

## 3. Provenance audit

The 24 uploaded run-level provenance records agree on commit `ea732bfafc8646fbf5601ba0687136676f69a827`, clean Git state, Python `3.13.16`, PyTorch `2.11.0+cu130`, CUDA `13.0`, GPU `Tesla T4`, CUDA availability, determinism flags, both evaluation-script hashes, eight dataset-manifest hashes and all three visual-cache hashes. The CLIP+DINO cache `image_features.npz` SHA-256 is `896fa13e8ce728d619bd4d9dbb90b4218120172532338d746aca037f439915c0`.

The deterministic-algorithms flag is `false`; therefore, fixed seeds and matched execution settings are documented, but bit-for-bit deterministic execution is not claimed. The C0 seed-42 checkpoint SHA-256 was independently recomputed from the uploaded checkpoint binary and matched the recorded value. The other 23 checkpoint SHA-256 values are retained from the supplied execution verification records; their binaries were not included in the uploaded archives, so those 23 hashes were not independently recomputed in this review. The exact runtime `torch_geometric` package version was not recorded and is intentionally not guessed.

## 4. Primary all-repeats signal-averaged results

Values are percentages for Recall@k and dimensionless for MRR; each cell reports mean ± sample standard deviation across the three training seeds on the same Subject 01 test benchmark.

| Configuration | R@1 (%) | R@5 (%) | R@10 (%) | MRR |
|---|---:|---:|---:|---:|
| `C0_conformer_anchor` | 26.50 ± 1.00 | 57.33 ± 3.51 | 71.50 ± 1.00 | 0.4063 ± 0.0116 |
| `D2_mvnn_fixed_005` | 26.33 ± 2.02 | 58.33 ± 0.76 | 72.83 ± 1.61 | 0.4102 ± 0.0156 |
| `A3_gnn_conformer` | 23.50 ± 3.61 | 54.00 ± 4.50 | 66.33 ± 2.75 | 0.3754 ± 0.0362 |
| `B2_dino_only` | 22.50 ± 1.50 | 54.50 ± 0.50 | 69.83 ± 1.76 | 0.3750 ± 0.0075 |
| `B1_clip_only` | 22.17 ± 3.21 | 53.83 ± 3.88 | 69.17 ± 3.21 | 0.3769 ± 0.0259 |
| `A1_eegnet` | 19.67 ± 1.89 | 47.67 ± 5.53 | 63.50 ± 4.33 | 0.3265 ± 0.0280 |
| `D3_no_mvnn` | 18.17 ± 2.52 | 47.83 ± 2.02 | 61.50 ± 2.60 | 0.3193 ± 0.0151 |
| `C2_mlp_head` | 15.83 ± 0.58 | 39.33 ± 2.93 | 52.67 ± 4.51 | 0.2783 ± 0.0128 |

## 5. Secondary evaluation results

| Configuration | Embedding-avg E2I R@1 (%) | One-repeat k=1 R@1 (%) | All-individual-trial R@1 (%) |
|---|---:|---:|---:|
| `C0_conformer_anchor` | 24.50 ± 0.87 | 4.95 ± 0.49 | 5.14 ± 0.38 |
| `D2_mvnn_fixed_005` | 23.67 ± 1.76 | 5.05 ± 0.33 | 5.26 ± 0.33 |
| `A3_gnn_conformer` | 19.50 ± 1.80 | 4.68 ± 0.19 | 5.49 ± 0.31 |
| `B2_dino_only` | 21.33 ± 3.62 | 4.57 ± 0.16 | 4.88 ± 0.20 |
| `B1_clip_only` | 21.50 ± 2.00 | 4.62 ± 0.03 | 4.66 ± 0.22 |
| `A1_eegnet` | 18.17 ± 3.62 | 3.18 ± 0.15 | 3.44 ± 0.12 |
| `D3_no_mvnn` | 16.83 ± 2.75 | 3.18 ± 0.33 | 3.50 ± 0.13 |
| `C2_mlp_head` | 12.50 ± 3.12 | 3.12 ± 0.36 | 3.43 ± 0.40 |

The three columns represent different retrieval protocols and must not be conflated. The one-repeat result is the k=1 point of the signal-averaging curve (10 draws per run); all-individual-trial retrieval evaluates 16,224 trial embeddings individually; embedding averaging encodes first and averages image-level embeddings afterwards.

## 6. C0 repeat-scaling summary

| Repeats k | R@1 (%) | R@5 (%) | MRR |
|---:|---:|---:|---:|
| 1 | 4.95 ± 0.49 | 16.28 ± 0.96 | 0.1221 ± 0.0065 |
| 2 | 7.70 ± 0.13 | 23.30 ± 0.40 | 0.1662 ± 0.0022 |
| 5 | 13.45 ± 0.51 | 35.00 ± 0.31 | 0.2476 ± 0.0044 |
| 10 | 19.15 ± 0.52 | 44.38 ± 0.63 | 0.3176 ± 0.0045 |
| 20 | 22.60 ± 0.41 | 51.15 ± 1.69 | 0.3612 ± 0.0077 |
| 40 | 24.90 ± 0.41 | 55.57 ± 1.89 | 0.3905 ± 0.0097 |

## 7. Interpretation boundaries

- The study is within-subject and limited to Subject 01. Three training seeds estimate seed-level variability, not participant-level variability.
- The 200-image test gallery was inspected in earlier exploratory project phases. It is described as a fixed concept-held-out benchmark; it is not represented as an untouched external holdout.
- The primary all-repeats signal-averaged metric is not single-trial performance.
- Architecture comparisons concern complete encoder families; the results do not isolate the causal contribution of GATv2 alone.
- No statistical-significance, state-of-the-art, cross-subject or unrestricted image-reconstruction claim is made.

## 8. Execution history

Three initial A3 jobs failed at model construction before epoch 1 with `ModuleNotFoundError: torch_geometric`. Installing the missing package at runtime enabled the three successful A3 runs. The exact installed package version was not captured in the logs. All three failures remain in the ledger, and none contributed metrics to the 24-run summary.

