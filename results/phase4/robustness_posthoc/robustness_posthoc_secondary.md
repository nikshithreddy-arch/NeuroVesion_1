# Phase 4 robustness (post hoc, secondary)

These analyses were chosen after the Phase 4 results were known. They do not replace the pre-registered paired t-tests in `../summary/paired_tests.csv`, whose Holm p-values are repeated in the second table column for comparison.

## Primary endpoint R@1, ablation − C0, 10 subjects (post hoc, secondary)

All p-values are two-sided and Holm-corrected over the 7 contrasts. BCa intervals are not corrected.

| Contrast | Pre-registered t-test | Mean Δ (pp) | Sign-flip (1,024 patterns) | Wilcoxon, Pratt | Wilcoxon, zero-drop | Zeros | BCa 95% CI (pp) |
|---|---|---|---|---|---|---|---|
| A1 − C0 | <0.001 | -7.55 | 0.014 | 0.014 | 0.014 | 0 | [-8.85, -5.55] |
| A3 − C0 | 0.951 | -0.10 | 1.000 | 0.910 | 0.945 | 1 | [-3.00, +2.85] |
| B1 − C0 | 0.181 | -3.00 | 0.223 | 0.246 | 0.275 | 0 | [-5.20, +0.05] |
| B2 − C0 | 0.023 | -3.30 | 0.055 | 0.063 | 0.063 | 0 | [-4.60, -1.00] |
| C2 − C0 | <0.001 | -11.35 | 0.014 | 0.014 | 0.014 | 0 | [-13.40, -8.55] |
| D2 − C0 | 0.323 | -1.40 | 0.352 | 0.246 | 0.275 | 1 | [-2.70, +0.90] |
| D3 − C0 | <0.001 | -9.35 | 0.014 | 0.014 | 0.014 | 0 | [-11.90, -7.25] |

A non-significant contrast means no evidence of a difference. With 10 subjects the smallest possible two-sided exact p-value is 2/1,024 = 0.0020, or 0.0137 after Holm over 7 contrasts.

## Seed SD and subject SD (post hoc, secondary)

Phase 3 SD: sub-01, 3 training seeds. Phase 4 SD: 10 subjects, seed 42. The subject SD also contains seed noise, because each subject has one seed. An SD from 3 values is very imprecise, so the ratios are descriptive only.

| Config | R@1 seed SD | R@1 subject SD | Ratio | MRR seed SD | MRR subject SD | Ratio |
|---|---|---|---|---|---|---|
| C0 | 1.00 | 3.93 | 3.9 | 0.012 | 0.044 | 3.8 |
| A1 | 1.89 | 4.20 | 2.2 | 0.028 | 0.053 | 1.9 |
| A3 | 3.61 | 7.50 | 2.1 | 0.036 | 0.077 | 2.1 |
| B1 | 3.21 | 4.21 | 1.3 | 0.026 | 0.043 | 1.7 |
| B2 | 1.50 | 4.42 | 2.9 | 0.008 | 0.047 | 6.2 |
| C2 | 0.58 | 5.87 | 10.2 | 0.013 | 0.066 | 5.2 |
| D2 | 2.02 | 4.66 | 2.3 | 0.016 | 0.044 | 2.8 |
| D3 | 2.52 | 5.12 | 2.0 | 0.015 | 0.056 | 3.7 |

R@5 and R@10 are in the CSV.
