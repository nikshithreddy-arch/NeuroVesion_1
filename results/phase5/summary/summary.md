# Phase 5A summary

Tag `phase5-frozen` = `1c328310cad21da3979f1cc1f6d864252e2f2221`. Seed 42, 10 subjects. B1 and C0 are the Phase 4 runs (sub-01: Phase 3); V1 and V2 are from this phase.

## Mean ± sample SD across subjects

| Config | R@1 (%) | R@5 (%) | R@10 (%) | MRR | Emb-avg R@1 | k=1 R@1 | All-trials R@1 |
|---|---|---|---|---|---|---|---|
| C0: CLIP B/32 + DINOv2 (Phase 4 anchor) | 27.55 ± 3.93 | 59.95 ± 5.74 | 74.55 ± 5.15 | 0.423 ± 0.044 | 24.90 ± 7.58 | 5.55 ± 1.49 | 5.57 ± 1.48 |
| B1: CLIP B/32, final (Phase 4) | 24.55 ± 4.21 | 57.45 ± 6.43 | 72.40 ± 6.83 | 0.397 ± 0.043 | 23.55 ± 5.89 | 5.25 ± 1.47 | 5.23 ± 1.33 |
| V1: CLIP H/14, final | 21.85 ± 5.39 | 52.40 ± 6.81 | 67.60 ± 6.95 | 0.362 ± 0.057 | 21.65 ± 6.39 | 4.76 ± 1.40 | 4.85 ± 1.29 |
| V2: CLIP H/14, block 11 patch mean | 46.00 ± 6.90 | 76.90 ± 5.11 | 88.30 ± 3.47 | 0.598 ± 0.058 | 47.30 ± 5.94 | 8.62 ± 2.43 | 8.74 ± 2.33 |

## Contrasts (two-sided paired t-tests, Holm across the three contrasts within each metric)

| Metric | Contrast | Δ mean | 95% CI | t(df) | p | p Holm | d_z | wins | Reading |
|---|---|---|---|---|---|---|---|---|---|
| sig_avg_r1 (primary) | V2 - V1 (primary) | +24.1500 | [+20.0197, +28.2803] | 13.23 (9) | 3.346e-07 | 1.004e-06 | 4.18 | 10/10 | consistent with V2 higher than V1 |
| sig_avg_r1 (primary) | V1 - B1 (secondary) | -2.7000 | [-6.1150, +0.7150] | -1.79 (9) | 0.1073 | 0.1073 | -0.57 | 3/10 | no evidence of a difference |
| sig_avg_r1 (primary) | V2 - C0 (secondary) | +18.4500 | [+13.8681, +23.0319] | 9.11 (9) | 7.736e-06 | 1.547e-05 | 2.88 | 10/10 | consistent with V2 higher than C0 |
| sig_avg_r5 (secondary) | V2 - V1 (primary) | +24.5000 | [+20.3630, +28.6370] | 13.40 (9) | 2.998e-07 | 8.995e-07 | 4.24 | 10/10 | consistent with V2 higher than V1 |
| sig_avg_r5 (secondary) | V1 - B1 (secondary) | -5.0500 | [-8.1197, -1.9803] | -3.72 (9) | 0.00476 | 0.00476 | -1.18 | 1/10 | consistent with V1 lower than B1 |
| sig_avg_r5 (secondary) | V2 - C0 (secondary) | +16.9500 | [+12.1028, +21.7972] | 7.91 (9) | 2.422e-05 | 4.843e-05 | 2.50 | 10/10 | consistent with V2 higher than C0 |
| sig_avg_r10 (secondary) | V2 - V1 (primary) | +20.7000 | [+17.0987, +24.3013] | 13.00 (9) | 3.876e-07 | 1.163e-06 | 4.11 | 10/10 | consistent with V2 higher than V1 |
| sig_avg_r10 (secondary) | V1 - B1 (secondary) | -4.8000 | [-7.6325, -1.9675] | -3.83 (9) | 0.004006 | 0.004006 | -1.21 | 1/10 | consistent with V1 lower than B1 |
| sig_avg_r10 (secondary) | V2 - C0 (secondary) | +13.7500 | [+10.5188, +16.9812] | 9.63 (9) | 4.909e-06 | 9.817e-06 | 3.04 | 10/10 | consistent with V2 higher than C0 |
| sig_avg_mrr (secondary) | V2 - V1 (primary) | +0.2359 | [+0.1983, +0.2735] | 14.19 (9) | 1.824e-07 | 5.471e-07 | 4.49 | 10/10 | consistent with V2 higher than V1 |
| sig_avg_mrr (secondary) | V1 - B1 (secondary) | -0.0347 | [-0.0625, -0.0068] | -2.82 (9) | 0.0201 | 0.0201 | -0.89 | 3/10 | consistent with V1 lower than B1 |
| sig_avg_mrr (secondary) | V2 - C0 (secondary) | +0.1753 | [+0.1347, +0.2159] | 9.77 (9) | 4.339e-06 | 8.679e-06 | 3.09 | 10/10 | consistent with V2 higher than C0 |
| emb_avg_e2i_r1 (secondary) | V2 - V1 (primary) | +25.6500 | [+21.9404, +29.3596] | 15.64 (9) | 7.837e-08 | 2.351e-07 | 4.95 | 10/10 | consistent with V2 higher than V1 |
| emb_avg_e2i_r1 (secondary) | V1 - B1 (secondary) | -1.9000 | [-3.8210, +0.0210] | -2.24 (9) | 0.05206 | 0.05206 | -0.71 | 2/10 | no evidence of a difference |
| emb_avg_e2i_r1 (secondary) | V2 - C0 (secondary) | +22.4000 | [+17.8858, +26.9142] | 11.22 (9) | 1.357e-06 | 2.714e-06 | 3.55 | 10/10 | consistent with V2 higher than C0 |
| one_repeat_k1_r1 (secondary) | V2 - V1 (primary) | +3.8600 | [+2.9865, +4.7335] | 10.00 (9) | 3.589e-06 | 1.077e-05 | 3.16 | 10/10 | consistent with V2 higher than V1 |
| one_repeat_k1_r1 (secondary) | V1 - B1 (secondary) | -0.4850 | [-0.6635, -0.3065] | -6.15 (9) | 0.0001693 | 0.0001693 | -1.94 | 0/10 | consistent with V1 lower than B1 |
| one_repeat_k1_r1 (secondary) | V2 - C0 (secondary) | +3.0700 | [+2.3067, +3.8333] | 9.10 (9) | 7.808e-06 | 1.562e-05 | 2.88 | 10/10 | consistent with V2 higher than C0 |
| all_trials_e2i_r1 (secondary) | V2 - V1 (primary) | +3.8948 | [+2.9619, +4.8278] | 9.44 (9) | 5.75e-06 | 1.725e-05 | 2.99 | 10/10 | consistent with V2 higher than V1 |
| all_trials_e2i_r1 (secondary) | V1 - B1 (secondary) | -0.3828 | [-0.6080, -0.1575] | -3.84 (9) | 0.003942 | 0.003942 | -1.22 | 1/10 | consistent with V1 lower than B1 |
| all_trials_e2i_r1 (secondary) | V2 - C0 (secondary) | +3.1700 | [+2.3732, +3.9667] | 9.00 (9) | 8.536e-06 | 1.725e-05 | 2.85 | 10/10 | consistent with V2 higher than C0 |
| curve_r1_k2 (secondary) | V2 - V1 (primary) | +6.7250 | [+4.8506, +8.5994] | 8.12 (9) | 1.972e-05 | 5.917e-05 | 2.57 | 10/10 | consistent with V2 higher than V1 |
| curve_r1_k2 (secondary) | V1 - B1 (secondary) | -0.7100 | [-1.2421, -0.1779] | -3.02 (9) | 0.01451 | 0.01451 | -0.95 | 1/10 | consistent with V1 lower than B1 |
| curve_r1_k2 (secondary) | V2 - C0 (secondary) | +5.4150 | [+3.5626, +7.2674] | 6.61 (9) | 9.78e-05 | 0.0001956 | 2.09 | 10/10 | consistent with V2 higher than C0 |
| curve_r1_k5 (secondary) | V2 - V1 (primary) | +12.7000 | [+9.4577, +15.9423] | 8.86 (9) | 9.697e-06 | 2.909e-05 | 2.80 | 10/10 | consistent with V2 higher than V1 |
| curve_r1_k5 (secondary) | V1 - B1 (secondary) | -0.8350 | [-1.9041, +0.2341] | -1.77 (9) | 0.1111 | 0.1111 | -0.56 | 2/10 | no evidence of a difference |
| curve_r1_k5 (secondary) | V2 - C0 (secondary) | +10.3700 | [+7.6143, +13.1257] | 8.51 (9) | 1.343e-05 | 2.909e-05 | 2.69 | 10/10 | consistent with V2 higher than C0 |
| curve_r1_k10 (secondary) | V2 - V1 (primary) | +16.6200 | [+13.6207, +19.6193] | 12.54 (9) | 5.305e-07 | 1.591e-06 | 3.96 | 10/10 | consistent with V2 higher than V1 |
| curve_r1_k10 (secondary) | V1 - B1 (secondary) | -1.4050 | [-2.8278, +0.0178] | -2.23 (9) | 0.05236 | 0.05236 | -0.71 | 3/10 | no evidence of a difference |
| curve_r1_k10 (secondary) | V2 - C0 (secondary) | +12.9650 | [+9.9961, +15.9339] | 9.88 (9) | 3.961e-06 | 7.922e-06 | 3.12 | 10/10 | consistent with V2 higher than C0 |
| curve_r1_k20 (secondary) | V2 - V1 (primary) | +20.3500 | [+17.2327, +23.4673] | 14.77 (9) | 1.292e-07 | 3.875e-07 | 4.67 | 10/10 | consistent with V2 higher than V1 |
| curve_r1_k20 (secondary) | V1 - B1 (secondary) | -2.2850 | [-3.7642, -0.8058] | -3.49 (9) | 0.006782 | 0.006782 | -1.11 | 2/10 | consistent with V1 lower than B1 |
| curve_r1_k20 (secondary) | V2 - C0 (secondary) | +15.5200 | [+12.0064, +19.0336] | 9.99 (9) | 3.601e-06 | 7.203e-06 | 3.16 | 10/10 | consistent with V2 higher than C0 |
| curve_r1_k40 (secondary) | V2 - V1 (primary) | +22.2650 | [+18.9081, +25.6219] | 15.00 (9) | 1.125e-07 | 3.376e-07 | 4.74 | 10/10 | consistent with V2 higher than V1 |
| curve_r1_k40 (secondary) | V1 - B1 (secondary) | -2.7050 | [-4.8436, -0.5664] | -2.86 (9) | 0.01874 | 0.01874 | -0.90 | 2/10 | consistent with V1 lower than B1 |
| curve_r1_k40 (secondary) | V2 - C0 (secondary) | +17.3850 | [+13.8294, +20.9406] | 11.06 (9) | 1.537e-06 | 3.074e-06 | 3.50 | 10/10 | consistent with V2 higher than C0 |

## Robustness on sig_avg_r1 (secondary)

| Contrast | Δ mean | Sign-flip p (Holm) | Wilcoxon-Pratt p (Holm) | zeros | BCa 95% CI |
|---|---|---|---|---|---|
| V2 - V1 | +24.1500 | 0.001953 (0.005859) | 0.001953 (0.005859) | 0 | [+20.1000, +27.0500] |
| V1 - B1 | -2.7000 | 0.1152 (0.1152) | 0.08984 (0.08984) | 0 | [-5.0500, +0.6500] |
| V2 - C0 | +18.4500 | 0.001953 (0.005859) | 0.001953 (0.005859) | 0 | [+14.9000, +22.5000] |

## Per-subject sig_avg_r1 (%)

| Subject | C0 | B1 | V1 | V2 | V2 − V1 | V1 − B1 | V2 − C0 |
|---|---|---|---|---|---|---|---|
| sub-01 | 27.50 | 18.50 | 22.00 | 49.00 | +27.00 | +3.50 | +21.50 |
| sub-02 | 22.50 | 21.00 | 17.00 | 46.00 | +29.00 | -4.00 | +23.50 |
| sub-03 | 26.00 | 20.50 | 22.50 | 34.50 | +12.00 | +2.00 | +8.50 |
| sub-04 | 30.00 | 26.00 | 22.50 | 46.00 | +23.50 | -3.50 | +16.00 |
| sub-05 | 23.00 | 22.00 | 15.00 | 38.50 | +23.50 | -7.00 | +15.50 |
| sub-06 | 25.00 | 31.00 | 23.50 | 56.00 | +32.50 | -7.50 | +31.00 |
| sub-07 | 30.00 | 25.50 | 21.00 | 49.00 | +28.00 | -4.50 | +19.00 |
| sub-08 | 36.00 | 28.50 | 34.50 | 53.50 | +19.00 | +6.00 | +17.50 |
| sub-09 | 27.50 | 23.00 | 17.00 | 38.50 | +21.50 | -6.00 | +11.00 |
| sub-10 | 28.00 | 29.50 | 23.50 | 49.00 | +25.50 | -6.00 | +21.00 |

V1 − B1 changes backbone scale, pretraining data and activation together; V2 − C0 changes backbone, depth and fusion together. "No evidence of a difference" is not evidence of equivalence.
