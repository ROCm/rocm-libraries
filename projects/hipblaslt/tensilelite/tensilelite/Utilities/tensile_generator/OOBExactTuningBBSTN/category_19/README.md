# OOB BBS TN exact tuning, category 19: Large batch (gfx1250, BF16 in/out, FP32 compute, TN)

Two variants are provided for this category: `pure` and `fused`. Both hold the same 10 winners: `pure` is the result of the per-problem exact tuning, `fused` is the same winners rebuilt as fused GEMM with `CompactLoopStore` on (not re-tuned).

## pure: pure GEMM, 256 B aligned leading dimensions

Pure GEMM (no Bias / ScaleAlphaVec / activation) with the leading dimensions padded for 256 B alignment (BF16, 2 B per element), RotatingBufferSize 384. The search space differs per size (see its tuning yaml); the sizes re-tuned with the TDM store ([#15133](https://github.com/ROCm/rocm-libraries/pull/15133)) fork `TDMStoreInst`.

- `pure/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yaml of one size, pure GEMM, `Exact: [M, N, batch, K, LDD, LDC, LDA, LDB]` with the leading dimensions below.
- `pure/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

### Results (hipblaslt-bench C++ API, GPU0, pure GEMM, 256 B aligned leading dimensions, tuned winner vs OOB)

Category mean: speedup vs OOB **+196.3%**, vs MAIDAS **42.0% -> 97.0%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P21 | 336x144x2108x7776 | 1388.88 | 2017.00 | 995.00 | +102.7% | 68.9% | 139.6% |
| P22 | 656x736x2147x640 | 650.33 | 2923.50 | 816.50 | +258.1% | 22.2% | 79.6% |
| P23 | 208x2256x2367x192 | 450.34 | 1564.50 | 484.50 | +222.9% | 28.8% | 92.9% |
| P24 | 1488x1568x2773x16 | 929.52 | 8233.00 | 1574.00 | +423.1% | 11.3% | 59.1% |
| P25 | 624x1472x2930x928 | 2644.58 | 5108.00 | 2930.00 | +74.3% | 51.8% | 90.3% |
| P26 | 48x720x3028x208 | 116.22 | 158.29 | 117.71 | +34.5% | 73.4% | 98.7% |
| P27 | 1776x16x4186x784 | 978.63 | 1239.00 | 773.00 | +60.3% | 79.0% | 126.6% |
| P28 | 3120x288x6158x64 | 1187.00 | 5849.50 | 1299.00 | +350.3% | 20.3% | 91.4% |
| P29 | 3840x48x6527x208 | 940.19 | 2232.50 | 896.00 | +149.2% | 42.1% | 104.9% |
| P30 | 160x5488x7242x32 | 1354.00 | 6056.00 | 1564.00 | +287.2% | 22.4% | 86.6% |

### Winner key parameters

`TDMStore1` = `TDMStoreInst: true` (TDM store), `TDMStore0` = buffer store. `TDMFuse1`: every wave loads a slice of A and of B (default: A on even waves, B on odd waves).

| # | size | winner |
|---|---|---|
| P21 | 336x144x2108x7776 | MT192x160x128, AG0, CD2_1, CLS0, MIWT6_5, PAP0, PGR2, PLR1, RAP0, SS1, SVW2, VWA2, VWB1, WG32_4_1, TDMStore1 |
| P22 | 656x736x2147x640 | MT384x192x128, AG0, CD1_1, CLS0, MIWT12_6, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB2, WG32_4_1, TDMStore1, TDMFuse1 |
| P23 | 208x2256x2367x192 | MT208x192x64, AG0, CD1_1, CLS0, MIWT13_6, PAP0, PGR2, PLR1, RAP0, SS0, SVW8, VWA1, VWB2, WG16_4_1, TDMStore1, TDMFuse1 |
| P24 | 1488x1568x2773x16 | MT256x112x32, AG1, CD2_2, CLS0, MIWT4_7, PAP0, PGR0, PLR0, RAP0, SS1, SVW4, VWA4, VWB1, WG64_2_1, TDMStore0 |
| P25 | 624x1472x2930x928 | MT208x256x128, AG0, CD1_2, CLS0, MIWT13_4, PAP0, PGR2, PLR1, RAP0, SS0, SVW8, VWA1, VWB4, WG16_8_1, TDMStore1 |
| P26 | 48x720x3028x208 | MT48x192x64, AG0, CD1_4, CLS0, MIWT3_3, PAP0, PGR2, PLR1, RAP0, SS0, SVW8, VWA1, VWB1, WG16_8_1, TDMStore0 |
| P27 | 1776x16x4186x784 | MT128x16x64, AG0, CD1_1, CLS0, MIWT4_1, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB1, WG32_2_1, TDMStore0 |
| P28 | 3120x288x6158x64 | MT256x96x64, AG0, CD1_1, CLS0, MIWT8_6, PAP0, PGR0, PLR0, RAP0, SS1, SVW8, VWA8, VWB2, WG32_2_1, TDMStore1 |
| P29 | 3840x48x6527x208 | MT256x48x64, AG0, CD1_1, CLS0, MIWT4_3, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB1, WG64_2_1, TDMStore1 |
| P30 | 160x5488x7242x32 | MT160x112x32, AG0, CD1_1, CLS0, MIWT5_7, PAP0, PGR2, PLR1, RAP0, SS0, SVW8, VWA1, VWB1, WG32_2_1, TDMStore1 |

## fused: the pure winners as fused GEMM with CompactLoopStore, 256 B aligned leading dimensions

The `pure` winners with the fused ProblemType (Bias (f32) + ScaleAlphaVec, Activation `hipblaslt_all`) and `CompactLoopStore: true`; every other solution parameter is the one of `pure` (table above, with `CLS1`). Same leading dimensions as `pure`.

- `fused/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yamls the winners come from, identical to `pure/tuning/` (pure GEMM search; the fused kernels are not tuned separately).
- `fused/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

### Results (hipblaslt-bench C++ API, GPU0, fused kernel + CompactLoopStore, 256 B aligned leading dimensions, tuned winner vs OOB)

Category mean: speedup vs OOB **+182.4%**, vs MAIDAS **42.2% -> 94.1%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P21 | 336x144x2108x7776 | 1388.88 | 1977.50 | 1006.50 | +96.5% | 70.2% | 138.0% |
| P22 | 656x736x2147x640 | 650.33 | 2940.50 | 890.00 | +230.4% | 22.1% | 73.1% |
| P23 | 208x2256x2367x192 | 450.34 | 1567.00 | 544.50 | +187.8% | 28.7% | 82.7% |
| P24 | 1488x1568x2773x16 | 929.52 | 8209.00 | 1626.00 | +404.9% | 11.3% | 57.2% |
| P25 | 624x1472x2930x928 | 2644.58 | 5028.00 | 2955.00 | +70.2% | 52.6% | 89.5% |
| P26 | 48x720x3028x208 | 116.22 | 158.12 | 111.23 | +42.1% | 73.5% | 104.5% |
| P27 | 1776x16x4186x784 | 978.63 | 1236.33 | 775.33 | +59.5% | 79.2% | 126.2% |
| P28 | 3120x288x6158x64 | 1187.00 | 5853.50 | 1382.50 | +323.4% | 20.3% | 85.9% |
| P29 | 3840x48x6527x208 | 940.19 | 2233.00 | 915.00 | +144.0% | 42.1% | 102.8% |
| P30 | 160x5488x7242x32 | 1354.00 | 6069.00 | 1660.00 | +265.6% | 22.3% | 81.6% |

## Problem sizes and leading dimensions

| # | size (MxNxBatchxK) | LDA | LDB | LDC | LDD |
|---|---|---|---|---|---|
| P21 | 336x144x2108x7776 | 7808 | 7808 | 384 | 384 |
| P22 | 656x736x2147x640 | 640 | 640 | 768 | 768 |
| P23 | 208x2256x2367x192 | 192* | 192* | 208* | 208* |
| P24 | 1488x1568x2773x16 | 16* | 16* | 1536 | 1536 |
| P25 | 624x1472x2930x928 | 1024 | 1024 | 640 | 640 |
| P26 | 48x720x3028x208 | 256 | 256 | 48* | 48* |
| P27 | 1776x16x4186x784 | 896 | 896 | 1792 | 1792 |
| P28 | 3120x288x6158x64 | 64* | 64* | 3200 | 3200 |
| P29 | 3840x48x6527x208 | 256 | 256 | 3840 | 3840 |
| P30 | 160x5488x7242x32 | 32* | 32* | 160* | 160* |

`*`: not a multiple of 256 B.

## Notes

- Build: develop 2174b7c0a59 (includes #15133 TDM store and #16679); measured 2026-12-03 with hipblaslt-bench (C++ API) on GPU0, tuned winner vs OOB baseline.
- The `fused` bench runs the fused kernels on the same problems as `pure` (no bias vector, activation `none`), so it measures the cost of the fused kernel on a pure problem; OOB us is the same OOB solution, measured again in that run.
- The logic files are merged from the per-problem winner logic yamls with TensileMergeLibrary (`tensilelite.merge_library`) of the same build; the ExactLogic keys hold the sizes only (`[M, N, batch, K]`).
