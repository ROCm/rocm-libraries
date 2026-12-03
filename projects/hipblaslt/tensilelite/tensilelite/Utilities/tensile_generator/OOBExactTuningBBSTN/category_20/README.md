# OOB BBS TN exact tuning, category 20: Very large batch (gfx1250, BF16 in/out, FP32 compute, TN)

Two variants are provided for this category: `pure` and `fused`. Both hold the same 10 winners: `pure` is the result of the per-problem exact tuning, `fused` is the same winners rebuilt as fused GEMM with `CompactLoopStore` on (not re-tuned).

## pure: pure GEMM, 256 B aligned leading dimensions

Pure GEMM (no Bias / ScaleAlphaVec / activation) with the leading dimensions padded for 256 B alignment (BF16, 2 B per element), RotatingBufferSize 384. The search space differs per size (see its tuning yaml); the sizes re-tuned with the TDM store ([#15133](https://github.com/ROCm/rocm-libraries/pull/15133)) fork `TDMStoreInst`.

- `pure/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yaml of one size, pure GEMM, `Exact: [M, N, batch, K, LDD, LDC, LDA, LDB]` with the leading dimensions below.
- `pure/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

### Results (hipblaslt-bench C++ API, GPU0, pure GEMM, 256 B aligned leading dimensions, tuned winner vs OOB)

Category mean: speedup vs OOB **+277.1%**, vs MAIDAS **51.8% -> 123.7%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P31 | 1616x224x8398x128 | 1021.03 | 4068.50 | 918.50 | +343.0% | 25.1% | 111.2% |
| P32 | 2768x32x8803x208 | 1066.43 | 1581.67 | 915.00 | +72.9% | 67.4% | 116.5% |
| P33 | 176x144x9760x1120 | 732.88 | 1473.00 | 495.50 | +197.3% | 49.8% | 147.9% |
| P34 | 96x816x13015x576 | 1486.27 | 2246.00 | 1145.00 | +96.2% | 66.2% | 129.8% |
| P35 | 80x96x15029x2736 | 1290.01 | 1013.67 | 880.00 | +15.2% | 127.3% | 146.6% |
| P36 | 384x384x22154x240 | 1374.01 | 4630.00 | 1411.00 | +228.1% | 29.7% | 97.4% |
| P37 | 80x3616x23009x16 | 1452.15 | 5754.00 | 2078.00 | +176.9% | 25.2% | 69.9% |
| P38 | 528x32x28366x384 | 1268.70 | 1746.67 | 865.67 | +101.8% | 72.6% | 146.6% |
| P39 | 4048x16x51732x16 | 2154.55 | 19002.00 | 1259.00 | +1409.3% | 11.3% | 171.1% |
| P40 | 224x128x98666x96 | 1170.81 | 2706.50 | 1175.00 | +130.3% | 43.3% | 99.6% |

### Winner key parameters

`TDMStore1` = `TDMStoreInst: true` (TDM store), `TDMStore0` = buffer store. `TDMFuse1`: every wave loads a slice of A and of B (default: A on even waves, B on odd waves).

| # | size | winner |
|---|---|---|
| P31 | 1616x224x8398x128 | MT128x112x64, AG0, CD1_1, CLS0, MIWT4_7, PAP0, PGR0, PLR0, RAP0, SS1, SVW4, VWA4, VWB1, WG32_2_1, TDMStore1, TDMFuse1 |
| P32 | 2768x32x8803x208 | MT128x32x32, AG0, CD1_1, CLS0, MIWT8_1, PAP0, PGR2, PLR1, RAP0, SS1, SVW8, VWA8, VWB1, WG16_4_1, TDMStore0 |
| P33 | 176x144x9760x1120 | MT176x160x64, AG0, CD1_1, CLS0, MIWT11_5, PAP0, PGR2, PLR1, RAP0, SS0, SVW8, VWA1, VWB1, WG16_4_1, TDMStore1 |
| P34 | 96x816x13015x576 | MT96x144x64, AG0, CD1_1, CLS0, MIWT3_9, PAP0, PGR2, PLR1, RAP0, SS0, SVW8, VWA1, VWB1, WG32_2_1, TDMStore1 |
| P35 | 80x96x15029x2736 | MT80x96x128, AG0, CD1_1, CLS0, MIWT5_3, PAP0, PGR2, PLR1, RAP0, SS1, SVW1, VWA1, VWB1, WG16_4_1, TDMStore0 |
| P36 | 384x384x22154x240 | MT192x192x64, AG0, CD1_1, CLS0, MIWT12_6, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB2, WG16_4_1, TDMStore1 |
| P37 | 80x3616x23009x16 | MT80x192x32, AG0, CD1_1, CLS0, MIWT5_6, PAP0, PGR2, PLR0, RAP0, SS0, SVW8, VWA1, VWB2, WG16_4_1, TDMStore1, TDMFuse1 |
| P38 | 528x32x28366x384 | MT192x32x64, AG1, CD1_1, CLS0, MIWT12_1, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB1, WG16_4_1, TDMStore0 |
| P39 | 4048x16x51732x16 | MT256x16x32, AG0, CD1_1, CLS0, MIWT4_1, PAP0, PGR0, PLR0, RAP0, SS1, SVW4, VWA4, VWB1, WG64_2_1, TDMStore1 |
| P40 | 224x128x98666x96 | MT112x128x64, AG0, CD1_1, CLS0, MIWT7_4, PAP0, PGR2, PLR1, RAP0, SS0, SVW8, VWA1, VWB4, WG16_4_1, TDMStore1 |

## fused: the pure winners as fused GEMM with CompactLoopStore, 256 B aligned leading dimensions

The `pure` winners with the fused ProblemType (Bias (f32) + ScaleAlphaVec, Activation `hipblaslt_all`) and `CompactLoopStore: true`; every other solution parameter is the one of `pure` (table above, with `CLS1`). Same leading dimensions as `pure`.

- `fused/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yamls the winners come from, identical to `pure/tuning/` (pure GEMM search; the fused kernels are not tuned separately).
- `fused/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

### Results (hipblaslt-bench C++ API, GPU0, fused kernel + CompactLoopStore, 256 B aligned leading dimensions, tuned winner vs OOB)

Category mean: speedup vs OOB **+278.9%**, vs MAIDAS **51.9% -> 123.0%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P31 | 1616x224x8398x128 | 1021.03 | 4087.00 | 968.00 | +322.2% | 25.0% | 105.5% |
| P32 | 2768x32x8803x208 | 1066.43 | 1578.33 | 907.67 | +73.9% | 67.6% | 117.5% |
| P33 | 176x144x9760x1120 | 732.88 | 1467.00 | 498.50 | +194.3% | 50.0% | 147.0% |
| P34 | 96x816x13015x576 | 1486.27 | 2245.50 | 1153.50 | +94.7% | 66.2% | 128.8% |
| P35 | 80x96x15029x2736 | 1290.01 | 1008.00 | 880.67 | +14.5% | 128.0% | 146.5% |
| P36 | 384x384x22154x240 | 1374.01 | 4626.00 | 1440.00 | +221.2% | 29.7% | 95.4% |
| P37 | 80x3616x23009x16 | 1452.15 | 5750.00 | 2106.00 | +173.0% | 25.3% | 69.0% |
| P38 | 528x32x28366x384 | 1268.70 | 1746.00 | 870.33 | +100.6% | 72.7% | 145.8% |
| P39 | 4048x16x51732x16 | 2154.55 | 19098.50 | 1217.00 | +1469.3% | 11.3% | 177.0% |
| P40 | 224x128x98666x96 | 1170.81 | 2702.50 | 1198.50 | +125.5% | 43.3% | 97.7% |

## Problem sizes and leading dimensions

| # | size (MxNxBatchxK) | LDA | LDB | LDC | LDD |
|---|---|---|---|---|---|
| P31 | 1616x224x8398x128 | 128 | 128 | 1664 | 1664 |
| P32 | 2768x32x8803x208 | 256 | 256 | 2816 | 2816 |
| P33 | 176x144x9760x1120 | 1152 | 1152 | 176* | 176* |
| P34 | 96x816x13015x576 | 576* | 576* | 96* | 96* |
| P35 | 80x96x15029x2736 | 2816 | 2816 | 80* | 80* |
| P36 | 384x384x22154x240 | 256 | 256 | 384 | 384 |
| P37 | 80x3616x23009x16 | 16* | 16* | 80* | 80* |
| P38 | 528x32x28366x384 | 384 | 384 | 640 | 640 |
| P39 | 4048x16x51732x16 | 16* | 16* | 4096 | 4096 |
| P40 | 224x128x98666x96 | 128 | 128 | 224* | 224* |

`*`: not a multiple of 256 B.

## Notes

- Build: develop 2174b7c0a59 (includes #15133 TDM store and #16679); measured 2026-12-03 with hipblaslt-bench (C++ API) on GPU0, tuned winner vs OOB baseline.
- The `fused` bench runs the fused kernels on the same problems as `pure` (no bias vector, activation `none`), so it measures the cost of the fused kernel on a pure problem; OOB us is the same OOB solution, measured again in that run.
- The logic files are merged from the per-problem winner logic yamls with TensileMergeLibrary (`tensilelite.merge_library`) of the same build; the ExactLogic keys hold the sizes only (`[M, N, batch, K]`).
