# OOB BBS TN exact tuning, category 18: Medium batch (gfx1250, BF16 in/out, FP32 compute, TN)

Two variants are provided for this category: `pure` and `fused`. Both hold the same 10 winners: `pure` is the result of the per-problem exact tuning, `fused` is the same winners rebuilt as fused GEMM with `CompactLoopStore` on (not re-tuned).

## pure: pure GEMM, 256 B aligned leading dimensions

Pure GEMM (no Bias / ScaleAlphaVec / activation) with the leading dimensions padded for 256 B alignment (BF16, 2 B per element), RotatingBufferSize 384. The search space differs per size (see its tuning yaml); the sizes re-tuned with the TDM store ([#15133](https://github.com/ROCm/rocm-libraries/pull/15133)) fork `TDMStoreInst`.

- `pure/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yaml of one size, pure GEMM, `Exact: [M, N, batch, K, LDD, LDC, LDA, LDB]` with the leading dimensions below.
- `pure/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

### Results (hipblaslt-bench C++ API, GPU0, pure GEMM, 256 B aligned leading dimensions, tuned winner vs OOB)

Category mean: speedup vs OOB **+80.7%**, vs MAIDAS **55.5% -> 91.0%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P11 | 320x6240x135x7808 | 1656.75 | 1895.50 | 1650.50 | +14.8% | 87.4% | 100.4% |
| P12 | 2080x4496x184x752 | 1024.48 | 3011.50 | 1384.00 | +117.6% | 34.0% | 74.0% |
| P13 | 448x6464x214x448 | 297.29 | 823.50 | 337.00 | +144.4% | 36.1% | 88.2% |
| P14 | 3248x1248x233x3984 | 2503.24 | 4060.00 | 2937.00 | +38.2% | 61.7% | 85.2% |
| P15 | 5232x1328x283x2272 | 3015.34 | 5739.00 | 3706.00 | +54.9% | 52.5% | 81.4% |
| P16 | 96x1744x353x6960 | 668.28 | 874.50 | 602.00 | +45.3% | 76.4% | 111.0% |
| P17 | 288x1520x355x4816 | 778.54 | 879.33 | 632.67 | +39.0% | 88.5% | 123.1% |
| P18 | 3264x336x373x2496 | 895.84 | 1619.50 | 949.50 | +70.6% | 55.3% | 94.3% |
| P19 | 1120x656x382x512 | 139.01 | 443.29 | 178.43 | +148.4% | 31.4% | 77.9% |
| P20 | 4944x1984x484x672 | 2578.11 | 8033.00 | 3441.00 | +133.4% | 32.1% | 74.9% |

### Winner key parameters

`TDMStore1` = `TDMStoreInst: true` (TDM store), `TDMStore0` = buffer store. `TDMFuse1`: every wave loads a slice of A and of B (default: A on even waves, B on odd waves).

| # | size | winner |
|---|---|---|
| P11 | 320x6240x135x7808 | MT160x256x128, AG0, CD2_2, CLS0, MIWT5_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW1, VWA1, VWB4, WG32_4_1, TDMStore0 |
| P12 | 2080x4496x184x752 | MT320x256x128, AG0, CD1_1, CLS0, MIWT10_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW2, VWA2, VWB4, WG32_4_1, TDMStore1 |
| P13 | 448x6464x214x448 | MT448x192x64, AG0, CD1_1, CLS0, MIWT14_6, PAP0, PGR2, PLR1, RAP0, SS0, SVW8, VWA2, VWB2, WG32_4_1, TDMStore1, TDMFuse1 |
| P14 | 3248x1248x233x3984 | MT256x256x128, AG1, CD1_1, CLS0, MIWT8_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB4, WG32_4_1, TDMStore0 |
| P15 | 5232x1328x283x2272 | MT256x224x128, AG1, CD1_1, CLS0, MIWT8_7, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB1, WG32_4_1, TDMStore0 |
| P16 | 96x1744x353x6960 | MT96x256x128, AG0, CD1_1, CLS0, MIWT3_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW1, VWA1, VWB4, WG32_4_1, TDMStore0 |
| P17 | 288x1520x355x4816 | MT144x256x128, AG0, CD2_2, CLS0, MIWT9_4, PAP0, PGR2, PLR1, RAP0, SS0, SVW8, VWA1, VWB4, WG16_8_1, TDMStore1 |
| P18 | 3264x336x373x2496 | MT256x176x128, AG0, CD1_2, CLS0, MIWT4_11, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB1, WG64_2_1, TDMStore1 |
| P19 | 1120x656x382x512 | MT384x224x128, AG0, CD1_1, CLS0, MIWT12_7, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB1, WG32_4_1, TDMStore1, TDMFuse1 |
| P20 | 4944x1984x484x672 | MT384x224x128, AG0, CD1_1, CLS0, MIWT12_7, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB1, WG32_4_1, TDMStore1 |

## fused: the pure winners as fused GEMM with CompactLoopStore, 256 B aligned leading dimensions

The `pure` winners with the fused ProblemType (Bias (f32) + ScaleAlphaVec, Activation `hipblaslt_all`) and `CompactLoopStore: true`; every other solution parameter is the one of `pure` (table above, with `CLS1`). Same leading dimensions as `pure`.

- `fused/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yamls the winners come from, identical to `pure/tuning/` (pure GEMM search; the fused kernels are not tuned separately).
- `fused/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

### Results (hipblaslt-bench C++ API, GPU0, fused kernel + CompactLoopStore, 256 B aligned leading dimensions, tuned winner vs OOB)

Category mean: speedup vs OOB **+74.6%**, vs MAIDAS **55.7% -> 89.2%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P11 | 320x6240x135x7808 | 1656.75 | 1899.00 | 1660.00 | +14.4% | 87.2% | 99.8% |
| P12 | 2080x4496x184x752 | 1024.48 | 3006.50 | 1407.50 | +113.6% | 34.1% | 72.8% |
| P13 | 448x6464x214x448 | 297.29 | 817.75 | 375.00 | +118.1% | 36.4% | 79.3% |
| P14 | 3248x1248x233x3984 | 2503.24 | 4064.00 | 2891.00 | +40.6% | 61.6% | 86.6% |
| P15 | 5232x1328x283x2272 | 3015.34 | 5704.00 | 3712.00 | +53.7% | 52.9% | 81.2% |
| P16 | 96x1744x353x6960 | 668.28 | 869.00 | 600.50 | +44.7% | 76.9% | 111.3% |
| P17 | 288x1520x355x4816 | 778.54 | 872.67 | 631.00 | +38.3% | 89.2% | 123.4% |
| P18 | 3264x336x373x2496 | 895.84 | 1619.50 | 960.50 | +68.6% | 55.3% | 93.3% |
| P19 | 1120x656x382x512 | 139.01 | 442.00 | 196.86 | +124.5% | 31.5% | 70.6% |
| P20 | 4944x1984x484x672 | 2578.11 | 8028.00 | 3504.00 | +129.1% | 32.1% | 73.6% |

## Problem sizes and leading dimensions

| # | size (MxNxBatchxK) | LDA | LDB | LDC | LDD |
|---|---|---|---|---|---|
| P11 | 320x6240x135x7808 | 7808 | 7808 | 320* | 320* |
| P12 | 2080x4496x184x752 | 768 | 768 | 2176 | 2176 |
| P13 | 448x6464x214x448 | 448* | 448* | 448* | 448* |
| P14 | 3248x1248x233x3984 | 4096 | 4096 | 3328 | 3328 |
| P15 | 5232x1328x283x2272 | 2304 | 2304 | 5248 | 5248 |
| P16 | 96x1744x353x6960 | 7040 | 7040 | 96* | 96* |
| P17 | 288x1520x355x4816 | 4864 | 4864 | 384 | 384 |
| P18 | 3264x336x373x2496 | 2496* | 2496* | 3264* | 3264* |
| P19 | 1120x656x382x512 | 512 | 512 | 1152 | 1152 |
| P20 | 4944x1984x484x672 | 768 | 768 | 4992 | 4992 |

`*`: not a multiple of 256 B.

## Notes

- Build: develop 2174b7c0a59 (includes #15133 TDM store and #16679); measured 2026-12-03 with hipblaslt-bench (C++ API) on GPU0, tuned winner vs OOB baseline.
- The `fused` bench runs the fused kernels on the same problems as `pure` (no bias vector, activation `none`), so it measures the cost of the fused kernel on a pure problem; OOB us is the same OOB solution, measured again in that run.
- The logic files are merged from the per-problem winner logic yamls with TensileMergeLibrary (`tensilelite.merge_library`) of the same build; the ExactLogic keys hold the sizes only (`[M, N, batch, K]`).
