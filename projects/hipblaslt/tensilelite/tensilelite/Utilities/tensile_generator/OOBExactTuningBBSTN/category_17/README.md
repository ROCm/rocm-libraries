# OOB BBS TN exact tuning, category 17: Small batch (gfx1250, BF16 in/out, FP32 compute, TN)

Two variants are provided for this category: `pure` and `fused`. Both hold the same 10 winners: `pure` is the result of the per-problem exact tuning, `fused` is the same winners rebuilt as fused GEMM with `CompactLoopStore` on (not re-tuned).

## pure: pure GEMM, 256 B aligned leading dimensions

Pure GEMM (no Bias / ScaleAlphaVec / activation) with the leading dimensions padded for 256 B alignment (BF16, 2 B per element), RotatingBufferSize 384. The search space differs per size (see its tuning yaml); the sizes re-tuned with the TDM store ([#15133](https://github.com/ROCm/rocm-libraries/pull/15133)) fork `TDMStoreInst`.

- `pure/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yaml of one size, pure GEMM, `Exact: [M, N, batch, K, LDD, LDC, LDA, LDB]` with the leading dimensions below.
- `pure/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

### Results (hipblaslt-bench C++ API, GPU0, pure GEMM, 256 B aligned leading dimensions, tuned winner vs OOB)

Category mean: speedup vs OOB **+110.8%**, vs MAIDAS **49.9% -> 80.4%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P01 | 3264x2416x7x400 | 23.79 | 116.22 | 34.87 | +233.3% | 20.5% | 68.2% |
| P02 | 1392x4656x13x5488 | 313.61 | 499.50 | 382.67 | +30.5% | 62.8% | 82.0% |
| P03 | 6592x4848x26x2080 | 1127.82 | 2063.00 | 1438.00 | +43.5% | 54.7% | 78.4% |
| P04 | 4928x6656x40x16 | 182.26 | 1365.29 | 224.57 | +508.0% | 13.3% | 81.2% |
| P05 | 5280x7616x58x7232 | 9902.51 | 15062.00 | 12024.00 | +25.3% | 65.7% | 82.4% |
| P06 | 4016x7792x60x1200 | 1606.54 | 4479.00 | 2011.00 | +122.7% | 35.9% | 79.9% |
| P07 | 6896x6208x80x2848 | 6062.45 | 10630.00 | 7093.00 | +49.9% | 57.0% | 85.5% |
| P08 | 3504x7760x86x2784 | 4136.66 | 7342.00 | 4936.00 | +48.7% | 56.3% | 83.8% |
| P09 | 4704x3440x102x7040 | 6763.73 | 9668.00 | 8404.00 | +15.0% | 70.0% | 80.5% |
| P10 | 3856x5088x105x3680 | 4704.23 | 7469.00 | 5718.00 | +30.6% | 63.0% | 82.3% |

### Winner key parameters

`TDMStore1` = `TDMStoreInst: true` (TDM store), `TDMStore0` = buffer store. `TDMFuse1`: every wave loads a slice of A and of B (default: A on even waves, B on odd waves).

| # | size | winner |
|---|---|---|
| P01 | 3264x2416x7x400 | MT256x320x64, AG0, CD1_1, CLS0, MIWT8_10, PAP0, PGR2, PLR1, RAP0, SS1, SVW8, VWA8, VWB2, WG32_4_1, TDMStore1 |
| P02 | 1392x4656x13x5488 | MT256x256x128, AG1, CD1_1, CLS0, MIWT8_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB4, WG32_4_1, TDMStore0 |
| P03 | 6592x4848x26x2080 | MT256x256x128, AG1, CD4_1, CLS0, MIWT8_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB4, WG32_4_1, TDMStore0 |
| P04 | 4928x6656x40x16 | MT128x160x32, AG0, CD1_1, CLS0, MIWT8_5, PAP0, PGR2, PLR0, RAP0, SS1, SVW8, VWA8, VWB1, WG16_4_1, TDMStore1 |
| P05 | 5280x7616x58x7232 | MT256x256x128, AG1, CD2_2, CLS0, MIWT8_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB4, WG32_4_1, TDMStore0 |
| P06 | 4016x7792x60x1200 | MT256x256x128, AG0, CD1_1, CLS0, MIWT8_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB4, WG32_4_1, TDMStore1 |
| P07 | 6896x6208x80x2848 | MT256x240x128, AG0, CD1_1, CLS0, MIWT4_15, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB1, WG64_2_1, TDMStore1 |
| P08 | 3504x7760x86x2784 | MT256x256x64, AG1, CD2_2, CLS0, MIWT8_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW8, VWA8, VWB8, WG32_4_1, TDMStore0 |
| P09 | 4704x3440x102x7040 | MT256x256x128, AG0, CD2_1, CLS0, MIWT8_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB4, WG32_4_1, TDMStore0 |
| P10 | 3856x5088x105x3680 | MT256x256x128, AG1, CD4_1, CLS0, MIWT8_8, PAP0, PGR2, PLR1, RAP0, SS1, SVW4, VWA4, VWB4, WG32_4_1, TDMStore0 |

## fused: the pure winners as fused GEMM with CompactLoopStore, 256 B aligned leading dimensions

The `pure` winners with the fused ProblemType (Bias (f32) + ScaleAlphaVec, Activation `hipblaslt_all`) and `CompactLoopStore: true`; every other solution parameter is the one of `pure` (table above, with `CLS1`). Same leading dimensions as `pure`.

- `fused/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yamls the winners come from, identical to `pure/tuning/` (pure GEMM search; the fused kernels are not tuned separately).
- `fused/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

### Results (hipblaslt-bench C++ API, GPU0, fused kernel + CompactLoopStore, 256 B aligned leading dimensions, tuned winner vs OOB)

Category mean: speedup vs OOB **+104.3%**, vs MAIDAS **49.6% -> 79.2%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P01 | 3264x2416x7x400 | 23.79 | 115.87 | 35.96 | +222.3% | 20.5% | 66.2% |
| P02 | 1392x4656x13x5488 | 313.61 | 501.17 | 378.67 | +32.4% | 62.6% | 82.8% |
| P03 | 6592x4848x26x2080 | 1127.82 | 2091.00 | 1436.50 | +45.6% | 53.9% | 78.5% |
| P04 | 4928x6656x40x16 | 182.26 | 1365.14 | 245.43 | +456.2% | 13.4% | 74.3% |
| P05 | 5280x7616x58x7232 | 9902.51 | 14966.00 | 12099.00 | +23.7% | 66.2% | 81.8% |
| P06 | 4016x7792x60x1200 | 1606.54 | 4413.00 | 2038.00 | +116.5% | 36.4% | 78.8% |
| P07 | 6896x6208x80x2848 | 6062.45 | 10786.00 | 7144.00 | +51.0% | 56.2% | 84.9% |
| P08 | 3504x7760x86x2784 | 4136.66 | 7460.00 | 4944.00 | +50.9% | 55.5% | 83.7% |
| P09 | 4704x3440x102x7040 | 6763.73 | 9727.00 | 8431.00 | +15.4% | 69.5% | 80.2% |
| P10 | 3856x5088x105x3680 | 4704.23 | 7551.00 | 5838.00 | +29.3% | 62.3% | 80.6% |

## Problem sizes and leading dimensions

| # | size (MxNxBatchxK) | LDA | LDB | LDC | LDD |
|---|---|---|---|---|---|
| P01 | 3264x2416x7x400 | 512 | 512 | 3328 | 3328 |
| P02 | 1392x4656x13x5488 | 5504 | 5504 | 1392* | 1392* |
| P03 | 6592x4848x26x2080 | 2176 | 2176 | 6656 | 6656 |
| P04 | 4928x6656x40x16 | 16* | 16* | 4992 | 4992 |
| P05 | 5280x7616x58x7232 | 7232* | 7232* | 5280* | 5280* |
| P06 | 4016x7792x60x1200 | 1280 | 1280 | 4096 | 4096 |
| P07 | 6896x6208x80x2848 | 2944 | 2944 | 6912 | 6912 |
| P08 | 3504x7760x86x2784 | 2816 | 2816 | 3584 | 3584 |
| P09 | 4704x3440x102x7040 | 7040 | 7040 | 4704* | 4704* |
| P10 | 3856x5088x105x3680 | 3712 | 3712 | 3968 | 3968 |

`*`: not a multiple of 256 B.

## Notes

- Build: develop 2174b7c0a59 (includes #15133 TDM store and #16679); measured 2026-12-03 with hipblaslt-bench (C++ API) on GPU0, tuned winner vs OOB baseline.
- The `fused` bench runs the fused kernels on the same problems as `pure` (no bias vector, activation `none`), so it measures the cost of the fused kernel on a pure problem; OOB us is the same OOB solution, measured again in that run.
- The logic files are merged from the per-problem winner logic yamls with TensileMergeLibrary (`tensilelite.merge_library`) of the same build; the ExactLogic keys hold the sizes only (`[M, N, batch, K]`).
