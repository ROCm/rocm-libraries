# OOB BBS TN exact tuning, category 19: Large batch (gfx1250, BF16 in/out, FP32 compute, TN)

Fused GEMM kernels (Bias (f32) + ScaleAlphaVec, Activation `hipblaslt_all`) with `CompactLoopStore: true` for the 10 sizes of this category. The winners come from a per-problem exact tuning of the pure GEMM; the fused kernels are those winners rebuilt with the fused ProblemType and `CompactLoopStore` on (not tuned separately).

- `fused/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yaml of one size (pure GEMM search), `Exact: [M, N, batch, K, LDD, LDC, LDA, LDB]` with the leading dimensions below.
- `fused/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

## Results (hipblaslt-bench, GPU0, flush off, tuned winner vs OOB)

Category mean: speedup vs OOB **+156.9%**, vs MAIDAS **44.4% -> 90.3%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P21 | 336x144x2108x7776 | 1388.88 | 1988.04 | 1110.81 | +79.0% | 69.9% | 125.0% |
| P22 | 656x736x2147x640 | 650.33 | 2844.66 | 1005.71 | +182.9% | 22.9% | 64.7% |
| P23 | 208x2256x2367x192 | 450.34 | 1182.38 | 539.50 | +119.2% | 38.1% | 83.5% |
| P24 | 1488x1568x2773x16 | 929.52 | 8043.90 | 1642.83 | +389.6% | 11.6% | 56.6% |
| P25 | 624x1472x2930x928 | 2644.58 | 5036.25 | 3549.73 | +41.9% | 52.5% | 74.5% |
| P26 | 48x720x3028x208 | 116.22 | 148.04 | 110.87 | +33.5% | 78.5% | 104.8% |
| P27 | 1776x16x4186x784 | 978.63 | 1208.29 | 766.26 | +57.7% | 81.0% | 127.7% |
| P28 | 3120x288x6158x64 | 1187.00 | 5507.58 | 1382.75 | +298.3% | 21.6% | 85.8% |
| P29 | 3840x48x6527x208 | 940.19 | 2087.02 | 923.94 | +125.9% | 45.0% | 101.8% |
| P30 | 160x5488x7242x32 | 1354.00 | 5864.98 | 1721.40 | +240.7% | 23.1% | 78.7% |

## Winner key parameters

`MT` = MacroTile0 x MacroTile1 x DepthU, `MIWT` = MIWaveTile, `WG` = WorkGroup, `VWA` / `VWB` / `SVW` = VectorWidthA / VectorWidthB / StoreVectorWidth, `PGR` / `PLR` / `HPLR` = PrefetchGlobalRead / PrefetchLocalRead / HalfPLR, `SS` = SourceSwap, `AG` = AdaptiveGemm, `CD` = ClusterDim. `TDMStore1` = `TDMStoreInst: true` (TDM store), `TDMStore0` = buffer store. Listed only when not the usual value (in parentheses): `PGL2` = PrefetchGL2 (0), `WGM` = WorkGroupMapping (1), `SGROB` = ScheduleGROverBarrier (1), `LDSSI` = LDSSegmentInterleave (0), `SU` = StaggerU (0), `GSU` = GlobalSplitU (1), `TPS` = TileProcessingStrategy (None), `TDMFuse1` = every wave loads a slice of A and of B (0: A on even waves, B on odd waves). Every solution has `CompactLoopStore: true`.

| # | size | winner |
|---|---|---|
| P21 | 336x144x2108x7776 | MT192x160x128, MIWT6_5, WG32_4_1, VWA2, VWB1, SVW2, PGR2, PLR1, HPLR1, SS1, AG0, CD2_1, TDMStore1, PGL22, WGM16, GSU0, TPSStreamK |
| P22 | 656x736x2147x640 | MT384x192x128, MIWT12_6, WG32_4_1, VWA4, VWB2, SVW4, PGR2, PLR1, HPLR2, SS1, AG0, CD1_1, TDMStore1, SU32, GSU0, TPSDataParallel, TDMFuse1 |
| P23 | 208x2256x2367x192 | MT208x192x64, MIWT13_6, WG16_4_1, VWA1, VWB2, SVW8, PGR2, PLR1, HPLR0, SS0, AG0, CD1_1, TDMStore1, GSU0, TPSDataParallel, TDMFuse1 |
| P24 | 1488x1568x2773x16 | MT256x112x32, MIWT4_7, WG64_2_1, VWA4, VWB1, SVW4, PGR0, PLR0, HPLR0, SS1, AG1, CD2_2, TDMStore0, WGM16, SGROB0 |
| P25 | 624x1472x2930x928 | MT208x256x128, MIWT13_4, WG16_8_1, VWA1, VWB4, SVW8, PGR2, PLR1, HPLR2, SS0, AG0, CD1_2, TDMStore1, PGL22, WGM16, LDSSI1 |
| P26 | 48x720x3028x208 | MT48x160x64, MIWT3_5, WG16_4_1, VWA1, VWB1, SVW8, PGR2, PLR1, HPLR0, SS0, AG0, CD1_1, TDMStore0, SGROB0 |
| P27 | 1776x16x4186x784 | MT128x16x64, MIWT4_1, WG32_2_1, VWA4, VWB1, SVW4, PGR2, PLR1, HPLR1, SS1, AG0, CD1_1, TDMStore0, WGM8 |
| P28 | 3120x288x6158x64 | MT256x96x64, MIWT8_6, WG32_2_1, VWA8, VWB2, SVW8, PGR0, PLR0, HPLR0, SS1, AG0, CD1_1, TDMStore1, SGROB0 |
| P29 | 3840x48x6527x208 | MT256x48x64, MIWT4_3, WG64_2_1, VWA4, VWB1, SVW4, PGR2, PLR1, HPLR0, SS1, AG0, CD1_1, TDMStore1, SU32 |
| P30 | 160x5488x7242x32 | MT160x112x32, MIWT5_7, WG32_2_1, VWA1, VWB1, SVW8, PGR2, PLR1, HPLR0, SS0, AG0, CD1_1, TDMStore1, SGROB0 |

## Problem sizes and leading dimensions

| # | size (MxNxBatchxK) | LDA | LDB | LDC | LDD |
|---|---|---|---|---|---|
| P21 | 336x144x2108x7776 | 7808 | 7808 | 384 | 384 |
| P22 | 656x736x2147x640 | 640 | 640 | 768 | 768 |
| P23 | 208x2256x2367x192 | 192* | 192* | 256 | 256 |
| P24 | 1488x1568x2773x16 | 16* | 16* | 1536 | 1536 |
| P25 | 624x1472x2930x928 | 1024 | 1024 | 640 | 640 |
| P26 | 48x720x3028x208 | 256 | 256 | 48* | 48* |
| P27 | 1776x16x4186x784 | 896 | 896 | 1792 | 1792 |
| P28 | 3120x288x6158x64 | 64* | 64* | 3200 | 3200 |
| P29 | 3840x48x6527x208 | 256 | 256 | 3840 | 3840 |
| P30 | 160x5488x7242x32 | 32* | 32* | 160* | 160* |

`*`: not a multiple of 256 B (BF16, 2 B per element).

## Notes

- Build: develop a6c29986262; measured 2026-12-08 with hipblaslt-bench (`--yaml` input, flush off, rotating buffer 512 MB, GPU timer) on GPU0, mean of two runs, tuned winner vs OOB baseline.
- The bench runs the fused kernels on pure problems (no bias vector, activation `none`) with the leading dimensions above; OOB us is the OOB solution measured in the same run.
- The logic file is merged from the per-problem winner logic yamls with TensileMergeLibrary (`tensilelite.merge_library`) of the same build; the ExactLogic keys hold the sizes only (`[M, N, batch, K]`).
