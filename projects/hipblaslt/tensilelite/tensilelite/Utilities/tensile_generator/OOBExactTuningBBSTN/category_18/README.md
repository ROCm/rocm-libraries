# OOB BBS TN exact tuning, category 18: Medium batch (gfx1250, BF16 in/out, FP32 compute, TN)

Fused GEMM kernels (Bias (f32) + ScaleAlphaVec, Activation `hipblaslt_all`) with `CompactLoopStore: true` for the 10 sizes of this category. The winners come from a per-problem exact tuning of the pure GEMM; the fused kernels are those winners rebuilt with the fused ProblemType and `CompactLoopStore` on (not tuned separately).

- `fused/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yaml of one size (pure GEMM search), `Exact: [M, N, batch, K, LDD, LDC, LDA, LDB]` with the leading dimensions below.
- `fused/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

## Results (hipblaslt-bench, GPU0, flush off, tuned winner vs OOB)

Category mean: speedup vs OOB **+57.9%**, vs MAIDAS **54.3% -> 80.2%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P11 | 320x6240x135x7808 | 1656.75 | 2186.60 | 2004.97 | +9.1% | 75.8% | 82.6% |
| P12 | 2080x4496x184x752 | 1024.48 | 2813.05 | 1510.18 | +86.3% | 36.4% | 67.8% |
| P13 | 448x6464x214x448 | 297.29 | 795.48 | 401.43 | +98.2% | 37.4% | 74.1% |
| P14 | 3248x1248x233x3984 | 2503.24 | 4219.59 | 3027.92 | +39.4% | 59.3% | 82.7% |
| P15 | 5232x1328x283x2272 | 3015.34 | 5581.46 | 3587.32 | +55.6% | 54.0% | 84.1% |
| P16 | 96x1744x353x6960 | 668.28 | 884.72 | 749.12 | +18.1% | 75.5% | 89.2% |
| P17 | 288x1520x355x4816 | 778.54 | 978.32 | 729.79 | +34.1% | 79.6% | 106.7% |
| P18 | 3264x336x373x2496 | 895.84 | 1526.08 | 1081.95 | +41.0% | 58.7% | 82.8% |
| P19 | 1120x656x382x512 | 139.01 | 430.46 | 209.54 | +105.4% | 32.3% | 66.3% |
| P20 | 4944x1984x484x672 | 2578.11 | 7514.10 | 3911.61 | +92.1% | 34.3% | 65.9% |

## Winner key parameters

`MT` = MacroTile0 x MacroTile1 x DepthU, `MIWT` = MIWaveTile, `WG` = WorkGroup, `VWA` / `VWB` / `SVW` = VectorWidthA / VectorWidthB / StoreVectorWidth, `PGR` / `PLR` / `HPLR` = PrefetchGlobalRead / PrefetchLocalRead / HalfPLR, `SS` = SourceSwap, `AG` = AdaptiveGemm, `CD` = ClusterDim. `TDMStore1` = `TDMStoreInst: true` (TDM store), `TDMStore0` = buffer store. Listed only when not the usual value (in parentheses): `PGL2` = PrefetchGL2 (0), `WGM` = WorkGroupMapping (1), `SGROB` = ScheduleGROverBarrier (1), `LDSSI` = LDSSegmentInterleave (0), `SU` = StaggerU (0), `GSU` = GlobalSplitU (1), `TPS` = TileProcessingStrategy (None), `TDMFuse1` = every wave loads a slice of A and of B (0: A on even waves, B on odd waves). Every solution has `CompactLoopStore: true`.

| # | size | winner |
|---|---|---|
| P11 | 320x6240x135x7808 | MT160x256x128, MIWT5_8, WG32_4_1, VWA1, VWB4, SVW1, PGR2, PLR1, HPLR2, SS1, AG0, CD2_2, TDMStore0, PGL21, WGM8 |
| P12 | 2080x4496x184x752 | MT192x416x128, MIWT6_13, WG32_4_1, VWA2, VWB1, SVW8, PGR2, PLR1, HPLR0, SS0, AG0, CD1_1, TDMStore1, TDMFuse1 |
| P13 | 448x6464x214x448 | MT448x192x64, MIWT14_6, WG32_4_1, VWA2, VWB2, SVW8, PGR2, PLR1, HPLR2, SS0, AG0, CD1_1, TDMStore1, SU32, GSU0, TPSDataParallel, TDMFuse1 |
| P14 | 3248x1248x233x3984 | MT192x416x128, MIWT6_13, WG32_4_1, VWA2, VWB1, SVW2, PGR2, PLR1, HPLR1, SS1, AG0, CD1_1, TDMStore1 |
| P15 | 5232x1328x283x2272 | MT384x224x128, MIWT12_7, WG32_4_1, VWA4, VWB1, SVW4, PGR2, PLR1, HPLR1, SS1, AG0, CD2_2, TDMStore1 |
| P16 | 96x1744x353x6960 | MT96x256x128, MIWT3_8, WG32_4_1, VWA1, VWB4, SVW1, PGR2, PLR1, HPLR2, SS1, AG0, CD1_1, TDMStore0, PGL22 |
| P17 | 288x1520x355x4816 | MT144x256x128, MIWT9_4, WG16_8_1, VWA1, VWB4, SVW8, PGR2, PLR1, HPLR2, SS0, AG0, CD2_2, TDMStore1, PGL21, WGM8, SGROB0 |
| P18 | 3264x336x373x2496 | MT256x176x128, MIWT4_11, WG64_2_1, VWA4, VWB1, SVW8, PGR2, PLR1, HPLR1, SS0, AG0, CD1_2, TDMStore1, PGL22, WGM16, SGROB0, LDSSI1 |
| P19 | 1120x656x382x512 | MT384x224x128, MIWT12_7, WG32_4_1, VWA4, VWB1, SVW4, PGR2, PLR1, HPLR0, SS1, AG0, CD1_1, TDMStore1, GSU0, TPSDataParallel, TDMFuse1 |
| P20 | 4944x1984x484x672 | MT384x224x128, MIWT12_7, WG32_4_1, VWA4, VWB1, SVW8, PGR2, PLR1, HPLR0, SS0, AG0, CD1_1, TDMStore1, SU32, GSU0, TPSDataParallel |

## Problem sizes and leading dimensions

| # | size (MxNxBatchxK) | LDA | LDB | LDC | LDD |
|---|---|---|---|---|---|
| P11 | 320x6240x135x7808 | 7808 | 7808 | 320* | 320* |
| P12 | 2080x4496x184x752 | 768 | 768 | 2176 | 2176 |
| P13 | 448x6464x214x448 | 448* | 448* | 448* | 448* |
| P14 | 3248x1248x233x3984 | 4096 | 4096 | 3328 | 3328 |
| P15 | 5232x1328x283x2272 | 2304 | 2304 | 5248 | 5248 |
| P16 | 96x1744x353x6960 | 7040 | 7040 | 96* | 96* |
| P17 | 288x1520x355x4816 | 4864 | 4864 | 288* | 288* |
| P18 | 3264x336x373x2496 | 2496* | 2496* | 3328 | 3328 |
| P19 | 1120x656x382x512 | 512 | 512 | 1152 | 1152 |
| P20 | 4944x1984x484x672 | 768 | 768 | 4992 | 4992 |

`*`: not a multiple of 256 B (BF16, 2 B per element).

## Notes

- Build: develop a6c29986262; measured 2026-12-08 with hipblaslt-bench (`--yaml` input, flush off, rotating buffer 512 MB, GPU timer) on GPU0, mean of two runs, tuned winner vs OOB baseline.
- The bench runs the fused kernels on pure problems (no bias vector, activation `none`) with the leading dimensions above; OOB us is the OOB solution measured in the same run.
- The logic file is merged from the per-problem winner logic yamls with TensileMergeLibrary (`tensilelite.merge_library`) of the same build; the ExactLogic keys hold the sizes only (`[M, N, batch, K]`).
