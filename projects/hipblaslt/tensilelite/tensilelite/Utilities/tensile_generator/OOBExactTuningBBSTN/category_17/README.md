# OOB BBS TN exact tuning, category 17: Small batch (gfx1250, BF16 in/out, FP32 compute, TN)

Fused GEMM kernels (Bias (f32) + ScaleAlphaVec, Activation `hipblaslt_all`) with `CompactLoopStore: true` for the 10 sizes of this category. The winners come from a per-problem exact tuning of the pure GEMM; the fused kernels are those winners rebuilt with the fused ProblemType and `CompactLoopStore` on (not tuned separately).

- `fused/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yaml of one size (pure GEMM search), `Exact: [M, N, batch, K, LDD, LDC, LDA, LDB]` with the leading dimensions below.
- `fused/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 9 solutions (P05 and P07 share one).

## Results (hipblaslt-bench, GPU0, flush off, tuned winner vs OOB)

Category mean: speedup vs OOB **+96.7%**, vs MAIDAS **49.8% -> 77.8%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P01 | 3264x2416x7x400 | 23.79 | 114.62 | 38.69 | +196.3% | 20.8% | 61.5% |
| P02 | 1392x4656x13x5488 | 313.61 | 489.33 | 427.81 | +14.4% | 64.1% | 73.3% |
| P03 | 6592x4848x26x2080 | 1127.82 | 2030.07 | 1375.53 | +47.6% | 55.6% | 82.0% |
| P04 | 4928x6656x40x16 | 182.26 | 1350.66 | 254.90 | +429.9% | 13.5% | 71.5% |
| P05 | 5280x7616x58x7232 | 9902.51 | 14461.00 | 11093.85 | +30.4% | 68.5% | 89.3% |
| P06 | 4016x7792x60x1200 | 1606.54 | 4167.80 | 2043.30 | +104.0% | 38.5% | 78.6% |
| P07 | 6896x6208x80x2848 | 6062.45 | 10542.85 | 7200.09 | +46.4% | 57.5% | 84.2% |
| P08 | 3504x7760x86x2784 | 4136.66 | 7218.93 | 5109.68 | +41.3% | 57.3% | 81.0% |
| P09 | 4704x3440x102x7040 | 6763.73 | 10925.25 | 8744.17 | +24.9% | 61.9% | 77.4% |
| P10 | 3856x5088x105x3680 | 4704.23 | 7791.43 | 5904.01 | +32.0% | 60.4% | 79.7% |

## Winner key parameters

`MT` = MacroTile0 x MacroTile1 x DepthU, `MIWT` = MIWaveTile, `WG` = WorkGroup, `VWA` / `VWB` / `SVW` = VectorWidthA / VectorWidthB / StoreVectorWidth, `PGR` / `PLR` / `HPLR` = PrefetchGlobalRead / PrefetchLocalRead / HalfPLR, `SS` = SourceSwap, `AG` = AdaptiveGemm, `CD` = ClusterDim. `TDMStore1` = `TDMStoreInst: true` (TDM store), `TDMStore0` = buffer store. Listed only when not the usual value (in parentheses): `PGL2` = PrefetchGL2 (0), `WGM` = WorkGroupMapping (1), `SGROB` = ScheduleGROverBarrier (1), `LDSSI` = LDSSegmentInterleave (0), `SU` = StaggerU (0), `GSU` = GlobalSplitU (1), `TPS` = TileProcessingStrategy (None), `TDMFuse1` = every wave loads a slice of A and of B (0: A on even waves, B on odd waves). Every solution has `CompactLoopStore: true`.

| # | size | winner |
|---|---|---|
| P01 | 3264x2416x7x400 | MT256x320x64, MIWT8_10, WG32_4_1, VWA8, VWB2, SVW8, PGR2, PLR1, HPLR2, SS1, AG0, CD1_1, TDMStore1, SU32 |
| P02 | 1392x4656x13x5488 | MT352x256x128, MIWT11_8, WG32_4_1, VWA1, VWB4, SVW1, PGR2, PLR1, HPLR2, SS1, AG0, CD1_1, TDMStore1, TDMFuse1 |
| P03 | 6592x4848x26x2080 | MT256x352x64, MIWT8_11, WG32_4_1, VWA8, VWB1, SVW8, PGR2, PLR1, HPLR1, SS1, AG0, CD2_2, TDMStore1, PGL22, TDMFuse1 |
| P04 | 4928x6656x40x16 | MT128x160x32, MIWT8_5, WG16_4_1, VWA8, VWB1, SVW8, PGR2, PLR0, HPLR0, SS1, AG0, CD1_1, TDMStore1 |
| P05 | 5280x7616x58x7232 | MT384x224x128, MIWT12_7, WG32_4_1, VWA4, VWB1, SVW4, PGR2, PLR1, HPLR1, SS1, AG0, CD2_2, TDMStore1 |
| P06 | 4016x7792x60x1200 | MT448x192x64, MIWT14_6, WG32_4_1, VWA2, VWB2, SVW2, PGR2, PLR1, HPLR1, SS1, AG0, CD1_1, TDMStore1 |
| P07 | 6896x6208x80x2848 | MT384x224x128, MIWT12_7, WG32_4_1, VWA4, VWB1, SVW4, PGR2, PLR1, HPLR1, SS1, AG0, CD2_2, TDMStore1 |
| P08 | 3504x7760x86x2784 | MT320x256x128, MIWT10_8, WG32_4_1, VWA2, VWB4, SVW2, PGR2, PLR1, HPLR1, SS1, AG0, CD1_1, TDMStore1 |
| P09 | 4704x3440x102x7040 | MT256x224x128, MIWT8_7, WG32_4_1, VWA4, VWB1, SVW4, PGR2, PLR1, HPLR1, SS1, AG0, CD1_1, TDMStore0, WGM16, SGROB0 |
| P10 | 3856x5088x105x3680 | MT256x256x128, MIWT8_8, WG32_4_1, VWA4, VWB4, SVW4, PGR2, PLR1, HPLR1, SS1, AG0, CD2_2, TDMStore1, PGL22, TDMFuse1 |

## Problem sizes and leading dimensions

| # | size (MxNxBatchxK) | LDA | LDB | LDC | LDD |
|---|---|---|---|---|---|
| P01 | 3264x2416x7x400 | 512 | 512 | 3328 | 3328 |
| P02 | 1392x4656x13x5488 | 5504 | 5504 | 1408 | 1408 |
| P03 | 6592x4848x26x2080 | 2176 | 2176 | 6656 | 6656 |
| P04 | 4928x6656x40x16 | 16* | 16* | 4992 | 4992 |
| P05 | 5280x7616x58x7232 | 7232* | 7232* | 5376 | 5376 |
| P06 | 4016x7792x60x1200 | 1280 | 1280 | 4096 | 4096 |
| P07 | 6896x6208x80x2848 | 2944 | 2944 | 6912 | 6912 |
| P08 | 3504x7760x86x2784 | 2816 | 2816 | 3584 | 3584 |
| P09 | 4704x3440x102x7040 | 7040 | 7040 | 4736 | 4736 |
| P10 | 3856x5088x105x3680 | 3712 | 3712 | 3968 | 3968 |

`*`: not a multiple of 256 B (BF16, 2 B per element).

## Notes

- Build: develop a6c29986262; measured 2026-12-08 with hipblaslt-bench (`--yaml` input, flush off, rotating buffer 512 MB, GPU timer) on GPU0, mean of two runs, tuned winner vs OOB baseline.
- The bench runs the fused kernels on pure problems (no bias vector, activation `none`) with the leading dimensions above; OOB us is the OOB solution measured in the same run.
- The logic file is merged from the per-problem winner logic yamls with TensileMergeLibrary (`tensilelite.merge_library`) of the same build; the ExactLogic keys hold the sizes only (`[M, N, batch, K]`).
