# OOB BBS TN exact tuning, category 20: Very large batch (gfx1250, BF16 in/out, FP32 compute, TN)

Fused GEMM kernels (Bias (f32) + ScaleAlphaVec, Activation `hipblaslt_all`) with `CompactLoopStore: true` for the 10 sizes of this category. The winners come from a per-problem exact tuning of the pure GEMM; the fused kernels are those winners rebuilt with the fused ProblemType and `CompactLoopStore` on (not tuned separately).

- `fused/tuning/Problem_<nn>_40_<category>_batch_m_<m>_n_<n>_batch_<b>_k_<k>_exact.yaml`: the tuning yaml of one size (pure GEMM search), `Exact: [M, N, batch, K, LDD, LDC, LDA, LDB]` with the leading dimensions below.
- `fused/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: merged ExactLogic for the 10 sizes below, 10 solutions.

## Results (hipblaslt-bench, GPU0, flush off, tuned winner vs OOB)

Category mean: speedup vs OOB **+249.6%**, vs MAIDAS **53.1% -> 117.2%** (speedup = (OOB us - tuned us) / tuned us; vs MAIDAS = MAIDAS us / measured us; arithmetic mean of the 10 rows).

| # | size (MxNxBatchxK) | MAIDAS us | OOB us | tuned us | speedup vs OOB | OOB vs MAIDAS | tuned vs MAIDAS |
|---|---|---|---|---|---|---|---|
| P31 | 1616x224x8398x128 | 1021.03 | 3968.94 | 1046.74 | +279.2% | 25.7% | 97.5% |
| P32 | 2768x32x8803x208 | 1066.43 | 1520.60 | 876.66 | +73.5% | 70.1% | 121.6% |
| P33 | 176x144x9760x1120 | 732.88 | 1377.51 | 534.67 | +157.6% | 53.2% | 137.1% |
| P34 | 96x816x13015x576 | 1486.27 | 2161.29 | 1398.22 | +54.6% | 68.8% | 106.3% |
| P35 | 80x96x15029x2736 | 1290.01 | 1035.92 | 871.88 | +18.8% | 124.5% | 148.0% |
| P36 | 384x384x22154x240 | 1374.01 | 4331.16 | 1492.21 | +190.3% | 31.7% | 92.1% |
| P37 | 80x3616x23009x16 | 1452.15 | 5483.31 | 2189.75 | +150.4% | 26.5% | 66.3% |
| P38 | 528x32x28366x384 | 1268.70 | 1696.55 | 865.94 | +95.9% | 74.8% | 146.5% |
| P39 | 4048x16x51732x16 | 2154.55 | 18660.05 | 1259.12 | +1382.0% | 11.5% | 171.1% |
| P40 | 224x128x98666x96 | 1170.81 | 2647.27 | 1366.62 | +93.7% | 44.2% | 85.7% |

## Winner key parameters

`MT` = MacroTile0 x MacroTile1 x DepthU, `MIWT` = MIWaveTile, `WG` = WorkGroup, `VWA` / `VWB` / `SVW` = VectorWidthA / VectorWidthB / StoreVectorWidth, `PGR` / `PLR` / `HPLR` = PrefetchGlobalRead / PrefetchLocalRead / HalfPLR, `SS` = SourceSwap, `AG` = AdaptiveGemm, `CD` = ClusterDim. `TDMStore1` = `TDMStoreInst: true` (TDM store), `TDMStore0` = buffer store. Listed only when not the usual value (in parentheses): `PGL2` = PrefetchGL2 (0), `WGM` = WorkGroupMapping (1), `SGROB` = ScheduleGROverBarrier (1), `LDSSI` = LDSSegmentInterleave (0), `SU` = StaggerU (0), `GSU` = GlobalSplitU (1), `TPS` = TileProcessingStrategy (None), `TDMFuse1` = every wave loads a slice of A and of B (0: A on even waves, B on odd waves). Every solution has `CompactLoopStore: true`.

| # | size | winner |
|---|---|---|
| P31 | 1616x224x8398x128 | MT128x112x64, MIWT4_7, WG32_2_1, VWA4, VWB1, SVW4, PGR0, PLR0, HPLR0, SS1, AG0, CD1_1, TDMStore1, SGROB0, TDMFuse1 |
| P32 | 2768x32x8803x208 | MT128x32x32, MIWT8_1, WG16_4_1, VWA8, VWB1, SVW8, PGR2, PLR1, HPLR0, SS1, AG0, CD1_1, TDMStore0, SU32 |
| P33 | 176x144x9760x1120 | MT176x160x64, MIWT11_5, WG16_4_1, VWA1, VWB1, SVW8, PGR2, PLR1, HPLR0, SS0, AG0, CD1_1, TDMStore1, SGROB0 |
| P34 | 96x816x13015x576 | MT96x144x64, MIWT3_9, WG32_2_1, VWA1, VWB1, SVW8, PGR2, PLR1, HPLR0, SS0, AG0, CD1_1, TDMStore1, SGROB0, SU32 |
| P35 | 80x96x15029x2736 | MT80x96x128, MIWT5_3, WG16_4_1, VWA1, VWB1, SVW1, PGR2, PLR1, HPLR0, SS1, AG0, CD1_1, TDMStore0, PGL22, SGROB0 |
| P36 | 384x384x22154x240 | MT384x192x64, MIWT12_6, WG32_4_1, VWA4, VWB2, SVW4, PGR2, PLR1, HPLR0, SS1, AG0, CD1_1, TDMStore1, SU32, TDMFuse1 |
| P37 | 80x3616x23009x16 | MT80x192x32, MIWT5_6, WG16_4_1, VWA1, VWB2, SVW8, PGR2, PLR0, HPLR0, SS0, AG0, CD1_1, TDMStore1, TDMFuse1 |
| P38 | 528x32x28366x384 | MT192x32x64, MIWT12_1, WG16_4_1, VWA4, VWB1, SVW4, PGR2, PLR1, HPLR0, SS1, AG1, CD1_1, TDMStore0, SGROB0 |
| P39 | 4048x16x51732x16 | MT256x16x32, MIWT4_1, WG64_2_1, VWA4, VWB1, SVW4, PGR0, PLR0, HPLR0, SS1, AG0, CD1_1, TDMStore1, SGROB0 |
| P40 | 224x128x98666x96 | MT112x128x64, MIWT7_4, WG16_4_1, VWA1, VWB4, SVW8, PGR2, PLR1, HPLR0, SS0, AG0, CD1_1, TDMStore1, WGM16, SGROB0 |

## Problem sizes and leading dimensions

| # | size (MxNxBatchxK) | LDA | LDB | LDC | LDD |
|---|---|---|---|---|---|
| P31 | 1616x224x8398x128 | 128 | 128 | 1664 | 1664 |
| P32 | 2768x32x8803x208 | 256 | 256 | 2816 | 2816 |
| P33 | 176x144x9760x1120 | 1152 | 1152 | 256 | 256 |
| P34 | 96x816x13015x576 | 576* | 576* | 96* | 96* |
| P35 | 80x96x15029x2736 | 2816 | 2816 | 80* | 80* |
| P36 | 384x384x22154x240 | 256 | 256 | 384 | 384 |
| P37 | 80x3616x23009x16 | 16* | 16* | 80* | 80* |
| P38 | 528x32x28366x384 | 384 | 384 | 640 | 640 |
| P39 | 4048x16x51732x16 | 16* | 16* | 4096 | 4096 |
| P40 | 224x128x98666x96 | 128 | 128 | 224* | 224* |

`*`: not a multiple of 256 B (BF16, 2 B per element).

## Notes

- Build: develop a6c29986262; measured 2026-12-08 with hipblaslt-bench (`--yaml` input, flush off, rotating buffer 512 MB, GPU timer) on GPU0, mean of two runs, tuned winner vs OOB baseline.
- The bench runs the fused kernels on pure problems (no bias vector, activation `none`) with the leading dimensions above; OOB us is the OOB solution measured in the same run.
- The logic file is merged from the per-problem winner logic yamls with TensileMergeLibrary (`tensilelite.merge_library`) of the same build; the ExactLogic keys hold the sizes only (`[M, N, batch, K]`).
