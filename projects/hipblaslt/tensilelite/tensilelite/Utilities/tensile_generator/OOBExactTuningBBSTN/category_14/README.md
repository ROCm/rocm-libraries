# OOB BBS TN exact tuning, category 14 (M = 1; gfx1250, BF16 in/out, FP32 compute, TN)

Only `fused_ldaPadded/` is kept (logic + tuning configs). The pure GEMM + padding set (top-level `gfx1250_*.yaml` + `tuning/`)
and `fused_ldaK/` + `tuning_fused_ldaK/` were removed on 2026-12-15; the sections below that describe them are history
(last version: commit 3d6347dc5ed).

## 2026-12-15 update: 20261214 winners with icache rotate (`fused_ldaPadded/`)

- **Requires** develop 3d1e51d52be or later. The solutions have AssignedDerivedParameters false: TensileCreateLibrary derives the rest (MacroTile, LDS layout, TDM store padding) and older trees derive them differently.
- Checked on develop 3d1e51d52be: TensileCreateLibrary --architecture=gfx1250 on the logic file gives 0 rejects and every size maps to its ExactLogic kernel;
  hipblaslt-bench `--verify_strict` with these kernels passes for all 10 sizes.
- Kernels: the fused GEMM kernels (Bias + ScaleAlphaVec + hipblaslt_all activation, ActivationFuncCall true, CompactLoopStore 1), no SwizzleTensorA/B, called as the **pure GEMM problem**: bias / ScaleAlphaVec null, activation none, LDA = LDB = ceil(K/128)*128 (256 B), LDC = LDD = M padded to 128.
- `fused_ldaPadded/logic/`: the 20261214 winners, ExactLogic [M, N, 1, K] for the 10 sizes, 7 solutions. They are the kernels of the
  Excel column "20261214 Winner (g04-2 gpu0) - 256B alignment for LDA/LDB/LDD + Icache_rotate (Fused GEMM kernel + Pure GEMM problem)".
  - 10 of 10: TailFolding retune final (tf1201), rebuilt on develop 3d1e51d52be.
  - 3 of 10 are the same kernel as the previous `fused_ldaPadded/logic` (commit 3d6347dc5ed).
- `fused_ldaPadded/tuning/M<m>_N<n>_K<k>.yaml`: replaces the 2026-12-01 retune configs (10 files). One Tensile config per size,
  with the winner and the kernel it replaced pinned (not a search):
  - RotatingBufferSize 384, IcacheRotateCopies 16, ICacheFlush [false], Exact sizes with the strides above (`[M, N, 1, K, LDD, LDC, LDA, LDB]`), BiasTypeArgs [s], ActivationArgs none.
  - group 1 = the 20261214 winner;
  - group 2 = the kernel of the previous `fused_ldaPadded/logic` (commit 3d6347dc5ed); left out where it is the same kernel.
  - The header comment of each file says what each group is. The 2026-12-08 column kernels are not here: they were never in logic form.
  - Checked: Tensile (GenerateSourcesAndExit) builds exactly the winner kernel from group 1 and one kernel per group.

Category mean vs MAIDAS: **113.6%** (20261208 Winner + Icache_rotate column: 109.0%).

hipblaslt-bench, g04-2 GPU0, 2026-12-14/15, develop 3d1e51d52be, ROCm 10.3.0a20261130:
`--rotating 384 --icache_rotate 16 --use_gpu_timer --api_method cpp -i 1000`, -j as delivered, no flush, median of 3 interleaved reps, no epilogue flags. vs MAIDAS = MAIDAS us / us; 1208 = the 20261208 Winner + Icache_rotate column; spread = slowest / fastest rep - 1.

| size (MxNxK) | LDA | LDB | LDC=LDD | sol | MAIDAS us | us | vs MAIDAS | 1208 vs MAIDAS | spread | kernel |
|---|---|---|---|---|---|---|---|---|---|---|
| 1x489984x17424 | 17536 | 17536 | 128 | 0 | 1152.60 | 916.13 | 125.8% | 124.4% | 0.4% | MT16x64x256, MIWT1_1, WG16_8_1, TPSDP, GSU0, CD1_1, PGR2, PGL1, HPLR0, CLS1, AG0, LDSSI0, SS1, SU0, WGM1, VWA1, VWB1 |
| 1x107408x5968 | 6016 | 6016 | 128 | 1 | 90.36 | 83.48 | 108.2% | 102.7% | 0.4% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR1, PGL2, HPLR0, CLS1, AG0, LDSSI0, SS1, SU0, WGM1, VWA1, VWB1 |
| 1x615664x928 | 1024 | 1024 | 128 | 2 | 81.23 | 90.78 | 89.5% | 79.2% | 0.6% | MT16x64x128, MIWT1_1, WG16_8_2, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS1, SU32, WGM1, VWA1, VWB1 |
| 1x18976x187728 | 187776 | 187776 | 128 | 3 | 487.28 | 380.74 | 128.0% | 117.4% | 1.0% | MT16x256x256, MIWT1_4, WG16_8_2, TPSSK, GSU0, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS1, SU32, WGM1, VWA1, VWB2 |
| 1x467584x4256 | 4352 | 4352 | 128 | 1 | 268.56 | 238.81 | 112.5% | 109.8% | 0.3% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR1, PGL2, HPLR0, CLS1, AG0, LDSSI0, SS1, SU0, WGM1, VWA1, VWB1 |
| 1x1696x418336 | 418432 | 418432 | 128 | 3 | 102.09 | 84.50 | 120.8% | 110.3% | 0.9% | MT16x256x256, MIWT1_4, WG16_8_2, TPSSK, GSU0, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS1, SU32, WGM1, VWA1, VWB2 |
| 1x108576x23952 | 24064 | 24064 | 128 | 4 | 355.70 | 285.58 | 124.6% | 116.4% | 0.3% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU2, CD1_1, PGR1, PGL2, HPLR0, CLS1, AG0, LDSSI0, SS1, SU0, WGM1, VWA1, VWB1 |
| 1x182656x14736 | 14848 | 14848 | 128 | 5 | 369.52 | 296.45 | 124.6% | 125.0% | 0.1% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR2, PGL1, HPLR0, CLS1, AG0, LDSSI0, SS1, SU0, WGM1, VWA1, VWB1 |
| 1x40992x90624 | 90624 | 90624 | 128 | 5 | 424.82 | 392.24 | 108.3% | 109.4% | 0.3% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR2, PGL1, HPLR0, CLS1, AG0, LDSSI0, SS1, SU0, WGM1, VWA1, VWB1 |
| 1x7632x36352 | 36352 | 36352 | 128 | 6 | 34.66 | 36.96 | 93.8% | 95.8% | 0.7% | MT16x64x512, MIWT1_1, WG16_8_1, TPSN, GSU2, CD1_1, PGR2, PGL1, HPLR0, CLS1, AG0, LDSSI0, SS1, SU0, WGM1, VWA1, VWB1 |

## 2026-12-01 update: new `fused_ldaPadded/`

- **Requires** develop with TailFolding (PR #16312) and TDMStoreInst (PR #15133); both are merged.
  Checked on develop dcf16fde1c0: TensileCreateLibrary --architecture=gfx1250 on the logic file gives 0 rejects,
  and every size maps to its ExactLogic kernel.
- Kernels: the fused GEMM kernels (Bias + ScaleAlphaVec + hipblaslt_all activation, ActivationFuncCall true,
  CompactLoopStore 1), no SwizzleTensorA/B, called as the **pure GEMM problem**:
  bias / ScaleAlphaVec null, activation none, LDA = LDB = ceil(K/128)*128 (256 B), LDC = LDD = M.
- `fused_ldaPadded/logic/`: the 20261127 winners, ExactLogic [M, N, 1, K] for the 10 sizes, 5 solutions.
  They are the kernels of the Excel column "20261127 Winner (g04-2 gpu0) - 256B alignment (Fused GEMM kernel + Pure GEMM problem)".
- `fused_ldaPadded/tuning/M<m>_N<n>_K<k>.yaml`: the TailFolding retune of each winner (Tensile client, 2026-12-01).
  - Step 1 (round 1): one-parameter forks of the winner over MT, DepthU, PrefetchGlobalRead 1/2, HalfPLR, PrefetchGL2,
    ClusterDim, TileProcessingStrategy None / DataParallel / StreamK, GlobalSplitU and WorkGroup[2] (LSU).
  - Step 2 (round 2, only where a round-1 fork beat the winner by > 0.2%): those forks alone, in pairs and all together.
  - Group 1 of each step is the winner. The client call is the fused problem (f32 bias + ScaleAlphaVec, activation none).
- The retune winners are being evaluated with hipblaslt-bench on the pure problem (GPU0); this logic is updated when that is done.

Category geomean vs MAIDAS (20261127 column): **113.1%**.

hipblaslt-bench, g04-2 GPU0, 2026-11-27, develop c94083386fe, ROCm 10.3.0a20261126:
`--rotating 384 --use_gpu_timer --api_method cpp -i 1000`, median of 3 reps, no epilogue flags. vs MAIDAS = MAIDAS us / us.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | us | vs MAIDAS | kernel |
|---|---|---|---|---|---|---|
| 1x489984x17424 | 17536 | 0 | 1152.60 | 909.56 | 126.7% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR2, PGL1, HPLR0, CLS1, AG0, LDSSI0, SU0, WGM1, TDMSI0 |
| 1x107408x5968 | 6016 | 1 | 90.36 | 80.38 | 112.4% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR2, PGL2, HPLR0, CLS1, AG0, LDSSI0, SU0, WGM1, TDMSI0 |
| 1x615664x928 | 1024 | 2 | 81.23 | 84.97 | 95.6% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM1, TDMSI0 |
| 1x18976x187728 | 187776 | 3 | 487.28 | 419.37 | 116.2% | MT16x256x256, MIWT1_4, WG16_8_1, TPSSK, GSU0, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM1, TDMSI0 |
| 1x467584x4256 | 4352 | 1 | 268.56 | 224.22 | 119.8% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR2, PGL2, HPLR0, CLS1, AG0, LDSSI0, SU0, WGM1, TDMSI0 |
| 1x1696x418336 | 418432 | 3 | 102.09 | 86.58 | 117.9% | MT16x256x256, MIWT1_4, WG16_8_1, TPSSK, GSU0, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM1, TDMSI0 |
| 1x108576x23952 | 24064 | 1 | 355.70 | 302.01 | 117.8% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR2, PGL2, HPLR0, CLS1, AG0, LDSSI0, SU0, WGM1, TDMSI0 |
| 1x182656x14736 | 14848 | 0 | 369.52 | 291.50 | 126.8% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR2, PGL1, HPLR0, CLS1, AG0, LDSSI0, SU0, WGM1, TDMSI0 |
| 1x40992x90624 | 90624 | 0 | 424.82 | 391.18 | 108.6% | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGR2, PGL1, HPLR0, CLS1, AG0, LDSSI0, SU0, WGM1, TDMSI0 |
| 1x7632x36352 | 36352 | 4 | 34.66 | 36.59 | 94.7% | MT16x64x512, MIWT1_1, WG16_8_1, TPSN, GSU2, CD1_1, PGR2, PGL1, HPLR0, CLS1, AG0, LDSSI0, SU0, WGM1, TDMSI0 |

## 2026-11-12 sets (`gfx1250_*.yaml` + `tuning/`, `fused_ldaK/` + `tuning_fused_ldaK/`)

Two sets, as agreed for every category: pure GEMM with LDA/LDB padded to 256 B, and fused GEMM with LDA = LDB = K.
Both logic files hold only the 10 sizes of this category (no older library), every kernel ActivationFuncCall 1 (AFC1).

- `gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: pure GEMM + LDA/LDB padding set. ExactLogic for the 10 sizes, 5 solutions.
  The winners were tuned as pure GEMM (no bias / ScaleAlphaVec / activation) with LDA = LDB = ceil(K/128)*128;
  the logic stores them in the fused problem type (Bias + ScaleAlphaVec, ActivationFuncCall true).
- `tuning/M<m>_N<n>_K<k>.yaml`: one Tensile config per size for that set. Pure GEMM,
  `Exact: [M, N, 1, K, M, M, LDA, LDB]` with the padded LDA = LDB. Group 1 = winner, group 2 = previous (10/27 final3) kernel.
- `fused_ldaK/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: fused GEMM without LDA padding set. ExactLogic for the 10 sizes, 10 solutions.
- `tuning_fused_ldaK/M<m>_N<n>_K<k>.yaml`: one Tensile config per size for that set. Fused GEMM (Bias f32 + ScaleAlphaVec,
  activation none, ActivationFuncCall true), `Exact: [M, N, 1, K, M, M, K, K]`. Group 1 = winner, group 2 (if present) = previous kernel.
- Both: EnqueuesPerSync 400 / NumWarmups 160 / NumBenchmarks 5, RotatingBufferSize 384. ExactLogic keys are [M, N, 1, K] only.

## Results (hipblaslt-bench, g04-2 GPU0, ROCm 10.3.0a20261111, develop 12e22a11ed1)

`--rotating 384 --use_gpu_timer --api_method cpp -i 1000`, -j = ~40 ms of warmup, best of 3 reps, no epilogue flags,
LDC = LDD = M, default heuristic (the logic's ExactLogic picks the kernel). vs MAIDAS = MAIDAS us / us;
vs 10/22 develop = 10/22 develop us / us - 1.

Category mean vs MAIDAS: fused GEMM (LDA = K) **94.4%**, pure GEMM + padding (this logic) **110.9%** (the same winners as pure-problem-type kernels 111.6%), best pure kernel at LDA = K 101.3%.
The sheet ("BBS TN OOB exact re-tune Winner" 256B-alignment columns, "OOB status" column D) uses the
pure-problem-type numbers, like the other categories' pure GEMM numbers; "us" below is this logic file as delivered.

### Pure GEMM + LDA/LDB padding (top-level logic)

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | 10/22 develop us | us | vs MAIDAS | vs 10/22 develop | pure problem type us |
|---|---|---|---|---|---|---|---|---|
| 1x1696x418336 | 418432 | 0 | 102.09 | 153.53 | 97.87 | 104.3% | +56.9% | 97.77 |
| 1x7632x36352 | 36352 | 1 | 34.66 | 36.61 | 36.55 | 94.8% | +0.2% | 36.76 |
| 1x18976x187728 | 187776 | 0 | 487.28 | 475.13 | 451.16 | 108.0% | +5.3% | 450.92 |
| 1x40992x90624 | 90624 | 2 | 424.82 | 423.81 | 394.49 | 107.7% | +7.4% | 394.14 |
| 1x107408x5968 | 6016 | 3 | 90.36 | 90.48 | 81.53 | 110.8% | +11.0% | 80.66 |
| 1x108576x23952 | 24064 | 3 | 355.70 | 380.38 | 308.11 | 115.4% | +23.5% | 306.61 |
| 1x182656x14736 | 14848 | 2 | 369.52 | 328.63 | 291.64 | 126.7% | +12.7% | 290.85 |
| 1x467584x4256 | 4352 | 3 | 268.56 | 314.24 | 224.15 | 119.8% | +40.2% | 222.94 |
| 1x489984x17424 | 17536 | 2 | 1152.60 | 1197.60 | 900.98 | 127.9% | +32.9% | 899.18 |
| 1x615664x928 | 1024 | 4 | 81.23 | 121.33 | 87.27 | 93.1% | +39.0% | 83.48 |

### Fused GEMM, LDA = LDB = K (`fused_ldaK/`)

| size (MxNxK) | sol | MAIDAS us | 10/22 develop us | 10/27 after us | us | vs MAIDAS | vs 10/22 develop |
|---|---|---|---|---|---|---|---|
| 1x1696x418336 | 0 | 102.09 | 153.53 | 108.39 | 136.75 | 74.7% | +12.3% |
| 1x7632x36352 | 1 | 34.66 | 36.61 | 35.19 | 37.65 | 92.1% | -2.8% |
| 1x18976x187728 | 2 | 487.28 | 475.13 | 446.30 | 598.70 | 81.4% | -20.6% |
| 1x40992x90624 | 3 | 424.82 | 423.81 | 377.34 | 394.08 | 107.8% | +7.5% |
| 1x107408x5968 | 4 | 90.36 | 90.48 | 88.51 | 92.57 | 97.6% | -2.3% |
| 1x108576x23952 | 5 | 355.70 | 380.38 | 324.58 | 344.37 | 103.3% | +10.5% |
| 1x182656x14736 | 6 | 369.52 | 328.63 | 316.18 | 322.91 | 114.4% | +1.8% |
| 1x467584x4256 | 7 | 268.56 | 314.24 | 237.52 | 253.89 | 105.8% | +23.8% |
| 1x489984x17424 | 8 | 1152.60 | 1197.60 | 995.63 | 1171.59 | 98.4% | +2.2% |
| 1x615664x928 | 9 | 81.23 | 121.33 | 112.63 | 118.09 | 68.8% | +2.7% |

## Winner key parameters

| size | set | kernel |
|---|---|---|
| 1x1696x418336 | pure+pad | MT16x256x256, MIWT1_4, WG16_8_1, TPSSK, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA1, VWB2, SVW1, TDMIM0, AFEM1, SU32 |
| 1x1696x418336 | fused | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU16, CD1_1, PGL1, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x7632x36352 | pure+pad | MT16x64x512, MIWT1_1, WG16_8_1, TPSN, GSU2, CD1_1, PGL1, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x7632x36352 | fused | MT16x32x256, MIWT1_1, WG16_4_1, TPSN, GSU3, CD1_1, PGL2, HPLR0, LDSSI0, SS0, VWA1, VWB1, SVW8, TDMIM0, AFEM1, SU0 |
| 1x18976x187728 | pure+pad | MT16x256x256, MIWT1_4, WG16_8_1, TPSSK, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA1, VWB2, SVW1, TDMIM0, AFEM1, SU32 |
| 1x18976x187728 | fused | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL2, HPLR0, LDSSI0, SS0, VWA1, VWB1, SVW8, TDMIM0, AFEM1, SU0 |
| 1x40992x90624 | pure+pad | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL1, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x40992x90624 | fused | MT16x192x256, MIWT1_3, WG16_8_1, TPSSK, GSU0, CD1_1, PGL1, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x107408x5968 | pure+pad | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL2, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x107408x5968 | fused | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL2, HPLR0, LDSSI0, SS0, VWA1, VWB1, SVW8, TDMIM0, AFEM1, SU0 |
| 1x108576x23952 | pure+pad | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL2, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x108576x23952 | fused | MT16x64x512, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL2, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x182656x14736 | pure+pad | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL1, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x182656x14736 | fused | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL2, HPLR0, LDSSI0, SS0, VWA1, VWB1, SVW8, TDMIM0, AFEM1, SU0 |
| 1x467584x4256 | pure+pad | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL2, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x467584x4256 | fused | MT16x64x256, MIWT1_1, WG16_8_1, TPSSK, GSU0, CD1_1, PGL2, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x489984x17424 | pure+pad | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL1, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x489984x17424 | fused | MT16x192x256, MIWT1_3, WG16_8_1, TPSN, GSU1, CD1_1, PGL1, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU0 |
| 1x615664x928 | pure+pad | MT16x64x256, MIWT1_1, WG16_8_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA1, VWB1, SVW1, TDMIM0, AFEM1, SU32 |
| 1x615664x928 | fused | MT16x256x256, MIWT1_4, WG16_8_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA1, VWB2, SVW1, TDMIM0, AFEM1, SU32 |

## Requirements / notes

- gfx1250 (256 CUs), Tensile with TDM, StreamK, ClusterDim and AdaptiveGemm support.
  TensileCreateLibrary --architecture=gfx1250 on each logic file (develop 12e22a11ed1): 0 rejects, AFC1 kernels only.
- 10/27 after us is the 1027C sheet column (measured with HIPBLASLT_BENCH_FREQ_ALL=true, full develop library);
  the new numbers leave FREQ_ALL unset, and memory-bound sizes measure slower than 10/27 this way.
- Correctness: hipblaslt-bench --verify_strict with an f32 bias vector + ScaleAlpha vector on every delivered kernel
  of both sets, forced by solution index on reduced sizes (dimensions above 2048 become 1024 + (x mod 512));
  category 14 also at full size. All pass (max norm_error 3.3e-05). The heuristic picked the ExactLogic winner for all sizes.
- The tuning configs were generated from the winning solutions (one ForkParameters step per kernel);
  they were not re-run with the Tensile client on 20261111. The numbers above are hipblaslt-bench.
