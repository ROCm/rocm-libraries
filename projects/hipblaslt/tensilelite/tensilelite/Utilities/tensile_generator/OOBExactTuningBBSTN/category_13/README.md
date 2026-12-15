# OOB BBS TN exact tuning, category 13 (Very Large GEMMs; gfx1250, BF16 in/out, FP32 compute, TN)

Only `fused_ldaPadded/` is kept (logic + tuning configs). The pure GEMM + padding set (top-level `gfx1250_*.yaml` + `tuning/`)
and `fused_ldaK/` + `tuning_fused_ldaK/` were removed on 2026-12-15; the sections below that describe them are history
(last version: commit 3d6347dc5ed).

## 2026-12-15 update: 20261214 winners with icache rotate (`fused_ldaPadded/`)

- **Requires** develop 3d1e51d52be or later. The solutions have AssignedDerivedParameters false: TensileCreateLibrary derives the rest (MacroTile, LDS layout, TDM store padding) and older trees derive them differently.
- Checked on develop 3d1e51d52be: TensileCreateLibrary --architecture=gfx1250 on the logic file gives 0 rejects and every size maps to its ExactLogic kernel;
  hipblaslt-bench `--verify_strict` with these kernels passes for all 10 sizes.
- Kernels: the fused GEMM kernels (Bias + ScaleAlphaVec + hipblaslt_all activation, ActivationFuncCall true, CompactLoopStore 1), no SwizzleTensorA/B, called as the **pure GEMM problem**: bias / ScaleAlphaVec null, activation none, LDA = LDB = ceil(K/128)*128 (256 B), LDC = LDD = M padded to 128.
- `fused_ldaPadded/logic/`: the 20261214 winners, ExactLogic [M, N, 1, K] for the 10 sizes, 10 solutions. They are the kernels of the
  Excel column "20261214 Winner (g04-2 gpu0) - 256B alignment for LDA/LDB/LDD + Icache_rotate (Fused GEMM kernel + Pure GEMM problem)".
  - 5 of 10: cg13 BEST (develop rebuild of the 11/24 kernel).
  - 2 of 10: MT256x288 from its own MT256x352 kernel, WGM 4, AID -2 (cg13 Y sweep).
  - 1 of 10: cg13 BEST (develop rebuild of the 11/24 kernel, TDM store SourceSwap 0 + VectorWidthA 4 + AID -2).
  - 1 of 10: 13120's MT320x256 kernel, ClusterDim 1x2, WGM 1, AID -2, PrefetchGL2 0 (cg13 R sweep).
  - 1 of 10: MT256x256 ClusterDim 1x2 from its own kernel (cg13 MT-table shape G1).
- `fused_ldaPadded/tuning/M<m>_N<n>_K<k>.yaml`: replaces the 2026-12-01 retune configs (10 files). One Tensile config per size,
  with the winner and the kernel it replaced pinned (not a search):
  - RotatingBufferSize 384, IcacheRotateCopies 16, ICacheFlush [false], Exact sizes with the strides above (`[M, N, 1, K, LDD, LDC, LDA, LDB]`), BiasTypeArgs [s], ActivationArgs none.
  - group 1 = the 20261214 winner;
  - group 2 = the kernel of the previous `fused_ldaPadded/logic` (commit 3d6347dc5ed); left out where it is the same kernel.
  - The header comment of each file says what each group is. The 2026-12-08 column kernels are not here: they were never in logic form.
  - Checked: Tensile (GenerateSourcesAndExit) builds exactly the winner kernel from group 1 and one kernel per group.

Category mean vs MAIDAS: **82.8%** (20261208 Winner + Icache_rotate column: 80.2%).

hipblaslt-bench, g04-2 GPU0, 2026-12-14/15, develop 3d1e51d52be, ROCm 10.3.0a20261130:
`--rotating 384 --icache_rotate 16 --use_gpu_timer --api_method cpp -i 1000`, -j as delivered, no flush, median of 3 interleaved reps, no epilogue flags. vs MAIDAS = MAIDAS us / us; 1208 = the 20261208 Winner + Icache_rotate column; spread = slowest / fastest rep - 1.

| size (MxNxK) | LDA | LDB | LDC=LDD | sol | MAIDAS us | us | vs MAIDAS | 1208 vs MAIDAS | spread | kernel |
|---|---|---|---|---|---|---|---|---|---|---|
| 11312x12368x8928 | 8960 | 8960 | 11392 | 0 | 738.52 | 889.93 | 83.0% | 79.4% | 0.6% | MT256x288x128, MIWT8_9, WG32_4_1, TPSN, GSU1, CD2_4, CAIDM-2, PGR2, PGL1, HPLR1, CLS1, AG0, LDSSI1, SS0, SU0, WGM4, VWA8, VWB1, TDMSI1 |
| 13952x14736x13616 | 13696 | 13696 | 13952 | 1 | 1635.25 | 1987.81 | 82.3% | 83.7% | 0.2% | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD4_4, PGR2, PGL1, HPLR1, CLS1, AG0, LDSSI1, SS1, SU0, WGM16, VWA8, VWB1, TDMSI1 |
| 13328x15344x10080 | 10112 | 10112 | 13440 | 2 | 1212.13 | 1494.37 | 81.1% | 77.8% | 0.1% | MT256x320x128, MIWT8_10, WG32_4_1, TPSN, GSU1, CD1_2, CAIDM-2, PGR2, PGL0, HPLR1, CLS1, AG0, LDSSI1, SS1, SU0, WGM32, VWA8, VWB2, TDMSI1 |
| 9344x13600x13344 | 13440 | 13440 | 9344 | 3 | 999.09 | 1224.02 | 81.6% | 84.4% | 0.2% | MT256x320x128, MIWT8_10, WG32_4_1, TPSN, GSU1, CD4_4, PGR2, PGL2, HPLR1, CLS1, AG0, LDSSI1, SS1, SU0, WGM1, VWA8, VWB2, TDMSI1 |
| 13568x12752x9328 | 9344 | 9344 | 13568 | 4 | 947.76 | 1162.04 | 81.6% | 78.2% | 0.1% | MT256x320x128, MIWT8_10, WG32_4_1, TPSN, GSU1, CD4_4, CAIDM-2, PGR2, PGL2, HPLR1, CLS1, AG0, LDSSI1, SS0, SU0, WGM4, VWA4, VWB2, TDMSI1 |
| 11840x8576x11360 | 11392 | 11392 | 11904 | 5 | 676.05 | 758.52 | 89.1% | 90.4% | 0.2% | MT320x256x128, MIWT10_8, WG32_4_1, TPSN, GSU1, CD1_2, CAIDM-2, PGR2, PGL0, HPLR1, CLS1, AG0, LDSSI0, SS0, SU0, WGM1, VWA2, VWB4, TDMSI1 |
| 8816x9968x15312 | 15360 | 15360 | 8832 | 6 | 787.56 | 955.36 | 82.4% | 78.3% | 0.1% | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR1, CLS1, AG0, LDSSI1, SS1, SU0, WGM16, VWA8, VWB1, TDMSI1 |
| 8224x11424x14160 | 14208 | 14208 | 8320 | 7 | 800.44 | 991.47 | 80.7% | 75.8% | 0.1% | MT256x256x128, MIWT8_8, WG32_4_1, TPSN, GSU1, CD1_2, PGR2, PGL0, HPLR1, CLS1, AG0, LDSSI1, SS1, SU0, WGM16, VWA8, VWB4, TDMSI1 |
| 10080x12480x11120 | 11136 | 11136 | 10112 | 8 | 823.30 | 989.41 | 83.2% | 76.9% | 0.2% | MT256x288x128, MIWT8_9, WG32_4_1, TPSN, GSU1, CD4_4, CAIDM-2, PGR2, PGL1, HPLR1, CLS1, AG0, LDSSI1, SS0, SU0, WGM4, VWA8, VWB1, TDMSI1 |
| 13120x13264x14880 | 14976 | 14976 | 13184 | 9 | 1510.57 | 1821.63 | 82.9% | 77.0% | 0.0% | MT320x256x128, MIWT10_8, WG32_4_1, TPSN, GSU1, CD4_4, CAIDM-2, PGR2, PGL2, HPLR1, CLS1, AG0, LDSSI0, SS0, SU0, WGM16, VWA2, VWB4, TDMSI1 |

## 2026-12-01 update: new `fused_ldaPadded/`

- **Requires** develop with TailFolding (PR #16312) and TDMStoreInst (PR #15133); both are merged.
  Checked on develop dcf16fde1c0: TensileCreateLibrary --architecture=gfx1250 on the logic file gives 0 rejects,
  and every size maps to its ExactLogic kernel.
- Kernels: the fused GEMM kernels (Bias + ScaleAlphaVec + hipblaslt_all activation, ActivationFuncCall true,
  CompactLoopStore 1), no SwizzleTensorA/B, called as the **pure GEMM problem**:
  bias / ScaleAlphaVec null, activation none, LDA = LDB = ceil(K/128)*128 (256 B), LDC = LDD = M.
- `fused_ldaPadded/logic/`: the 20261127 winners, ExactLogic [M, N, 1, K] for the 10 sizes, 10 solutions.
  They are the kernels of the Excel column "20261127 Winner (g04-2 gpu0) - 256B alignment (Fused GEMM kernel + Pure GEMM problem)".
- `fused_ldaPadded/tuning/M<m>_N<n>_K<k>.yaml`: the TailFolding retune of each winner (Tensile client, 2026-12-01).
  - Step 1 (round 1): one-parameter forks of the winner over MT, DepthU, PrefetchGlobalRead 1/2, HalfPLR, PrefetchGL2,
    ClusterDim, TileProcessingStrategy None / DataParallel / StreamK, GlobalSplitU and WorkGroup[2] (LSU).
  - Step 2 (round 2, only where a round-1 fork beat the winner by > 0.2%): those forks alone, in pairs and all together.
  - Group 1 of each step is the winner. The client call is the fused problem (f32 bias + ScaleAlphaVec, activation none).
- The retune winners are being evaluated with hipblaslt-bench on the pure problem (GPU0); this logic is updated when that is done.

Category geomean vs MAIDAS (20261127 column): **78.8%**.

hipblaslt-bench, g04-2 GPU0, 2026-11-27, develop c94083386fe, ROCm 10.3.0a20261126:
`--rotating 384 --use_gpu_timer --api_method cpp -i 1000`, median of 3 reps, no epilogue flags. vs MAIDAS = MAIDAS us / us.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | us | vs MAIDAS | kernel |
|---|---|---|---|---|---|---|
| 11312x12368x8928 | 8960 | 0 | 738.52 | 950.34 | 77.7% | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD2_4, PGR2, PGL1, HPLR1, CLS1, AG0, LDSSI1, SU0, WGM4, TDMSI0 |
| 13952x14736x13616 | 13696 | 1 | 1635.25 | 2118.56 | 77.2% | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_2, PGR2, PGL1, HPLR1, CLS1, AG0, LDSSI1, SU0, WGM16, TDMSI0 |
| 13328x15344x10080 | 10112 | 2 | 1212.13 | 1547.64 | 78.3% | MT256x320x128, MIWT8_10, WG32_4_1, TPSN, GSU1, CD1_2, PGR2, PGL1, HPLR1, CLS1, AG0, LDSSI1, SU0, WGM32, TDMSI0 |
| 9344x13600x13344 | 13440 | 3 | 999.09 | 1258.28 | 79.4% | MT256x320x128, MIWT8_10, WG32_4_1, TPSN, GSU1, CD2_4, PGR2, PGL2, HPLR1, CLS1, AG0, LDSSI1, SU0, WGM1, TDMSI0 |
| 13568x12752x9328 | 9344 | 4 | 947.76 | 1197.04 | 79.2% | MT256x320x128, MIWT8_10, WG32_4_1, TPSN, GSU1, CD4_4, PGR2, PGL2, HPLR1, CLS1, AG0, LDSSI1, SU0, WGM4, TDMSI0 |
| 11840x8576x11360 | 11392 | 5 | 676.05 | 785.13 | 86.1% | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD2_2, PGR2, PGL2, HPLR1, CLS1, AG0, LDSSI0, SU0, WGM1, TDMSI0 |
| 8816x9968x15312 | 15360 | 6 | 787.56 | 1008.18 | 78.1% | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL1, HPLR1, CLS1, AG0, LDSSI1, SU0, WGM16, TDMSI0 |
| 8224x11424x14160 | 14208 | 7 | 800.44 | 1034.69 | 77.4% | MT256x256x128, MIWT8_8, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL2, HPLR1, CLS1, AG0, LDSSI1, SU0, WGM16, TDMSI0 |
| 10080x12480x11120 | 11136 | 8 | 823.30 | 1075.46 | 76.5% | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD2_2, PGR2, PGL1, HPLR1, CLS1, AG0, LDSSI1, SU0, WGM4, TDMSI0 |
| 13120x13264x14880 | 14976 | 9 | 1510.57 | 1935.36 | 78.0% | MT320x256x128, MIWT10_8, WG32_4_1, TPSN, GSU1, CD4_4, PGR2, PGL2, HPLR1, CLS1, AG0, LDSSI0, SU0, WGM16, TDMSI0 |

## 2026-11-12 sets (`gfx1250_*.yaml` + `tuning/`, `fused_ldaK/` + `tuning_fused_ldaK/`)

Two sets, as agreed for every category: pure GEMM with LDA/LDB padded to 256 B, and fused GEMM with LDA = LDB = K.
Both logic files hold only the 10 sizes of this category (no older library), every kernel ActivationFuncCall 1 (AFC1).

- `gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: pure GEMM + LDA/LDB padding set. ExactLogic for the 10 sizes, 8 solutions.
  The winners were tuned as pure GEMM (no bias / ScaleAlphaVec / activation) with LDA = LDB = ceil(K/128)*128;
  the logic stores them in the fused problem type (Bias + ScaleAlphaVec, ActivationFuncCall true).
- `tuning/M<m>_N<n>_K<k>.yaml`: one Tensile config per size for that set. Pure GEMM,
  `Exact: [M, N, 1, K, M, M, LDA, LDB]` with the padded LDA = LDB. Group 1 = winner, group 2 = previous (10/27 final3) kernel.
- `fused_ldaK/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: fused GEMM without LDA padding set. ExactLogic for the 10 sizes, 4 solutions.
- `tuning_fused_ldaK/M<m>_N<n>_K<k>.yaml`: one Tensile config per size for that set. Fused GEMM (Bias f32 + ScaleAlphaVec,
  activation none, ActivationFuncCall true), `Exact: [M, N, 1, K, M, M, K, K]`. Group 1 = winner, group 2 (if present) = previous kernel.
- Both: EnqueuesPerSync 400 / NumWarmups 160 / NumBenchmarks 5, RotatingBufferSize 384. ExactLogic keys are [M, N, 1, K] only.

## Results (hipblaslt-bench, g04-2 GPU0, ROCm 10.3.0a20261111, develop 12e22a11ed1)

`--rotating 384 --use_gpu_timer --api_method cpp -i 1000`, -j = ~40 ms of warmup, best of 3 reps, no epilogue flags,
LDC = LDD = M, default heuristic (the logic's ExactLogic picks the kernel). vs MAIDAS = MAIDAS us / us;
vs 10/22 develop = 10/22 develop us / us - 1.

Category mean vs MAIDAS: fused GEMM (LDA = K) **61.2%**, pure GEMM + padding (this logic) **70.1%** (the same winners as pure-problem-type kernels 73.9%), best pure kernel at LDA = K 63.8%.
The sheet ("BBS TN OOB exact re-tune Winner" 256B-alignment columns, "OOB status" column D) uses the
pure-problem-type numbers, like the other categories' pure GEMM numbers; "us" below is this logic file as delivered.

### Pure GEMM + LDA/LDB padding (top-level logic)

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | 10/22 develop us | us | vs MAIDAS | vs 10/22 develop | pure problem type us |
|---|---|---|---|---|---|---|---|---|
| 8224x11424x14160 | 14208 | 0 | 800.44 | 1436.22 | 1122.01 | 71.3% | +28.0% | 1084.85 |
| 8816x9968x15312 | 15360 | 1 | 787.56 | 1496.89 | 1153.60 | 68.3% | +29.8% | 1086.40 |
| 9344x13600x13344 | 13440 | 2 | 999.09 | 1711.61 | 1401.37 | 71.3% | +22.1% | 1370.25 |
| 10080x12480x11120 | 11136 | 0 | 823.30 | 1577.16 | 1277.29 | 64.5% | +23.5% | 1187.11 |
| 11312x12368x8928 | 8960 | 2 | 738.52 | 1348.57 | 1085.82 | 68.0% | +24.2% | 1055.41 |
| 11840x8576x11360 | 11392 | 3 | 676.05 | 1237.69 | 931.17 | 72.6% | +32.9% | 846.29 |
| 13120x13264x14880 | 14976 | 4 | 1510.57 | 2464.11 | 2046.35 | 73.8% | +20.4% | 1933.22 |
| 13328x15344x10080 | 10112 | 5 | 1212.13 | 2453.06 | 1825.93 | 66.4% | +34.3% | 1694.64 |
| 13568x12752x9328 | 9344 | 6 | 947.76 | 1757.93 | 1292.28 | 73.3% | +36.0% | 1250.84 |
| 13952x14736x13616 | 13696 | 7 | 1635.25 | 2953.81 | 2287.41 | 71.5% | +29.1% | 2178.32 |

### Fused GEMM, LDA = LDB = K (`fused_ldaK/`)

| size (MxNxK) | sol | MAIDAS us | 10/22 develop us | 10/27 after us | us | vs MAIDAS | vs 10/22 develop |
|---|---|---|---|---|---|---|---|
| 8224x11424x14160 | 0 | 800.44 | 1436.22 | 1305.45 | 1342.61 | 59.6% | +7.0% |
| 8816x9968x15312 | 1 | 787.56 | 1496.89 | 1263.34 | 1272.97 | 61.9% | +17.6% |
| 9344x13600x13344 | 2 | 999.09 | 1711.61 | 1570.89 | 1596.70 | 62.6% | +7.2% |
| 10080x12480x11120 | 3 | 823.30 | 1577.16 | 1385.38 | 1406.25 | 58.5% | +12.2% |
| 11312x12368x8928 | 3 | 738.52 | 1348.57 | 1144.87 | 1216.68 | 60.7% | +10.8% |
| 11840x8576x11360 | 3 | 676.05 | 1237.69 | 1042.85 | 1024.15 | 66.0% | +20.9% |
| 13120x13264x14880 | 3 | 1510.57 | 2464.11 | 2371.26 | 2439.56 | 61.9% | +1.0% |
| 13328x15344x10080 | 3 | 1212.13 | 2453.06 | 2169.50 | 2127.71 | 57.0% | +15.3% |
| 13568x12752x9328 | 3 | 947.76 | 1757.93 | 1466.21 | 1516.95 | 62.5% | +15.9% |
| 13952x14736x13616 | 3 | 1635.25 | 2953.81 | 2714.45 | 2663.25 | 61.4% | +10.9% |

## Winner key parameters

| size | set | kernel |
|---|---|---|
| 8224x11424x14160 | pure+pad | MT256x256x128, MIWT8_8, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI1, SS1, VWA8, VWB4, SVW8, TDMIM1, AFEM8, SU0 |
| 8224x11424x14160 | fused | MT256x256x128, MIWT8_8, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM1, AFEM8, SU0 |
| 8816x9968x15312 | pure+pad | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |
| 8816x9968x15312 | fused | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA4, VWB1, SVW4, TDMIM0, AFEM1, SU32 |
| 9344x13600x13344 | pure+pad | MT256x256x128, MIWT8_8, WG32_4_1, TPSN, GSU1, CD2_2, PGL2, HPLR1, LDSSI1, SS1, VWA8, VWB4, SVW8, TDMIM1, AFEM8, SU0 |
| 9344x13600x13344 | fused | MT224x384x128, MIWT14_6, WG16_8_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA2, VWB2, SVW2, TDMIM0, AFEM1, SU32 |
| 10080x12480x11120 | pure+pad | MT256x256x128, MIWT8_8, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI1, SS1, VWA8, VWB4, SVW8, TDMIM1, AFEM8, SU0 |
| 10080x12480x11120 | fused | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |
| 11312x12368x8928 | pure+pad | MT256x256x128, MIWT8_8, WG32_4_1, TPSN, GSU1, CD2_2, PGL2, HPLR1, LDSSI1, SS1, VWA8, VWB4, SVW8, TDMIM1, AFEM8, SU0 |
| 11312x12368x8928 | fused | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |
| 11840x8576x11360 | pure+pad | MT320x256x128, MIWT10_8, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA2, VWB4, SVW2, TDMIM0, AFEM1, SU0 |
| 11840x8576x11360 | fused | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |
| 13120x13264x14880 | pure+pad | MT320x256x128, MIWT10_8, WG32_4_1, TPSN, GSU1, CD4_4, PGL2, HPLR1, LDSSI0, SS1, VWA2, VWB4, SVW2, TDMIM0, AFEM1, SU0 |
| 13120x13264x14880 | fused | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |
| 13328x15344x10080 | pure+pad | MT320x256x128, MIWT10_8, WG32_4_1, TPSN, GSU1, CD2_2, PGL2, HPLR1, LDSSI0, SS1, VWA2, VWB4, SVW2, TDMIM0, AFEM1, SU0 |
| 13328x15344x10080 | fused | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |
| 13568x12752x9328 | pure+pad | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD2_2, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |
| 13568x12752x9328 | fused | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |
| 13952x14736x13616 | pure+pad | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD2_2, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |
| 13952x14736x13616 | fused | MT256x352x128, MIWT8_11, WG32_4_1, TPSN, GSU1, CD1_1, PGL2, HPLR1, LDSSI0, SS1, VWA8, VWB1, SVW8, TDMIM1, AFEM8, SU0 |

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
- Fused set: 8 sizes moved from the 10/27 kernel to an AFC1 CD1_1 candidate: 11312x12368x8928, 13568x12752x9328 and 8224x11424x14160 because their 10/27 kernels were AFC0, the others because the candidate was faster. Group 2 of their tuning config is the 10/27 kernel.
- These compute-bound sizes vary with clock: the slowest and fastest of the 3 reps differ by up to 1% on one size and set (0.5% on average).
