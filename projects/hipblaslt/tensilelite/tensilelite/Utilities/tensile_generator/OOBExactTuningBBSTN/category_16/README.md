# OOB BBS TN exact tuning, category 16 (K = 1; gfx1250, BF16 in/out, FP32 compute, TN)

Only `fused_ldaPadded/` is kept (logic + tuning configs). The pure GEMM + padding set (top-level `gfx1250_*.yaml` + `tuning/`)
and `fused_ldaK/` + `tuning_fused_ldaK/` were removed on 2026-12-15; the sections below that describe them are history
(last version: commit 3d6347dc5ed).

## 2026-12-15 update: 20261214 winners with icache rotate (`fused_ldaPadded/`)

- **Requires** develop 3d1e51d52be or later. The solutions have AssignedDerivedParameters false: TensileCreateLibrary derives the rest (MacroTile, LDS layout, TDM store padding) and older trees derive them differently.
  The NT file also needs PR #17667 (open), which sends TN calls with K = 1 to the NT kernels.
- Checked on develop 3d1e51d52be: TensileCreateLibrary --architecture=gfx1250 on the NT logic file gives 0 rejects and every size maps to its ExactLogic kernel;
  hipblaslt-bench `--verify_strict` with these kernels passes for 4 sizes (639824x1408, 12912x36976, 640x1020544, 172256x5152); the other 6 have C too large for the 100 GB memory limit of the bench host and were not verified.
- Kernels: the best NT K = 1 kernels, fused problem type (Bias + ScaleAlphaVec + hipblaslt_all activation, ActivationFuncCall false, CompactLoopStore 1), called as the pure GEMM problem with NT arguments: LDA = M, LDB = N, LDC = LDD = M padded to 128.
- `fused_ldaPadded/logic/gfx1250_Cijk_Ailk_Bjlk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml` (new, NT): the 20261214 winners, ExactLogic [M, N, 1, K] for the 10 sizes, 3 solutions. They are the kernels of the
  Excel column "20261214 Winner (g04-2 gpu0) - 256B alignment for LDA/LDB/LDD + Icache_rotate (Fused GEMM kernel + Pure GEMM problem)".
  - 10 of 10: best NT K = 1 kernel (k1ntbest).
- `fused_ldaPadded/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml` (TN) is the 11/27 file, unchanged.
  develop 3d1e51d52be rejects its solution 6 (172256x5152, MT128x128x32: TDM cache hints that no tensor_load_to_lds carries, TDMFuse 0),
  so on that develop the NT file is the one to build.
- `fused_ldaPadded/tuning/M<m>_N<n>_K<k>.yaml`: replaces the 2026-12-01 retune configs (10 files). One Tensile config per size,
  with the winner and the kernel it replaced pinned (not a search):
  - RotatingBufferSize 384, IcacheRotateCopies 16, ICacheFlush [false], Exact sizes with the strides above (`[M, N, 1, K, LDD, LDC, LDA, LDB]`), BiasTypeArgs [s], ActivationArgs none.
  - group 1 = the 20261214 winner (NT problem type);
  - group 2 = the kernel of the previous TN logic (commit 3d6347dc5ed) in a TN problem block with LDA = LDB = 128;
    172256x5152 has no group 2, since develop 3d1e51d52be rejects that kernel (see above).
  - The header comment of each file says what each group is. The 2026-12-08 column kernels are not here: they were never in logic form.
  - Checked: Tensile (GenerateSourcesAndExit) builds exactly the winner kernel from group 1 and one kernel per group.

Category mean vs MAIDAS: **73.8%** (20261208 Winner + Icache_rotate column: 31.5%).

hipblaslt-bench, g04-2 GPU0, 2026-12-14/15, develop 3d1e51d52be, ROCm 10.3.0a20261130:
`--rotating 384 --icache_rotate 16 --use_gpu_timer --api_method cpp -i 1000`, -j as delivered, no flush, median of 3 interleaved reps, no epilogue flags. vs MAIDAS = MAIDAS us / us; 1208 = the 20261208 Winner + Icache_rotate column; spread = slowest / fastest rep - 1.

| size (MxNxK) | LDA | LDB | LDC=LDD | sol | MAIDAS us | us | vs MAIDAS | 1208 vs MAIDAS | spread | kernel |
|---|---|---|---|---|---|---|---|---|---|---|
| 639824x1408x1 | 639824 | 1408 | 639872 | 0 | 133.74 | 168.90 | 79.2% | 32.3% | 0.2% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |
| 12912x36976x1 | 12912 | 36976 | 12928 | 0 | 66.52 | 92.52 | 71.9% | 31.7% | 0.1% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |
| 640x1020544x1 | 640 | 1020544 | 640 | 1 | 88.60 | 126.86 | 69.8% | 30.5% | 0.4% | MT128x256x32, MIWT4_8, WG32_4_1, TPSN, GSU1, CD1_1, PGR1, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |
| 2080x1033808x1 | 2080 | 1033808 | 2176 | 1 | 311.43 | 454.53 | 68.5% | 27.8% | 0.4% | MT128x256x32, MIWT4_8, WG32_4_1, TPSN, GSU1, CD1_1, PGR1, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |
| 227056x19424x1 | 227056 | 19424 | 227072 | 0 | 596.33 | 791.37 | 75.3% | 34.5% | 0.4% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |
| 414944x7088x1 | 414944 | 7088 | 414976 | 0 | 407.03 | 538.27 | 75.6% | 30.7% | 0.1% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |
| 169552x16384x1 | 169552 | 16384 | 169600 | 0 | 377.28 | 504.91 | 74.7% | 34.3% | 0.4% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |
| 22256x233872x1 | 22256 | 233872 | 22272 | 2 | 699.02 | 943.70 | 74.1% | 31.2% | 0.6% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |
| 56624x55664x1 | 56624 | 55664 | 56704 | 0 | 424.00 | 572.55 | 74.1% | 32.0% | 0.6% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |
| 172256x5152x1 | 172256 | 5152 | 172288 | 0 | 125.67 | 169.13 | 74.3% | 30.0% | 0.1% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SS0, SU32, WGM1, VWA1, VWB1, TDMSI1 |

## 2026-12-01 update: new `fused_ldaPadded/`

- **Requires** develop with TailFolding (PR #16312) and TDMStoreInst (PR #15133); both are merged.
  Checked on develop dcf16fde1c0: TensileCreateLibrary --architecture=gfx1250 on the logic file gives 0 rejects,
  and every size maps to its ExactLogic kernel.
- Kernels: the fused GEMM kernels (Bias + ScaleAlphaVec + hipblaslt_all activation, ActivationFuncCall true,
  CompactLoopStore 1), no SwizzleTensorA/B, called as the **pure GEMM problem**:
  bias / ScaleAlphaVec null, activation none, LDA = LDB = ceil(K/128)*128 (256 B), LDC = LDD = M.
- `fused_ldaPadded/logic/`: the 20261127 winners, ExactLogic [M, N, 1, K] for the 10 sizes, 7 solutions.
  They are the kernels of the Excel column "20261127 Winner (g04-2 gpu0) - 256B alignment (Fused GEMM kernel + Pure GEMM problem)".
- `fused_ldaPadded/tuning/M<m>_N<n>_K<k>.yaml`: the TailFolding retune of each winner (Tensile client, 2026-12-01).
  - Step 1 (round 1): one-parameter forks of the winner over MT, DepthU, PrefetchGlobalRead 1/2, HalfPLR, PrefetchGL2,
    ClusterDim, TileProcessingStrategy None / DataParallel / StreamK, GlobalSplitU and WorkGroup[2] (LSU).
  - Step 2 (round 2, only where a round-1 fork beat the winner by > 0.2%): those forks alone, in pairs and all together.
  - Group 1 of each step is the winner. The client call is the fused problem (f32 bias + ScaleAlphaVec, activation none).
- The retune winners are being evaluated with hipblaslt-bench on the pure problem (GPU0); this logic is updated when that is done.

Category geomean vs MAIDAS (20261127 column): **28.4%**.

hipblaslt-bench, g04-2 GPU0, 2026-11-27, develop c94083386fe, ROCm 10.3.0a20261126:
`--rotating 384 --use_gpu_timer --api_method cpp -i 1000`, median of 3 reps, no epilogue flags. vs MAIDAS = MAIDAS us / us.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | us | vs MAIDAS | kernel |
|---|---|---|---|---|---|---|
| 639824x1408x1 | 128 | 0 | 133.74 | 450.55 | 29.7% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM1, TDMSI0 |
| 12912x36976x1 | 128 | 1 | 66.52 | 243.06 | 27.4% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM8, TDMSI0 |
| 640x1020544x1 | 128 | 2 | 88.60 | 298.65 | 29.7% | MT128x256x32, MIWT4_8, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM8, TDMSI0 |
| 2080x1033808x1 | 128 | 3 | 311.43 | 1214.64 (*) | 25.6% | MT128x128x32, MIWT4_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM1, TDMSI1 |
| 227056x19424x1 | 128 | 4 | 596.33 | 2090.56 | 28.5% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM1, TDMSI0 |
| 414944x7088x1 | 128 | 5 | 407.03 | 1410.83 | 28.8% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM1, TDMSI0 |
| 169552x16384x1 | 128 | 5 | 377.28 | 1356.30 | 27.8% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM1, TDMSI0 |
| 22256x233872x1 | 128 | 1 | 699.02 | 2425.68 | 28.8% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM8, TDMSI0 |
| 56624x55664x1 | 128 | 1 | 424.00 | 1453.91 | 29.2% | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM8, TDMSI0 |
| 172256x5152x1 | 128 | 6 | 125.67 | 438.69 (*) | 28.6% | MT128x128x32, MIWT4_4, WG32_4_1, TPSN, GSU1, CD1_1, PGR2, PGL0, HPLR0, CLS1, AG0, LDSSI0, SU32, WGM1, TDMSI1 |

(*) This winner sets TDMStoreInst 1. Develop c94083386fe did not have TDMStoreInst yet, so the 20261127
number is for the kernel without TDM stores; on develop with #15133 the same logic builds the TDM-store kernel (TDMSI1).

## 2026-11-12 sets (`gfx1250_*.yaml` + `tuning/`, `fused_ldaK/` + `tuning_fused_ldaK/`)

Two sets, as agreed for every category: pure GEMM with LDA/LDB padded to 256 B, and fused GEMM with LDA = LDB = K.
Both logic files hold only the 10 sizes of this category (no older library), every kernel ActivationFuncCall 1 (AFC1).

- `gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: pure GEMM + LDA/LDB padding set. ExactLogic for the 10 sizes, 6 solutions.
  The winners were tuned as pure GEMM (no bias / ScaleAlphaVec / activation) with LDA = LDB = ceil(K/128)*128;
  the logic stores them in the fused problem type (Bias + ScaleAlphaVec, ActivationFuncCall true).
- `tuning/M<m>_N<n>_K<k>.yaml`: one Tensile config per size for that set. Pure GEMM,
  `Exact: [M, N, 1, K, M, M, LDA, LDB]` with the padded LDA = LDB. Group 1 = winner, group 2 = previous (10/27 final3) kernel.
- `fused_ldaK/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: fused GEMM without LDA padding set. ExactLogic for the 10 sizes, 6 solutions.
- `tuning_fused_ldaK/M<m>_N<n>_K<k>.yaml`: one Tensile config per size for that set. Fused GEMM (Bias f32 + ScaleAlphaVec,
  activation none, ActivationFuncCall true), `Exact: [M, N, 1, K, M, M, K, K]`. Group 1 = winner, group 2 (if present) = previous kernel.
- Both: EnqueuesPerSync 400 / NumWarmups 160 / NumBenchmarks 5, RotatingBufferSize 384. ExactLogic keys are [M, N, 1, K] only.

## Results (hipblaslt-bench, g04-2 GPU0, ROCm 10.3.0a20261111, develop 12e22a11ed1)

`--rotating 384 --use_gpu_timer --api_method cpp -i 1000`, -j = ~40 ms of warmup, best of 3 reps, no epilogue flags,
LDC = LDD = M, default heuristic (the logic's ExactLogic picks the kernel). vs MAIDAS = MAIDAS us / us;
vs 10/22 develop = 10/22 develop us / us - 1.

Category mean vs MAIDAS: fused GEMM (LDA = K) **25.1%**, pure GEMM + padding (this logic) **24.5%** (the same winners as pure-problem-type kernels 29.1%), best pure kernel at LDA = K 30.7%.
The sheet ("BBS TN OOB exact re-tune Winner" 256B-alignment columns, "OOB status" column D) uses the
pure-problem-type numbers, like the other categories' pure GEMM numbers; "us" below is this logic file as delivered.

### Pure GEMM + LDA/LDB padding (top-level logic)

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | 10/22 develop us | us | vs MAIDAS | vs 10/22 develop | pure problem type us |
|---|---|---|---|---|---|---|---|---|
| 640x1020544x1 | 128 | 0 | 88.60 | 572.97 | 377.76 | 23.5% | +51.7% | 303.89 |
| 2080x1033808x1 | 128 | 1 | 311.43 | 1713.15 | 1368.17 | 22.8% | +25.2% | 1217.86 |
| 12912x36976x1 | 128 | 2 | 66.52 | 438.05 | 278.44 | 23.9% | +57.3% | 235.49 |
| 22256x233872x1 | 128 | 3 | 699.02 | 4118.91 | 2869.31 | 24.4% | +43.6% | 2335.89 |
| 56624x55664x1 | 128 | 2 | 424.00 | 2515.90 | 1738.20 | 24.4% | +44.7% | 1419.74 |
| 169552x16384x1 | 128 | 0 | 377.28 | 2259.07 | 1833.50 | 20.6% | +23.2% | 1354.50 |
| 172256x5152x1 | 128 | 4 | 125.67 | 917.59 | 482.14 | 26.1% | +90.3% | 426.09 |
| 227056x19424x1 | 128 | 2 | 596.33 | 3637.11 | 2398.77 | 24.9% | +51.6% | 2008.87 |
| 414944x7088x1 | 128 | 5 | 407.03 | 2607.80 | 1515.98 | 26.8% | +72.0% | 1346.93 |
| 639824x1408x1 | 128 | 5 | 133.74 | 918.59 | 484.16 | 27.6% | +89.7% | 432.75 |

### Fused GEMM, LDA = LDB = K (`fused_ldaK/`)

| size (MxNxK) | sol | MAIDAS us | 10/22 develop us | 10/27 after us | us | vs MAIDAS | vs 10/22 develop |
|---|---|---|---|---|---|---|---|
| 640x1020544x1 | 0 | 88.60 | 572.97 | 384.41 | 357.85 | 24.8% | +60.1% |
| 2080x1033808x1 | 1 | 311.43 | 1713.15 | 1504.09 | 1480.00 | 21.0% | +15.8% |
| 12912x36976x1 | 2 | 66.52 | 438.05 | 281.90 | 283.70 | 23.4% | +54.4% |
| 22256x233872x1 | 3 | 699.02 | 4118.91 | 2797.60 | 2750.85 | 25.4% | +49.7% |
| 56624x55664x1 | 4 | 424.00 | 2515.90 | 1638.09 | 1622.43 | 26.1% | +55.1% |
| 169552x16384x1 | 5 | 377.28 | 2259.07 | 1579.99 | 1553.02 | 24.3% | +45.5% |
| 172256x5152x1 | 4 | 125.67 | 917.59 | 466.90 | 473.75 | 26.5% | +93.7% |
| 227056x19424x1 | 1 | 596.33 | 3637.11 | 2312.13 | 2270.94 | 26.3% | +60.2% |
| 414944x7088x1 | 3 | 407.03 | 2607.80 | 1530.44 | 1496.73 | 27.2% | +74.2% |
| 639824x1408x1 | 5 | 133.74 | 918.59 | 503.48 | 506.32 | 26.4% | +81.4% |

## Winner key parameters

| size | set | kernel |
|---|---|---|
| 640x1020544x1 | pure+pad | MT128x256x32, MIWT4_8, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA4, VWB8, SVW4, TDMIM0, AFEM1, SU32 |
| 640x1020544x1 | fused | MT128x256x32, MIWT4_8, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA4, VWB8, SVW4, TDMIM0, AFEM1, SU32 |
| 2080x1033808x1 | pure+pad | MT256x128x32, MIWT8_4, WG32_4_1, TPSDP, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 2080x1033808x1 | fused | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 12912x36976x1 | pure+pad | MT256x128x32, MIWT8_4, WG32_4_1, TPSDP, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 12912x36976x1 | fused | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 22256x233872x1 | pure+pad | MT256x128x32, MIWT8_4, WG32_4_1, TPSDP, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 22256x233872x1 | fused | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 56624x55664x1 | pure+pad | MT256x128x32, MIWT8_4, WG32_4_1, TPSDP, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 56624x55664x1 | fused | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 169552x16384x1 | pure+pad | MT128x256x32, MIWT4_8, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA4, VWB8, SVW4, TDMIM0, AFEM1, SU32 |
| 169552x16384x1 | fused | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 172256x5152x1 | pure+pad | MT256x128x32, MIWT8_4, WG32_4_1, TPSDP, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 172256x5152x1 | fused | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 227056x19424x1 | pure+pad | MT256x128x32, MIWT8_4, WG32_4_1, TPSDP, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 227056x19424x1 | fused | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 414944x7088x1 | pure+pad | MT256x128x32, MIWT8_4, WG32_4_1, TPSDP, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 414944x7088x1 | fused | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 639824x1408x1 | pure+pad | MT256x128x32, MIWT8_4, WG32_4_1, TPSDP, GSU0, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |
| 639824x1408x1 | fused | MT256x128x32, MIWT8_4, WG32_4_1, TPSN, GSU1, CD1_1, PGL0, HPLR0, LDSSI0, SS1, VWA8, VWB4, SVW8, TDMIM0, AFEM1, SU32 |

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
- K = 1: padding LDA/LDB to 128 only spreads A and B out, so the pure+pad set is slower than pure GEMM with LDA = K.
