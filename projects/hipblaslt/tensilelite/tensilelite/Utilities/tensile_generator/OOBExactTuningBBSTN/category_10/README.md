# OOB BBS TN exact tuning, category 10: Large M and N (gfx1250, BF16 in/out, FP32 compute, TN)

Fused GEMM (bias f32 source D + ScaleAlphaVec + activation enabled with `Enum: none`)
with every leading dimension padded up to a multiple of 256 bytes (128 bf16 elements):
`LDA = LDB = ceil(K/128)*128` and `LDC = LDD = ceil(M/128)*128`.

- `fused_gemm/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, keyed on `[M, N, 1, K]`.
- `fused_gemm/tuning/bf16_gfx1250_<category>_<M>x<N>x1x<K>.yaml`: one Tensile config per size that builds exactly that size's winner and nothing else. All 10 were rebuilt with `Tensile --build-only` (1/1 solution each) and checked against the logic entry on macro tile, MIWaveTile/Group, DepthU, GlobalSplitU, ClusterDim, TileProcessingStrategy and TDMStoreInst.

**7 of the 10 winners changed in the 12/07 retune.** On 12/08 `CompactLoopStore` was then turned on for all 10 -- a requested setting, not a tuned one: it was not among the forked parameters, so no size here was measured with it off *and* its current winner on.

## Fused GEMM results (hipblaslt-bench, gfx1250, 256 CU; `vs MAIDAS` = MAIDAS us / measured us)

Source: one `hipblaslt-bench --yaml` run over all 40 cat9-12 sizes, 12/08 01:51, against a
device library built the same hour from the logic in this directory. Every row below was
verified to have dispatched the kernel its logic entry names.

One thing to read carefully: the bench drove these with a **pure-GEMM call** (no bias, no
scale-alpha vector). The device library was built with only the fused logic, so the pure
request matched the fused solutions and ran them with the epilogue pointers null. These
numbers therefore measure the fused kernels doing pure-GEMM work, not a fused workload.

| size (MxNxK) | LDA=LDB | LDC=LDD | MAIDAS us | measured us | vs MAIDAS |
|---|---:|---:|---:|---:|---:|
| 36912x62832x4448 | 4480 | 36992 | 6234.19 | 7489.42 | 83.2% |
| 26656x47824x1728 | 1792 | 26752 | 1422.86 | 1749.06 | 81.3% |
| 24208x32416x2336 | 2432 | 24320 | 1162.37 | 1463.94 | 79.4% |
| 16880x31072x7216 | 7296 | 16896 | 2213.56 | 2556.96 | 86.6% |
| 48272x61088x5360 | 5376 | 48384 | 9332.48 | 10707.30 | 87.2% |
| 21536x53248x5200 | 5248 | 21632 | 3571.04 | 4070.02 | 87.7% |
| 51664x14976x7696 | 7808 | 51712 | 3521.79 | 3915.27 | 90.0% |
| 51968x61744x4544 | 4608 | 51968 | 8583.53 | 10341.60 | 83.0% |
| 25520x15760x7296 | 7296 | 25600 | 1719.20 | 2137.78 | 80.4% |
| 56848x44448x1280 | 1280 | 56960 | 2083.74 | 2618.09 | 79.6% |

Category geomean vs MAIDAS: **83.8%**.

### What changed

Configuration comparison against the 11/17 winners (from git). The 11/17 timings in
the previous revision of this file came from the Tensile client on *unpadded* sizes
and are not comparable to the padded bench run above, so no gain column is given.

| size | 11/17 | now |
|---|---|---|
| 26656x47824x1728 | MT256x384[8x12/2x2] DU64 GSU1 CD1x1 | **MT256x384[8x12/2x2] DU64 GSU1 CD2x2** |
| 24208x32416x2336 | MT256x352[8x11/2x2] DU128 DataParallel CD1x1 | **MT256x352[8x11/2x2] DU128 GSU1 CD1x1** |
| 16880x31072x7216 | MT256x352[8x11/2x2] DU128 GSU1 CD1x1 | **MT256x352[8x11/2x2] DU64 GSU1 CD2x4 TDMS** |
| 48272x61088x5360 | MT256x352[8x11/2x2] DU128 GSU1 CD1x1 | **MT256x352[8x11/2x2] DU128 GSU1 CD1x4 TDMS** |
| 51664x14976x7696 | MT256x352[8x11/2x2] DU128 GSU1 CD1x1 | **MT256x352[8x11/2x2] DU128 GSU1 CD4x4 TDMS** |
| 51968x61744x4544 | MT256x352[8x11/2x2] DU128 GSU1 CD2x4 | **MT256x352[8x11/2x2] DU64 GSU1 CD2x4 TDMS** |
| 56848x44448x1280 | MT256x384[8x12/2x2] DU64 GSU1 CD1x1 | **MT256x384[8x12/2x2] DU64 GSU1 CD4x4 TDMS** |

The retune's gains came mostly from ClusterDim: the 11/17 round left it at 1x1 on most
sizes. DepthU and TDMStoreInst account for the rest. Full before/after, including the
sizes that kept their 11/17 winner, is in
`tuning_zerogpuday_workloads/winner_kernel_yaml_fused_256b_align/REPORT.md`.

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | ClusterDim | WGM | HalfPLR | TDMStoreInst | CompactLoopStore | K splitting |
|---|---|---|---|---|---|---|---|---|---|
| 36912x62832x4448 | 256x384x64 | 8_12 | 1 | 2_4 | 1 | 3 | 0 | 1 | MultipleBuffer |
| 26656x47824x1728 | 256x384x64 | 8_12 | 1 | 2_2 | 32 | 3 | 0 | 1 | MultipleBuffer |
| 24208x32416x2336 | 256x352x128 | 8_11 | 1 | 1_1 | 1 | 1 | 0 | 1 | MultipleBuffer |
| 16880x31072x7216 | 256x352x64 | 8_11 | 1 | 2_4 | 32 | 1 | 1 | 1 | MultipleBuffer |
| 48272x61088x5360 | 256x352x128 | 8_11 | 1 | 1_4 | 32 | 1 | 1 | 1 | MultipleBuffer |
| 21536x53248x5200 | 256x352x128 | 8_11 | 1 | 1_1 | 32 | 1 | 0 | 1 | MultipleBuffer |
| 51664x14976x7696 | 256x352x128 | 8_11 | 1 | 4_4 | 32 | 1 | 1 | 1 | MultipleBuffer |
| 51968x61744x4544 | 256x352x64 | 8_11 | 1 | 2_4 | 1 | 1 | 1 | 1 | MultipleBuffer |
| 25520x15760x7296 | 256x256x128 | 8_8 | 1 | 2_4 | 1 | 1 | 0 | 1 | MultipleBuffer |
| 56848x44448x1280 | 256x384x64 | 8_12 | 1 | 4_4 | 32 | 3 | 1 | 1 | MultipleBuffer |

## Pure GEMM, 256B-padded leading dimensions (`pure_padded/`)

The same 10 sizes as pure GEMM -- no bias, no scale-alpha-vector, no activation --
with every leading dimension padded up to a multiple of 256 bytes (128 bf16
elements): `LDA = LDB = ceil(K/128)*128` and `LDC = LDD = ceil(M/128)*128`.
Padding is worth ~10.8% geomean over the unpadded run; the gain tracks `LDA = K`
alignment.

- `pure_padded/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml`: ExactLogic for the 10 sizes below, keyed on `[M, N, 1, K]`.
- `pure_padded/tuning/bf16_gfx1250_<category>_<M>x<N>x1x<K>.yaml`: one Tensile config per size that builds exactly that size's winner and nothing else. All 10 were checked against the logic entry on macro tile, DepthU, MIWaveTile/Group, GlobalSplitU, ClusterDim and TileProcessingStrategy.

### Measured baseline (hipblaslt-bench, gfx1250, 256 CU; `vs MAIDAS` = MAIDAS us / measured us)

Source: one `hipblaslt-bench --yaml` run over all 40 cat9-12 sizes, 12/04 01:26,
`rotating: 384`, icache flush off. MAIDAS us is derived from the same run
(`measured us * vs-MAIDAS`), so no number here mixes two measurements.

> **These numbers do not yet describe the kernels in this directory.** The run used the device library built 12/03 08:08, which predates the 12/03 07:59 merge of this retune, so for 6 of the 10 sizes below bench dispatched the *previous* winner. The `kernel` column says which. Read the table as the baseline this retune has to beat, not as its result -- rebuild the device library and re-run the bench to replace it.

| size (MxNxK) | LDA=LDB | LDC=LDD | MAIDAS us | measured us | vs MAIDAS | kernel |
|---|---:|---:|---:|---:|---:|---|
| 36912x62832x4448 | 4480 | 36992 | 6234.16 | 8096.31 | 77.0% | shipped |
| 26656x47824x1728 | 1792 | 26752 | 1422.86 | 1901.71 | 74.8% | shipped |
| 24208x32416x2336 | 2432 | 24320 | 1162.34 | 1623.38 | 71.6% | **previous** |
| 16880x31072x7216 | 7296 | 16896 | 2213.37 | 2906.59 | 76.2% | **previous** |
| 48272x61088x5360 | 5376 | 48384 | 9332.30 | 11950.70 | 78.1% | **previous** |
| 21536x53248x5200 | 5248 | 21632 | 3570.70 | 4557.37 | 78.3% | **previous** |
| 51664x14976x7696 | 7808 | 51712 | 3521.70 | 4628.33 | 76.1% | **previous** |
| 51968x61744x4544 | 4608 | 51968 | 8583.27 | 10840.20 | 79.2% | shipped |
| 25520x15760x7296 | 7296 | 25600 | 1719.13 | 2310.04 | 74.4% | shipped |
| 56848x44448x1280 | 1280 | 56960 | 2083.92 | 2935.92 | 71.0% | **previous** |

Category geomean vs MAIDAS: **75.6%** (4/10 rows on the shipped kernel, 6/10 on the previous one).

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | GSUC | ClusterDim | WGM | HalfPLR | TDMStoreInst | K splitting |
|---|---|---|---|---|---|---|---|---|---|
| 36912x62832x4448 | 256x384x64 | 8_12 | 1 | 0 | 2_4 | 1 | 3 | 0 | MultipleBuffer |
| 26656x47824x1728 | 256x384x64 | 8_12 | 1 | 0 | 1_1 | 32 | 3 | 0 | MultipleBuffer |
| 24208x32416x2336 | 256x352x128 | 8_11 | 1 | 0 | 1_4 | 1 | 1 | 0 | MultipleBuffer |
| 16880x31072x7216 | 256x352x128 | 8_11 | 1 | 0 | 2_4 | 32 | 1 | 0 | MultipleBuffer |
| 48272x61088x5360 | 256x352x128 | 8_11 | 1 | 0 | 1_4 | 32 | 1 | 0 | MultipleBuffer |
| 21536x53248x5200 | 256x352x128 | 8_11 | 1 | 1 | 4_4 | 32 | 1 | 1 | MultipleBuffer |
| 51664x14976x7696 | 256x352x128 | 8_11 | 1 | 0 | 4_4 | 32 | 1 | 0 | MultipleBuffer |
| 51968x61744x4544 | 256x352x128 | 8_11 | 1 | 0 | 2_4 | 1 | 1 | 0 | MultipleBuffer |
| 25520x15760x7296 | 256x256x128 | 8_8 | 1 | 0 | 2_4 | 1 | 1 | 0 | MultipleBuffer |
| 56848x44448x1280 | 256x384x64 | 8_12 | 1 | 1 | 4_4 | 32 | 3 | 1 | MultipleBuffer |

<!-- pure_padded:end -->
