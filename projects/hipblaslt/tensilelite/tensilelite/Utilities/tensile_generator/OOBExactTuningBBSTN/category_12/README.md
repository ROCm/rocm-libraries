# OOB BBS TN exact tuning, category 12: Large M and K (gfx1250, BF16 in/out, FP32 compute, TN)

Fused GEMM (bias f32 source D + ScaleAlphaVec + activation enabled with `Enum: none`)
with every leading dimension padded up to a multiple of 256 bytes (128 bf16 elements):
`LDA = LDB = ceil(K/128)*128` and `LDC = LDD = ceil(M/128)*128`.

- `fused_gemm/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, keyed on `[M, N, 1, K]`.
- `fused_gemm/tuning/bf16_gfx1250_<category>_<M>x<N>x1x<K>.yaml`: one Tensile config per size that builds exactly that size's winner and nothing else. All 10 were rebuilt with `Tensile --build-only` (1/1 solution each) and checked against the logic entry on macro tile, MIWaveTile/Group, DepthU, GlobalSplitU, ClusterDim, TileProcessingStrategy and TDMStoreInst.

**6 of the 10 winners changed in the 12/07 retune.** On 12/08 `CompactLoopStore` was then turned on for all 10 -- a requested setting, not a tuned one: it was not among the forked parameters, so no size here was measured with it off *and* its current winner on.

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
| 25680x1312x59792 | 59904 | 25728 | 1203.51 | 1526.14 | 78.9% |
| 64848x1328x60608 | 60672 | 64896 | 3075.50 | 3575.75 | 86.0% |
| 51904x848x31376 | 31488 | 51968 | 872.51 | 1028.78 | 84.8% |
| 35216x208x19952 | 19968 | 35328 | 167.19 | 154.96 | 107.9% |
| 22768x1632x61712 | 61824 | 22784 | 1348.38 | 1675.21 | 80.5% |
| 31104x2496x61968 | 62080 | 31104 | 2744.47 | 2989.29 | 91.8% |
| 31648x1728x52896 | 52992 | 31744 | 1685.71 | 2266.04 | 74.4% |
| 59472x7632x35168 | 35200 | 59520 | 9146.64 | 10878.50 | 84.1% |
| 33264x7152x10736 | 10752 | 33280 | 1472.17 | 1574.34 | 93.5% |
| 48864x6144x18320 | 18432 | 48896 | 3152.04 | 3593.71 | 87.7% |

Category geomean vs MAIDAS: **86.5%**.

### What changed

Configuration comparison against the 11/17 winners (from git). The 11/17 timings in
the previous revision of this file came from the Tensile client on *unpadded* sizes
and are not comparable to the padded bench run above, so no gain column is given.

| size | 11/17 | now |
|---|---|---|
| 35216x208x19952 | MT160x224[5x7/2x2] DU128 GSU1 CD1x2 | **MT160x224[5x7/2x2] DU128 GSU1 CD2x2 TDMS** |
| 22768x1632x61712 | MT384x208[6x13/4x1] DU128 GSU1 CD1x1 | **MT384x208[6x13/4x1] DU128 GSU1 CD4x4** |
| 31104x2496x61968 | MT256x320[4x20/4x1] DU128 GSU1 CD1x1 | **MT256x320[8x10/2x2] DU128 GSU1 CD4x4** |
| 59472x7632x35168 | MT256x320[4x20/4x1] DU64 GSU1 CD4x4 | **MT256x320[8x10/2x2] DU128 GSU1 CD4x4** |
| 33264x7152x10736 | MT384x224[12x7/2x2] DU64 GSU1 CD4x4 | **MT256x256[8x8/2x2] DU128 GSU1 CD4x4 TDMS** |
| 48864x6144x18320 | MT320x256[10x8/2x2] DU64 GSU1 CD4x4 | **MT320x256[10x8/2x2] DU128 GSU1 CD4x4 TDMS** |

The retune's gains came mostly from ClusterDim: the 11/17 round left it at 1x1 on most
sizes. DepthU and TDMStoreInst account for the rest. Full before/after, including the
sizes that kept their 11/17 winner, is in
`tuning_zerogpuday_workloads/winner_kernel_yaml_fused_256b_align/REPORT.md`.

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | ClusterDim | WGM | HalfPLR | TDMStoreInst | CompactLoopStore | K splitting |
|---|---|---|---|---|---|---|---|---|---|
| 25680x1312x59792 | 256x272x128 | 4_17 | 1 | 1_1 | 8 | 1 | 0 | 1 | MultipleBuffer |
| 64848x1328x60608 | 384x224x128 | 12_7 | 1 | 2_2 | 1 | 1 | 0 | 1 | MultipleBuffer |
| 51904x848x31376 | 320x288x128 | 10_9 | 1 | 1_1 | 8 | 1 | 0 | 1 | MultipleBuffer |
| 35216x208x19952 | 160x224x128 | 5_7 | 1 | 2_2 | 1 | 0 | 1 | 1 | MultipleBuffer |
| 22768x1632x61712 | 384x208x128 | 6_13 | 1 | 4_4 | 8 | 1 | 0 | 1 | MultipleBuffer |
| 31104x2496x61968 | 256x320x128 | 8_10 | 1 | 4_4 | 8 | 1 | 0 | 1 | MultipleBuffer |
| 31648x1728x52896 | 384x192x128 | 6_12 | 1 | 1_1 | 8 | 2 | 0 | 1 | MultipleBuffer |
| 59472x7632x35168 | 256x320x128 | 8_10 | 1 | 4_4 | 1 | 2 | 0 | 1 | MultipleBuffer |
| 33264x7152x10736 | 256x256x128 | 8_8 | 1 | 4_4 | 1 | 2 | 1 | 1 | MultipleBuffer |
| 48864x6144x18320 | 320x256x128 | 10_8 | 1 | 4_4 | 1 | 2 | 1 | 1 | MultipleBuffer |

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
| 25680x1312x59792 | 59904 | 25728 | 1203.57 | 1683.55 | 71.5% | shipped |
| 64848x1328x60608 | 60672 | 64896 | 3075.46 | 4082.11 | 75.3% | shipped |
| 51904x848x31376 | 31488 | 51968 | 872.46 | 1167.33 | 74.7% | shipped |
| 35216x208x19952 | 19968 | 35328 | 167.20 | 170.92 | 97.8% | **previous** |
| 22768x1632x61712 | 61824 | 22784 | 1348.43 | 1942.42 | 69.4% | **previous** |
| 31104x2496x61968 | 62080 | 31104 | 2744.40 | 3746.62 | 73.2% | **previous** |
| 31648x1728x52896 | 52992 | 31744 | 1685.77 | 2405.84 | 70.1% | shipped |
| 59472x7632x35168 | 35200 | 59520 | 9147.41 | 12556.50 | 72.8% | **previous** |
| 33264x7152x10736 | 10752 | 33280 | 1472.02 | 2106.49 | 69.9% | **previous** |
| 48864x6144x18320 | 18432 | 48896 | 3152.00 | 4255.43 | 74.1% | **previous** |

Category geomean vs MAIDAS: **74.5%** (4/10 rows on the shipped kernel, 6/10 on the previous one).

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | GSUC | ClusterDim | WGM | HalfPLR | TDMStoreInst | K splitting |
|---|---|---|---|---|---|---|---|---|---|
| 25680x1312x59792 | 256x272x128 | 4_17 | 1 | 0 | 1_1 | 8 | 1 | 0 | MultipleBuffer |
| 64848x1328x60608 | 384x224x128 | 12_7 | 1 | 0 | 2_2 | 1 | 1 | 0 | MultipleBuffer |
| 51904x848x31376 | 320x288x128 | 10_9 | 1 | 0 | 1_1 | 8 | 1 | 0 | MultipleBuffer |
| 35216x208x19952 | 160x224x128 | 5_7 | 1 | 0 | 2_2 | 1 | 0 | 1 | MultipleBuffer |
| 22768x1632x61712 | 384x208x128 | 6_13 | 1 | 0 | 4_4 | 8 | 1 | 0 | MultipleBuffer |
| 31104x2496x61968 | 256x320x128 | 8_10 | 1 | 0 | 4_4 | 8 | 1 | 0 | MultipleBuffer |
| 31648x1728x52896 | 384x192x128 | 6_12 | 1 | 0 | 1_1 | 8 | 2 | 0 | MultipleBuffer |
| 59472x7632x35168 | 256x320x128 | 8_10 | 1 | 0 | 4_4 | 1 | 2 | 1 | MultipleBuffer |
| 33264x7152x10736 | 256x256x128 | 8_8 | 1 | 0 | 4_4 | 1 | 2 | 0 | MultipleBuffer |
| 48864x6144x18320 | 320x256x128 | 10_8 | 1 | 0 | 4_4 | 1 | 2 | 1 | MultipleBuffer |

<!-- pure_padded:end -->
