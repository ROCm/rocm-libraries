# OOB BBS TN exact tuning, category 12: Large M and K (gfx1250, BF16 in/out, FP32 compute, TN)

Fused GEMM (Bias (f32) + ScaleAlphaVec, ActivationFuncCall) with unpadded leading
dimensions, LDA = LDB = K and LDC = LDD = M.

- `fused_gemm/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, keyed on `[M, N, 1, K]`.
- `fused_gemm/tuning/bf16_gfx1250_<category>_<M>x<N>x1x<K>.yaml`: one Tensile config per size that builds exactly that size's winner kernel and nothing else. Each was checked with `--build-only`: it produces one kernel whose name matches the logic entry byte for byte.

All 10 sizes hold the winner merged on 11/01. The 11/17 round analysed this category but did not retune it: in the 10/31 tuning every cluster shape lost to CD1_1 on each size's own winning tile except 33264x7152x10736. That one does win with a cluster, but it already ships CD4_4 and sits at the Cs*Ck <= 16 cap, so there is no larger cluster left to try.

## Fused GEMM results (Tensile client, gfx1250, 256 CU; `vs MAIDAS` = MAIDAS us / measured us)

Category mean: gain vs previous **+0.00%**, vs MAIDAS **71.7% -> 71.7%**.

`previous us` is the old winner measured in the same client run as the new one, so no gain mixes runs, GPUs or builds.

| size (MxNxK) | MAIDAS us | previous us | new us | gain | previous vs MAIDAS | new vs MAIDAS |
|---|---:|---:|---:|---:|---:|---:|
| 22768x1632x61712 | 1348.41 | 1981.20 | 1981.20 | +0.00% | 68.1% | 68.1% |
| 25680x1312x59792 | 1203.58 | 1800.42 | 1800.42 | +0.00% | 66.8% | 66.8% |
| 31104x2496x61968 | 2744.50 | 4133.29 | 4133.29 | +0.00% | 66.4% | 66.4% |
| 31648x1728x52896 | 1685.77 | 2415.49 | 2415.49 | +0.00% | 69.8% | 69.8% |
| 33264x7152x10736 | 1472.17 | 2232.25 | 2232.25 | +0.00% | 66.0% | 66.0% |
| 35216x208x19952 | 167.20 | 206.09 | 206.09 | +0.00% | 81.1% | 81.1% |
| 48864x6144x18320 | 3152.26 | 4338.37 | 4338.37 | +0.00% | 72.7% | 72.7% |
| 51904x848x31376 | 872.47 | 1274.80 | 1274.80 | +0.00% | 68.4% | 68.4% |
| 59472x7632x35168 | 9146.77 | 11912.96 | 11912.96 | +0.00% | 76.8% | 76.8% |
| 64848x1328x60608 | 3075.42 | 3789.80 | 3789.80 | +0.00% | 81.2% | 81.2% |

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | GSUC | ClusterDim | WGM | HalfPLR | K splitting |
|---|---|---|---|---|---|---|---|---|
| 22768x1632x61712 | 384x208x128 | 6_13 | 1 | 0 | 1_1 | 8 | 1 | MultipleBuffer |
| 25680x1312x59792 | 256x272x128 | 4_17 | 1 | 0 | 1_1 | 8 | 1 | MultipleBuffer |
| 31104x2496x61968 | 256x320x128 | 4_20 | 1 | 0 | 1_1 | 8 | 2 | MultipleBuffer |
| 31648x1728x52896 | 384x192x128 | 6_12 | 1 | 0 | 1_1 | 8 | 2 | MultipleBuffer |
| 33264x7152x10736 | 384x224x64 | 12_7 | 1 | 0 | 4_4 | 1 | 1 | MultipleBuffer |
| 35216x208x19952 | 160x224x128 | 5_7 | 1 | 0 | 1_2 | 1 | 0 | MultipleBuffer |
| 48864x6144x18320 | 320x256x64 | 10_8 | 1 | 0 | 4_4 | 1 | 2 | MultipleBuffer |
| 51904x848x31376 | 320x288x128 | 10_9 | 1 | 0 | 1_1 | 8 | 1 | MultipleBuffer |
| 59472x7632x35168 | 256x320x64 | 4_20 | 1 | 0 | 4_4 | 1 | 2 | MultipleBuffer |
| 64848x1328x60608 | 384x224x128 | 12_7 | 1 | 0 | 2_2 | 1 | 1 | MultipleBuffer |

<!-- pure_padded:begin -->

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
