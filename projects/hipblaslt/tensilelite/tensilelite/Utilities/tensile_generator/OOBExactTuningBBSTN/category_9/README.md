# OOB BBS TN exact tuning, category 9: Large K, very small M and N (gfx1250, BF16 in/out, FP32 compute, TN)

Fused GEMM (bias f32 source D + ScaleAlphaVec + activation enabled with `Enum: none`)
with every leading dimension padded up to a multiple of 256 bytes (128 bf16 elements):
`LDA = LDB = ceil(K/128)*128` and `LDC = LDD = ceil(M/128)*128`.

- `fused_gemm/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, keyed on `[M, N, 1, K]`.
- `fused_gemm/tuning/bf16_gfx1250_<category>_<M>x<N>x1x<K>.yaml`: one Tensile config per size that builds exactly that size's winner and nothing else. All 10 were rebuilt with `Tensile --build-only` (1/1 solution each) and checked against the logic entry on macro tile, MIWaveTile/Group, DepthU, GlobalSplitU, ClusterDim, TileProcessingStrategy and TDMStoreInst.

**8 of the 10 winners changed in the 12/07 retune.** On 12/08 `CompactLoopStore` was then turned on for all 10 -- a requested setting, not a tuned one: it was not among the forked parameters, so no size here was measured with it off *and* its current winner on.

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
| 16x128x941728 | 941824 | 128 | 43.80 | 31.39 | 139.5% |
| 80x80x322768 | 322816 | 128 | 17.00 | 23.55 | 72.2% |
| 16x64x231696 | 231808 | 128 | 10.86 | 16.74 | 64.9% |
| 80x80x49872 | 49920 | 128 | 5.04 | 14.12 | 35.6% |
| 48x128x796576 | 796672 | 128 | 34.02 | 38.08 | 89.3% |
| 32x32x423200 | 423296 | 128 | 16.46 | 19.43 | 84.7% |
| 96x112x254816 | 254848 | 128 | 14.39 | 21.96 | 65.6% |
| 48x80x620224 | 620288 | 128 | 23.38 | 28.20 | 82.9% |
| 128x32x222368 | 222464 | 128 | 10.06 | 17.90 | 56.2% |
| 16x64x659520 | 659584 | 128 | 25.96 | 18.73 | 138.6% |

Category geomean vs MAIDAS: **77.1%**.

### What changed

Configuration comparison against the 11/17 winners (from git). The 11/17 timings in
the previous revision of this file came from the Tensile client on *unpadded* sizes
and are not comparable to the padded bench run above, so no gain column is given.

| size | 11/17 | now |
|---|---|---|
| 80x80x322768 | MT80x64[5x2/1x2] DU128 GSU-1 CD1x1 | **MT80x64[5x1/1x4] DU128 GSU-1 CD1x1 TDMS** |
| 16x64x231696 | MT64x16[1x1/4x1] DU512 GSU64 CD1x1 | **MT32x16[1x1/2x1] DU256 GSU64 CD1x4** |
| 80x80x49872 | MT16x32[1x1/1x2] DU256 GSU24 CD1x1 | **MT16x32[1x1/1x2] DU256 GSU24 CD2x2** |
| 48x128x796576 | MT80x64[5x2/1x2] DU256 GSU128 CD1x1 | **MT32x64[2x2/1x2] DU256 GSU128 CD2x2** |
| 96x112x254816 | MT96x96[3x3/2x2] DU128 GSU128 CD1x1 | **MT64x64[4x2/1x2] DU128 GSU96 CD2x2** |
| 48x80x620224 | MT64x32[2x1/2x2] DU512 GSU64 CD1x1 | **MT64x32[2x1/2x2] DU256 GSU64 CD1x1** |
| 128x32x222368 | MT16x32[1x1/1x2] DU512 GSU32 CD1x1 | **MT64x16[2x1/2x1] DU512 StreamK CD2x2** |
| 16x64x659520 | MT32x32[1x1/2x2] DU512 GSU128 CD1x1 | **MT32x32[1x1/2x2] DU1024 GSU64 CD1x1** |

The retune's gains came mostly from ClusterDim: the 11/17 round left it at 1x1 on most
sizes. DepthU and TDMStoreInst account for the rest. Full before/after, including the
sizes that kept their 11/17 winner, is in
`tuning_zerogpuday_workloads/winner_kernel_yaml_fused_256b_align/REPORT.md`.

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | ClusterDim | WGM | HalfPLR | TDMStoreInst | CompactLoopStore | K splitting |
|---|---|---|---|---|---|---|---|---|---|
| 16x128x941728 | 32x32x512 | 1_1 | n1 | 1_1 | 1 | 0 | 0 | 1 | MultipleBuffer |
| 80x80x322768 | 80x64x128 | 5_1 | n1 | 1_1 | 1 | 0 | 1 | 1 | MultipleBuffer |
| 16x64x231696 | 32x16x256 | 1_1 | 64 | 1_4 | 1 | 0 | 0 | 1 | MultipleBuffer |
| 80x80x49872 | 16x32x256 | 1_1 | 24 | 2_2 | 1 | 0 | 0 | 1 | MBSK |
| 48x128x796576 | 32x64x256 | 2_2 | 128 | 2_2 | 1 | 0 | 0 | 1 | MultipleBuffer |
| 32x32x423200 | 32x32x256 | 1_1 | 128 | 1_1 | 1 | 0 | 0 | 1 | MultipleBuffer |
| 96x112x254816 | 64x64x128 | 4_2 | 96 | 2_2 | 1 | 0 | 0 | 1 | MultipleBuffer |
| 48x80x620224 | 64x32x256 | 2_1 | 64 | 1_1 | 1 | 0 | 0 | 1 | MultipleBuffer |
| 128x32x222368 | 64x16x512 | 2_1 | 0 | 2_2 | 1 | 0 | 0 | 1 | StreamK |
| 16x64x659520 | 32x32x1024 | 1_1 | 64 | 1_1 | 1 | 0 | 0 | 1 | MultipleBuffer |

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

> **These numbers do not yet describe the kernels in this directory.** The run used the device library built 12/03 08:08, which predates the 12/03 07:59 merge of this retune, so for 9 of the 10 sizes below bench dispatched the *previous* winner. The `kernel` column says which. Read the table as the baseline this retune has to beat, not as its result -- rebuild the device library and re-run the bench to replace it.

| size (MxNxK) | LDA=LDB | LDC=LDD | MAIDAS us | measured us | vs MAIDAS | kernel |
|---|---:|---:|---:|---:|---:|---|
| 16x128x941728 | 941824 | 128 | 43.81 | 24.36 | 179.8% | **previous** |
| 80x80x322768 | 322816 | 128 | 17.00 | 19.84 | 85.7% | **previous** |
| 16x64x231696 | 231808 | 128 | 10.86 | 11.52 | 94.3% | **previous** |
| 80x80x49872 | 49920 | 128 | 5.03 | 11.59 | 43.4% | **previous** |
| 48x128x796576 | 796672 | 128 | 34.02 | 31.31 | 108.7% | **previous** |
| 32x32x423200 | 423296 | 128 | 16.46 | 14.10 | 116.8% | **previous** |
| 96x112x254816 | 254848 | 128 | 14.39 | 19.69 | 73.1% | **previous** |
| 48x80x620224 | 620288 | 128 | 23.38 | 20.68 | 113.0% | shipped |
| 128x32x222368 | 222464 | 128 | 10.06 | 15.06 | 66.8% | **previous** |
| 16x64x659520 | 659584 | 128 | 25.96 | 16.00 | 162.3% | **previous** |

Category geomean vs MAIDAS: **96.7%** (1/10 rows on the shipped kernel, 9/10 on the previous one).

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | GSUC | ClusterDim | WGM | HalfPLR | TDMStoreInst | K splitting |
|---|---|---|---|---|---|---|---|---|---|
| 16x128x941728 | 32x32x512 | 1_1 | n1 | 1 | 1_1 | 1 | 0 | 1 | MultipleBuffer |
| 80x80x322768 | 80x64x128 | 5_1 | n1 | 0 | 1_1 | 1 | 0 | 1 | MultipleBuffer |
| 16x64x231696 | 32x16x512 | 1_1 | 64 | 0 | 1_4 | 1 | 0 | 0 | MultipleBuffer |
| 80x80x49872 | 16x32x512 | 1_1 | 24 | 0 | 2_2 | 1 | 0 | 0 | MultipleBufferSingleKernel |
| 48x128x796576 | 32x64x256 | 2_2 | 128 | 0 | 2_2 | 1 | 0 | 0 | MultipleBuffer |
| 32x32x423200 | 32x32x1024 | 1_1 | 128 | 0 | 2_2 | 1 | 0 | 0 | MultipleBuffer |
| 96x112x254816 | 64x64x128 | 4_2 | 96 | 0 | 2_2 | 1 | 0 | 0 | MultipleBuffer |
| 48x80x620224 | 64x32x512 | 2_1 | 64 | 1 | 1_1 | 1 | 0 | 0 | MultipleBuffer |
| 128x32x222368 | 64x16x512 | 2_1 | 0 | 0 | 2_2 | 1 | 0 | 0 | StreamK |
| 16x64x659520 | 32x32x1024 | 1_1 | 64 | 0 | 1_1 | 1 | 0 | 0 | MultipleBuffer |

<!-- pure_padded:end -->
