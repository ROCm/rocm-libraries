# OOB BBS TN exact tuning, category 9: Large K, very small M and N (gfx1250, BF16 in/out, FP32 compute, TN)

Fused GEMM (Bias (f32) + ScaleAlphaVec, ActivationFuncCall) with unpadded leading
dimensions, LDA = LDB = K and LDC = LDD = M.

- `fused_gemm/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, keyed on `[M, N, 1, K]`.
- `fused_gemm/tuning/bf16_gfx1250_<category>_<M>x<N>x1x<K>.yaml`: one Tensile config per size that builds exactly that size's winner kernel and nothing else. Each was checked with `--build-only`: it produces one kernel whose name matches the logic entry byte for byte.

2 of the 10 sizes have a new winner from the 11/17 retune; the other 8 still hold the winner merged on 11/01.

## Fused GEMM results (Tensile client, gfx1250, 256 CU; `vs MAIDAS` = MAIDAS us / measured us)

Category mean: gain vs previous **+2.53%**, vs MAIDAS **95.7% -> 96.9%**.

`previous us` is the old winner measured in the same client run as the new one, so no gain mixes runs, GPUs or builds.

| size (MxNxK) | MAIDAS us | previous us | new us | gain | previous vs MAIDAS | new vs MAIDAS |
|---|---:|---:|---:|---:|---:|---:|
| 16x64x231696 | 10.86 | 12.93 | 12.93 | +0.00% | 84.0% | 84.0% |
| 16x64x659520 | 25.96 | 16.81 | 16.81 | +0.00% | 154.5% | 154.5% |
| 16x128x941728 | 43.81 | 26.31 | 26.31 | +0.00% | 166.5% | 166.5% |
| 32x32x423200 | 16.46 | 16.19 | 16.19 | +0.00% | 101.7% | 101.7% |
| 48x80x620224 | 23.38 | 22.71 | 22.71 | +0.00% | 103.0% | 103.0% |
| 48x128x796576 | 34.02 | 32.92 | 32.92 | +0.00% | 103.3% | 103.3% |
| **80x80x49872** | 5.03 | 12.72 | 10.81 | +17.72% | 39.6% | 46.6% |
| 80x80x322768 | 17.00 | 22.16 | 22.16 | +0.00% | 76.7% | 76.7% |
| 96x112x254816 | 14.39 | 21.01 | 21.01 | +0.00% | 68.5% | 68.5% |
| **128x32x222368** | 10.06 | 16.92 | 15.73 | +7.57% | 59.4% | 63.9% |

### What changed

| size | before | after |
|---|---|---|
| 80x80x49872 | MT16x128x256 MultipleBuffer | **MT16x32x256 MultipleBufferSingleKernel** |
| 128x32x222368 | MT32x32x512 MultipleBuffer | **MT16x32x512 MultipleBufferSingleKernel** |

Two levers did the work, and both only pay off under conditions worth recording:

- **MultipleBufferSingleKernel** folds the separate PostGSU reduction launch into the main kernel. It wins only on short kernels: +10% at 10.8 us and +7% at 15.7 us, but -29% at 20.9 us and -27% at 21.9 us. The break-even is around 16-20 us, which is where the fixed cost of the second launch stops being a large share of the total.
- **Finer macro tiles** raise the tile count so GlobalSplitU does not have to be large to fill 256 CUs. Both category-9 winners moved to MT16x32.

What did *not* work, measured rather than assumed: removing macro-tile edge waste. Zero-waste tiles lost on every size that has any. On 80x80x49872, holding the tile count at 5 and taking the N-direction waste from 37.5% to 0% moved performance by less than 0.4%, inside run noise.

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | GSUC | ClusterDim | WGM | HalfPLR | K splitting |
|---|---|---|---|---|---|---|---|---|
| 16x64x231696 | 64x16x512 | 1_1 | 64 | 1 | 1_1 | 1 | 0 | MultipleBuffer |
| 16x64x659520 | 32x32x512 | 1_1 | 128 | 1 | 1_1 | 1 | 0 | MultipleBuffer |
| 16x128x941728 | 32x32x512 | 1_1 | n1 | 1 | 1_1 | 1 | 0 | MultipleBuffer |
| 32x32x423200 | 32x32x256 | 1_1 | 128 | 1 | 1_1 | 1 | 0 | MultipleBuffer |
| 48x80x620224 | 64x32x512 | 2_1 | 64 | 1 | 1_1 | 1 | 0 | MultipleBuffer |
| 48x128x796576 | 80x64x256 | 5_2 | 128 | 1 | 1_1 | 1 | 0 | MultipleBuffer |
| 80x80x49872 | 16x32x256 | 1_1 | 24 | 0 | 1_1 | 1 | 0 | MultipleBufferSingleKernel |
| 80x80x322768 | 80x64x128 | 5_2 | n1 | 1 | 1_1 | 1 | 0 | MultipleBuffer |
| 96x112x254816 | 96x96x128 | 3_3 | 128 | 1 | 1_1 | 1 | 0 | MultipleBuffer |
| 128x32x222368 | 16x32x512 | 1_1 | 32 | 0 | 1_1 | 1 | 0 | MultipleBufferSingleKernel |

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
