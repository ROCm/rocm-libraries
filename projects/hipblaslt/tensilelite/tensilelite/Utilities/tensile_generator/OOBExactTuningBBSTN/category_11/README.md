# OOB BBS TN exact tuning, category 11: Large N and K (gfx1250, BF16 in/out, FP32 compute, TN)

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
| 368x8432x30048 | 30080 | 384 | 64.25 | 136.36 | 47.1% |
| 5216x25360x18784 | 18816 | 5248 | 1494.01 | 1792.45 | 83.3% |
| 912x13120x53472 | 53504 | 1024 | 439.91 | 558.19 | 78.8% |
| 4464x10560x62896 | 62976 | 4480 | 1702.00 | 2318.17 | 73.4% |
| 4144x40208x24656 | 24704 | 4224 | 2392.15 | 3166.31 | 75.5% |
| 4768x44400x17904 | 17920 | 4864 | 2216.57 | 2713.39 | 81.7% |
| 752x49760x35952 | 35968 | 768 | 821.74 | 1036.11 | 79.3% |
| 1040x10928x28400 | 28416 | 1152 | 208.02 | 444.68 | 46.8% |
| 4528x54432x36224 | 36224 | 4608 | 5050.10 | 6607.49 | 76.4% |
| 7360x60368x64608 | 64640 | 7424 | 16201.39 | 19498.60 | 83.1% |

Category geomean vs MAIDAS: **71.1%**.

### What changed

Configuration comparison against the 11/17 winners (from git). The 11/17 timings in
the previous revision of this file came from the Tensile client on *unpadded* sizes
and are not comparable to the padded bench run above, so no gain column is given.

| size | 11/17 | now |
|---|---|---|
| 368x8432x30048 | MT128x112[2x7/4x1] DU128 GSU1 CD1x1 | **MT128x128[4x4/2x2] DU128 GSU1 CD1x1** |
| 5216x25360x18784 | MT256x320[4x20/4x1] DU128 GSU1 CD1x1 | **MT256x320[8x10/2x2] DU128 GSU1 CD2x2 TDMS** |
| 912x13120x53472 | MT256x256[8x8/2x2] DU128 GSU1 CD1x1 | **MT256x256[8x8/2x2] DU128 GSU1 CD4x4 TDMS** |
| 4144x40208x24656 | MT384x224[12x7/2x2] DU128 GSU1 CD1x1 | **MT384x224[12x7/2x2] DU128 GSU1 CD2x2 TDMS** |
| 1040x10928x28400 | MT208x256[13x4/1x4] DU128 StreamK CD1x1 | **MT208x256[13x4/1x4] DU128 GSU1 CD2x2** |
| 7360x60368x64608 | MT320x288[10x9/2x2] DU64 GSU1 CD4x4 | **MT320x288[10x9/2x2] DU128 GSU1 CD4x4** |

The retune's gains came mostly from ClusterDim: the 11/17 round left it at 1x1 on most
sizes. DepthU and TDMStoreInst account for the rest. Full before/after, including the
sizes that kept their 11/17 winner, is in
`tuning_zerogpuday_workloads/winner_kernel_yaml_fused_256b_align/REPORT.md`.

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | ClusterDim | WGM | HalfPLR | TDMStoreInst | CompactLoopStore | K splitting |
|---|---|---|---|---|---|---|---|---|---|
| 368x8432x30048 | 128x128x128 | 4_4 | 1 | 1_1 | 8 | 2 | 0 | 1 | MultipleBuffer |
| 5216x25360x18784 | 256x320x128 | 8_10 | 1 | 2_2 | 8 | 2 | 1 | 1 | MultipleBuffer |
| 912x13120x53472 | 256x256x128 | 8_8 | 1 | 4_4 | 8 | 2 | 1 | 1 | MultipleBuffer |
| 4464x10560x62896 | 256x384x64 | 8_12 | 1 | 2_2 | 1 | 3 | 0 | 1 | MultipleBuffer |
| 4144x40208x24656 | 384x224x128 | 12_7 | 1 | 2_2 | 8 | 1 | 1 | 1 | MultipleBuffer |
| 4768x44400x17904 | 320x288x64 | 10_9 | 1 | 2_4 | 1 | 1 | 0 | 1 | MultipleBuffer |
| 752x49760x35952 | 256x304x128 | 4_19 | 1 | 1_1 | 8 | 1 | 0 | 1 | MultipleBuffer |
| 1040x10928x28400 | 208x256x128 | 13_4 | 1 | 2_2 | 8 | 2 | 0 | 1 | MultipleBuffer |
| 4528x54432x36224 | 320x288x128 | 10_9 | 1 | 2_4 | 1 | 1 | 0 | 1 | MultipleBuffer |
| 7360x60368x64608 | 320x288x128 | 10_9 | 1 | 4_4 | 1 | 1 | 0 | 1 | MultipleBuffer |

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

> **These numbers do not yet describe the kernels in this directory.** The run used the device library built 12/03 08:08, which predates the 12/03 07:59 merge of this retune, so for 7 of the 10 sizes below bench dispatched the *previous* winner. The `kernel` column says which. Read the table as the baseline this retune has to beat, not as its result -- rebuild the device library and re-run the bench to replace it.

| size (MxNxK) | LDA=LDB | LDC=LDD | MAIDAS us | measured us | vs MAIDAS | kernel |
|---|---:|---:|---:|---:|---:|---|
| 368x8432x30048 | 30080 | 384 | 64.25 | 142.36 | 45.1% | **previous** |
| 5216x25360x18784 | 18816 | 5248 | 1494.00 | 2077.31 | 71.9% | **previous** |
| 912x13120x53472 | 53504 | 1024 | 439.90 | 630.87 | 69.7% | **previous** |
| 4464x10560x62896 | 62976 | 4480 | 1701.92 | 2418.87 | 70.4% | shipped |
| 4144x40208x24656 | 24704 | 4224 | 2392.24 | 3377.92 | 70.8% | **previous** |
| 4768x44400x17904 | 17920 | 4864 | 2216.57 | 2783.93 | 79.6% | **previous** |
| 752x49760x35952 | 35968 | 768 | 821.85 | 1129.69 | 72.8% | shipped |
| 1040x10928x28400 | 28416 | 1152 | 208.04 | 283.01 | 73.5% | **previous** |
| 4528x54432x36224 | 36224 | 4608 | 5049.83 | 7029.28 | 71.8% | shipped |
| 7360x60368x64608 | 64640 | 7424 | 16200.81 | 21180.30 | 76.5% | **previous** |

Category geomean vs MAIDAS: **69.5%** (3/10 rows on the shipped kernel, 7/10 on the previous one).

### Winner key parameters

| size (MxNxK) | MT | MIWaveTile | GSU | GSUC | ClusterDim | WGM | HalfPLR | TDMStoreInst | K splitting |
|---|---|---|---|---|---|---|---|---|---|
| 368x8432x30048 | 128x128x128 | 4_4 | 1 | 1 | 1_4 | 8 | 2 | 1 | MultipleBuffer |
| 5216x25360x18784 | 256x320x128 | 8_10 | 1 | 0 | 2_2 | 8 | 2 | 1 | MultipleBuffer |
| 912x13120x53472 | 256x256x128 | 8_8 | 1 | 1 | 4_4 | 8 | 2 | 1 | MultipleBuffer |
| 4464x10560x62896 | 256x384x64 | 8_12 | 1 | 0 | 2_2 | 1 | 3 | 0 | MultipleBuffer |
| 4144x40208x24656 | 384x224x128 | 12_7 | 1 | 0 | 1_1 | 8 | 1 | 1 | MultipleBuffer |
| 4768x44400x17904 | 320x288x128 | 10_9 | 1 | 0 | 2_4 | 1 | 1 | 0 | MultipleBuffer |
| 752x49760x35952 | 256x304x128 | 4_19 | 1 | 0 | 1_1 | 8 | 1 | 0 | MultipleBuffer |
| 1040x10928x28400 | 208x256x128 | 13_4 | 1 | 0 | 1_1 | 8 | 2 | 1 | MultipleBuffer |
| 4528x54432x36224 | 320x288x128 | 10_9 | 1 | 0 | 2_4 | 1 | 1 | 0 | MultipleBuffer |
| 7360x60368x64608 | 320x288x128 | 10_9 | 1 | 0 | 4_4 | 1 | 1 | 0 | MultipleBuffer |

<!-- pure_padded:end -->
