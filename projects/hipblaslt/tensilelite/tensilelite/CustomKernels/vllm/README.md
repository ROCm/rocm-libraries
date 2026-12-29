<!--
Copyright (C) 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# vLLM custom kernels

Wave-split-K skinny GEMM kernels adapted from vLLM's ROCm backend,
`csrc/rocm/skinny_gemms.cu` at commit `9163190dda009a310d8c175d63860ac7c671ca90`
(Apache-2.0), for LLM decode.

## `wvSplitK_vllm_{bf16,f16}_tn_n<N>_y<YTILE>u<UNRL>`

BF16 or FP16 I/O, FP32 accumulate and alpha/beta, hipBLASLt TN with
`n = N` tokens:

```
D[m + n*ldd] = alpha * sum_k A[m*lda + k] * B[n*ldb + k] + beta * C[m + n*ldc]
```

This is the layout `torch.mm(x, w.t())` and `F.linear` reach hipBLASLt with
(`m` = output features, `n` = tokens), and vLLM's naming matches: its `N` is the
token count. Block `(64, 16)`, grid = device CU count, persistent over `m`.
Each wave reduces `YTILE` rows over K with `UNRL` 16-byte loads per lane in
flight; the BF16 kernels accumulate with `v_mfma_f32_4x4x4_16b_bf16`, the FP16
kernels with `v_dot2c_f32_f16`.

The main loop, the DPP and MFMA reductions, the tail handling and the chunked
staging are vLLM's `wvSplitK_hf_sml_` and `wvSplitK_hf_big_`. Each kernel picks
one at run time: when all `N * K` token elements fit the 160 KB of LDS they are
staged once for the workgroup's lifetime (`sml`), otherwise K is walked in
chunks that fit, each staged by the whole workgroup (`big`). vLLM's third
variant, `wvSplitK_hf_`, which reads the tokens that do not fit from global
memory, is slower than `big` on MI355X and is not used. Changes from vLLM:

- alpha/beta epilogue with separate C and D and their own leading dimensions;
  C is not read when `beta == 0`;
- the tokens are staged packed at stride K, reading only the K valid elements
  of each token, so a padded `ldb` neither overflows LDS nor reads past the
  last token; LDS DMA is used only when every token row is 16-byte aligned;
- 64-bit row offsets;
- vLLM's host-side wave balancing (`mindiv`) is computed on the device, in
  closed form;
- the `sml` path handles `m` that is not a multiple of `YTILE`, like the other
  two variants;
- the bias is hipBLASLt's bias vector, one value per row of D, added by most
  of the kernels (below).

| Type | n | Tiles (YTILE, UNRL) |
| ---- | - | ------------------- |
| BF16 | 1, 3, 4 | (1, 4), (1, 2), (3, 2) |
| BF16 | 2 | (1, 4), (1, 2) |
| BF16 | 5 | (1, 2) |
| FP16 | 1 to 5 | (1, 4), (1, 2), (3, 2) |

gfx950 only: the kernels size their LDS stage for its 160 KB per CU.

Predicated in `custom.config`: `batch == 1`, `n == N`, `m > 8`, `K % 8 == 0`,
and unit strides on all four tensors. K needs no bound.

Each row of D is reduced by one wave with the same split of K over its lanes,
the same loop and the same reduction, whichever wave and tile it falls in, and
StaggerU is 0. The kernels therefore declare `uniformSummationOrder: true` in
`custom.config`, so hipBLASLt can select them under uniform summation order.

## Bias epilogue

The kernels with the tiles below also take hipBLASLt's bias vector: a bias of
D's type with one value per row of D (bias source D), added in FP32 before the
conversion to D's type:

```
D[m + n*ldd] = alpha * sum_k A[m*lda + k] * B[n*ldb + k] + beta * C[m + n*ldc] + bias[m]
```

Each wave loads its rows' bias when it starts a row tile, so the load overlaps
the K loop. A null bias address adds nothing, so the same kernels run GEMMs
without a bias. They support no activation or scale-alpha vector; hipBLASLt
gives problems with either, or with an FP32 bias, to other kernels. The bias
leaves the predicates and the reduction order unchanged, and every row rounds
alpha times its sum before the bias is added, whether its row tile is whole or
not, so `uniformSummationOrder` holds with a bias too. These are the tiles the
bias library logic picks; the other five
kernels, (3, 2) for BF16 `n = 1` and `3` and for FP16 `n = 1` to `3`, take no
bias:

| Type | n | Tiles (YTILE, UNRL) |
| ---- | - | ------------------- |
| BF16 | 1 to 3 | (1, 4), (1, 2) |
| BF16 | 4 | (1, 4), (1, 2), (3, 2) |
| BF16 | 5 | (1, 2) |
| FP16 | 1 to 3 | (1, 4), (1, 2) |
| FP16 | 4, 5 | (1, 4), (1, 2), (3, 2) |

## `wvSplitKQ_vllm_f8_{bf16,f16}_tn_n<N>_y<YTILE>u<UNRL>`

FP8 (E4M3) A and B with scalar scales or none, BF16 or FP16 C and D, FP32
accumulate, hipBLASLt TN with `n = N` tokens, and optionally hipBLASLt's bias
vector, one value of D's type per row of D:

```
D[m + n*ldd] = alpha * scaleA * scaleB * sum_k A[m*lda + k] * B[n*ldb + k]
               + beta * C[m + n*ldc] + bias[m]
```

This is what `torch._scaled_mm` reaches hipBLASLt with for FP8 linear layers
with per-tensor scales, the GEMMs vLLM sends to `wvSplitKQ` for up to 4 tokens,
with a bias of the output type or none.
Block `(64, 16)`, grid = device CU count, persistent over `m`. Each lane loads
16 FP8 bytes of K at a time; each wave reduces `YTILE` rows with `UNRL` such
loads per lane in flight and accumulates with `v_mfma_f32_16x16x32_fp8_fp8`.

The main loop, the MFMA accumulation and the DPP reduction are vLLM's
`wvSplitKQ_hf_sml_` and `wvSplitKQ_hf_`. Each kernel picks one at run time:
when all `N * K` token bytes fit the 160 KB of LDS they are staged once for the
workgroup's lifetime (`sml`); otherwise the bytes that fit are staged and the
rest are read from global memory (`hf_`). Changes from vLLM:

- alpha/beta epilogue with separate C and D and their own leading dimensions;
  C is not read when `beta == 0`;
- the scales are folded into alpha; a null scale address reads as 1;
- the tokens are staged packed at stride K, reading only the K valid bytes of
  each token, so a padded `ldb` neither overflows LDS nor reads past the last
  token; LDS DMA is used only when every token row is 16-byte aligned;
- 64-bit row offsets;
- vLLM's host-side wave balancing (`mindiv`) is computed on the device, in
  closed form;
- the `sml` path handles `m` that is not a multiple of `YTILE`, like `hf_`;
- the bias is hipBLASLt's bias vector rather than vLLM's broadcast one. Each
  wave loads its rows' bias when it starts a row tile, so the load overlaps
  the K loop, and adds it in FP32 before the conversion to D's type. A null
  bias address adds nothing, so the same kernels run GEMMs without a bias.

| C and D | n | Tiles (YTILE, UNRL) |
| ------- | - | ------------------- |
| BF16, FP16 | 1, 2 | (2, 2) |
| BF16, FP16 | 3, 4 | (2, 1) |

These are vLLM's tiles for each `n`. gfx950 only: the kernels size their LDS
stage for its 160 KB per CU and use its OCP FP8 encoding.

Predicated in `custom.config`: `batch == 1`, `n == N`, `K % 16 == 0`, and unit
strides on all four tensors. Rows past `m` read the last row and are not
written, so `m` needs no bound, and K needs none either. Rows are reduced as in
the BF16 and FP16 kernels, and the epilogue rounds every row the same way,
whether its row tile is whole or not, so these kernels also declare
`uniformSummationOrder: true`.

## Kernarg preload

The kernels take the arguments of the rocBLAS wvSpltK kernels, in the same
order: 72 bytes, of which the first 14 dwords (everything the staging and the
K loop read) are preloaded into SGPRs. `n` is passed but unused. The BF16 and
FP16 kernels with a bias epilogue append the bias address (80 bytes), and the
FP8 kernels the scale A, scale B and bias addresses (96 bytes), with the same
preload.

## Library logic

hipBLASLt picks these kernels for GEMMs without a bias through two `Range`
logic files in `gfx950/gfx950/Range/`: `gfx950_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml`
(BF16, shared with the rocBLAS wvSpltK kernels) and
`gfx950_Cijk_Alik_Bljk_HHS_BH_UserArgs.yaml` (FP16), and for GEMMs with a bias
through `gfx950_Cijk_Alik_Bljk_BBS_BH_Bias_B_UserArgs.yaml` and
`gfx950_Cijk_Alik_Bljk_HHS_BH_Bias_H_UserArgs.yaml`. Every row has `batch == 1`,
one `n` from 1 to 5 and `m >= 9`. The rows were measured on MI355X, over decode
shapes of current models, a power-of-two sweep, and random shapes, each with
the weights in cache and streamed from HBM. For each `n` and each cell of

- m: 9 to 1536, 3072, 6144, 12288, 24576, 49152, 98304, and above;
- K: 8 to 448, 1280, 2560, 5120, 10240, 20480, and above;

the file keeps what hipBLASLt picked before (its own kernel, or a rocBLAS
wvSpltK kernel for BF16) unless one of this `n`'s tiles is at least 3% faster
over the cell's shapes (6% for BF16 `n = 5`, whose single tile gains least);
among the tiles, it keeps the one that is best for this `n` overall unless
another is at least 3% faster. Below K = 449 the kernels leave most lanes idle
and get no rows. A cell without measurements takes a choice only if the
measured cells on either side of it in m agree; otherwise it keeps hipBLASLt's
previous choice. Three cells where hipBLASLt runs with the built library showed
no gain also keep it: under sustained load these kernels lose more clock than
hipBLASLt's own on the largest shapes, which standalone timing misses. Cells
where hipBLASLt's own kernel wins have no row. Rows never overlap, since
hipBLASLt takes the first row that contains the problem.

The bias rows were chosen the same way, against hipBLASLt's previous picks for
the same shapes with a bias of D's type, and lie inside the plain files' rows:
the bias problem type also accepts a problem without a bias, and hipBLASLt
searches the plain-GEMM files first, so a GEMM without a bias never takes a
bias row. Two FP16 cells (`n = 4` with m above 98304, and `n = 5` with m from
24577 to 49152, both at K from 2561 to 5120) where hipBLASLt runs with the
built library gained less than 3% keep hipBLASLt's previous kernels.

A custom kernel takes the logic file's problem type, so the plain files carry
the plain-GEMM one (no bias, activation or scale vector), and the bias files
the same type with a bias of D's type. A kernel with a bias epilogue serves
both, with a null bias address in a plain GEMM. The `custom.config`
`Features` also restrict each solution's own problem type: `SupportsActivation`
and `SupportsScaleAlpha` are false for every kernel, and `SupportsBias` for the
five kernels without a bias epilogue, so a kernel rejects what it does not
support even in a Bias/SAV logic file.

Within one device's logic, hipBLASLt searches the plain-GEMM placeholder library
before the Bias/SAV ones, and `Equality` before `Range` inside a placeholder.
Each bias file forms a placeholder of its own, searched after the plain-GEMM
one and before the Bias/activation/scale-vector ones, with no `Equality` file
in it, so moving a bias size off these kernels means taking it out of the bias
rows. The solutions refuse a user split-K or WGM override, since the kernels
take neither.
The BF16 file reuses the header of the shipped plain-GEMM logic
(`gfx950/gfx950/Equality/gfx950_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml`), so both
share a placeholder and its tuned sizes keep their kernels; tuning a size there
is how to move it off these kernels. gfx950 ships no plain-GEMM FP16 TN logic,
so the FP16 file forms a placeholder of its own, with the same header and the
BF16 problem type's data types set to FP16. A matched range whose kernel fails
its own predicates (for example `K % 8 != 0`) returns nothing, so the problem
falls through to the next library. General-batched (pointer-array) problems
skip custom kernels altogether, since these take plain A/B/C/D addresses.

The files use the MI350 (`0x75a0`) header. MI355X searches its own tuned logic
(`gfx950_id75a3`) first, so its tuned sizes keep their kernels. On MI350, the
ranges come before skinny sizes tuned in the same device's Bias libraries: the
BF16 bias rows take over 34 of the 53 skinny sizes in
`gfx950/gfx950/Equality/gfx950_Cijk_Alik_Bljk_BBS_BH_BiasSB_HAS_SAV_UserArgs.yaml`.
MI355X tunes 29 of those 34 itself, so the MI355X measurements behind the rows
cover only the other 5 of them.

The FP8 kernels are picked through `gfx950_Cijk_Alik_Bljk_F8BS_BH_SAB_UserArgs.yaml`
(BF16 D) and `gfx950_Cijk_Alik_Bljk_F8HS_BH_SAB_UserArgs.yaml` (FP16 D), in the
same directory, for GEMMs without a bias, and through
`gfx950_Cijk_Alik_Bljk_F8BS_BH_Bias_B_SAB_UserArgs.yaml` and
`gfx950_Cijk_Alik_Bljk_F8HS_BH_Bias_H_SAB_UserArgs.yaml` for GEMMs with a bias
of D's type. Their problem type is plain GEMM with scalar A and B scales, and
the bias files add that bias. gfx950 ships no other plain FP8 GEMM logic for
these problem types, so each file forms a placeholder of its own; the FP16 file
has the BF16 file's header with D's data types set to FP16. Each bias file forms
a placeholder of its own,
searched after the plain-GEMM one and before the FP8 Bias/activation/scale-vector
libraries, and its rows lie inside the plain file's rows, so a GEMM without a
bias never takes a bias row. FP8 GEMMs without A and B scales match these files
too, since hipBLASLt accepts a problem without scales in any scale mode, and
the kernels read a null scale as 1. Problems with an FP32 bias, an activation
or a scale-alpha vector, scale vectors, or `K % 16 != 0` fall through to the
libraries they reach today, and the solutions refuse a user split-K or WGM
override, since the kernels take neither.

The rows were measured on MI355X over decode shapes of current models, a
power-of-two sweep, and random shapes, each with the weights in cache and
streamed from HBM, with and without a bias. For each `n` and each cell of

- m: 9 to 1536, 3072, 6144, 12288, 24576, 49152, 98304, and above;
- K: 1024 to 1280, 2560, 5120, 10240, 20480, and 36864;

a file keeps the kernel where it is at least 3% faster than hipBLASLt's pick
over the cell's shapes, all of each pick's kernels counted. A bias cell also
needs its plain cell. Below K = 1024 the 64 lanes of a wave do not each get 16
bytes of K, and above K = 36864, the largest K measured, and in cells without
measurements, hipBLASLt keeps its own kernels. No row reaches `n * K` past the
LDS stage, where the kernels read the last tokens from global memory.

The FP8 Bias logic with BF16 D, which also accepts GEMMs without a bias, tunes
24 skinny shapes with `n` of 1, 2 or 4, among them the Llama-3.1-70B decode
GEMMs, in both the MI350 file
(`gfx950/gfx950/Equality/gfx950_Cijk_Alik_Bljk_F8BS_BH_BiasSB_HAS_SAB_SAV_UserArgs.yaml`)
and MI355X's (`gfx950/gfx950_id75a3/Equality/`, same name). MI355X searches its
own tuned logic first, so there those shapes keep their tuned kernels, with or
without a bias. On MI350 the files above come first, so these kernels take
over the 15 of them inside the BF16 rows. The rows leave out 5 more, where
these kernels ran 6% to 33% slower than the tuned ones on MI355X: K = 8192
with `m` = 8192 or 57344 at `n` = 2, and with `m` = 8192, 10240 or 57344 at
`n` = 4.

## Tensile metadata

Each `.s` embeds its Tensile `custom.config`, generated from the Tensile YAML
for its type and `n` that lists that `n`'s tiles:
`custom_vllm_wvsplitk_{bf16,f16}_tn_bias_n<N>.yaml` for the kernels with a bias
epilogue (`custom_vllm_wvsplitk_{bf16,f16}_tn_n<N>.yaml` runs them without a
bias), `custom_vllm_wvsplitk_{bf16,f16}_tn_n<N>.yaml` for the other five, and
`custom_vllm_wvsplitkq_f8_{bf16,f16}_tn_bias_n<N>.yaml` for the FP8 kernels
(`custom_vllm_wvsplitkq_f8_{bf16,f16}_tn_n<N>.yaml` runs them without a bias).
`AddCustomConfig` writes `SupportsBias: false`; the kernels with a bias
epilogue, the FP8 ones among them, set it to `true`, or their solutions in the
bias files would reject GEMMs with a bias. To refresh one, delete the existing
block first:
`AddCustomConfig` will not overwrite it. Replacement assembly must stay at code
object version 4 (see `../README.md`) and keep its `.amdgcn_target` /
`.amdhsa_code_object_version` directives.

```bash
python -m tensilelite.AddCustomConfig \
  tensilelite/CustomKernels/vllm/wvSplitK_vllm_bf16_tn_n1_y1u4.s \
  --yaml tensilelite/Tests/custom/custom_vllm_wvsplitk_bf16_tn_bias_n1.yaml \
  --origin vllm \
  --repository https://github.com/vllm-project/vllm \
  --version 9163190dda009a310d8c175d63860ac7c671ca90
sed -i 's/^    SupportsBias: false$/    SupportsBias: true/' \
  tensilelite/CustomKernels/vllm/wvSplitK_vllm_bf16_tn_n1_y1u4.s
```

## `wvSplitKrc_vllm_{bf16,f16}_tn_n<N>_k<SHARD>`

BF16 or FP16 I/O, FP32 accumulate, hipBLASLt TN with up to `N` tokens, and
hipBLASLt's bias vector of D's type or none:

```
D[m + n*ldd] = alpha * sum_k A[m*lda + k] * B[n*ldb + k] + beta * C[m + n*ldc] + bias[m]
```

These are vLLM's `wvSplitKrc_` from `csrc/rocm/skinny_gemms.cuh` at commit
`79ad9928c7e2765a35ee1cc3eb845935c1766245` (Apache-2.0), which vLLM runs on
gfx950 for 10 to 128 tokens, in its single-pass deterministic mode. A
workgroup of (64, 4) threads reduces `64 / G` rows of D, `G = min(N / 16, 4)`,
over one block of `SHARD` elements of K for all `N` tokens, with gfx950's
`v_mfma_f32_16x16x32_bf16` or `v_mfma_f32_16x16x32_f16`, and stores its FP32
partial sums. The grid is the row blocks by the K blocks. The workgroups of a
row block count themselves in, and the last to arrive sums the partials in
K-block order, applies the epilogue, writes D and resets the counters. Changes
from vLLM:

- alpha/beta epilogue with separate C and D and their own leading dimensions;
  C is not read when `beta == 0`;
- the bias is hipBLASLt's bias vector, one value per row of D, added in FP32
  after alpha and before the conversion to D's type; a null bias address adds
  nothing;
- the weights' leading dimension is a kernarg, and row offsets are 64-bit;
- the tokens are read only up to the last element of the last token (vLLM's
  clamp reads up to `ldb - K` elements past it), and staged with plain loads
  when a token row is not 16-byte aligned, which LDS DMA needs;
- a grid of row blocks by K blocks replaces vLLM's grid of one workgroup per
  CU, so the kernels also run shapes that need more workgroups than there are
  CUs, which vLLM gives to other kernels. They take the row-block count from
  m, not `gridDim.x`: at code object v4, `gridDim` is loaded from the dispatch
  packet, which made a call through hipBLASLt 2.6 times slower;
- the partials go in the caller's workspace and the counters in a flag block
  hipBLASLt keeps for each stream (below).

| n tile `N` | Rows per workgroup | K block `SHARD` |
| ---------- | ------------------ | --------------- |
| 16 | 64 | 512 |
| 32 | 32 | 512, 256 |
| 64, 128 | 16 | 512, 256 |

gfx950 only: the workgroup takes all 160 KB of LDS, and the MFMA instructions
are gfx950's.

Predicated in `custom.config`: `batch == 1`, `n <= N`, `m % 16 == 0`,
`K % 8 == 0`, `m * N / 4 <= 32768` (the counters, below), and unit strides on
all four tensors.

The `CustomKernel` block declares the grid `[TilesX, TilesK, One]`, where
`TilesK` is `ceil(K / SHARD)`, and the workspace type `TilesKPartials` with 4
bytes per element: one FP32 macrotile per workgroup, `ceil(m / (64 / G)) *
(64 / G) * N * ceil(K / SHARD) * 4` bytes. hipBLASLt reports that size as the
GEMM's workspace and does not pick a kernel the caller's workspace cannot hold.
The counters, `m * N / 4` ints, take the stream's block of the handle's
Stream-K flag table, which hipBLASLt passes as the Synchronizer to
`TilesKPartials` kernels: 32,768 ints that no other stream uses, zeroed when
hipBLASLt creates the handle and left at zero by every kernel that uses them.
The last workgroup of each row block resets its counters, and the predicate
keeps them inside the block. Two streams that share a handle, as PyTorch has
them, therefore never meet in the counters; each still needs its own
workspace for the partials.

Each element of D is the sum of its row block's partials in K-block order, and
each partial is reduced by the same MFMA sequence, whichever workgroup computes
it; the epilogue is compiled without contraction. The kernels therefore declare
`uniformSummationOrder: true`.

The kernels take 92 bytes of arguments, without kernarg preload: K, m, the A,
B, C, D, bias, workspace and Synchronizer addresses, n, the four leading
dimensions, alpha and beta.

### Library logic

hipBLASLt picks these kernels through rows in the gfx950 `Range` files of the
wvSplitK kernels above: `gfx950_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml` and
`gfx950_Cijk_Alik_Bljk_HHS_BH_UserArgs.yaml` without a bias, and their
`_Bias_B` and `_Bias_H` siblings with a bias of D's type. Each row covers one
tile's range of n (10 to 16, 17 to 32, 33 to 64 or 65 to 128), `batch == 1`,
m up to 2048 and K from 513 to 16384. The rows need up to 3 MiB of workspace;
with less, hipBLASLt keeps its previous kernels. They use 13 of the 14
variants vLLM builds, which are the ones that ship: BF16 at n = 128 uses only
the 512-element K blocks.

The rows were measured on MI355X, over decode shapes of current models (among
them MoE routers and MLA `kv_a_proj`), a sweep (m = 16 and powers of two to
8192, K from 768 to 16384) and random shapes, at both ends of each tile's
range of n, each with the weights in cache and streamed from HBM: every
kernel forced by solution index against hipBLASLt's previous pick, through
hipblaslt-bench. For each type, tile and cell of

- m: 16 to 128, 256, 512, 1024, 2048, 4096, 8192, 16384, and above;
- K: 513 to 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, and above;

a cell takes a kernel when it is at least 3% faster than hipBLASLt's previous
pick over the cell's shapes, hot and cold together, no slower at either end of
the range of n, and no shape more than 10% slower. The tile's K block is the
one best over its winning cells, unless the other is at least 3% faster in a
cell. A cell without measurements takes a kernel only if the cells on both
sides of it in m or in K agree. The bias rows follow the same rule on the same
shapes with a bias, within the plain rows and with their kernels, so a GEMM
without a bias never takes a bias row.

With the rows built, every measured shape inside them and 450 held-out random
shapes (any n from 10 to 128, 300 without and 150 with a bias) went through
hipblaslt-bench on both libraries, the shapes more than 5% slower four more
times, alternating libraries. A cell keeps its rows only if hipBLASLt is at
least 3% faster there and none of its shapes is more than 5% slower: that
drops 15 cells. On the shapes the rows take, develop's time over the new one
(geometric mean, with the weights in cache / streamed from HBM):

| Type | No bias | Bias of D's type | Held-out shapes |
| ---- | ------- | ---------------- | --------------- |
| BF16 | 1.33 / 1.33 | 1.36 / 1.36 | 1.31 / 1.29 |
| FP16 | 1.35 / 1.36 | 1.37 / 1.36 | 1.37 / 1.34 |

The median GEMM goes from 9.9 to 7.0 us. By tile, n = 10 to 64 gains 1.31 to
1.42, and n = 65 to 128 gains 1.22 to 1.29. On the model decode shapes the
rows take (the MoE routers of DeepSeek-V3, Qwen3-235B and GPT-OSS, DeepSeek-V3's
MLA `kv_a_proj`, and tensor-parallel slices of attention and MLP projections),
the gain is 1.35 to 1.42.

### Tensile metadata

Each `.s` embeds its Tensile `custom.config`, generated from the Tensile YAML
for its type and tile, `custom_vllm_wvsplitkrc_{bf16,f16}_tn_bias_n<N>.yaml`,
whose `_tn_n<N>.yaml` sibling runs the same kernels without a bias.
`AddCustomConfig` writes `SupportsBias: false`; these kernels set it to `true`.

```bash
python -m tensilelite.AddCustomConfig \
  tensilelite/CustomKernels/vllm/wvSplitKrc_vllm_bf16_tn_n32_k512.s \
  --yaml tensilelite/Tests/custom/custom_vllm_wvsplitkrc_bf16_tn_bias_n32.yaml \
  --origin vllm \
  --repository https://github.com/vllm-project/vllm \
  --version 79ad9928c7e2765a35ee1cc3eb845935c1766245
```

## gfx1201

The kernels named `*_gfx1201` port vLLM's skinny GEMMs for gfx12 from
`csrc/rocm/skinny_gemms.cuh`, with the configuration of its launchers
(`skinny_gemms_wvsplitk.cu`, `skinny_gemms_wvsplitkq.cu`), at commit
`392ed873c7fed4c41fafaad022f83f7d0fe9f57a` (Apache-2.0). They are
built for gfx1201 only: 32-lane waves and 64 KB of LDS per workgroup. All of
them take hipBLASLt's bias vector, one value of D's type per row of D (bias
source D), added in FP32 before the conversion to D's type. A null bias
address adds nothing, so the same kernels run GEMMs without a bias:

```
D[m + n*ldd] = alpha * sum_k A[m*lda + k] * B[n*ldb + k] + beta * C[m + n*ldc] + bias[m]
```

with `scaleA * scaleB` folded into alpha for FP8. Changes from vLLM, for
hipBLASLt's interface, as on gfx950:

- alpha/beta epilogue with separate C and D and their own leading dimensions;
  C is not read when `beta == 0`;
- hipBLASLt's bias vector rather than vLLM's broadcast one, loaded when a wave
  starts a row tile;
- every leading dimension is a kernarg, and 64-bit row offsets;
- rows past `m` read the last row and are not written, so `m` needs no bound.

### `wvSplitK_vllm_{bf16,f16}_tn_n<N>_y<YTILE>u<UNRL>_gfx1201`

BF16 or FP16, `n = 1` to `5`: the wave32 path of vLLM's `wvSplitK_hf_sml_` and
`wvSplitK_hf_big_`. Block `(32, 16)`, grid = device CU count, persistent over
`m`; each wave reduces `YTILE` rows over K with `UNRL` 16-byte loads per lane
in flight, with `v_dot2_f32_bf16` or `v_dot2_f32_f16` (through the compiler's
built-ins, where vLLM uses inline assembly), then DPP within each row of 16
lanes and a shuffle across the two. The weights are read with plain loads:
vLLM's nontemporal loads skip the Infinity Cache on gfx12, which on the RX 9070
XT made these kernels 2.7 to 2.9 times slower on weights that fit it, while
plain loads cost 0 to 5% on the shapes tried with the weights read from memory.
Each kernel picks `sml` (all `N * K` token elements staged once in LDS) or
`big` (K walked in chunks that fit) at run time; the tokens are staged packed at
stride K, reading only the K valid elements of each, and vLLM's host-side wave
balancing (`mindiv`) is computed on the device, as on gfx950. The tiles are the
ones the measured rows use (see Library logic):

| Type | n | Tiles (YTILE, UNRL) |
| ---- | - | ------------------- |
| BF16 | 1 | (1, 4), (1, 2) |
| FP16 | 1 | (1, 4) |
| BF16, FP16 | 2, 4 | (1, 4), (2, 2) |
| BF16, FP16 | 3 | (1, 4), (4, 2) |
| BF16, FP16 | 5 | (1, 4), (2, 4) |

Predicated in `custom.config`: `batch == 1`, `n == N`, `K % 8 == 0`, and unit
strides on all four tensors.

### `wvSplitKQ_vllm_f8_{bf16,f16}_tn_n<N>_y<YTILE>u<UNRL>_gfx1201`

FP8 (OCP E4M3) A and B with scalar scales or none, BF16 or FP16 C and D,
`n = 1` to `4`: the `__GFX12__` path of vLLM's `wvSplitKQ_hf_sml_` and
`wvSplitKQ_hf_`. Block `(32, 16)`, grid = device CU count; each lane loads 16
FP8 bytes of K at a time and accumulates with `v_dot4_f32_fp8_fp8`, and the
reduction uses DPP built-ins where vLLM uses inline-assembly DPP adds behind
`s_nop`. The weights are read with plain loads, as in wvSplitK. Each kernel
picks `sml` (all `N * K` token bytes staged in LDS) or `hf_` (the bytes that
fit staged, the rest read from global memory) at run time. A null scale
address reads as 1. The tiles are the measured rows':

| D | n | Tiles (YTILE, UNRL) |
| - | - | ------------------- |
| BF16 | 1 | (1, 4), (4, 2) |
| BF16 | 2 | (1, 2), (4, 1) |
| BF16 | 3 | (1, 4), (4, 1) |
| FP16 | 1, 2 | (1, 4), (4, 1) |
| FP16 | 3 | (1, 4), (2, 4) |
| BF16, FP16 | 4 | (1, 4), (2, 4) |

Predicated in `custom.config`: `batch == 1`, `n == N`, `K % 16 == 0`, and unit
strides on all four tensors.

### Summation order and arguments

Each row of D is reduced by one wave, with the same split of K over its lanes,
the same loop and the same reduction, wherever it falls. StaggerU is 0, and the
epilogue is compiled without contraction, so every row rounds alike whether its
row tile is whole or not. All the kernels declare `uniformSummationOrder: true`.

The kernels take the gfx950 wvSplitK kernels' arguments followed by the bias
address (80 bytes); wvSplitKQ appends the scale A, scale B and bias addresses
(96 bytes). gfx12 has no kernarg preload. `n` is passed but unused.

### Library logic

hipBLASLt picks these kernels through eight `Range` logic files in
`gfx1201/Range/`: `gfx1201_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml` and
`gfx1201_Cijk_Alik_Bljk_HHS_BH_UserArgs.yaml` (wvSplitK, without a bias),
`gfx1201_Cijk_Alik_Bljk_BBS_BH_Bias_B_UserArgs.yaml` and
`gfx1201_Cijk_Alik_Bljk_HHS_BH_Bias_H_UserArgs.yaml` (the same with a bias of
D's type), and `gfx1201_Cijk_Alik_Bljk_F8{B,H}S_BH_SAB_UserArgs.yaml` and
`gfx1201_Cijk_Alik_Bljk_F8{B,H}S_BH_Bias_{B,H}_SAB_UserArgs.yaml` (wvSplitKQ).
Their problem types are the gfx950 files': plain TN GEMM, FP8 with scalar A and
B scales, and a bias of D's type in the bias files. gfx1201 ships no plain-GEMM
TN logic, so each file forms a placeholder of its own. Every bias row lies
inside the plain rows, so a GEMM without a bias, which also matches the bias
problem type, never takes a bias row. The solutions refuse a user split-K or
WGM override, since the kernels take neither.

The files carry gfx1201's header (`[Device 73f0]`) with `CUCount: 32`. HIP
counts workgroup processors on RDNA4, so the 64-CU RX 9070 XT and Radeon AI PRO
R9700 report 32 and take the rows, and the 56-CU RX 9070 (28) keeps its
current kernels. hipBLASLt searches a device's logic for its CU count before
the logic for any CU count, which is all of gfx1201's other logic, and a
matched range whose kernel fails its own predicates (for example `K % 8 != 0`)
returns nothing, so other problems reach the libraries they reach today. On
those devices the rows come before the skinny sizes of gfx1201's other TN
logic, among them one tuned size, FP16 1280 x 1 x 1280 in
`gfx1201/Equality/gfx1201_Cijk_Alik_Bljk_HHS_BH_HAS_UserArgs.yaml`, which the
rows take: its cell is 21% faster through hipBLASLt with them.

The rows were measured on an RX 9070 XT, over decode shapes of current models,
a sweep (m = 9 and powers of two from 16 to 131072, K powers of two from 512
to 32768) and random shapes, `n = 1` to `5` (BF16, FP16) or `1` to `4` (FP8),
each with the weights in the Infinity Cache and read from memory, without and
with a bias: every tile by direct launch and hipBLASLt's previous pick through
hipblaslt-bench, twice each. As on gfx950, for each type, `n` and cell of

- m: 9 to 128, 512, 1536, 3072, 6144, 12288, 24576, 49152, 98304, and above;
- K: 512 to 1280, 2560, 5120, 10240, 20480, and above;

the file keeps hipBLASLt's previous pick unless one of this `n`'s tiles is at
least 3% faster over the cell's shapes, hot and cold together; among the
tiles, it keeps the one that is best for this `n` overall unless another is at
least 3% faster. Unlike gfx950, each `n` keeps at most two tiles, the best
overall and the one that adds most over the cells (all tiles would gain less
than 1% more, with three times the kernels), and the bias rows use the plain
rows' tiles. K below 512 was not measured and gets no rows. A cell without
measurements takes a tile only if the measured cells on either side of it in m
agree. With the rows built, every shape went through hipblaslt-bench again on
both libraries, and a cell keeps its row only if hipBLASLt is at least 3%
faster there and none of its shapes is more than 5% slower, after re-timing
such shapes on both libraries in turn. That drops 168 of the 1,445 cells: 29
that gain less than 3% through the library, and 139 with a shape more than 5%
slower, 46 of them at m up to 128, where few waves are busy and each walks all
of K. Bias rows outside the remaining plain rows go too. Rows never overlap,
since hipBLASLt takes the first row that contains the problem.

Through hipblaslt-bench on the measured shapes, without a bias, develop's
time over the new one (geometric mean over the shapes, with the weights in
the Infinity Cache / read from memory; a bias changes these by at most 0.05):

| Type | n = 1 | n = 2 | n = 3 | n = 4 | n = 5 |
| ---- | ----- | ----- | ----- | ----- | ----- |
| BF16 | 1.35 / 1.23 | 1.21 / 1.16 | 1.17 / 1.13 | 1.12 / 1.08 | 1.07 / 1.06 |
| FP16 | 1.32 / 1.22 | 1.20 / 1.14 | 1.16 / 1.12 | 1.11 / 1.08 | 1.07 / 1.06 |
| FP8, BF16 D | 1.82 / 1.61 | 1.83 / 1.63 | 1.59 / 1.45 | 1.45 / 1.38 | |
| FP8, FP16 D | 1.80 / 1.60 | 1.82 / 1.62 | 1.57 / 1.42 | 1.44 / 1.37 | |

Over the model decode shapes alone, which are large and read the weights at
close to the memory's bandwidth either way, BF16 and FP16 gain 1.10 / 1.04
(`n = 1`) to 1.02 / 1.00 (`n = 5`), and FP8 1.42 / 1.19 (`n = 1`) to
1.20 / 1.12 (`n = 4`). On 360 further random shapes, not used to choose the
rows, 1.1% of the GEMMs the rows take are more than 10% slower than before
(the worst 0.81x), at m from 600 to 5000 with K from 10,000 to 30,000.

### Tensile metadata

Each `.s` embeds its Tensile `custom.config`, generated from the Tensile YAML
for its kernel family, type and `n`, which lists that `n`'s kernels:
`custom_vllm_wvsplitk_{bf16,f16}_tn_bias_n<N>_gfx1201.yaml` or
`custom_vllm_wvsplitkq_f8_{bf16,f16}_tn_bias_n<N>_gfx1201.yaml`, whose
`_tn_n<N>_gfx1201.yaml` siblings run the same kernels without a bias.
`AddCustomConfig` writes `SupportsBias: false`; these kernels set it to `true`.

```bash
python -m tensilelite.AddCustomConfig \
  tensilelite/CustomKernels/vllm/wvSplitK_vllm_bf16_tn_n1_y1u4_gfx1201.s \
  --yaml tensilelite/Tests/custom/custom_vllm_wvsplitk_bf16_tn_bias_n1_gfx1201.yaml \
  --origin vllm \
  --repository https://github.com/vllm-project/vllm \
  --version 392ed873c7fed4c41fafaad022f83f7d0fe9f57a
```

## gfx1200

The kernels named `*_gfx1200` are the gfx1201 kernels above, built for gfx1200
(Navi 44: Radeon RX 9060 XT and RX 9060). The compiler defines the same
features for the two targets, so each `*_gfx1200.s` is its gfx1201 twin with
the target and the kernel name changed, and assembles to the same machine
code. The runtime loads only code objects built for the device's own target,
so gfx1200 needs its own. Their arguments, predicates, summation order and
tiles are the gfx1201 kernels', and all 35 ship: the gfx1200 rows use every
one.

### Library logic

hipBLASLt picks these kernels through eight `Range` logic files in
`gfx1200/Range/`, named and typed as gfx1201's:
`gfx1200_Cijk_Alik_Bljk_{BBS,HHS}_BH_UserArgs.yaml` and their
`_Bias_{B,H}` siblings (wvSplitK), and
`gfx1200_Cijk_Alik_Bljk_F8{B,H}S_BH[_Bias_{B,H}]_SAB_UserArgs.yaml`
(wvSplitKQ). gfx1200 ships no plain-GEMM TN logic either, so each file forms a
placeholder of its own; every bias row lies inside the plain rows, and the
solutions refuse a user split-K or WGM override.

The files carry gfx1200's header (`[Device 7580]`) with `CUCount: 16`.
hipBLASLt matches gfx1200 logic on the architecture and the CU count, not the
device name, so the rows apply to any gfx1200 that reports 16 CUs: the 32-CU
RX 9060 XT does and takes them, and the 28-CU RX 9060 (14) keeps its current
kernels. As on gfx1201, the CU-specific logic is searched before the rest of
gfx1200's, and a matched range whose kernel fails its own predicates returns
nothing.

The rows were measured on an RX 9060 XT (half the RX 9070 XT's CUs, a 128-bit
memory bus and 32 MB of Infinity Cache) over 288 shapes of m and K: the
decode GEMMs of the gfx1201 models (35 shapes, with the language-model heads),
the gfx1201 sweep (103 more) and 150 random shapes, each with `n = 1` to `5`
(BF16, FP16) or `1` to `4` (FP8), with the weights in the Infinity Cache and
read from memory, without and with a bias. Every tile ran through hipBLASLt by
solution index and hipBLASLt's previous pick by its heuristic, twice each, in
processes alternating the two libraries; a call's time is the sum of the
median durations of the kernels it launches, from a rocprofv3 kernel trace.
The card lowers its memory and fabric clocks while a kernel reads mostly from
the Infinity Cache and raises them only after some milliseconds of traffic, so
a time taken right after other work reflected that work's clocks: each GEMM
ran back to back in a HIP graph for 100 ms before its timed launch. With the
weights read from memory, the calls walk buffers spanning 128 MiB of 512 MiB.
Groups whose two times differed by more than 4% were timed twice more and take
the median.

The cells and rules are gfx1201's: a cell keeps hipBLASLt's previous pick
unless one of the `n`'s tiles is at least 3% faster over the cell's shapes,
hot and cold together, the `n`'s best tile overall unless another is 3% faster
there; bias rows use the plain rows' tiles, and K below 512 gets no rows. With
the rows built, every shape went through both libraries again, and a cell
keeps its row only if hipBLASLt is at least 3% faster there and none of its
shapes is more than 5% slower, after re-timing such shapes on both libraries.
That drops 97 of the 1,442 cells: 4 that gain less than 3% through the
library, and 93 with a shape more than 5% slower. Among them are the eight FP8
cells at `n = 3` and `4` with m up to 128 and K above 20480: there `n * K`
passes the 64 KB LDS stage, and at m = 64, K = 32768 hipBLASLt's split-K
kernels are 2.0 to 2.4 times faster. Bias rows outside the remaining plain
rows go too, which leaves 351 rows.

Through hipBLASLt on the measured shapes, without a bias, develop's time over
the new one (geometric mean over the shapes, with the weights in the Infinity
Cache / read from memory; a bias changes these by at most 0.02):

| Type | n = 1 | n = 2 | n = 3 | n = 4 | n = 5 |
| ---- | ----- | ----- | ----- | ----- | ----- |
| BF16 | 2.31 / 2.08 | 2.14 / 1.95 | 1.96 / 1.81 | 1.78 / 1.68 | 1.53 / 1.47 |
| FP16 | 2.30 / 2.08 | 2.14 / 1.94 | 1.95 / 1.80 | 1.79 / 1.68 | 1.52 / 1.46 |
| FP8, BF16 D | 2.43 / 2.13 | 2.25 / 1.98 | 1.93 / 1.74 | 1.77 / 1.63 | |
| FP8, FP16 D | 2.40 / 2.12 | 2.25 / 1.98 | 1.89 / 1.73 | 1.75 / 1.61 | |

These gains are larger than gfx1201's because hipBLASLt's previous gfx1200
picks are slower on skinny shapes: at m up to 512 the new kernels are 3.8
times faster in the median, and 1.5 to 13 times for nine GEMMs in ten. Over
the model decode shapes alone, which are large
and read the weights at close to the memory's bandwidth either way, BF16 and
FP16 gain 1.15 / 1.07 (`n = 1`) to 1.07 / 1.03 (`n = 5`), and FP8 1.13 to
1.15 / 1.05 (`n = 1`) to 1.09 to 1.10 / 1.03 (`n = 4`). On 360 further random
shapes, not used to choose the rows (1,440 GEMMs over the types, `n`, bias and
cache states), 83% of the GEMMs take the rows; of those, 1.7% are more than 5%
slower than before and 0.7% (8) more than 10%, all with weights of 24 to 54 MB,
around the Infinity Cache's 32 MB, and all but one with the weights in it. The
worst, FP8 with FP16 D at 8745 x 1 x 4224, is 1.87 times slower there and 4%
faster with the weights read from memory.

### Tensile metadata

The Tensile YAMLs are the gfx1201 ones with the kernels renamed and run on
gfx1200 only: `custom_vllm_wvsplitk_{bf16,f16}_tn[_bias]_n<N>_gfx1200.yaml`
and `custom_vllm_wvsplitkq_f8_{bf16,f16}_tn[_bias]_n<N>_gfx1200.yaml`. Each
`.s` embeds the `custom.config` that `AddCustomConfig` generates from its
`_bias` YAML, with `SupportsBias: true`, as for gfx1201.

## gfx942

`wvSplitK_vllm_bf16_tn_n<N>_y2u2_gfx942` is the BF16 wvSplitK for gfx942,
`n = 1` and `2`, without a bias epilogue, with row tile 2 and `UNRL` 2. The source is
`csrc/rocm/skinny_gemms.cuh` at commit
`7e8f855cd08588859790d3ba0ae602149aad6999` (Apache-2.0), the K loop, the
`v_mfma_f32_4x4x4_16b_bf16` dot products and the DPP reduction of
`wvSplitK_hf_sml_` and `wvSplitK_hf_big_`. Block `(64, 16)`, grid = device CU
count, 64 KB of LDS per workgroup. Changes from vLLM, besides the epilogue, the
leading dimensions and the device-side `mindiv` of the gfx950 kernels:

- the tokens pass through VGPRs into LDS, since gfx942 has no LDS DMA, and only
  the K valid elements of each token are read;
- the last partial step of K is a separate step whose lanes past K multiply
  zero by zero, so that an Inf or NaN weight reaches only its own row, and the
  other steps need no bounds checks;
- rows past `m` read the last row and are not written, so `m` needs no bound.

Predicated in `custom.config`: `batch == 1`, `n == N`, `K % 8 == 0`, and unit
strides on all four tensors. Each row of D is reduced by one wave, with the same
split of K and the same reduction wherever it falls, so the kernels declare
`uniformSummationOrder: true`. They take the gfx950 kernels' 72 bytes of
arguments, with the same preload.

hipBLASLt picks them on devices with 80 CUs (MI308X) through
`aquavanjaram/gfx942_80cu/Range/aquavanjaram_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml`.
It has the header of the plain-GEMM `Equality` file beside it, so both share a
placeholder. `Equality` is searched first, so the 10 sizes with one or two
tokens that were tuned there are taken out of it; tuning a size there again is
how to move it off these kernels. The rows cover `m >= 1024` and `K >= 1024`,
with no upper bound.

On one MI308X, `hipblaslt-bench` was timed with and without these rows at 54
sizes: `m` from 1024 to 124,160, `K` from 1024 to 20,728, the weights read from
memory. The median time is lower at all of them, by 5% (`8192 x 2 x 1024`) to
56%, leaving out two sizes where the previous pick was unusually slow. 24 of the
sizes are random and were not used to choose the bounds. Smaller `m` and `K`
were not timed. For `n = 2` vLLM uses row tile 4 at the larger sizes; with both
tiles timed in turn at 30 sizes with `m >= 4096`, tile 4 took from 4% less to 9%
more time than tile 2, 2% more in the geometric mean, so only tile 2 is here.

Each `.s` embeds the `custom.config` that `AddCustomConfig` generates from
`custom_vllm_wvsplitk_bf16_tn_n<N>_gfx942.yaml`.
