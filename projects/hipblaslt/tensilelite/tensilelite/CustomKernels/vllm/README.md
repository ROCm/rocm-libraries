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
