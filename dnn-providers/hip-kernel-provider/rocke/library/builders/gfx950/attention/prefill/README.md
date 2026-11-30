# Dense flash-attention prefill (gfx950 / MI355X)

Productized dense causal flash-attention prefill kernel for gfx950, authored in the
rocke IR DSL. Forward-only, bf16/fp16, head_dim 64/128, MHA or GQA.

- Kernel: [`kernels/gfx950/attention_dense.py`](../../../../kernels/gfx950/attention_dense.py)
  (`Gfx950AttentionDenseSpec`, `build_attention_dense`, `supports_attention_dense`)
- Host builder / launcher (this dir): `attention_dense_prefill.py`

## Baked-in levers (always-on, no env gates)

- **CK-1 transposed PV** — P feeds the PV MFMA in its native QK-output layout via a
  half-local V load (`pv32_v_load_paired`); the cross-half P-relayout shuffle is gone
  (~96 `ds_bpermute` removed). +35% over the pre-CK-1 winner.
- **LDS bank-conflict padding on K** (`[NBUF, BN, D+8]`) — kills the 8-way conflict on
  the QK K-reads. The dominant base win (+80% over the naive baseline).
- **native `exp2_fast`** (`v_exp_f32`, no overflow guard; softmax argument is always
  `<= 0`).
- **full-population `sched_group_barrier` template** (DS_READ/MFMA/VALU/TRANS per PV
  step).
- **diagonal-only causal masking** — mask-free body over below-diagonal KV tiles
  (~94% at Sq=8192) plus a masked diagonal tail.
- **depth-1 cluster split** fusing exp2 into the PV MFMA loop for MFMA/VALU co-exec.
- **vectorized O store**.
- **qualified wide LDS DMA** — the aligned persistent D128/BN64 path can use two
  `buffer_load_dwordx4 ... lds` operations per operand/wave with 520/544-half
  slab-padded K/V layouts. IGLP-1 owns this loop schedule and K-major PV traversal
  keeps the 256-VGPR kernel spill-free.

head_dim / causal / window size / dtype are baked at build time. On the aligned,
unshifted path `batch`, `seqlen_q`, `seqlen_kv`, `num_query_heads` and
`num_kv_heads` are **runtime kernel params**, on both the grid and the persistent
body — the spec declares them in `runtime_param_fields`, the launcher cache key
excludes them, and one compiled binary therefore serves every shape and head count
(see
[runtime param field](../../../../../platform/dsl_docs/instances/attention.md#runtime-param-fields)).
The persistent body also takes a host-computed fast-division magic/shift pair per
work-decode divisor, so its grid-stride decode does no runtime division.
Sub-modes that still bake the shape into the body — ragged, varlen, paged, moving
bottom-right causal, and the `gqa_pair` / `gqa_pair_2phase` persistent orders (their
workgroup count is a formula of the shape) — keep per-shape identity. Baked grid kernels
still take batch and both seqlens as parameters; that ABI does not make a baked
diagonal safe to reuse for a different sequence-length difference.

Q, K, V and O are logical `[B, S, H, D]` views of any storage layout the host admits: every
kernel takes twelve trailing `i32` arguments, a batch, head and token element stride per
tensor (the head-dim stride is 1), after all other parameters, so BSHD, BHSD, batch slices
and packed QKV views launch without a copy. The grid body, its KV-segment form, the
persistent body in every order that reads the runtime shape, and the wide-DMA form read
them. The `gqa_pair` orders, the fp8 K/V-cache bodies, ragged, varlen and paged specs, and
the additive-bias bodies (`use_additive_bias`) take the arguments and ignore them;
`run_attention_dense_torch` admits packed tensors only for those (`body_serves_strides`) and
raises `ValueError` for any other layout; serving strides there is open work, per body
family: additive bias, fp8 K/V-cache, ragged, varlen and paged, and `gqa_pair` orders.
A strided O is refused with `kv_segments > 1`,
and so is an O whose bytes meet those of Q, K or V (the kernel writes O while other
workgroups still read the inputs). The strides are not a spec field: the kernel name and
the cache key do not change. The admission rules (stride multiples, alignment, overlap,
size limits) are in `kernels/common/_attention_dense_strides.py`.

Tile/resource knobs are `block_n`, `waves_per_eu`, and `lds_k_group_pad`;
persistent scheduling knobs are `num_persistent`, `interleave`, and `wide_lds_dma`;
block-order knobs are `persist_decode`, `nonpersist_decode`, and
`chiplet_num_xcds` (see `../ALGORITHM.md` §8.2).

The measured cost of the launch-time strides against the baseline kernels and the
strided-layout catalog sweep, for gfx942 and gfx950, are in
[`dense_attention_launch_time_strides_case_study.md`](dense_attention_launch_time_strides_case_study.md).

## Persistent (grid-stride) mode

`Gfx950AttentionDenseSpec(persistent=True, num_persistent=256)` emits a persistent variant:
a 1-D grid of `num_persistent` long-lived CTAs grid-strides over the
`W = (seqlen_q // 256) * Hq * B` work items, so the per-CTA launch/dispatch + scalar
setup + K/V-prime cold-start is amortized once per CU instead of once per query-block.
This closes the causal fixed-cost amortization gap. `num_persistent=256` = one 8-wave
block per CU on MI355X (256 CUs) at 2 waves/SIMD; larger oversubscribes the CUs (tail
loss). The work-item decode is `persist_decode="auto"` by default. For aligned
causal attention auto selects `hq_minor_swz` for large MHA, else `bt_hkv_minor`
with fewer batches than XCDs; otherwise `hkv_major` for GQA with enough work per
KV head, else `qb_major`. Query blocks are folded
or pair-folded under causal masking without a sliding window. The GQA-pair decodes below are explicit
only.

### Balanced GQA-pair decode

`persist_decode="gqa_pair"` maps two neighboring CTAs to one
`(low_qb, high_qb, hkv, batch)` group. Each CTA handles half of the local query
heads at both complementary query blocks. The complementary blocks have constant
combined causal cost, while consecutive local query heads reuse the same K/V head
through L2.

The explicit mode requires persistent causal attention, aligned sequence lengths,
even `NQB` and GQA ratio, and `NP == NQB*Hkv*B`. It composes numerically with
`interleave`, attention sinks, and aligned sliding-window attention. Auto does not
select it: on the shapes it fits, the default block orders measured ahead.

`persist_decode="gqa_pair_2phase"` assigns one query head to each CTA and processes
complementary query blocks in two grid-stride phases. It requires
`NP == NQB*Hkv*B*gqa/2` and, like `gqa_pair`, is explicit only.

### Wide LDS DMA

`wide_lds_dma=True` is the gfx950 D128/BN64 persistent fast path. It changes the
per-row 32-bit DMA layout into FlyDSL-compatible slabs:

- K: `8 × 2 × 520` half elements per tile (`+8` padding per 512-half slab);
- V: `8 × 2 × 544` half elements per tile (`+32` padding);
- two 128-bit-per-lane DMA instructions per operand/wave;
- 68,096 B total double-buffered LDS, down from 75,776 B;
- IGLP-1 instead of the narrow path's manual scheduling directives.

The dispatcher enables it for aligned persistent causal D128/BN64 fp16 and bf16
shapes without sliding windows, sinks, or ragged lengths, whatever the block
order.

## Measured (MI355X, bf16, D=128, Hq=128, Hkv=8, causal, Sq=8192)

> These measurements predate the current block orders. Where they show
> `hkv-major` as the default or `gqa-pair` as auto-selected, auto now picks
> `bt_hkv_minor` / `qb_major`, which measured ahead of the pair decodes on
> their shapes.

Absolute MI355X TFLOPS swing **±25–30% with auto-clock**, so only **same-session
ratios are load-bearing**; the table below is one representative session, with each
number pinned to its exact config (grid / decode / V-pad / lazy):

| config | grid | decode | V-pad | lazy | TFLOPS |
|---|---|---|---|---:|---:|
| default grid | one-CTA/q-block | — | 32 | on | ~543 |
| persistent baseline | persistent NP=256 | qb-major | 0 | off | ~877 |
| persistent + V-pad | persistent NP=256 | qb-major | 32 | off | ~912 |
| **persistent (shipped default)** | persistent NP=256 | **hkv-major** | 32 | on | **~948** |

The load-bearing, clock-invariant deltas: hkv-major vs qb-major ≈ **1.04×** (L2 hit
57%→~93%), V-pad 0→32 ≈ **+5%** (clears the transposed-PV bank conflicts), lazy ≈
**+2%**. The shipped default (`persistent=True`, `persist_decode="auto"`,
`lazy_rescale=True`, `lds_v_row_pad=32`) is the last row. All configs are 0 VGPR
spill and parity-identical vs `torch.nn.functional.scaled_dot_product_attention`
(max abs err ~1.46e-3 at Sq=8192).

## Measured Llama-3-8B target (MI355X, fp16)

For `B=1, Sq=Skv=8192, Hq=32, Hkv=8, D=128, causal`, five-round same-GPU
ABBA measurements repeated twice for the final wide-DMA+IGLP kernel:

- unchanged qb-major baseline: 750.2–752.6 TFLOPS median;
- gqa-pair + wide DMA + IGLP-1: 903.2–903.7 TFLOPS median;
- paired ratio: 1.20028–1.20110x;
- max absolute error: `1.92e-4`;
- resources: 256 VGPR, 68,096 B LDS, zero scratch/spills, 256 CTAs;
- static load-to-LDS instructions: 64→16; total ISA instructions: 2,239→2,041.

The gqa-pair step raised estimated L2 hit rate 32.0%→65.1%, halved fetch volume
934→463 MB, and raised MFMA utilization 32.8%→40.5%. The final ATT trace shows
wide DMA + IGLP reducing LDS-wait share 30.3%→7.6% and the mapped PV MFMA
callsite 19.4%→5.3%.

## Ungated dashboard sweep (MI355X)

The capability-gated policy was measured against the previous exact-shape policy
on the 90 unique dense shapes from the 2026-09-02 Solera export. Both runs used
the same n07 GPU and robust per-shape timing (five samples, each targeting at
least 100 ms, with the median reported):

- 90/90 shapes passed numerical parity; 53 used wide DMA and 17 used a balanced
  GQA-pair mapping;
- geometric-mean throughput improved **5.20%** over all 90 shapes and **8.88%**
  over the 55 shapes whose emitted kernel changed;
- the 16 shapes whose pair mapping changed improved **16.3%** geometric mean
  (the 11 D128/wide shapes moving from qb-major to a pair mapping improved
  **19.9%**); wide DMA with unchanged work ordering improved its 37-shape cohort
  by **6.08%**;
- wins against the dashboard FlyDSL values increased from 45/82 to 54/82;
- the largest gains were Hq32/Hkv8 S4096: fp16 **669→845 TFLOPS (+26.2%)** and
  bf16 **689→885 TFLOPS (+28.5%)**;
- no changed shape regressed by 1%; the only negative changed-shape delta was
  fp16 Hq128/Hkv8 S8192 at **-0.4%**, within run noise.

## Usage

```bash
# parity + benchmark (default shapes 256/512/2048/8192)
python attention_dense_prefill.py                 # default (one CTA per query-block/head)
python attention_dense_prefill.py --block-m 128   # explicit query-tile geometry
python attention_dense_prefill.py --persistent    # persistent grid-stride (NP=256)
python attention_dense_prefill.py --bn 128        # sweep block_n
python attention_dense_prefill.py --vpad 16       # explicit V-row LDS pad
python attention_dense_prefill.py --persistent --np 256 --interleave
python attention_dense_prefill.py --persistent --persist-decode gqa_pair
python attention_dense_prefill.py --persistent --persist-decode gqa_pair_2phase
python attention_dense_prefill.py --persistent --persist-decode gqa_pair --wide-lds-dma
```

Programmatic:

```python
from kernels.gfx950.attention_dense import (
    Gfx950AttentionDenseSpec,
    build_attention_dense,
)

spec = Gfx950AttentionDenseSpec(
    batch=1, seqlen_q=8192, seqlen_kv=8192,
    num_query_heads=128, num_kv_heads=8, head_size=128,
    causal=True, dtype="bf16",
    block_m=256, block_n=64, lds_v_row_pad=32,
    persistent=True, num_persistent=256,   # grid-stride persistent variant
)
kernel = build_attention_dense(spec)       # -> KernelDef; compile with backend="python"
```

### Optional LSE through the direct runner

LSE (log-sum-exp — the logarithm of the softmax denominator) is an explicit
compile-time opt-in on the concrete gfx950 dense spec. The caller allocates its
buffer; the runner still returns only `out`.

```python
import torch
from kernels.gfx950.attention_dense import (
    Gfx950AttentionDenseSpec,
    run_attention_dense_torch,
)

spec = Gfx950AttentionDenseSpec(
    batch=1, seqlen_q=512, seqlen_kv=512,
    num_query_heads=32, num_kv_heads=8, head_size=128,
    causal=True, dtype="fp16", emit_lse=True,
)
# q/out: [1, 512, 32, 128]; k/v: [1, 512, 8, 128], on the same GPU.
lse = torch.empty((1, 32, 512, 1), dtype=torch.float32, device=q.device)
result = run_attention_dense_torch(
    spec=spec, q=q, k=k, v=v, out=out, lse=lse, scale=128**-0.5,
)
# result is out; lse is written on the launch stream.
```

Statistics use natural logarithms and FP32, not the output tensor's layout:
fixed-length, fixed ragged, and paged queries use contiguous `[B, Hq, Sq, 1]`;
packed queries use contiguous `[Tq, Hq, 1]` in packed Q order. The LSE buffer must
share the inputs' device and must not overlap inputs, output, sinks, or metadata.
With `emit_lse=True`, `lse` is required; with the flag disabled, supplying it is
an error. Keep all buffers alive until the supplied stream completes.

A row with no allowed real keys writes exact-zero output and `LSE=-inf`.
A finite attention sink contributes only to the denominator; an otherwise empty
row writes zero output and `LSE=sink`. Nonempty rows write the same `O` bits as
the LSE-off kernel.

This opt-in covers the existing legal gfx950 dense modes: ordinary/persistent,
fp16/bf16, D64/D128, head sharing, supported masks/windows, fixed ragged, paged,
aligned packed inputs, sinks, and supported wide-load variants. Existing mode
restrictions still apply. Enabled packed inputs require same-device int32
cumulative offsets of length `B+1`, monotone from zero to each packed extent.
Each nonempty Q length must be a `block_m` multiple and at most spec `seqlen_q`;
each KV length must be a `block_n` multiple and at most spec `seqlen_kv`, and
positive unless the sequence has no queries. Zero-Q sequences write no rows and
never read their keys. These offset-content checks may synchronize; LSE buffer
checks use metadata only.

The same offset checks run on every packed launch, with LSE or without
(`validate_dense_varlen_offsets`; without LSE, `validate_varlen=False` skips them,
except for a launch with an additive bias). Two valid inputs are not implemented:
a sequence with queries and no keys (`NotImplementedError` without LSE), and,
without LSE or an additive bias, with a sliding window, a sequence whose last query
rows see no key (`q_len - kv_len >= window`; `NotImplementedError`), because only
the LSE and bias epilogues zero such a row.

Through the dispatcher, set `emit_lse=True` on a pinned dense `AttentionRequest` and
pass the buffer as `tensors["lse"]`; `dispatch_attention(req).bind_torch(tensors)`
then launches the LSE kernel. A candidate whose kernel cannot write LSE does not
declare the `lse` feature, so an LSE request is refused rather than routed to a
kernel without the output. The prefill CLI, hipDNN, and the standalone split-KV
decode kernels do not write LSE; unified attention writes it on its split-KV and
tiled 2D paths on gfx942/gfx950 (see `dispatch/attention/README.md`). The gfx942
dense kernel has the same opt-in.

### Optional additive bias through the direct runner

An additive bias (hipDNN's `attn_mask`, PyTorch's float `attn_mask`) is added to the
scaled scores before the mask: `softmax(QK * scale + bias)`. It is a compile-time
opt-in on the gfx950 dense spec, `use_additive_bias=True`, served by the grid body
only (the persistent body and paged K/V refuse it). The kernel name gains `addb`.

```python
spec = Gfx950AttentionDenseSpec(
    batch=2, seqlen_q=512, seqlen_kv=512,
    num_query_heads=32, num_kv_heads=8, head_size=128,
    causal=True, dtype="bf16", use_additive_bias=True,
)
# One bias row per (batch, query head, query): [B, Hq, Sq, Skv]. Any leading axis may
# be 1 to broadcast, e.g. a [1, 1, 1, 512] key-padding row shared by every query.
bias = torch.zeros((2, 32, 512, 512), dtype=torch.float32, device=q.device)
run_attention_dense_torch(
    spec=spec, q=q, k=k, v=v, out=out, additive_bias=bias, scale=128**-0.5,
)
```

- **Layout.** fp32 `[B|1, Hq|1, Sq|1, Skv]`, on q's device, indexed by the query head
  (not the KV head). The key axis must be full length at unit stride; the other strides
  are free (a padded row pitch works), and an extent-1 axis broadcasts through stride 0.
  Under varlen, `Sq`/`Skv` are the spec maxima and each sequence reads its rows by
  in-sequence position, so the offsets are always checked (a device sync; see the
  packed-offset rules above).
- **Size.** The kernel indexes the bias in i32: a launch whose largest element index
  reaches 2**31 (8 GiB of fp32) raises `NotImplementedError`; broadcast an axis or split
  the launch. Strides that reach past the tensor's storage raise `ValueError`.
- **Masking values.** `-inf` masks a key. A row with no unmasked key writes zero output
  and `LSE=-inf` (`LSE=sink` with a finite sink), as the hipDNN reference does for a row
  of `-inf` scores. A finite bias is an ordinary score, except that one below -2**97
  (about -1.6e29) is raised to that, which keeps it above the kernel's own mask
  sentinel. A row whose visible keys are all below it (e.g. `finfo(float32).min`
  padding) therefore gets the uniform softmax over them, as the reference and PyTorch
  give it (O = mean(V) over the keys the mask leaves), with an `LSE` of about -2**97
  where theirs is about the bias itself; biases that differ below -2**97 are not told
  apart. A NaN bias on a visible key makes its row NaN (O and `LSE`), as in the
  reference; a NaN on a key the mask removes is ignored. A bias above about 2.3e38
  overflows to a NaN row.
- **Composes with** every mask (none, top-left and bottom-right causal, sliding window,
  lookahead), fixed ragged, packed varlen, sinks and LSE, fp16/bf16, D64/D128.
- **Packed Q, K, V and O only.** The bias bodies take the twelve Q/K/V/O stride
  arguments and ignore them: the bias read indexes only by the bias's own three
  strides, and the bias bodies were added while the stride work was open and were not
  ported to it. The D128 bias body with LSE already sits at the 256-VGPR budget (it
  keeps its bias loads scalar because the 4-wide ones spill), so the extra stride
  arithmetic may not fit. A strided Q, K, V or O raises `ValueError`; the hipDNN
  engine declines such a graph with the cause `attn_mask`. Serving strides here is open
  work.

Through the dispatcher, set `use_attn_bias=True` (fp32 only: `attn_bias_dtype="f32"`) on
an `AttentionRequest` pinned to `gfx950_dense_grid` and pass the bias as
`tensors["attn_bias"]`. hipDNN ships the bias kernels at the 128/64 tile only (see the
`gfx950_attention_dense` descriptor README).

Through the dispatcher (opt-in: pin the candidate by `algorithm` and `spec_id`,
and optionally a swept point by `tuning_id`):

```python
from dispatch.attention import AttentionRequest, attention_tuning_spec
from kernels.gfx950.attention_dense import run_attention_dense_torch

req = AttentionRequest(
    batch=1, nhead_q=128, nhead_k=8, seqlen_q=8192, seqlen_k=8192,
    hdim_q=128, hdim_v=128, arch="gfx950", dtype="bf16", mask_type=1,
)
tuning = attention_tuning_spec(req, "gfx950_dense_persist_widedma")
# tuning.tuning_id replays this point; tuning.kernel_spec is the dense spec.
run_attention_dense_torch(spec=tuning.kernel_spec, q=q, k=k, v=v, out=out, scale=1/128**0.5)
```

There are two algorithms, one per body, and three candidates:

| `algorithm` | `spec_id` | Body |
|---|---|---|
| `attention_dense_grid` | `gfx950_dense_grid` | one CTA per query block and head |
| `attention_dense_persist` | `gfx950_dense_persist` | persistent grid-stride |
| `attention_dense_persist` | `gfx950_dense_persist_widedma` | persistent with wide LDS DMA (D128, `block_n=64`) |

Nothing is chosen for the caller: an unpinned request keeps the unified 2D/3D
path. The tile (`block_m` 128 or 256, `block_n`) and knobs such as
`num_persistent`, `persist_decode` (including `gqa_pair` / `gqa_pair_2phase`),
`interleave`, `nonpersist_decode` (grid body) and `waves_per_eu` are spec
fields of the candidate; set them with `tuning_spec_with_knobs(req, spec_id,
knobs)` or replay a swept `tuning_id`. The kernel name exposes the decisions
through `wdma` and the block-order tokens (e.g. `bthkvmin`, `gqapair`,
`nphqminswz`).

For bottom-right masking, set `mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL`
(exported by `dispatch.attention`). With unequal Q/K lengths, only the grid
algorithm of this standalone gfx950 dense path admits it; the persistent
candidates reject it. Equal lengths preserve the equivalent top-left path.
`TOP_LEFT_CAUSAL` (unshifted `key_pos <= query_pos`) is served on gfx950 for
unequal Q/K lengths too, including non-tile-aligned (ragged) lengths in both
directions (`seqlen_q < seqlen_k` and `seqlen_q > seqlen_k`).

**The attention band.** `algorithm="auto"` uses the unified 2D/3D paths or their
eligible dense-pipe/D256 candidates. On gfx950 those kernels compute the cuDNN /
hipDNN band `(left, right, diagonal_alignment)`: key `k` is visible to the query at
diagonal position `d` iff `d - k < left` (when set) and `k <= d + right`. An
`AttentionRequest` spells it with `sliding_window` (left, 0 = unbounded),
`right_bound` (-1 unbounded = default, 0 causal, R > 0 lookahead) and
`diagonal_alignment` (unset = TOP_LEFT, or the causal kind's own alignment; 0
TOP_LEFT, 1 BOTTOM_RIGHT; only matters when `seqlen_q != seqlen_k`). Setting it
against a causal kind's alignment, mixing it or `right_bound` with the explicit
`window_left` / `window_right` / `window_bottom_right` fields, or naming
`SLIDING_WINDOW` without a window or a lookahead is rejected, not ignored:

| mask_type | band |
|---|---|
| `NO_MASK` | the trio as given: no bounds = full attention (the SDPA default in cuDNN, FlashAttention, PyTorch); `sliding_window` alone = a left-only (non-causal) window; with `right_bound` = a two-sided window or a lookahead |
| `SLIDING_WINDOW` | the same trio, but it must name a window or a lookahead (`sliding_window > 0` and/or `right_bound > 0`); a bare causal mask is `TOP_LEFT_CAUSAL` |
| `TOP_LEFT_CAUSAL` / `BOTTOM_RIGHT_CAUSAL` | right bound 0, alignment from the kind (a causal window = these + `sliding_window`) |

Full attention at `seqlen_q == 1` (single-token decode) is the same computation as
bottom-right causal, so it is dispatched to the causal kernels and the decode-only
candidates (strided-KV, d256 decode) keep serving the default `NO_MASK` request. A
decode *window* is a different band: `NO_MASK` + `sliding_window` is the top-left
non-causal window, so a decode caller that wants the last-`W`-keys window passes
`BOTTOM_RIGHT_CAUSAL` (or `diagonal_alignment=1`). Candidates without band support
reject any real band with a `cannot serve features ['band']` capability reason.

Kernel variants are distinct bodies and names: `_tl` (top-left), `_rbu` / `_rb<R>`
(unbounded / R-key right bound, plus `_sw<W>` for a non-causal window); at equal
length the alignments coincide, so the default body is kept. Window, right bound
and the sinks / softcap options compose; ALiBi and QQ-bias are only defined for
causal masks. At `seqlen_q == 1` top-left attends only key 0, which is the
definition of top-left, not a bug. A row whose band holds no key outputs zeros (the
same in the unified and dense kernels, and what PyTorch SDPA returns for a fully
masked row), except in packed varlen dense launches without LSE or an additive bias:
the launcher rejects a keyless-window sequence on the host there instead of zeroing
it (a sequence with queries and no keys is rejected in every packed launch).

The standalone dense kernel (`algorithm="attention_dense_grid"` / `"attention_dense_persist"`) implements the same band
on the top-left diagonal -- full attention (including ragged cross-attention
`seqlen_q != seqlen_k`), left-only / two-sided windows and lookahead, in both the
grid and persistent algorithms (kernel names `_full`, `_causal`, `_swa<W>`, `_rb<R>`).
It does not implement a window or lookahead at bottom-right alignment with
`seqlen_q != seqlen_k`; that request is rejected with a reason, and `algorithm="auto"`
routes it to the unified kernels.

Per-sequence alignment: for the paged unified kernels `seqlen_q` / `seqlen_k` are
the batch maxima and the diagonal is derived per sequence at runtime, so on gfx950
`TOP_LEFT_CAUSAL` (or the top-left alignment of the band fields) selects the `_tl`
body even when the two maxima are equal; it is never folded into bottom-right. Only
dense, which takes uniform lengths, folds the alignments at equal length. On arches
without a top-left kernel (gfx942 / gfx1250) the legacy equal-length shortcut remains
and serves top-left with the bottom-right body, which is correct only when every
sequence has `q_len == kv_len`.

Known gap: the C++ engine (`platform/cpp/instances/`, the tiled 2D / 3D and unified
bodies, with the `library/tests/parity/*_emit` pairs) does not yet mirror the
`causal_top_left` / `right_bound` bodies. The default mask is unchanged, so the
Python/C++ byte-identity gate still holds, and the new variants' lowered IR is pinned
by representative cases in `platform/tests/golden/rocke_representative_ir_sha256/`
(Python only). Mirroring them in C++ and adding emit pairs is tracked as a follow-up.

Every alias above (causal kinds fix the right bound at 0, full attention ignores the
alignment, single-token full attention is causal, equal-length top-left folds for the
dense kernel only) is resolved in one place, `normalize_band` in
[common.py](../../../../dispatch/attention/common.py), into a frozen `AttentionBand(left_bound,
right_bound, alignment)`. The unified problem fields, the feature set and the dense
band all read that value. The feature vocabulary is `causal`, `full_attention`
(no bound on either side), and `band` (a lookahead or non-causal window); a candidate
that does not declare one is excluded for a request that needs it.

Known gap: the gfx942 and gfx1250 tiled kernels are still causal-only. `NO_MASK` is
the request default, so on those arches it keeps being served by the existing
causal body (a window on it is a causal window, as before) instead of re-routing
every default request to the slow scalar kernel; any other band is rejected with a
reason, and a directly built non-default `UnifiedAttentionProblem` is rejected by
their tiled gates. This is the only place the logical mask depends on the arch; the
stacked follow-up (#13211) implements the band on the gfx942 tiled and dense kernels
and removes it. A caller that maps hipDNN `(left, right)` bounds onto this
request is responsible for passing the right bound through (the ingestor pack
declines any bound it cannot serve).

The standalone gfx942 dense and gfx1250 WMMA candidates still
reject a moving bottom-right diagonal.
That rejection does not disable gfx942 dense sliding-window attention: top-left
and equal-length bottom-right requests retain the windowed path on both grids.

### Optional ALiBi

`use_alibi=True` adds the ALiBi term `slope(h) * (k - q)` to the scaled scores before
the mask (hipDNN semantics). The kernel reads a caller FP32 `[Hq]` tensor passed as
`alibi_slopes=` to `run_attention_dense_torch`, or, when none is passed (a null
`alibi_slopes_ptr`), computes hipDNN's slopes from the query head count; one binary
serves both.
`q` and `k` are top-left positions; with `emit_lse=True` the LSE includes the term.
hipDNN defines ALiBi on the top-left diagonal only, so bottom-right causal with ALiBi
refuses `emit_lse` (its LSE would depend on that choice; O does not). With the flag off the emitted kernel is
unchanged. Sinks, paged and packed (varlen) inputs are refused, and so is the persistent body. The dispatcher
exposes it as `AttentionRequest(use_alibi=True[, use_alibi_external_slopes=True])`; the
second flag says the caller passes slopes as `tensors["alibi_slopes"]` to `bind_torch`
and selects the same kernel.
The ALiBi bodies read the launch-time Q/K/V/O strides under the same rule as the
plain ones, so strided layouts need no ALiBi-specific handling.

## Tuning — lds_k_group_pad

`Gfx950AttentionDenseSpec.lds_k_group_pad` pads each K row-group in LDS to break
bank conflicts on the `do_qk` K reads. The pad must be a multiple of 8:
`smem_load_vN` stamps align 16 unconditionally, so an 8-byte-aligned pitch
preserves `ds_read_b128` alignment. `__post_init__` enforces the invariant.

**Sweep axes.** `pad ∈ {0, 8, 16, 24, 32}` × `block_n ∈ {64, 128}` × three
GQA ratios (Hq=128/Hkv=8, Hq=64/Hkv=8, Hq=32/Hkv=32) × four modes (causal,
swa W=512/1024/2048/4096, varlen, persistent) × three sequence lengths
(S=2048/4096/8192) — 840 total configs, all correctness-passed.

**Bank-conflict model.** A whole-wave view of the K reads treats all 64 lanes
simultaneously. At D=64 with a 2-row-group boundary, the 32-way conflict at
pad=0 drops to a 4-lane-per-bank floor at pad=8. Pad values 8, 16, and 24 all
reach this floor: the 16-lane phase that could distinguish them (pad=8 yields 16
distinct start banks, pad=16 repeats each twice) is too weak to produce a
reliable separation in a single forward pass. This model predicts that 8, 16, and
24 are statistically indistinguishable on most shapes, which the sweep confirms.

**Decision.** Default stays at 8. No shape-conditioned override is added.

pad=24 is the plurality winner (77 shapes vs 65 for pad=8) but gain magnitudes
are 0.001–3.22%, with the majority under 1%. Without an ABBA repeat sweep,
differences at this scale are within run-to-run noise; the original pad=8
selection used ABBA specifically because sub-1% differences are unreliable in a
single forward pass. The 77-shape plurality is not a strong enough signal to
change the default.

pad=16 has the largest single-shape win in the sweep but is directly
contradicted by a large regression on a superficially similar shape at
bn=128 sliding-window. That cliff makes pad=16 unsafe as either a global
default or a shape-conditioned override until the regression is understood.
**The pad=16 regression at S=4096 W=4096 bn=128 Hq=32/Hkv=32 is recorded as a
constraint for future work on this knob.**

pad=0 and pad=32 are consistently worst across all shapes, confirming the
original sweep result.

## TODO / follow-ups

1. **Two-tile pipeline remains register-blocked.** A true Q-reload reduced the
   target kernel from 248 to 231 VGPR, but repeated global-load/address work
   dropped performance to ~398 TFLOPS. `NBUF=3` reached 256 VGPR, 85 spills,
   344 B scratch, and ~288 TFLOPS. Neither experiment ships.
2. **Improve varlen performance** — the packed `varlen` path (default builder,
   `cu_seqlens_q/kv`) currently trails the dense/persistent path and flyDSL on
   ragged batches. Follow-ups: extend the hkv-major L2-locality decode and the
   persistent grid-stride mode to varlen (today persistent is uniform-batch only),
   and improve per-sequence load balance across workgroups so short and long
   sequences in a batch don't serialize.
3. **Launch-time strides: the open items.** Serve the strides in the bodies that
   still ignore them: additive bias, fp8 K/V-cache, ragged, varlen and paged, and
   `gqa_pair` orders;
   port the scalar LDS-DMA destination to the non-wide persistent bodies; find what
   the stride addressing costs in the persistent bodies (the D64 64/8-head shapes
   fail the speed bar in the re-time after the per-row lazy-rescale change); re-time
   the gfx950 bodies at more than one compiler (the re-time ran at one); and re-run
   the gfx950 strided-layout catalog sweep on them. Details in
   [the case study](dense_attention_launch_time_strides_case_study.md), section 7.

## Notes

- gfx950-only (uses `ds_read_b64_tr_b16` and `v_exp_f32`).
- Compiles through the rocke LLVM-direct (`backend="python"`) path. The `exp2_fast`
  op is mirrored in the **C++ engine** and covered by a `backend="both"`
  byte-identity gate (`tests/test_attention_ir_cpp_parity.py::
  test_attention_ir_cpp_python_byte_identity`) — the Python and C++ lowerings
  are byte-for-byte identical across every dense variant.
