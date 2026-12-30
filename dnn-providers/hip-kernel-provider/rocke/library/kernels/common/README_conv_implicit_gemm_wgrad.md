# Implicit-GEMM Backward-Weight Convolution (Wgrad)

## Algorithm

The wgrad kernel computes the weight gradient of a 2-D (or 3-D) convolution:

```
dW[k, y, x, c] = sum_{n, ho, wo} dY[n, ho, wo, k] * X[n, hi, wi, c]
  where  hi = ho*sH - pH + y*dH,  wi = wo*sW - pW + x*dW
```

This is cast as an implicit-GEMM with the following dimension mapping:

| GEMM dim | Wgrad meaning                   | Size        |
|----------|---------------------------------|-------------|
| M        | Output channels (weight rows)   | K           |
| N        | Filter spatial × input channel  | Y×X×C       |
| K (red.) | Output spatial positions        | N×Ho×Wo     |

### Operands

| Role | Tensor | Layout | GEMM shape         |
|------|--------|--------|--------------------|
| A    | dY (output gradient)    | NHWK  | (K_wg, M)ᵀ = (N·Ho·Wo, K) |
| B    | X  (input activations)  | NHWC  | (K_wg, N_wg) = (N·Ho·Wo, Y·X·C) |
| D    | dW (weight gradient)    | KYXC  | (M, N_wg) = (K, Y·X·C) |

### Descriptor reuse

The B descriptor for X reuses `make_a_descriptor` from `_conv_implicit_gemm_common`. The convolution address map for X is identical to the forward pass A operand — `k_wg` plays the role of the forward `m` (output spatial position) and `n_wg` plays the role of the forward `k` (filter+channel index). This avoids duplicating the convolution affine-embed and boundary-pad transform chain.

### Epilogues

Four epilogue paths are supported, selected automatically based on `spec.epilogue` and `spec.split_k`:

| Path | Condition | Output |
|------|-----------|--------|
| Direct store | `epilogue="default"`, `split_k=1` | Per-lane scalar write to dW via the KYXC descriptor |
| CShuffleEpilogue | `epilogue="cshuffle"`, `split_k=1` | LDS-staged vectorised store |
| Split-K direct atomic | `epilogue="default"`, `split_k > 1`, `dtype_d="fp32"` | `global_atomic_add` per MFMA-lane directly from accumulators |
| Split-K cshuffle atomic | `epilogue="cshuffle"`, `split_k > 1` | LDS scatter + `global_atomic_add` / `global_atomic_add_pk_bf16` / `global_atomic_add_pk_f16` from LDS |
| Split-K WMMA atomic | wave32 with `memory.has_global_float_atomic_add` (gfx1250), `epilogue="default"`, `split_k > 1` | One atomic per WMMA accumulator element: scalar `global_atomic_add` (fp32), or a packed `<2 x dtype>` atomic with a zero partner (bf16/fp16) |

On MFMA targets, `epilogue="cshuffle"` is **required** for bf16/fp16 output when
`split_k > 1`. The direct-atomic path emits zero-filled packed atomics at the
scattered MFMA layout; the cshuffle path produces genuinely contiguous adjacent
pairs after the LDS shuffle, which is necessary for correct `<2 x dtype>` packed
atomics. On WMMA arches whose `ArchTarget` sets
`memory.has_global_float_atomic_add` (gfx1250) the `default` split-K epilogue
places each value in its half of the pair itself, and `cshuffle` pairs through
LDS from the WMMA fragment; the two-stage path decodes the WMMA fragment
through `op.dst_layout()`. Other wave32 arches keep `split_k=1` and have no
two-stage path.

---

## Changelog

### Register-prefetch K loop (`prefetch_global_regs`, MFMA)

The plain synchronous K loop waited for each tile's global reads before its
MFMAs and never had the next tile in flight. `prefetch_global_regs=True` keeps tile
k+1's reads in VGPRs under tile k's MFMAs and writes them to LDS at the top of
the next iteration, behind LDS-only barriers. Mirrored in the C++ engine;
rejected with `async_dma`, `unroll_k`, `prefetch_addr`, stream-K and on WMMA,
and when a tile needs more than 32 global loads per thread per operand (the
carried-value limit both engines share).

### Async K loop on WMMA (gfx1250)

The WMMA K loop was single-buffered with no overlap: load, barrier, WMMA,
barrier. `async_dma` now covers it on gfx1250, mirrored in the C++ engine.
`pipeline` stays `mem`, and `unroll_k` / `prefetch_addr` stay rejected on WMMA.

- `async_dma` on gfx1250 is a ping-pong over `global_load_async_to_lds`, because
  gfx1250 has no gfx9 `buffer_load_lds`.
  - It reuses the synchronous K-outer loaders for the slot partition, and keeps
    the bank-friendly row pad of 8, since the copy writes a per-lane LDS
    address.
  - Each phase waits `s_wait_asynccnt 0` and takes one LDS barrier, then issues
    the next tile while the current tile's WMMAs run.
  - The copy has no buffer-resource range check. The loader therefore ANDs that
    check (byte offset below the tensor size, compared unsigned as the
    resource does, so an offset at or past 2 GiB is out of range) into the
    descriptor's `valid`, and zero-fills failing chunks with an LDS store of
    the tile's element type (fp16 or bf16).
  - It needs a 4-, 8- or 16-byte chunk on both operands, so an odd channel run
    is rejected.

### cshuffle epilogue on WMMA (gfx1250)

The WMMA C fragment gives each lane one dW column of 8 rows. The default
epilogue therefore writes a 16-bit split-K partial as one zero-partner packed
atomic per element, so every dword takes two atomics. `epilogue="cshuffle"` now
admits WMMA. It stages the tile through LDS with `CShuffleEpilogue.from_grid_op`,
the WMMA path the forward and dgrad epilogues already use, and then issues
genuine `<2 x dtype>` pairs from contiguous runs: half the atomics, still
coalesced across lanes.

Swapping the WMMA operands instead was tried and dropped. That swap gives each
lane a contiguous run, but it spreads the 32 lanes of one instruction over 32
dW rows, and the extra memory transactions outweigh the halved atomic count.

### Split-K on gfx1250 (WMMA)

- 16-bit and fp32 split-K are enabled on gfx1250 through the WMMA atomic
  epilogue (`_emit_wgrad_split_k_epilogue_wmma`, mirrored in the C++ engine).
  Both engines admit WMMA split-K only where the arch catalog sets
  `memory.has_global_float_atomic_add`, and only inside the WMMA wgrad subset
  (`default` or `cshuffle` epilogue, 16x16x16 or 16x16x32 atom).
- Degree (`WgradSplitPolicy` in `kernels/common/conv_split_k.py`): the smaller of a
  CTA-fill term and a slice-depth term, under a per-dtype cap. Each packed
  16-bit atomic rounds the running sum in dW, so with same-sign partials the
  error grows with the degree, up to about `degree * 2**-8` for bf16 (7
  fraction bits, unit roundoff `2**-8`). bf16 is capped at 12, the largest
  degree that keeps that bound under the suite's 5e-2 tolerance
  (`atomic_rounding_degree_cap`); higher degrees miss it on all-positive
  inputs. fp32 takes the general cap of 128.
- fp16 has its own policy (see `_WGRAD_SPLIT_POLICY_BY_DTYPE` in
  `kernels/common/conv_split_k.py`): fill to 1024 CTAs (2048 grouped) with K
  slices down to 64 (ungrouped) or 512 (grouped), up to degree 97. Earlier
  fp16 was not split automatically
  (cap 1), because the packed fp16 atomic was lowered as a fenced atomic
  (`global_wb` / `global_inv` around every add). It is now an agent-scope
  monotonic `atomicrmw`, like bf16's, and the policy was refitted on a degree
  sweep of the cached split-K binaries. The cap of 97 is the accuracy bound
  for fp16's 10 fraction bits (unit roundoff `2**-11`), as bf16's 12 is for
  its 7: no fp16 degree failed the 5e-2 verification on the sweep, but at 128
  all-positive inputs can miss it (one 1.0 partial followed by 127 partials of
  `2**-11` rounds back to 1.0, a 5.8% error). The cap binds only the packed
  atomic; the f32 workspace (two-stage) degree is resolved as fp32 dW.
- Reachability: gfx950 registers a wgrad dispatcher instance list
  (`gfx950_wgrad.json`); gfx942 and gfx1250 wgrad have none, so here it is
  served from the AOT cache. The cache grid (`kernels/conv/aot_jobs.py`) builds
  one split-K binary per geometry, and the degree is resolved at launch by
  `select_split_k_wgrad` with the dW dtype (`benchmark_implicit_gemm_conv.py
  --run-from-cache --split-k -1`). A 16-bit dW whose row length (`Z*Y*X*cpg`) is
  odd cannot use the packed atomic; it reaches split-K through the two-stage
  kernels (below).
- Two-stage (f32 workspace) split-K on gfx1250: the Stage 1 scratch epilogue
  decodes the WMMA result fragment through `op.dst_layout()`, as the WMMA atomic
  epilogue does, mirrored in the C++ engine. The workspace reduction
  accumulates in fp32, so the split policy resolves its degree with the fp32
  cap (`conv_split_k`). The AOT grid builds the two-stage kernels
  (`ws_replicas` = 8) next to the packed-atomic ones, and from the cache on
  wave32 bf16 runs them by default too (`--two-stage auto`), since the bf16
  packed atomic is capped at degree 12 for accuracy.
- Results are not bit-reproducible across runs once `split_k > 1` (atomic
  ordering), and the caller must zero `dW` before launch.
- Runbook mapping (`platform/dsl_docs/optimization/optimization_runbook.md`)
  for the WMMA split-K epilogue:
  - §6.2 and §9.2 (global stores, direct epilogue): it writes straight from the
    WMMA accumulators, with no LDS. Each `buffer_store_b16` of the `split_k=1`
    epilogue becomes one atomic: `global_atomic_add_f32`, or
    `global_atomic_pk_add_bf16`/`_f16` with a zero partner. Within one atomic
    instruction, 16 lanes cover 16 adjacent columns of each of 2 rows, so a
    16-bit atomic touches 16 distinct dwords, each from 2 lanes. Combining
    the two lanes of a pair into one packed atomic would halve the 16-bit
    atomic count.
  - §6.5 (registers): the split-K epilogue's register cost is not pinned by
    a test. When changing it, read the VGPR, spill and scratch counts from the
    compiler's resource usage for the target geometry (`probe_occupancy.py`).
  - §7.3 (split-K accumulator strategy): each K-slice accumulates in f32
    registers and reduces into dW with atomics; there is no workspace.
  - §9.4 (output validation): the GPU tests check every group's channel rows,
    grouped and ungrouped, at the bf16 degree cap with all-positive inputs.
  - §13.1 and §13.2 (checklists): "Is split-K needed?" is the policy's
    CTA-fill term against the reduction length (`wg_K`) and the dW tile grid
    (`wg_M`, `wg_N`). Group tiling folds the group into `block_id_z`
    alongside the K-slice. Output store mapping is the WMMA result layout above.
  - §14.1 and §16.1: the 16-bit degree against the atomic's rounding, a
    validator rule scoped to the wrong epilogue, and sweeping every 16-bit
    degree against the best `split_k=1` kernel before setting a cap (fp16
    here).

### Initial implementation

- Introduced `WgradConvSpec`, `build_implicit_gemm_conv_wgrad`, and the three
  tensor descriptors (`make_dy_descriptor`, `make_x_wgrad_descriptor`,
  `make_dw_descriptor`).
- Supports 2-D and 3-D convolutions, `mem` / `compv4` / `async_dma` pipelines,
  `default` and `cshuffle` epilogues, and chiplet-aware workgroup swizzle.
- CDNA targets (gfx940+): fp16, bf16, fp32 dtypes.
- RDNA targets (gfx1151): WMMA path with `mem` pipeline and `default` epilogue.

### Split-K support

Split-K was added to address the reduction-heavy nature of the wgrad problem.
`K_wg = N·Ho·Wo` can be orders of magnitude larger than the `M×N` tile area
(e.g. K_wg = 25,088 vs M×N = 64×576 for a typical training shape), resulting in
a grid that is too small to fully saturate the device.

**Mechanism:**

- `split_k` partitions K_wg into equal slices along the Z grid dimension.
- Each CTA accumulates its partial f32 result and atomic-adds it directly into
  `dW` — no separate reduction kernel is needed.
- K_wg is zero-padded to the next multiple of `tile_k × split_k`; out-of-range
  buffer loads return zero silently via the buffer descriptor OOB-clamp.

**Supported output dtypes:**

| dtype | Atomic instruction               | Requirement        |
|-------|----------------------------------|--------------------|
| fp32  | `global_atomic_add` (f32 fadd)   | gfx940+            |
| bf16  | `global_atomic_add_pk_bf16`      | gfx940+, even C    |
| fp16  | `global_atomic_add_pk_f16`       | gfx940+, even C    |

**Caller contract (`split_k > 1`):**

1. Zero-initialise the `dW` buffer before launch.
2. Launch with grid `(ceil(wg_N/tile_n), ceil(wg_M/tile_m), split_k)`.

The kernel ABI is identical across `split_k=1` and `split_k>1` — no extra
parameters are required.

**Auto mode (`split_k=-1`):** The degree, and whether the split reduces
through the packed atomic or the two-stage f32 workspace, is chosen by
`kernels.common.conv_split_k.resolve_conv_split_k` -- the one resolver the
dispatcher, the builders and the benchmark share. On arches with a fitted
split-K cost model (`kernels.conv.split_k_planner`) it picks the cheapest
(degree, reduction) under that model; elsewhere it uses the CK formula
(`select_split_k_wgrad`, in the same module: `floor((waves_per_cu × num_cus) / base_grid)`,
clamped to `[1, wg_K]`). On an arch with a `WgradSplitPolicy` (gfx1250), that
fallback uses the policy instead; see "Split-K on gfx1250 (WMMA)" below. The
resolver's `override` argument forces it (the benchmark sets it from
`ROCKE_CONV_SPLIT_K`); the resolver itself reads no environment. On the CK-formula
fallback a bf16/fp16 degree above the arch's packed-atomic cap
(`wgrad_atomic_16bit_max_split_k`: `ATOMIC_16BIT_MAX_SPLIT_K`, 128, except 64 on
gfx950 wgrad, a precautionary margin) is not run on the packed atomic:
`reduction="auto"` moves it to the f32 workspace when one fits (else holds it
to the cap on the atomic when the atomic is available), and
`reduction="atomic"` holds it to the cap.

gfx942 has no fitted planner model, but its wgrad does not take the CK formula
either: `conv_split_k` resolves it through a provisional wgrad-only cost model
(`_WGRAD_COST_MODELS["gfx942"]`, the gfx950 fit rescaled to gfx942's per-CU
MFMA rate and CU / XCD counts) until a gfx942 wgrad corpus is fitted. Its
16-bit atomic degree is held to `ATOMIC_16BIT_MAX_SPLIT_K` by the atomic
reduction's `max_split_k`, as on a fitted arch.

### Split-K cshuffle atomic epilogue

Added `CShuffleEpilogue.atomic_store` and `_emit_wgrad_split_k_cshuffle_epilogue`
to support split-K for bf16/fp16 output dtypes without the zero-fill artefact of
the direct-atomic path.

**Motivation:** The existing split-K epilogue (`_emit_wgrad_split_k_epilogue`)
emits one `global_atomic_add_pk_f16/bf16` per MFMA accumulator slot. Because
each slot's column index may be odd or even, the code resolves the column parity
at runtime and fills the unused half of the `<2 x dtype>` pair with zero. This
avoids touching a neighbour's data but produces two overlapping atomics for each
adjacent pair of lanes — one with `(val, 0)` and one with `(0, val)` — which
serialise on the same address and are wasteful.

The cshuffle path avoids this entirely:
1. MFMA accumulators are scattered to an LDS staging buffer in row-major order
   (identical to the non-atomic `CShuffleEpilogue.store` path).
2. After a barrier, each thread reads back an `sv`-wide chunk of consecutive
   N-position elements in one row.  Because the cshuffle guarantees row-major
   order, adjacent elements `(col, col+1)` are always in the same row and
   consecutive in N, forming a genuine `<2 x dtype>` pair — no zero-fill needed.
3. Paired `global_atomic_add_pk_bf16` / `global_atomic_add_pk_f16` are issued,
   one per pair.

**Constraints:**
- `epilogue="cshuffle"` is now **required** for bf16/fp16 split-K (enforced by
  `WgradConvSpec.validate()` and `is_valid_wgrad_spec`).
- `store_vec` (`sv`) must be even for bf16/fp16 (guaranteed by `from_grid` via
  the existing `cpg % 2 == 0` constraint).
- The caller must zero-initialise `dW` before launch (atomic-adds only).

The split degree is never compiled in: every `split_k > 1` builds the same
kernel (named `..._spk`), which takes the degree as the `ks_count` / `ks`
kernargs. The benchmark driver (`benchmark_implicit_gemm_conv.py --split-k 0`)
therefore compiles one split-K kernel per configuration and times it at every
degree, instead of compiling one kernel per degree.

### Pointwise explicit-GEMM fast path

For **pointwise convolutions** (`Y=X=1`, `sH=sW=1`, `pH=pW=0` — and for 3-D: `Z=1`, `sD=1`, `pD=0`) the wgrad kernel automatically bypasses the coordinate-transform descriptor DAG and replaces all three operand address computations with flat multiply-add arithmetic.

**Detection:** `ConvProblem.is_pointwise` returns `True`; no user-facing flag is needed.

**Address arithmetic (pointwise path):**

| Operand | Formula | Replaces |
|---------|---------|---------|
| dY (A) | `offset = k_wg_red * K + k_out` | `make_dy_descriptor` + `unmerge_magic` on K_wg |
| X  (B) | `offset = k_wg_red * C + n_wg`  | `make_x_wgrad_descriptor` + full conv DAG |
| dW (D) | `offset = k_out * C + n_wg`     | `make_dw_descriptor` + `unmerge_magic` + pads |

**Why this is faster:** For 1×1/s1/p0 the spatial affine map (embed), the filter-unmerge (unmerge_magic on y, x, c), and the boundary pads (pad on y, x) all collapse to identity. The implicit descriptor computes the same address but generates extra VALU instructions (multiplications, additions, comparisons) that the compiler cannot always eliminate. Flat arithmetic emits exactly one `mul` and one `add` per operand.

The split-K epilogue (`global_atomic_add` / `global_atomic_add_pk_*`) already used flat arithmetic (`c_m * wg_N + c_n`) and required no change.

---

## Changelog (continued)

### Free-axis vector loads for A and B

The K_wg reduction axis is not the innermost dimension of either input tensor:

- **A (dY, NHWK):** consecutive K_wg positions are separated by stride K
  (output channels); the stride-1 axis is `k_out` (= GEMM **M**, the free axis).
- **B (X, NHWC):** consecutive K_wg positions are separated by stride C (input
  channels); the stride-1 axis is the inner C of `N_wg` (the free axis).

A `buffer_load_vN` along K_wg would read N consecutive *channel* values at one
spatial position — wrong data — which is why the loads were historically scalar.
The fix rearranges the load tile so the vector runs along the **free** axis
(the last tensor dimension) instead of the reduction axis: the loader's new
`vector_axis="row"` mode (`helpers/loads.py`) issues one coalesced
`buffer_load_dwordx4` (V=8 fp16/bf16) along the stride-1 free axis, then
*transposes on store* — scattering the V elements into `[row+i, col]` of the
existing row-major `(M/N, K)` LDS tile. The MFMA consumer still reads that tile
K-contiguously, unchanged (no new LDS layout, no consumer-read change).

Enabled for the **sync CDNA-MFMA** path (`op.family == "mma"`): the width is
`vec_a | K` (A) and `vec_b | C` (B, so a vector never crosses a `(y,x)` filter
boundary), falling back to the scalar `vector_axis="col"` path (byte-identical)
when a width > 1 is not admissible. The WMMA path is a follow-on. This
vectorised load is what makes the *store* side the remaining cost, which the
K-outer tile below removes.

### K-outer LDS tile + transpose-read operand fetch (`lds_k_outer`)

The free-axis vector load above leaves a transpose *on store*: the loader reads
`load_vec` contiguous elements along the free axis, then scatters them into
`[row+i, col]` of the row-major `(M/N, K)` tile — one narrow `ds_write_b16` per
element plus its address math (`CoalescedTileLoader._store_tile` in `"row"`
mode). Those writes are bank-degenerate by construction: adjacent lanes step the
tile by `load_vec` **rows**, so the inter-lane dword delta is
`load_vec × (block_k + lds_k_pad) / 2`, an exact multiple of the 32-dword bank
period at every swept `tile_k` (16 / 32 / 64) and either pad (0 or 8).
`lds_k_pad` cannot fix this — that pad is derived for a row step of 1, i.e. for
the *read* path.

`lds_k_outer=True` stores the tile K-outer (`LDS[k][mn]`, row stride
`block_mn + _KOUTER_PAD` with `_KOUTER_PAD = 8`, or `0` under `async_dma`) and
recovers the MFMA operand layout with transpose reads instead:

| Side | M-outer | K-outer |
|------|---------|---------|
| Store | `load_vec` × `ds_write_b16` + address math per chunk | one wide `smem_store_vN` (`b128` for a 16-bit 8-wide vector); drops `load_vec − 1` address adds and `load_vec` `vec_extract`s per chunk |
| Read | one `smem_load_vN` per fragment | `n / 4` × `ds_read_b64_tr_b16` (wave64) or `n / 8` × `ds_load_tr16_b128` (wave32), for per-lane fragment length `n` |

Net read-side delta is **+1** instruction per fragment on the `n = 8` atoms
(`32x32x16`, `16x16x32`) and exactly **zero** on the `n = 4` atoms (`16x16x16`,
`32x32x8`). Global `buffer_load`s are unchanged: `choose_vec` tests `tile_rows`
in `"row"` mode and `tile_cols` in `"col"` mode, and the flip transposes the tile
too, so both calls test the same free-axis extent — only the LDS store
instruction changes.

**Wgrad flips both operands.** A (`dY`, NHWK) and B (`X`, NHWC) are both
contiguous along the GEMM free axis and strided along the reduction axis, so both
paid the scatter. (Dgrad flips B only — see its README.)

**Gating.** Two regimes, `_LDS_K_OUTER_ARCH_WAVE = {"gfx950": 64,
"gfx1250": 32}`, each arch pinned to its wave size so a mismatched spec is
rejected rather than emitting a lane formula the hardware does not implement.
gfx950 wave64 admits `warp_tile ∈ (16, 32)` and `ds_read_b64_tr_b16` (4 elements
per lane); gfx1250 wave32 admits only the `16x16x32` atom and
`ds_load_tr16_b128` (8 per lane, so its 16-element fragment is two reads). Plus
16-bit A/B.

**Not a knob.** The spec field still defaults `False` (existing goldens are
unmoved); the value is deduced by the keyword-only
`WgradConvSpec.default_lds_k_outer(*, arch, dtype_a, dtype_b, warp_tile_m,
warp_tile_n, wave_size=64)`, which the sweep driver calls.

### Async DMA on the K-outer tile

`async_dma=True` no longer depends on `unroll_k`. `SchedulePolicy.for_pipeline`
is selected as `"async_dma" if spec.async_dma else spec.pipeline`, so the async
leg pins its own schedule (interwave, `s_setprio 1`) and ignores `spec.pipeline`
rather than being gated by it; it double-buffers on its own
(`_double = spec.async_dma or spec.unroll_k`). This is why the sweep driver pins
the pipeline to `"mem"` on that leg instead of compiling one body under several
kernel names.

The old blocker — `raw_ptr_buffer_load_lds` writes a packed lane-contiguous tile
incompatible with a non-zero `lds_k_pad` — was resolved by *accepting* the packed
layout: the K-outer tile **is** that layout. Hence `async_dma` now **requires**
`lds_k_outer=True` on wgrad (`validate()` and `is_valid_wgrad_spec`), and forces
the K-outer row pad to 0. It remains incompatible with `pipeline="basic"`.

Both loops that Python-unroll the K iteration — `pipeline="basic"` and
`async_dma` — are bounded by `_MAX_UNROLLED_K_ITERS` (128). Over the cap the spec
is rejected; raise `split_k` or `tile_k` rather than the constant.

### Derived LDS row pad (`default_lds_k_pad`)

Left unset, the M-outer tile takes a flat `lds_k_pad` of 8 for every
`tile_k >= 16`. That is not a derived number: the row stride is `tile_k + pad`,
and the stride is what decides how many of the 32 banks an operand fetch
touches. `WgradConvSpec.default_lds_k_pad` derives it instead, from two
constraints — the `ds_read_b64` fragment must stay 8-byte aligned on every row
(`pad % 4 == 0`), and the stride in dwords should share as little as possible
with the 32-dword bank period (`tile_k + pad ≡ 4 mod 8`, giving 16 banks). The
flat 8 reaches only 8 on the whole `tile_k` ladder. Among the pads satisfying
both, the smallest wins: the pad is charged per row of *both* operand tiles, so
a larger one can cost an occupancy step.

It is selection policy, not a body change — the field still defaults to `None`,
so untouched specs keep their name and golden. Callers that build specs
(dispatch, the sweep driver, the AOT cache grid) ask it what to pass, the same
arrangement as `default_lds_k_outer`.

Gated on `arch` rather than on `wave_size` alone: gfx950 is wave64 CDNA too,
but has 64 banks and a 64-dword `ds_read_b64` period, so the congruence above
solves for the wrong modulus there. Relying on gfx950 deducing the K-outer
layout to keep it out is not enough — the AOT cache grid leaves `lds_k_outer`
at its `False` default for every arch, so gfx950 does reach the M-outer path.

### LDS budget is a max, not a sum

`is_valid_wgrad_spec` charged `ab_lds + c_lds`. The cshuffle C tile is built
with `no_alias=False` (wgrad never passes the flag), so `make_lds_view` gives it
`exclusive=False` and it *aliases* onto the A/B bytes rather than adding to
them. Charging the sum rejected specs that fit — it capped `tile_k` well below
what the emitted code object actually asks for, and `tile_k` is what amortises
the K-loop address decode over each LDS row. Now `max(ab_lds, c_lds)`, matching
what the forward and dgrad validators already did; wgrad was the outlier. The
one case that would genuinely be additive, `pipeline="wavelet"`, is rejected for
wgrad earlier in the same function.

### Stream-K (`streamk`, `streamk_reduction`, `streamk_ctas`)

Split-K cuts `K_wg` into `split_k` equal slices and gives every output tile the
same number of them. That is the right shape when the tiles outnumber the CUs,
but a wgrad is usually the opposite: `wg_M x wg_N` is filter-sized while
`K_wg = N*Ho*Wo` is huge, so the tile count can be a handful and the leftover
CUs idle no matter how the slices are cut.

Stream-K (CK Tile's `StreamKTilePartitioner`) balances *MAC iterations* instead.
Output tiles that divide the CTA pool evenly run data-parallel — one CTA, the
whole K loop, no reduction at all — and only the remainder is spread over
`streamk_ctas` stream-K CTAs, each owning a contiguous, balanced range of
iterations that may straddle tile boundaries. The partition is resolved
host-side (`rocke.helpers.streamk.StreamKIterPartition`, reached through
`ConvArgs.streamk_partition`) and passed in as the `sk_*` kernargs; the device
only maps `blockIdx.x` onto its iteration range. Like the split-K degree, the
CTA pool is a launch parameter rather than a build-time constant, so one AOT
binary serves any shape and any pool.

`streamk="dp_sk"` launches `dp_tiles + sk_ctas` CTAs. `streamk="persistent"`
launches only the pool: each CTA round-robins the data-parallel tiles
(`tile = cta + t*pool`, CK's static `StreamKDispatch`, no work queue) and then
runs its stream-K range. Both walk their work with one bounded `scf.for` whose
trip count is CTA-uniform, so the barriers inside the GEMM body stay uniform and
the body is emitted once.

`streamk_reduction` picks how the CTAs sharing a tile combine partial sums:

| | Determinism | dW zeroing | Workspace |
|---|---|---|---|
| `linear` | yes | not needed | flags + one f32 tile per SK CTA |
| `tree` | yes | not needed | same |
| `atomic` | no | required | none (fp32 dW only) |
| `workspace` | no | not needed | the two-stage f32 scratch + Stage 2 reduce |

`linear` and `tree` hand partials over explicitly: a non-owner stores its tile
to its own slot, issues a release fence and sets a per-wave flag; the consumer
spins on an acquire load of that flag and then adds. Both are deterministic
because the fold order is fixed by the partition, not by arrival. `linear` has
the owner walk its later contributors in turn; `tree` fans in pairwise over
`ceil(log2)` rounds. The flag protocol is three core IR ops (`memref.fence`,
`memref.global_flag_store`, `memref.global_flag_wait_eq`) rather than raw cache
hints, so the AMDGPU memory model supplies the L2 writeback/invalidate that
makes a partial visible across XCDs.

Size the buffer with `wgrad_streamk_workspace_nbytes`; split it with
`wgrad_streamk_workspace_layout` (`sk_flags` at the base, `sk_partials` at
`base + flags_bytes`). **Only the flag region has to be zeroed before each
launch** — partials are always written before they are read.

Constraints, all enforced by `validate()` / `is_valid_wgrad_spec` in both
engines: gfx942/gfx950 (MFMA wave64) only; `split_k=1` and no `two_stage`
(stream-K owns the K range); `epilogue="default"`; no `async_dma` / `unroll_k`
(they pipeline the K loop across work items, which stream-K re-enters per tile); no `chiplet_swizzle` or
`group_merge` (both remap tiles, which stream-K owns). Conv groups are folded
into GEMM-M instead of riding `block_id_z`: `m_tiles = ceil(wg_M/tile_m) *
groups`, decoded group-fastest. Defining the tile count per group makes the fold
exact for any `wg_M`, avoiding CK's `GemmM % MPerBlock` caveat.

`streamk_ctas` sizes the host partition only; `-1` resolves per reduction
(`wgrad_streamk_default_ctas`):

* `workspace` / `atomic` never wait on another CTA, so their pool is sized for
  throughput: four CTAs per CU (`_STREAMK_CTAS_PER_CU`). Each resident CTA
  streams its own K range, so this counts independent reduction streams per CU,
  and is counted in CTAs rather than waves: a wider CTA adds no streams. One
  CTA per CU leaves a single stream per CU with nothing to hide memory latency
  behind, which is what made a CU-sized pool lose to split-K on most shapes;
  past four the CTAs mostly contend for the same caches.
* `linear` / `tree` stay at one CTA per CU, because these fixups get slower
  with a larger pool: the tile owner folds every additional contributor. The
  pool does not have to be resident at once. A CTA waits only on CTAs with
  higher indices and publishes its own partial before it waits, so with
  workgroups dispatched in ascending order only the CTAs of the one tile that
  straddles the dispatch front (its owner for `linear`, about one per round
  for `tree`) can wait on a CTA that has not started yet.

Not selected by the grouped-convolution dispatcher: `ConvGroupedRequest` has
no stream-K field and the dispatcher only builds the grid-per-tile kernels, so
stream-K is reached by building a `WgradConvSpec` with `streamk` set. To
measure it, use the implicit-GEMM sweep
(`library/benchmarks/common/benchmark_implicit_gemm_conv.py`, also driven by
`benchmark_conv_compare.py`) with `--direction wgrad --streamk {dp_sk,persistent,all}`,
optionally narrowed with `--streamk-reductions` and pinned to a pool with
`--streamk-ctas` (default `-1`, the per-reduction pool above). The JIT sweep then
adds a stream-K leg, one kernel per geometry x pipeline x mode x reduction
(`atomic` only for fp32 dW); `--compile-all --streamk ...` adds stream-K kernels
to the AOT cache (`kernel_sweep.py`, opt-in) and `--run-from-cache --streamk ...`
runs the cached ones. The cache keeps a subset: the widest vector width of the
dtype without `tree`, plus a scalar `dp_sk` `tree`/`workspace` slice on wide
tiles for large-filter depthwise layers; other narrow-channel shapes fall to the
split-K kernels. Every
launch follows the zeroing contract above, and `workspace` launches are timed
together with their Stage 2 reduce.

### TF32 compute (`ConvDataSpec(mma_dtype="tf32")`)

TF32 is a compute mode, not a storage type. A TF32 wgrad is spelled
`ConvDataSpec(dtype_a="fp32", dtype_b="fp32", dtype_d="fp32",
mma_dtype="tf32")`: dY, X and dW stay fp32 in memory and in LDS, and only the
MMA changes. Spelling `"tf32"` (or `"xf32"`) as a storage dtype is rejected,
because the byte-sizing gates would size it as a 2-byte type.

Which atom runs is the catalog's answer to `(tf32, tf32, fp32)`:

| target | atoms (`warp_tile`) | per-lane fragment | issued as |
|---|---|---|---|
| gfx942 | 16x16x8, 32x32x4 | 2 fp32 | one native `v_mfma_*_xf32` |
| gfx950 | 16x16x32, 32x32x16 | 8 fp32 | three `v_mfma_*_bf16` (bf16x3) |

What changes in the kernel is small and is gated on `mma_dtype`, so every other
spec emits byte-identical IR and keeps its name:

- The atom, `has_shape` and the op lookup ask for the MMA dtype; everything that
  sizes memory (descriptors, pointer types, LDS bytes, load-vector ladders, the
  epilogues) keeps the storage dtype.
- The LDS element type is keyed on storage, so the tile stays fp32.
- Each fragment read from LDS is reinterpreted as `vec<tf32xN>` with a bitcast:
  no instruction and no rounding. It happens once per fragment, outside the
  `(mi, ni)` MMA loop. On gfx950 the bf16x3 split of a fragment is shared by
  every MMA that reuses it.
- The scheduling hints count physical work: on gfx950, an 8-float fragment is
  two `ds_read_b128` and a logical MMA is three MFMAs.
- On gfx950, a warp tile with 384 or more fp32 accumulators per lane is
  rejected for TF32. With the BF16x3 split temporaries live, such a tile sits at
  the 512-VGPR ceiling, where the compiler's VGPR-to-AGPR spill path was seen to
  miscompile a two-stage wgrad kernel (the same IR is correct at `-O1`). The
  native gfx942 atom is not affected.
- The kernel name gets a trailing `_tf32`. On gfx950, TF32 and BF16 share the
  `a32x32x16` shape tag, so without the flag they would collide in the compile
  cache.
- The C++ wgrad instance builds TF32 specs too, byte-identical to Python
  (TF32 configs in the `conv_implicit_gemm_wgrad` parity family).

**M-outer only.** A TF32 spec rejects `lds_k_outer`. That layout feeds its
operands through `ds_read_b64_tr_b16`, a 16-bit transpose read with no 32-bit
form, and its pad comes from a 16-bit bank analysis. It also rejects
`async_dma`, because wgrad's direct global->LDS load needs the K-outer tile. It
also rejects WMMA targets, which have no TF32 atom. The fragment is read as
loads of at most four fp32 (`_load_mma_operand`, shared with the forward
kernel): gfx950's 8-wide fragment is two `<4 x float>` halves joined before the
bitcast, gfx942's 2-wide one a single `<2 x float>`. No load claims more than
the 16-byte alignment the LDS pool has. The M-outer tile therefore needs
`tile_k + pad` to be a multiple of `min(fragment, 4)`: 4 on gfx950, 2 on gfx942.
The default pad of 8 satisfies it, and so does a pad of 4.
`default_lds_k_outer`, `default_lds_k_pad` and `default_vector_sizes` take the
**storage** dtype (`"fp32"`). They then return fp32's answers, which are the only ones TF32 can build.

**Epilogues are unchanged.** dW must be fp32. The split-K atomic is therefore
the scalar `global_atomic_add_f32`, with either epilogue. The two-stage scratch,
the stream-K partials and `conv_wgrad_workspace_reduce` are always f32, so
split-K, two-stage and stream-K (linear, tree, atomic) need no TF32-specific
change. Grouped and 3-D wgrad need none either.

**Numerics.** The bitcast does not round.
- **gfx942:** the hardware ignores the low 13 mantissa bits, which is truncation
  to TF32.
- **gfx950:** the bf16x3 emulation splits the full fp32 payload into a BF16 high
  part and a BF16 remainder (with RNE converts). It sums three of the four
  partial products and drops `lo*lo`. That keeps about 16 mantissa bits, which
  is more than TF32.
- **Across targets:** results are not bit-reproducible.

The GPU tests compare against an fp32 reference with TF32 disabled in torch:
- **gfx950:** bounded at `1e-4` of the peak `|dW|`. A single BF16 pass misses
  this bound by more than an order of magnitude.
- **gfx942:** compared against a reference built from inputs truncated with
  `& 0xFFFFE000`, at `1e-3`.

**Next step.** Two changes would help gfx950, where the bf16x3 split adds VALU
work per fragment and the fp32 M-outer store is bank-conflicted.
- Split each element once on the LDS store, into BF16 high and low K-outer
  planes, and read them back through the existing transpose read. This needs a
  split op shared by both engines.
- Give the M-outer fp32 tile its own pad policy.

### gfx942 K loop: register prefetch, packed transpose-on-store, carried addressing

gfx942 has no LDS transpose read, so `lds_k_outer` (and with it `async_dma`)
is unavailable and the M-outer tile is stored transposed, one `ds_write_b16`
per element. Four opt-in `WgradConvSpec` knobs rework that synchronous K
loop; all default off (byte-identical IR and kernel names), and each is a
`KernelIdentity` field left out of the hash at its default.
`prefetch_regs` is its own loop, separate from `prefetch_global_regs` (it peels
the last tile and has the two-buffer and two-ahead forms that `sep_addr=2`
carries its addressing across); the two flags are mutually exclusive.

| Knob | Label | What it does |
|------|-------|--------------|
| `prefetch_regs` = 1 / 2 / 3 | `pfr1` / `pfr2` / `pfr3` | The loop carries the next K tile's global reads in VGPRs across the back-edge: an iteration writes the carried tile to LDS, issues the reads of the following tile and runs its MFMAs while they are in flight. Barriers are LDS-only (`sync_lds_only`): `b.sync()` waits `vmcnt(0)` and would drain the prefetch. The last tile is peeled so no read is issued past the slice. `2` stacks two LDS tiles (carried buffer index) and drops the trailing barrier. `3` keeps one LDS tile but two K tiles in flight (reads issued two tiles ahead). |
| `lds_kpack` = 2 / 4 | `kp2` / `kp4` | `CoalescedTileLoader.row_kpack`: each thread loads `lds_kpack` adjacent K columns of its free-axis vector and transposes them in registers (`v_perm`), so the store issues `lds_kpack`-element writes (`ds_write_b32` / `b64`, often merged into `ds_write2_*`) instead of single elements. The lane decode is column-fastest, which spreads a wave's writes over the banks instead of stepping whole row runs (the row stride is a multiple of 16 banks). Applied per operand where the tile gives each thread a multiple of `lds_kpack` chunks. |
| `sep_addr` = 1 / 2 | `sepa1` / `sepa2` | 1: the X and dY addresses are computed as a k part (`n, do, ho, wo`, shared by a column's chunks) plus a row part (filter tap and channel, loop-invariant). 2: with `prefetch_regs` and `lds_kpack`, each thread owns `lds_kpack` fixed reduction columns, so the k part (decoded position, input base coordinates and both offsets) is carried across the loop and advanced by one K tile with a mixed-radix carry against the uniform decomposition of `tile_k` -- no magic division and no stride multiply left in the loop. An operand whose tile gives a thread too few chunks for the packed store (a 64-row dY tile on 256 threads is one 8-wide chunk) keeps the unpacked store, and the loop falls back to `sep_addr=1` addressing. |
| `xcd_remap` = N | `xcdN` | Remaps the whole `(n tile, m tile, z)` grid so each of the N XCDs works a contiguous run of the flat order (one K slice's tiles on one die, sharing its L2). A bijection for any grid size. N is the part's XCD count, so the AOT grid builds it only on request (`ROCKE_AOT_WGRAD_XCD=N`). |

`aot_jobs.CACHE_WGRAD_KLOOP_VARIANTS["gfx942"]` builds a
`prefetch_regs=1, lds_kpack=2, sep_addr=2` twin of every plain M-outer wgrad
kernel, and `CACHE_WGRAD_KLOOP_UNSPLIT_VARIANTS` a `prefetch_regs=3` one of
every unsplit kernel (a whole-reduction K loop is long enough for the second
tile in flight to pay for its registers; split-K slices are not). The two-stage (f32 workspace) kernels take the same loop; they are
offered by `--run-from-cache` only with `--two-stage always` unless C is odd.

### X-window reuse across the x taps (`xwin`)

The B (X) operand of filter tap `(z, y, x)` at reduction index `k` is the
input voxel `wo + x` of one output row: the three x taps of one `(z, y)` read
the same input row shifted by one voxel along the reduction axis. With
`WgradConvSpec.xwin = X` (the baked filter width) a B tile is one `(z, y)`
filter row x `Cb = tile_n / X` channels x the X taps, and the K loop stages
only the window of `tile_k + X - 1` voxels x `Cb` channels per K tile -- about
X times fewer X reads and LDS stores than the `tile_n x tile_k` tile.

* **Window layout.** `W[c][j]` (transposed, k-packed pairs written as
  `ds_write_b32`), row stride `S` = the smallest `>= tile_k + X - 1` with
  `S % 4 == 0` (8-byte aligned fragment reads) and `S / 2 = 2 (mod 4)` dwords (16
  consecutive channel rows land on 16 distinct even banks: conflict-free 16-lane
  `ds_read_b64`), plus 8 trash rows for the idle lanes of a partial load pass.
* **Odd taps.** The shift moves the 4-element MFMA fragment along K by `x`
  elements, i.e. to a 2-byte-aligned address for odd `x`. A misaligned
  `ds_read_b64` returns the right data in unaligned mode but is serialised (16x
  an aligned one with 8 waves); so per (channel, k-group) one aligned
  `ds_read_b64` (dwords `d0, d1`) plus one `ds_read_b32` (`d2`) feed every tap:
  even `x` takes `(d[x/2], d[x/2+1])`, odd `x` takes
  `(alignbyte(d[h+1], d[h], 2), alignbyte(d[h+2], d[h+1], 2))`.
* **Waves own (tap, channel sub-block) columns.** The two-stage epilogue maps an
  accumulator column back to `dW` column `r*X*C + x*C + cb*Cb + c`.
* **Addressing.** A K tile lies inside one output row (`Wo % tile_k == 0`), so
  its X and dY offsets are a uniform per-tile base (decoded on the scalar unit)
  plus per-lane constants; no per-chunk magic division in the loop.
* **Knobs.** `xwin_rows = R` puts R filter rows in a tile (tile_n = R*X*Cb;
  shares the dY tile over R x more columns, but the 3R-wave blocks wait longer
  at barriers); `prefetch_regs` 2 (two LDS buffers) and 3 (two tiles in flight)
  also apply. The AOT twins on gfx942 are the 2-wave `t64x192x32` and 4-wave
  `t128x192x32` tiles with `waves_per_eu` 2-3.
* **Serves** two-stage split-K, stride-1 / dilation-1 W, filter width X,
  groups 1, `cpg % Cb == 0`, `Wo % tile_k == 0`
  (`kernel_identity.identity_supports_problem`). AOT axis:
  `ROCKE_AOT_WGRAD_XWIN` and its scope variables (`aot_jobs.py`). The C++
  engine twins the one-filter-row subset (`xwin` with `xwin_groups`, `xwin_gn`,
  `xwin_pp`, `xwin_pps`, `xwin_rot`, `xwin_bq`, `xwin_aq`, `xwin_kord`);
  `xwin_rows`, `xwin_mrow` and `xwin_kband` are Python-only.
* **Python-only knobs.** The C++ wgrad validator refuses `lds_bswz`, `ws_fuse`,
  `ws_tree`, `epi_quad_xpose`, `ws_lc`, `ws_gred`, `xwin_rows`, `xwin_mrow` and
  `xwin_kband` (no C++ twin), so those kernels build through the Python engine
  only.

### xwin block ping-pong (`xwin_groups`, `xwin_pp`, `xwin_gn`)

The 2-wave 64-row xwin CTA (one GEMM dimension 64) is bound by the latency of
its per-step chain (loads -> LDS store -> barrier -> fragment reads -> MFMAs ->
barrier), which free-running waves at 2 waves/SIMD do not hide.
`xwin_pp` turns 8 waves into a block ping-pong so 2 waves/SIMD alternate
memory and MFMA phases:

* **Groups.** `xwin_groups = G` packs G independent xwin sub-tiles (G slices of
  one (M, N) tile, or with `xwin_gn` G consecutive tiles of the flat
  N-fastest order -- mostly neighbouring filter rows of one K slice, which read
  the same dY tile together) into one workgroup, each with its own LDS tiles;
  the launch's z extent is `ks_count / G` (the host requires `G | split_k`).
  `G = 1` with 8 waves is one tile whose two halves both store their share of
  the next tile. `xwin_gn = 2` additionally shares the dY tile of one K slice
  in LDS: two slots (G consecutive tiles span at most two slices), each loaded
  and stored by its leader group; the other groups' dY reads go to the OOB
  sentinel (no traffic) and their stores to a trash slot.
* **Phases** (`xwin_pp = 8`): per K tile `[mem A]` every fragment read of the
  tile (then the next-next tile's read offsets while they fly), `[compute A]`
  the first half of the k atoms' MFMAs with the next tile's v_perm packs and
  global reads interleaved one slice per MFMA (sched_barrier-fenced; each read
  issued right after the packs that free its registers, so no back-edge copies),
  `[mem B]` the next tile's LDS stores, `[compute B]` the other half with the
  scalar decode of the tile three ahead. Each phase ends in `lgkmcnt(0)` +
  `s_barrier`; the upper half of the groups (or waves 4-7) runs one barrier
  behind, so the two waves of a SIMD alternate. `s_setprio 1` on the memory
  phases (they are the longer ones).
* **LDS rows** are permuted `r ^ ((r >> 2) & 4)` (rows 16-31 of every 32 XOR 4):
  a fragment read's 16 rows stay one 16-row group, while the transposed stores
  of rows 8 apart spread over all banks (2-way instead of 4-way).
* `xwin_pp = 8` is the only value: the placement id of the schedule described
  above (loads in [mem B], 3 tiles in flight, offsets in [compute B], no hand
  interleave).

`xwin_mrow = n` (K tile = n whole output rows of `Wo = tile_k / n`, one window
per row) admits the Wo 16 / 8 shapes at `tile_k` 32; those shapes also run on
`tile_k` 16 xwin and the plain kernels, so it is not in the AOT env.

AOT axes (all opt-in): `ROCKE_AOT_WGRAD_XWIN_PP=8` (ping-pong copies of the
64-row w1x2, 128-row 4-wave and 256-row w4x2 a16 twins, + `xwin_gn` twins),
`ROCKE_AOT_WGRAD_XWIN_WSR=1,2` (+`_MIN_M`: `ws_replicas` copies),
`ROCKE_AOT_WGRAD_XWIN_TK2=16` (+`_MIN_M`, `_WSR`: `tile_k` 16 twins for Wo = 16),
`ROCKE_AOT_WGRAD_XWIN_MROW` (+`_MIN_M`, `_WSR`).

### Plain-loop block ping-pong (`plain_pp`, tag `wpl<n>`)

The same 8-wave block ping-pong for the plain (non-xwin) register-prefetch loop
(`prefetch_regs = 1`) of an 8-wave tile with an even k-atom count (t256x256x32
w4x2 / w2x4 a16 on small-grid wgrad problems): waves 4-7 run one barrier
behind waves 0-3, per K tile `[mem A]` every fragment read of tile t,
`[compute A]` the first half of the k atoms, `[mem B]` tile t+1's LDS stores and
tile t+2's global reads, `[compute B]` the other half.

* `1`: the VALU (kpack v_perm packing, read address/bounds math) sits in the
  memory phases (the compiler hoists it above the barriers, serialized after the
  MFMAs).
* `2`: the packing of tile t+1 interleaved into compute A (one VALU per MFMA,
  `sched_group_barrier`), tile t+3's byte offsets (sep_addr incremental state +
  bounds) into compute B (three per MFMA, carried as loop VGPRs); mem B is LDS
  writes + buffer_loads from carried offsets only. `3`: the packing in the
  second half of compute A (0 spills). `4`: `3` without the `s_setprio`
  phase priorities. 2-4 target the small-grid shapes; the alternatives (reads in
  compute A, offsets in mem A) were not kept.

AOT: `ROCKE_AOT_WGRAD_PPP=2,3,4` with `ROCKE_AOT_WGRAD_PPP_MIN_MN=65536` (copies
of the 8-wave `mem` pfr1 variants with tile_m*tile_n >= 65536),
`ROCKE_AOT_WGRAD_PPP_WSS=1` (+ `ws_store` twins of the two-stage ones).

### Plain-store scratch (`ws_store`, tag `wss1`)

Two-stage split-K with one slab per slice (`ws_replicas >= split_k`): Stage 1
writes its partial with plain stores, so the scratch needs no clear and takes no
atomics; Stage 2 sums the slabs. Intended for problems where clearing the scratch
dominates (large dW at a small split-K degree).
AOT: `ROCKE_AOT_WGRAD_WSS=<r>` (+ `ROCKE_AOT_WGRAD_WSS_TILE_K=<k>`) on the
`ws_replicas` 1 xwin twins, `ROCKE_AOT_WGRAD_PPP_WSS` on the plain_pp copies.

### Two-stage scratch slabs

Stage 1 accumulates slice `z` into slab `z % ws_replicas`; a launch at
`split_k < ws_replicas` touches only `split_k` slabs, so the cached-kernel
launcher (`benchmark_implicit_gemm_conv._ws_slabs_used`) sizes, zeroes and folds
`min(ws_replicas, split_k)` of them (ungrouped launches; dW bit-identical). For
small grids with large dW the clear + fold of 8 slabs is a large part of the
work; `ws_replicas` 1/2 twins cut it further.
`ROCKE_WGRAD_WS_ALL_SLABS=1` restores the full clear.

## Next steps

### K0-M-K1 LDS layout

Superseded for the bank-conflict case by `lds_k_outer` above, which reaches the
same goal (conflict-free LDS traffic, wide stores) with a 2-D `LDS[k][mn]` tile
and a transpose read rather than a new 3-D layout. A true `K0-M-K1` layout —
`(K0, M, K1)` with `K = K0 × K1`, after the CK naming convention — would still be
needed to make each atom's K slice contiguous for consumers that cannot use a
transpose-read intrinsic (no `ds_read_b64_tr_b16` / `ds_load_tr16_b128` on the
target, or non-16-bit operands, both of which `lds_k_outer` rejects today).
Adding it requires:

1. A new `LdsLayout` variant that encodes the `(K0, M, K1)` stride formula.
2. Updated `CoalescedTileLoader` / `AsyncTileLoader` store-index calculations
   to write into the transposed shape.
3. Updated SMEM-load index expressions in `_emit_smem_load` /
   `_emit_frag_smem_load` to read from the transposed shape.
