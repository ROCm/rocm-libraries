# Conv Backward Data (dgrad) — Implicit-GEMM Instance

Computes the input gradient of a 2-D convolution. 3-D dgrad is not supported
for any dtype: `validate()` and `is_valid_dgrad_spec` reject a 3-D problem.

```
dX[n, hi, wi, c] = sum_{y, x, k} dY[n, ho, wo, k] * W[k, y, x, c]
```

## GEMM Orientation

| Dim | Expression | Operand |
|-----|-----------|---------|
| M | `N * Hi * Wi` | rows of dX |
| N_dg | `C` | cols of dX |
| K_dg | `Y * X * K` | reduction |

- **A** = `dY` (NHWK) — output gradient
- **B** = `W` (KYXC) — weight tensor
- **D** = `dX` (NHWC) — input gradient (output of this kernel)

## Tilde Decomposition

For stride > 1 the backward convolution decomposes into
`y_tilde × x_tilde` independent sub-GEMMs, where:

```
y_tilde = sH / gcd(sH, dH)
x_tilde = sW / gcd(sW, dW)
```

For stride=1, dilation=1: `y_tilde = x_tilde = 1` → single sub-GEMM.

### Why tilde decomposition?

When stride > 1 not all `(hi, y)` pairs produce a valid output row `ho`:

```
ho = (hi + pH - y * dH) / sH   (must be an integer and in [0, Ho))
```

The tilde decomposition partitions the filter positions `y` into `y_tilde`
groups such that within each group the integrality constraint is always
satisfied. Each group becomes one independent sub-GEMM.

## Pipeline Variants

| Pipeline | Description |
|----------|-------------|
| `mem` | Single-buffer LDS, synchronous loads, no scheduler hints. Default. |
| `wavelet` | Load/math wave specialization for **gfx1250/WMMA only**. Extra `num_load_waves` waves handle all DRAM→LDS transfers while the `warp_m × warp_n` math waves run WMMA exclusively. Requires gfx1250's separate VMEM and WMMA issue slots to achieve true hardware concurrency. Incompatible with `async_dma=True`, `split_k > 1` and `lds_k_outer=True`. Single-buffer LDS shared by both roles; synchronization via a `barrier_0 / barrier_A / barrier_B` protocol. |

On MFMA targets `compv3` / `compv4` are schedule policies only (hint
placement, `s_setprio`): the K loop stays single-buffered and is charged one A
and one B tile (`_dgrad_lds_charge`, `dgrad_lds_bytes`).

### Validation rules worth knowing

`is_valid_dgrad_spec` (and the C++ validator, with the same reason text)
rejects rather than ignores:

- `async_dma`, `unroll_k` and `chiplet_swizzle`: the builder implements none
  of them (no direct global-to-LDS path, no unrolled K loop, no swizzled tile
  order), so they would only rename the kernel.
- An accumulator tile above `_MAX_ACC_REGS_PER_LANE` fp32 registers per lane:
  it fills the whole wave64 register file. This is a correctness guard, not a
  no-spill guarantee.
- A K-outer `B` tile whose atom fragment length is not a multiple of what one
  transpose read returns per lane (a builder `raise` before; now filtered
  before a sweep builds it).
- The stride-1 knobs off their path: `tap_outer_k` and `dy_halo` outside the
  rules of their sections below.

A non-default `lds_k_pad` is tagged `kp<pad>` in the kernel name: it changes
the `A` tile layout, so it must not share the default build's name.

## Kernel Architecture

All convolutions — stride=1 and strided — use a **single unified tiled kernel**:

- The host packs per-sub-GEMM constants into `sub_gemm_buf` (a flat `i32` array).
- Each CTA binary-searches the buffer to find its sub-GEMM and loads record fields.
- The K-loop uses runtime descriptor closures that compute `dY` and `W` offsets
  from the record's coefficients.
- At stride 1 the record is rebuilt from the kernargs instead (see
  [Stride-1 record from kernargs](#stride-1-record-from-kernargs)): no search
  and no record loads; the buffer stays in the ABI, unread.
- **Epilogue dispatch** based on `needs_atomic`:
  - `False` (1 sub-GEMM, split_k=1): direct `buffer_store` into `dX`.
  - `True` (stride > 1 or split_k > 1): `global_atomic_fadd` into `dX`
    (caller must zero-initialise `dX` before launch).

### Sub-GEMM record layout (22 × i32)

| Field | Index | Description |
|-------|-------|-------------|
| `block_start` | 0 | first flat tile index for this sub-GEMM |
| `num_m_tiles` | 1 | M-tile count |
| `num_n_tiles` | 2 | N-tile count |
| `gemm_m` | 3 | `N * HTildeSlice * WTildeSlice` |
| `gemm_k` | 4 | `YDotSlice * XDotSlice * K` |
| `h_tilde_slice` | 5 | HTildeSlice |
| `w_tilde_slice` | 6 | WTildeSlice |
| `h_tilde_slice_begin` | 7 | HTildeSliceBegin |
| `w_tilde_slice_begin` | 8 | WTildeSliceBegin |
| `y_dot_slice` | 9 | YDotSlice |
| `x_dot_slice` | 10 | XDotSlice |
| `a_embed_h_coeff` | 11 | `ho = htl + h_begin + ydot * coeff_h` |
| `a_embed_w_coeff` | 12 | `wo = wtl + w_begin + xdot * coeff_w` |
| `b_y_stride` | 13 | `y = ydot * b_y_stride + b_y_offset` |
| `b_y_offset` | 14 | |
| `b_x_stride` | 15 | `x = xdot * b_x_stride + b_x_offset` |
| `b_x_offset` | 16 | |
| `d_h_stride` | 17 | `hi = htl * d_h_stride + d_h_offset` |
| `d_h_offset` | 18 | |
| `d_w_stride` | 19 | `wi = wtl * d_w_stride + d_w_offset` |
| `d_w_offset` | 20 | |
| `gemm_k_padded` | 21 | padded K for split-K |

## Kernel ABI

```
(dY, W, dX, dY_bytes, W_bytes, dX_bytes, sub_gemm_buf, num_sub_gemms)
```

All kernels — stride=1 and strided — share this 8-param ABI. The binary
search runs `ceil(log2(num_sub_gemms))` steps, so for stride=1 (exactly one
record) it is skipped and returns index 0. `max_sub_gemms` (default 1024,
strides up to 32x32) only bounds the record count a kernel accepts; the
search does not grow with it.

## Grid Layout

```
grid = (flat_tiles, 1, split_k)
```

where `flat_tiles = sub_gemms[-1].block_end` (sum of all sub-GEMMs' tile counts).

## Split-K

When `split_k > 1` the K reduction is partitioned across `split_k` Z-grid CTAs.
The caller must zero-initialise `dX`. Supported dtypes:

- `fp32` — scalar `global_atomic_add` (f32 fadd)
- `bf16` — packed `global_atomic_fadd_v2bf16` (`<2 x bfloat>`)
- `fp16` — packed `global_atomic_fadd_v2f16` (`<2 x half>`)

A TF32 kernel has an fp32 `dX` (TF32 is an fp32-convolution mode), so it uses
the scalar f32 atomics.

## Vector Loads

Both A and B tiles are loaded via `CoalescedTileLoader` with dtype-aware vector
widths. The widths are derived from `DgradConvSpec.default_vector_sizes(C, K, dtype)`
which returns `(vec_a, vec_b, vec_c)`.

### A (dY, NHWK)

`k_out` is the innermost index of the GEMM-K decomposition, which maps
contiguously onto the last dim of `dY` (dim K). Vector width is therefore
constrained by `K % load_vec_a == 0`. Split-K forces `load_vec_a = 1` because
the per-CTA K-slice boundary may not be K-aligned.

The loader uses `vector_axis="col"` (the standard column-axis path).

### B (W, KYXC)

The GEMM row axis is `N_dg = C` (input channels), which is the **stride-1** axis
of `W` in `KYXC` layout. Vector loads therefore go along the free (row) axis and
the loader transposes the tile into row-major LDS layout on store — exactly the
same mechanism used by wgrad for its B operand (`X`, `NHWC`).

That transpose-on-store is what `lds_k_outer` removes; see
[LDS Tile Layout](#lds-tile-layout-lds_k_outer) below. Under `lds_k_outer=True`
this tile is stored K-outer and the scatter disappears, but the width selection
below is unchanged.

Constraint: `C % load_vec_b == 0`. The loader uses `vector_axis="row"`.

Width selection (Python / C++):

1. Compute `max_from_C` — largest power-of-two dividing `C` up to 8 (fp16/bf16)
   or 4 (fp32) from `default_vector_sizes`.
2. Call `CoalescedTileLoader.choose_vec(tile_rows=block_n, tile_cols=block_k, ...,
   max_vec=max_from_C, vector_axis="row")`.
3. If `spec.vector_size_b` is set explicitly, use that; else use the chosen value
   if `> 1`, otherwise fall back to 1 with `vector_axis="col"`.

### D (dX, NHWC)

The epilogue writes `dX` whose last dim is also `C`. Store vector width follows
`C % store_vec == 0`, derived from `default_vector_sizes` (third element).

## LDS Tile Layout (`lds_k_outer`)

`lds_k_outer=True` stores the **B tile only** K-outer (`LDS[k][n]`, row stride
`block_n + _KOUTER_PAD` with `_KOUTER_PAD = 8`) and recovers the MFMA/WMMA
operand layout with transpose reads, instead of transposing on store.

**Why B only.** This is a deliberate asymmetry with wgrad, which flips both
operands:

- **B (`W`, KYXC)** has the GEMM free axis `c` stride-1, forcing
  `vector_axis="row"` and a per-element `ds_write_b16` scatter whose inter-lane
  dword delta is a multiple of the 32-dword bank period. This is the cost worth
  removing.
- **A (`dY`, NHWK)** already has a stride-1 reduction axis (`k_out` innermost),
  so its loader is already `vector_axis="col"` with one wide `smem_store_vN`, and
  its M-outer fragment read is already conflict-free via `lds_k_pad`. Flipping A
  would put the global vector along `m = (n, hi, wi)` — stride `K` in NHWK — and
  destroy coalescing for zero write-side gain.

**Instruction effect on the B side.** The store collapses to one wide
`smem_store_vN` (`b128` for a 16-bit 8-wide vector), dropping `load_vec − 1`
address adds and `load_vec` `vec_extract`s per chunk. The read pays `n / 4`
`ds_read_b64_tr_b16` (wave64) or `n / 8` `ds_load_tr16_b128` (wave32) for a
per-lane fragment length `n`, where the M-outer path issued a single
`smem_load_vN`: **+1** read per fragment on the `n = 8` atoms (`32x32x16`,
`16x16x32`), exactly **zero** on the `n = 4` atoms (`16x16x16`, `32x32x8`).
Global `buffer_load`s are unchanged.

**Gating.** Two regimes, `_LDS_K_OUTER_ARCH_WAVE = {"gfx950": 64,
"gfx1250": 32}`, each arch pinned to its wave size so a mismatched spec is
rejected rather than emitting a lane formula the hardware does not implement.
gfx950 wave64 admits `warp_tile_n ∈ (16, 32)`; gfx1250 wave32 admits only the
`16x16x32` atom (whose 16-element fragment is two `ds_load_tr16_b128` reads).
Plus 16-bit B, so TF32 (fp32 tiles in LDS) never takes it. Rejected with
`async_dma=True` (the tilde builder has no direct global→LDS path) and with
`pipeline="wavelet"` (`build_wavelet_loaders` pins the B tile to `(block_n,
block_k)` and takes the unswapped descriptor, so it would write M-outer into a
K-outer allocation).

**Not a knob.** The spec field defaults `False`; the value is deduced by
the keyword-only `DgradConvSpec.default_lds_k_outer(*, arch, dtype_b,
warp_tile_n, cpg, wave_size=64, pipeline="mem")`, which the sweep driver
calls. The predicate is
asymmetric with wgrad's — B-side dtype and warp tile only, never the A-side
counterparts — and additionally keys on `cpg`: the saving is proportional to the
B load width, which collapses to 1 on an odd channel run, where `axis_b` is
already `"col"` and there is no scatter to remove.

## TF32 compute (`mma_dtype="tf32"`)

TF32 is a compute mode, not a storage dtype:
`ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")`. `dY`, `W` and `dX`
stay fp32 in memory and in LDS, so the global loads, vector widths, LDS byte
budget and epilogues are the fp32 kernel's. Only the MMA changes:

| Arch | Atoms (`warp_tile`) | Fragment per lane | Issued as |
|------|---------------------|-------------------|-----------|
| gfx942 | `16x16x8`, `32x32x4` | 2 fp32 | native `v_mfma_f32_*_xf32` |
| gfx950 | `16x16x32`, `32x32x16` | 8 fp32 | 3 × `v_mfma_f32_*_bf16` (BF16x3) |

- **Operand conversion.** Each fragment is read from LDS as fp32, in loads of
  at most 4 elements (`_load_mma_operand`: two `<4 x float>` halves joined on
  gfx950, one `<2 x float>` on gfx942). It is then bitcast to `<N x tf32>`
  (`_to_mma_operand`), once per fragment. Nothing is rounded: gfx942's XF32
  instruction drops the low mantissa bits itself, and gfx950's BF16x3 expansion
  splits the whole fp32 value into a bf16 high and low part (big×small,
  small×big, big×big). gfx950 is therefore closer to fp32 than truncated TF32,
  and the two archs do not give bit-identical results.
- **Atom choice** keys on the MMA dtype (`ConvDataSpec.mma_a`/`mma_b`):
  `spec.atom`, `is_valid_dgrad_spec`'s shape check and `_resolve_dgrad_op`.
  The LDS fragment type keys on storage (`_smem_dtype_for(dtype_a)`).
- **Rejected:** `lds_k_outer` (16-bit transpose read only), any wave32 / WMMA
  target and any MFMA arch without a TF32 row (gfx90a), fp16/bf16
  storage with `mma_dtype="tf32"`, `"tf32"`/`"xf32"` spelled as a storage
  dtype, and a swizzled `lds_layout`.
- **LDS row stride.** Each fragment load claims `min(N, 4) × 4` bytes of
  alignment (16 B on gfx950, 8 B on gfx942), which is all the LDS pool
  guarantees. The row stride `tile_k + pad` must be a multiple of `min(N, 4)`
  elements. The default pad of 8 always passes. On gfx950 `lds_k_pad=2` is
  rejected and `lds_k_pad=4` is accepted.
- **Scheduling hints** (`compv3` / `compv4`) count what TF32 issues: on gfx950
  two `ds_read_b128` per fragment and three MFMAs per logical atom.
- On gfx950, a warp tile with 384 or more fp32 accumulators per lane is
  rejected for TF32. With the BF16x3 split temporaries live, such a tile sits at
  the 512-VGPR ceiling, where the compiler's VGPR-to-AGPR spill path was seen to
  miscompile a two-stage wgrad kernel (the same IR is correct at `-O1`). The
  native gfx942 atom is not affected.
- **Kernel name** gets a trailing `_tf32` flag. It is needed because the name
  carries no dtype, and a gfx950 TF32 atom has the same shape as the bf16 one.
- **C++ engine.** The C++ dgrad instance builds TF32 specs too, byte-identical
  to Python (TF32 configs in the `conv_implicit_gemm_dgrad` parity family).

## Per-tile K decode (`uniform_k_decode`)

The kernel is shape-generic: `kpg`, the tap counts and every stride are
kernargs or record fields. The plain K loop therefore splits each load chunk's
reduction index into `(ydot, xdot, k_out)` with two runtime signed divisions
and builds the offset from runtime-stride products, per chunk and per
iteration, ahead of the first `buffer_load`.

`uniform_k_decode=True` adds a second K loop for problems with
`kpg % tile_k == 0` (checked at run time). There a K tile never straddles a
filter tap, so every element's `k_out` is the tile's base `k_out` plus its
column. The loop carries the tile's `(k_out, xdot, ydot)` as uniform iteration
arguments, advances them with a compare-and-wrap, and splits each offset into a
loop-invariant per-element part and a uniform per-tile part; the `dY` bounds
compare the invariant `(ho, wo)` base against shifted uniform limits. By
default (`stage_ab_sequential=False`), it issues all of the tile's reads before
its LDS writes; setting `stage_ab_sequential=True` (`_seqab`) completes A's LDS
store and emits `sched_barrier(0)` before issuing B's global loads to cap
simultaneous staging registers. Optional `lds_frag_window > 0` (`_lfw<N>`,
wave64 MFMA only, `< k_atoms_per_tile_k`) inserts `sched_barrier(0)` every `N`
`kk`-steps in the MFMA phase. The plain loop is emitted as well and runs for
every other `kpg`, so the binary serves the same problems. Both loops visit the
same k values in the same order: with `split_k == 1`, `dX` is bit-identical to
the plain loop's.

Rejected with `pipeline="wavelet"`, which has its own K loop. **Not a knob**:
the field defaults `False`, and the sweep driver and the AOT job generator take
the value from `DgradConvSpec.default_uniform_k_decode(*, arch, wave_size,
pipeline)` (on for gfx950 wave64 outside the wavelet pipeline).

### Single-tap tail peel and register prefetch of the uniform loop

When `kpg % tile_k != 0` but the problem has one filter tap
(`y_dot_slice == x_dot_slice == 1`, e.g. 1x1), every full K tile still lies
inside the tap, so the uniform loop runs on the `floor((k_hi - k_lo) / tile_k)`
full tiles and the plain loop peels the tail. A padded split-K slice may end
past the real reduction, so `k_hi` is capped at `kpg` first: no full tile reads
past it. Multi-tap problems with a ragged `kpg` keep the plain loop alone.

`prefetch_global_regs=True` (tag `pgr`) is the register-prefetch form of the
uniform loop: tile k+1's global reads are issued into VGPRs right after tile k
is published to LDS and stay in flight under tile k's MFMAs, behind LDS-only
barriers (the forward knob of the same name). It needs `uniform_k_decode` and is
rejected with `async_dma`, `unroll_k`, `tap_outer_k`, `dy_halo` and the wavelet
pipeline, and when a tile needs more than 32 global loads per thread per
operand (each is a carried loop value; both engines share the limit, as in the
forward knob). Default False.

### Patch-embedding dgrad (`patch`, `dtl`, split-K)

`patch=True` serves patch embeddings (stride >= filter, no padding or dilation,
ungrouped, tilde path, one record). `split_k > 1` is admitted with the cshuffle
epilogue, whose atomic store takes the tilde address function; the record's
padded K is `roundup(dg_K, tile_k * split_k)` and each slice is whole K tiles
(a slice wholly past K reads only the tail). `chiplet_swizzle` on a patch record
remaps its `(m, n)` tiles in XCD groups. `dtl=True` (tag `dtl`, gfx950) is the
two-stage DRAM-to-LDS DMA K loop on the K-outer patch GEMM (16-bit operands,
wave64, 16-byte-chunk MFMA fragments, no split-K / `async_dma` / `unroll_k` /
`pgr` / `uniform_k_decode` / `tap_outer_k` / `dy_halo`, `K` and `Y*X*C` divisible
by 8, and an arch whose DMA moves 16 bytes per lane); it double-buffers both
tiles. The AOT grid builds these on the `CACHE_DGRAD_VARIANT_GEOMETRIES`,
`CACHE_DGRAD_PATCH_*` and `CACHE_DGRAD_A_PADS` (A row pad 16) covers on gfx950
fp16 / bf16, cache-served only. Tests: `test_conv_dgrad_patch.py`,
`test_conv_implicit_gemm_gfx950_variants.py`.

## Stride-1 record from kernargs

At stride 1 the tilde decomposition is the identity in both spatial axes
(`y_tilde = x_tilde = 1`, whatever the dilation, pad, filter or grouping), so
there is exactly one sub-GEMM and every field of its record is an existing
kernarg or a constant: `[0, num_pid_m, num_pid_n, dg_M, dg_K, Hi, Wi, pH, pW,
Y, X, -dH, -dW, 1, 0, 1, 0, 1, 0, 1, 0, roundup(dg_K, tile_k * split_k)]`.
`DgradConvSpec.folds_sub_gemm_record` (stride 1) makes the builder bind those
values instead of searching the record buffer and loading the record; the unit
strides and zero offsets fold into the address arithmetic. The magic-division
table is still read, from its one entry after the one record (constant
offsets). The condition is the stride alone, which an AOT binary carries as
its stride capability: the AOT grid builds a stride-1 / dilation-1 binary of
every wave64 MFMA configuration (with the tap-outer K loop below) next to the
tilde binary, and the cache offers it to stride-1, dilation-1 problems only.
The ABI is unchanged.

## Tap-outer K loop (`tap_outer_k`)

`tap_outer_k=True` runs the reduction of a stride-1, dilation-1 problem as two
nested loops: filter tap `(y, x)` outer, output-channel chunk inner. Tap
`(y, x)` reads `dY` pixel `(hi + pH - y, wi + pW - x)`, so the tap decode is
uniform arithmetic on the kernargs once per tap, the pixel decode `(n, hi, wi)`
and a tap's `dY` bounds are invariant across the chunk loop, and each chunk
adds one uniform offset per operand; all of a tile's reads are issued before
its LDS writes. A K tile must lie inside one tap, so `kpg % tile_k == 0` is
required; unlike `uniform_k_decode` there is no fallback loop, so the validator
rejects a problem that breaks it (and stride or dilation other than 1,
`split_k > 1`, wave32 / the wavelet pipeline, and `uniform_k_decode=True`,
whose loop it replaces), and the AOT cache offers the binary only to problems
with `kpg % tile_k == 0`. Default `False`; the name gains `_tapk`. It is the
only stride-1 binary the AOT grid builds (on every wave64 MFMA configuration
outside the wavelet pipeline): a flat-loop stride-1 binary would serve the
problems the tilde binary of its configuration already serves. The
loop reduces in the same order as the flat loop, so `dX` matches it bit for
bit.

## dY halo reuse (`dy_halo`)

A mode of the tap-outer loop for problems whose output is the input's size
(`Ho == Hi`, `Wo == Wi`, stride 1, dilation 1). Filter tap `(y, x)` reads `dY`
pixel `m + (pH - y)*Wo + (pW - x)` for `dX` pixel `m` in the linear `(n, h, w)`
order, so every tap of a tile of `tile_m` consecutive pixels reads one
contiguous `dY` range: the tile plus `(Y-1)*Wo + (X-1)` halo pixels. With
`dy_halo` the K loop runs output-channel chunk outer and filter tap inner
(unrolled), stages that range in LDS once per chunk and serves every tap from
it at a row shift of `(Y-1-y)*Wo + (X-1-x)`; a lane whose shifted pixel leaves
the image reads a trailing all-zero LDS row instead (one select per fragment
row). `dy_halo=1` loads the `W` tile per (chunk, tap); `dy_halo=2`
double-buffers it (tap `t+1`'s tile is read into registers before tap `t`'s
MFMAs). `dy_halo_setprio` raises the wave priority around each tap's MFMAs,
`dy_halo_kouter_pad` widens the K-outer `B` row pad.

The filter is baked (the taps are unrolled; an AOT binary records it as
`filter_h/w`), and so is the pad, which `Ho == Hi` at stride 1 fixes to
`((Y-1)/2, (X-1)/2)`. The staged tile is sized for `halo_max_wo`
(`tile_m + (Y-1)*halo_max_wo + (X-1)` rows, whole loader passes, plus the zero
row), not for the problem: `Wo`, the shifts, the row bounds and the rows the
loader fills are kernargs, and the binary serves every `Wo <= halo_max_wo`. A
wider `halo_max_wo` costs LDS on a narrower image, which lowers the workgroups
per CU where it crosses an LDS step. The validator (both engines, reasons
verbatim) requires `tap_outer_k`, `Ho == Hi`, `Wo == Wi`, more than one tap,
`0 < Wo <= halo_max_wo` and K-outer for the pad knob. Name tags `_halo<n>`,
`_hprio<n>`, `_hkp<n>`, `_hwo<n>`. The AOT grid builds a capped sub-grid on
gfx950 (see `CACHE_DGRAD_HALO_*` in `../conv/aot_jobs.py`).

| Field | Default | Effect | Name tag |
|-------|---------|--------|----------|
| `dy_halo` | `0` | `1`: staged halo, `B` loaded per (chunk, tap), two barriers per tap. `2`: plus a double-buffered `B` tile whose next-tap global reads are issued before the current tap's MFMAs (fenced with `sched_barrier` on both sides; without the fence the scheduler sinks the loads next to their LDS store), one barrier per tap. The AOT grid builds `2` only. | `halo<n>` |
| `dy_halo_setprio` | `0` | `s_setprio` level (1..3) around each tap's MFMA block. | `hprio<n>` |
| `dy_halo_kouter_pad` | `0` | Row pad of the K-outer `B` tile instead of `_KOUTER_PAD`; a multiple of 8 (16-byte rows for the wide LDS store and the transpose read; an unaligned pad gave wrong `dX` and is rejected). Removes transpose-read bank conflicts at an LDS cost. | `hkp<pad>` |
| `halo_max_wo` | `0` | The widest `Wo` the binary serves; sizes the staged halo. Required (> 0) with `dy_halo`, 0 otherwise. | `hwo<n>` |

The halo tile is padded to whole loader passes (`dy_halo_lds_rows`); the LDS
charge (`dgrad_lds_bytes`) and the allocation read the same shape. The
validator also rejects a halo that outgrows the LDS (it grows by
`(Y-1)*halo_max_wo` rows, so wide buckets and large filters can).

## XCD-contiguous tile order (`xcd_tile_order`)

The hardware hands workgroups to the XCDs round-robin in launch order, and
each XCD has its own L2, so the tiles of one group (which share its weight
slice and its `dY` rows) land on different XCDs and every XCD refetches the
group's operands. On gfx950, a grouped stride-1 kernel (folded record, no
split-K) remaps its linear id `block_id_x + block_id_y * num_pid_m *
num_pid_n` with `chiplet_transform_chunked_runtime` (one contiguous chunk of
`num_wgs / 8` workgroups per XCD) and splits it back into tile and group. The
grid, the chunk and the decision are runtime: the remap is selected (one
uniform select) when `groups > 1`, `Y*X > 1 or num_pid_n > 1` (a 1x1 filter
with one N tile shares no `dY` row between tiles) and `num_wgs >= 8`. The
remap is a bijection of the launch grid, so correctness never depends on the
decision. `xcd_tile_order=False` (name tag `_noxcd`) builds the launch-order
kernel for an A/B comparison; the AOT grid does not sweep it.

## Interior-only dX (`dx_interior`, `dx_interior_axes`) and the x-halo W mask (`xh_dx_wmask`)

A *halo-form* problem (pad 0, stride 1, dilation 1, odd filter: the input is
the output grown by `(F-1)/2` voxels per side) computes dX over the halo shell
too. When the caller discards the shell's gradient (the shell came from a pad
or a zero halo with no neighbour), `KernelIdentity.dx_interior` launches the
same binary on the interior only. It is a **launch-time** identity field (no
binary change, like `pp_box_cus`), default 0:

| Value | Shell voxels | Name tag |
|---|---|---|
| `1` | not written (skip) | `dxi1` |
| `2` | written as zeros by a small zero-fill kernel after the main launch(es) | `dxi2` |

`dx_interior_axes` (bit mask 1 W, 2 H, 4 D; 0 = all; tag `dxa<n>`) limits the
skipped shell to some axes, e.g. `3` keeps the D shell (a run split along D
must compute its internal D faces' halo dX).

The interior of the halo problem is itself a dgrad: voxel `(d+hd, h+hh, w+hw)`
reads the dY pixels voxel `(d, h, w)` of the padded same-size problem reads
(pads `(hd, hh, hw)`, input extents = output extents, same dY and W). Launch
forms (`kernels/conv/conv_dgrad_interior.py`):

- `pp_boxes` kernels keep the halo problem and get records over the interior
  only (`pp_box_sub_gemms(..., interior=mask)`): their box epilogue stores
  dense NDHWC, so it cannot be pointed at a strided view.
- every other tap-outer kernel runs that **view problem** with its dX pointer
  at the interior origin and the full tensor's dX strides (kernargs). The
  x-halo loop serves `pW == 0` only, so its view keeps whole W rows: the two w
  shell columns of interior rows are computed and stored (exact values) unless
  the binary has `xh_dx_wmask`.
- `pp_box_det` stage 2 stores by dense pixel index; under a view launch its
  rows are mapped to full-tensor pixels (`pp_box_det_pack(pix_map=...)`).

`xh_dx_wmask` (spec + identity field, tag `xwm`, default off; changes the
binary): the x-halo cshuffle epilogue (`xh_epi >= 1`, 3-D) stores only
`(X-1)/2 <= wi < Wi-(X-1)/2`, and with `xh_epi_lin` its linear store offset
takes row and plane gaps (`m*sw + row*(sh - Wi*sw) + plane*(sd - Hi*sh)`).
With `dx_interior` it makes the x-halo skip exact; without it the binary
serves `pW == (X-1)/2` problems (the padded form) through their
W-extended `pW = 0` view, whose dX origin sits `(X-1)/2` columns before dX's.

`identity_supports_problem` enforces: `dx_interior` needs a tap-outer kernel,
split-K only as `pp_box_det`, no stream-K, a halo-form problem on the masked
axes, and the base identity serving the launch problem; an `xh_dx_wmask`
binary without `dx_interior` serves `pW == (X-1)/2` problems only. The verify
of the benchmark (`_verify_interior`) pre-fills dX with a sentinel and checks
the computed voxels against the reference and the shell untouched / zero.
AOT: `ROCKE_AOT_DGRAD_DXI` (modes) / `_DXI_SCOPE` / `ROCKE_AOT_DGRAD_DXA`
(masks) add twins of the x-halo / tap-outer jobs; `xwm=1` in a
`ROCKE_AOT_DGRAD_XHK` set builds the masked x-halo binary.

## Key Files

| File | Purpose |
|------|---------|
| `conv_implicit_gemm_dgrad.py` | Python builder (this instance) |
| `../../benchmarks/common/benchmark_implicit_gemm_conv.py` | `--direction dgrad` sweep |
| `../../builders/common/conv_reference.py` | `conv_dgrad_reference()`: the float64 dX the sweep verifies against (`rocke.numeric.conv`) |
| `../../cpp/instances/common/conv_implicit_gemm_dgrad.cpp` | C++ port (byte-identical) |
| `../../cpp/include/rocke/instance_conv_implicit_gemm_dgrad.h` | C99 header |
| `../../tests/parity/conv_implicit_gemm_dgrad_emit.{c,py}` | C-vs-Python parity emitters |
| `../conv/aot_jobs.py` | AOT grid: tilde and stride-1 (tap-outer) binaries, the `CACHE_DGRAD_HALO_*` sub-grid |
| `../conv/kernel_identity.py` | `KernelIdentity` and `identity_supports_problem`: which problems a cached binary serves (`tap_outer_k` needs `kpg % tile_k == 0`; a halo binary needs `Ho == Hi`, `Wo == Wi`, `Wo <= halo_max_wo`) |
| `../../builders/gfx950/conv_dgrad/` | the dgrad case studies (`run_one_dgrad.py`, one config for traces, is in `../../benchmarks/gfx950/conv_dgrad/`) |
| `../../tests/test_conv_dgrad_tf32.py` | TF32 host-side gate (validation, IR, ISA) |

The stride-1, tap-outer and dY halo binaries are reached through the AOT
cache (`benchmark_implicit_gemm_conv --compile-all` / `--run-from-cache`);
they are not dispatched yet (the grouped-convolution dispatcher is being
reworked separately). The tile and halo findings that bear on choosing among
them are in the case study:
`../../builders/gfx950/conv_dgrad/stride1_igemm_dgrad_case_study.md`.

## Differences from Wgrad

| Aspect | Wgrad | Dgrad |
|--------|-------|-------|
| Number of GEMMs | 1 | `y_tilde × x_tilde` |
| GEMM-M | `K` | `N * HTildeSlice * WTildeSlice` |
| GEMM-N | `Y*X*C` | `C` |
| GEMM-K | `N*Ho*Wo` | `YDotSlice * XDotSlice * K` |
| A operand | `dY` (NHWK) | `dY` (NHWK) |
| B operand | `X` (NHWC) — reuses fwd A desc | `W` (KYXC) |
| Output | `dW` (KYXC) | `dX` (NHWC) |
| Tilde decomposition | Not needed | Required for stride > 1 |
| Output accumulation | Atomic only when split_k > 1 | Atomic when num_sub_gemms > 1 OR split_k > 1 |
| `lds_k_outer` scope | Flips **both** A and B | Flips **B only** (A already has a stride-1 reduction axis) |
| `lds_k_outer` + `async_dma` | Required together | Mutually exclusive |
