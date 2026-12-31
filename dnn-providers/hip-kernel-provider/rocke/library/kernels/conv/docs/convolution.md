# Convolution Instances

This page covers:

- `library/kernels/common/conv_implicit_gemm.py`
- `library/kernels/common/conv_direct_grouped.py`
- `library/kernels/common/conv_direct_nongrouped.py`
- `library/kernels/common/conv_direct_dgrad_pp_mfma.py` (gfx950 direct dgrad)
- `library/kernels/common/conv_direct_wgrad_tiled.py`,
  `library/kernels/common/conv_direct_dw_wgrad.py`,
  `library/kernels/common/conv_direct_wgrad_gather.py`,
  `library/kernels/common/conv_direct_dw_wgrad_mfma.py`,
  `library/kernels/common/conv_direct_grouped_wgrad_mfma.py`,
  `library/kernels/common/conv_direct_wgrad_wmma.py`,
  `library/kernels/common/conv_direct_grouped_wgrad_wmma.py`,
  `library/kernels/common/conv_direct_dw_wgrad_wmma.py` (direct wgrad)
- `library/kernels/common/conv_direct_fwd_pp_mfma.py` (gfx950 ping-pong direct forward)
- `library/kernels/common/conv_direct_pp_mfma.py` (the ping-pong pipeline the gfx950 direct dgrad and forward share)
- `library/kernels/common/conv_direct_fwd_flex_mfma.py` (gfx950 flattened-pixel direct forward)
- `library/kernels/common/conv_direct_fwd_rr_mfma.py` (gfx950 rows-in-registers direct forward, with its weight-format helper)
- `library/kernels/common/conv_direct_fwd_tap1d_mfma.py` (gfx950 1-D tap-reuse direct forward)
- `library/kernels/common/img2col.py`

Pooling (`platform/python/rocke/instances/common/pooling.py`) is a platform
instance; it is documented in
[`platform/dsl_docs/instances/small_ops.md`](../../../../platform/dsl_docs/instances/small_ops.md).

The implicit-GEMM tile/pipeline heuristic (formerly an experimental
`conv_implicit_gemm_auto.py` alternate builder) now lives under
`rocke/heuristics/` (ML-driven config selection for the forward
implicit-GEMM path).

Two convolution strategies:

```text
Implicit GEMM:
  NHWC x KYXC -> NHWK expressed as a GEMM (m, n, k) on the implicit shape
  (m = N*Ho*Wo, n = K, k = Y*X*C)

Direct grouped:
  Specialized streaming kernels for grouped small-channel cases (16c, 4c)

Direct non-grouped (groups == 1):
  LDS-staged, halo-inclusive input tile shared by all KH*KW taps
```

## Implicit-GEMM Convolution

Source: `library/kernels/common/conv_implicit_gemm.py`.

### Contract

```text
A: NHWC fp16,   [N, Hi, Wi, C]
B: KYXC fp16,  [K, Y, X, C]
D: NHWK fp16,   [N, Ho, Wo, K]
```

Implicit GEMM mapping:

```text
M_gemm = N * Ho * Wo
N_gemm = K
K_gemm = Y * X * C
```

Kernel ABI: conv kernels are AOT, so the problem shape travels as kernargs.
The ordered argument list is owned by the conv instances, not by the platform
helpers: `kernels.common.conv_abi` in the library (`conv_arg_names`,
`conv_args_signature`, `conv_direct_args_signature`) and its C++ twin
`rocke/instance_conv_abi.h`. Every direction opens with the same six entries,
followed by the runtime problem block (extents, strides, magic-division
pairs) and any direction-specific extras:

```text
A: ptr<f16, global>      8 bytes
B: ptr<f16, global>      8 bytes
D: ptr<f16, global>      8 bytes
A_bytes: i32             4 bytes   # buffer rsrc bound
B_bytes: i32             4 bytes
D_bytes: i32             4 bytes
p_N, p_Hi, p_Wi, ...: i32          # runtime problem block (see conv_abi)
```

The `*_bytes` args drive the AMDGPU buffer descriptor `num_records` field (DW2). With the DW3 flags `0x00027000`, OOB byte offsets silently return zero on load and are dropped on store.

### Output Shape

```text
Ho = (Hi + 2*pH - dH*(Y - 1) - 1) // sH + 1
Wo = (Wi + 2*pW - dW*(X - 1) - 1) // sW + 1
```

`ConvProblem.Ho`, `Wo`, `M`, `N_gemm`, `K_gemm`, `flops` are derived properties; `.short()` returns `"N8H56W56C64_K64Y3X3"`.

### Spec Defaults

```python
@dataclass(frozen=True)
class ConvProblem:
    N: int; Hi: int; Wi: int; C: int
    K: int; Y: int; X: int
    sH: int = 1; sW: int = 1
    pH: int = 0; pW: int = 0
    dH: int = 1; dW: int = 1


@dataclass(frozen=True)
class ImplicitGemmConvSpec:
    problem: ConvProblem
    name: str = "conv_igemm"

    tile_m: int = 64
    tile_n: int = 64
    tile_k: int = 128

    warp_m: int = 2
    warp_n: int = 2

    warp_tile_m: int = 16
    warp_tile_n: int = 16
    warp_tile_k: int = 32

    wave_size: int = 64

    pipeline: str = "mem"             # "mem" | "compv3" | "compv4"
    epilogue: str = "default"         # "default" | "cshuffle"
    async_dma: bool = False
    unroll_k: bool = False
    lds_k_pad: Optional[int] = None
    lds_layout: Optional[LdsLayout] = None

    chiplet_swizzle: bool = False
    chiplet_wgm: int = 8
    chiplet_num_xcds: int = 8
    chiplet_chunk_size: int = 64

    waves_per_eu: Optional[int] = None
```

`lds_k_pad=None` lets the kernel pick: `+8` on sync paths when `block_k >= 16`, `+0` on async paths. Override only for sweep experiments.

`lds_k_outer` is a backward-only field (`WgradConvSpec`, `DgradConvSpec`); the forward spec above has no counterpart. It stores the LDS tile K-outer as `T[k][mn]` and transposes inside the MFMA operand fetch instead of transposing on store. Its row stride does not come from `lds_k_pad`: it is fixed at `_KOUTER_PAD` — 8, or 0 on the wave64 wgrad async path — and wgrad rejects an explicit `lds_k_pad` under `lds_k_outer` rather than silently ignoring it. dgrad keeps its A tile M-outer, so `lds_k_pad` still applies there; dgrad instead rejects an explicit `lds_layout` or `async_dma`. Do not set the field by hand: ask `WgradConvSpec.default_lds_k_outer(...)` / `DgradConvSpec.default_lds_k_outer(...)`. The backward sections below cover the layout, the pad, and the gate.

The example bake-off (`example/ck_tile/dsl/08_bake_off_implicit_gemm`) uses:

```text
tile_m=64, tile_n=64, tile_k=64,
warp_m=2, warp_n=2,
warp_tile_m=32, warp_tile_n=32, warp_tile_k=16,
pipeline="mem", epilogue="cshuffle"
```

and was validated end-to-end on gfx950 during this docs pass.

### A Descriptor: `(m, k) -> NHWC`

The cleanest part of the implicit-GEMM authoring surface; the transform DAG maps the implicit-GEMM (m, k) row/column to the NHWC linear offset and emits the padding validity predicate.

`make_a_descriptor(N, Hi, Wi, C, K, Y, X, Ho, Wo, sH, sW, pH, pW, dH, dW)`:

```python
TensorDescriptor.naive("A_nhwc", lengths=[N, Hi, Wi, C],
                       coord_names=["n", "hi", "wi", "c"])
  .transform(
      unmerge("m",  into=["n", "ho", "wo"], dims=[N, Ho, Wo]),
      embed (["ho", "y"], "hi", strides=[sH, dH], offset=-pH, lo=0, hi=Hi),
      embed (["wo", "x"], "wi", strides=[sW, dW], offset=-pW, lo=0, hi=Wi),
      unmerge("k",  into=["y", "x", "c"],   dims=[Y, X, C]),
      pad   ("y", lo=0, hi=Y),
      pad   ("x", lo=0, hi=X),
  )
```

At use site:

```python
off_elements, valid = A_desc.offset(b, m=m_val, k=k_val)
off_bytes = b.mul(off_elements, b.const_i32(2))      # fp16 -> 2 bytes
safe = b.select(valid, off_bytes, b.const_i32((1 << 31) - 1))
v = b.buffer_load_vN_f16(a_rsrc, safe, c0, dwords=2)
```

`pad("y")` and `pad("x")` matter when `K_gemm` does not cleanly divide the K-tile: without them, the unmerge would compute valid-looking offsets outside the intended filter slice.

### B and D Descriptors

`make_b_descriptor` maps `(k_out, k_gemm) -> KYXC`:

```text
unmerge(k_gemm -> y, x, c), pad(y), pad(x)
```

`make_d_descriptor` maps `(m, k_out) -> NHWK`:

```text
unmerge(m -> n, ho, wo); offset = ((n*Ho + ho)*Wo + wo)*K + k_out
valid = m < M_gemm && k_out < K
```

### Grid

```text
grid_x = ceil_div(K, tile_n)
grid_y = ceil_div(M, tile_m)
grid_z = 1
```

Same structure as GEMM; the implicit-GEMM M dimension is `N * Ho * Wo`.

### Load Phase (sync path)

```text
for each thread's A vector chunk in tile_m x tile_k:
  (m, k) = (block_m0 + local_row, k0 + local_col)
  (off, valid) = A_desc.offset(b, m, k)
  safe = valid ? off*2 : INT32_MAX
  v = buffer_load_vN_f16(a_rsrc, safe, 0, dwords)
  smem_store_vN_f16(A_smem, [local_row, local_col], v, vec)

for each thread's B vector chunk in tile_n x tile_k:
  (n, k) = (block_n0 + local_row, k0 + local_col)
  (off, valid) = B_desc.offset(b, k_out=n, k_gemm=k)
  safe = ...
  v = buffer_load_vN_f16(b_rsrc, safe, 0, dwords)
  smem_store_vN_f16(B_smem, [local_row, local_col], v, vec)

b.sync()
```

### Load Phase (async path)

`async_dma=True` uses `AsyncTileLoader`:

```text
loader = AsyncTileLoader.from_tile(tile_rows=tile_m, tile_cols=tile_k,
                                    block_size=block_size, wave_size=64)
slot = loader.bind(b, smem_dst=A_smem, wave_id=warp_id)
slot.issue(b, tid=tid, rsrc=a_rsrc, descriptor=a_desc_fn,
           coherency=CACHE_STREAM)
# ... same for B ...
b.s_waitcnt(vmcnt=0)
b.sync()
```

Constraints:

- `dwords in {1, 3, 4}`;
- LDS layout must be packed (`lds_k_pad=0`);
- LDS bank conflict avoidance moves into the consumer read arithmetic (XOR swizzle) if it becomes the next bottleneck.

### Compute Loop

Identical skeleton to universal GEMM:

```text
acc = zero f32 accumulators

for k0 in scf_for(0, K_gemm, tile_k):
  load A/B (sync or async)
  for kk in static_for(0, tile_k, atom.k):
    for warp_m fragment, warp_n fragment, output fragment:
      A_frag = smem_load_vN_f16(A_smem, ...)
      B_frag = smem_load_vN_f16(B_smem, ...)
      acc = atom.emit(b, A_frag, B_frag, acc)
      schedule_policy.emit_after_mfma_step(...)
```

`unroll_k=True` double-buffers the K-loop over two LDS tile pairs. The trip count is a kernel argument (AOT), so the loop body is unrolled twice and steps by `2 * tile_k`, binding each phase to a build-time buffer; with an odd tile count the second phase of the last step reads a zero tile (under wgrad split-K it is redirected to `wg_K`, which zero-fills, instead of the next slice's first tile). The kernel name carries an `unroll` tag.

### Epilogue

`epilogue="default"`:

```text
for each accumulator slot:
  (row_off, col_off) = atom.lane_to_output(b, lane, i)
  m = block_m0 + warp_m_off + row_off
  k_out = block_n0 + warp_n_off + col_off
  (d_off, valid) = D_desc.offset(b, m=m, k_out=k_out)
  safe = valid ? d_off*2 : INT32_MAX
  v = b.cast_f32_to(acc_slot, F16)
  buffer_store_f16(d_rsrc, safe, 0, v)
```

`epilogue="cshuffle"`:

```text
# stage in LDS, then coalesced vector buffer stores
for each acc slot:
  (row_off, col_off) = atom.lane_to_output(b, lane, i)
  smem_store_f16(D_smem, [row_off, col_off], cast_f32_to(acc_slot, F16))
b.sync()
for each thread's coalesced output chunk:
  v = smem_load_vN_f16(D_smem, [...], n=8)
  (d_off, valid) = D_desc.offset(...)
  buffer_store_vN_f16(d_rsrc, d_off*2, 0, v, dwords=4)
```

### Split-K Forward (gfx1250, gfx950)

`ImplicitGemmConvSpec.split_k > 1` builds the split-K forward binary (WMMA `mem` or `wavelet` pipeline on gfx1250, MFMA `mem` / `compv3` / `compv4` on gfx950; fp16 / bf16 output on both, not fp32 or TF32, since Stage 2 has no fp32 form -- the plain K loop whose bounds become the slice; 2-D, not pointwise, no `async_dma` / `unroll_k` / `chiplet_swizzle` / `group_merge`, identity `acc_epilogue` since the reduction only adds the raw partials; checked by `fwd_split_k_reason`). It is one binary for every degree: the ABI (`conv_arg_names("fwd", two_stage=True)`) appends `ws_ptr`, `ws_bytes`, `ks` and `ks_count`, and the kernel name gains a `splitk` tag.

- The group and the K slice share `blockIdx.z = group * ks_count + slice`. Slice `s` reduces `[s*ks, (s+1)*ks)` of the `[Z*]Y*X*cpg` reduction; the host rounds `ks` to whole K tiles (`ConvArgs`), and the tail past `K_gemm` reads zero through the descriptor bounds.
- The epilogue stores the fp32 partial tile into slab `slice` of a `[ks_count][M][K]` fp32 workspace, addressed by the D descriptor plus the slab base. Every slab element is written by exactly one workgroup, so the workspace needs no clearing. A cshuffle C tile is staged in fp32.
- Stage 2, `conv_fwd_split_k_reduce` (`FwdSplitKReduceSpec(dtype_d, vec, block_size, degree)`), sums the slabs element-wise in a fixed order and casts into D, so the result is deterministic. `degree > 0` unrolls the fold for exactly that many slabs; `0` loops over `ks_count`.
- `split_k_cluster = S` (2..15, `mem` pipeline, `tile_n % 4 == 0`, K and kpg multiples of 4, fp16 / bf16 output since the fold casts like Stage 2, a target with workgroup-cluster launch, llvm23) is the single-launch form: the S slices of one output tile form a `(1, 1, S)` workgroup cluster (`cluster_dims` attribute; the launch passes the same shape), store their slabs, meet at a cluster barrier, and each slice folds `ceil(tile_m / S)` rows of the tile across the S slabs into D in 4-channel quads. The degree is baked (`skc<S>` tag, `ks_count == S` at launch) and there is no Stage 2.

`split_k = -1` (auto) is resolved before validation by the conv split-K resolver (`resolve_conv_split_k("fwd", ...)`), as for wgrad and dgrad. Its degree comes from `kernels.common.conv_split_k.select_split_k_fwd`:
- It splits only when the unsplit grid is under half of 8 workgroups per CU and the reduction is at least 512 deep.
- The degree is a power of two toward that target grid, at most 32, and keeps at least 2 K tiles per slice.
- It is then held to the gridDim.z budget and the i32 workspace.
- It resolves to 1 (the plain kernel) elsewhere, including on targets other than gfx1250 and gfx950 and on pointwise or 3-D problems.

The partials meet in fp32 slabs, so the degree has no accuracy limit. The C++ engine takes explicit degrees only; `kernels.conv.engine_bridge.lower_conv_implicit_gemm` resolves `-1` first.

Both forms are in the gfx1250 AOT kernel cache (`kernels/conv/aot_jobs.py`; the cluster form only at llvm23), and the two-stage form in the gfx950 one on the `CACHE_FWD_SPLIT_K_MFMA_*` subset (32..128 output tiles, the 128-row ones with two or more waves only (one wave there spills), `mem` / `compv3`, cshuffle, 16-byte vectors; gfx950 has no workgroup clusters), and in `benchmark_implicit_gemm_conv --run-from-cache`, where `--split-k -1` (the default) launches a cached split-K binary at the resolved degree and `0` adds `--split-k-degrees`. The grouped-convolution dispatcher does not select them. `split_k = 1` emits exactly the plain kernel.

### RDNA4 Forward Knobs (gfx1200, gfx1201)

The gfx12 RDNA targets (gfx1201, gfx1200 and gfx12-generic: wave32, WMMA 16x16x16) carry these forward implicit-GEMM additions. Every knob is off by default (byte-identical IR and kernel name), refused by `is_valid_spec` outside its scope, mirrored in the C++ engine, and pinned by the `conv_implicit_gemm` parity pair (`tests/parity/conv_implicit_gemm_emit`).

- **tile_k 128 grid axis.** The AOT grid (`kernels/conv/aot_jobs.py`) walks `CACHE_RDNA4_EXTRA_TILE_K = (128,)` after the base geometry product for the RDNA4 targets, in the forward direction and, for wgrad, only at the register-transpose geometries listed in `CACHE_WGRAD_REGT_KERNELS` (dgrad keeps its base grid, and the wgrad M-outer kernels stay off the axis, until their tile_k 128 kernels are GPU-verified). Every other arch keeps its geometry lists and chunk order.
- **`uniform_k_decode`** (`ukd`; gfx12 RDNA targets only, as are `lds_swizzle` and `group_fast_raster`; WMMA `mem` pipeline, 2-D; not pointwise, `group_merge`, `async_dma` or `unroll_k`). When `cpg % tile_k == 0` every K tile lies inside one filter tap, so the K loop carries the tile's `(c0, x, y)` as scalar iteration arguments, advanced with a compare-and-wrap per tile. Each load offset is the hoisted row part plus a uniform per-tile part, and the `(hi, wi)` bounds compare the row's pixel against uniform per-tap limits: no magic division per load. A second, plain loop over the rest of the range runs for problems whose `cpg` is not a multiple of `tile_k` (exactly one of the two loops has a non-empty range), so the binary serves the same problems as the plain kernel. Under split-K the decode starts at the slice's `k_lo` and ends at its `k_hi`.
- **`regt_prefetch = 1`** (`rtp1`; the gfx12 RDNA targets only (`target_family == "gfx12_rdna"`), WMMA `mem` pipeline, sync loaders; not `async_dma`, `unroll_k` or `split_k_cluster`). Each K step issues the next tile's global loads into registers (`CoalescedTileLoader.load_global`) ahead of the current tile's MMAs, pinned there by `sched_barrier(0)`, and stores them to the single LDS buffer after the MMAs (`store_lds`), between two LDS barriers, so the global latency hides behind the MMAs. The prefetch issued on the last step, like any tile past the reduction (or split-K slice) end, is masked to the buffer resource's out-of-range sentinel and reads zero. Under `uniform_k_decode` the uniform-decode loop takes the same form. The label tag and kernel-name flag are `rtp<N>`; the wgrad `register_prefetch` loop keeps `rpf`. The two in-loop barriers are `rocke.helpers.asm.lds_barrier_keep_vmem`: on gfx12 RDNA the backend's own barrier may also wait for the outstanding global loads (compiler-version dependent), which would wait for the prefetch at the barrier instead of at its store; the inline-asm barrier does not.
- **`lds_swizzle`** (`lxs`; WMMA `mem` pipeline, sync loaders, `tile_k` in 16 / 32 / 64 / 128; no `lds_layout` / `lds_k_pad`). The A/B LDS rows drop the 8-element K pad (`LdsLayout.padded_k(tile_k, 0)`) and each row's 8-element chunks are permuted by the row-dependent XOR of `lds_col_xor_params(tile_k)`. The tile stores apply it (`CoalescedTileLoader.col_xor`) and so do the fragment reads (`_emit_frag_smem_load(col_xor=)`, in 8-element chunks for wider fragments), so both stay bank-conflict free while the A/B tile shrinks by the pad.
- **`group_fast_raster`** (`gfr`; not split-K, `chiplet_swizzle`, the `wavelet` pipeline or an ungrouped, unmerged problem). The conv group rides on `blockIdx.y` and the M tile on `blockIdx.z`, so the launch grid is `(N tiles, groups, M tiles)` (`implicit_gemm_conv_grid`) and the workgroups dispatched together are the groups of one pixel tile: they read adjacent channel slices of the same input pixels while those lines are still cached. Only the block-index reads change. The identity field is a capability field: the AOT cache offers these kernels to grouped problems only (`identity_supports_problem`), and every launcher (dispatcher `_grid`, the benchmark grids) swaps y and z with it.

### Step-By-Step Trace (one workgroup)

```text
 1. Read block_id_x (k_out tile) and block_id_y (m tile).
 2. Compute (block_n0, block_m0) origins.
 3. Build buffer resources for A, B, D from ptrs + *_bytes.
 4. Allocate A_smem, B_smem (and D_smem if cshuffle).
 5. Decompose tid into lane / warp_m_idx / warp_n_idx / warp_m_off / warp_n_off.
 6. Initialize all f32 accumulator vectors to zero.
 7. Enter the K_gemm tile loop (runtime trip count; double-buffered for `unroll_k` / `async_dma`).
 8. Per K tile: load A chunk(s), load B chunk(s), wait/sync.
 9. For each MFMA K atom: read A/B fragments, atom.emit, scheduler hint.
10. Carry updated accumulators across the loop.
11. After last K tile: emit epilogue (direct or cshuffle).
12. Done.
```

### Backward Passes (wgrad / dgrad)

Source: `library/kernels/common/conv_implicit_gemm_wgrad.py` and `library/kernels/common/conv_implicit_gemm_dgrad.py`.

Both backward directions reuse the forward implicit-GEMM skeleton (tile loop, LDS staging, MFMA phase, epilogue) over different GEMM mappings. `kpg`/`cpg` are the per-group filter and channel counts (`K`/`C` when `groups == 1`):

```text
wgrad:  M = kpg,         N = Y*X*cpg,    K_red = N*Ho*Wo
        A = dY (NHWK),   B = X (NHWC),   D = dW (KYXC)

dgrad:  M = N*Hi*Wi,     N = cpg,        K_red = Y*X*kpg
        A = dY (NHWK),   B = W (KYXC),   D = dX (NHWC)
```

### K-Outer LDS Tile

The M-outer tile transposes **on store**. When the stride-1 global axis is the GEMM *free* axis rather than the reduction axis, the loader runs with `vector_axis="row"` and `_store_tile` emits one `ds_write_b16` per element: a `load_vec`-wide global load becomes `load_vec` narrow LDS writes plus their address arithmetic.

`lds_k_outer=True` stores the tile as `T[k][mn]` instead, contiguous in LDS along the same axis the global load is contiguous in. Per chunk, with `n` the per-lane operand length:

```text
store side (removed):   load_vec x smem_store_vN(n=1)      # ds_write_b16
                      + (load_vec - 1) address adds
                      + load_vec   vec_extracts
store side (added):     1 x smem_store_vN(n=load_vec)      # b128 for a 16-bit
                                                           # 8-wide vector

read side (was):        1 wide smem_load_vN per operand fragment
                          b64  for n = 4
                          b128 for n = 8
read side (now):        n/4 x ds_read_tr16_b64
                      + (n/4 - 1) vec_concat
```

Net read-side cost is `+1` read per fragment for the `n = 8` atoms (`32x32x16`, `16x16x32`) and **exactly zero** for the `n = 4` atoms (`16x16x16`, `32x32x8`), which trade one `ds_read_b64` for one `ds_read_tr16_b64`.

The global `buffer_load`s are **unchanged** by the flip: `choose_vec` tests `tile_rows` in `"row"` mode and `tile_cols` in `"col"` mode — the same extent against the same product — so the load width is invariant. Only the LDS store changes.

The removed writes were bank-degenerate by construction. In `"row"` mode the decode is `row = (vec_idx % rows_per_vec) * load_vec`, so adjacent lanes step the tile by `load_vec` **rows** and the inter-lane dword delta is `load_vec * (block_k + k_pad) / 2`. At the 8-wide 16-bit load and the admissible `(block_k, k_pad)` that is an exact multiple of the 32-dword bank period. `lds_k_pad` cannot fix it: that pad is derived for a row step of 1, which is the read path.

### `_KOUTER_PAD`

The K-outer row stride must **not** be a multiple of the 32-dword LDS bank period, or the transpose read degenerates. The row-walking lane term differs per regime but the condition does not: on wave64 it is `((l % 16) // 4)`, four row-groups; on wave32 it is `(l % 8)`, eight. Either contributes zero bank spread whenever `(stride_elems * 2 / 4) % 32 == 0`. A pad of 8 makes a 64-wide tile 36 dwords (`36 % 32 == 4`), spreading the row-groups across banks (`0, 4, 8, 12` on wave64; `0, 4, ..., 28` on wave32), and keeps rows 16-byte aligned for the `b128` store side.

The two directions carry the constant differently. dgrad fixes it at 8 as a module constant shared by the builder and `is_valid_dgrad_spec` so the charged and allocated shapes cannot drift (mirrored as `ROCKE_DGRAD_KOUTER_PAD`). wgrad derives it per build (`_kouter_pad`) as 0 on the wave64 async path and 8 otherwise: the gfx9 direct global→LDS load (`buffer_load_lds`) deposits packed lane-contiguous bytes and cannot skip a row pad. The gfx1250 async copy (`global_load_async_to_lds`) writes a per-lane LDS address, so the wave32 async path keeps the pad of 8. That is not free on the read side — a pad of 0 puts the row stride back at a whole multiple of the bank period, which is the degenerate case above, so the async leg gives up exactly the bank spread K-outer was introduced to obtain. `async_dma` trades read-side bank spread for the write-side and prefetch win of the direct path, which is why it is a swept axis rather than a deduced one.

### Fragment Length Is Per-Atom

`n` in `_tr_frag` is the per-lane operand length — `op.a_frag_len` for the A fragment, `op.b_frag_len` for B — not a constant: on wave64 it is 8 for `32x32x16` and the MFMA `16x16x32`, 4 for `16x16x16` and `32x32x8`; on wave32 the WMMA `16x16x32` carries 16. It sets the k-stride between lane groups (`k = (l // MN)*n .. +n-1`). Hardcoding it at 8 made the `16x16x16` atom read k rows 8..27 of a 16-row tile — past the end — returning garbage. Both directions reject a fragment length that is not a multiple of the width the transpose read returns per lane — 4 for `ds_read_tr16_b64` (wave64), 8 for `ds_load_tr16_b128` (wave32) — since a non-multiple builds the fragment from an empty or truncated `parts` list. dgrad checks its single flipped operand (`b_per_lane`); wgrad flips both and checks `a_per_lane` and `b_per_lane`.

### Which Operands Flip

- **wgrad — both A and B.** Neither operand has a stride-1 reduction axis: dY is contiguous in `k_out` and X in inner `C`, both of which are the GEMM free axis for their side. Both paid the scatter, so both tiles flip.
- **dgrad — B only.** A (dY, NHWK) already has a stride-1 reduction axis (`k_out` innermost in `k_dg`), so its loader is already `vector_axis="col"` with one wide `smem_store_vN`, and its M-outer fragment read is already conflict-free via `lds_k_pad`. Flipping A would put the global vector along `m = (n, hi, wi)`, stride `K` in NHWK, destroying coalescing for zero write-side gain. B (W, KYXC) is the sole scatter: `c`, the GEMM free axis, is stride-1, forcing `axis_b="row"`.

### K-Outer Selection

Selection is a pure function of arch/dtype/atom and lives in one place per direction. There is no CLI flag and no env override; the deducers are keyword-only:

```python
WgradConvSpec.default_lds_k_outer(
    *, arch, dtype_a, dtype_b, warp_tile_m, warp_tile_n, wave_size=64
) -> bool

DgradConvSpec.default_lds_k_outer(
    *, arch, dtype_b, warp_tile_n, cpg, wave_size=64, pipeline="mem"
) -> bool
```

The dgrad deducer additionally takes `pipeline` and returns `False` for `pipeline == "wavelet"`: the wavelet loader does not implement the K-outer tile (the `validate()` gate rejects the pair), so the predicate keeps that combination off the sweep. A caller that omits the keyword gets the `"mem"` default and so never sees the exclusion — wavelet callers must pass their own pipeline.

Both predicates are the single selection point for the sweep driver `library/benchmarks/common/benchmark_implicit_gemm_conv.py`, so no caller keeps its own copy. (The grouped-convolution dispatcher, `library/dispatch/grouped_convolution.py`, registers fixed lists of forward, dgrad and (gfx950) wgrad AOT instances whose names already record `lds_k_outer`; it derives no layout itself.)

The dgrad predicate is deliberately **asymmetric** — it keys on `dtype_b` / `warp_tile_n` only, never their A-side counterparts, because only B flips; copying wgrad's symmetric predicate would over-reject dgrad specs whose A side differs. It additionally carries `cpg`: the saving is proportional to the B load width, which collapses to 1 on an odd channel run. There `axis_b` is already `"col"`, there is no scatter to remove, and K-outer would be a small pure regression.

The `lds_k_outer` field itself still defaults to `False` on both specs, so existing goldens are unmoved.

### K-Outer Gating

The transpose read exists in two regimes -- `ds_read_tr16_b64` on gfx950 (wave64 MFMA, 4 elements per lane) and `ds_load_tr16_b128` on gfx1250 (wave32 WMMA, 8 per lane) -- so the field is gated in `validate()` plus the arch-aware `is_valid_*_spec`. `_LDS_K_OUTER_ARCH_WAVE` pins each arch to its wave size, since the lane mapping is derived per wave size. The two gates differ, in the same asymmetry as the deducers:

```text
wgrad (WgradConvSpec.validate + is_valid_wgrad_spec):
  arch in _LDS_K_OUTER_ARCH_WAVE  # {"gfx950": 64, "gfx1250": 32}
  wave_size == _LDS_K_OUTER_ARCH_WAVE[arch]
  dtype_a and dtype_b in (bf16, fp16)
  wave64: warp_tile_m and warp_tile_n in (16, 32)
  wave32: warp_tile (m, n, k) == (16, 16, 32)   # the only WMMA atom
  lds_k_pad is None            # rejected, not ignored
  async_dma implies lds_k_outer

dgrad (DgradConvSpec.validate + is_valid_dgrad_spec):
  arch in _LDS_K_OUTER_ARCH_WAVE  # {"gfx950": 64, "gfx1250": 32}
  wave_size == _LDS_K_OUTER_ARCH_WAVE[arch]
  dtype_b in (bf16, fp16)      # A keeps the ordinary _emit_smem_load
  wave64: warp_tile_n in (16, 32)
  wave32: (warp_tile_n, warp_tile_k) == (16, 32)  # the only WMMA atom
  lds_layout is None           # rejected, not ignored
  async_dma is False
  pipeline != "wavelet"        # rejected, not ignored
```

The deducers mirror the arch/dtype/atom/wave half of each gate; the dgrad deducer adds `cpg % 2 == 0`, and neither deducer tests `family` (the arch/wave pair already implies it — `gfx950` is wave64 MFMA, `gfx1250` wave32 WMMA). The arch check lives only in `is_valid_*_spec` — `validate()` has no arch to check against — which is the whole point of the split: without it an older target builds cleanly and emits an instruction the assembler rejects far from the cause.

On the dgrad path the two rejections have different reasons. `lds_layout` is rejected because the B shape is computed straight from `(block_k, block_n + _KOUTER_PAD)` and never consults the layout object, so honouring an explicit one would be a silent lie. `async_dma` is rejected because the tilde builder has no direct global→LDS path at all.

**gfx1250 (wave32 WMMA).** Supported as a second regime. The IR op is shared and
`core/isa/backend.py` selects `ds_load_tr16_b128` (`.v8bf16` / `.v8f16`), so no new
primitive was needed; what differs is the lane mapping. The read returns 8 per
lane, so gfx1250's 16-element fragment is two reads. `_tr_frag` branches on
`spec.wave_size`; the wave32 regime admits only the `16x16x32` atom.

The distinction that matters is between the layout a lane must **end up holding**
and the address it must **supply**. The result layout is the documented WMMA B
one: lane `l` holds column `l % 16` and K-half `l // 16`. But
`ds_load_tr16_b128` transposes an 8x8 element block *within each group of 8
lanes* -- the 8 lanes of a group each read 8 contiguous elements, and lane `j` of
the group receives element `j` from all 8 of those runs. So the group addresses
the 8-column block containing its target column, and each lane supplies a
different **K row** of that block rather than its own column:

```
col  = mn_base + ((l % 16) // 8) * 8
row0 = k_base  + (l // 16) * n + (l % 8)     # read r at row0 + 8*r
```

Addressing it as though the instruction returned a straight run of `n` K values
at the lane's own column (`col = mn_base + l % 16`, `row0 = k_base + (l // 16) * n`)
reads a transposed operand. That form was byte-identical across both engines and
still numerically wrong -- two engines agreeing on the same wrong formula is
still wrong.

gfx950's `((l % 16) // 4)` and `(l % 4) * 4` terms come from the different
grouping of `ds_read_b64_tr_b16` under 64 lanes.

**Verified on gfx1250 hardware**: the K-outer path is bitwise identical to the
M-outer default for dgrad, and matches the fp32 reference for wgrad.

### Backward Knob Changes

- `pipeline="basic"`: now uses a bounded runtime `scf.for` K-loop (load → sync → MFMA → sync per tile), identical to the `"mem"` path. No K-trip-count limit. dgrad has no `basic` branch.
- `prefetch_global_regs` (wgrad and forward, MFMA only; one loop, `emit_prefetch_global_regs_kloop` in Python and `rocke_conv_emit_kloop_prefetch_global_regs` in C++) is the register-prefetch form of the plain single-buffer synchronous K loop shared by `mem`/`compv3`/`compv4`/`basic`. A prologue issues tile `k_lo`'s global reads into VGPRs (`CoalescedTileLoader.load_global`). Each iteration writes the carried tile to LDS (`store_lds`), publishes it with an LDS-only barrier (`sync_lds_only`: `lgkmcnt(0)` + `s_barrier`), issues tile k+1's reads, runs tile k's MFMAs and closes with a second LDS-only barrier, so the global reads stay in flight under the MFMAs instead of being drained at every barrier. The reads of the last iteration lie past the slice and are never stored. It is rejected with `async_dma`, `unroll_k`, `prefetch_addr`, stream-K and on WMMA, and when a tile needs more than 32 global loads per thread per operand (each one is a carried loop value; both engines share the limit), and tags the kernel name `pgr` (identity field `prefetch_global_regs`, out of the hash while False). It is a different loop from `register_prefetch` (tag `rpf`), which only applies to compv3 with `prefetch_addr` and carries the load offsets. On gfx950 the AOT grid builds it next to the plain loop of the 8/8-wide kernels on the `CACHE_WGRAD_PREFETCH_GLOBAL_REGS_GEOMETRIES` cover (cshuffle epilogue with `split_k` 1 or the atomic split, and two-stage split-K). On the forward kernel (`ImplicitGemmConvSpec.prefetch_global_regs`) it is rejected with `async_dma`, `unroll_k`, the `wavelet` pipeline, an A load override and on WMMA, under the same 32-loads limit, and is admitted with split-K, `group_merge`, either epilogue and any `lds_k_pad`; on gfx950 (fp16 / bf16) the AOT grid builds it next to the plain loop of the 8/8/8 cshuffle `mem`/`compv3`/`compv4` kernels on the `CACHE_FWD_PREFETCH_GLOBAL_REGS_GEOMETRIES` cover.
- Forward patch embedding (`ImplicitGemmConvSpec.patch`, tag `patch`; `is_fwd_patch_problem`: ungrouped 2-D, no padding or dilation, `X == 1`, `sH >= Y` after the width fold) drops the bounds test and reads a filter row as `C` contiguous elements; `dtl` (gfx950, patch only, `mem`) is its two-stage 16-byte DRAM-to-LDS DMA K loop. `lds_k_pad=16` (tag `kp16`) is the wider K-row pad for `tile_k = 64`. Backward data has the same `patch` / `dtl` (K-outer patch GEMM) plus split-K with the cshuffle epilogue, and `prefetch_global_regs` on the `uniform_k_decode` loop (which also peels a ragged single-tap tail, e.g. 1x1); details in `README_conv_implicit_gemm_dgrad.md`. gfx950 fp16 / bf16 AOT covers: `CACHE_FWD_PATCH_*`, `CACHE_FWD_WIDE_LDS_K_PAD_*`, `CACHE_DGRAD_VARIANT_*`, `CACHE_DGRAD_PATCH_*`.
- `rocke_implicit_gemm_conv_spec_t` and `rocke_dgrad_conv_spec_t` gained `dtl` at their end; earlier field offsets are unchanged. The binary ABI number and its history are in `rocke/abi.h`.
- `DgradConvSpec.prefetch_global_regs` (dgrad, MFMA only) runs the same loop on the dgrad's `uniform_k_decode` K loop. `_pgr_conflict` rejects it without `uniform_k_decode`, with `async_dma`, `unroll_k`, the `wavelet` pipeline, `tap_outer_k` or `dy_halo`, and a non-bool value is refused in `__post_init__`. It tags `pgr`. On gfx950 the AOT grid builds a twin of each plain-loop dgrad kernel with it (and with the 16-element A row pad); the gfx950 dgrad packaging holds the field at False, so no packaged instance carries one.
- `reg_transpose` (wgrad, WMMA only) fills the M-outer A / B tiles with `RegTransposeTileLoader`: each thread reads micro-tiles of 8 K positions x `v` free-axis elements with `v`-wide global loads, regroups them with byte permutes and writes one 16-byte LDS store per free-axis row instead of one 16-bit store per element. The LDS tile and the fragment reads are those of the default M-outer path. `v` comes from `wgrad_reg_transpose_vecs` (an explicit `vector_size_a` / `vector_size_b` is exact; a width the tile cannot be split into is rejected). Rejected with `lds_k_outer`, `async_dma`, `prefetch_addr`, `prefetch_global_regs` and non-16-bit A/B; tags `regt`.
- `regt_prefetch` (wgrad, `reg_transpose` only, gfx12 RDNA only) is the register-prefetch K loop of the register-transpose loaders: a prologue stores tile `k_lo`; each step reads tile k+1 into registers (`RegTransposeTileLoader.load_global`, masked past the slice end), runs tile k's MMAs out of LDS, then stores the prefetched tile (`store_lds`) between two barriers. Mode 3, the only mode built, uses LDS-only barriers (`lds_barrier_keep_vmem`: on gfx12 RDNA the wait-count pass may drain every counter in front of an `s_barrier` it emits (compiler-dependent), so the helper emits `s_wait_dscnt 0` plus the split barrier as inline asm), pins the reads ahead of the MMAs with `sched_barrier(0)` and issues the reads of a partially loading tile in their own branch (`guard=True`) so they are not sunk behind the MMAs. Modes 1 / 2 / 4 are not built. Rejected with `unroll_k` and stream-K; tags `rtp<N>` (identity field `regt_prefetch`, out of the hash at 0).
- `regt_addr_step` (wgrad, `reg_transpose` only) passes run descriptors to the register-transpose loaders: a micro-tile's 8 K columns are consecutive output positions, so the `k_wg -> (n, ho, wo)` magic decode runs once per micro-tile and the other 7 columns add 1 to `wo` (one embed and a bounds check each) on non-merged dY / X descriptors. A wave-uniform `scf_if_else` on `Wo % 8 == 0 && k_lo % 8 == 0` takes the per-column decode otherwise, so every problem stays correct. 2-D, the plain regt K loop and `regt_prefetch=3` only (not stream-K); tags `ras`.
- `wmma_atomic_pair` (wgrad, WMMA split-K atomic epilogue, fp16 / bf16 dW): every slot of a lane's C fragment shares one column and the adjacent column lives in lane `l ^ 1`, so for each slot pair `(i, i + 1)` a lane packs its two values into one dword and swaps it with lane `l ^ 1` (`warp_shuffle_xor_dpp(1)`). The even-column lane then stores row `i` and the odd-column lane row `i + 1`, each as one full `<2 x dtype>` atomic at the even column: half the atomics, and no two lanes of one atomic instruction hit the same dword. Rows come from `op.dst_layout()`. Needs `split_k > 1` (not two-stage, not stream-K), wave32 and the `default` epilogue; tags `apr`.
- `x_run` (wgrad) lets the X free-axis vector span the (x, c) run of one filter row (`b_run = X * cpg`) instead of one channel run: for an ungrouped 2-D problem with `pW == 0` and `dW == 1` the `X * cpg` elements of a fixed (k, y) are contiguous in NHWC, so small-C stems get wide X loads. The run feeds the B width of the synchronous loaders, the register-transpose width chooser and the `vector_size_b` check; nothing else in the IR changes. The problem conditions are checked by `is_valid_wgrad_spec` and, at launch, by `identity_supports_problem` (the run is a capability field of the identity). Refused with `async_dma`, `lds_k_outer`, `group_merge`, stream-K and 3-D; tags `xrun`.
- The packed 16-bit split-K atomic (wgrad, cshuffle epilogue) stores `vector_size_c` elements per thread from the LDS-staged tile, one `<2 x dtype>` atomic per pair. On gfx950 the AOT grid builds these kernels at `vector_size_c` = 2 (`CACHE_WGRAD_ATOMIC_VEC_C`): one pair per lane, so a wave's atomics cover consecutive dwords of a dW row instead of a 16-byte run per lane. Other arches keep dW at the X width.
- dgrad split-K (`split_k` > 1, MFMA; the degree is baked, tag `sk<N>`, grid z = `split_k`) with the cshuffle epilogue stages the tile in LDS as the plain cshuffle store does and atomic-adds it into dX through the tilde address function (`CShuffleEpilogue.atomic_store(addr_fn=...)`; C++ `rocke_cshuffle_epilogue_atomic_store_addr`): scalar f32 atomics for an fp32 dX, one `<2 x dtype>` atomic per pair for fp16 / bf16, so the store width the epilogue picks must be even (`_dgrad_split_k_cshuffle_store_vec`, refused by the validator otherwise). The default epilogue keeps the per-fragment atomic epilogue. dX must be zeroed before every launch. On gfx950 the AOT grid builds one split-K copy, at dX width 2, of each 8/8 cshuffle tilde kernel on the `CACHE_DGRAD_SPLIT_K_GEOMETRIES` cover (nine `mem` kernels up to 64 x 128 tiles at degree 8 or 16, `_dgrad_split_ks`), for the small-M, deep-K problems a single K pass leaves most CUs idle on; `benchmark_implicit_gemm_conv --run-from-cache` zeroes dX before each launch of one. They are cache-served only: the packaged backward-data catalog does not include them.
- `async_dma` is a swept axis on the wgrad sweep driver, not a run-level flag. Unlike `lds_k_outer` it is not deducible from `(arch, spec)`: it removes the register staging of the tile, but it also forces the K-outer row pad to 0 and coarsens the load-width ladder to the widths the intrinsic accepts, and both terms are functions of tile width and channel run, which are themselves sweep axes.
- WMMA wgrad (gfx1250): `async_dma` is a ping-pong over `global_load_async_to_lds` (`CoalescedTileLoader.load_async_to_lds`, one barrier per tile, drained by `s_wait_asynccnt`). It reuses the synchronous K-outer loaders' slot partition, needs `lds_k_outer` and a 4-, 8- or 16-byte chunk on both operands, and ANDs the buffer-range check (`byte offset < num_bytes`, unsigned as the resource compares it) into each chunk's `valid`, zero-filling failing chunks with an LDS store of the tile's element type. `epilogue="cshuffle"` is admitted on WMMA too: both cshuffle epilogues (direct store and split-K atomic) read the WMMA fragment through `CShuffleEpilogue.from_grid_op`. Two-stage (f32 workspace) split-K runs on gfx1250 as well: the Stage 1 scratch epilogue decodes the WMMA fragment through `op.dst_layout()` (`wgrad_two_stage_available` needs the arch's float global atomics on wave32). `pipeline` stays `mem`; `unroll_k`, `prefetch_addr` and `chiplet_swizzle` stay rejected on WMMA.
- No K loop is unrolled at build time any more: `async_dma` runs `SoftwarePipeline.run_ping_pong_dynamic` and `unroll_k` a hand-rolled 2x ping-pong, both over the runtime extent, so the former `_MAX_UNROLLED_K_ITERS` / `ROCKE_MAX_UNROLLED_K_ITERS` cap is gone.
- wgrad `split_k`: `1` = no split (direct store); any value `> 1` builds the one split-K kernel (name tag `spk`), whose degree is the `ks_count` / `ks` kernargs chosen at launch. There is no `split_k=0` "runtime degree" encoding.
- Removed: the `--lds-k-outer`, `--lds-k-pad` and `--dtype-d` CLI flags and the `ROCKE_WGRAD_LDS_K_OUTER` env override. All replaced by deduction or dropped.

## Direct Grouped Convolution

Source: `library/kernels/common/conv_direct_grouped.py`.

These are specialized kernels for grouped direct convolution bake-off cases (`cpg=kpg in {16, 4}`), not generic implicit-GEMM conv.

### `DirectConvProblem`

Verified from `library/kernels/common/conv_direct_grouped.py`:

```python
@dataclass(frozen=True)
class DirectConvProblem:
    N: int
    H: int           # input height
    W: int           # input width
    groups: int
    cpg: int         # channels per group
    kpg: int         # filters per group (= cpg in bake-off)
    KH: int = 3      # kernel height (not R)
    KW: int = 3      # kernel width  (not S)
    PAD: int = 1
    stride: int = 1
```

Derived output spatial properties (read-only):

```python
Ho = (H + 2*PAD - KH) // stride + 1
Wo = (W + 2*PAD - KW) // stride + 1
```

`flops` is computed from `Ho × Wo` (output positions), not `H × W`, so stride > 1
reports correctly.

Note this layout is different from `ConvProblem`:

- `H`/`W` are input spatial; `Ho`/`Wo` are derived output spatial;
- `KH`/`KW` not `R`/`S`;
- single `PAD` and `stride` ints (no separate `pH`/`pW`/`sH`/`sW`);
- dilation is `dil_h`/`dil_w` (default 1; `Ho`/`Wo` use the dilated extent
  `(KH-1)*dil_h + 1`). `direct_nongrouped`, `direct_fwd_wmma`,
  `direct_fwd_tapouter_wmma` and `direct_dgrad_wmma` compute a dilated
  convolution; every other variant rejects one (`dilation_reason`).

### 16c Kernel

`DirectConv16cSpec` / `build_direct_conv_16c`.

Contract:

```text
cpg = 16, kpg = 16
A NHWC, B KYXC (grouped), D NHWK
```

Grid:

```text
grid_x = ceil_div(W, block_q)
grid_y = groups / block_groups
grid_z = N
```

Workgroup: `block_groups * 64` threads, one wave per group.

Algorithm:

```text
1. Identify (n, group_block, w_tile_block) from block IDs.
2. Each wave owns one group's worth of channels.
3. Preload or stream weights for that group.
4. Maintain a circular accumulator pipeline of depth KH over output H rows.
5. For each input/filter row:
   a. Load needed input row/window into LDS slabs.
   b. Apply H/W padding predicates through TensorDescriptor with pad().
   c. Read input + weight fragments.
   d. If fold_k32 is True:
        combine S=0 and S=1 into mfma_f32_16x16x32_f16,
        handle residual S=2 with K=16 mfma_f32_16x16x16_f16.
      Else use 16x16x16 for each S.
6. When an output row is complete:
   a. Vector-store each lane's contiguous 4 output channels via buffer_store_vN_f16.
   b. Reset that circular accumulator slot unconditionally.
```

Key levers (per `optimization/runbook_compliance.md`):

- wide direct epilogue (1 `buffer_store_dwordx2` per lane = 4 halves) -- the
  largest of the three;
- K=32 MFMA fold;
- `BLOCK_GROUPS=4` -- a small increment on top of the other two.

Measured numbers are not recorded here; see `platform/AGENTS.md` "Compliance".

### 4c Kernel

`DirectConv4cSpec` / `build_direct_conv_4c`.

Contract:

```text
cpg = 4, kpg = 4
```

Uses `mfma_f32_4x4x4_f16` (fp16) or `mfma_f32_4x4x4_bf16` (bf16, the CDNA2+
`_1k` intrinsic, selectable on gfx942 and gfx950): one wave computes 16
independent 4x4x4 matmuls indexed by `batch = lane / 4`. The kernel name carries
a `bf16` flag for bf16 I/O.

Algorithm:

```text
1. Pack multiple groups across the 16 wave batches.
2. For each output coordinate assigned to the wave:
   - Load needed input vectors with padding masks (no LDS row pipeline).
   - Load 4-channel weights.
   - Issue mfma_f32_4x4x4_{f16,bf16}.
3. Accumulate across KH*KW.
4. Vector-store the 4 output channels as one contiguous buffer_store_vN_{f16,bf16}.
```

Levers:

- vec2-dword epilogue (1 store/lane, 4 halves fused).

This path avoids the implicit-GEMM LDS machinery because the channel group is tiny and direct vectorization is cleaner.

#### 4c dgrad (`make_dgrad_4c_spec`, AOT variant `direct_grouped_dgrad_4c`)

Stride-1 dgrad with `cpg = kpg = 4` and a "same"-padded 1x1 or 3x3 filter runs
the 4c kernel as a *forward* kernel over the transposed problem
(`dgrad_4c_transposed_problem`: `dX = conv(dY, W_T)`), launched with the
forward direct ABI over that problem. Knobs (all default off, so a forward 4c
spec is unchanged):

- `dgrad_fused_weights`: `B` is the original weight; the prologue gathers each
  lane's flipped, k<->c transposed fragment (four scalar loads per tap), so
  there is no weight pre-pass or workspace.
- `dgrad_weights_lds` (with fused weights; needs `ds_read_b64_tr_b16`,
  gfx950): the workgroup's W slice is copied to LDS with 16-byte loads and each
  tap's fragment is one transpose read. Bounded by `DCONV4C_MAX_WL_PASSES`.
- `stage_rows` / `waves_q` (with LDS weights; `block_q == 4 * waves_q`): once
  per input row the workgroup copies its row (`block_q + KW - 1` columns of
  `block_groups * cpg` channels) into a double-buffered, padded LDS row, one
  row ahead through registers, and every wave reads its B fragments with
  `ds_read_b64`. The rows stream through a runtime `scf.for` from `PAD` to
  `p_Hi + KH - 1`, unrolled `lcm(KH, 2)` rows so the buffer parity and the
  accumulator slots stay build-time constants; rows outside the image load
  zeros through the out-of-range sentinel and drop their stores, and the row
  and pixel offsets come from the stride kernargs. Bounded by
  `DCONV4C_MAX_ROW_PASSES`, `DCONV4C_MAX_THREADS` and the target's LDS.

The kernel name carries `fw` / `fwl` / `sr<waves_q>`. The AOT cache builds the
policy image (`block_q` 4/8/16, `block_groups` 16/32/64, gathered, LDS-staged
and row-staged weights) for both dtypes; `plan_for` emits one forward-ABI
launch with the buffers `(dy, w, dx)`.

Not dispatched yet (the grouped-convolution dispatcher is being reworked
separately); `benchmark_direct_conv --run-from-cache <cache> --direction dgrad
--variants direct_grouped_dgrad_4c --verify` runs the cached binaries on a
shape. Scope: `cpg = kpg = 4`, a "same" 1x1/3x3 filter and
`groups % 16 == 0`. The row-staged kernel (`dgrad_weights_lds` +
`stage_rows`) pays on larger grids and taller images; on small grids the
fused generic kernel (next section), which tiles H, or implicit GEMM is the
better choice. Case studies:
[`dgrad_4c_bf16_case_study.md`](../../../builders/gfx950/conv_dgrad/dgrad_4c_bf16_case_study.md),
[`dgrad_fused_weights_case_study.md`](../../../builders/gfx950/conv_dgrad/dgrad_fused_weights_case_study.md).

### Generic Kernel dgrad: fused weights (`DirectConvSpec`, AOT variant `direct_grouped_dgrad_fused`)

The generic `DirectConvSpec` row stream (any `cpg` that is a multiple of 4,
`mfma_f32_16x16x16`, or `16x16x32` with `fold_k32`) also computes stride-1
dgrad as a *forward* kernel over the transposed problem
(`make_dgrad_fprop_spec`: `cpg' = kpg`, `kpg' = cpg`, `PAD' = KH-1-PAD`),
launched with the forward direct ABI over that problem. The MFMA dgrad
pipeline (`direct_grouped_dgrad_mfma`) runs it after a weight pre-pass; these
knobs make it a single kernel (all default off, so every existing generic
kernel is unchanged):

- `preload_weights` (`waves_k == 1`): every weight fragment is loaded once in
  the prologue and kept in registers for the whole row loop. Bounded by
  `PRELOAD_WEIGHT_VGPR_BUDGET`; `preload_weight_vgprs` counts the fragments at
  storage width, so an fp32 / tf32 preload needs twice the VGPRs of the
  16-bit one.
- `dgrad_fused_weights`: `B` is the original weight `W[groups*cpg', KH, KW,
  kpg']` (transposed-problem terms); the prologue gathers each fragment with
  flipped taps and k<->c transposed addressing, so there is no pre-pass and no
  workspace. Every weight stride is a product of the baked `KH`, `KW` and
  `kpg`. Implies the preload; bounded by `PRELOAD_WEIGHT_VGPR_BUDGET`
  (`preload_weight_vgprs`).
- `dgrad_weights_lds` (needs `ds_read_b64_tr_b16`, gfx950): the workgroup's
  raw `W` slice is copied to LDS with 16-byte loads and each fragment is one
  (two with `fold_k32`) transpose read; the slice shares an LDS pool slot with
  the first row buffer (`direct_conv_lds_bytes`). Bounded by
  `DGRAD_WEIGHTS_LDS_BUDGET`.
- `waves_per_eu`: the `amdgpu-waves-per-eu` hint.
- `row_guard` (preloaded weights): the row loop is unrolled over a tile of
  `block_h` output rows (`block_h > 0` is mandatory: the image height is a
  kernarg), so a tile taller than the image -- a "whole image" pick mapped to
  a cached tile height (`dgrad_fused_block_h`) -- would multiply zeros for
  every input row past `p_Hi`. With `row_guard` each such row's MFMAs run in a
  block-uniform one-trip loop carrying the accumulators it touches; its LDS
  staging, barrier and flush are unchanged.

Row-stream knobs (also default off; like the knobs above, mirrored field for
field by the C++ engine's `rocke_build_direct_conv` and byte-identity gated):

- `prefetch_rows` (0..3): input row `y + prefetch_rows` is loaded into
  registers while row `y` is computed and published to LDS at the end of row
  `y + prefetch_rows - 1`; 0 and 1 are the one-row-ahead schedule.
- `lds_only_sync`: the row barrier drains LDS only, so prefetched loads and
  the row's output stores stay in flight across it.
- `waves_m` (preloaded or fused weights): waves per group along the output
  M-tiles; each keeps only its share of the weights and accumulators
  (`preload_weight_vgprs` divides accordingly) and all share the staged row.
- `lds_pad` (multiple of 8): extra elements per staged input column, so the
  16 q-lanes of a fragment read spread over the LDS banks.
- `stage_out` (`kpg % 16 == 0`): each finished output row goes through a
  double-buffered LDS tile and is stored with 8-element lanes (one 16-byte
  store at 16-bit storage, two at fp32) over the workgroup's contiguous
  channel span; the offsets come from the output stride kernargs. fp32 / tf32
  keeps the accumulators unrounded in the tile.
- `xcd_tiles` (gfx950 only): the launch-order workgroup id is remapped with
  `chiplet_transform_chunked_runtime` so the `q_tiles * group_tiles`
  workgroups of one image row band run on one XCD; the grid and the chunk are
  computed from the kernargs, only the XCD count is baked. It needs at least
  `XCD_TILES_MIN_ROW_BANDS` row bands (`N * ceil(H / block_h)`), a
  `validate()` rule that `plan_for` re-checks on the real problem.
- `row_exit`: the workgroup leaves once the next output row to flush is past
  `p_Hi` (one block-uniform scalar check per row from the first flush on),
  so a tile taller than the image skips every dead row -- loads, staging,
  barriers and masked flushes -- where `row_guard` only skips their MFMAs.

`direct_conv_lds_bytes` accounts for the column pad and the output tiles, all
at storage width (2 bytes per element for fp16 / bf16, 4 for fp32 / tf32);
`direct_conv_grid` is the launch grid.

The kernel name carries `pw` / `fw` / `fwl` / `we<n>` / `pf<n>` / `lso` /
`wm<n>` / `xc` / `lp<n>` / `so` / `rg` / `rx`.
`direct_dgrad_spec_for_problem` (kernel-level helper, not the dispatch policy)
returns the 4c spec for `cpg = kpg = 4` and this spec otherwise
(`is_valid_dgrad_fused_problem`: stride 1, "same"-padded square filter, both
channel counts multiples of 4); `direct_dgrad_launch` / `build_direct_dgrad`
launch and build it.

The AOT cache variant `direct_grouped_dgrad_fused` covers 1x1/3x3/5x5/7x7
"same"-padded filters at stride 1 with `cpg`, `kpg` in 4..32 (in steps of 4,
`cpg != kpg` included; 5x5/7x7 only where the fused weights fit the register
budget) and carries the image of the generic direct dgrad policy rather than a
product: `block_q` 16 (32 on 4/8-row tiles with wide channel groups),
`block_groups` up to the per-channel rule (1 from 32 channels, 2 from 16, else
4; halved for 5x5/7x7), tiles of 4/8/16/32 rows (4/8 for 5x5/7x7), every tile
with the row guard, `fold_k32` where `kpg % 32 == 0` and the target has the
atom, LDS-staged weights where valid (gathered otherwise) and `waves_per_eu=4`
on the 16-wide-atom forms with a small weight footprint. On gfx950 square
channel groups on 16-column strips (where `waves_m = 2` is not valid) also get
the policy's row-stream stack: `prefetch_rows=2`, `lds_only_sync`,
`xcd_tiles` and the (`lds_pad`, `stage_out`) pairs the policy chooses among
(padded and staged, padded, neither). The 16- and 32-row tiles, which the
policy reaches only through whole-image picks, also carry `row_exit`.
`plan_for` emits one forward-ABI launch with the buffers `(dy, w, dx)`.

Not dispatched yet (the grouped-convolution dispatcher is being reworked
separately); `benchmark_direct_conv --run-from-cache <cache> --direction dgrad
--variants direct_grouped_dgrad_fused --verify` runs the cached binaries on a
shape. The cache-scope rules of the knob image are `_dgrad_fused_policy_reason`
in `library/kernels/conv/direct_aot_jobs.py`; the validator still accepts what
they skip, so a JIT sweep can try it. Strided problems, filters past 7x7,
channels past 32 and 5x5/7x7 pairs over `PRELOAD_WEIGHT_VGPR_BUDGET` have no
fused binary. Case studies:
[`dgrad_fused_weights_case_study.md`](../../../builders/gfx950/conv_dgrad/dgrad_fused_weights_case_study.md),
[`grouped_generic_row_stream_case_study.md`](../../../builders/gfx950/conv_dgrad/grouped_generic_row_stream_case_study.md).

### Depthwise Kernel (`DirectDepthwiseSpec`)

`DirectDepthwiseSpec` / `build_direct_depthwise`. Scalar FMA, no MFMA. Each lane owns
one absolute channel for the full kernel.

```python
@dataclass(frozen=True)
class DirectDepthwiseSpec:
    problem: DirectConvProblem
    name: str = "direct_depthwise"
    block_w: int = 8       # output W positions per workgroup
    block_waves: int = 1
    wave_size: int = 64
    cpl: int = 1           # channels per lane: 1, 2 or 4
```

`cpl > 1` (channel packing) gives every lane `cpl` adjacent channels: input
rows load and output rows store as one `cpl`-wide vector per lane, and every
tap is `cpl / 2` packed `<2 x f32>` FMAs over channel pairs. `groups` must be a
multiple of `cpl`, `block_ch` grows by `cpl`, and the validator bounds the
packed weights (`cpl * KH * KW <= 200`) and accumulator slots
(`cpl * block_w * KH <= 192`). The kernel name gains `cpl{N}`. Both engines
build it (`conv_direct_grouped_build_depthwise_packed.cpp`); the AOT grid
emits the cpl knobs for wave32 targets only.

Constraints (Python `is_valid_depthwise_spec` / C++ `rocke_direct_depthwise_is_valid_spec`):

- `cpg == kpg == 1`
- No divisibility requirement on `groups` — partial channel tiles are
  handled by `ch_in_range = ch < groups` predicate on loads and stores.
- `stride >= 1` supported; output uses `D[N, Ho, Wo, total_k]`.

Grid: `(ceil(W / block_w), ceil(groups / block_ch), N)` where
`block_ch = block_waves * wave_size`.

H-loop: the input height is a kernel argument (AOT), so the rows stream
through a runtime `scf_for_iter` that takes `KH` input rows per iteration with
`KH × block_w` loop-carried f32 accumulators; there is no build-time-unrolled
form, since it would bake the height into the trip count.

Flush condition:

```text
p_flush_val = y - (KH - 1)
if 0 <= p_flush_val < H and p_flush_val % stride == 0:
    ho_row = p_flush_val // stride
    if ho_row < Ho:          # bounds guard added for stride > 1
        store to D[n, ho_row, w_out, ch]
```

### Depthwise Spatial Kernel (`DirectDepthwiseSpatialSpec`)

`DirectDepthwiseSpatialSpec` / `build_direct_depthwise_spatial`. For small group
counts (`groups <= wave_size`); maps both channel and output W-position onto a
single wavefront.

```python
@dataclass(frozen=True)
class DirectDepthwiseSpatialSpec:
    problem: DirectConvProblem
    name: str = "direct_depthwise_spatial"
    block_waves: int = 1
    wave_size: int = 64
    dot2: bool = False      # 16-bit fdot2 tap pairs (gfx950 only; tag _dot2)
```

Thread layout within each wavefront:

```text
ch        = tid % groups          # which channel this thread owns
w_in_wave = tid // groups         # W-position offset within the wave
n_w_per_wave = wave_size // groups
block_w   = block_waves * n_w_per_wave
```

Thread utilisation: `floor(wave_size/groups) * groups / wave_size`. For
`groups=3, wave_size=64`: 63/64 = 98.4%.

Constraints (`is_valid_depthwise_spatial_spec`):

- `cpg == kpg == 1`
- `groups <= wave_size`
- `n_w_per_wave > 0` (i.e. `groups < wave_size`)
- `dot2=True`: 16-bit storage (`fp16`/`bf16`) and `arch in DW_DGRAD_WIN_DOT2_ARCHES` (`gfx950`)

Grid: `(ceil(Wo / block_w), 1, N)` — no channel tile (all channels handled
within one wavefront via the spatial thread mapping).

Streams the input rows through the same runtime `scf_for_iter` as
`DirectDepthwiseSpec`, but accumulates over a single output W position
(no `block_w` outer loop). `stride >= 1` supported via `D[N, Ho, Wo, total_k]`.

Parity gate: configs 10 (stride=1, groups=3), 11 (stride=2, groups=3), and
371-376 (`dot2` builds and rejections) in
`library/tests/parity/conv_direct_grouped_emit.{c,py}`.

### Depthwise Tiled Kernel (`DirectDepthwiseTiledSpec`)

`DirectDepthwiseTiledSpec` / `build_direct_depthwise_tiled`. Output-stationary
depthwise forward for any group count and filters up to 31x31.

```python
@dataclass(frozen=True)
class DirectDepthwiseTiledSpec:
    problem: DirectConvProblem
    name: str = "direct_depthwise_tiled"
    block_w: int = 8        # output columns per block
    block_h: int = 4        # output rows per block
    block_waves: int = 1    # waves per block (64 channels each)
    unroll_rows: bool = False
    wave_size: int = 64
    dgrad: bool = False     # stride-1 depthwise dgrad, rotated filter (below)
    cpl: int = 1            # channels per lane: 1, 2 or 4 (see DirectDepthwiseSpec)
```

The row-streaming `DirectDepthwiseSpec` holds all `KH x KW` weights and `KH`
accumulator slots per column and unrolls `KH` rows per loop iteration: its
registers and loop body grow with `KH^2 * KW`, so past 11x11 it spills heavily
and compiles slowly. This kernel is linear in the filter width:

- a block owns a `block_h x block_w` output tile; the grid also splits the
  output rows: `(ceil(Wo/block_w), ceil(C/block_ch), N * ceil(Ho/block_h))`;
- a runtime loop walks the filter rows `r`, holding one weight row (the next
  one prefetched) and the input rows `ho*stride - PAD + r` of the tile;
- with stride 1, iteration `r+1` reads the rows of iteration `r` shifted by
  one, so `block_h - 1` rows are carried and one row is loaded per iteration;
  stride `s` splits the filter rows into `s` phases with a window each;
- `unroll_rows` unrolls the (baked) filter-row loop so the scheduler overlaps
  rows; the validator caps the unrolled body at `_DW_TILED_UNROLL_MAX_FMAS`.

Outputs are indexed directly, so it is not tied to "same" padding. Constraints
(`is_valid_depthwise_tiled_spec` / `rocke_direct_depthwise_tiled_is_valid_spec`):
`cpg == kpg == 1`, `KH, KW <= 32`, `stride <= KH`, no dilation, `Ho, Wo >= 1`,
and `live_regs = cpl * (block_h*block_w + block_h*n_cols + 2*KW) <= 256`
(`n_cols = (block_w-1)*stride + KW`); with `cpl > 1`, `groups` must be a
multiple of `cpl`. The register budget and the unroll cap
keep both rolled and unrolled configurations within a bounded register and
code-size footprint.

The sweeps skip a row-streaming config that would spill
(`depthwise_stream_register_reason`) and leave its shape to this kernel.

Parity gate: configs 57-62 in `library/tests/parity/conv_direct_grouped_emit.{c,py}`;
the wave32 configs 166-178 cover both depthwise forward kernels at wave size
32, including their channel-packed (`cpl` 2 and 4) forms.

**Rotated-filter dgrad mode (`dgrad=True`).** A stride-1 depthwise dgrad is the
forward correlation of dY with the filter rotated by 180 degrees, at padding
`KH-1-PAD` rows and `KW-1-PAD_W` columns. In this mode the kernel takes the
dgrad kernarg block, reads dY (`Ho x Wo`) and writes dX (`H x W`): the extents
and the A-side strides swap roles, the weight-row loads read row `KH-1-r`
reversed, and the epilogue addresses dX through its kernarg strides. The grid
tiles `H x W` (`out_hw`), and the kernel name gains the `dg` flag (and a
`p{PAD}x{PAD_W}` part when the two paddings differ). Only one
filter row is register-resident, so the mode takes filters up to
`_DW_TILED_DGRAD_MAX_K = 64` on a side, including non-square ones such as
51x5 / 5x51, and it accepts a per-axis padding
(`DirectConvProblem.pad_w`, -1 meaning `PAD`; `PAD_W` is the effective column
padding and `Wo` uses it; a `pad_w` below -1 is refused). It requires stride 1,
one channel per lane (`cpl = 1`), `PAD <= KH-1` and `PAD_W <= KW-1`; the forward mode refuses a problem whose `PAD_W != PAD`, and
`direct_spec_for_problem` refuses such a problem for every variant outside
`PER_AXIS_PAD_VARIANTS` (`kernels/conv/direct_variants.py`). AOT
variant `direct_depthwise_tiled_dgrad` (`DIRECT_WAVE_PARAMETRIC`): 13x13 to
31x31 and 51x5 / 5x51 at "same" padding, `DW_TILED_DGRAD_BLOCK_W` x
`DW_TILED_DGRAD_BLOCK_H`. Like `conv_direct_dgrad_wmma` it is served by the
direct-conv AOT cache; there is no dispatcher route. Both engines build it
(C++ `rocke_build_direct_depthwise_tiled` with `dgrad = true`); parity configs
186-190 and 197, and 191-193 and 198 are specs both engines reject (per-axis
padding on the forward mode, stride 2, a 65-row filter, `pad_w = -2`).

### Windowed Depthwise Dgrad Kernel (`DirectDepthwiseDgradWindowedSpec`)

`DirectDepthwiseDgradWindowedSpec` / `build_direct_depthwise_dgrad_windowed`
(C++ `rocke_build_direct_depthwise_dgrad_win`). Backward-data for depthwise
convolution (`cpg == kpg == 1`) at stride 1, any padding (rows are bounded by
`p_Ho`, columns by `p_Wo`). AOT cache variant `direct_depthwise_dgrad_win`;
not dispatched yet (the grouped-convolution dispatcher is being reworked
separately), so it is reached through the cache (`--run-from-cache`).

```python
@dataclass(frozen=True)
class DirectDepthwiseDgradWindowedSpec:
    problem: DirectConvProblem
    name: str = "direct_depthwise_dgrad_win"
    block_w: int = 8        # dX columns per block (VALU form)
    block_waves: int = 1
    ch_per_lane: int = 1    # 1/2/4/8 adjacent channels per lane (vector I/O)
    block_h: int = 8        # dX rows per block: a tile height, must be > 0
    dot2: bool = False      # tap pairs on arith.fdot2 (gfx950 only)
    mfma: bool = False      # Toeplitz form (groups % 8 == 0): MFMA (gfx950),
                            # wave32 WMMA at wave_size 32 (gfx1250)
    w_fold: int = 1         # mfma: images per 16x16 tile (1, 2, 4)
    prefetch_rows: int = 1  # mfma: dY rows in flight
    wave_size: int = 64
    fwd: bool = False       # mfma: rotated filter -- the forward pass
    out_stride: int = 1     # fwd: 2 keeps every 2nd row/col of the grid
    dense: bool = False     # mfma, wave64: dense 16-channel form (below)
    lds_swz: bool = False   # mfma: swizzled, unpadded LDS staging
    xcd_tiles: bool = False # mfma: XCD-contiguous tile order (gfx950)
    dma: bool = False       # dense lds_swz: dY rows by LDS-DMA copies
    wdma: bool = False      # dma: weights by LDS-DMA copies too
```

The filter, the padding and the dtype are baked (the kernel name carries
`r<KH>s<KW>p<PAD>` and `bf16`); N, H, W and the channel count are kernargs.
`block_h` is a build-time tile height: the rows of a tile are unrolled, the
image height is the `p_Hi` kernarg and rows past it are guarded at run time,
so there is no whole-image (`block_h = 0`) form.

gfx950 knobs of the Toeplitz MFMA form (all default off, a default spec emits
the same IR as before; both engines validate them with the same texts):

- `dense` (grouped form, wave64, `cpg` a multiple of `DW_WIN_DENSE_K` = 32):
  a wave owns `DW_WIN_DENSE_CH` = 16 channels and the filter taps are dense A
  fragments (one atom contracts 32 input channels of one tap), so no Toeplitz
  pass is padded. A forward over groups of 2 or 4 channels
  (`DW_WIN_FWD_SUB_GROUP_CH`) uses block-diagonal A fragments instead.
- `lds_swz`: unpadded 16-byte channel chunks, rotated per pixel, at a
  per-kernel image pitch (`_dw_win_swz_layout`), instead of the padded pixel
  row; the layout is chosen against the LDS bank model.
- `xcd_tiles`: the launch is remapped so each XCD runs one contiguous run of
  (column tile, channel block, row band) tiles and neighbouring column tiles
  share their window halo in one L2.
- `dma` (dense `lds_swz`, stride-1 window, i.e. the forward or the stride-1
  dgrad): the dY window rows reach LDS by 16-byte LDS-DMA
  copies into `prefetch_rows + 1` ring buffers, one barrier per row; the
  swizzle is applied on the source side. `wdma` also stages the weights by
  LDS-DMA (one filter row ahead of that row's dY copies) and reads them once
  into registers. The `vmcnt` waits are derived from the issue order of the
  copies and stores, so a change of the issue order changes the waits
  (C++: the same wait-count log).
- Stride 2 on the MFMA dgrad form (wave64): the kernel walks the stride-1
  dgrad over the zero-upsampled dY, so the window loads and the LDS layout are
  the stride-1 ones (`dma` stays stride-1 only).
- Up to `DW_DGRAD_MFMA_MAX_WAVES` (16) waves per block.

`DirectDepthwiseSpatialSpec.block_h` (a row tile, 0 = one block walks the
image) is mirrored in the C++ spatial builder.

Algorithm of the VALU form (the rows of a tile and the taps are unrolled):

```text
for each local dY row y of the tile (ho = h0 + y + PAD - (KH-1)):
    load window[t] = dY[n, ho, wi0 + PAD - (KW-1) + t, ch..]   t < block_w + KW - 1
    (the next live row's window is issued before this row's FMAs; sched_barrier)
    for r < KH, s < KW, j < block_w:
        acc[(y + r - (KH-1)) % KH][j] += W[ch, r, s] * window[j + KW - 1 - s]
    flush dX local row y - (KH-1) from its slot
```

Addressing: each offset is a row-invariant lane part (channel + column, or
`DW_DGRAD_WIN_OOB_LANE` when the channel or column is out of range) plus a
block-uniform row part (or `DW_DGRAD_WIN_OOB_UNIFORM` for a row outside the
image). The two sentinels sum to `2**31 - 1`, so an invalid access lands past
the buffer (loads read zero, stores drop) with no per-tap select and the
signed i32 add never overflows. The tensors must therefore stay within
`DW_DGRAD_WIN_MAX_TENSOR_BYTES`, a plan-time rule (the IR does not depend on
it) that the validator checks on the real problem.

`dot2` pairs taps `(s, s+1)` into one `arith.fdot2`
(`v_dot2c_f32_{f16,bf16}`), with the window packed once per row; an odd KW
issues its tail pair `(w[KW-1], 0)` against `(x, 0)` first, so the zero
weight only ever meets a zero (an Inf one column outside the receptive field
cannot turn into a NaN).

Constraints (`is_valid_depthwise_dgrad_win_spec` /
`rocke_direct_depthwise_dgrad_win_is_valid_spec`, same reason text):
fp16/bf16, `cpg == kpg == 1`, `stride == 1`, no dilation, `block_h >= 1`,
`ch_per_lane in {1, 2, 4, 8}` dividing `groups`, `dot2` only with
`ch_per_lane == 1` and only on `DW_DGRAD_WIN_DOT2_ARCHES` (gfx950), at most
`DW_DGRAD_WIN_MAX_UNROLL` unrolled FMAs
(`block_h * KH * KW * block_w * ch_per_lane`), and `w_fold` /
`prefetch_rows` left at 1 without `mfma`.

Grid: `(ceil(W / block_w), ceil(groups / block_ch), N * ceil(H / block_h))`
with `block_ch = block_waves * 64 * ch_per_lane`.

**Toeplitz MFMA form (`mfma=True`, gfx950).** Each wave owns 8 channels and a
16x16 fp32 tile per dX row in flight: tile rows are (channel, column parity),
tile columns are column pairs of `w_fold` images (`tile_w = 32 / w_fold`
columns each). A one-hot diagonal weight fragment (A) meets 8 channels x 4
window columns (B) in one `mfma_f32_16x16x32_{f16,bf16}`, so a filter row takes
`ceil((KW + 1) / 4)` passes. dY window rows (16-byte coalesced loads,
`prefetch_rows` rows in flight) and finished dX rows go through two LDS double
buffers that share one barrier per row; the block writes whole 16-byte channel
runs per pixel. `block_w` and `ch_per_lane` do not apply (`ch_per_lane` must
be 1; `block_w` stays out of the kernel name). `block_ch = 8 * block_waves`,
grid `(ceil(W / tile_w), ceil(groups / block_ch), ceil(N / w_fold) *
ceil(H / block_h))`. Extra constraints: `groups % 8 == 0` (a plan-time rule),
`block_waves <= DW_DGRAD_MFMA_MAX_WAVES`, `w_fold in DW_DGRAD_MFMA_W_FOLDS`,
`prefetch_rows <= DW_DGRAD_MFMA_MAX_PREFETCH_ROWS`, at most
`DW_DGRAD_MFMA_MAX_UNROLL` unrolled MFMAs (`block_h * KH * passes`), the
resident-fragment estimate `mfma_frag_vgprs()` within
`DW_DGRAD_MFMA_MAX_FRAG_VGPRS`, and `mfma_lds_bytes()` within
`DW_DGRAD_MFMA_LDS_BUDGET`.

**Forward pass (`fwd=True`, Toeplitz form only).** The kernel reads the filter
rotated by 180 degrees (`W[k, KH-1-r, s]` instead of `W[k, r, KW-1-s]`), which
makes it the stride-1 depthwise *forward* convolution of the transposed
problem: dY is the forward input, dX the forward output and `PAD` is
`KH - 1 - pad` (`dw_win_fwd_problem`; square filters only, the same `PAD` for
"same" padding). The kernel name gains `_fwd`, and the kernel takes the
*forward* kernarg block (A = input, D = output); the transposed problem only
sizes the spec's grid and checks. `out_stride=2` (name `_s2`) runs a
stride-2 forward pass: the kernel walks the stride-1 grid of `2 Ho x 2 Wo`,
skips the odd rows' MFMAs and stages / stores only the even columns
(`block_h` must be even). AOT variant `direct_depthwise_win` (direction fwd,
3x3..9x9 "same" padding, stride 1 and 2), registered in the gfx950 forward
dispatcher list (the stride-1 depthwise instances ahead of the tiled ones).

The forward pass also takes a grouped problem with `cpg = kpg` a multiple of 8
up to `DW_WIN_MAX_GROUP_CH` (64): a wave still owns 8 output channels, its A
fragments are the group's dense weights `W[k, ., ., 8h .. 8h+7]` (one 16-byte
load per input chunk `h`) instead of the one-hot diagonal, and it contracts
the `cpg / 8` input chunks of its group from the staged window (one MFMA per
chunk). A block must hold whole groups (`block_ch % cpg == 0`); the kernel
name gains `_g<cpg>`, and `p_groups * cpg` bounds the channels. The AOT grid
carries the 3x3 ResNeXt/RegNet groups (`DW_WIN_FWD_GROUP_CH`).

Non-finite semantics differ between the forms. The VALU forms (including
`dot2`) keep an Inf / NaN in dY inside its channel and receptive field. The
MFMA form multiplies zero off-diagonal weights against the other 7 channels of
the group, so a non-finite dY value reaches every channel of its 8-channel
group, in its receptive-field rows and over `4 * ceil((KW + 1) / 4)` columns
(the zero-weight taps of the passes; `0 * Inf = NaN`). Finite inputs agree
with the VALU form up to fp32 summation order.

**Toeplitz WMMA form (`mfma=True`, `wave_size=32`, gfx1250).** The same form on
the wave32 `wmma_f32_16x16x32_{f16,bf16}`: one builder per engine
(`_build_dw_dgrad_win_toeplitz` / C++ `dw_win_build_toeplitz`) serves both
atoms and picks the MFMA or the WMMA once from `wave_size`
(`_dw_toeplitz_atom` / `dw_toeplitz_atom`). Tile rows, columns, passes, LDS
staging, grid and kernel name are unchanged, and the knob keeps its name
`mfma`. A wave32 lane carries
16 K elements, two 8-channel window-column chunks `u = 2 t + j`: the A
fragment holds two one-hot weight chunks, B is two `ds_load_b128` reads, and
D is one 16-byte LDS store of the wave's 8 channels per lane. The fragments
take twice the wave64 VGPRs (`mfma_frag_vgprs()`), so 9x9 and larger filters
exceed `DW_DGRAD_MFMA_MAX_FRAG_VGPRS` at wave32. The AOT build gives this form
the target's wave size and records it in the cache entry
(`direct_variants.direct_spec_takes_target_wave`, the one rule for the spec,
the record and the run-side guard `direct_entry_wave_reason`); the VALU form
keeps its logical wave64. On gfx1250 the wave64 MFMA form is refused with the
hint `set wave_size=32`. The non-finite semantics are those of the MFMA form.
At `wave_size=32` the forward mode runs the depthwise forward at stride 1
only: the Toeplitz builder loads the grouped form's dense A row as one
8-channel K chunk per lane, which does not fit the WMMA's two chunks per lane,
and the stride-2 output is validated only at wave64. Both engines reject the
grouped form and `out_stride=2` at `wave_size=32`. The depthwise forward at
wave32 is what serves the gfx1250 depthwise forward (`DwFwdWmmaSpec`, below).
In `fwd` the window columns are offset by the row padding, so the forward
`PAD` applies to both axes of a rectangular filter.

AOT cache image (`library/kernels/conv/direct_aot_jobs.py`): the square
filters `_DEPTHWISE_FILTERS` with every padding; for the VALU form the `(block_w, block_h)` tiles of
`DW_WIN_TILES` with and without `dot2` at `DW_WIN_WAVES` waves and with
channel pairs at `DW_WIN_PAIR_WAVES`; for the MFMA form every
`DW_WIN_MFMA_FOLDS` x `DW_WIN_MFMA_WAVES` x `DW_WIN_MFMA_BLOCK_H` at
`prefetch_rows = DW_WIN_MFMA_PREFETCH`, filtered by `_dw_win_policy_reason`
(on gfx1250, the WMMA form at `wave_size=32`, the row tiles also take
`DW_WIN_WMMA_BLOCK_H`).

Choosing between the forms is left to the dispatcher rework. The MFMA form
was measured ahead of the `dot2` VALU kernel, with warm and with cold caches,
only inside a bounded region of "same"-padded large filters and moderate
image sizes; outside it, and on the memory-bound 3x3, the VALU form (with
`dot2` from 5-wide filters on gfx950, channel pairs on 3x3) is the starting
point. Stride 2 runs the row-streaming kernel (`direct_depthwise_dgrad`).

Parity gate: configs 0-19 of
`library/tests/parity/conv_direct_dgrad_ext_emit.{c,py}` (0-10 the VALU and
`dot2` forms, 11-19 the MFMA form, including the gfx942, `groups % 8 != 0` and
`block_h = 0` configs both engines reject) and 62-72 (the wave32 WMMA form;
68-72 -- 9x9 past the fragment budget, wave32 on gfx950, wave64 on gfx1250,
`fwd` at stride 1 and 2 -- both reject). Case study:
[`depthwise_windowed_dgrad_case_study.md`](../../../builders/gfx950/conv_dgrad/depthwise_windowed_dgrad_case_study.md).

### Row-Streaming Depthwise Dgrad Kernel (`DirectDepthwiseDgradStreamSpec`)

`DirectDepthwiseDgradStreamSpec` / `build_direct_depthwise_dgrad_streaming`
(C++ `rocke_build_direct_depthwise_dgrad_streaming`, header
`rocke/instance_conv_direct_grouped_dw_dgrad.h`). Backward-data for depthwise
convolution (`cpg == kpg == 1`) at any stride; AOT cache variant
`direct_depthwise_dgrad`.

```python
@dataclass(frozen=True)
class DirectDepthwiseDgradStreamSpec:
    problem: DirectConvProblem
    name: str = "direct_depthwise_dgrad_stream"
    block_w: int = 8        # dX columns per block
    block_waves: int = 1
    wave_size: int = 64
    cpl: int = 1            # channels per lane: 1, 2, 4 or 8
    prune_zero_slots: bool = False      # carry only statically non-zero slots (cpl == 1; tag _pzs)
    waves_per_eu: Optional[int] = None  # occupancy target 1..8 -> amdgpu-waves-per-eu="N,N" (also caps max occupancy; tag _we<N>)
```

dY rows stream through a runtime loop, `KH` rows per iteration with a few rows
prefetched, into `stride * KH` circular accumulator slots per dX column; a dX
row is stored once its last tap has landed, and a second loop flushes the rows
past the last dY row. The `KH x KW` weights are preloaded.

`cpl > 1` (channel packing) gives every lane `cpl` adjacent channels: dY rows
load and dX rows store as one `cpl`-wide vector per lane and every tap is
`cpl / 2` packed `<2 x f32>` FMAs over channel pairs; `cpl == 1` emits the
scalar kernel unchanged. `groups` must be a multiple of `cpl`, `block_ch`
grows by `cpl`, and the validator bounds the packed weights
(`cpl * KH * KW <= 200`) and accumulator slots
(`cpl * block_w * KH <= _DW_DGRAD_CPL_MAX_ACC = 192`). Those are ceilings,
not a spill model: the AOT grid adds the `DW_DGRAD_CPL_GRID` knobs and drops
the entries whose per-lane estimate `cpl * KH * (2 * KW + block_w / stride)`
exceeds `DW_DGRAD_PACKED_LIVE_BUDGET` (288; 448 for four-wave blocks on
gfx1250, which spills in no smaller block), calibrated by compiling the grid.
The kernel name gains `cpl{N}`.

Grid: `(ceil(W / block_w), ceil(groups / block_ch), N)` with
`block_ch = block_waves * wave_size * cpl`.

Parity gate: configs 179-185 in
`library/tests/parity/conv_direct_grouped_emit.{c,py}` (scalar and `cpl` 2 / 4
/ 8, fp16 and bf16, stride 1 and 2, wave32 and wave64), 194-196 and 199-200
(rejections), and 377-387 (`prune_zero_slots` / `waves_per_eu` across
`gfx950`, `gfx942`, `gfx1250`, `fp32`, `cpl=2`, and rejections). The kernel offsets
columns by `PAD`, so it refuses a problem whose `PAD_W != PAD`.

## Direct Non-grouped Convolution

Source: `library/kernels/common/conv_direct_nongrouped.py`. Full write-up (every
optimization, rejected levers, gates):
`library/kernels/common/README_conv_direct_nongrouped.md`.

The `groups == 1` counterpart of the grouped direct kernels, which draw all
their parallelism from `groups` and degenerate to one wave per output row when
there is a single group. It shares `DirectConvProblem` and the AOT direct-conv
kernarg block `conv_direct_arg_names(direction="fwd")` (launch values from
`ConvArgs.from_problem(problem)`). Batch, extents, `C` (`p_total_c`), `K`
(`p_total_k`) and the strides are runtime; the filter, stride, `PAD`, dtype and
tile are baked. Unlike the grouped kernels it does not bake the channel counts.

```python
@dataclass(frozen=True)
class DirectNongroupedConvSpec:
    problem: DirectConvProblem      # groups must be 1
    tile_h: int = 16; tile_w: int = 32; tile_k: int = 128; ck: int = 16
    waves_m: int = 2; waves_n: int = 4
    atom: str = "32x32x16"          # 32x32x16 | 32x32x8 | 16x16x32 | 16x16x16
    lds_pad: int = 8
    chiplet_swizzle: bool = True; swizzle_wgm: int = 8
    double_buffer: bool = False
    iglp: int | None = None; waves_per_eu: int | None = None
```

Algorithm:

```text
for each channel chunk (runtime scf.for, accumulators + next-chunk loads carried):
    barrier; publish prefetched X (halo-inclusive, [pos][c + lds_pad]) and
             W (pre-swizzled to MFMA fragment order) into LDS; barrier
    issue global loads for chunk i+1          (software prefetch)
    for k_atom, s:  read X fragments by *input* row  ((ROWS_W-1)*stride + KH of them)
        for r:      read W fragments for tap (r, s)
                    mfma into acc[m_tile][row][col_block] from X row  row*stride + r
epilogue: each 4-channel accumulator quad -> one dwordx2 buffer store
```

Structural properties:

- activation fragments shared across the `KH` taps of a filter column;
- staging predication folded into the base offset before the loop (out-of-range
  buffer loads return zero), so the loop body has no compare/select;
- weights stored in fragment order, so the LDS store and read are both linear
  in `lane`; activation channel stride padded by `lds_pad` for conflict-free
  `ds_read_b128`;
- two barriers per chunk (one with `double_buffer`), `iglp_opt` leading the loop
  body when set;
- each LDS array carries a scratch tail for staging slots past the tile end;
- `validate()` caps accumulators at 256 registers per lane (larger tiles hang
  the backend scheduler rather than failing);
- the runtime channel-loop trip count is clamped to `max(C/ck, 1)` (a no-op
  after `validate()`): without the clamp LLVM keeps a zero-trip guard and
  schedules the prefetch loads late in the body.

Grid: `spec.grid() = (n_w_tiles * n_h_tiles * N * n_k_tiles, 1, 1)`; the kernel
derives the tile counts from its kernargs and decodes the block id through
`chiplet_aware_super_tile_dynamic` with the channel tile fast-varying.
Candidates: `nongrouped_specs(problem, arch)`;
`tile_w_candidates(Wo, atom_tile)` prefers widths that divide `Wo` exactly, and
the 16-wide atoms exist for widths that are not a multiple of 32. The AOT cache
builds the shape-independent `nongrouped_knobs(arch, dtype)` grid for 3x3 stride
1/2 and offers a problem only the widths `tile_w_candidates` would pick for it.

C++ engine twin: `rocke_build_direct_conv_nongrouped` in
`library/cpp/instances/common/conv_direct_nongrouped.cpp`; byte-identity gated by
`library/tests/parity/conv_direct_grouped_emit.{c,py}` (configs 33+)
(`platform/tools/check_byte_identity.py --only conv_direct_grouped`), Python IR golden
`conv_direct_nongrouped/*` in `library/tests/test_conv_ir_golden.py`, binding
`rocke_library_engine.conv_direct_nongrouped_*` / `kernels.conv.engine_bridge.lower_conv_direct_nongrouped`.

## Stem Dgrad on WMMA (gfx1250)

Two wave32 WMMA dgrad kernels for stem convolutions (ungrouped, `C <= 4` dX
channels), where the dX-channel GEMM of the direct WMMA dgrad below would
leave almost every MMA tile empty. Both fold the filter taps into the GEMM
column dimension instead, and stage their operands like the direct WMMA dgrad
with a 1x1 filter: per dY channel chunk of `ck`, one 3-D TDM transfer of the dY
pixels and one of the weights into an LDS ring of `stages` slots, the KRSC
weights read transposed (`ds_read_tr16_b128`) as the `[K][R*S*C]` A operand.

`library/kernels/common/conv_dgrad_patch_wmma.py`, spec `DgradPatchWmmaSpec`,
builder `build_dgrad_patch_wmma` (C++ twin `instance_conv_dgrad_patch_wmma.h`).
A patch embedding (stride == square filter `P`, no padding) has no tap
reduction, so its dgrad is one GEMM:

    dX[n, i*P + r, j*P + s, c] = sum_k dY[n, i, j, k] * W[k, r, s, c]

A workgroup owns `tile_h x tile_w` dY pixels (`waves_p * tiles_p * 16`) and
`r_blk` patch rows (`r_blk*P*C` GEMM columns, padded to `waves_c * tiles_c * 16`
with at most an eighth of padding). The epilogue pixel-shuffles the tile in
LDS as `[i][r][j][s, c]` and stores it with one rank-3 TDM transfer, clipped to
the image. When `P` does not divide the image, `N` extra workgroups at the end
of the grid zero the dX border no patch covers.

`library/kernels/common/conv_dgrad_smallc_wmma.py`, spec `DgradSmallcWmmaSpec`,
builder `build_dgrad_smallc_wmma` (C++ twin `instance_conv_dgrad_smallc_wmma.h`).
An overlapping stem computes `Z[q, (r, s, c)] = sum_k dY[q, k] * W[k, r, s, c]`
for every dY pixel `q` that reaches the block's `out_h x out_w` dX tile (both
multiples of the stride), stages `Z` in LDS as fp32 and overlap-adds it phase
by phase (output row / column mod S, a compile-time tap list per phase) into a
dX tile that one TDM transfer stores.

Runtime (kernargs): batch, extents and the dY channel count. Build-time: the
filter, stride, padding, the dX channel count, dtype and the tile geometry.
Constraints: `kpg` a multiple of 8, every tensor below 2 GiB (i32 byte
offsets), the ring and the staged tiles within the 320 KB LDS. The AOT grids
are `DGRAD_PATCH_KNOBS` over `DGRAD_PATCH_SIZES` and `DGRAD_SMALLC_KNOBS` over
`DGRAD_SMALLC_STEMS` (`kernels/conv/direct_aot_jobs.py`, variants
`direct_dgrad_patch_wmma` / `direct_dgrad_smallc_wmma`).

C++ engine twins: `library/cpp/instances/common/conv_dgrad_{patch,smallc}_wmma.cpp`
(shared staging in `instance_conv_dgrad_stem_wmma_internal.hpp`); byte-identity
gated by `library/tests/parity/conv_dgrad_{patch,smallc}_wmma_emit.{c,py}`
(llvm23 lane), Python IR golden `conv_dgrad_{patch,smallc}_wmma/*` in
`library/tests/test_conv_ir_golden.py`, bindings
`rocke_library_engine.conv_dgrad_{patch,smallc}_wmma_*` /
`kernels.conv.engine_bridge.lower_conv_dgrad_{patch,smallc}_wmma`.

## Direct Dgrad on WMMA (gfx1250)

`library/kernels/common/conv_direct_dgrad_wmma.py`, spec `DirectDgradWmmaSpec`,
builder `build_direct_dgrad_wmma` (C++ twin `instance_conv_direct_dgrad_wmma.h`).
A direct dgrad for gfx1250 (wave32, WMMA 16x16x32, TDM), dense and grouped:

    dX[n, h, w, c] = sum_{r, s, k} dY[n, h + PAD - r, w + PAD - s, k] * W[k, r, s, c]

A workgroup owns `block_c = waves_c * tiles_c * 16` dX channels of one group
and `tile_n` images of `tile_h x tile_w` dX pixels (`waves_p * tiles_p * 16` in
all). Its loop walks the group's dY channels in chunks of `ck` through an LDS
ring of `stages` slots:

- one 3-D TDM transfer per image stages the dY halo
  `[tile_h + KH - 1][tile_w + KW - 1][ck]`, zero-filled past the image;
- one 3-D TDM transfer stages the chunk's weights for every tap as `[tap][k][c]`;
- each tap reads the weights transposed (`ds_read_tr16_b128`, the WMMA A
  operand) and a window of the halo shifted by `(KH-1-r, KW-1-s)` (B), so there
  is no weight pre-pass and no im2col.

A wave holds `tiles_c x tiles_p` 16x16 accumulators. The epilogue stages the
dX tile in LDS and stores it with one TDM transfer per image, clipped to the
image and the group's channels. `prefetch` reads the next tap's fragments
before the current tap's WMMAs; `sched` sets the machine-scheduler strategy.
`tile_w` need not be a power of two (a tile can hold whole rows of a 24-, 28-,
40- or 56-wide map); it must divide the block's pixel count.

- **Stride 2** runs as a phase decomposition: output row `2 * i + a` collects
  filter row `r` from dY row `i + delta(r)` for the one phase `a` with
  `(a + PAD - r * dil) % 2 == 0`. A block tiles the phase grid, keeps one dY
  halo for all four phases and one accumulator set per phase (four times the
  accumulators of a stride-1 tile); taps that share a halo shift share their B
  fragments, so the 2x2 / stride-2 patch merge reads one B fragment for all
  four phases. The epilogue interleaves the phases in LDS and stores the dense
  `2 * tile_h x 2 * tile_w` dX tile.
- **Dilation** (per axis, stride 1) only moves each tap's halo shift; the halo
  grows to `tile + (K - 1) * dil`.
- **`pack_groups = G`** treats `G` consecutive groups as one super-group of
  `G * cpg` dX and `G * kpg` dY channels (contiguous in NHWC). Its weights are
  staged once, before the loop, as a block-diagonal matrix with zeros off the
  diagonal; `cpg` and `kpg` are then baked into the binary.
- **`split_barrier`** splits the per-chunk barrier into `s_barrier_signal` /
  `s_barrier_wait`: a wave signals once it has read the chunk's last fragments
  (and its next transfer has landed) and waits at the top of the next chunk.
- **`wave_epilogue`** stages each wave's tiles in a private LDS region and
  stores them with the wave's own TDM transfer, with no block barrier between
  the staging and the store (each wave must own whole rows of one image).

Runtime (kernargs): batch, extents, the group count and both channel counts.
Build-time: filter, padding, stride, dilation, dtype and the tile geometry
(plus `cpg` / `kpg` with `pack_groups > 1`). Constraints: stride 1 or 2, no
dilation with stride 2, `PAD` in 0..(K-1)*dil, every tensor below 2 GiB (i32
byte offsets), `pack_groups * cpg` and `pack_groups * kpg` multiples of 8
(`pack_groups > 1` needs `cpg`, `kpg` in 2/4/8/16, `pack_groups * kpg <= ck`
and `pack_groups * cpg <= block_c`), `split_barrier` / `wave_epilogue` on
stride-1 unpacked tiles only, and the ring and the staged dX tile within the
320 KB LDS. The AOT grid is `DGRAD_WMMA_KNOBS` plus `DGRAD_WMMA_SB_KNOBS`
(split barrier), `DGRAD_WMMA_PACKED_KNOBS` (4 / 8 / 16 channels per group at
stride 1), `DGRAD_WMMA_PACKED_STRIDED_KNOBS` (the same small groups at stride 2:
packed super-group under the phase decomposition), `DGRAD_WMMA_STRIDED_KNOBS`,
`DGRAD_WMMA_PATCH2_KNOBS` and `DGRAD_WMMA_DILATED_KNOBS`
(`kernels/conv/direct_aot_jobs.py`, variant `direct_dgrad_wmma`). The C++ twin
covers every knob; the byte-identity gate is
`library/tests/parity/conv_direct_dgrad_wmma_emit.{c,py}` (llvm23 lane).

## Direct Dgrad on MFMA with LDS DMA (gfx950)

`library/kernels/common/conv_direct_dgrad_pp_mfma.py`, spec `DgradPpMfmaSpec`,
builder `build_dgrad_pp_mfma` (C++ twin `instance_conv_direct_dgrad_pp_mfma.h`),
on the ping-pong pipeline of `conv_direct_pp_mfma.py` (shared with the direct
forward on MFMA with LDS DMA).
A dense (`groups == 1`) stride-1 dgrad (or, grouped, see below) for gfx950 (wave64,
`mfma_f32_16x16x32`), computed as the forward pass over the transposed problem
(`dgrad_pp_mfma_problem`: dY in, dX out, padding `dil_h * (KH - 1) - PAD`
per axis). The spec's problem is that forward pass: its `cpg` is the dgrad's
K and its `kpg` the dgrad's C. The arch gate reads `ArchTarget` capabilities
(wave64, `ds_read_b64_tr_b16`, 16-byte `buffer_load ... lds`,
`mfma_f32_16x16x32`), which of the known targets only gfx950 has.

Grouped problems (`groups > 1`, one group per block, the per-group channel
counts baked) run the same pipeline with `block_k` 64 (128-byte weight rows,
a transposing-read swizzle of their own, `_tr_swz`); the tiles of one group
are `ceil(kpg / 64)` blocks. The AOT grid builds them for the per-group
channel counts in `DGRAD_PP_MFMA_GROUPED_CHANNELS`.

A workgroup of 8 waves owns a 16x16 dX pixel tile and `block_k` (128 or 256)
dX channels, and walks the dY channels in chunks of 64:

- every operand byte is staged with `buffer_load ... lds` (16 bytes per lane,
  4 for the narrow tail of a halo row), never through VGPRs; the LDS
  swizzle, a 16-byte granule XOR chosen from the bank arithmetic to spread
  fragment reads over distinct slots, is applied on the global side;
- the waves form two ranks of 4: rank 0 streams the next filter tap's weights
  into a double buffer, rank 1 the next chunk's dY halo
  `[16 + KH - 1][16 + KW - 1][64]` into the other input buffer, a few 1 KiB
  pieces per step;
- the KRSC filter is read flipped and transposed in-kernel: a tap's weights
  are staged as `[64 dY channels][block_k dX channels]` with granule `g` of
  row `r` at slot `g ^ 2 * (r % 4 + 4 * ((r / 8) % 2))`, and the A fragments
  are read with two `ds_read_b64_tr_b16` per operand, so there is no weight
  pre-pass;
- rank 1 runs one barrier behind; every step (one tap, one 32-channel half of
  the chunk) is `reads + DMA issue; barrier; s_setprio 1; MFMAs; s_setprio 0;
  barrier`, so one rank's MFMAs overlap the other rank's fragment reads and
  DMA issue. The `vmcnt` waits are explicit, every buffer is its own LDS
  allocation (`lds_alias_scopes`), and the chunk loop is unrolled twice so
  each read names its buffer statically.

Runtime (kernargs, the forward direct-conv block over the transposed problem):
batch, extents and both channel counts. Build-time: the filter, padding,
dtype and `block_k`. Constraints: square odd filters, stride 1, no dilation,
"same" padding on both axes (an explicit `pad_w` is flipped with `PAD`),
every extent and channel count at least 1, the dgrad's K a multiple of 8 and
C a multiple of 4, the double-buffered tiles within the 160 KB LDS (5x5 only
at `block_k` 128, 7x7 not at all), and one dY image, one dX image and the
filter each at most `INT32_MAX` bytes (the buffer descriptors span them and a
masked lane reads at that offset), and the whole dY and dX each at most
`INT32_MAX` bytes (their sizes are i32 kernargs). The AOT
grid is `DGRAD_PP_MFMA_FILTERS` (3, 5) times `DGRAD_PP_MFMA_BLOCK_K`
(`kernels/conv/direct_aot_jobs.py`, variant `direct_dgrad_pp_mfma`, a
single-kernel forward-ABI step of `DIRECT_DGRAD_FPROP_SINGLE`); a binary is
offered where at least half of its padded tile grid is real work. The C++
twin covers every knob; the byte-identity gate is
`library/tests/parity/conv_direct_dgrad_pp_mfma_emit.{c,py}`, the GPU numeric
test `library/tests/test_direct_dgrad_pp_mfma.py`.

## Direct Forward on WMMA (gfx1250, gfx12 RDNA)

`library/kernels/common/conv_direct_fwd_wmma.py`, spec `DirectFwdWmmaSpec`,
builder `build_direct_fwd_wmma` (C++ twin `instance_conv_direct_fwd_wmma.h`).
The forward counterpart of the WMMA dgrad, dense and grouped:

    Y[n, p, q, k] = sum_{r, s, c} X[n, S*p + r*dh - PAD, S*q + s*dw - PAD, c] * W[k, r, s, c]

A workgroup owns `block_k = waves_k * tiles_k * 16` output channels of one
group and `tile_n` images of `tile_h x tile_w` output pixels
(`waves_p * tiles_p * 16` in all). Its loop walks the group's input channels
in chunks of `ck` through an LDS ring of `stages` slots: one 3-D TDM transfer
per image stages the X halo (`S * (tile - 1) + (K - 1) * dil + 1` rows and
columns, zero-filled past the image) and one stages the chunk's weights. Every
tap reads a shifted window of the halo (no im2col); the Y tile is staged in
LDS and stored with TDM.

Knobs beyond the tile geometry (`prefetch`, `sched` as in the dgrad):

- `pack_groups` packs `G` small groups (`cpg`, `kpg` in 2..16) into one
  block-diagonal super-group; it bakes `cpg` and `kpg`.
- `split_barrier` splits the per-chunk barrier into signal / wait;
  `wave_epilogue` stores each wave's tiles with its own TDM transfer.
- `phase_split` (stride 2) keeps the even and odd input columns in two
  sub-halos so B fragments read consecutive LDS rows.
- `row_ring` / `tap_ring` stage the weights one filter row / one tap per
  ring slot, for wider tiles and deeper chunks.
- `pingpong` (with `pp_group` steps per phase) runs the waves as two ranks
  one barrier apart, so one reads LDS while the other multiplies.
- `tap_reuse` reuses B fragments across filter rows (whole output rows per
  wave); `tap_shift` builds the next filter column's fragments with an
  in-wave lane rotation (`v_permlane16`).
- `strided_view` runs a stride-2 filter without overlap (1x1 s2, 2x2 s2, no
  padding) as a strided GEMM: the 1x1 stride-1 tile loop over a view of X
  whose rows and columns step by the stride, reducing over the
  `KH * KW * cpg` patch (a 2x2 patch is two runs of `2 * cpg` contiguous
  channels one input row apart; a channel chunk lies within one run).
  `fold_n` (with `strided_view`, `H == stride * Ho`) folds the batch into the
  view rows, so a tile can span images of small maps.
- `poly_view` runs a 1-D strided filter whose width is a multiple of the
  stride (1 x m*S, stride S, column padding below S, H = 1) as a 1 x m
  stride-1 conv over a polyphase view of X: view pixel j is input pixels
  `S*j - pw .. S*j - pw + S - 1` (`S * cpg` contiguous channels). A channel
  chunk lies in one input pixel and reads at its own bounds, so the chunks
  of the leading pad skip (and zero) the view's first pixel.

Besides square filters it serves rectangular filters with a column padding
of their own (`pad_w`, in 0..(KW-1)*dil): the halo's column origin, the
left-edge shift and its wrap slack follow `PAD_W`. Non-square filters are
served unpacked, without `phase_split` or `tap_reuse`, and dilated only as
1 x R at stride 1. The AOT grid has 1 x R rows on 1-D signals
(`FWD_WMMA_1D_FILTERS`, `FWD_WMMA_1D_KNOBS`: one output row per block, the
tile as wide as the block), the 7x1 / 1x7 / 3x1 / 1x3 "same" rows of
`FWD_WMMA_RECT_LAYERS` and the 3x3 stride-2 "valid" rows of
`FWD_WMMA_S2V_KNOBS` (two images of 4x20 or 8x8 output pixels per block, for
odd 17x17 / 8x8 maps).

Runtime (kernargs): batch, extents, the group count and both channel counts
(unless packed). Build-time: filter, stride 1 or 2,
per-axis dilation, `PAD` in 0..(K-1)*dil, dtype and the tile geometry. Constraints:
`cpg` and `kpg` (after packing) multiples of 8, `ck` a multiple of 32, every
tensor below 2 GiB (i32 byte offsets), and the ring and the staged Y tile
within the LDS. The AOT grid is `FWD_WMMA_*_KNOBS` (variant
`direct_fwd_wmma`), filtered per problem by tile efficiency.

### Tiny channel counts (`FwdSmallcWmmaSpec`, `FwdSmallkWmmaSpec`)

`library/kernels/common/conv_fwd_small_wmma.py` (C++ twin
`instance_conv_fwd_small_wmma.h`) serves the ungrouped, undilated forward
layers where implicit GEMM leaves most of every WMMA tile empty:

- `build_fwd_smallc_wmma` -- `C <= 4` input channels (stems). The reduction
  `(r, s, c)` is flattened over the whole filter, so a 3x3x3 stem is one
  16x16x32 WMMA step. A block stages its output tile's input window with one
  2-D TDM transfer and each lane gathers its im2col fragment from it; the
  weights stay in registers for the `tiles_per_block` tiles a block walks
  (double-buffered window). `tdm_store` stores the output tile through LDS
  with one TDM transfer. `K` must be a multiple of 8.
- `build_fwd_smallk_wmma` -- `K` <= 8 output channels. A 1x1 GEMM
  over the window's input pixels with the taps and output channels as its M
  dimension (`Z[q, (r, s, k)]`), then the overlap-add into `Y` in fp32 LDS;
  input channel chunks of `ck` stream through a TDM ring of `stages` slots.
  `C` must be a multiple of 8. A power-of-two `K` reads `Z` and writes `Y`
  as one vector per pixel; `K` = 3 reads one 96-bit vector per tap and
  writes channel by channel; any other `K` reads and writes channel by
  channel. Filters may be rectangular, with a column padding of their own
  (`pad_w`, in 0..KW-1; the 1x7 HiFi-GAN `conv_post`).

Both: `PAD` in 0..KH-1, every tensor below 2 GiB; small C takes square
filters with one padding only. Batch,
extents and the other channel count are kernargs; the filter, stride,
padding, the small channel count and the tile geometry are baked. The AOT
grid is `FWD_SMALLC_KNOBS` over `FWD_SMALLC_STEMS` (3x3 "same" and "valid",
7x7 / stride 2 and
the 4x4, 14x14 and 16x16 patch-embedding stems) and `FWD_SMALLK_KNOBS` (or
the per-layer rows of `FWD_SMALLK_KNOBS_BY_LAYER`) over `FWD_SMALLK_LAYERS`:
3x3 K=4, 3x3 K=3 and 1x7 K=1 with column padding 3 (variants `direct_fwd_smallc_wmma` /
`direct_fwd_smallk_wmma`).

### Tiny channel counts on MFMA (`FwdSmallcMfmaSpec`, `FwdSmallkMfmaSpec`)

`library/kernels/common/conv_fwd_small_mfma.py` (C++ twin
`instance_conv_fwd_small_mfma.h`) is the wave64 MFMA form of the two kernels
above, for gfx950 (no TDM): the same GEMMs on `mfma_f32_16x16x32`, with the
data moved by buffer loads.

- `build_fwd_smallc_mfma` -- `C <= 4` input channels (stems). A block stages
  its output tile's input window into LDS with 16-byte buffer loads from the
  8-element boundary at or below each window row (a load wholly outside the
  tensor reads zero through the buffer bounds), masks every element to the
  image and stores it at its window position; each lane gathers its im2col
  fragment from that window at offsets computed once per kernel. The weights
  stay in registers for the `tiles_per_block` tiles a block walks;
  `prefetch` (with `tiles_per_block > 1`) issues the next tile's window loads
  before the current tile's compute and stores. Each lane writes 4
  consecutive output channels as one 8-byte store, so `K` must be a multiple
  of 4.
- `build_fwd_smallk_mfma` -- `K` <= 8 output channels. The same
  `Z[q, (r, s, k)]` GEMM over the window's input pixels, its fragments read
  straight from global memory (8 channels, one 16-byte load each; the
  weights' fragments stay in L2), then the overlap-add from an fp32 copy of
  `Z` in LDS. `C` must be a multiple of 8; filters may be rectangular with
  their own column padding. `K` of 2, 4 or 8 writes one vector per pixel,
  any other `K` channel by channel.

Both: wave64, `PAD` in 0..KH-1, every tensor below 2 GiB; small C takes
square filters with one padding only. The AOT grid is
`FWD_SMALLC_MFMA_KNOBS` over the `FWD_SMALLC_STEMS` whose flattened filter
fits five MFMA steps (the 14x14 / 16x16 patch-embedding stems stay on
implicit GEMM), and `FWD_SMALLK_MFMA_KNOBS` over `FWD_SMALLK_LAYERS`
(variants `direct_fwd_smallc_mfma` / `direct_fwd_smallk_mfma`), filtered per
problem by tile efficiency.

### Large dilations (`DirectFwdTapOuterSpec`)

`library/kernels/common/conv_direct_fwd_tapouter_wmma.py` (C++ twin
`instance_conv_direct_fwd_tapouter_wmma.h`) serves dilated convolutions whose
`direct_fwd_wmma` halo (`(K - 1) * dilation` extra rows and columns) outgrows
the LDS, e.g. atrous / ASPP layers at dilation 12..36. It runs the `KH * KW`
taps as shifted 1x1 GEMMs accumulating into one output tile: each (channel
chunk, tap) step moves the tap's input window (a plain rectangle, zero-filled
past the image by the TDM transfer, leading cells zeroed by LDS stores at the
top / left edges) and the tap's weights into an LDS ring of `stages` slots.
The taps whose window lies wholly in the padding are skipped per block, and
channel chunks are the outer loop so the blocks in flight share their input
slices. The Y tile is staged in LDS and stored with one TDM transfer clipped
to the image and the group's channels.

Knobs: the tile (`waves_k`, `waves_p`, `tiles_k`, `tiles_p`, `tile_w`), `ck`,
`stages`, `prefetch`, `sched` and `tdm_split` (window and weight rows cut into
slabs issued by separate waves). Runtime: batch, extents, the group count and
both channel counts; baked: filter, padding and dilation (stride 1). The AOT
grid is `FWD_TAPOUTER_KNOBS` over the "same"-padded dilated 3x3 rows of
`FWD_TAPOUTER_DILATIONS` (variant `direct_fwd_tapouter_wmma`), filtered per
problem by tile efficiency.

### Small groups (`FwdGstreamWmmaSpec`)

`library/kernels/common/conv_direct_fwd_gstream_wmma.py` (C++ twin
`instance_conv_direct_fwd_gstream_wmma.h`) serves grouped 3x3 layers with 8 to
64 channels per group (`cpg == kpg`, stride 1 or 2), where
`direct_fwd_wmma` has a single input-channel chunk per block and nothing to
prefetch. A block keeps one output-channel slice and one column strip and
walks `walk` row bands (flattened (image, band) order) through a ring of
`stages` TDM halo slots, so the next band's transfer is in flight while the
current one is multiplied. The weights stay in VGPRs for the whole walk.

- 8 or 16 channels per group: an M tile reads 16 input channels (one group of
  16 or two of 8) and each half of the WMMA K takes a different filter tap
  (lanes 0-15 tap `2j`, lanes 16-31 tap `2j + 1`).
- 32 or more: plain 32-channel k-steps per tap; a block covers whole groups
  or part of one. A group that is not whole 16-row M tiles / 32-channel
  k-steps (56) is padded with zero weights, and its padding rows are not
  stored.

Knobs: the tile (`waves_k`, `waves_p`, `tiles_k`, `tiles_p`, `tile_w`), `walk`,
`stages`, `phase_split` (stride 2), `prefetch` / `pf_depth` (B fragments read
k-steps ahead) and `sched`. The output is stored straight from the
accumulators through a bounds-checked buffer descriptor. Runtime: batch,
extents and the group count; baked: filter, stride, padding and the channels
per group. The AOT grid is `FWD_GSTREAM_KNOBS` over cpg 8 / 16 / 32 / 64 and
`FWD_GSTREAM_PADG_KNOBS` over cpg 56, stride 1 and 2 (variant
`direct_fwd_gstream_wmma`), filtered per problem by tile efficiency.

### Register-staged path on gfx12 RDNA

The four families above (`direct_fwd_wmma`, `direct_fwd_smallc_wmma` /
`direct_fwd_smallk_wmma`, `direct_fwd_tapouter_wmma` and
`direct_fwd_gstream_wmma`) also build for the gfx12 RDNA targets (gfx1200,
gfx1201, gfx12-generic), which have no TDM, the 16x16x16 fp16 / bf16 WMMA
instead of 16x16x32, 64 KB of LDS and 256 VGPRs per lane.
`kernels.common.conv_wmma_rdna` holds the atom and one layout row per target
family (`RDNA_STAGED_FAMILIES`: on `gfx12_rdna` a lane holds 8 halves, the
two lane halves split K, and the accumulator rows are gfx1250's);
`wmma_fwd_gate(..., register_staged=True)` admits a no-TDM target only when
its family has a row, so gfx11 keeps its "no TDM" refusal. The C++ twin of
the module is `instance_conv_wmma_rdna_internal.h`.

On these targets every operand tile moves through registers instead of TDM:
each lane holds a fixed share of the halo cells (or window, or tap window)
and weight rows, 16-byte buffer loads with offsets and edge masks computed
once; a masked lane reads at a byte offset past every tensor, and the buffer
returns zeros, which zero-fills the padding, the image and batch edges and
the channel tail. Chunk (step, band) `i + 1` is loaded before chunk `i` is
multiplied and stored after it, to the other LDS slot (`stages = 2`) or, past
a barrier, over the only one (`stages = 1`). The Y tile is staged in LDS and
every lane stores 16-byte runs of it, clipped through the buffer bounds.

- `direct_fwd_wmma`: 16-channel chunks (`ck` a multiple of 16; a 16-channel
  row needs no LDS skew), each K step one 16x16x16 WMMA, the plain chunk ring
  over a dense halo; packed small groups stage their weights once. The
  epilogue stages `rdna_epi_tiles` channel tiles of every wave per pass when
  the whole Y tile does not fit the LDS. `split_barrier`, `wave_epilogue`,
  `pingpong`, the ring variants, `tap_reuse`, `phase_split` and the strided /
  polyphase views need TDM.
- `direct_fwd_tapouter_wmma`: gfx1250's steps and skipped taps, each step's
  window and weight rows staged through registers; no `tdm_split`.
- `direct_fwd_gstream_wmma`: the band halo staged through registers; each
  32-wide k-step runs as two 16x16x16 WMMAs over the fragments' 8-element
  halves; no `phase_split`.
- `direct_fwd_smallc_wmma`: gfx1250's reduction layout as two 16x16x16 WMMAs
  per step, the window staged element by element; each lane stores its own
  output channels (no `tdm_store`). C a multiple of 8 up to 32 takes a
  tap-major reduction (`tap_major`: the reduction is `(r, s, c)` in weight
  order, a lane's 8 slots are one tap's 8 contiguous channels: one 16-byte
  weight load, window load and LDS read). `k_fast` walks the output-channel
  blocks of a tile group next to each other in the grid (grid x and y
  swapped), so the blocks in flight write whole NHWC pixel rows; it is the
  RDNA raster and is refused with TDM.
- `direct_fwd_smallk_wmma`: the window cells and the R*S*K weight rows of a
  channel chunk staged through registers, 16-channel k-steps; gfx1250's
  overlap-add epilogue.

The AOT grid of these targets is the `*_RDNA_*` tables of
`kernels/conv/direct_aot_jobs.py` (`FWD_WMMA_RDNA_KNOBS`,
`FWD_WMMA_RDNA_1D_KNOBS` for 1 x R stride-1 filters on 1-D signals,
`FWD_WMMA_RDNA_PACKED_KNOBS`, `FWD_TAPOUTER_RDNA_KNOBS`,
`FWD_GSTREAM_RDNA_KNOBS`, `FWD_SMALLC_RDNA_KNOBS`,
`FWD_SMALLC_RDNA_VEC_KNOBS` over `FWD_SMALLC_RDNA_STEMS`,
`FWD_SMALLK_RDNA_KNOBS` / `FWD_SMALLK_RDNA_KNOBS_BY_LAYER`), selected by
`_fwd_register_staged(arch)`; the rows kept are those whose kernels won a
gfx1201 forward benchmark row or were among its finalists. The other
rectangular filters (7x1 / 1x7 / 3x1 / 1x3) get no register-staged rows.

### Depthwise (`DwFwdWmmaSpec`)

`library/kernels/common/conv_direct_dw_fwd_wmma.py` (C++ twin
`instance_conv_direct_dw_fwd_wmma.h`) is the Toeplitz WMMA depthwise forward
(stride 1, `cpg = kpg = 1`, `groups` a multiple of 8). It owns the spec, the
kernel name and the limits; the kernel is the windowed depthwise dgrad's
Toeplitz builder in its wave32 `fwd` form over the transposed problem
(`dw_fwd_wmma_win_spec`). Each wave owns 8 channels; one
16x16x32 WMMA multiplies one-hot weights (A) by 4 window columns x 8 channels
of an input row (B) into 32 output columns x 8 channels (D), so a filter row
of `KW` taps takes `ceil((KW + 1) / 4)` passes. Input rows stream through the
block (staged in LDS, double buffered, `prefetch_rows` loads ahead) into `KH`
circular accumulator tiles; each finished output row drains through LDS as
16-byte stores. Rows and columns outside the tensors read zero or drop their
store through sentinel buffer offsets.

Knobs: `block_waves` (8 channels each, up to 16), `block_h` output rows per
block, `w_fold` images folded into the 32 tile columns (1, 2 or 4) and
`prefetch_rows` (1..4). The validator bounds the register-resident fragments
(tighter for 16-wave blocks), the unrolled WMMA count and the LDS staging.
These limits are wider than the windowed spec's (16 waves, 1024 unrolled
WMMAs), so the family validates with its own rules and calls the Toeplitz
builder directly.
Runtime: N, H, W, Ho, Wo, groups and the strides; baked: KH, KW, PAD and the
knobs. The AOT grid is `DW_FWD_WMMA_*` over "same" 3x3 / 5x5 / 7x7 and "valid"
7x7 (variant `direct_dw_fwd_wmma`).

## Direct Forward on MFMA with LDS DMA (gfx950)

`library/kernels/common/conv_direct_fwd_pp_mfma.py`, spec `FwdPpMfmaSpec`,
builder `build_fwd_pp_mfma` (C++ twin `instance_conv_direct_fwd_pp_mfma.h`).
It runs on the ping-pong pipeline it shares with the direct dgrad below
(`conv_direct_pp_mfma.py`, C++ `instance_conv_direct_pp_mfma_internal.hpp`);
only the weight staging and the A reads are its own.
A dense (`groups == 1`) stride-1 forward for gfx950 (wave64,
`mfma_f32_16x16x32`). The arch gate reads `ArchTarget` capabilities (wave64,
16-byte `buffer_load ... lds`, `mfma_f32_16x16x32`), which of the known
targets only gfx950 has.

A workgroup of 8 waves owns a 16x16 output pixel tile and `block_k` (64, 128
or 256) output channels, and walks the input channels in chunks of 64:

- every operand byte is staged with `buffer_load ... lds` (16 bytes per lane,
  4 for the narrow tail of a halo row), never through VGPRs; the LDS
  swizzle, a 16-byte granule XOR (granule `g` of a 64-channel row `x` at
  slot `g ^ (x % 8)`) chosen from the bank arithmetic to spread fragment
  reads over distinct slots, is applied on the global side;
- the waves form two ranks of 4: rank 0 streams the next filter tap's
  weights (`[block_k][64]`) into a double buffer, rank 1 the next chunk's
  input halo `[16 + KH - 1][16 + KW - 1][64]` into the other input buffer, a
  few 1 KiB pieces per step;
- rank 1 runs one barrier behind; every step (one tap, one 32-channel half of
  the chunk) is `reads + DMA issue; barrier; s_setprio 1; MFMAs; s_setprio 0;
  barrier`, so one rank's MFMAs overlap the other rank's fragment reads and
  DMA issue. The `vmcnt` waits are explicit, every buffer is its own LDS
  allocation (`lds_alias_scopes`), and the chunk loop is unrolled twice so
  each read names its buffer statically.

Runtime (kernargs, the direct-conv block): batch, extents and both channel
counts. Build-time: the filter, padding, dtype and `block_k`. Constraints:
square odd filters, stride 1, no dilation, "same" or valid (zero) padding on
both axes (valid padding bounds the tiles by Ho x Wo),
every extent and channel count at least 1, C a multiple of 8 and K a
multiple of 4, the double-buffered tiles within the 160 KB LDS (5x5 up to
`block_k` 128, 7x7 only at 64), and one input image, one output image and
the filter each at most `INT32_MAX` bytes (the buffer descriptors span them
and a masked lane reads at that offset), and the whole input and output each
at most `INT32_MAX` bytes (their sizes are i32 kernargs). The AOT
grid is `FWD_PP_MFMA_FILTERS` (3x3) times the kernel module's `BLOCK_K`
(`kernels/conv/direct_aot_jobs.py`, variant `direct_fwd_pp_mfma`); a binary
is offered where at least half of its padded tile grid is real work. The C++
twin covers every knob; the byte-identity gate is
`library/tests/parity/conv_direct_fwd_pp_mfma_emit.{c,py}`, the GPU numeric
test `library/tests/test_direct_fwd_pp_mfma.py`.

## Direct Forward, Native NCHW (gfx950)

`library/kernels/common/conv_direct_nchw_fwd.py`, spec `DirectNchwFwdSpec`,
builder `build_direct_conv_nchw_fwd` (C++ twin
`instance_conv_direct_nchw_fwd.h`). AOT-buildable and C++-mirrored like every
other family in this document, but **not yet wired into runtime dispatch**:
it is absent from `library/dispatch/grouped_convolution.py` and its instance
JSONs, so `algorithm="auto"` never reaches it. Reach it explicitly, through
`build_direct_conv_nchw_fwd` directly or the AOT sweep with `layout="NCHW"`
(`kernels/conv/direct_variants.py` / `kernels/conv/direct_aot_jobs.py`,
variant `direct_nchw_fwd`).

A dense (`groups == 1`) forward that consumes `X` in NCHW and produces `Y` in
NKHW directly -- no host transpose of the activations, only a one-time host
repack of the weights to `[K][KH][KW][C]` (`repack_weights_krsc`). It reuses
the native dgrad family's design (`kernels.common.conv_direct_nchw_dgrad`):
a workgroup owns a `tile_i x tile_j` block of output positions and `tile_k`
output channels, stages the input window in LDS as `[row][col][c]` (`c`
contiguous, padded by `lds_pad`; rows padded by `lds_wpad`), and reads the
window at column `wo*S + s` per filter tap `s` (the stride sits on the input
side, unlike dgrad's output-side stride-phase trick). At stride 2 the
`col_split` knob splits the LDS columns into even/odd planes so the MFMA
fragment lanes read adjacent positions (bank-conflict free, see
`x_read_conflict_ways`). `waves_per_eu` and `pin_prefetch` (a scheduling
barrier that keeps the next chunk's prefetch ahead of the MFMA stream) are
scheduling levers. Further levers, all baked into the binary:

- `split_c` (1/2/4/8/16): the channel chunks of one output tile are split over
  that many workgroups, each writing an fp32 slab of a packed
  `[split_c, N, K, Ho, Wo]` workspace bound to `D`; the shared
  `direct_split_reduce` pass folds the slabs into `Y`. The fold sees the slabs
  as one flat array, so its problem comes from `DirectNchwFwdSpec.fold_problem`
  (one place, used by the launch planner and the GPU test). The device slab
  offsets follow the launch extents, so
  `DirectNchwFwdSpec.check_split_c_workspace` refuses a `D` binding smaller than
  the `split_c` slabs of the launch problem.
- `whole_halo`: the halos are staged as whole aligned 8-column runs together
  with the body (one load shape instead of a body plus two narrow halo
  loads); not with `col_split`.
- `chiplet_swizzle` (with `swizzle_wgm`, `chiplet_chunk`, `num_xcds`): the
  workgroup order is remapped so neighbouring tiles share an XCD, then
  super-tile swizzled; with `split_c` the split index is an outer cell axis.
- `commit_skew`: dead 16-byte units after every 8 window columns of the LDS
  rows, to spread the commit stores over banks. `load_spread`: the next
  chunk's loads are issued in that many groups among the MFMAs.
- `persist` / `persist_ep` / `num_cus`: `persist * num_cus` workgroups walk the
  tiles in one flattened (tile, chunk) loop, prefetching the next tile's first
  chunk; `persist_ep` runs a tile's epilogue in the next iteration, after its
  commit. Not with `split_c`.
- `smallk` (K baked from the problem, K <= 8, stride 1): a separate builder
  (`kernels/common/conv_direct_nchw_fwd_smallk.py`, C++
  `conv_direct_nchw_fwd_smallk.cpp`) that computes, per input pixel, the
  `(r, s, k)` products as one GEMM over `C` and overlap-adds them from an fp32
  copy in LDS. It has its own tile / wave geometry and takes none of the
  levers above.

Runtime (kernargs, the direct-conv forward block): batch, extents and both
channel counts. Build-time: the filter, stride, padding and every knob
(`tile_i`, `tile_j`, `tile_k`, `ck`, `waves_m`, `waves_n`, `atom`, `lds_pad`,
`lds_wpad`, `stage_group`, `col_split`, `waves_per_eu`, `pin_prefetch`,
`split_c`, `whole_halo`, `smallk`, `chiplet_swizzle`, `swizzle_wgm`,
`chiplet_chunk`, `num_xcds`, `commit_skew`, `load_spread`, `persist`,
`persist_ep`, `num_cus`).
Constraints (`DirectNchwFwdSpec.validate`, checked by
`is_valid_direct_nchw_fwd_spec` against the target): `groups == 1` -- or,
with `grouped`, `groups > 1` and not depthwise (every group's `k` tiles in
the grid, group-major; `C` / `K` per group are `p_total_c` / `p_total_k` over
the `p_groups` kernarg; no `persist` / `split_c`; the channel rules below
apply per group) --, fp16 / bf16 storage only, a dilated filter at stride 1
only, stride 1 or 2, every tile, wave, chunk, `num_xcds` and `chiplet_chunk`
knob at least 1, `W` a multiple of 8 (whole aligned runs along `w`) -- or,
with `w_tail`, *not* a multiple of 8 (the commit zeroes the staged columns
past `W`; no `persist`) --, `C` a multiple of `ck` (and `C / ck` of
`split_c`) -- or, with `c_tail`, *not* (and a multiple of 8: `ceil(C / ck)`
chunks, the staged channels past `C` read zero; no `persist` / `split_c`;
with `c_mask` *not a multiple of 8* -- the small-C stems --, each channel load
masked on its own and the weights repacked with `C` zero-padded to a multiple
of 8, `DirectNchwFwdSpec.weight_c_align`) --, `col_split` only at stride 2,
every operand (plus one `ck` chunk of `X`) below the masked-access offset,
and the usual tile / atom / LDS-capacity checks. The shared problem and knob
checks run first for the small-K kernel too, then its own (`smallk_reason`:
stride 1, atom `16x16x32`, `waves_n` 2/4/8, `C % ck`, `W % 8`, an even `Wo`,
none of the main kernel's levers; no dilation and none of the coverage
knobs). `N`, `H`, `W`, `C`, `K` are kernargs but the grid, the split-C
workspace and the checks above are fixed by the spec's own problem, so a
launch must bind the extents it was planned for (`check_launch_extents`,
called for every native-NCHW forward step of the launch planner). The AOT
grid is `DIRECT_NCHW_CAPABILITIES["direct_nchw_fwd"]` (3x3 and 5x5, stride 1
and 2, "same" padding, `cpg = kpg = 0`, plus two small-K rows, 3x3 stride 1
with `kpg` 3 and 4; plus the `_NCHW_EXTRA_FILTER_CAPS` rows: 1x1 / 2x2 /
"valid" 3x3 at stride 2, "valid" 5x5, and the 1xN / Nx1 filters with a
column padding of their own, which `PER_AXIS_PAD_VARIANTS` lets through)
times a small lever grid over `lds_pad`, `waves_per_eu`, `pin_prefetch` and
(at stride 2) `col_split`, with `ck = 16` on the 5x5 stride-2 row, whose
input window outgrows the LDS at the default `ck = 32`, plus a few `w_tail`
builds per row (`_NCHW_TAIL_KNOBS`), `c_tail` builds on the rows with corpus
channel tails (`_NCHW_CTAIL_KNOBS`) and `c_mask` builds on the small-C stem
rows (`_NCHW_SMALL_KNOBS`; the 7x7 stride-2 stem row, `_NCHW_SMALL_CH_CAPS`,
carries only those), and `grouped` builds on the "same" 3x3 rows
(`_NCHW_GROUPED_KNOBS`). The "same" 3x3 rows also take the searched
geometries of `_AOT_GEOMS` (read through `nchw_fwd_knobs`: tile shapes,
`split_c`, `whole_halo`, chiplet swizzle, `commit_skew`, `load_spread`,
`persist`), and the small-K rows only their own geometries
(`kernels/conv/direct_aot_jobs.py`, variant `direct_nchw_fwd`). The kernel
name carries every knob that changes the binary, `num_xcds` and `num_cus`
only where they are read (with `chiplet_swizzle` and `persist`).
`DIRECT_NCHW_CAPABILITIES` is its own table, walked only by
`enumerate_direct_jobs(..., layout="NCHW")`: the NHWC table
`DIRECT_CAPABILITIES` and its readers (the NHWC launch planner
`direct_plans`, the packaged-identity checks) never see these rows. The
activation layout a variant reads is
`kernels.conv.direct_variants.variant_layout`. The C++ twin covers every knob
(the coverage knobs, dilation and `row_bands` included); the byte-identity
gate is
`library/tests/parity/conv_direct_nchw_fwd_emit.{c,py}`, the GPU numeric test
`library/tests/test_conv_direct_nchw_fwd.py`.

## Direct Dgrad, Native NCHW (gfx950)

`library/kernels/common/conv_direct_nchw_dgrad.py`, spec `DirectNchwDgradSpec`,
builder `build_direct_conv_nchw_dgrad` (C++ twin
`instance_conv_direct_nchw_dgrad.h`). AOT-buildable and C++-mirrored like
every other family in this document, but **not yet wired into runtime
dispatch**: it is absent from `library/dispatch/grouped_convolution.py` and
its instance JSONs, so `algorithm="auto"` never reaches it. Reach it
explicitly, through `build_direct_conv_nchw_dgrad` directly or the AOT sweep with `layout="NCHW"`
(`kernels/conv/direct_variants.py` / `kernels/conv/direct_aot_jobs.py`,
variant `direct_nchw_dgrad`).

A dense (`groups == 1`) backward-data pass that consumes `dY` in NKHW and
produces `dX` in NCHW directly -- no host transpose of the activations, only
a one-time host repack of the weights to `[C][KH][KW][K]`
(`repack_weights_cyxk`). Algorithm: stride-phase direct dgrad -- the `dX`
grid is split into its `S x S` stride phases, each phase a small dense
stride-1 correlation of `dY` (no zero-insertion, no wasted MACs; at stride 1
there is one phase and it is the forward conv of `dY` with the transposed
weights, pad `KH - 1 - PAD`). One workgroup owns a `tile_i x tile_j` block of
the phase grid (all `S*S` phases of it) and `tile_c` input channels; the `dY`
window every phase reads is staged once per `ck`-deep channel chunk in LDS as
`[row][col][k]` (`k` contiguous, padded by `lds_pad`), with `stage_group`
picking how channels move to the innermost LDS axis (register transpose +
`ds_write_b128` at 8, a per-element `ds_write_b16` scatter at 1). The MFMA
operands are swapped (the `dY` fragment is the `A` operand); the epilogue
stores a stride-1 tile as one `dwordx2` and interleaves the `pw = 0` / `pw = 1`
accumulators of a stride-2 tile into one `dwordx4` so the stride-2 scatter
along `w` never reaches memory.

Runtime (kernargs, the direct-conv forward block, reused unchanged -- `A` =
`dY`, `D` = `dX`): batch, extents and both channel counts. Build-time: the
filter, stride, padding and every knob (`tile_i`, `tile_j`, `tile_c`, `ck`,
`waves_m`, `waves_n`, `atom`, `lds_pad`, `stage_group`). Constraints
(`DirectNchwDgradSpec.validate`, checked by `is_valid_direct_nchw_dgrad_spec`
against the target): `groups == 1` -- or, with `grouped`, `groups > 1` and
not depthwise (every group's `C` tiles in the grid, group-major; `C` / `K`
per group from the `p_groups` kernarg; weights repacked per group,
`repack_weights_cyxk(..., groups=G)`; the channel rules below apply per
group) --, fp16 / bf16 storage only, a dilated filter at stride 1 only,
stride 1 or 2, `Wo` a multiple of 8 (whole aligned `dY` runs; with `w_tail`
not a multiple of 8, the staged columns past `Wo` zeroed), `K` a multiple of
`ck` (with `c_tail` not, and a multiple of 8: the staged channels past `K`
read zero; with `c_mask` not a multiple of 8 -- the small-K heads --, each
channel load masked and the weights repacked with `K` zero-padded to a
multiple of 8, `weight_k_align`; a small `C` needs nothing), and the usual
tile / atom / LDS-capacity checks. The AOT grid is
`DIRECT_NCHW_CAPABILITIES["direct_nchw_dgrad"]` (3x3 and 5x5, stride 1 and
2, "same" padding, `cpg = kpg = 0`, plus the forward's
`_NCHW_EXTRA_FILTER_CAPS` rows; the separate native-NCHW table, see the
forward family) times a small lever grid over `lds_pad` and every
`stage_group` value (`tile_i = 4` on the 5x5 stride-2 row), plus a few
`w_tail` / `c_tail` / small-channel builds per row (`_NCHW_SMALL_KNOBS`; the
7x7 stride-2 stem row takes only those), and `grouped` builds on the "same"
3x3 rows (`_NCHW_GROUPED_KNOBS`) (`kernels/conv/direct_aot_jobs.py`, variant
`direct_nchw_dgrad`); the activation layout a variant reads is
`kernels.conv.direct_variants.variant_layout`. The C++ twin covers every
knob (the coverage knobs, dilation, wide halos and `row_bands` included);
the byte-identity gate is
`library/tests/parity/conv_direct_nchw_dgrad_emit.{c,py}`, the GPU numeric
test `library/tests/test_conv_direct_nchw_dgrad.py`.

## Direct Depthwise Forward, Native NCHW (gfx950)

`library/kernels/common/conv_direct_nchw_dw_fwd.py`, spec
`DirectNchwDwFwdSpec`, builder `build_direct_conv_nchw_dw_fwd` (C++ twin
`instance_conv_direct_nchw_dw.h`, byte-identity gate
`library/tests/parity/conv_direct_nchw_dw_emit.{c,py}`). AOT-buildable and
**not wired into runtime dispatch**; reach it through the AOT sweep (variant
`direct_nchw_dw_fwd`). Depthwise only (`groups == C`, one input and one output
channel per group), fp16 / bf16, stride 1 or 2, no dilation, any padding (the
column padding may differ from the row padding).

Each `(n, c)` plane of X and Y is contiguous in NCHW, so the kernel is a VALU
stencil (fp32 accumulate): a workgroup owns `planes` planes and one
`tile_h x tile_w` output tile of each, stages each plane's input window and
taps in LDS as fp32 (16-bit loads masked per element by the out-of-bounds
offset, so any extent and alignment is exact), and each thread computes
`rows x vec` outputs from 16-byte LDS reads, stored one masked element at a
time. Kernargs are the direct-conv forward block (W is torch's `[C][1][KH][KW]`
as is); batch, channels and extents are runtime, so one binary serves every
shape of its caps row. The AOT grid is `_NCHW_DW_CAPS` (3x3 / 5x5 stride 1
and 2, 7x7 stride 1 "same" and "valid", 11x11, the 1-D 1x31) times a few
workgroup geometries (`_DW_GEOMS`). Host test
`library/tests/test_conv_direct_nchw_dw_fwd.py` (executes the builder on a
numpy model of one workgroup; its GPU case compares with torch).

## Direct Depthwise Dgrad / Wgrad, Native NCHW (gfx950)

`library/kernels/common/conv_direct_nchw_dw_bwd.py`, specs
`DirectNchwDwDgradSpec` / `DirectNchwDwWgradSpec`, builders
`build_direct_conv_nchw_dw_dgrad` / `build_direct_conv_nchw_dw_wgrad`
(variants `direct_nchw_dw_dgrad` / `direct_nchw_dw_wgrad`). Same scope and
status as the depthwise forward above (C++ twin and parity pair shared with
it, AOT-buildable, not dispatch-wired, runtime batch / channels / extents).

The dgrad is the forward's builder with stride-phase gather index math: a
workgroup tiles dX, stages the dY window its tile reads, and every dX pixel
gathers the taps of its stride phase (`tile_h`, `rows`, `tile_w`, `vec` are
multiples of the stride, so which taps feed which output is a build-time
constant; stride 2 takes `vec` 8). W is read as is; kernargs are the
direct-conv forward block of the forward problem (A = dY, B = W, D = dX), as
the dense native-NCHW dgrad.

The wgrad gives a workgroup one channel and a contiguous run of work units (a
dY tile of `planes` images); it stages each unit's X window as the forward
does, keeps every tap's fp32 accumulator in registers, reduces its threads
(ds_swizzle butterfly, then LDS) and stores one partial slot
`ws[part][tap][c]`, which `direct_wgrad_fold` sums into the fp32 dW
(deterministic, no atomics, no zeroing). Kernargs: the direct-conv wgrad
block; `n_partitions()` / `workspace_bytes()` as the other partial-slot wgrad
kernels. AOT grid `_NCHW_DW_BWD_CAPS` (`direct_aot_jobs.py`). Host test
`library/tests/test_conv_direct_nchw_dw_bwd.py` (numpy model of one
workgroup; GPU cases against torch).

## Direct Patch Convolutions, Native NCHW (gfx950)

`library/kernels/common/conv_direct_nchw_patch.py`, specs
`DirectNchwPatchFwdSpec` / `DirectNchwPatchDgradSpec` /
`DirectNchwPatchWgradSpec` (variants `direct_nchw_patch_fwd` / `_dgrad` /
`_wgrad`; C++ twin `instance_conv_direct_nchw_patch.h`, byte-identity gate
`library/tests/parity/conv_direct_nchw_patch_emit.{c,py}`). AOT-buildable, not
dispatch-wired. Serves the filters
that tile the input in whole stride steps, `KH = mH * S` and `KW = mW * S`
with `m` 1 or 2: the 4x4 s4 / 16x16 s16 stems (C3) and the 1 x 16 stride-8
audio layers (column padding 4; their stride (1, 8) is folded into 8 by the
front end, exact as `Ho == 1`). The other native-NCHW families take stride 1
or 2 around a halo; these kernels have no halo logic.

Each direction is one implicit GEMM with the MFMA operands read straight from
global memory (`mfma_f32_32x32x8`, four 16-bit elements per lane per operand,
fp32 accumulation): the forward over (output positions) x K x (C, r, kw) with
W as torch stores it (KCYX); the dgrad output-stationary over the stride
phases -- rows `(c, qh, qw)`, columns the phase-grid positions, reduction
over K and the `m` shifts, so every dX element is written once by a plain
store, also where two taps overlap (`m = 2`); W in the dense dgrad's CYXK
repack. The wgrad reduces over the output positions of a partition of the
(image, output row) rows and stores fp32 partial slots
`ws[part][(c, r, kw)][k]` that `direct_wgrad_fold` sums into the fp32 dW (C
baked). Every vector access is a whole aligned 4-element run (stride, `KW`,
column padding and `W` multiples of 4), so the per-dword range check of a
buffer load never drops a valid element. AOT grid `_PATCH_ROWS` /
`_PATCH_TILES` (`direct_aot_jobs.py`). Host test
`library/tests/test_conv_direct_nchw_patch.py` (numpy SIMT model of every
builder, MFMA lane layout and loops included, against reference
convolutions; GPU cases against torch).

## Direct Wgrad, Native NCHW (gfx950)

`library/kernels/common/conv_direct_nchw_wgrad.py`, spec `DirectNchwWgradSpec`,
builder `build_direct_conv_nchw_wgrad` (C++ twin
`instance_conv_direct_nchw_wgrad.h`). AOT-buildable and C++-mirrored like
every other family in this document, but **not yet wired into runtime
dispatch**: it is absent from `library/dispatch/grouped_convolution.py` and
its instance JSONs, so `algorithm="auto"` never reaches it. Reach it
explicitly, through `build_direct_conv_nchw_wgrad` directly or the AOT sweep
(`kernels/conv/direct_variants.py` / `kernels/conv/direct_aot_jobs.py`,
variant `direct_nchw_wgrad`).

A dense (`groups == 1`) backward-weight pass that consumes `X` in NCHW and
`dY` in NKHW and produces `dW` in KCYX directly -- no host transpose of
either activation. A workgroup owns a `tile_m x tile_c` block of `(k, c)` for
all the filter taps of `KH / y_groups` filter rows and walks a list of
spatial tiles (`tile_h x tile_w` output positions of one image), staging,
once per spatial tile, the `dY` tile `[k][ho][wo]` and the `X` window the
tile's taps read as `[row][col][c]` (`c` contiguous, padded by `lds_pad` /
`lds_wpad`); every tap then reads the same staged window at a build-time
offset (no per-tap reload). The MFMA feed is `dY` as the A operand (one
`ds_read_b128` per k step, shared by every tap) and `X` as the B operand (two
`ds_read_b64_tr_b16` transpose reads per fragment, with `kmap` picking which
tile positions a k step covers -- `"row"` or the bank-conflict-free `"2row"`,
see `x_read_conflict_ways` / `conflict_free_pads`). `y_groups` spreads filter
rows over workgroups, a `split` kernarg splits the spatial-tile list, and the
partials meet in a caller-zeroed `dW` through packed 16-bit atomics (or, with
`atomic=False`, plain stores at `split == 1`, one writer per element). Other
levers: `stage_group` (the NCHW-to-channel-contiguous LDS register
transpose), `mfma_order` (`"row"` groups MFMAs by X window row so a fragment
is read once; `"ks"` walks k steps), `prefetch` / `lds_buffers` (register
prefetch and double-buffered LDS), `waves_per_eu`, `xcd_remap` (renumbers a
flattened 1-D grid so one spatial slice's workgroups share an XCD's L2), and
the `"lds"` / `"direct"` epilogue (an LDS-staged pass issuing packed atomics
over contiguous KCYX runs, versus every lane adding its own values straight
from the accumulators).

Runtime (kernargs): `dY`, `X`, `dW` pointers, their byte sizes, and `split`.
Build-time: the filter, stride, padding and every knob (`tile_m`, `tile_c`,
`tile_h`, `tile_w`, `waves_m`, `waves_c`, `waves_t`, `y_groups`,
`stage_group`, `lds_pad`, `lds_wpad`, `waves_per_eu`, `mfma_order`,
`prefetch`, `xcd_remap`, `epilogue`, `kmap`, `lds_buffers`, `atomic`).
Constraints (`DirectNchwWgradSpec.validate`, checked by
`is_valid_direct_nchw_wgrad_spec` against the target): `groups == 1` -- or,
with `grouped`, `groups > 1` and not depthwise (every group's `k` tiles in
the grid, group-major; the kernargs gain a trailing `groups`, `C` / `K` stay
the totals; the channel rules below apply per group) --, fp16 /
bf16 storage only, dilation 1, stride 1 or 2, `W` and `Wo` multiples of 8
(with `w_tail`: either is not, the staged columns past the row end zeroed),
`tile_m | K` and `tile_c | C` (with `c_tail`: either is not, `C` and `K`
multiples of 8 and the `"lds"` epilogue; the tile grid rounds up, the staged
channels past `K` / `C` read zero and their `dW` entries are skipped; with
`c_mask` `C` or `K` is not a multiple of 8 -- the small-channel stems and
heads --, each `X` channel load masked, `C` may be odd with the `"direct"`
epilogue, which then picks each packed atomic's pairing per `k`, and
`K * C * KH * KW` must be even),
`tile_w` a power of two >= 8, `tile_h * tile_w` a multiple of 32, the `"lds"`
epilogue needs `y_groups == 1`, `kmap == "2row"` needs `tile_w % 16 == 0` and
an even `tile_h`, `lds_buffers == 2` needs `prefetch`, `atomic=False` needs
the `"lds"` epilogue, and the usual accumulator / thread / LDS-capacity
checks. `N`, `H`, `W`, `C` and `K` are kernargs (with the tile-count magic
pairs of the spatial decode, and `groups` for the grouped binaries), so one
binary serves every shape its knobs fit, and
`check_direct_nchw_wgrad_launch` pins the size kernargs to the launched
problem. The AOT grid is `DIRECT_NCHW_CAPABILITIES["direct_nchw_wgrad"]` (3x3
and 5x5, stride 1 and 2, "same" padding, `cpg = kpg = 0`, plus 1x1 and 2x2
"valid" at stride 2, and the "valid" 3x3 at stride 1 and 2 with `w_tail`
builds only) times a small lever grid over `lds_pad`, `stage_group` and
one-at-a-time variations of the rest of the knob space, plus a few `w_tail` /
`c_tail` / `c_mask` builds per row (the 7x7 stride-2 stem row takes only
`c_mask` ones), and `grouped` builds on the "same" 3x3 rows
(`_NCHW_GROUPED_KNOBS`) (`kernels/conv/direct_aot_jobs.py`, variant
`direct_nchw_wgrad`); the activation layout a variant reads is
`kernels.conv.direct_variants.variant_layout`. The C++ twin covers every
knob (the coverage knobs, dilation, per-axis padding and wide halos
included); the byte-identity gate is
`library/tests/parity/conv_direct_nchw_wgrad_emit.{c,py}`, the GPU numeric
test `library/tests/test_conv_direct_nchw_wgrad.py`.

## Direct Forward on MFMA with Flattened Pixels (gfx950)

`library/kernels/common/conv_direct_fwd_flex_mfma.py`, spec `FwdFlexMfmaSpec`,
builder `build_fwd_flex_mfma` (C++ twin `instance_conv_direct_fwd_flex_mfma.h`).
A dense (`groups == 1`) forward for gfx950 (wave64, `mfma_f32_16x16x32`) that
handles any filter, stride, dilation and padding. The arch gate reads
`ArchTarget` capabilities (wave64, 16-byte `buffer_load ... lds`,
`mfma_f32_16x16x32`), which of the known targets only gfx950 has.

A workgroup of 8 waves owns a tile of `bx` (256, or 128 for small outputs)
flattened output pixels (N x Ho x Wo) and `bk` (64, 128, 192 or 256) output
channels. The reduction is over taps x 64-channel chunks in a persistent grid
of up to 256 blocks:

- the im2col mapping is a per-wave LDS offset table built at each tile change
  (per tap and pixel: the input fibre's byte offset, or an out-of-range offset
  that zero-fills padding) plus a scalar chunk offset; taps whose window falls
  entirely in padding are skipped;
- every operand byte is staged with `buffer_load ... lds` (16 bytes per lane),
  never through VGPRs; the LDS granule XOR swizzle is applied on the global
  side; two static stages avoid cross-stage alias ambiguity for the
  `waitcnt` pass;
- the 8 waves form two ping-pong groups of 4 (each owning half the pixel
  tile); group 0 issues the next DMA after the barrier, group 1 issues in
  its MFMA phase, so every DMA has a full step to land;
- the `permlane32_swap` epilogue reorders the per-lane MFMA results so that
  consecutive channels are contiguous in memory without an LDS round-trip.

Every behaviour is a spec knob (the builder's module-level WIP switches stay at
their committed values, which the C++ port follows):

| Knob | Effect |
| ---- | ------ |
| `bk`, `bx` | Tile of output channels and pixels (`bk` 64 / 128 / 192 / 256; `bx` 128 needs `bk` 128 / 256, `bk` 192 needs `bx` 256) |
| `split_c` | Slices the channel reduction into pieces that write fp32 slabs of a workspace, which `direct_split_reduce` folds into the output |
| `cs` 2 / 4 | In-block split of the reduction (X128 x K256, or X128 x K128): the wave groups take alternate chunks or halves of a chunk and the partial sums meet in LDS, so small layers need no fp32 workspace |
| `xcd`, `kmaj`, `sw` | XCD tile walk: block renumbering so each XCD walks a contiguous run of tiles (`kmaj`: K-major order, weight-stationary L2); `sw` unrolls the taps of a chunk (positions-inner sweep) |
| `c_tail`, `flat` | `C % 64 != 0` with `C % 8 == 0`: a zero-filled last chunk, or a flattened (tap, channel) reduction that runs fewer steps (no tap skipping) |
| `k_tail` | `K % 8 != 0`: the epilogue stores 16-bit elements masked by `K` |
| `grp` | Grouped problems: the K tiles of every group follow each other and the channel bases move by group (`cs` 1, `split_c` 1) |
| `xt8` | A wave owns 128 pixels x `bk / 4` channels instead of 64 x `bk / 2` |
| `wt`, `ds`, `h1`, `zf`, `zl` | The dgrad forms below |

Runtime (kernargs, the direct-conv block): batch, extents and the channel
counts (the group count for `grp`). Build-time: the filter, padding, stride,
dilation, the knobs and the dtype (fp16 / bf16). Constraints, each refused by
`fwd_flex_mfma_reason` with the knob named: `C` a multiple of 64 (8 with
`c_tail` / `flat`), `K` a multiple of 8 (unless `k_tail`), stride and
dilation both at least 1, at most 32 taps, every extent at least 1, and the
input, output, weight tensor and workspace slab (when `split_c > 1`) each at
most `INT32_MAX` bytes.

### Dgrad Served by the Flex Kernel

The same kernel serves the data gradient (`direct_dgrad_flex_mfma`, the
`direct_dgrad_flex_mfma` AOT variant):

- **Stride 1.** A dgrad is a forward over dY with the filter flipped and the
  channel roles swapped (`dgrad_4c_transposed_problem`). The plan
  (`dgrad_via_fwd_plans` in `library/benchmarks/common/direct_kernel_sweep.py`)
  runs any cached forward flex kernel of the transposed problem. With `wt` the
  kernel reads the dgrad's own filter (no transpose pre-pass): a tap reads the
  flipped position and the weights stage as K halves read back with transposing
  LDS reads. Otherwise the tiled runtime-channel weight transpose
  (`DirectTransposeWeightsDgradSpec(tiled=True)`, 64 x 64 (k, c) tiles through
  LDS, `cpg` / `kpg` multiples of 8; else the per-element one) writes the flipped
  filter first.
- **Strided, one launch** (`ds`, `wt`). Output phase (a, b) of the stride is a
  stride-1 forward over dY with that phase's taps; the pixel space is
  phase-major, a tile runs only its phase's taps and stores with stride `s`.
  `h1` handles a one-row dX with a 1 x S filter (phases along the columns
  only); `zf` / `zl` handle a stride-2 1 x 1 dgrad, where the epilogue (or a
  store-only loop) writes the zeros of the tapless phases, so dX needs no
  memset. With `split_c > 1` the phase kernel writes fp32 slabs that the
  forward split-C fold sums.

AOT grid (gfx950, fp16 / bf16): `FWD_FLEX_LAYERS` (the strided and stride-1
forward filters, including those dgrad runs as a forward) and
`DGRAD_FLEX_LAYERS` (the strided dgrads) crossed with a kept knob set per
layer cell (`FWD_FLEX_KEPT`, `DGRAD_FLEX_KEPT`, `kernels/conv/direct_aot_jobs.py`,
variants `direct_fwd_flex_mfma` and `direct_dgrad_flex_mfma`). These kernels are
served by the AOT cache only; the packaged launch refuses them.

C++ engine mirror: `library/cpp/include/rocke/instance_conv_direct_fwd_flex_mfma.h`
(spec, validator with the same refusal texts, geometry, kernel names) with the
builders in `library/cpp/instances/common/conv_direct_fwd_flex_mfma{,_cs2,_cs4}.cpp`;
it covers every knob. Tests: the byte-identity gate is
`library/tests/parity/conv_direct_fwd_flex_mfma_emit.{c,py}`; the GPU numeric
tests are `library/tests/test_direct_fwd_flex_mfma.py` and
`library/tests/test_direct_fwd_flex_knobs.py` (CPU cases cover builds of every
knob row, names, validator reasons, geometry, AOT grid counts and C++/Python
`.ll` equality; GPU cases run on the gfx950 runner lane).

## Direct Forward on MFMA with Rows in Registers (gfx950)

`library/kernels/common/conv_direct_fwd_rr_mfma.py`, spec `FwdRrMfmaSpec`,
builder `build_fwd_rr_mfma` (C++ twin `instance_conv_direct_fwd_rr_mfma.h`),
plus the weight-format helper spec `FwdRrWfmtSpec`, builder
`build_fwd_rr_wfmt` (same C++ header). A forward for gfx950 (wave64,
`mfma_f32_16x16x32`) of dense 3x3 and 3x1 filters at stride 1 and no
dilation. The arch gate is the shared `direct_lds_dma_mfma_caps_reason`
(wave64, 16-byte `buffer_load ... lds`, `mfma_f32_16x16x32`), checked after
the dtype; of the known targets only gfx950 passes it. The helper has its own
validator, `fwd_rr_wfmt_reason`: the same dtype and arch gate plus its layout
knobs (`kw16`, `fw`, `nwk`, `threads`); C and K are its kernargs.

A workgroup of 8 waves owns a 16x32 output pixel tile (8 rows when `k4w`) and
a block of output channels; each wave owns 8 output rows:

- the 8 + 2 input rows a wave needs are read from LDS once per step and kept
  in registers across the three filter rows; LDS holds only the
  double-buffered input halo tile, filled with `buffer_load ... lds`;
- the weights never touch LDS: the helper kernel re-lays the KRSC filter into
  MFMA A-operand tiles (into the launch workspace, `workspace_bytes`), and a
  step loads its tiles straight into VGPRs;
- the waves of channel half 1 run one barrier behind those of half 0, so one
  half's loads overlap the other half's MFMAs; the grid is persistent
  (`PERSIST` blocks walk the tiles) and the last chunk of a tile already
  stages the next tile's first chunk;
- the epilogue runs in registers (a `permlane32_swap` plus a DPP row shift
  make every store 16 bytes of consecutive channels) and overlaps the last
  step's MFMAs.

Knobs (the spec fields): `kw16` (block K of 128, 96 or 64 output channels),
`k4w` (four waves along K, block K up to 256), `odd_c` (odd number of
64-channel chunks), `c_tail` (C a multiple of 8, not of 64), `one_c` (one
chunk per tile), `c64` (one step per filter column), `grp` (grouped rows, a
whole number of K blocks per group), `unfold` (width-1 layers with a 3x1
filter: 32 images per tile, which runs a folded 1x3 layer), `chunk`
(`k4w` tiles of 8-column chunks, any width) and `xcd` (XCD-local tile walk).
Runtime (kernargs, the direct-conv block): batch, extents and both channel
counts. Build-time: the filter, padding, dtype and the knobs. Constraints:
fp16 / bf16, 3x3 or 3x1, stride 1, dilation 1, row padding 0..2, column
padding 0..KW-1, a non-empty output, C a multiple of 64 (8 with `c_tail` /
`one_c`), K a multiple of the block K (there is no output-channel tail; with
`grp`, a whole number of K blocks per group), and the input image, output
image and formatted weights each at most `INT32_MAX` bytes. The AOT grid is `FWD_RR_KNOBS`
per (filter, padding) cell of the `direct_fwd_rr_mfma` variant
(`kernels/conv/direct_aot_jobs.py`, gfx950 only, fp16 and bf16), which pulls
in the matching weight-format helper job (the plain form; the `dg` form that
reads a dgrad's own filter is not in the grid, so the benchmark's
dgrad-via-forward route runs rr with its filter transpose). The C++ twin
covers every knob; the
byte-identity gate is `library/tests/parity/conv_direct_fwd_rr_mfma_emit.{c,py}`,
the GPU numeric test `library/tests/test_direct_fwd_rr_tap1d.py` (lane
`gfx950-runner`), and the C++ host test `rocke_conv_direct_fwd_rr_mfma_host`.

## Direct Forward on MFMA with 1-D Tap Reuse (gfx950)

`library/kernels/common/conv_direct_fwd_tap1d_mfma.py`, spec
`FwdTap1dMfmaSpec`, builder `build_fwd_tap1d_mfma` (C++ twin
`instance_conv_direct_fwd_tap1d_mfma.h`). A dense (`groups == 1`) forward for
gfx950 (wave64, `mfma_f32_16x16x32`) of `1 x S` filters at stride 1, any
width dilation and any width padding up to `dilation * (S - 1)`. The arch
gate is the same capability check as the rows-in-registers family.

A workgroup owns `bx` consecutive output pixels of one row and `bk` output
channels, and reduces over `ck`-channel chunks and the S taps:

- a polyphase lane map gives each MFMA column `seg` output pixels such that
  tap `s` of pixel `u` reads input fragment `u + s`: the `seg + S - 1`
  fragments of a chunk are read from LDS once and reused by every tap from
  registers, for any dilation;
- the chunk's input window (`bx + dilation * (S - 1)` pixels, zero-filled
  outside the row) is staged with `buffer_load ... lds` during the previous
  chunk, in two window buffers (one when `C == ck`); the weights of a tap are
  staged one step ahead in two stages, granule-swizzled on the global side.

Knobs: `bk` (32, 64 or 128), `nwv` (4 or 8 waves), `seg`, `ck` (64, or 32
for C not a multiple of 64) and `one` (single chunk, exactly when `C == ck`).
Runtime (kernargs, the direct-conv block): batch, extents and both channel
counts. Build-time: the filter width, padding, dilation and the knobs.
Constraints: fp16 / bf16, `KH == 1`, no height padding, stride 1,
`C % ck == 0`, `K % bk == 0`, the dilation at most 16 times the waves along
X, the LDS tiles within the arch capacity, and the input, output and weight
tensors each at most `INT32_MAX` bytes. The AOT grid is
`FWD_TAP1D_LAYERS` ((S, pad, dilation) rows for S 3 / 7 / 11, dilation 1 / 3
/ 5) times `FWD_TAP1D_KNOBS` (`kernels/conv/direct_aot_jobs.py`, variant
`direct_fwd_tap1d_mfma`, gfx950 only, fp16 and bf16, `seg` fixed at 9). The
C++ twin covers every knob; the byte-identity gate is
`library/tests/parity/conv_direct_fwd_tap1d_mfma_emit.{c,py}`, the GPU numeric
test `library/tests/test_direct_fwd_rr_tap1d.py` (lane `gfx950-runner`), and
the C++ host test `rocke_conv_direct_fwd_tap1d_mfma_host`.

## Winograd Forward (gfx1250)

`library/kernels/common/conv_winograd_*.py` (C++ twins
`instance_conv_winograd_{fwd,fwd_rt,gemm_wmma,gen,fused_1d_wmma}.h`). A stride-1,
2-D forward convolution computed as Winograd `F(m, r)` per axis, with fp16 /
bf16 I/O and fp16 GEMM operands (bf16 operands only for `F(2x2, 3x3)` with
bf16 I/O). Four implementations:

- **Unfused 3x3** (`conv_winograd_fwd` + `conv_winograd_gemm_wmma`), output
  tile `mh x mw` with `mh, mw` in {2, 4, 6}:
  - K1 filter transform `w KYXC -> U [bin][K][C/g]`;
  - K2 input transform `x NHWC -> V [tile][bin][C]` (register path, or an
    LDS region of `bh x bw` tiles per workgroup); dilation runs as
    `dH * dW` independent sub-grids. On the register path a run of
    `tiles_per_thread` tiles keeps its whole input patch in VGPRs, so
    explicit specs with long runs of large tiles spill to scratch on gfx1250
    (F4: from 2 tiles at `vec` 8, from 4 at `vec` 4; F(6x4), F(4x6), F6:
    from 2 or 3). They stay legal (slower, not wrong); the dispatcher's
    knobs (`tuned_transform_options`) use one tile per thread on the
    register path and longer runs only on the LDS path, which does not spill;
  - K3 batched GEMM over the `bins * groups` independent GEMMs
    (`WinogradGemmWmmaSpec`: TDM operand ring in LDS, WMMA 16x16x32, TDM or
    direct epilogue, optional split-K with `build_winograd_gemm_reduce`);
  - K4 output transform `M -> y`.
  bf16 I/O with tiles of 4 or more runs a per-tile power-of-two prescale
  (`e[tile]`, fused into K2 or as a separate max pass K2a; K4 undoes it).
  K1 and the first input-transform stage can run as one merged launch
  (`WinogradMergedSpec`). Problems past the 32-bit buffer offsets run as
  batch chunks sharing U.
- **Unfused 3x3, shape-generic (AOT)** (`conv_winograd_fwd_rt` +
  `conv_winograd_gemm_wmma`): the same K1 / K2a / K2 / K4 stages, workspace
  layouts and arithmetic, with every problem extent a kernel argument, so one
  binary serves every problem its knobs fit and the pipeline is compiled
  ahead of time like the direct and implicit-GEMM instances. One spec per
  stage (`RtFilterSpec`, `RtPrescaleSpec`, `RtInputSpec`, `RtOutputSpec`);
  the compile-time knobs are the tile, the dtypes, the channel vector width
  (the stage's channel extent must be a multiple of it), the workgroup size,
  the K2 register run or LDS region, and the prescale. Divisions by runtime
  extents are a multiply-high by a host-computed magic number (`magic_div`,
  exact for 31-bit indices). The fused prescale reduces the tile maxima over
  a runtime number of channel lanes (up to the workgroup size); the default
  is the smallest block (256, 512 or 1024) that holds all lanes, since a
  larger block caps the registers per lane and spills. Wider C (and tiles over
  36 bins past 512 lanes) runs the split form (K2a). `stage_launch(spec, RtGeometry(...))` gives a stage's
  grid, block and scalar kernargs; `aot_stage_specs()` is the AOT grid and
  `default_stage_specs(problem, tile, dtype)` the binaries a pipeline uses by
  default (the JIT pipeline's tuned knobs, narrowed to the problem's channel
  extents). There is no merged K1 + K2 launch.
  `benchmarks/common/benchmark_winograd_aot.py` compiles the grid
  (`--compile-all`) and runs cases from it (`--run-from-cache`), choosing each
  stage's binary by timing and verifying the assembled pipeline. The
  transforms are not WMMA code, so the same cache also builds for gfx950
  (`--arch gfx950`), with K3 on the implicit-GEMM conv only; its K3 grid
  (`k3_configs`) adds the 32x32 warp tile and the compv3 / compv4 pipelines
  (`K3_CONFIGS_MFMA`, `K3_MFMA_ARCHS`) to the gfx1250 list.
  `benchmark_conv_compare.py --run-from-cache` runs it beside the direct-conv
  and implicit-GEMM sweeps when the cache directory holds its binaries, and
  `--results` merges the three engines' rows.
- **Dense 3x3 stride-1 dgrad through the same pipeline.** `RtFilterSpec(dgrad=True)`
  (name tag `dg`) makes K1 read the filter of the dgrad as the forward over
  dY: the original `[C][3][3][K]` filter with the taps flipped and the channel
  axes swapped on the fly, padding `2 - pad`, no weight pre-pass. Dense
  problems only (`groups == 1`); K2, K3 and K4 are the forward's. The AOT grid
  builds one `dgrad` filter binary beside each forward one (same tiles, dtypes
  and vector widths). The cache holds these binaries for the Winograd sweep
  (`benchmark_winograd_aot.py --direction dgrad`, which the comparison driver
  runs); the packaged library plan stays forward-only, so no packaged dgrad
  request selects them yet.
- **Generalized** (`conv_winograd_gen` + K3 with `taps`): any `F(m, r)` per
  axis (1-D `1 x r` / `r x 1`, 5x5), and segmented long filters: `S`
  segments of `F(m, m)` share one input transform and K3 sums
  `V[t + s] U[s]` over the segments.
- **Fused 1-D** (`conv_winograd_fused_1d_wmma`, `1 x r`, `H = 1`, fp16):
  the generalized K1 writes U, then one persistent kernel keeps a block of
  transformed weights in registers and runs input transform, per-bin WMMA
  GEMMs and output transform per tile block through LDS (optional async
  prefetch of the next raw block and merged phases).

The transforms use exact Toom-Cook matrices (`toom_cook_gen`, default
interpolation points per `F(m, r)`), applied in fp32. Every transform load
and store goes through a buffer resource; padding, dilation holes and tails
read zero / drop the store, so the kernels have no bounds branches. The
`conv_winograd_fwd` / `conv_winograd_gen` transform kernels bake the problem
extents in; K3 and the `conv_winograd_fwd_rt` transforms take them as
kernargs.

**Plan selection.** `conv_winograd_select.select_winograd(problem, dtype,
model=WinogradCostModel(num_cus=...))` returns the safe plan of lowest model
cost: the kind, tile or variant, a K3 configuration and the batch split.
Eligibility: stride 1, 2-D, not 1x1, `C/g` and `K/g` >= 32, dilation up to
35. Plans over the fp16 error budget (F(6x6, 3x3), several single-segment
long-filter transforms) are never offered. The cost model is analytic
(roofline terms in byte equivalents with nominal ratios); it ranks plans and
predicts no time.

**Dispatch.** The grouped-convolution dispatcher registers one opt-in forward
candidate, `conv_winograd_fwd` (`algorithm="winograd"`, gfx1250): pinning the
algorithm selects the selector's plan, and the sweep entry points list every
safe plan. `algorithm="auto"` never picks it. Plans are admitted only at an
LLVM flavor all their kernels lower at (`ConvGroupedRequest.llvm_flavor`): the
K3 GEMM lowers at `llvm23` only, so at `llvm20` / `llvm22` the unfused plans
are refused and only the fused 1-D plans remain. `launch_plan_for` returns the
plan's `ConvLaunchPlan`: one step per kernel (each built for the problem,
kernargs named per step) over the buffers `x`, `w`, `y` and the workspaces
`U`, `V`, `M` (and `e`). A second opt-in candidate, `conv_winograd_fwd_aot`
(`algorithm="winograd_aot"`), runs the selector's 3x3 plans on the
shape-generic binaries (plan kind `unfused2d_rt`): each transform step is
named by its binary's kernel name and carries the problem in its kernargs.

## Direct Wgrad Kernels

Sources: `library/kernels/common/conv_direct_wgrad_tiled.py`,
`conv_direct_dw_wgrad.py`, `conv_direct_wgrad_gather.py`,
`conv_direct_dw_wgrad_mfma.py`, `conv_direct_grouped_wgrad_mfma.py`. Weight-gradient
kernels of the direct-conv AOT sweep (`--directions wgrad`), gfx950; all take
the `conv_direct_arg_names("wgrad")` kernargs (dY on A, X on B) and accumulate
in fp32.

| Spec | Serves | Output |
|---|---|---|
| `DirectWgradTiledSpec` | dense and grouped, stride 1, `cpg` a multiple of 8 and `kpg` a multiple of 4 (3x3, 5x5, 1xN / Nx1 filters); the grouped gather takes `kpg` 8 or 16 | `global_atomic_add` into a zeroed fp32 `dW[K, KH, KW, cpg]`; with `one_split` / `dw16` / `pk16` / `slab` the 16-bit dW directly (see below) |
| `DwWgradLdsSpec` | depthwise, `C % 8 == 0`, 3x3 to 7x7 (`lane_ch` 8, 4 or 2 channels per lane so the filter's accumulators fit), stride 1/2 | partial slots `ws[part][tap][c]` |
| `DwWgradColsSpec` | depthwise, `C <= 8` (stem layers), any filter | partial slots `ws[part][tap][c]` |
| `WgradGatherSpec` | dense, small `C` (`KW * C <= 96`), any stride; with `grouped=True` grouped layers with `cpg = kpg` in 8 / 16, any stride | partial slots `ws[part][(r, s, c)][k]` |
| `DwWgradMfmaSpec` | depthwise, `C % 8 == 0`, any filter, stride 1 or 2 (stride 2 as four phased stride-1 sub-problems) | partial slots `ws[part][tap][c]` |
| `GroupedWgradMfmaSpec` | grouped, `cpg = kpg` in (4, 8), stride 1 | partial slots `ws[part][(r, s, c)][k]` |
| `DwWgradFoldSpec` | the fold after a partial-slot pass | `dW` written whole (no zeroing) |

- **Tiled.** A wave owns `wave_k16*16 x wave_c16*16` channels for all taps;
  the block DMAs input rows of a 32-column strip into LDS ring buffers
  (`buffer_load ... lds`, `prefetch` rows in flight) with an XOR chunk swizzle
  that `pick_swizzle` picks at build time so the `ds_read_b64_tr_b16` fragment
  reads are bank-conflict free. `unfold_n` packs several images into one strip;
  `q_groups=2` (+`pingpong`) runs two wave groups half a row apart.
- **Tiled launch.** Blocks walk (image group, strip, row segment) units with
  a stride of `n_splits` per channel tile. A fixed `rows_per_seg` gives
  `ceil(target_blocks / channel_tiles)` splits. `rows_per_seg = 0` derives
  the launch from the runtime shape instead: one segment is a whole strip
  (all `H` rows, the row loop's trip count rounded up to the unroll), and the
  grid is `max(1, floor(target_blocks / channel_tiles))` splits per tile, so it
  runs in one round when `target_blocks` is the number of blocks the device
  holds (`rpsH` in the kernel name). The row loop pins each row's MFMAs with a
  scheduling barrier, which a runtime trip count would otherwise let the
  scheduler sink into the last unrolled rows.
- **Ping-pong on one row stream.** `pingpong` with `q_groups=1` splits the
  block's waves into two halves that share the row buffers, the second half a
  barrier behind, so one half's MFMAs run while the other reads its fragments
  (two barriers per row). The row DMA is issued after the fragment reads,
  pinned there by scheduling barriers, so its address math runs under the read
  latency and the waitcnt pass does not drain it before every read. The mid
  barrier skips the LDS wait (each MFMA waits for its own fragment); one extra
  row buffer (`n_buffers = prefetch + 2`) keeps the refill clear of reads still
  in flight. Each segment starts staggered and ends realigned.
- **16-bit dW and tiled knobs.** The base tiled kernel adds into an fp32 dW
  that the caller zeroes and casts afterwards. Four epilogue modes remove
  those passes: `one_split` (one block per channel tile walks every segment, so
  the epilogue stores instead of adding; for small images with a large
  `C x K`), `one_split` + `dw16` (the store is in the activation dtype, one
  launch), `pk16` (atomic tiles add packed 16-bit pairs into the 16-bit dW,
  after a zero-fill), and `slab` (block `split` stores its fp32 tile into
  slab `split` of an `[n_splits][dW]` scratch that `WgradSlabFoldSpec`
  sums into the 16-bit dW, so no zero-fill and no cast). `pk16` sums every
  split's partial in fp16, so it is refused above 64 splits. A 16-bit dW
  binds through the direct wgrad signature
  (`conv_direct_args_signature(..., direction="wgrad", dw16=True)`: `D` in the
  activation dtype). Other knobs: `q_groups=4` and `pp_tight` (half ping-pong), `pp_sched`
  (schedule fences keep the ping-pong's next-row DMA setup inside the memory
  phase, and a row's DMA addresses are all formed before its first DMA),
  `row_tail` (auto launch
  runs whole unrolled blocks plus a tail of row tests instead of rounding `H`
  up), 16x16 wave tiles for 5x5, `gpack` (small groups: each wave owns a whole
  group), `unfold_n` above 4 for a 1xN layer run as its Nx1 exchanged view, and
  `l64` (segments address dY / X through descriptors rebased to their first
  image, so one launch covers a batch past the 2^31-byte buffer range).
- **Gather, grouped.** `grouped=True` stages only the X channels of the
  block's groups (a block owns whole groups of `cpg = kpg` in 8 / 16); the
  MFMA's cross-group products are computed and dropped by the epilogue.
  Output is the same partial slots plus `DwWgradFoldSpec`.
- **gfx950 depthwise wgrad knobs.** `xcd_pair` (`DwWgradLdsSpec`,
  `DwWgradMfmaSpec`; tag `xcdp`) re-keys the sibling channel tiles of one
  partition onto one XCD when `C` is not a multiple of the channel tile, so
  they share the 128-byte lines at the tile seam (a bijection only when 8
  divides the partition count; otherwise the launch is unchanged). The MFMA
  kernel adds `swz` (flip the 64-byte half of a staged 128-byte pixel row on
  odd column pairs so the transposed reads hit disjoint banks) and `adir`
  (every lane reads its channel's whole window itself, the four lanes of a
  channel sharing one address as an LDS broadcast, instead of a quarter each
  plus quad broadcasts). All default off and absent from the kernel name
  while off.
- **gfx950 AOT grid of the depthwise families.** On gfx950 the windowed
  depthwise forward and dgrad, the depthwise wgrad (LDS and MFMA) and the
  spatial depthwise forward build the measured per-cell knob sets
  (`_dw_trim_grid` in `kernels/conv/direct_aot_jobs.py`: a base subset plus
  the winners of a wider search, `adir`, `dma` / `wdma` among them) instead
  of the whole knob product; the other arches, and the cells the measurement
  did not cover, keep the full grid.
- **Partial slots + fold.** Same-address fp32 atomics serialize, and a
  depthwise `dW` has only a few thousand addresses, so the depthwise and gather
  kernels store one partial slot per partition with plain stores and
  `DwWgradFoldSpec` sums the partitions. In the sweep they are two-step plans:
  the pass writes the scratch `ws`, the fold reads it (kernargs `A, D, A_bytes,
  D_bytes, parts, channels`).
- **Batched 4x4x4 MFMA.** `mfma_f32_4x4x4_{f16,bf16}` runs 16 independent
  4x4x4 products per wave. `DwWgradMfmaSpec` gives each batch one channel: per
  input row and 4-column group, `A[s][k] = X[y][q0 + k + s - PAD]` (a Hankel
  window: the four lanes of a channel read a quarter each of its channel-major
  LDS row, share it with `quad_perm`, and build every A fragment with two
  `v_perm_b32`, the lane's tap shift being its byte selector) times
  `B[k][r] = dY[y + PAD - r][q0 + k]` from a register ring rotated one row per
  step. Rows arrive by LDS DMA in NHWC order and are transposed channel-major
  with `ds_read_b64_tr_b16`. `unfold_n` packs small images side by side in one
  column tile (pitch `max(Wo, Wo + KW - 1 - PAD, PAD + W)`, shared zero
  padding); when a unit is a whole image the prologue stages only PAD dY rows.
  `GroupedWgradMfmaSpec` gives each batch one 4-channel group and reads both
  operands straight from the staged NHWC rows (the tap shift is a row offset of
  the transpose-read addresses); `cpg = 8` adds a dY read with the group's
  halves swapped for the off-diagonal blocks.
- All the row-streaming kernels set the kernel attr `lds_alias_scopes`: every
  smem allocation gets its own alias scope, and the LDS DMA, the transpose
  reads and the vector LDS loads/stores (`smem_load_vN` / `smem_store_vN`) are
  tagged with it, so the waitcnt pass does not drain the in-flight LDS DMA
  before each LDS access.
- The validators gate on `lds_bytes()`, which counts what the builder
  allocates: ring slots rounded up to whole DMA instructions of every wave
  (plus the gather's 16-element transpose tail) and the reduction buffers.
  The LDS-DMA kernels (tiled, `DwWgradLdsSpec`, gather) also require a wave64
  target with 16-byte `buffer_load ... lds` (`async_lds_max_dwords >= 4`).

C++ engine twins: `rocke_build_direct_wgrad_tiled` (`library/cpp/instances/common/conv_direct_wgrad_tiled.cpp`,
also `rocke_direct_wgrad_pick_swizzle`), `rocke_build_dw_wgrad_{fold,cols,lds}`
(`conv_direct_dw_wgrad.cpp`), `rocke_build_direct_wgrad_gather`
(`conv_direct_wgrad_gather.cpp`), `rocke_build_wgrad_slab_fold` (the slab fold, in `conv_direct_wgrad_tiled.cpp`), `rocke_build_dw_wgrad_mfma`
(`conv_direct_dw_wgrad_mfma.cpp`), `rocke_build_grouped_wgrad_mfma`
(`conv_direct_grouped_wgrad_mfma.cpp`); byte-identity gated by
`library/tests/parity/conv_direct_grouped_emit.{c,py}` (configs 114+; auto
launch 359+; single-group ping-pong 364+; tiled knobs, slab fold and grouped
gather 371+; `pp_sched` and the `pk16` split cap 480+), Python IR golden
`conv_direct_wgrad/*` in `library/tests/test_conv_ir_golden.py`.
On-GPU numeric coverage: `TestDirectWgradAotKernelsCorrectness` in
`library/tests/test_direct_conv_correctness.py` (built on the cache probe,
launched on other shapes); the two-step plans:
`library/tests/test_direct_kernel_cache.py`. The tiled knobs and the grouped
gather have `library/tests/test_direct_wgrad_tiled_gather.py` (CPU: label
counts, kept-set tables, job round trip, kernel builds, `dw16` signature,
launch plans, refusals, the 1xN routes; GPU, gfx950 runner lane: atomic, `dw16`, `pk16`, slab + fold, `l64`,
grouped and dense gather against a float64 reference). On gfx950 (fp16 /
bf16) the direct AOT grid serves these variants per layer cell.

### gfx1250 WMMA and depthwise VALU direct wgrad

Source: `library/kernels/common/conv_direct_grouped.py`. Three weight-gradient
kernels of the direct-conv AOT sweep, all taking the
`conv_direct_arg_names("wgrad")` kernargs and accumulating in fp32. The two WMMA
kernels build for gfx1250 only; the depthwise kernel is VALU and builds for every
target at its wave size, but the AOT cache carries it for the wave32 targets only.

| Spec / variant | Builds for | Validator accepts | AOT cache carries | Output |
|---|---|---|---|---|
| `DirectConvWgradSpec(image_per_block=True)` / `direct_wgrad` | gfx1250 | dense and grouped, stride 1, `KH, KW <= 8` and within the accumulator and fragment register estimate of `_wgrad_image_reason` (budget `_WGRAD_IMG_VGPR_BUDGET`; C++ `rocke_wgrad_image_reason`): square filters up to 4x4 at one tile per wave, so 5x5 and 7x7 are refused | 3x3, `PAD` 0 and 1 | `ws_replicas` fp32 scratch slabs, or the zeroed fp32 `dW` at one replica |
| `DirectConvWgradSpec(small_c=True)` / `direct_wgrad_small_c` | gfx1250 | ungrouped, `kpg` a multiple of 8, any filter, stride and padding (channel counts baked) | 3-channel stems 3x3/s1 `PAD` 1, 3x3/s2 `PAD` 0 and 1, 7x7/s2, 4x4/s4, 14x14/s14, 16x16/s16; 4-channel 3x3/s1 `PAD` 1; fp16 64 -> 128 channels 3x3/s2 `PAD` 1 | `ws_replicas` fp32 scratch slabs |
| `DirectConvWgradSpec(small_c=True, small_k=True)` / `direct_wgrad_small_k` | gfx1250 | ungrouped, stride 1, square filter with one padding `0 <= PAD <= KH - 1`, `cpg` a multiple of 8 (channel counts baked) | 3x3/s1 `PAD` 1 output layers: fp16 64 -> 3, bf16 128 -> 3 and 320 -> 4 | `ws_replicas` fp32 scratch slabs |
| `DirectDepthwiseWgradSpec` / `direct_depthwise_wgrad` | every target at its wave size (wave64 on gfx9, wave32 on gfx11 / gfx12 / gfx1250) | depthwise (`cpg = kpg = 1`, channel count from the kernargs, a multiple of `chan_per_lane`), any stride and padding | every wave32 target (gfx11, gfx12, gfx1250): 3x3, 5x5 and 7x7, stride 1 and 2, `PAD` 0 and "same" | `ws_replicas` fp32 scratch slabs |

The plain wave32 port of `DirectConvWgradSpec` (`image_per_block=False`,
`small_c=False`) also builds for gfx1250 (dense and grouped, stride 1, filters up
to 8x8); the AOT cache does not carry it.

- **Image per block.** One workgroup per image and `k x c` tile on WMMA
  16x16x32, with register blocking (`wave_tiles_k` / `wave_tiles_c`),
  `rows_per_sync` input rows staged behind one barrier pair, a row split over
  grid y (`row_blocks`), an optional TDM ring (`tdm_stages`, llvm23 or
  llvm24) and an LDS-staged coalesced epilogue (`lds_epilogue`).
- **Small C.** A GEMM over the flattened `(r, s, c)` filter row, with
  vectorised X loads (`vec_x`), `sub_steps` staging, an optional uniform wave
  index (`uniform_wave`) and a pixel-range split over grid y (`row_blocks`).
- **Small K.** The small-C GEMM on the swapped problem, for output layers
  whose `kpg` is the small side: X is the 8-channel vector operand, dY is
  gathered at padding `KH - 1 - PAD` over X's pixels, and the epilogue writes
  the flipped filter tap, so X is read once instead of `KH * KW` times.
- **Depthwise VALU.** Lanes own `chan_per_lane` channels and accumulate the
  filter taps in fp32 registers (`r_split` splits the filter rows over wave
  groups), with an LDS reduction over the waves.
- **Two-stage reduction.** The blocks add into one of `ws_replicas` fp32 slabs
  with `buffer_atomic_fadd_f32` (the `tile.buffer_atomic_fadd_f32` IR op, with a
  cache policy; the kernels guard each atomic with `scf_if` because an atomic
  at the out-of-range sentinel faults on gfx1250, where a load reads 0),
  spreading the same-address atomics; the cached
  `direct_wgrad_reduce` helper (`WgradReduceSpec`, one binary per replica
  count) folds the slabs into `dW`. The run-from-cache plan zeroes the scratch
  (`DirectPlan.zeroed`) and launches both steps.
- A problem whose column padding differs from its row padding is refused
  (`direct_spec_for_problem`).

C++ engine twins: `rocke_dconv_wgrad_build_image`
(`library/cpp/instances/common/conv_direct_grouped_build_wgrad_image.cpp`),
`rocke_dconv_wgrad_build_small_c` (`conv_direct_grouped_build_wgrad_small_c.cpp`),
`rocke_build_direct_depthwise_wgrad` (`conv_direct_grouped_build_depthwise_wgrad.cpp`);
byte-identity gated by `library/tests/parity/conv_direct_grouped_emit.{c,py}`
(configs 318..358), Python IR golden `conv_direct_wgrad/gfx1250/*`. Served by the
direct-conv AOT cache (`--directions wgrad`), not the dispatcher.
On-GPU numeric coverage: `TestDirectConvWgradCorrectness` (gfx950, gfx1250) and
`TestDirectDepthwiseWgradCorrectness` (every arch the AOT grid caches the
depthwise kernel for, by `grid_caches_variant`, plus gfx950) in
`library/tests/test_direct_conv_correctness.py`; the launch plans:
`library/tests/test_direct_kernel_cache.py`.

### gfx1250 wave32 WMMA direct wgrad: dense, grouped, Toeplitz depthwise

Sources: `library/kernels/common/conv_direct_wgrad_wmma.py`,
`conv_direct_grouped_wgrad_wmma.py`, `conv_direct_dw_wgrad_wmma.py`. Three
weight-gradient kernels of the direct-conv AOT sweep (`--directions wgrad`) on
WMMA 16x16x32, gfx1250 only (the validators refuse every other arch). All take
the `conv_direct_arg_names("wgrad")` kernargs (dY on A, X on B) and accumulate
in fp32.

| Spec / variant | Serves | AOT cache carries | Output |
|---|---|---|---|
| `DirectWgradWmmaSpec` / `direct_wgrad_wmma` | dense (`groups = 1`), stride 1, `PAD <= K - 1`, one padding for both axes, `C`, `K` multiples of 8 (runtime) | 3x3, `PAD` 0 and 1, TDM copies | cascade `buffer_atomic_fadd_f32` into the zeroed fp32 `dW` |
| `GroupedWgradWmmaSpec` / `direct_wgrad_grouped_wmma` | grouped, `cpg = kpg` in (4, 8), 3x3, stride 1, one padding for both axes | 3x3, `PAD` 0 and 1 | partial slots, folded by `DwWgradFoldSpec` |
| `DwWgradWmmaSpec` / `direct_depthwise_wgrad_wmma` | depthwise (`cpg = kpg = 1`, `C % 8 == 0`), stride 1, any filter; the column padding may differ from the row padding (`PAD_W`) | 7x7 `PAD` 0 and 3; 1x31 `PAD` 0, `PAD_W` 15 | `ws_replicas` fp32 scratch slabs, folded by `direct_wgrad_reduce` |

- **Dense, streamed rows.** A block owns a `block_k x block_c` dW tile for all
  taps and walks a flat list of input-row steps (column chunk, image, row), cut
  into `n_split` runs so the block count does not depend on the image count; a
  run that starts inside an image first replays `KH - 1` steps with masked X
  rows to refill its register ring of dY fragments. Rows move into an LDS ring
  of `stages` buffers of `rows` rows, by TDM (`tdm`, issued by the first `2 *
  rows` waves) or by per-lane `global_load_async_to_lds`, and are read back with
  `ds_load_tr16_b128`; the tap shift is a whole-pixel read offset. `prefetch`
  reads the next row's fragments during the current WMMAs, `sched` fences the
  copies and reads ahead of them, `xcd` renumbers a 1-D grid so each XCD gets
  contiguous runs. The run-from-cache plan zeroes `dW` (`DirectPlan.zeroed`).
- **Grouped, block-diagonal.** 4 or 8 channels per group packed
  block-diagonally into the 16-wide WMMA operands; each partition stores a
  partial slot, and `DwWgradFoldSpec` sums them with the fold shape
  `direct_wgrad_fold_knobs` picks (`cols`, `slices`, `unroll`: narrower blocks
  and deeper unrolling for few outputs over many partitions; the defaults keep
  the original fold and its name). `is_valid_dw_wgrad_fold_spec` requires each
  knob to be at least 1 and `slices * cols <= 1024` threads.
- **Toeplitz depthwise.** One WMMA contracts 4 dY pixels of 8 channels: A is
  one-hot dY (row `8 t + c'`), B the 8 channels of X at row `y + rb + j` and
  column `q + s0 + s`, so D lands on `dW[c'][rb + j - t][s0 + s]`. Items of
  `rows` dY rows by `tile_q` columns are staged in LDS (NHWC, padded channel
  pitch); `prefetch` carries the next item's global loads in registers. The
  atomics go to replica `block % ws_replicas` of the scratch. It is the one
  wgrad variant in `PER_AXIS_PAD_VARIANTS`; every other wgrad variant refuses a
  problem whose column padding differs.

C++ engine twins: `instance_conv_direct_wgrad_wmma.h`,
`instance_conv_direct_grouped_wgrad_wmma.h`, `instance_conv_direct_dw_wgrad_wmma.h`
(`cpp/instances/common/conv_direct_{wgrad,grouped_wgrad,dw_wgrad}_wmma.cpp`),
the fold knobs in `conv_direct_dw_wgrad.cpp`; byte-identity gated by
`library/tests/parity/conv_direct_{wgrad,grouped_wgrad,dw_wgrad}_wmma_emit.{c,py}`.
Served by the direct-conv AOT cache, not the dispatcher.
On-GPU numeric coverage: `TestDirectWgradAotWave32Correctness` (dense and
grouped) and `TestDirectDepthwiseWgradWmmaCorrectness` (7x7, 1x31) in
`library/tests/test_direct_conv_correctness.py`; the launch plans:
`library/tests/test_direct_kernel_cache.py`.

## Img2Col

Source: `library/kernels/common/img2col.py`.

Materializes the implicit-GEMM A matrix `[M_gemm, K_gemm]`:

```python
@dataclass(frozen=True)
class Img2ColSpec:
    problem: ConvProblem
    tile_m: int = 64
    tile_k: int = 64
    block_size: int = 256
    name: str = "img2col"
```

Algorithm:

```text
1. One thread maps to one output element Y[m, k].
2. Reuse conv_implicit_gemm.make_a_descriptor for (m, k) -> NHWC.
3. Descriptor produces NHWC offset and validity.
4. Invalid padding lanes write zero (or skip).
5. Store Y[m, k].
```

Grid:

```text
grid_x = ceil_div(K_gemm, tile_k)
grid_y = ceil_div(M_gemm, tile_m)
grid_z = 1
```

Use for debugging, verification, and baselines. Generally not the fastest production conv path because it materializes the expanded matrix.

## Convolution Failure Modes

- Missing `pad("y")` / `pad("x")` in implicit K tails: numerically valid-looking but cross-slice offsets.
- Descriptor returns element offsets but buffer op expects byte offsets: shift left by 1 for fp16, by 2 for bf16, etc.
- False lanes are masked **after** a faulting pointer load — use the buffer-rsrc sentinel pattern instead.
- Async loader writes lane-contiguous LDS but consumer assumes padded / swizzled physical layout.
- K-packed MFMA fold packs S/C channels in the wrong order (close but not bit-correct).
- Direct conv circular accumulator slot is not reset after store.
- Staging loop sized in whole thread-passes without a scratch tail: the last pass writes past the LDS array into the neighbouring allocation (first output row correct, later rows wrong).
- C++ port folds two emitting builder calls into one argument list: C++ argument evaluation order is unspecified, so `arith.constant`s reorder and byte-identity breaks.
- Output descriptor uses NHWC instead of NHWK stride order.
- Benchmark compares implicit-GEMM graph mode to direct per-launch mode without labeling launch overhead.
- Output (or a multi-kernel pipeline's workspace) verified after a zero fill: an unwritten lane reads as 0 and hides the bug. Pre-fill dX and scratch with 0xFF bytes (NaN in fp16 and bf16), except where the kernel accumulates atomically into a zeroed output.
- Group offset applied twice: indexing a per-group tensor (last dim `kpg`) with an absolute channel index (`g*kpg + k`) passes every `groups == 1` test. Test grouped and ungrouped shapes.
- Eligibility or tiling policy fitted on a cohort that varied only some axes (size but not the channel ratio, one group count): the rule fails in the region the cohort never sampled. Sweep the channel-ratio, filter, group-count and image-size axes, and keep a disjoint hold-out set.
- A whole-image tile in an AOT kernel: the image height is a kernarg, so a build-time "whole image" is a fixed tile height that can be taller or shorter than the real image. Bound the rows at run time (`row_guard`, `row_exit`, the windowed kernel's row masks) and test images shorter and taller than the tile.
