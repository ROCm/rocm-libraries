# GEMM Instances

This page covers:

Core GEMM family (all under `instances/common/`):

- `gemm_universal.py`
- `batched_gemm.py`
- `grouped_gemm.py`

 GEMM extensions:

- `gemm_multi_d.py` -- CK Tile `19_gemm_multi_d`
- `gemm_multi_abd.py` -- CK Tile `22_gemm_multi_abd`

 GEMM variants (StreamK + flat / contraction):

- `streamk_gemm.py` -- CK Tile `40_streamk_gemm`
- `flatmm.py` -- CK Tile `18_flatmm`
- `batched_contraction.py` -- CK Tile `41_batched_contraction`

(core public symbols re-exported from `rocke.instances`;
the [gfx1250 NVFP4 API](#gfx1250-nvfp4-gemm) uses `rocke.instances.gfx1250`)

The main implementation is universal GEMM. Batched GEMM is a thin
wrapper. Grouped GEMM currently dispatches one universal GEMM kernel
per group. The / extensions are thin wrappers that
either (a) attach a `FusedEpilogue` for the multi-D variants, or
(b) wrap the existing batched body for the flatmm / contraction
variants. The StreamK GEMM is the only new kernel body --
v1 is a scalar inner-product + atomic-accumulate demonstration, with
the MFMA + cshuffle upgrade landing in a follow-on commit against
the stable `helpers.streamk` partitioner surface.

## Contract

Universal GEMM, `RCR` layout:

```text
C[M, N] = A[M, K] @ B[N, K]^T
A: row-major [M, K] (R)
B: row-major [N, K] (C means "logically column-oriented for B^T"; storage is [N, K] row-major)
C: row-major [M, N] (R)
```

Kernel ABI (`gemm_args_signature()`):

```text
A: ptr<f16, global> 8 bytes
B: ptr<f16, global> 8 bytes
C: ptr<f16, global> 8 bytes
M: i32 4 bytes
N: i32 4 bytes
K: i32 4 bytes
```

If `UniversalGemmSpec.batched=True`, the kernel reads `block_id_z` as batch and the ABI is extended:

```text
A, B, C, M, N, K, stride_a, stride_b, stride_c
```

`stride_*` are element strides (multiplied by `block_id_z` to derive the per-batch pointer).

## Spec Dataclasses

From `instances/gemm_universal.py`:

```python
@dataclass(frozen=True)
class TileSpec:
 tile_m: int
 tile_n: int
 tile_k: int
 warp_m: int
 warp_n: int
 warp_k: int = 1
 warp_tile_m: int = 32
 warp_tile_n: int = 32
 warp_tile_k: int = 16

 # Derived (raises if division is not exact):
 mfmas_per_warp_m -> tile_m // (warp_m * warp_tile_m)
 mfmas_per_warp_n -> tile_n // (warp_n * warp_tile_n)
 k_atoms_per_tile_k -> tile_k // warp_tile_k

Pipeline = Literal["mem", "compv3", "compv4", "wsp3", "wmma_v1", "direct_a"]
Scheduler = Literal["intrawave", "interwave"]
Epilogue = Literal["default", "cshuffle"]

@dataclass(frozen=True)
class TraitSpec:
 pipeline: Pipeline = "compv4"
 scheduler: Scheduler = "intrawave"
 epilogue: Epilogue = "cshuffle"
 pad_m: bool = False
 pad_n: bool = False
 pad_k: bool = False
 persistent: bool = False
 chiplet_swizzle: bool = False
 chiplet_wgm: int = 8
 chiplet_num_xcds: int = 8
 chiplet_chunk_size: int = 64
 waves_per_eu: Optional[int] = None

@dataclass(frozen=True)
class DataSpec:
 dtype_a: str = "fp16"
 dtype_b: str = "fp16"
 dtype_c: str = "fp16"
 dtype_acc: str = "fp32"
 layout: str = "RCR"

@dataclass(frozen=True)
class UniversalGemmSpec:
 name: str
 tile: TileSpec
 trait: TraitSpec = field(default_factory=TraitSpec)
 data: DataSpec = field(default_factory=DataSpec)
 wave_size: int = 64
 block_size: int = 0 # derived as warp_m * warp_n * warp_k * wave_size
 batched: bool = False
```

`TileSpec.warp_tile_*` are the MFMA atom dimensions; the chosen atom is `mfma_atom(data.dtype_a, warp_tile_m, warp_tile_n, warp_tile_k)`.

Shipped tile geometries cover `64..256 x 64..256 x 16..128` with warp grids `1x1, 2x1, 1x2, 2x2, 4x1, 1x4, 2x4, 4x2, 4x4`. MFMA atom set: 16x16x16, 16x16x32, 32x32x8, 32x32x16 f16. Pipelines: `mem`, `compv3`, `compv4`. Epilogues: `default`, `cshuffle`.

## Validation

`is_valid_spec(spec)` returns `(ok, reason)` and rejects unsupported combinations before IR build:

- target architecture support (gfx942 / gfx950 CDNA wave64, gfx1151 / gfx1201 RDNA wave32; `is_valid_spec(spec, arch="gfx950")` defaults to gfx950 but is arch-aware — the WMMA RDNA path is limited to the 16x16x16 atom, the `mem` pipeline (plus the `compv4` double buffer on gfx1201) and the `default` epilogue; the gfx1201 K-loop traits `lds_store_after_mma`, `group_m` and `k_stagger` are admitted on the WMMA path only, and the two loop traits only with the double buffer);
- dtype combinations supported by IR lowering and the MFMA atom catalog;
- supported layout string (`RCR` is the production family);
- `tile_m`, `tile_n` divisible by `warp_* * warp_tile_*`;
- `tile_k` divisible by `warp_tile_k`;
- no `pad_k` with `direct_to_lds`: the direct-to-LDS loader has no K mask;
- `block_size = warp_m * warp_n * warp_k * wave_size` consistent;
- LDS allocation under the per-block budget (arch-keyed via `ArchTarget.lds_capacity_bytes`: 160 KiB on gfx950, 64 KiB on gfx942 / gfx1151 / gfx1201);
- vector load widths divide tile shape;
- requested epilogue is implemented;
- scheduler and pipeline names are recognized.

K is a runtime argument, so nothing checks it. The VGPR loader without `pad_k`, and the direct-to-LDS loader always (it has no K mask, so `is_valid_spec` refuses it with `pad_k`), read whole `tile_k` tiles: with them K must be a multiple of `tile_k`, and of `tile_k * split_k` with split-K. Any other K returns wrong results with no error. The TDM loader (`tdm=True`) clips its last tile to K; a no-GPU test checks that each TDM K loop reaches that tile, but no device test has run a ragged K with it yet.

Validation is part of the performance story: many "optimizations" are illegal without preserving tile / atom / LDS invariants.

## Grid

```text
grid_x = ceil_div(N, tile_n)
grid_y = ceil_div(M, tile_m)
grid_z = batch if batched else 1
```

Tile origins:

```text
block_n0 = block_id_x * tile_n
block_m0 = block_id_y * tile_m
```

If `chiplet_swizzle=True`, both block IDs are remapped through `helpers/grid.py::super_tile_swizzle` (or its compile-time variant), keeping `chunk_size` consecutive logical workgroups on the same XCD. The launch grid is unchanged; the remap happens at kernel entry from the flattened blockIdx. Constants:

```text
NUM_XCDS_GFX942 = 8 # the 304-CU gfx942 part (the 228-CU part has 6)
NUM_XCDS_GFX950 = 8
```

`chiplet_wgm` is the WGM super-tile group size (default 8); `chiplet_chunk_size` is the WGs-per-XCD granularity (default 64).

`group_m > 0` (WMMA path, exclusive with `chiplet_swizzle`) applies the same super-tile walk without the XCD remap: `super_tile_swizzle_dynamic` groups `group_m` M-tiles and walks their N-tiles before the next group, so workgroups launched together share A and B panels in L2. The launch grid is unchanged.

## Thread / Warp Geometry

`helpers/geometry.py::WarpGrid` computes per-CTA constants:

```text
tid : 0..block_size-1
lane : tid % 64
warp_id : tid / 64
warp_m_idx, warp_n_idx
block_m_off, block_n_off
mfmas_per_warp_m, mfmas_per_warp_n
k_atoms_per_tile_k
```

Each workgroup owns one `tile_m x tile_n` output tile. Each warp owns a subregion. Each lane owns `c_per_lane * mfmas_per_warp_m * mfmas_per_warp_n` accumulator slots (4 for 16x16 atoms, 16 for 32x32 atoms).

## LDS Allocation

```text
A_smem: <f16, [tile_m, tile_k + lds_k_pad]>
B_smem: <f16, [tile_n, tile_k + lds_k_pad]>
```

For `pipeline="compv4"` (double-buffer), two slabs are allocated and indexed with a ping-pong slot. `lds_k_pad` defaults to `+8` on sync paths (avoid ds_read bank conflicts) and `0` on async paths (lane-contiguous LDS requirement).

The register-staged compv4 double buffer normally reserves enough LDS for two
resident workgroups per CU. `TraitSpec(lds_db_allow_1wg=True)` explicitly relaxes
that reservation to one workgroup, only on the gfx1201 WMMA compv4 path with a
default epilogue and without DirectToLDS. The allocation still charges both A/B
slabs using the actual padded row width:
`2 * (tile_m + tile_n) * (tile_k + lds_k_pad) * element_bytes <= 65536`.
The fp16/bf16 layouts `128x128x64` (2x4 waves), `256x128x32` (4x2 waves), and
`128x256x32` (2x4 waves) fit this policy with zero row padding; adding padding
to the first exceeds the capacity and is rejected rather than silently falling
back to a single buffer. The flag is also allowed when the tile already fits
two workgroups. It is default-off on every architecture: existing kernel names
and IR are unchanged. Opted-in names append `db1wg` after every other flag,
including the C dtype. Combine it with `lds_store_after_mma`, `group_m`, and
`k_stagger` only under those traits' existing validity rules.

`TraitSpec(global_addressing=...)` selects how the A/B global loads are
addressed. `"legacy"` (default) keeps the per-load 32-bit element index and
every existing kernel byte-identical. `"auto"` and `"global64"` route the loads
through `rocke.helpers.global_read`: each lane's row and column address is
bound once outside the K loop, and C offsets are formed in 64 bits. `"auto"`
chooses bounded buffer loads or full-width global loads once per workgroup
from the runtime `M`, `N` and `K`; `"global64"` always uses the full-width
path. Both are admitted only for the unpadded, non-batched gfx1201 FP16 RCR
compv4 kernel with the default epilogue and no split-K, persistence,
preshuffle, DirectToLDS, TDM or fused epilogue. Names append `addr_auto` or
`addr_global64`.

### gfx1201 `direct_a` pipeline

`TraitSpec(pipeline="direct_a")` selects a separate emitter
(`instances/common/gemm_direct_a.py`, C++ `rocke_build_direct_a_gemm`) for
gfx1201 RCR with the 16x16x16 WMMA atom and `warp_n == 1`. A and B are FP16 or
BF16 (the same type); C is that type, or FP32 (`DataSpec(dtype_c="fp32")`),
which stores the fp32 accumulator unrounded and halves the C span limit:

- each wave owns its M rows and loads its A fragments from global memory in
  the matrix operand layout, so A never enters LDS and is never read twice;
- B goes through one LDS buffer, which the waves of a group share. The next B
  tile is stored after the last K atom's LDS reads and before that atom's
  matrix operations, between two workgroup barriers;
- when the tile's accumulators and fragments leave room
  (`direct_a_local_prefetch`), each K atom's B fragments are read one atom
  ahead;
- a one-wave tile (`warp_m == 1`) shares its B tile with no other wave, so
  when two tiles of both operands' fragments fit the register file
  (`direct_a_direct_b`) it reads B straight into registers, one tile ahead,
  exactly as it reads A. Its K loop has no LDS traffic and no barrier, and
  its LDS holds nothing but the split-K exchange. The choice follows from the
  tile alone, so a spec always builds the same kernel;
- A, B and C go through bounded buffer resources. A load past the end of A or
  B reads zero and a store outside C is dropped, so the grid is
  `ceil(N / tile_n) x ceil(M / tile_m)` and M and N need not divide the tile;
- K is whole 16-element atoms, not whole tiles. The whole tiles run first and
  a partial last tile after them; its atoms past K load zero from both
  operands, so only the prologue and that one loop trip carry the masks;
- `TraitSpec(row_strides=True)` appends `(lda, ldb)`, the row strides of A and
  B in elements, to the `(A, B, C, M, N, K)` arguments. C stays packed. Names
  append `ld`;
- `TraitSpec(split_k=S)` with `S > 1` makes the block S groups of `warp_m`
  waves (`block_size = 32 * warp_m * S`, spelled out in the spec). Every group
  computes the same output tile over its own part of K, from its own B tile;
  the groups after the first then store their accumulators to LDS and the
  first adds them and stores C. Each group runs `K // (S * tile_k)` whole
  tiles, and the elements they leave go one tile to each group as its last,
  masked, tile, so the loop bounds and the barriers are the same in every
  group. The grid, the arguments and the launch contract are the unsplit
  kernel's. Names append `spk<S>`. This is the lever for a long K loop over an
  output too small to fill the machine: S times the waves in one launch. Where
  B tiles are in LDS the accumulator exchange takes their bytes, between two
  barriers; a one-wave tile needs only the barrier between the stores and the
  reads, and up to 32 groups fit. C can differ from the unsplit kernel's in
  the last bit, because S partial fp32 sums are added where one accumulator
  ran through K.

The traits it reads are `group_m`, `k_stagger` / `k_stagger_step`,
`lds_swizzle`, `row_strides`, `split_k` and `waves_per_eu`; every other
non-default trait is rejected. Keep `lds_swizzle` on: without it the B fragment
reads of a tile that keeps B in LDS conflict
in LDS and the kernel is much slower. The swizzle keys a B row on the
128-byte window it falls in (`wmma_lds_swizzle_row_shift`), so a tile whose
B rows are shorter than 128 bytes still spreads its reads; the gfx1201 compv4
swizzle uses the same key. The validator
rejects a tile whose accumulators, fragments and pending B vectors do not fit
the register file; such tiles build but spill inside the K loop.

The launch contract is `K % 16 == 0`, `lda >= K` and `ldb >= K` (exactly K
without `row_strides`), and every byte span below 2 GiB with M and N rounded
up to whole tiles; `direct_a_launch_supported(spec, M, N, K, lda, ldb)` checks
it and dispatch applies it.

Row strides and the memory system. One A fragment load touches 16 rows. When
the rows are 16 KiB apart (16-bit elements at a stride that is a multiple of
8192) they alias in the caches and the kernel is slow, whatever the tile. A
caller that owns the allocation avoids that with a padded stride and
`row_strides`; B's stride matters as much as A's. `k_stagger` starts the
workgroups that share rows at different K tiles. Keep the step at one tile:
a longer step spreads them further than the caches keep the shared rows, and
on large outputs with a long K the kernel then falls far behind on some row
strides.



LDS allocations are part of the algorithm. They control:

- coalesced writes from global / buffer loads;
- bank-conflict behavior on MFMA feeder reads;
- vector width of stores / loads;
- compatibility with async load lane-contiguous writes.

## Data Movement

`pipeline in ("mem", "compv3")`: sync path via `CoalescedTileLoader` (`buffer/global load -> VGPR -> LDS store`).

`pipeline = "compv4"`: async path via `AsyncTileLoader` (`raw_ptr_buffer_load_lds`), double-buffered, with `s_waitcnt(vmcnt=0)` before each MFMA phase consumes the freshly-loaded slab.

GEMM descriptor (`make_global_view + make_tile_window`):

```text
A_view.tile(origin=(block_m0, k0)).load_vec(...)
B_view.tile(origin=(block_n0, k0)).load_vec(...)
```

Tail predicates guard `block_m0 + row < M`, `block_n0 + row < N`, `k0 + col < K`. The buffer-resource path routes invalid lanes to `INT32_MAX` so the DW3-bounds-checked load returns zero.

## Compute Loop

```text
acc = zero f32 accumulators (one vector per warp's MFMA fragment)

for k0 in scf_for(0, K, tile_k):
 load A tile (sync or async)
 load B tile (sync or async)
 s_waitcnt + sync as needed

 for kk in static_for(0, tile_k, atom.k):
 for warp_m fragment in static_for(...):
 A_frag = smem_load_vN_f16(A_smem, ...)
 for warp_n fragment in static_for(...):
 B_frag = smem_load_vN_f16(B_smem, ...)
 for output fragment in static_for(...):
 acc = atom.emit(b, A_frag, B_frag, acc)
 schedule_policy.emit_after_mfma_step(b, atom_idx)

 yield updated acc
```

`scf_for_iter` carries the per-lane accumulators across the K loop. `static_for` (Python-time unrolling) is used inside the K tile to keep the MFMA / DS_READ schedule visible to the scheduler.

`scheduler in ("intrawave", "interwave")` selects the `SchedulePolicy` flavor (intra-wave or inter-wave overlap groups).

## Epilogue

`epilogue = "default"` (`DirectEpilogue`):

```text
for each acc vector:
 for each slot i:
 (row_off, col_off) = atom.lane_to_output(b, lane, i)
 g_m = block_m0 + warp_m_off + row_off
 g_n = block_n0 + warp_n_off + col_off
 with scf_if(g_m < M and g_n < N):
 v = b.cast_f32_to(acc_slot, F16)
 C[g_m, g_n] = v
```

`epilogue = "cshuffle"` (`CShuffleEpilogue`):

```text
1. truncate each accumulator slot to f16 (vec_trunc_f32_to_f16 packs 4 floats -> 4 halves)
2. store into a tile_m x tile_n LDS scratch using atom.lane_to_output
3. b.sync()
4. cooperatively load contiguous chunks from LDS (one or two vectors per thread)
5. buffer_store_vN_f16 to C in coalesced order
```

Never swap atom shape without also revisiting `lane_to_output` and the epilogue vectorization width.

## Compiler Settings

Per-kernel attributes:

```text
kernel.attrs["max_workgroup_size"] = block_size
kernel.attrs["waves_per_eu"] = (lo, hi) # only when set on TraitSpec
```

Pointer params carry `noalias`, `readonly`, `writeonly`, `align`, `dereferenceable` metadata where applicable.

`compile_kernel(spec_built_kernel)` returns a `KernelArtifact` with HSACO + LLVM text + timings.

## Batched GEMM

`instances/batched_gemm.py::BatchedGemmSpec` is a thin wrapper:

```text
BatchedGemmSpec(name: str, tile: TileSpec, trait: TraitSpec = field(default_factory=TraitSpec),
 wave_size: int = 64, ...)
build_batched_gemm(spec) -> KernelDef # delegates to build_universal_gemm
batched_gemm_signature(spec) # A,B,C,M,N,K,stride_a,stride_b,stride_c
batched_gemm_grid(M, N, batch, spec) # (gridx, gridy, batch)
```

`name` is required and feeds the kernel symbol. The MFMA / LDS / epilogue body is identical to universal GEMM.

## Grouped GEMM

`instances/grouped_gemm.py`:

```text
GroupedGemmProblem(M, N, K, A_ptr, B_ptr, C_ptr)
GroupedGemmSpec(name: str, tile: TileSpec, trait: TraitSpec, wave_size: int = 64, ...)
GroupedGemmLauncher(spec, hsaco) # owns one universal GEMM launcher
grouped_gemm_problems(spec, problems) # validates shape list
```

`name` and `trait` are both required for `GroupedGemmSpec` (unlike universal/batched GEMM, which default `trait`).

Current shipped behavior:

```text
build_grouped_gemm(spec) -> universal GEMM kernel
GroupedGemmLauncher.__call__(problems) -> loop:
 for p in problems:
 launcher(per-group args, config=cfg(grid=p.grid))
```

This is multi-launch grouped GEMM: one HSACO, one persistent `KernelLauncher`, one launch per group. A planned single-launch persistent / group-indexed variant is documented but not shipped — primitives such as atomics (`global_atomic_add_f32`) exist, but the group-indexed scheduler is not implemented.

## Multi-D GEMM `instances/gemm_multi_d.py::GemmMultiDSpec` and `build_gemm_multi_d`
match CK Tile `19_gemm_multi_d`. The kernel computes
``E = f(A * B, D_0, D_1, ..., D_{n-1})`` where ``f`` is a fused
elementwise chain over the GEMM accumulator and N D tensors of the
same ``(M, N)`` shape. Implementation re-uses
`build_universal_gemm` + a `FusedEpilogue` whose op chain is one
`ResidualAdd` / `ResidualMul` per D operand.

Per-D op is chosen from ``{"add", "mul"}``; ``num_d`` up to 8.
Requires `epilogue="cshuffle"` on the base spec (the default epilogue
doesn't have the fused-op hook).

## Multi-A/B/D GEMM `instances/gemm_multi_abd.py::GemmMultiAbdSpec` matches CK Tile
`22_gemm_multi_abd`. In v1 only ``num_a == num_b == 1`` is supported
(the kernel delegates to `build_gemm_multi_d`); the load-time
`AElementWise` / `BElementWise` combine is a v2 follow-on. The spec
surface accepts ``a_operands`` / ``b_operands`` tuples today so
callers can write the intended kernel shape and pick up the v2 path
automatically when it lands.

## FlatMM `instances/flatmm.py::FlatMMSpec` matches CK Tile `18_flatmm`. CK Tile's
FlatMM is a batched matmul with preshuffled B; v1 re-uses the
`build_batched_gemm` body verbatim with a `rocke_flatmm` kernel-name
prefix so a sweep / dispatcher can distinguish the two
configurations. The ``preshuffle_b`` field is on the spec surface
today and rejected at build time; it wires through with the
preshuffle-B helper (which also feeds the FP8 block-scaled GEMM).

## Batched Contraction `instances/batched_contraction.py::BatchedContractionSpec` matches CK
Tile `41_batched_contraction`. Generalises `batched_gemm` to *arbitrary
leading-batch ranks*: ``(B_0, ..., B_{r-1}, M, K) x (B_0, ..., B_{r-1},
K, N) -> (B_0, ..., B_{r-1}, M, N)``. v1 flattens the leading
batches into ``batch = product(batch_shape)`` on the host side and
delegates to `build_batched_gemm`; the launcher uses the standard
``(stride_a, stride_b, stride_c)`` arg trio.

## Block-scaled GEMM `instances/block_scale_gemm.py::BlockScaleGemmSpec` matches CK Tile
``38_block_scale_gemm``. The unified spec collapses the upstream
example's 29 preconfigured variants into one
``(quant_mode, mantissa_dtype, preshuffle_b, group_size_mnk)`` knob
set. v1 ships scalar-inner kernels for
``{aquant, bquant, abquant} x {fp8e4m3, bf8e5m2}`` (6 configurations,
all f32 output); the i4 mantissa variants and the
``preshuffle_b=True`` path require the v2 MFMA-based body
(against the same spec surface). The shipped FP8 / BF8 MFMA atoms
(``mfma_f32_16x16x32_fp8`` / ``_bf8`` and the 32x32x16 siblings) and
helpers (``i4_dequant``, ``mx_scale``, ``preshuffle``) are the
pieces the v2 body composes.

Each output is scaled with the A scale of its own row and the B scale of its
own column. A lane of the 16x16 MFMA loads A from one row but holds outputs
of four rows (``MfmaAtom.lane_to_output``), in general not that one, so it
loads one A scale per output it holds and one B scale for its column.

## gfx1250 NVFP4 GEMM

[`gfx1250/nvfp4_gemm.py`](../../python/rocke/instances/gfx1250/nvfp4_gemm.py)
provides a packed-input, RCR GEMM builder. A and B contain low-nibble-first
E2M1 FP4; each group of 16 values along K has an encoded E4M3 block scale.
Two runtime FP32 tensor dequantization factors scale the FP32 accumulator
before BF16 or FP16 output conversion. Both epilogues preserve the FP32
multiplication boundary with an optimization barrier.

Import the public API from `rocke.instances.gfx1250`:

| Symbol | Contract |
| --- | --- |
| `NvFp4GemmSpec` | Frozen spec with `name`, `M`, `N`, `K`, and `dtype_c` (`bf16` by default; `fp16` or its `f16` alias) |
| `is_valid_nvfp4_gemm_spec` | Returns `(ok, reason)` for the spec and explicit/default `gfx1250` target |
| `build_nvfp4_gemm` | Builds a `KernelDef`; rejects unsupported specs before IR construction |
| `nvfp4_gemm_signature` | Returns the pointer, dimension, and runtime tensor-factor argument contract |
| `nvfp4_gemm_grid` | Returns the launch grid for fixed 16x16 output tiles; `spec.block_size` gives the wave32 block size |

```python
from rocke.instances.gfx1250 import NvFp4GemmSpec, build_nvfp4_gemm

spec = NvFp4GemmSpec("nvfp4", M=32, N=48, K=256, dtype_c="bf16")
kernel = build_nvfp4_gemm(spec, arch="gfx1250")
```

M and N must be positive multiples of 16; K must be a positive multiple of
128. A and B use contiguous uint8 storage `[M, K/2]` and `[N, K/2]`.
A-scale storage is uint8 `[M, K/16]`; B-scale storage is uint8 `[K/16, N]`.
C is row-major BF16 or FP16 `[M, N]`. Kernel symbols carry operation/codegen
knobs and a specialization suffix for baked addressing and unroll constants;
M is launch-grid metadata and does not distinguish the generated body.
Changing this symbol spelling requires regenerating cached named artifacts.
The ordered kernel ABI is:

```text
A, B, A_scale, B_scale, C, M, N, K, A_tensor_scale, B_tensor_scale
```

The last two arguments are FP32 multiplicative dequantization factors.
Callers holding quantization multipliers must supply their reciprocals.
The [NVFP4 input contract](../../python/rocke/examples/gfx1250/gemm/NVFP4.md)
details packing, factor validation, scale-buffer layout, and verifier commands.

The builder selects the shared FP4/E4M3/SCALE16 tensor-scale path.
It is an untuned standalone builder/example; dispatcher registration and
production routing are deferred. The complete spec-to-kernel builder is
Python-only; C++ lowers its serialized IR through LLVM. HIP compilation uses
Python-generated source only; complete native HIP NVFP4 compilation remains
outside this API's supported scope. Both HIP lowerers support the isolated
single-output inline-assembly barrier and reject malformed barrier attributes.
NVFP4 LLVM emission supports `llvm23` and `llvm24`;
older emission flavors reject this path. Numerical verification uses bounded
exact fixtures and establishes neither arbitrary-input accumulation behavior
nor performance. Quantization, foreign scale-layout conversion, partial tiles,
and a dynamic K loop remain separate work.

## MX GEMM `instances/mx_gemm.py::MxGemmSpec` matches CK Tile ``42_mx_gemm``. Uses
the OCP MX-spec shared-exponent format: each 32-element mantissa
block carries one 8-bit biased E8M0 scale (bias 127). It reads fp8 and bf8
mantissas with ``group_k=32``; fp4 / fp6 mantissas are not supported yet.

The scales follow the OCP MX spec: the E8M0 byte is an unsigned
biased exponent, codes 0..254 mean exactly ``2^(code - 127)`` (code 0
is the f32 subnormal ``2^-127``) and code 255 means NaN.

Operands: ``A`` is ``(M, K)`` and ``B`` ``(K, N)``, row-major. Both scale
tensors are K-major: ``AScale`` is ``(K / 32, M)`` and ``BScale``
``(K / 32, N)``, so one group's codes for consecutive rows (columns) are
consecutive bytes. ``C`` is ``(M, N)`` f32. ``M`` must be a multiple of 4.

### MX GEMM numerics: within the GEMM tolerance, with IEEE special values

Write ``ea``, ``eb`` for the unbiased exponents of a group's A and B scale
codes and ``exact`` for the exact result. Every output is within

```
|C - exact| <= 1e-3 * sum_k |a_k b_k| 2^(ea + eb) + (K / 32) * 2^-126
```

(the runbook GEMM tolerance, section 1.4, relative to the size of the terms)
and IEEE special values hold: a NaN scale code or a NaN input element gives
NaN, also on a block of zeros.

Whether an output is finite depends on the scaled group terms
``T_g = 2^(ea + eb) * sum_{k in group g} a_k b_k`` and their running sums
``T_0 + ... + T_g`` in K order, the values an f32 accumulator holds:

* **Finite while they stay in range.** As long as every ``T_g`` and every
  running sum stays within the f32 range, the output is finite (and within the
  tolerance), even when single scaled products are far beyond it: the scaling
  never overflows on its own.
* **Inf or NaN once one overflows.** Once a term or a running sum is beyond the
  f32 range, the output may be Inf or NaN, even if later groups bring the exact
  result back into range (``+Inf`` then ``-Inf`` gives NaN). Any GEMM that
  accumulates in f32 behaves this way.

The outputs are not bit-exact: the matrix cores sum a group's products with
their own rounding, which differs between targets.

Why the scaled product is never formed as one float: ``2^(ea + eb)`` spans
``2^-254..2^254``, far wider than f32. Multiplying two decoded scales overflows
to Inf (and ``0 * Inf`` to NaN) or flushes to zero even when the output is an
ordinary f32.

### MX GEMM structure

One wave computes a 32x32 output tile; a workgroup holds
``block_tile_m / 32 x block_tile_n / 32`` waves side by side. The workgroup
tile has a default (see ``MxGemmSpec``) and is a tuning knob, chosen per shape
and target: any pair of multiples of 32 up to the target's workgroup size
(1024 threads, 16 waves, on gfx942 and gfx950). The waves of one tile row read the
same A rows, and those of one tile column the same B rows, at about the same
time, so that they can share those reads in the vector L1 cache.
Operands come through buffer descriptors: each lane's offsets stay in
registers for the whole K loop and the K step is a scalar offset. Waves past
the edge of C do nothing; stores past it are dropped.

How the scales are applied depends on the target:

* **Targets with the E8M0-scaled MFMA (gfx950).** One ``32x32x64`` scaled MFMA
  per two groups; each lane passes the scale byte of the A row and of the B
  column (and group) it loads, so every output gets its own row's and column's
  scales. The instruction scales each product before it sums them, so a large
  enough code pair could overflow a product whose sum is finite.
  :func:`rocke.helpers.mx_scale.largest_safe_mx_scale_code` gives the largest
  code both sides may have before a sum of 64 scaled products can come within
  a binade of the f32 overflow threshold. Each lane tracks the largest code it
  passed; if any lane of the wave saw a larger one (the NaN code included), the
  wave computes its tile again the second way and stores that. Real MX data
  sits far below the bound, so the second pass is the rare path. A K that is
  not a multiple of 64 leaves one group, added the second way.
* **Every target (gfx942 always).** Per group, two ``32x32x16`` fp8 / bf8
  MFMAs give each output's unscaled dot product, at most
  ``32 * largest^2`` in magnitude, and
  :func:`rocke.helpers.mx_scale.add_mx_scaled_dot` adds it as
  ``ldexp(dot, ea + eb)``: one rounding, correct for every pair of codes
  (beyond the f32 range it is the infinity or zero of its sign), with the A
  scale of each output's row and the B scale of its column. A NaN code makes
  the term NaN. The group is added one iteration late so the scale arithmetic
  never waits on a load issued in the same group.

## FP8 / BF8 MFMA atoms `helpers/atoms.py` adds four FP8 / BF8 MFMA atoms paired with the
existing fp16 catalog:

| Atom | Per-lane A / B | Per-lane C | gfx target |
|---|---|---|---|
| ``fp8_16x16x32`` | ``<8 x fp8e4m3>`` | ``<4 x float>`` | gfx940+ |
| ``bf8_16x16x32`` | ``<8 x bf8e5m2>`` | ``<4 x float>`` | gfx940+ |
| ``fp8_32x32x16`` | ``<8 x fp8e4m3>`` | ``<16 x float>`` | gfx940+ |
| ``bf8_32x32x16`` | ``<8 x bf8e5m2>`` | ``<16 x float>`` | gfx940+ |

Lookup: ``mfma_atom("fp8", 16, 16, 32)`` (also accepts the alias
``mfma_atom("fp8e4m3", 16, 16, 32)``). The IRBuilder accepts the
operand vectors as ``<8 x fp8e4m3>`` / ``<8 x bf8e5m2>``; the lowering
bitcasts to ``<2 x i32>`` at the LLVM intrinsic boundary
(``llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8`` and family). The mixed-
precision variants (``fp8.bf8`` / ``bf8.fp8``) are reachable by
bitcasting the operand vectors manually before calling the same
intrinsic family.

## StreamK GEMM `instances/streamk_gemm.py::StreamKGemmSpec` matches CK Tile
`40_streamk_gemm`. The kernel uses
`helpers.persistent.persistent_tile_for_each` to pull macro tiles
``(m_tile, n_tile, k_iter)`` from a global counter via
`global_atomic_add`, then `helpers.streamk.emit_streamk_decode` to
decode the linear macro-tile id. The partial K-iter contributions
to a shared ``(m_tile, n_tile)`` output land via the chosen
`StreamKReductionStrategy`:

* `Atomic` -- every CTA `global_atomic_add(Cf32, ..., partial)` into
 a shared f32 workspace. Simple, requires a finalisation pass to
 convert f32 -> output dtype. v1 implements this end-to-end.
* `Reduction` -- cooperative + flag-table reduction; the last
 contributor performs the conversion in-kernel. Spec accepts it
 today; builder rejects it until the helper lands.

v1's *inner* GEMM is a scalar per-thread inner-product (no MFMA) --
intentionally simple so the StreamK *infrastructure* (partitioner +
persistent + atomic) ships end-to-end in a reviewable kernel
(~150 LOC). The MFMA + cshuffle upgrade follows; the partitioner +
atomic surface stay stable. Workspace required:
``4 * M * N + 4`` bytes (Cf32 + Counter).

## Per-Spec Naming

`UniversalGemmSpec.kernel_name()` produces a deterministic name:

```text
<spec.name>_t<tm>x<tn>x<tk>_w<wm>x<wn>x<wk>_wt<wtm>x<wtn>x<wtk>_<pipeline>_<scheduler>_<epilogue>[_pad][_pers][_bat]
```

This name is used as the HSACO function symbol and the manifest's `kernel_name`.

## GEMM Performance Levers

Ordered roughly by impact on the bake-off path:

- atom shape (`32x32x16` over `32x32x8` halves the K-loop trip count);
- tile geometry (`tile_m, tile_n, tile_k`);
- warp grid (`warp_m x warp_n`);
- LDS K-pad and read pattern;
- epilogue (`cshuffle` vs `default`);
- async vs sync load (`compv4` vs `compv3` vs `mem`);
- scheduler policy;
- chiplet swizzle (L2 reuse on multi-die GPUs);
- waves_per_eu hint;
- launch mode (per-launch vs HIP graph amortized).

Controlled experiment rule:

```text
Change one lever, verify correctness, inspect IR/ISA/resources, then benchmark.
```

See `optimization/optimization_runbook.md` (the loop is §0 "The Loop"; the lever catalog is §12.1) and `optimization/runbook_compliance.md` for the empirical conv pass that applies five levers in series.

## Failure Modes

- K-packed atom uses wrong A/B lane packing (numerically close but not bit-correct).
- Epilogue still assumes old atom lane layout after atom change.
- LDS allocation exceeds budget (`is_valid_spec` should reject; if it doesn't, the kernel fails at launch with `hipErrorInvalidValue`).
- `tile_k` not divisible by `atom.k` or loader vectorization assumptions.
- Direct epilogue scalarizes stores and hides compute gains in the next experiment.
- Async path consumes LDS before `s_waitcnt(vmcnt=0)` (intermittent corruption).
- Tail masks protect values but not invalid pointer loads (use buffer-rsrc, not plain pointer loads).
- Batched stride passed in elements vs bytes mismatch.
- Benchmark includes module-load overhead when comparing to warm kernels (use `time_launches` against a persistent `KernelLauncher`).
