# rocKE Tiling -- Architecture

**Audience:** contributors and kernel authors who need the structure of `rocke.tiling` before they read
an interface reference.
**Scope:** the package `rocke.tiling` (`platform/python/rocke/tiling/`) and the kernels written with it.
**Companion docs:** `tiling_atoms_api.md` (the interface of the atom layer), `tiling_api_surface.md`
(the interface of the operand layer), `tiling_api_contract.md` (the rules for the public surface).

---

## 1. Purpose

`rocke.tiling` is the tiling language of rocKE. A kernel author describes tiles, data movement,
matrix instructions, synchronization and loop placement with typed Python objects. The objects emit
rocKE IR through the `IRBuilder` `b`. The author does not write wait counts, LDS offsets, swizzle
formulas, lane index math or architecture branches.

The package has two authoring styles:

- **Operand style.** `TileMma` plus the verbs `load_fragment`, `store_fragment` and `fill_fragment`.
  The author states tiles and layouts. LLVM schedules the instructions. Use this style for a
  correct kernel with any layout, any rank and ragged edges.
- **Atom style.** Copy atoms, movers, operand readers, `MmaAtom`, `SyncLedger` and a pipeline class.
  The author states which data path and which loop form a kernel uses. The atoms fix the
  instruction order of the hot loop. Use this style for a kernel that must match a hand-tuned kernel
  instruction for instruction.

Both styles share one substrate: the same descriptors, the same MMA resolution and the same
coordinate graphs.

---

## 2. Layers

The package has five layers. A layer uses only the layers below it.

```
+--------------------------------------------------------------------------------------------+
| KERNELS        rocke.kernels.gemm.atom_*            (atom style)                            |
|                rocke.helpers.tiling.kernels.*       (operand style, hand-written controls)  |
+--------------------------------------------------------------------------------------------+
| PLACEMENT      pipeline.py   KLoop, SlabPipeline, TwoSlotPipeline, RingPipeline,            |
|                              MidBarrierRing, PingPongRing, *Placement                       |
+--------------------------------------------------------------------------------------------+
| ATOMS          copy.py       G2R R2L L2R G2L L2RT, movers, operand readers, GlobalMatrix    |
|                mma_atom.py   MmaAtom, KPack                                                 |
|                sync.py       SyncLedger, Token, barrier, fence, priority, audit_ring_waits  |
|                grid.py       BlockMap, WaveGrid                                             |
|                epilogue.py   AccLayout, C movers, BiasActivation, cast                      |
|                lds_tile.py   LdsTile, lds_buffer, lds_addresses                             |
|                swizzle.py    XorSwizzle, conflict search                                    |
|                kpack.py      KPermutation, check_k_pack                                     |
+--------------------------------------------------------------------------------------------+
| OPERAND LAYER  mma/          TileMma, TileMmaPlan, TileMmaDriver, LayoutStyle               |
|                descriptors.py fragments.py emit.py memory.py layouts/ transforms/           |
|                scheduling.py                                                                |
+--------------------------------------------------------------------------------------------+
| SUBSTRATE      encoding.py register_mapper.py tensor_transforms/ traits/                    |
+--------------------------------------------------------------------------------------------+
| FACTS          device.py (DeviceProfile)  budget.py (Resources, checked_budget)             |
|                rocke.core (ArchTarget, IRBuilder, lower_llvm.plan_smem)                     |
+--------------------------------------------------------------------------------------------+
  Side tools (read the layers, emit no kernel code): analysis/, probes/, visualization/,
  lds_conflict.py, layout_optimizer.py, tiling_recorder.py, rocke.analysis.exposure,
  rocke.analysis.hot_loop
```

### 2.1 Substrate

| Module | Job |
|---|---|
| `encoding.py` | `WarpDistributionEncoding`: the raw lane x register -> coordinate encoding. |
| `register_mapper.py` | `RegisterMapper`: pure-int evaluation of an encoding. Internal. |
| `tensor_transforms/` | Coordinate graphs with 8 node kinds, split element addresses, derived bound checks. See `tensor_transforms_api.md`. |
| `traits/` | The MMA instruction catalog (`mma_traits.json`) and its loader. |

### 2.2 Operand layer

| Module | Job |
|---|---|
| `descriptors.py` | `TensorDesc`, `TensorWindow`, `make_tensor_desc`, `make_window`, `check_gemm_shapes`, `TensorDesc.reinterpret`. |
| `fragments.py` | `TileDesc` (logical -> register layout) and `Fragment` (registers of one tile). |
| `emit.py` | The IR verbs: `load_fragment`, `store_fragment`, `fill_fragment`, `lds_allocation`. |
| `mma/` | `TileMma` resolves the instruction and the A, B, C layouts for a target and drives the atom grid. |
| `memory.py` | The cooperative global -> LDS bridge that a `LayoutStyle` composes. |
| `layouts/` | `make_tile_desc`: author a non-MMA layout. |
| `transforms/` | Read-only observers (`mma_pair_k_aligned`, `derive_c_distribution`, ...) and `transform_fragment`. |
| `scheduling.py` | `InstrClass`, `derive_sched_group_counts` for `sched_group_barrier` cadences. |

The package root `rocke.tiling` re-exports the operand layer. `tiling_api_surface.md` documents it.

### 2.3 Atom layer

An atom is one public operation with a declared width, a declared hardware counter, and the
architecture fact that allows it. The atom plan
(`atom_implementation_plan.md`, AICK-3607) defines eight groups, A1 to A8. The module docstrings use
the ids A3 to A7.

| Group | Module | Main names | Job |
|---|---|---|---|
| A1 layout | `lds_tile.py`, `swizzle.py`, `kpack.py`; `tensor_transforms.chain_graphs`, `TensorDesc.reinterpret` | `LdsTile`, `XorSwizzle`, `KPermutation` | Where an element sits in LDS. Which K order a wide read gives. Graph and byte-view operations. |
| A2 tensor and view | `descriptors.py`, `fragments.py` (operand layer) | `make_tensor_desc`, `make_window`, `TileDesc` | Where a tensor sits and which box a tile covers. See the note below the table. |
| A3 copy | `copy.py` | `G2R`, `R2L`, `L2R`, `G2L`, `L2RT`, `RegStagedTileCopy`, `AsyncLdsTileCopy`, `AsyncLdsKRowCopy`, `AsyncLdsRowCopy`, `RegTransposeTileCopy`, `MmaOperandReader`, `MmaOperandTrReader`, `MmaOperandTrReader32`, `MmaOperandVReader`, `MmaOperandLoad` | Move a tile between memory spaces. Read the operands of an MMA. |
| A3 R2G movers | `epilogue.py` | `DirectStore`, `LdsStagedStore`, `PermlaneWideStore`, `FragmentStore` | Store the accumulators to C. |
| A4 compute | `mma_atom.py`, `epilogue.py`, `reduce.py`, `softmax.py`, `predicate.py` | `MmaAtom`, `KPack`, `AccToOperand`, `QkProduct`, `AccLayout`, `Elementwise`, `BiasActivation`, `cast`, `RowReduce`, `OnlineSoftmax`, `CausalMask` | One matrix instruction. The layout of its accumulators. Elementwise work, row reductions, the online softmax, the causal mask. |
| A5 sync | `sync.py` | `SyncLedger`, `Token`, `barrier`, `fence`, `priority` | Waits derived from issue order (`wait`, `drain`, `wait_keeping`). Barriers and fences. |
| A6 placement | `pipeline.py`, `scheduling.py` | `KLoop`, five GEMM pipeline classes, `LagRing`, `MmaStream`, `*Placement`, `InstrClass` | Where each operation of a loop trip goes. |
| A7 grid | `grid.py`, `tensors.py` | `BlockMap`, `WaveGrid`, `HeadTileMap`, `WaveLanes`, `HeadMatrix` | Workgroup tile order. Wave layout. Attention grid decode and tensor offsets. |
| A8 facts and budget | `device.py`, `budget.py` | `DeviceProfile`, `checked_budget`, `ResourceError` | Device facts as an argument. LDS and thread budget before compilation. |

**A2 has no atom module.** The atoms use the existing operand-layer descriptors without change. The
plan items of A2 that change the descriptor are not built:

- A graph-backed `TensorDesc` that carries the swizzle and the permutation. `LdsTile` carries the
  swizzle instead, for the atom kernels only.
- Removal of the `lds_swizzle=` argument from the verbs.
- An explicit memory-space tag (`"global"`, `"lds"`, `"vgpr"`) that the verbs check.
- A public `partition(window, thread_graph, lane)` function.
- A clip-mask derivation for the DMA atoms. The DMA movers refuse `K % tile_k != 0`.

These items change the code that the operand-layer verbs emit. They need a GPU bit-exact check of
all existing kernels.

The package root does not re-export the atom layer. Import each name from its module:

```python
from rocke.tiling.copy import AsyncLdsTileCopy, GlobalMatrix, MmaOperandReader
from rocke.tiling.pipeline import KLoop, RingPipeline, RingPlacement
```

`tiling_atoms_api.md` documents every atom.

### 2.4 Kernels

| Module | Builder | Target | Loop form | Hand-written control |
|---|---|---|---|---|
| `rocke.kernels.gemm.atom_k64` | `build_atom_k64` | gfx942, f16 and f8 | `SlabPipeline` | `build_gfx942_gemm_k64` |
| `rocke.kernels.gemm.atom_k32` | `build_atom_k32` | gfx942, f16 and f8 | `TwoSlotPipeline` | `build_gfx942_gemm` |
| `rocke.kernels.gemm.atom_dma` | `build_atom_dma` | gfx950, f16 | `RingPipeline`, `MidBarrierRing`, `PingPongRing` | `build_dma_gemm` |
| `rocke.kernels.gemm.atom_dma_f8` | `build_atom_dma_f8` | gfx950, f8 | `RingPipeline` | `build_dma_gemm_f8` |
| `rocke.kernels.gemm.atom_gemm_bias_act` | `build_atom_gemm_bias_act` | gfx950, f16, layouts TN NT NN TT, bias, relu, gelu | `RingPipeline`, `MidBarrierRing` | none (reference: hipBLASLt) |
| `rocke.kernels.attention.atom_attn_fwd` | `build_atom_attn_fwd` | gfx942, fp16, D128, causal or not | `KLoop.tiles` with `SyncLedger` | `build_attention_dense` (gfx942) |
| `rocke.kernels.attention.atom_attn_fwd_gfx950` | `build_atom_attn_fwd_gfx950` | gfx950, fp16, D128, causal or not, `LEVEL_A` and `LEVEL_B` | `LagRing`, `MmaStream` | `build_attention_dense` (gfx950) |

The controls live in `rocke.helpers.tiling.kernels`. They stay unchanged. The atom kernels are
compared with them.

---

## 3. Dependency rules

1. **`rocke.tiling` imports only `rocke.core`, `rocke.tiling` and `rocke.analysis.lds`** (rule R8 of
   the multi-arch RFC). `rocke.analysis.lds` is the CPU-only LDS conflict predictor. The modules in
   `probes/` may also import `rocke.runtime`, `rocke.helpers.compile`, `rocke.helpers.spec` and
   `rocke.analysis`. The test `platform/tests/core/test_tiling_layering.py` enforces the rule.
   Its `KNOWN_VIOLATIONS` lists four imports of `rocke.helpers.mma_io` and
   `rocke.helpers.magic_division`. These helpers move to `rocke.core` with their C++ twins.
2. **A layer uses only the layers below it.** The atom layer reuses the operand layer:

   | Atom | Uses |
   |---|---|
   | `MmaAtom` | `TileMma` with `Tiling(atom_shape=...)` to resolve the instruction once |
   | `LdsTile` | `TensorDesc` for the unswizzled layout |
   | `XorSwizzle.graph` | `tensor_transforms` node kinds `unmerge`, `embed`, `xor` |
   | `XorSwizzle.lds_swizzle` | the `lds_swizzle=` callable protocol of the operand-layer verbs |
   | `check_k_pack` | the observer `mma_pair_k_aligned` |
   | `FragmentStore` | the verb `store_fragment` and `TileMma.c_desc` |
   | `kernel_resources` | `rocke.core.lower_llvm.plan_smem` |
   | `SyncLedger`, `G2R`, `G2L` | `rocke.core.arch.ArchTarget` facts |

3. **The old import path stays as an alias.** `rocke.helpers.tiling.<module>` resolves to the same
   module object as `rocke.tiling.<module>`. `rocke.tiling` never imports `rocke.helpers.tiling`.
   New code imports `rocke.tiling`.

---

## 4. Design rules of the atom layer

### 4.1 An atom declares what allows it

Each copy atom has a `supported(target)` method. It returns a `Support` value: `ok` and a `reason`.
The reason names the architecture fact, for example "gfx942 has no buffer-to-LDS load".
`Support.require()` raises `ValueError` with the reason. The facts come from `ArchTarget`
(`buffer_load_max_dwords`, `async_lds_max_dwords`, `vmcnt_bits`, `lds_capacity_bytes`).

### 4.2 A kernel file holds no architecture branch

A kernel does not test `arch`. A selector holds the test:

- `select_g2l_mover(target, bytes_per_lane)` returns `"async_lds"` or `"reg_staged"`.
- `select_c_store(kind, target, ...)` returns `"permlane_wide"` or `"fragment"`.
- `PermlaneWideStore.supported(target)` reads the arch-domain table.

The exposure metric E4 counts the architecture branches of a kernel file. It is 0 for all five atom
kernels.

### 4.3 Device facts come in as a value

`DeviceProfile(cu_count, xcd_count)` holds the facts of one physical device. The dispatcher builds it
and passes it to the builder. The fields have no default. A builder never queries the device. Two
devices with the same gfx name can have different values.

### 4.4 Movers own the address split

A mover splits each address into three parts:

1. **Lane part.** `bind(...)` emits it once, before the loop.
2. **Uniform part.** The K offset of a slab goes into the scalar offset (`soffset`) of a buffer
   instruction, or into a wave-uniform base.
3. **Constant part.** The offset of a pass or a block goes into the immediate offset field of the
   instruction.

The `ds_read` immediate field has 16 bits. `MmaOperandReader.read` documents the limit: a larger
constant costs one VALU add per read. Pass a large `lds_base` to `base(...)` instead.

### 4.5 Movers return thunks, pipelines place them

A thunk is a function without arguments that emits one operation (`Thunk = Callable[[], None]`).
Movers return lists of thunks in issue order: `load_ops`, `store_ops`, `ops`. The kernel builds MFMA
thunks from `MmaAtom`. A pipeline decides when each thunk runs. A pipeline emits only fences,
barriers, waits and priority changes itself.

LLVM moves `ds_write` and VMEM operations across MFMAs. A pipeline puts a scheduling fence
(`sched_barrier(0)`) before and after each placed group to keep the order.

### 4.6 Waits come from a ledger

The kernel never writes `s_waitcnt vmcnt(N)`. A pipeline records each issued group in a
`SyncLedger` and gets a `Token`. To wait for a group, the pipeline passes its token. The ledger
counts the operations of the same counter issued after that group and emits the wait.

- `SyncLedger.loop()` checks the steady state. The groups in flight at the end of the loop body must
  match the groups at the start in counter, ring, size and order. A prologue with too few groups
  fails at build time.
- Each wave program has its own ledger. `SyncLedger.fork()` makes the ledger of a second wave
  program, for example the lag group of `PingPongRing`.
- A derived count above the counter width is clamped to the width. The clamped wait is stronger.
  The ledger records it in `SyncLedger.clamps`.
- The ledger supports the legacy (gfx9) wait model only. `counter_limits` raises `WaitError` for
  other models.

### 4.7 The swizzle travels with the tile

`LdsTile` holds the unswizzled `TensorDesc` and the `XorSwizzle`. The writer, the reader and the
constant row offsets all ask the tile for an index. The write and the read agree by construction.
`LdsTile.row_offset(rows)` raises `ValueError` when `rows` is not a multiple of the swizzle period.

A DMA load writes LDS lane by lane in a fixed order. `AsyncLdsTileCopy` therefore puts the swizzle
into the global address: lane `l` reads the logical chunk that the swizzle stores at its LDS
position. The XOR swizzle is its own inverse.

### 4.8 Two tiers of placement values

- **Author tier.** The kernel constructs a pipeline without a placement argument. The pipeline uses
  the defaults of its `*Placement` class.
- **Tuning tier.** The caller passes a `*Placement` with other values, taken from a tuning table.

A kernel file holds no placement literal. A swizzle choice is a module-level UPPER_CASE table
(`SWIZZLE`). The exposure metrics treat such tables as tuning data, not as kernel code.

### 4.9 Resources are checked before compilation

`@checked_budget` wraps a builder that returns `(kernel, mma)` and takes an `arch` argument. The
wrapper measures the LDS pool that the lowerer plans and the workgroup size. It raises
`ResourceError` with the numbers and the largest buffers. Register counts are not checked: the
compiler decides them.

---

## 5. Data flow of one GEMM

The atom kernels share one convention. Kernel A is `(M, K)`, kernel B is `(N, K)`, both K-contiguous.
C is `(N, M)` with M contiguous. An MN-major operand (`atom_gemm_bias_act`) is stored `(K, rows)`.

```
  block id --BlockMap--> (tile_m, tile_n) origin                thread id --WaveGrid--> wave, lane, wm, wn
                                  |
  global A, B --GlobalMatrix.resource--> buffer resource
                                  |
                 +----------------+-----------------+
     register path (gfx942)                  LDS-DMA path (gfx950)
     RegStagedTileCopy: G2R -> R2L           AsyncLdsTileCopy / AsyncLdsKRowCopy: G2L
                 +----------------+-----------------+
                                  v
                    LdsTile slots (swizzled, lds_buffer)
                                  |
            MmaOperandReader (L2R)  or  MmaOperandTrReader (L2RT, MN-major)
                                  |
                       KPack.split / KPack.join
                                  |
                            MmaAtom (MFMA)  --> accumulators (AccLayout)
                                  |
                       BiasActivation (optional), cast
                                  |
     DirectStore | LdsStagedStore | PermlaneWideStore | FragmentStore   --> global C
```

A pipeline class wraps the middle part (the K loop). `KLoop` owns the loop bounds and the K offsets.
The pipeline owns the trip structure, the barriers and the waits.

---

## 6. The pipeline family

One `TilePipeline` class did not cover the loop forms of the baseline kernels. The atom layer has
five pipeline classes. They share the copy atoms, the readers, `MmaAtom` and `SyncLedger`.

| Class | LDS slots | Mover | Barrier position | Waits | Used by |
|---|---|---|---|---|---|
| `SlabPipeline` | 1 slab | `RegStagedTileCopy` | two per trip, between phases | LLVM (loads write registers) | `atom_k64` |
| `TwoSlotPipeline` | 2 | `RegStagedTileCopy(slots=2)` | one per trip | LLVM | `atom_k32` |
| `RingPipeline` | `stages` | `AsyncLdsTileCopy`, `AsyncLdsKRowCopy` | top of the trip | `SyncLedger` | `atom_dma`, `atom_dma_f8`, `atom_gemm_bias_act` |
| `MidBarrierRing` | 2 | `AsyncLdsTileCopy` | inside the trip; K group 0 of the next slab in registers | `SyncLedger` | `atom_dma` (`plr2`), `atom_gemm_bias_act` |
| `PingPongRing` | `stages` | `AsyncLdsTileCopy` | two per slab, two wave groups half a trip apart | one `SyncLedger` per group (`fork`) | `atom_dma` (`pingpong`) |

`tiling_atoms_api.md` section 8 gives the trip diagram and the interface of each class.

---

## 7. Verification tools

| Tool | Module | Checks |
|---|---|---|
| Steady-state check | `SyncLedger.loop()` | A loop trip leaves the same groups in flight as it found. |
| Ring wait audit | `sync.audit_ring_waits(kernel)` | Each hand-written `vmcnt` wait of a DMA loop against the ring rule. Use it on control kernels. |
| Conflict model | `swizzle.conflict_groups`, `conflict_free_swizzles` | LDS bank conflicts of a swizzle, from `rocke.analysis.lds`. |
| K-order proof | `kpack.check_k_pack` | A and B hold the same K at each instruction K after a wide-read split. |
| Budget | `budget.check_kernel`, `@checked_budget` | LDS bytes and threads per workgroup. |
| Exposure metrics | `rocke.analysis.exposure` | E1 raw builder calls, E2 wait literals, E3 address literals, E4 architecture branches, E5 lines, E6 decisions per class. |
| Hot-loop statistics | `rocke.analysis.hot_loop` | The instruction list of the hot loop in a code object. |
| API snapshot | `tests/helpers/tiling/test_atom_api_frozen.py` | Every change of an atom name, signature, field or method. |

Run the exposure metrics from the command line:

```
python -m rocke.analysis.exposure rocke/kernels/gemm/atom_k64.py
python -m rocke.analysis.exposure FILE::build_atom_k64 -v
```

### 7.1 The equal-cost gate

An atom kernel and its control are equal in cost when both conditions hold:

1. The hot-loop instruction list is equal up to a consistent register renaming.
2. The resources (VGPR, SGPR, LDS, scratch) are equal.

Byte identity of the code object is not the gate: the atoms emit the pre-loop address setup in a
different order. Instruction counts are not the gate either: two placements with equal counts can
differ in throughput.

Equal-value IR forms can give different machine code. `LdsTile.index(xor_on=...)` and
`RingPlacement.guard` are such form choices. Keep the form that the control uses.

---

## 8. State

| Item | State |
|---|---|
| Atom kernels | 7 builders (5 GEMM, 2 attention-forward). E1 = E2 = E3 = E4 = 0 for each kernel file. |
| Correctness | The atom kernels are bit-exact against the controls on gfx942 and gfx950. `atom_gemm_bias_act` is exact against an f32 host reference on integer data. |
| Hot loop | Equal to the control up to register renaming for the tuning tier. |
| Author tier | Slower than the tuned control. A shape-class default table is planned. |
| Atom API | Not frozen. The snapshot test detects each change. Each change goes into the version 2 change list (`tiling_atoms_api.md` section 12). |

### 8.1 Known limits

- `SyncLedger` supports only the legacy (gfx9) wait model.
- The DMA movers refuse `K % tile_k != 0`. No mask path exists.
- `XorSwizzle` covers `chunk ^ (((row >> shift) << left) & mask)` only. The transposed reads need
  `k_swap23` as a separate row permutation. A bit-matrix swizzle is planned.
- MN-major operands exist only for 16-bit types on gfx950 (`ds_read_b64_tr_b16`).
- `DeviceProfile` holds concrete numbers at build time. No symbolic target facts exist.
- The attention kernels cover fp16, head size 128 and one tile size. No bf16, D64, window, ragged, sinks,
  persistent grid, paged K and V, or LSE.
- The gfx950 attention loop has the control IR but not the control schedule (VGPR 166 against 170 at
  level A). Throughput is equal within about 1 %.
- Python cannot force a kernel to call `RingPipeline.drain()`. Without the call, the final wait and
  the steady-state check are missing.
- Loop start alignment has no per-loop control. The kernel attribute `block_align` maps to the
  whole-function LLVM option `-align-all-blocks`.

---

## 9. Tests

The tests mirror the package at `platform/python/rocke/tests/helpers/tiling/`.

| Test file | Covers |
|---|---|
| `test_device.py`, `test_budget.py` | `DeviceProfile`, `ResourceError`, `checked_budget` |
| `test_swizzle.py`, `test_lds_tile.py`, `test_kpack.py` | swizzle family, conflict search, `LdsTile`, K permutations |
| `test_copy_atoms.py` | copy atoms, `supported`, movers, readers |
| `test_sync.py` | `SyncLedger`, steady state, clamps, `fork`, `audit_ring_waits` |
| `test_pipeline.py` | `SlabPipeline`, `TwoSlotPipeline`, `spread_slots`, placements |
| `test_grid.py`, `test_epilogue.py` | `BlockMap`, `WaveGrid`, C movers |
| `test_wp7_atoms.py` | `AsyncLdsTileCopy`, `RingPipeline`, `MidBarrierRing`, `PingPongRing`, `PermlaneWideStore`, kernel guards |
| `test_wp8_atoms.py` | `L2RT`, `k_swap23`, `AsyncLdsKRowCopy`, `MmaOperandTrReader`, `BiasActivation` |
| `test_wp7_exit_atoms.py`, `test_exposure_e6.py` | exposure metrics of the atom kernels |
| `test_atom_api_frozen.py` | the API snapshot `atom_api_wp7.json` and `atom_api_additions.json` |
| `platform/tests/core/test_tiling_layering.py` | rule R8 |

Run the offline suite:

```
PYTHONPATH=platform/python python -m pytest platform/python/rocke/tests/helpers/tiling -q
```

A test that launches a kernel asks for a GPU fixture, and `conftest.py` marks it `gpu`. Add
`-m "not gpu"` to run only the offline tests. The atom kernels need a gfx942 or gfx950 host.

---

## 10. Document map

| Document | Content |
|---|---|
| `tiling_architecture.md` | This document: layers, rules, data flow, state. |
| `tiling_atoms_api.md` | Interface of the atom layer, with examples. |
| `tiling_api_surface.md` | Interface of the operand layer (`TileMma`, descriptors, verbs). |
| `tiling_api_contract.md` | Rules for the public surface: promotion gate, tiers, overrides. |
| `tensor_transforms_api.md`, `tensor_transforms_guide.md` | Coordinate graphs. |
| `mma_is_machinery.md` | MMA soundness, derived C layout. |
| `tiling_interleaving_design.md` | Interleaved layouts, C-store coalescing. |
| `label_flow_and_transforms.md` | Stage classes, edge kinds, bridge gates. |
| `lds_banks.md` | LDS bank model, swizzle and padding. |
| `visualization_api_surface.md` | Layout rendering. |
