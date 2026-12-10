# rocKE Tiling -- Atom Layer API

**Audience:** kernel authors who write a kernel in the atom style, and contributors who add an atom.
**Scope:** the modules `device`, `budget`, `swizzle`, `lds_tile`, `kpack`, `copy`, `mma_atom`, `sync`,
`grid`, `pipeline`, `epilogue`, `reduce`, `softmax`, `predicate`, `fastmath` and `tensors` of
`rocke.tiling`.
**Architecture:** `tiling_architecture.md` gives the layers, the design rules and the data flow.
**Source of truth:** the docstrings in the modules. This document gives the overview, the contracts
and the examples. When the two differ, the docstring is correct and this document needs an update.

---

## 0. Contents

1. Conventions
2. Facts: `DeviceProfile`, budget
3. LDS layout: `XorSwizzle`, `LdsTile`, K permutations
4. Copy atoms and movers
5. Compute: `MmaAtom`, `KPack`
6. Sync: `SyncLedger` and the free functions
7. Grid: `BlockMap`, `WaveGrid`
8. Placement: `KLoop` and the pipelines
9. Epilogue: accumulator layout, C movers, `BiasActivation`
10. Worked example: a ring GEMM
11. How to add an atom
12. API change control and the version 2 change list
13. Atom tiers and the admission rule

---

## 1. Conventions

- **Import path.** The package root does not re-export the atoms. Import each name from its module,
  for example `from rocke.tiling.sync import SyncLedger`.
- **Builder first.** A method that emits IR takes the `IRBuilder` `b` as its first argument. A
  method without `b` emits nothing.
- **IR values and Python ints.** The docstrings say "IR value" for a value of the builder. Shapes,
  widths, counts and constant offsets are Python ints.
- **Target.** An argument named `target` or `arch` takes a gfx name (`"gfx942"`) or an `ArchTarget`.
- **Wave size.** The atoms assume a wave of 64 lanes.
- **Chunk.** An LDS row is cut into 16-byte chunks (`swizzle.CHUNK_BYTES`). Movers move one chunk per
  lane per operation by default.
- **Units.** `*_bytes` names are bytes. `*_elems`, `rows` and `cols` are elements of the tile dtype.
- **Thunk.** `Thunk = Callable[[], None]`: a function without arguments that emits one operation. A
  list of thunks is in issue order.
- **GEMM convention.** Kernel A is `(M, K)` and kernel B is `(N, K)`, both K-contiguous. C is
  `(N, M)` with M contiguous. An MN-major operand is stored `(K, rows)`.
- **Errors.** Invalid arguments raise `ValueError` at construction, with the bad value and the
  constraint. `ResourceError` and `WaitError` are subclasses of `ValueError`.

---

## 2. Facts

### 2.1 `device.DeviceProfile`

```python
DeviceProfile(cu_count: int, xcd_count: int)
```

The facts of one physical device that the instruction set does not fix.

- **`cu_count`**: compute units of the device. A positive int.
- **`xcd_count`**: compute dies (XCDs). 1 for a single-die device. `cu_count` must be a multiple of it.
- **`cus_per_xcd`** (property): `cu_count // xcd_count`.

The dispatcher builds the value and passes it to the builder. The fields have no default. The atom
kernels raise `ValueError` when `device` is `None`.

### 2.2 `budget`

| Name | Kind | Job |
|---|---|---|
| `Resources(lds_bytes, threads, allocations=())` | dataclass | What one kernel uses. `allocations` holds `(name, bytes, offset)` per LDS buffer. |
| `kernel_resources(kernel, target)` | function | Measure a built `KernelDef`. The LDS size is the pool that `lower_llvm.plan_smem` plans. |
| `check_budget(resources, target, *, what="kernel")` | function | Raise `ResourceError` when a resource exceeds the target. Return `resources` otherwise. |
| `check_kernel(kernel, arch, *, what=None)` | function | `kernel_resources` + `check_budget` for a gfx name. |
| `checked_budget(builder)` | decorator | Wrap a builder that returns `(kernel, mma)` and takes an `arch` argument. Check the result. |
| `ResourceError` | exception | Fields `resource` (`"lds_bytes"` or `"threads"`), `need`, `limit`, `target`. |

The check covers LDS bytes per workgroup and threads per workgroup. It does not cover registers:
read them from the code object with `rocke.analysis.analyze_hsaco`.

```python
from rocke.tiling.budget import checked_budget

@checked_budget
def build_my_gemm(M, N, K, *, arch="gfx950", device=None):
    ...
    return b.kernel, mma        # ResourceError here, before any compile step
```

---

## 3. LDS layout

### 3.1 `swizzle.XorSwizzle`

```python
XorSwizzle(row_bytes: int, shift: int, left: int = 0, chunk_bytes: int = 16, limit: int = 0)
```

An XOR swizzle stores chunk `c` of row `r` at chunk `c ^ f(r)`:

```
f(r) = ((r >> shift) << left) & (span - 1)        span = limit or chunks
```

- **`row_bytes`**: bytes per LDS row. A power-of-two number (at least 2) of chunks.
- **`shift`**: rows that share one XOR value, as a power of two.
- **`left`**: left shift of the XOR value. `left == log2(chunks)` gives the identity swizzle.
- **`chunk_bytes`**: the unit that moves. A power of two. Default 16.
- **`limit`**: cap of the XOR range. 0 means `chunks`. Otherwise a power of two in `[2, chunks]`.

| Member | Result |
|---|---|
| `chunks`, `span`, `values` | chunks per row, XOR range, number of distinct `f(r)` |
| `xor_value(row)`, `physical_chunk(row, chunk)` | host-side values |
| `formula()` | the formula as text, for messages |
| `graph(rows)` | the swizzle as a `tensor_transforms` graph: `unmerge`, `embed`, `xor`. `rows` must be a multiple of the period. |
| `lds_swizzle(elem_bytes)` | a callable for the `lds_swizzle=` argument of `load_fragment` / `store_fragment`. It sets `vw_elems` to the chunk elements. |

The swizzles of the baseline kernels:

| Kernel | Row bytes | `XorSwizzle` | `f(r)` |
|---|---|---|---|
| gfx942 K32 | 64 | `XorSwizzle(64, 1)` | `(r >> 1) & 3` |
| gfx942 K64 | 128 | `XorSwizzle(128, 0, 0, limit=8)` | `r & 7` |
| gfx942 K128 | 256 | `XorSwizzle(256, 0, 0, limit=8)` | `r & 7` on 16 chunks |
| gfx950 DMA, 128-byte rows | 128 | `XorSwizzle(128, 0, 0)` | `r & 7` |
| gfx950 DMA, 64-byte rows | 64 | `XorSwizzle(64, 1, 0)` | `(r >> 1) & 3` |

### 3.2 Swizzle search

| Function | Result |
|---|---|
| `conflict_groups(target, sw)` | `(read groups, write groups)` that `rocke.analysis.lds` predicts. The read is `ds_read_b128` of a 16 x 16 atom operand. The write is `ds_write_b128` of consecutive chunks. `(0, 0)` means conflict-free. |
| `conflict_free_swizzles(target, row_bytes, *, max_shift=4)` | Every conflict-free member of the `(shift, left)` family. Most distinct values first, then smaller `shift`, then smaller `left`. |
| `derive_swizzle(target, row_bytes)` | The first member of `conflict_free_swizzles`. Raises `ValueError` when no member is conflict-free. |

The search usually returns several members. The choice among them is a tuning decision: a kernel can
prefer a member that keeps the global addresses of a DMA load coalesced. Put the chosen member into
a module-level table (`SWIZZLE = {...}`) and check it with `conflict_groups` in a test.

### 3.3 `lds_tile.LdsTile`

```python
LdsTile(desc: TensorDesc, swizzle: XorSwizzle)
make_lds_tile(rows: int, cols: int, dtype, swizzle: XorSwizzle | None = None) -> LdsTile
```

A `(rows, cols)` row-major LDS tile with an XOR swizzle on its 16-byte chunks. The tile is the one
owner of the LDS index math. Writers, readers and constant offsets ask it.

Construction checks:

- `desc` is rank 2, row-major, without padding.
- `swizzle.row_bytes` equals the row size of the tile in bytes.
- The dtype divides a 16-byte chunk.

`make_lds_tile` without `swizzle` uses the identity swizzle.

| Member | IR | Result |
|---|---|---|
| `rows`, `cols`, `chunk_elems`, `element_span` | no | shape facts |
| `period_rows` | no | rows after which `f(row)` repeats |
| `physical_chunk(row, chunk)`, `element(row, chunk)` | no | host-side values, for tests and models |
| `xor_value(b, row)` | yes | `f(row)` as an IR value, or `None` for the identity swizzle |
| `index(b, row, chunk, xor_on="chunk")` | yes | element index of chunk `chunk` of row `row` |
| `row_offset(rows)` | no | constant element offset of `rows` more rows. Raises `ValueError` when `rows` is not a multiple of `period_rows`. |

`xor_on` selects one of two equal-value IR forms. `"chunk"` emits `(chunk ^ f(row)) * e`. `"element"`
emits `(chunk * e) ^ (f(row) * e)`. LLVM folds the two forms differently. The gfx942 K64 kernel needs
`"chunk"`. The gfx950 f16 DMA kernel needs `"element"`: with `"chunk"` its `plr2` loop costs 8 VALU per
trip. Keep the form of the control kernel.

### 3.4 LDS buffers

```python
lds_buffer(b, dtype, *, elems: int = 0, nbytes: int = 0, name: str = "lds")
lds_addresses(b, buf, offsets=(0,)) -> list
```

- **`lds_buffer`** allocates one flat LDS buffer. Pass exactly one of `elems` and `nbytes`. The
  movers state their space (`lds_elems`, `ring_bytes`, `ring_elems`). The kernel adds them up.
- **`lds_addresses`** returns the LDS address of `buf` plus each byte offset in `offsets`. The DMA
  movers take these addresses as slot bases.

### 3.5 `kpack.KPermutation` and `check_k_pack`

One 16-byte `ds_read_b128` gives a lane 8 consecutive K values. The gfx942 f16 `16x16x16` atom takes
4 K per lane. Two atoms share one read. The K order then changes: instruction K `i = 4g + j` of atom
`a` holds logical K `8g + 4a + j`. The dot product stays the same when A and B use the same order.

| Name | Job |
|---|---|
| `KPermutation(table)` | `table[atom][instruction K] = logical K`. A bijection. |
| `KPermutation.identity(atoms, atom_k)` | The identity order. |
| `KPermutation.split_read(groups, atom_k_per_lane, atoms_per_read)` | The order of a wide-read split. |
| `KPermutation.graph(groups, atom_k_per_lane, atoms_per_read)` | The same order as a coordinate graph. |
| `KPermutation.apply(canon, atom, *, k_axis=1)` | The forward map of an atom layout with the K labels replaced. |
| `check_k_pack(a_canon, b_canon, perm_a, perm_b=None, *, k_axis=1)` | A `Diagnostic` from `mma_pair_k_aligned`: `ok` when A and B pair equal K at each instruction K. |

---

## 4. Copy atoms and movers

### 4.1 Copy atoms

A copy atom moves one vector per lane between two memory spaces.

| Atom | Instruction | Counter | Width (bytes) | Arch fact |
|---|---|---|---|---|
| `G2R(width)` | `buffer_load_dword{1,2,4}` | `vmcnt` | 4, 8, 16 | `memory.buffer_load_max_dwords` |
| `R2L(width)` | `ds_write_b{32,64,128}` | `lgkmcnt` | 4, 8, 16 | all targets |
| `L2R(width)` | `ds_read_b{32,64,128}` | `lgkmcnt` | 4, 8, 16 | all targets |
| `G2L(width)` | `buffer_load ... lds` (LDS-DMA) | `vmcnt` | 4, 8, 16 | `memory.async_lds_max_dwords` |
| `L2RT()` | `ds_read_b64_tr_b16` | `lgkmcnt` | 8 | the transpose read |

Common interface:

- **`supported(target) -> Support`**: `Support(ok, reason)`. `bool(support)` is `ok`.
  `support.require()` raises `ValueError(reason)`.
- **`emit(b, ...)`**: one instruction. The arguments differ per atom:
  - `G2R.emit(b, rsrc, voffset, soffset, dtype) -> value`
  - `R2L.emit(b, lds, index, value, dtype)`
  - `L2R.emit(b, lds, index, dtype) -> value`
  - `G2L.emit(b, rsrc, lds_ptr, voffset, soffset, coherency=0)`: lane `l` writes `lds_ptr + l * width`.
  - `L2RT.emit(b, lds, index, dtype) -> value`

`L2RT` lane map (measured on gfx950): in each group of 16 lanes, source lane `4j + q` names 4
consecutive elements at its address. Destination lane `4q + r` receives element `r` of source lane
`4j + q`, for `j = 0..3`.

`select_g2l_mover(target, bytes_per_lane=16)` returns `"async_lds"` when `G2L(bytes_per_lane)` is
supported, else `"reg_staged"`.

### 4.2 `copy.GlobalMatrix`

```python
GlobalMatrix(rows: int, cols: int, dtype)
```

A `(rows, cols)` row-major global operand. `cols` is the contiguous axis.

- **`row_bytes`**: the row stride in bytes. The movers take it.
- **`nbytes`**: the matrix size. It must be below 2 GiB: buffer offsets are 32-bit.
- **`resource(b, ptr)`**: the buffer resource of the whole matrix. A load past `rows * cols` elements
  returns zeros.

### 4.3 `copy.RegStagedTileCopy` (global -> registers -> LDS)

```python
RegStagedTileCopy(tile: LdsTile, row_elems: int, threads: int, target, width: int = 16, slots: int = 1)
```

Copy a K-contiguous `(tile.rows, tile.cols)` tile into `tile` with `G2R` then `R2L`.

- **`tile`**: the destination `LdsTile`. It carries the swizzle.
- **`row_elems`**: row stride of the global tensor, in elements (the K extent).
- **`threads`**: lanes of the workgroup that take part.
- **`width`**: bytes per lane per pass. Must equal one chunk.
- **`slots`**: LDS slots of the tile, back to back. `store_ops` then takes the slot as an IR value.

Lane `t` copies chunk `t % chunks` of row `t // chunks` in each pass. A pass covers `threads / chunks`
rows. In a partial last pass the idle lanes load from an out-of-bounds offset and write to scratch
rows after the tile. Every lane issues the same operations.

Construction checks: `G2R(width)` is supported; `threads` covers whole rows; a pass is a multiple of
the swizzle period.

| Member | Job |
|---|---|
| `passes`, `rows_per_pass`, `chunks`, `elem_bytes` | shape facts |
| `scratch_elems`, `lds_elems` | LDS space: scratch rows; all slots plus scratch rows |
| `lane_coords(b, tid)` | `(row, chunk)` of a lane in the first pass. Share them between movers of one shape. |
| `bind(b, lanes, rsrc, row0, lds, lds_base=0, lds_index=None)` | Emit the lane part of the addresses for global rows `row0 ..`. Returns a bound copy. |

The bound copy:

| Method | Job |
|---|---|
| `load_ops(b, k_elem, out, at=0)` | Thunks that issue the `G2R` of each pass for the slab at K element `k_elem`. Pass `p` stores into `out[at + p]`. |
| `load(b, k_elem)` | Issue all `G2R` now. Return the values in pass order. |
| `store_ops(b, values, slot=None)` | Thunks that write `values` into the tile with `R2L`. `slot` is required when `slots > 1`. |
| `emit_lane_index(b, *others)` | Emit the swizzled LDS index of the lane now and share it with `others`. The IR order decides the register assignment. |

### 4.4 `copy.AsyncLdsTileCopy` (global -> LDS, K-contiguous)

```python
AsyncLdsTileCopy(tile: LdsTile, row_bytes_global: int, dma_waves: int, target, stages: int,
                 width: int = 16, coherency: int = 0)
```

Fill one ring slot of a K-contiguous tile with LDS-DMA loads (`G2L`).

- **`tile`**: one slot (`LdsTile`, rows x cols, with its swizzle).
- **`row_bytes_global`**: row stride of the global tensor in bytes (`GlobalMatrix.row_bytes`).
- **`dma_waves`**: waves that issue the operations. Each takes `ops_per_wave` blocks of
  `rows_per_op` rows.
- **`stages`**: ring slots.
- **`width`**: bytes per lane per operation. Must equal one chunk.
- **`coherency`**: cache-coherency bits of the load.

A DMA operation writes 64 lanes contiguously into LDS. Lane `l` writes physical chunk `l % chunks` of
row `l // chunks`. To keep the swizzle, the lane reads logical chunk `chunk ^ f(row)` from global
memory.

Construction checks: `G2L(width)` is supported; a row divides `64 * width` bytes; `dma_waves` blocks
divide the tile rows; `rows_per_op` is a multiple of the swizzle period.

| Member | Job |
|---|---|
| `rows_per_op`, `ops_per_wave`, `row_bytes`, `elem_bytes` | shape facts |
| `slot_bytes`, `ring_bytes`, `ring_elems` | LDS space of one slot and of the ring |
| `lane_coords(b, lane)` | `(row in the op, logical chunk)` of a lane |
| `bind(b, lanes, rsrc, row0, wave, lds_base)` | Emit the lane part for global rows `row0 ..` and wave `wave`. `lds_base` is an LDS address. |
| bound `ops(b, slot, k_elem)` | Thunks that issue this wave's `G2L` for the slab at K element `k_elem` into slot `slot`. |

### 4.5 `copy.AsyncLdsKRowCopy` (global -> LDS, MN-contiguous)

```python
AsyncLdsKRowCopy(tile, row_bytes_global, dma_waves, target, stages, width=16, coherency=0,
                 k_swap=False)
```

The `G2L` mover for an MN-major operand. Global rows are K. The LDS tile is `(tile_k rows, tile_mn
cols)` with rows in K order. The interface equals `AsyncLdsTileCopy`, with these differences:

- `bind(b, lanes, rsrc, col0, wave, lds_base)` takes the first column `col0`.
- bound `ops(b, slot, k_row)` takes the first global K row of the slab.
- An operation may cover fewer rows than the swizzle period. The mover computes the logical chunk
  per operation.
- **`k_swap=True`**: LDS row `L` holds K row `k_swap23(L)`. It needs operations of at most 4 rows and
  whole groups of 16 K rows.

`k_swap23(b, row)` swaps bits 2 and 3 of `row`. With this order the two 16-lane groups of a half
wave read 8 consecutive LDS rows.

### 4.6 `copy.MmaOperandReader` (LDS -> registers, K-major)

```python
MmaOperandReader(tile: LdsTile, atom_rows: int = 16, wave: int = 64, width: int = 16,
                 row_perm=None, xor_on: str = "chunk")
```

Read the operand pieces of a 16-row matrix atom with `L2R`. Lane `l` reads row `l % atom_rows` and
chunk `l // atom_rows + groups * part` of each block of `atom_rows` rows.

- **`row_perm`**: `(b, r) -> r`, a permutation of the row inside the atom. `PermlaneWideStore`
  needs `PermlaneWideStore.row_permutation`.
- **`xor_on`**: the index form of `LdsTile.index`.

| Member | Job |
|---|---|
| `groups`, `parts` | lanes that share a row; reads per row |
| `lane_offsets(b, lane)` | the swizzled element index of a lane in block 0, one per part |
| `base(b, lane_offset, row, lds_base=0)` | add the first row (IR value) and the tile offset in the buffer |
| `slot_row(b, slot)`, `at_slot(b, base, slot)` | first row of a ring slot; move a base to a slot |
| `read(b, lds, base, block, lds_base=0)` | `L2R` of atom block `block` |

The constant part of `read` (`lds_base` plus the block offset) must fit the 16-bit `ds_read` offset.
A larger constant costs one VALU add per read. Put a large `lds_base` into `base` instead.

### 4.7 `copy.MmaOperandTrReader` (LDS -> registers, MN-major)

```python
MmaOperandTrReader(tile, row_perm=None, k_group: int = 32, k_swap: bool = False, target=None)
```

Read the 16-byte operand of a `16x16x32` atom from a K-row tile with two `L2RT` reads, for 16-bit
elements. `KPack(8, 16).join` makes the operand from the two reads.

- **`row_perm`**: must keep the two low bits of the row.
- **`k_swap`**: the tile holds K rows in `k_swap23` order (`AsyncLdsKRowCopy(k_swap=True)`).
- **`target`**: when set, the reader checks that `L2RT` is supported.

The swizzle period must divide `h_rows`. `lane_offsets(b, lane, col0, blocks)` returns one offset per
atom block. `slot_base(b, lane_offset, slot)` moves it to a ring slot. `read(b, lds, base, kk, h,
lds_base=0)` emits read `h` (0 or 1) of K group `kk`.

---

## 5. Compute

### 5.1 `mma_atom.MmaAtom`

```python
MmaAtom(target: str, a, b, c, shape: tuple[int, int, int], warp: tuple[int, int])
```

One matrix instruction for `(a, b) -> c`, resolved once through `TileMma`. A call emits one `mma` on
raw operand pieces. It does no layout work.

- **`a`, `b`, `c`**: IR types (`F16`, `FP8E4M3`, `F32`, ...). Strings are refused by `TileMma`.
- **`shape`**: the atom shape `(m, n, k)`.
- **`warp`**: the `(m, n)` tile of one wave. The atom repeats over it.

| Member | Result |
|---|---|
| `tile_mma` | the `TileMma` behind the atom. Its `c_desc` feeds `FragmentStore`. Builders return it as `mma`. |
| `operand_bytes` | bytes of one A (or B) operand per lane |
| `operand_type()` | IR type of one operand piece |
| `acc_elems()` | accumulator elements per lane |
| `zero(b)` | a zero accumulator |
| `atom(b, a_piece, b_piece, acc)` | emit one MFMA; return the new accumulator |

### 5.2 `mma_atom.KPack`

```python
KPack(read_bytes: int, atom_bytes: int)
```

Fit the LDS read width to the operand width.

| Case | Ratio | Method |
|---|---|---|
| one read feeds one operand | 1 | `split` returns the value |
| one 16-byte read feeds two 8-byte operands (gfx942 f16 `16x16x16`, f8 `16x16x32`) | 2 | `split(b, value, piece_type)` returns two pieces |
| two reads make one operand (gfx950 f8 `16x16x128`, `L2RT` pairs) | -- | `join(b, pieces)` concatenates `reads_per_operand` reads in K order |

`permutation(atom_k_per_lane, groups=4)` returns the `KPermutation` of a split. A join keeps the K
order.

---

## 6. Sync

### 6.1 `sync.SyncLedger`

```python
SyncLedger(target)
```

The issue order of the groups in flight, per counter. Use one ledger per wave program.

| Method | Job |
|---|---|
| `issue(counter, ops, *, ring="", ordered=True) -> Token` | Record a group of `ops` operations. Call it where the IR issues them. `ordered=False` marks a group that can complete out of order (scalar loads). |
| `pending(counter, ring=None)` | groups in flight |
| `oldest(ring) -> Token` | the oldest group of a ring in flight. Raises `WaitError` when none is. |
| `wait_counts(*tokens)` | the wait value per counter, clamped to the counter width. Emits nothing. |
| `derived_counts(*tokens)` | the same values before the clamp |
| `wait(b, *tokens)` | emit the `s_waitcnt` and retire the completed groups. Emits nothing when no awaited group is in flight. |
| `drain(b, counter)` | wait for every group of `counter` |
| `barrier(b, kind="lds")` | workgroup barrier. `"lds"` retires the `lgkmcnt` groups; `"all"` retires all groups. |
| `fork(inherit=True)` | a ledger for another wave program. Serial numbers continue from the parent. |
| `loop()` | context manager: the groups in flight at the end of the body must match the start |
| `clamps` | list of `(counter, derived, emitted)` for each clamped wait |

Related names:

- **`Counter`**: `Counter.VM` (`vmcnt`: global, buffer and LDS-DMA loads) and `Counter.LGKM`
  (`lgkmcnt`: LDS and scalar loads).
- **`Token(counter, serial, ops, ring="", ordered=True)`**: one issued group. Pass a token only to
  the ledger that issued it.
- **`WaitError`**: a wait the ledger cannot derive or encode. Also raised by `loop()` for a body
  that is not a steady state.
- **`counter_limits(target)`**: the largest wait value per counter. Raises `WaitError` for a target
  without the legacy (gfx9) wait model.

Example: a two-slot ring. Each trip issues one slab and waits for the oldest.

```python
ledger = SyncLedger("gfx950")
ledger.issue(Counter.VM, 8, ring="ab")                  # prologue: slab 0
with ledger.loop():                                     # body: one trip
    ledger.issue(Counter.VM, 8, ring="ab")              # slab t+1
    ledger.wait(b, ledger.oldest("ab"))                 # emits s_waitcnt vmcnt(8)
```

### 6.2 Free functions

| Function | IR |
|---|---|
| `barrier(b, kind="lds")` | `"lds"`: `s_waitcnt lgkmcnt(0)` + `s_barrier`. `"all"`: also `vmcnt(0)`. |
| `fence(b)` | `sched_barrier(0)`: the compiler moves no instruction across it. |
| `priority(b, level)` | `s_setprio level`, `level` in 0 to 3. |

### 6.3 `sync.audit_ring_waits`

```python
audit_ring_waits(kernel) -> list[RingWaitFinding]
```

Check the hand-written `s_waitcnt vmcnt(N)` waits of each loop that issues LDS-DMA loads. The ring
rule: a loop body with `w` top-level waits issues `w` equal groups per trip, and each wait waits for
the oldest group. `RingWaitFinding` has `loop`, `written`, `derived`, `prologue_ops`, `trip_ops`,
`note`, and the properties `ok` and `checked`. `derived` is `None` when the audit cannot check a
wait; `note` gives the reason. Use the audit on kernels that do not use a ledger.

---

## 7. Grid

### 7.1 `grid.BlockMap`

```python
BlockMap(tiles_m: int, tiles_n: int, group_m: int, device: DeviceProfile)
BlockMap.for_problem(M, N, tile_m, tile_n, group_m, device)
```

Map the workgroup id to the `(tile_m index, tile_n index)` of its output tile.

1. `pid = block_id_y * tiles_n + block_id_x`.
2. XCD remap, when `group_m > 0`, the device has several dies, and the dies divide the tile count:
   `pid = (pid % xcds) * (total / xcds) + pid / xcds`. Each die gets a contiguous range of tiles.
3. Grouped order: `group_m` tile rows form a group. The workgroups walk a group column by column.
   `group_m = 0` keeps the launch order.

| Member | Job |
|---|---|
| `total`, `xcd_remap` | tile count; whether the remap applies |
| `grid()` | launch grid `(x, y) = (tiles_n, tiles_m)` |
| `tile_of(block_x, block_y)` | host-side tile index, for tests |
| `emit(b)` | IR tile index of this workgroup |
| `origin(b, tile_m, tile_n)` | IR first row and column of this workgroup's tile |

### 7.2 `grid.WaveGrid`

```python
WaveGrid(waves_m: int, waves_n: int, wave: int = 64)
```

Wave `w` sits at `(w // waves_n, w % waves_n)`.

| Member | Job |
|---|---|
| `threads` | `waves_m * waves_n * wave` |
| `coords(tid)` | host-side `(wave, lane, wave_m, wave_n)` |
| `emit(b, tid)` | IR `(wave, lane, wave_m, wave_n)` |
| `offset(b, index, extent, base=None)` | static: `base + index * extent`, the first row of a wave along one axis |
| `uniform(b, wave)` | static: the wave index as a wave-uniform value |
| `role_test(b, wave_u, waves)` | a function that emits `wave < waves`, or `None` when every wave has the role |

---

## 8. Placement

### 8.1 `pipeline.KLoop`

```python
KLoop(b, k_len: int, step: int)
```

The K loop: slabs of `step` elements over `k_len` elements. `k_len` must be a multiple of `step`.

| Member | Result |
|---|---|
| `slabs` | slab count |
| `k(slab)` | IR K offset of slab `slab`, clamped to the last slab |
| `step_value()`, `last()` | IR step; IR offset of the last slab |
| `ahead(kiv, n)` | IR offset of the slab `n` trips ahead, clamped |
| `run(init, first=0, trips=None, iv_name="k")` | emit the loop. `init` is a list of `(name, value)`. Use `with loop.run(init) as (kiv, state):`. `.results` holds the values after the loop. |
| `carry(*values)` | end the trip with the values of the next trip, accumulators first |

### 8.2 Choose a pipeline

| Data path | LDS slots | Use |
|---|---|---|
| registers, one slab, two barriers per trip | 1 | `SlabPipeline` |
| registers, two slots | 2 | `TwoSlotPipeline` |
| LDS-DMA, barrier at the top of the trip | `stages` | `RingPipeline` |
| LDS-DMA, barrier inside the trip, DMA two slabs ahead | 2 | `MidBarrierRing` |
| LDS-DMA, two wave groups half a trip apart | `stages` | `PingPongRing` |

Each pipeline has a `*Placement` dataclass. The defaults are the author tier. Other values are the
tuning tier.

### 8.3 `SlabPipeline` and `Placement`

```python
Placement(ld_span: float = 0.0, dsw_at: int = 2, split: int = 0, fence: bool = True)
SlabPipeline(b, placement: Placement | None = None)
```

One trip of the single-buffered K-slab loop (gfx942 K64):

```
top      : issue the global loads of slab s+1
phase A  : MFMA of K halves 0 .. n-2       | read K halves 1 .. n-1 of slab s (and the loads)
barrier 1: every wave finished reading slab s
phase B1 : MFMA of the last K half, part 1  | write slab s+1 to LDS
barrier 2: slab s+1 is in LDS
phase B2 : MFMA of the last K half, rest    | read K half 0 of slab s+1
```

- **`ld_span`**: part of phase A over which the global loads spread. 0 issues them at the top.
- **`dsw_at`**: MFMA index in phase B1 where the LDS writes start.
- **`split`**: MFMAs of the last K half in phase B1. 0 means 5/8 of them.
- **`fence`**: a fence around each placed group.

Methods: `fence()`, `barrier()`, `split_loads(loads, phases)`, `phase_a(mfmas, loads, reads)`,
`phase_b1(mfmas, writes) -> rest`, `phase_b2(rest, reads)`. `spread_slots(n_ops, n_items, first,
last)` is the slot rule behind `ld_span`.

### 8.4 `TwoSlotPipeline` and `TwoSlotPlacement`

```python
TwoSlotPlacement(schedule: str = "simple", depth: int = 1, prio: int = 0, fence: bool = True)
TwoSlotPipeline(b, placement: TwoSlotPlacement | None = None)
```

Two LDS slots filled through registers. Slab `s` sits in slot `s % 2`.

```
simple trip s:
  top    : issue the global loads of slab s+1 into registers | fence
  reads  : all fragments of slab s
  MFMAs  : the whole slab (optional priority)                 | fence
  writes : slab s+1 into slot (s+1) % 2 | barrier

pipe trip s (fragments of slab s and `depth` slabs in registers):
  top      : issue the global loads of slab s+1+depth | fence
  half 0   : MFMAs of K half 0   | the writes of slab s+1
  barrier  : slab s+1 is in its slot
  half 1   : MFMAs of K half 1   | the reads of slab s+1's fragments
```

- **`schedule`**: `"simple"` or `"pipe"`.
- **`depth`**: slabs in flight in registers ahead of the LDS slab (`pipe` only).
- **`prio`**: wave priority around the MFMAs (`simple` only).
- **`fence`**: fence the read and write groups (`simple` only; `pipe` always fences).

Methods: `slots(kiv, step) -> (cur, other)`, `lookahead`, `ahead(kiv, loop)`,
`prologue_ahead(loop)`, `barrier()`, `simple_trip(loads, reads, mfmas, writes)`,
`pipe_trip(loads, halves, writes, reads)`. The group arguments of a trip are functions that build
their thunks when the group starts. The address math then stays inside the fenced group.

### 8.5 `RingPipeline` and `RingPlacement`

```python
RingPlacement(dma_pos: str = "pre", dma_spread: float = 0.0, guard: str = "stream")
RingPipeline(b, target, stages: int, ops_per_slab: int, placement=None, role_test=None)
```

A ring of `stages` LDS slots filled by LDS-DMA. One trip: wait for the oldest slab, barrier, issue
the slab `stages - 1` ahead into the free slot, run the MFMAs of the current slot. The prologue issues
`stages - 1` slabs.

- **`dma_pos`**: `"pre"` issues the DMA before the MFMAs. `"mix"` spreads it over the first
  `dma_spread` of the MFMA stream. `"post"` issues it after the last MFMA.
- **`guard`**: when only some waves issue DMA. `"stream"`: two branches, each with the whole MFMA
  stream. `"op"`: one MFMA stream, each DMA operation in its own branch. Same result, other code.
- **`ops_per_slab`**: DMA operations one issuing wave puts in flight per slab.
- **`role_test`**: from `WaveGrid.role_test`; `None` when every wave issues DMA.

Call order of one trip:

1. `cur, nxt = ring.begin_trip(kiv, step)`: the slot, the derived wait and the barrier.
2. Build the DMA thunks of the slab ahead (`ring.next_k(kiv, step, last_k)` gives its K offset).
3. `pending = ring.place_dma(thunks)`: record the slab; `"pre"` issues it now.
4. Read the operands of slot `cur`.
5. `accs = ring.run_trip(pending, mfma_stream, accs)`.

`ring.issue(thunks)` issues thunks outside `run_trip`, for example after a priority drop.
`ring.drain()` closes the steady-state check and waits for every slab. Call it after the loop.

### 8.6 `MidBarrierRing`

```python
MidBarrierRing(b, target, ops_per_slab: int, placement=None, role_test=None, prio: int = 0)
```

Two slots. The barrier sits inside the trip. K group 0 of the next slab is carried in registers.
The default placement is `RingPlacement("mix")`.

```
trip t (K group 0 of slab t in registers):
  read K group 1 of slab t | MFMA group 0 | wait for slab t+1 | barrier
  read K group 0 of slab t+1 | MFMA group 1, with the DMA of slab t+2 into the slot of slab t
```

| Method | Job |
|---|---|
| `prologue(slab_ops, read_group) -> first` | issue slab 0, wait, barrier, issue slab 1; return K group 0 of slab 0 |
| `steady()` | context manager of the loop body (steady-state check) |
| `next_k(kiv, step, last_k)` | K offset of the slab two trips ahead |
| `trip(kiv, step, accs, first, read_group, mfma_stream, dma, read_next=True)` | one trip; returns `(accs, K group 0 of the next slab)`. `dma=None` issues no DMA (peeled trips). |
| `drain()` | wait for every slab in flight |

Class constants: `MidBarrierRing.stages = 2`, `MidBarrierRing.k_groups = 2`.

### 8.7 `PingPongRing` and `PingPongPlacement`

```python
PingPongPlacement(dma_first: bool = True)
PingPongRing(b, target, stages, ops_per_slab, lag_issues=True, placement=None, role_test=None,
             prio=0)
```

A ring shared by two wave groups that run half a trip apart. The lead group reads slab `t` while the
lag group runs the MFMAs of slab `t - 1`. Each SIMD always has one wave with MFMA work.

```
lead, trip t: DMA of slab t+stages-1 | read slab t | barrier | MFMA slab t | wait for slab t+1 | barrier
lag,  head  : DMA of slab stages-1 | barrier | read slab 0 | wait for slab 1 | barrier
lag,  trip t: DMA of slab t+stages-1 | MFMA slab t-1 | barrier | read slab t | wait for slab t+1 | barrier
lag,  tail  : MFMA of the last slab
```

- **`lag_issues`**: the lag waves issue DMA too.
- **`dma_first`**: the lead group issues the DMA before its LDS reads.

Each group is its own wave program with its own ledger (forked after the prologue). Usage:

```python
ring.prologue(lambda slab: slab_ops(c(slab), loop.k(slab)))
with ring.groups(grid.role_test(b, wave_u, n_waves // 2)) as (lead_ctx, lag_ctx):
    with lead_ctx:
        lead = loop.run(acc_init)
        with lead as (kiv, accs), ring.steady("lead"):
            loop.carry(*ring.lead_trip(list(accs), read, mfma_stream, dma))
        ring.drain("lead")
    with lag_ctx:
        first = ring.lag_head(read0, dma0)
        ...                                  # lag_trip in the loop, then lag_tail
        ring.drain("lag")
```

Other methods: `slot(kiv, step)`, `ahead_slab(kiv, step, last_k) -> (slot, k)`.

---

## 9. Epilogue

### 9.1 `epilogue.AccLayout`

```python
AccLayout(m_sub: int, n_sub: int, atom: int = 16, per_lane: int = 4)
```

The accumulators of one wave: `m_sub x n_sub` atoms of 16 x 16. Lane `l` of atom `(mi, nj)` holds 4
consecutive M values `mi * 16 + 4 * (l // 16) ..` at N `nj * 16 + l % 16`.

- `lane_coords(b, lane)` returns `(lane % atom, lane // atom)`.
- `index(mi, nj)` returns the accumulator index.
- `check_problem(M, N)` raises `ValueError` when M or N is not a whole number of atoms.

`Wave(wm, wn, warp_m, warp_n, r16, g)` holds where one wave's accumulators sit. `DirectStore` and
`LdsStagedStore` take it.

### 9.2 C movers

| Mover | Atoms | Store width | Clips ragged edges | Target |
|---|---|---|---|---|
| `DirectStore(acc, M, N, dtype, ragged)` | `cast` + 8-byte store | 8 bytes | yes | all |
| `LdsStagedStore(acc, M, N, dtype, ragged, tile_m, tile_n, lds_elems, threads, pad=8)` | `cast`, `R2L(8)`, `L2R(16)`, 16-byte store | 16 bytes | yes | all |
| `PermlaneWideStore(acc, M, dtype, streaming=False)` | `cast`, `permlane32_swap`, 16-byte store | 16 bytes | no (whole tiles only) | targets with `permlane32_swap` |
| `FragmentStore(c_desc, M, N, dtype, acc_dtype)` | the verb `store_fragment` | per layout | yes | all |

`emit` signatures:

- `DirectStore.emit(b, c_ptr, res, m_macro, n_macro, w)`
- `LdsStagedStore.emit(b, c_ptr, lds, res, m_macro, n_macro, tid, w)`: reuses the mainloop LDS
  buffer. It cuts the tile into column passes when the buffer is smaller than the padded tile.
- `PermlaneWideStore.emit(b, c_ptr, res, m0, n0, lane)`
- `FragmentStore.emit(b, c_ptr, res, m0, n0, tid)`

`PermlaneWideStore` needs the A rows of each atom in the order of
`PermlaneWideStore.row_permutation` (bits 2 and 3 of the row swapped). Pass it as `row_perm` to the
A reader. `PermlaneWideStore.supported(target)` reads the arch-domain table. `streaming=True` sets
the non-temporal store hint.

`select_c_store(kind, target, M, N, tile_m, tile_n, acc)` returns `"permlane_wide"` when `kind` is
`"wide"` or `"wide_nt"`, the target has `permlane32_swap`, the grid has whole tiles and `m_sub` is
even. It returns `"fragment"` otherwise.

### 9.3 `cast` and `BiasActivation`

- **`cast(b, value, dtype)`**: elementwise cast of an f32 fragment to f16 or bf16.
- **`BiasActivation(acc, M, dtype, act="none", bias=True, row_perm=None)`**: `act(acc + bias[m])` on
  the f32 accumulators, before a C mover. The bias runs along the kernel M axis. `act` is `"none"`,
  `"relu"` or `"gelu"` (tanh form). `row_perm` must equal the A reader's permutation.
  `apply(b, res, bias_ptr, m0, lane)` returns the new accumulators.

---

## 10. Worked example: a ring GEMM

The steps below follow `rocke/kernels/gemm/atom_dma_f8.py`. The example omits argument checks.

1. Resolve the atom and the shapes.

   ```python
   atom = MmaAtom(arch, FP8E4M3, FP8E4M3, F32, (16, 16, 128), (warp_m, warp_n))
   mat_a, mat_b = GlobalMatrix(M, K, FP8E4M3), GlobalMatrix(N, K, FP8E4M3)
   ```

2. Describe the LDS slots and the movers. The f8 data is viewed as f16 pairs.

   ```python
   tile_a = make_lds_tile(tile_m, tile_k // 2, F16, SWIZZLE)
   tile_b = make_lds_tile(tile_n, tile_k // 2, F16, SWIZZLE)
   copy_a = AsyncLdsTileCopy(tile_a, mat_a.row_bytes, dma_waves, arch, stages)
   copy_b = AsyncLdsTileCopy(tile_b, mat_b.row_bytes, dma_waves, arch, stages)
   ```

3. Place the workgroup and the waves. Allocate LDS.

   ```python
   grid = WaveGrid(waves_m, waves_n)
   wave, lane, wm, wn = grid.emit(b, b.thread_id_x())
   m_macro, n_macro = BlockMap.for_problem(M, N, tile_m, tile_n, group_m, device).origin(
       b, tile_m, tile_n)
   lds = lds_buffer(b, F16, nbytes=copy_a.ring_bytes + copy_b.ring_bytes)
   a_base, b_base = lds_addresses(b, lds, (0, copy_a.ring_bytes))
   ```

4. Bind the movers. Build the slab thunks.

   ```python
   lanes = copy_a.lane_coords(b, lane)
   bound_a = copy_a.bind(b, lanes, mat_a.resource(b, a_ptr), m_macro, wave, a_base)
   bound_b = copy_b.bind(b, lanes, mat_b.resource(b, b_ptr), n_macro, wave, b_base)
   slab_ops = lambda slot, k: bound_a.ops(b, slot, k) + bound_b.ops(b, slot, k)
   ```

5. Build the readers and the MFMA stream.

   ```python
   reader_a = MmaOperandReader(tile_a, row_perm=PermlaneWideStore.row_permutation)
   reader_b = MmaOperandReader(tile_b)
   kpack = KPack(reader_a.width, atom.operand_bytes)      # two reads per operand

   def mfma_stream(pa, pb):
       def stream(accs):
           def one(i, mi, nj):
               def run():
                   accs[i] = atom(b, pa[mi], pb[nj], accs[i])
               return run
           return [one(mi * n_sub + nj, mi, nj) for mi in range(m_sub) for nj in range(n_sub)]
       return stream
   ```

6. Run the ring.

   ```python
   ring = RingPipeline(b, arch, stages, copy_a.ops_per_wave + copy_b.ops_per_wave,
                       placement, role_test=grid.role_test(b, grid.uniform(b, wave), dma_waves))
   loop = KLoop(b, K // 2, tile_k // 2)
   ring.prologue(lambda slot: slab_ops(b.const_i32(slot), loop.k(slot)))
   outer = loop.run([(f"acc{i}", atom.zero(b)) for i in range(m_sub * n_sub)])
   with outer as (kiv, accs):
       cur, nxt = ring.begin_trip(kiv, loop.step_value())
       pending = ring.place_dma(slab_ops(nxt, ring.next_k(kiv, tile_k // 2, loop.last())))
       pa, pb = read_slab(cur)                   # MmaOperandReader.read + KPack.join
       loop.carry(*ring.run_trip(pending, mfma_stream(pa, pb), list(accs)))
   ring.drain()
   ```

7. Store C.

   ```python
   m0 = grid.offset(b, wm, warp_m, base=m_macro)
   n0 = grid.offset(b, wn, warp_n, base=n_macro)
   PermlaneWideStore(AccLayout(m_sub, n_sub), M, F16).emit(b, c_ptr, list(outer.results), m0, n0, lane)
   ```

The kernel file contains no wait value, no LDS offset arithmetic, no swizzle formula and no
architecture test.

---

## 11. How to add an atom

1. Pass the promotion gate of `tiling_api_contract.md` section 1.
2. Put the atom in the module of its group (section 2.3 of `tiling_architecture.md`). Add its name to
   the module `__all__`.
3. Declare the facts: width, counter, and a `supported(target)` method for each architecture fact.
4. Validate in `__post_init__`. Raise `ValueError` with the bad value and the constraint.
5. Return thunks for each operation that a pipeline places. Emit IR only from a method that takes `b`.
6. Import only `rocke.core` and `rocke.tiling` (rule R8).
7. Write a unit test for each raise. Write an IR or ISA comparison against the control when the atom
   replaces hand-written code.
8. Update the API snapshot and the change list (section 12).
9. Give the name a tier in `atom_tiers.json` (section 13).
10. Update this document.

---

## 12. API change control

The atom API is not frozen. The snapshot test records the public names of the atom modules with
their signatures, dataclass fields, methods and properties:

- `tests/helpers/tiling/test_atom_api_frozen.py`
- `tests/helpers/tiling/atom_api_wp7.json`: the snapshot.
- `tests/helpers/tiling/atom_api_additions.json`: names added after the snapshot, per work package.

The test fails on each change. To accept a change:

1. Run `ROCKE_UPDATE_ATOM_API=1 pytest tests/helpers/tiling/test_atom_api_frozen.py` to write the
   snapshot.
2. Run with `ROCKE_UPDATE_ATOM_API_ADDITIONS=<WP>` to add the new names to the additions list of work
   package `<WP>` (for example `F8`).
3. For a change to an existing name, add it to `atom_api_v2_changes.json` (name, work package, reason).
   The test fails on a change that is not listed, and on a listed change that equals the snapshot.
4. Add a row to the change list below with the reason.

### 12.1 Version 2 change list

| Date | Name | Change | Reason |
|---|---|---|---|
| 2026-12-09 | `lds_tile.make_lds_tile` | New keywords `pad` and `row_xor`. | attention K tile (row pad), gfx942 V tile (element swizzle) |
| 2026-12-09 | `sync.SyncLedger.loop` | New keyword `entry`. | a loop that keeps operations in flight between trips (gfx950 attention ring) |

### 12.2 Additions after the snapshot

| Name | Module | Reason |
|---|---|---|
| `L2RT` | `copy` | transposed LDS read for MN-major operands |
| `AsyncLdsKRowCopy` | `copy` | `G2L` mover for MN-major operands |
| `MmaOperandTrReader` | `copy` | operand reader for MN-major operands |
| `k_swap23` | `copy` | K-row order that spreads a transposed read over the banks |
| `BiasActivation` | `epilogue` | bias and activation on the accumulators |
| `AccLayout.for_atom`, `coords`, `coords_int`, `lane_parts`, `col_token`, `groups`, `group_stride`, `regs` | `epilogue` | any MMA atom shape (32 x 32 scores) |
| `Elementwise`, `GroupStore` | `epilogue` | per-register function on accumulators; store of row groups |
| `RowReduce` | `reduce` | in-lane fold and cross-lane stages derived from the layout |
| `OnlineSoftmax` | `softmax` | running max, probabilities, sum, rescale (score form and folded-scale form), lazy rescale |
| `AccToOperand`, `QkProduct` | `mma_atom` | scores as the B operand of the next MMA; the scores product of a KV tile |
| `CausalMask` | `predicate` | causal mask, loop ends, diagonal split |
| `LdsTile.pitch`, `row_xor`, `column`, `load`, `store`; `RowXor`; `lds_tile_buffer` | `lds_tile` | padded tiles, element swizzle |
| `AsyncLdsRowCopy`, `RegTransposeTileCopy`, `MmaOperandTrReader32`, `MmaOperandLoad`, `MmaOperandVReader`, `G2R.emit_global`, `L2RT.emit_nd` | `copy` | attention movers and readers |
| `HeadTileMap`, `WaveLanes`, `Lanes` | `grid` | attention grid decode; thread ids of a 32 x 32 layout |
| `KLoop.tiles`, `count`, `first`, `next_trip`; `LagRing`; `MmaStream` | `pipeline` | KV loop with runtime bounds; lag-1 ring frame; MFMA stream with side work |
| `SyncLedger.wait_keeping`, bare barrier | `sync` | a wait value that the issue order proves safe; barrier without wait |
| `HeadMatrix` | `tensors` | `[batch, seq, heads, dim]` tensor with runtime extents |
| `InstrClass.TRANS` | `scheduling` | transcendental class of `sched_group_barrier` |
| `Exp2` | `fastmath` | exp2 instruction choice, split out of `OnlineSoftmax` (F11) |
| `WaveAll` | `reduce` | wave-wide vote, split out of `OnlineSoftmax` (F11) |
| `LdsTile.graph`, `MmaOperandReader.graph`, `BlockMap.graph`, `HeadTileMap.graph` | `lds_tile`, `copy`, `grid` | coordinate graph of the address map: the specification the emitted index is tested against (F12) |

The complete list of names is in `tests/helpers/tiling/atom_api_additions.json` (key `F8`).

---

## 13. Atom tiers and the admission rule

Each public name of the atom modules has one tier. The tier says whether the name is an atom.
`tests/helpers/tiling/atom_tiers.json` holds the tier and the reason of each name.
`tests/helpers/tiling/test_atom_tiers.py` checks the file against the code.

### 13.1 Tiers

- **`hardware`**: owns an instruction choice, a register or lane map, an LDS address or swizzle, or a
  counter value. The set grows only with a new architecture, instruction or dtype. It is an atom.
- **`schedule`**: owns a loop, slot, stage, wave or workgroup order. The set grows only with a new
  schedule family. It is an atom.
- **`pattern`**: a composition of atoms for one algorithm step. The set grows with the algorithms. It
  is not an atom.
- **`tool`**: host analysis or selection. It emits no IR. It is not an atom.
- **`value`**: a data or error type that an atom takes or returns. It owns no decision. It is not an
  atom.

The tier names do not use the E6 class letters or the layer ids L0 to L6. Those ids clash with the
rocKE 2.x RFC.

### 13.2 Admission rule

A name enters the atom layer (`hardware` or `schedule`) only when all three items are true:

1. It owns a decision that a composition of existing atoms cannot express.
2. A gate checks this decision against a control. The gate is a host test against the control
   formula, a hot-loop identity test or a byte-identity test.
3. It has no algorithm meaning. The name and the contract name no softmax, mask or activation.

A `pattern` name calls atom methods and arithmetic builder ops only. Arithmetic ops are the integer
and float math, compares, selects, vector packing and structured control flow (the set `ARITHMETIC`
in the test). The compiler picks their instructions. Every other builder op is a machine decision:
memory, LDS, cross-lane, MMA, sync, schedule and approximate math (for example `exp2_fast`).

### 13.3 Checks

| Check | Rule item | Where |
|---|---|---|
| Each public name has a tier and a reason. A new name without a tier fails. | all | `test_every_public_name_has_a_tier` |
| A `tool` or `value` name calls no builder op. | tiers | `test_tool_and_value_names_emit_no_ir` |
| A `pattern` name calls no machine op, or its entry lists an `exception`. | 1, 3 | `test_pattern_names_call_only_arithmetic` |
| The decision of an atom matches the control. | 2 | the gate of the work package (hot loop, byte identity, bit-exact) |

Items 1 and 3 need a review of each new name. The tests catch a missing tier and a machine op in a
`pattern`. They do not prove that a `hardware` name owns a real decision. The `review` field of an
entry marks a weak case.

### 13.4 Add a name

1. Choose the tier with the rule in 13.2.
2. Add the entry to `atom_tiers.json`: `tier`, `family` (the work package), `reason`.
3. For `hardware` and `schedule`: write the decision in `reason`. Name the gate.
4. For `pattern`: use atom methods for each machine decision. Add a new atom when no atom owns it.

### 13.5 Classification

Counts per family. Only `hardware` and `schedule` names are atoms.

| Family | `hardware` | `schedule` | Atoms | `pattern` | `tool` | `value` |
|---|---|---|---|---|---|---|
| WP7 (4 GEMM families) | 25 | 13 | 38 | 1 | 11 | 8 |
| WP8 (held-out GEMM) | 4 | 0 | 4 | 1 | 0 | 0 |
| F8 (attention forward) | 15 | 3 | 18 | 4 | 0 | 0 |

F8 includes `fastmath.Exp2` and `reduce.WaveAll`. F11 step 3 split them out of `OnlineSoftmax`; the
attention kernels need them. The emitted IR of the attention kernels did not change.

Changes in F11 step 3:

- `softmax.OnlineSoftmax` calls `Exp2` and `WaveAll`. It has no exception now.
- `epilogue.cast`: `hardware` -> `pattern`. It emits a dtype conversion; the compiler picks the
  instruction.
- `device.DeviceProfile`: `hardware` -> `value`. It is a fact that the dispatch passes in.
  `BlockMap` owns the decision.
- `copy.AsyncLdsTileCopy` was missing from `copy.__all__` since WP7. Three GEMM kernels import it. It
  is now public, listed under `F11` in `atom_api_additions.json`, and counted in WP7.
- `lds_tile.lds_addresses` and `grid.Lanes` stay `hardware`. `lds_addresses` owns the LDS address-space
  cast. `Lanes.token` owns the lane-to-token map. A merge would remove a public name: not done.

### 13.6 Names

Generated from `atom_tiers.json`. The JSON file is the source of truth.

**`hardware`**

| Name | Family | Decision or reason |
|---|---|---|
| `copy.AsyncLdsKRowCopy` | WP8 | Lane-to-row map and K-row order of an LDS-DMA copy of an MN-contiguous tile. |
| `copy.AsyncLdsRowCopy` | F8 | One LDS-DMA operation per tile row, with the LDS address per row. |
| `copy.AsyncLdsTileCopy` | WP7 | Lane-to-chunk map and slot layout of an LDS-DMA copy of a K-contiguous tile. |
| `copy.G2L` | WP7 | Instruction `buffer_load ... lds` and its width gate per target. |
| `copy.G2R` | WP7 | Instruction and width of a global load to registers. |
| `copy.GlobalMatrix` | WP7 | Buffer resource descriptor of a K-contiguous global operand. |
| `copy.L2R` | WP7 | Instruction and width of an LDS read; its counter. |
| `copy.L2RT` | WP8 | Instruction `ds_read_b64_tr_b16` and its target gate. |
| `copy.MmaOperandLoad` | F8 | Register layout of an MMA operand loaded from global memory per K step. |
| `copy.MmaOperandReader` | WP7 | Lane-to-LDS-address map of a K-major MMA operand. |
| `copy.MmaOperandTrReader` | WP8 | Lane-to-LDS-address map of an MN-major operand read with `L2RT`. |
| `copy.MmaOperandTrReader32` | F8 | Lane map of the transposed-PV A operand of the 32 x 32 x 16 atom. |
| `copy.MmaOperandVReader` | F8 | Lane map of the transposed-PV A operand (K = 8, gfx942). |
| `copy.R2L` | WP7 | Instruction and width of an LDS write; its counter. |
| `copy.RegStagedTileCopy` | WP7 | Lane-to-chunk map of a copy through registers. |
| `copy.RegTransposeTileCopy` | F8 | Register transpose with `perm_b32` and the LDS store map. |
| `copy.k_swap23` | WP8 | K-row bit swap that spreads a transposed read over the LDS banks. |
| `epilogue.AccLayout` | WP7 | Register-to-(row, column) map of the accumulators of an MMA atom. |
| `epilogue.DirectStore` | WP7 | C mover: one global store per lane, M values in registers. |
| `epilogue.FragmentStore` | WP7 | C mover through the verb `store_fragment`. |
| `epilogue.GroupStore` | F8 | C mover: `per_lane` consecutive rows per global store. |
| `epilogue.LdsStagedStore` | WP7 | C mover: transpose through LDS, 16-byte row stores. |
| `epilogue.PermlaneWideStore` | WP7 | C mover: `v_permlane32_swap`, 16-byte row stores, no LDS. |
| `fastmath.Exp2` | F8 | Choice of the exp2 instruction: `v_exp_f32` without range reduction, or the guarded `exp2`. |
| `grid.Lanes` | F8 | Thread ids of a 32 x 32 layout and the lane-to-token map (`token`: one query per lane). |
| `grid.WaveLanes` | F8 | Lane-to-(half, column) map of a 32 x 32 MMA layout. |
| `lds_tile.LdsTile` | WP7 | LDS address of each element: pitch, pad and swizzle. |
| `lds_tile.RowXor` | F8 | Element-level XOR swizzle of an LDS tile. |
| `lds_tile.lds_addresses` | WP7 | LDS address-space cast and slot base addresses for the DMA movers. |
| `lds_tile.lds_buffer` | WP7 | LDS allocation of one buffer. |
| `lds_tile.lds_tile_buffer` | F8 | LDS allocation of `slots` copies of a tile as `[slots, rows, pitch]`. |
| `lds_tile.make_lds_tile` | WP7 | Constructor of `LdsTile` (pad, swizzle, element swizzle). |
| `mma_atom.AccToOperand` | F8 | Accumulator registers as the B operand of the next MMA, without a lane move. |
| `mma_atom.KPack` | WP7 | Split of one LDS read into the operand pieces of the MMA atom. |
| `mma_atom.MmaAtom` | WP7 | Matrix instruction for a dtype and shape on a target. |
| `reduce.RowReduce` | F8 | In-lane fold and cross-lane shuffle stages derived from the layout. |
| `reduce.WaveAll` | F8 | Wave-wide vote with one ballot (`wave_all`), no lane exchange. |
| `swizzle.XorSwizzle` | WP7 | Chunk-level XOR swizzle of an LDS tile. |
| `sync.Counter` | WP7 | Hardware counter that tracks a group of operations. |
| `sync.SyncLedger` | WP7 | Counter value of each wait, derived from the issue order. |
| `sync.barrier` | WP7 | Workgroup barrier and its waits. |
| `sync.fence` | WP7 | Scheduling fence `sched_barrier(0)`. |
| `sync.priority` | WP7 | Wave priority `s_setprio`. |
| `tensors.HeadMatrix` | F8 | Buffer resource of a `[batch, seq, heads, dim]` tensor with runtime extents. |

**`schedule`**

| Name | Family | Decision or reason |
|---|---|---|
| `grid.BlockMap` | WP7 | Order of the output tiles over the workgroups (L2 groups, die remap). |
| `grid.HeadTileMap` | F8 | Order of workgroup ids over query block, head and batch. |
| `grid.WaveGrid` | WP7 | Place of each wave in the workgroup tile. |
| `pipeline.KLoop` | WP7 | Trip count and slab steps of the K loop (or the KV loop). |
| `pipeline.LagRing` | F8 | Ring of K and V slots; PV one trip behind QK. |
| `pipeline.MidBarrierRing` | WP7 | Two slots, barrier inside the trip, K group 0 carried in registers. |
| `pipeline.MmaStream` | F8 | Interleave of MFMA steps with side work (`sched_group_barrier`). |
| `pipeline.PingPongPlacement` | WP7 | Placement values of `PingPongRing`. |
| `pipeline.PingPongRing` | WP7 | Ring shared by two wave groups half a trip apart. |
| `pipeline.Placement` | WP7 | Placement values of `SlabPipeline`. |
| `pipeline.RingPipeline` | WP7 | Ring of LDS-DMA slots, stage count and issue order. |
| `pipeline.RingPlacement` | WP7 | Placement values of `RingPipeline`. |
| `pipeline.SlabPipeline` | WP7 | Group order of one trip of the single-buffered slab loop. |
| `pipeline.TwoSlotPipeline` | WP7 | Two slots filled through registers; slab `s` in slot `s % 2`. |
| `pipeline.TwoSlotPlacement` | WP7 | Placement values of `TwoSlotPipeline`. |
| `pipeline.spread_slots` | WP7 | Slot of each group in a stream of operations. |

**`pattern`**

| Name | Family | Decision or reason |
|---|---|---|
| `epilogue.BiasActivation` | WP8 | Bias and activation on the accumulators (algorithm step). |
| `epilogue.Elementwise` | F8 | Map of a function over the registers of a vector; owns no decision. |
| `epilogue.cast` | WP7 | Conversion of an f32 accumulator vector to the store dtype. The compiler picks the instruction; it owns no decision. |
| `mma_atom.QkProduct` | F8 | Scores `S^T = K Q^T` of one KV tile (algorithm step). |
| `predicate.CausalMask` | F8 | Causal mask and the loop split at the diagonal (algorithm step). |
| `softmax.OnlineSoftmax` | F8 | Running max, probabilities, sum and rescale (algorithm step). |

**`tool`**

| Name | Family | Decision or reason |
|---|---|---|
| `budget.check_budget` | WP7 | Host check of LDS, VGPR and SGPR use against the target. |
| `budget.check_kernel` | WP7 | Host measure and check of a built kernel. |
| `budget.checked_budget` | WP7 | Decorator that runs `check_kernel` on a builder result. |
| `budget.kernel_resources` | WP7 | Host measure of a built kernel. |
| `copy.select_g2l_mover` | WP7 | Host choice between the LDS-DMA mover and the register mover. |
| `epilogue.select_c_store` | WP7 | Host choice of the C mover per target and grid. |
| `swizzle.conflict_free_swizzles` | WP7 | Host search of the conflict-free swizzles. |
| `swizzle.conflict_groups` | WP7 | Host LDS bank-conflict predictor. |
| `swizzle.derive_swizzle` | WP7 | Host choice of one conflict-free swizzle. |
| `sync.audit_ring_waits` | WP7 | Host check of the hand-written waits in built IR. |
| `sync.counter_limits` | WP7 | Host table of the largest wait value per counter. |

**`value`**

| Name | Family | Decision or reason |
|---|---|---|
| `budget.ResourceError` | WP7 | Error type of `check_budget`. |
| `budget.Resources` | WP7 | Record of the resources one kernel uses. |
| `copy.Support` | WP7 | Result type of the `supported` gates. |
| `device.DeviceProfile` | WP7 | Device fact (compute units, dies) that the dispatch passes in. `BlockMap` owns the decision that reads it. |
| `epilogue.Wave` | WP7 | Record of the wave index, wave tile and lane coordinates. |
| `sync.RingWaitFinding` | WP7 | Record of one finding of `audit_ring_waits`. |
| `sync.Token` | WP7 | Record of one issued group. |
| `sync.WaitError` | WP7 | Error type of `SyncLedger`. |
