# rocke.tiling -- human-approachable tiling + MMA primitives

A human-approachable, N-D tiling and MMA primitives layer for rocKE. It lets an author express a
tiled GEMM/MMA kernel -- or any custom thread/register distribution -- without hand-writing the raw
`TileDistributionEncoding` integer sequences, and resolves the concrete hardware intrinsic for the
bound target so authorship stays target-agnostic.

```python
from rocke.core.ir import F16, F32
from rocke.tiling import (
    TileMma, make_tensor_desc, make_window, make_fragment,
    fill_fragment, load_fragment, store_fragment,
)

mma = TileMma((16, 16, 16), a=F16, b=F16, c=F32, target="gfx90a")  # IR-free resolve
acc = make_fragment(mma.c_desc, F32)
fill_fragment(b, acc, 0)
for k0 in range(0, K_LEN, 16):
    k = b.const_i32(k0)
    a_frag = load_fragment(b, a_ptr, make_window(a_td, (m, k)), mma.a_desc, lane)
    b_frag = load_fragment(b, b_ptr, make_window(b_td, (n, k)), mma.b_desc, lane)
    acc = mma(b, a_frag, b_frag, acc)          # TileMma owns the whole wave-tile subtile grid + order
store_fragment(b, c_ptr, make_window(c_td, (m, n)), acc, lane)
```

## Two authoring styles
- **Operand style** -- `TileMma` + the verbs above, imported from the package root. LLVM schedules
  the instructions. Any layout, any rank, ragged edges.
- **Atom style** -- copy atoms, movers, `MmaAtom`, `SyncLedger` and a pipeline class, imported from
  their modules (`rocke.tiling.copy`, `.pipeline`, ...). The atoms fix the hot-loop instruction order.
  The kernel file holds no wait count, LDS offset, swizzle formula or architecture branch. Examples:
  `rocke/kernels/gemm/atom_*.py` (GEMM) and `rocke/kernels/attention/atom_attn_fwd*.py` (attention-forward).

## Documentation
- `docs/tiling_architecture.md` -- the layers, the dependency rules, the data flow of a GEMM, the
  pipeline family, the verification tools and the state. **Start here.**
- `docs/tiling_atoms_api.md` -- the atom layer interface: facts, LDS layout, copy atoms and movers,
  `MmaAtom`, `SyncLedger`, grid, pipelines, C movers, a worked ring GEMM, the API change list.
- `docs/tiling_api_surface.md` -- the operand layer: every root-level surface, its default
  (MMA-driven) mode and its manual override, a composability matrix, and runnable examples. Its
  section 3 is the one home of the axis convention and of LDS buffers described by their descriptor.
- `docs/tiling_api_contract.md` -- the why: the promotion gate, the audience tiers, the rules (sec 9:
  the atom layer).
- `docs/tensor_transforms_api.md` -- the coordinate-graph package: units, kinds, rules and every error.
- `docs/tensor_transforms_guide.md` -- coordinate graphs by example: halos, K splits, the grouped-query head
  fold, swizzles, addresses, checks, and CK `pad` in rocke.

## Package layout
```
-- substrate --
encoding.py         WarpDistributionEncoding -- the foundational coordinate-transform type
register_mapper.py  RegisterMapper / LaneRegister -- pure-int lane x register -> coordinate
tensor_transforms/  coordinate graphs -> split element addresses + derived bound checks
traits/             typed MMA traits loader/catalog + committed mma_traits.json
-- operand layer (re-exported at the root) --
descriptors.py      TensorDesc + TensorWindow (memory model, global and LDS) + make_tensor_desc /
                    make_window + check_gemm_shapes
memory.py           the cooperative global->LDS bridge: cooperative_load_desc, lds_tile_desc, lds_store / lds_read
fragments.py        TileDesc + Fragment (register model) + make_fragment / fragment_length
emit.py             b-first IR verbs: load_fragment / store_fragment / fill_fragment + coordinates
layouts/            make_tile_desc -- quantity-major human-approachable distribution authoring
mma/                TileMma + Tiling; the A/B/C warp-encoding calculators; layout styles
transforms/         transform observers + transform_fragment
scheduling.py       InstrClass + derive_sched_group_counts (sched_group_barrier cadences)
-- atom layer (import from the module) --
device.py           DeviceProfile -- CU and XCD count, passed in by the dispatcher
budget.py           Resources, check_budget, checked_budget -- LDS and thread budget before compile
swizzle.py          XorSwizzle + the conflict-free swizzle search
lds_tile.py         LdsTile (the tile carries its swizzle), lds_buffer, lds_addresses
kpack.py            KPermutation + check_k_pack -- the K order of a wide LDS read
copy.py             G2R R2L L2R G2L L2RT, RegStagedTileCopy, AsyncLdsTileCopy, AsyncLdsKRowCopy,
                    MmaOperandReader, MmaOperandTrReader, GlobalMatrix
mma_atom.py         MmaAtom, KPack
sync.py             SyncLedger, Token, barrier / fence / priority, audit_ring_waits
grid.py             BlockMap (tile order, XCD remap), WaveGrid
pipeline.py         KLoop, SlabPipeline, TwoSlotPipeline, RingPipeline, MidBarrierRing, PingPongRing
epilogue.py         AccLayout, DirectStore, LdsStagedStore, PermlaneWideStore, FragmentStore,
                    select_c_store, BiasActivation, cast
-- side tools --
visualization/      describe() + text forward/inverse layout maps + layout rendering
analysis/           pure models: coalescing, vectorization, round trip, soundness
probes/             GPU probes of the tiling gates
lds_conflict.py     LDS bank-conflict models and simulators
layout_optimizer.py min-cost transform search
tiling_recorder.py  emit recorder for the visualization pipeline
```
Kernels: the atom kernels are in `rocke/kernels/gemm/` and `rocke/kernels/attention/`; the demo and control kernels are in
`rocke/helpers/tiling/kernels/`. The old import path `rocke.helpers.tiling.<module>` is an alias of
`rocke.tiling.<module>`. Tests mirror the package at `platform/python/rocke/tests/helpers/tiling/`.

## Running tests
```
PYTHONPATH=platform/python <repo>/.venv/bin/python -m pytest platform/python/rocke/tests/helpers/tiling/ -q
```
A test that launches a kernel is marked `gpu`; add `-m "not gpu"` to run only the offline suite.
The operand-layer GPU tests run on gfx90a; the atom kernels need gfx942 or gfx950.

## Status
Dense MMA GEMM on gfx90a is BUILT and bit-exact: single-atom and wave-tile subtiling (M/N/K grid +
`order`), the human-approachable `make_tile_desc` authoring surface, clipping/bounds for ragged
tiles, LDS staging through the tensor descriptor, and target-agnostic MMA resolution. `c_transpose`,
interleaved layouts, sparse, and MX are designed-in reserved seams.

The atom layer expresses four hand-written GEMM families (gfx942 K64 and K32, gfx950 f16 and f8
LDS-DMA) and one held-out GEMM with bias and activation. The atom kernels are bit-exact against the
controls, and their hot loops equal the controls up to register renaming. Limits and open items:
`docs/tiling_architecture.md` sec 8.

## Engineering standards
- Descriptive names for every argument, variable, and class; no obfuscating short names.
- Composition over inheritance; small, focused classes; fail-fast validation at the API boundary
  (builtin exceptions, `__post_init__` checks, a message template
  `"{what_failed} -- {param}={bad_value}, expected {constraint}"`; every raise has a unit test).
- PYTHON_STYLE compliant: modern typing (`list[int]`, `X | None`, `collections.abc`),
  `from __future__ import annotations`, relative intra-package imports, `@dataclass(frozen=True)`
  value objects, black (88 cols), `__all__` + `__init__` re-exports. `M/N/K` are reserved for the
  MMA atom shape; tiling uses `TILE_*` / `WAVE_*`.
