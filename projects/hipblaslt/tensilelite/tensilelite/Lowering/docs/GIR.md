# GIR

This document is the developer reference for the GIR layer of the TensileLite
`UseLoopModel` path. It covers the lowering from LoopIR to the GIR, the GIR
data model, the edge state, the scaffold passes, the analyses, the
verification, the frame contract, the emission, and the development workflow.
`LoopIR.md` covers the schedule layer before the lowering.

## 1. Purpose

The GIR is the control-flow form of one kernel's main loop. It is a minimal
CFG of basic blocks. Each block has data movements (`Move`), computes (`Mma`),
semantic points (`Mark`), generation phis (`GenPhi`), and one terminator.

The GIR has these jobs:

- It states the dataflow of the rotating LDS and register buffers on each CFG
  edge.
- It holds the scaffold shape that the TensileLite KernelWriter emits
  (prologue, steady copies, drain, short path, early exits).
- It exports the frame contract to StinkyTofu.
- It gives the emit plan that `GirToRocisa` and `Emit.py` follow.

The GIR does not choose a schedule. The schedule comes from LoopIR. The GIR
does not place fences, barriers, or waits. StinkyTofu derives them from the
frame contract after its scheduler runs.

### 1.1 Boundaries

| Rule | Reason |
| --- | --- |
| `Lowering/gir/` imports no Theta and no LoopIR | A hand-authored GIR Program must work with no LoopIR. |
| `loopir_to_gir.py` and `cfg_patterns.py` are the only LoopIR readers | The lowering is the one boundary. |
| After the lowering, no code reads LoopIR again | The GIR holds every fact that later steps need. |
| Only the passes in `pipeline()` change the Program | Analyses and checks only read it. |
| Only `rederive_edge_state` writes the derived edge state | Passes edit the CFG, not the edge facts. |

## 2. Workflow

```text
LoopIR Program + ThetaTargetProfile
  │ lower_to_gir
  │   CfgPattern.match_root      select the topology pattern
  │   allocate_gens              one Gen for each (operand, region)
  │   _convert_body              Move / Mma with phases from the binding
  │   CfgBuilder.finish          blocks, terminators, BlockBinding per block
  │   attach_edge_state          project EdgeSemantics, then rederive_edge_state
  ▼
lowered GIR
  │ run_pipeline(pipeline())
  │   ScaffoldShapePass          FoldShortPath, EarlyExit, SplitPrefetchGuard, ScaffoldMap
  │   HoistCopiesPass            copy and read issue positions
  │   [ManualSchedulePass]       optional, SIA0 only
  │   CollectPendingMarksPass    region analyses → prog.pending
  │   PlacementPass              each PendingMark → one anchor
  │   ApplyMarksPass             insert the Marks in the bodies
  │   verify_gir, dataflow and ring checks
  ▼
finalized GIR
  │ check_plan                   (when LoopModelIRVerify is true)
  │ build_contract / install_frame_contract → StinkyTofu
  │ plan_program                 emit plan for each block
  │ Emit.py + GirToRocisa + leaves.py → rocisa instructions
```

`Components/LoopModel/Program.py` runs this workflow:

| Function | Steps |
| --- | --- |
| `loopModelGirProgram(writer, kernel)` | Production: Theta, decode, verify, lower, pipeline, check, cache |
| `lowerLoopModelProgram(source, profile)` | Validate and lower a LoopIR Program. Return a GIR Program unchanged. |
| `runLoopModelProgram(program, passes=None)` | Run the pipeline and `check_plan` on a GIR Program |
| `finalizeLoopModelProgram(source, profile)` | Lower, then run |
| `exerciseLoopModelProgram(source, profile)` | Finalize, then build the contract and the emit plan |
| `attachFrameContract(writer, stModule, kernel)` | Install the contract on the StinkyTofu module |
| `loopModelGirProgramCached`, `loopModelIrTextCached`, `loopModelGirTextCached` | Read the cache and make the dumps |

The cache key is the kernel name. A cached entry also records whether it was
verified, whether it has dependences, and the manual-schedule tag. A request
that needs more than the entry has builds the Program again.

Before it builds anything, `loopModelGirProgram` refuses a kernel whose
register rings are larger than the register file. Set `forceGenerateKernel` to
skip this refusal for a debug build.

## 3. Data model

### 3.1 Program

```text
Program
  blocks:          label → Block, in emission order
  entry:           label of the first block
  tiles:           logical operand fragments
  gens:            (operand, region) → Gen
  params:          target placement parameters (for example PrefetchGL2)
  meta:            geometry facts from the profile (extents, regions, MMA inputs,
                   valu_alloc, read_pointer_groups)
  edge_semantics:  (src, dst) → EdgeSemantics
  edge_attrs:      (src, dst) → EdgeAttr
  pending:         PendingMark list between CollectPendingMarks and ApplyMarks
  version:         change counter; bump() after each mutation
```

`prog.bump()` declares a mutation. `run_pipeline` drops the analysis cache
only when the version changes.

### 3.2 Block

```text
Block
  phase:       the label
  role:        a scaffold role string, from ScaffoldMap
  block_role:  BlockRole(kind, index, count, variant)
  body:        [Move | Mma | Mark]
  phis:        [GenPhi]
  term:        Goto | CondGoto | CondChain | Return
  model_only:  True for a block that the scaffold does not emit
```

`BlockRoleKind` values: `PROLOGUE`, `PREFETCH_PEEL`, `PREFETCH_SKIP`,
`PREFETCH_SKIP_ENTRY`, `STEADY_COPY`, `DRAIN`, `SHORT`, `JOIN`,
`PERSIST_GUARD`, `TILE_SETUP`, `TILE_CLOSE`, `PAP_COLD_LOAD`, `PAP_GUARD`,
`PAP_PREFETCH`, `TAIL_LOOP`, `RAP_SECTION`, `RAP_REUSE_GUARD`, `OTHER`.

`variant` distinguishes parallel tile copies that share the same role kinds
(for example RAP fill `variant=0` vs reuse `variant=1`).

A label is an opaque id. Do not find a block from its label text. Use
`blocks_for_role(prog, kind, variant=...)` or
`block_for_role(prog, kind, index, variant=...)`.

The role helpers give the frame facts of a block:

| Helper | Returns |
| --- | --- |
| `steady_copy_count(prog)`, `drain_count(prog)` | The counts from the roles |
| `chunk_index(prog, label)` | The global chunk coordinate of the block |
| `frame_contract_basis(prog, label)` | The block phase offset in the StinkyTofu frame |
| `folded_frame_base(prog)` | The chunk base when the steady loop takes zero trips |
| `reference_origin(prog, label)` | The absolute origin for timeline analyses |
| `peel_unit_skew(prog)` | The chunk lag of each descriptor from the prologue copies |
| `prefetch_guard(prog)` | The split prefetch ladder (peel, skip, join) |

### 3.3 Instructions

```text
Tile(operand, space, coord, shape)        logical data; no register, no address
Gen(id, ring)                             a loop-carried generation; the SSA value class
Ref(tile, phase, group, slot, reg_ring,
    unit_index, unit_indexes, issue_axes,
    covers, size_regs, size_bytes)        one use of a tile
Move(srcs, dsts, op, deps, advance,
     issue, unit, next_tile)              one hop down the memory hierarchy (`next_tile` marks PAP prefetches)
Mma(srcs, dsts, coord, block, deps)       one compute
Mark(kind, at)                            a semantic point with no data
```

A `Ref` phase is `RelativePhase(gen, delta)` or `AbsolutePhase(value)`. A
relative phase is a loop-carried offset from the generation. An absolute
phase is a fixed generation in a peeled block.

`Mark.kind` is one of: `phase_boundary`, `swap`, `gr_increment`,
`region_increment`, `descriptor_enable`, `gl2_prefetch`, `chunk_pin`,
`buffer_pin`, `guard_anchor`.

`deps` on a `Move` or `Mma` is the dependence ledger from LoopIR. Each entry
is `(endpoint, counter, kind, scope)`. The lowering includes it only when
`include_dependencies` is true (verification or `OutputLoopIR`).

### 3.4 Terminators

| Terminator | Meaning |
| --- | --- |
| `Goto(target)` | Unconditional |
| `CondGoto(pred, t_target, f_target)` | A guard, or a loop latch when `t_target` closes a back edge |
| `CondChain(arms, default, default_label)` | Ordered guarded exits, then a default |
| `Return()` | A sink with no successors |

There is no loop terminator. A counted loop is a `CondGoto` on its latch.
`counted_back_edge` makes one. `Trips(var, sub, div)` is the dynamic trip
count `(var − sub) // div`. `trips_to_pred` makes the `Pred` for the latch.

`successor_labels(block)` and `terminator_targets(term)` are the only CFG
successor authority. Blocks do not store predecessors, successors, or path
tables.

A LoopIR `Loop` lowers like this:

```text
N_copy == 1
  steady:  CondGoto(trips, t=steady, f=drain)

N_copy == 3
  steady0 → Goto steady1 → Goto steady2
  steady2: CondGoto(trips, t=steady0, f=drain)
```

The latch edge advances each Gen. The exit edge does not advance them.

## 4. Lowering

### 4.1 Patterns

`CfgPattern` recognizes one control-tree form and emits the blocks.
`CfgPattern.match_root` tries the registered patterns in priority order. If no
pattern matches, it uses `LinearPhase`.

| Pattern | Priority | Recognizes | Emits |
| --- | --- | --- | --- |
| `NestedPipeline` | 450 | A persistent outer PAP pipeline wrapping an inner pipeline | `persist_guard`, `pap_cold_load`, `tile_setup`, inner pipeline, `pap_guard`/`pap_prefetch` in drain, `tile_close` |
| `RapPipeline` | 450 | A two-level RAP persistent nest (`Loop(resident)` with fill `Let(reuse, 0)` and reuse `Loop(reuse)`) | Faithful fill (`variant=0`) and reuse (`variant=1`) static K-section chains (`RAP_SECTION`), 2-arm `reuse_guard`, and LoopIR-faithful PAP guards |
| `PersistentPipeline` | 400 | An unpipelined outer persistent `Loop` wrapping an inner pipeline | `persist_guard`, `tile_setup`, inner pipeline, `tile_close` |
| `TailedPipeline` | 300 | A pipeline followed by a separate tail loop | Inner pipeline handed off to a `TAIL_LOOP` block |
| `PipelinePhases` | 100 | An outer `Cond`: the then-arm has prologue, steady, and optional drain; the else-arm is the short path | Prologue, one block for each steady copy, drain peels, short blocks |
| `LinearPhase` | fallback | Any other Program | One block for each `Region`; a symbolic `Loop` becomes a counted back edge |

A pattern does not choose ring depths, prefetch leads, or generation numbers.
It copies predicates and trip counts from the LoopIR `Cond` and `Loop`. It
does not build them again from phase names.

`PipelinePhases` finds the steady copies by structure: the copy `Let` nodes of
the steady body. It does not use the axis name.

### 4.2 Body conversion

`_convert_body` converts the operations of one body. It flattens `Let`,
`Cond`, and `Switch` nodes under the current environment. It converts each
`Movement` to a `Move` and each `Compute` to an `Mma`.

Two structural flags control the conversion. They are not GIR roles.

| Flag | Set for | Effect |
| --- | --- | --- |
| `carried` | Steady and drain bodies, and each operation inside a symbolic `Loop` | A carried local read takes the profile prefetch lead (`read_prefetch_steps`) and the profile issue coordinate (`read_issue`). |
| `before_loop` | The pipeline prologue | The body runs before any trip. A TensorLoad keeps only its crossing-RAW dependences. Other operations keep only their RAW-residency dependences. |

An operation inside a symbolic `Loop` is always carried. It never takes
`before_loop`, also when the `Loop` is in the prologue.

`BlockRole` is an annotation. Analyses, the contract, and dumps read it. Body
conversion does not read it.

### 4.3 Generations

`allocate_gens(program, profile)` makes one `Gen` for each
`(operand, region)` that has a shared ring. `Gen.ring` is
`profile.shared_ring(operand)`.

A and B have independent rings. Different `PrefetchGlobalRead` leads and
different `LDSBuffer` depths give independent rings and independent advances
on the same CFG edge.

### 4.4 Block bindings and edge projection

The pattern records one `BlockBinding` for each block. The binding is the
LoopIR binding of that body: the bound axis and value, the absolute peel, the
loop axis and span, and optional per-Gen binds.

`project_edges(prog, bindings)` projects each CFG edge from the bindings of its
two blocks. `project_edge` is a pure function. `attach_edge_state` installs the
result and calls `rederive_edge_state`.

## 5. Edge state

### 5.1 EdgeSemantics

```text
EdgeSemantics
  phase_bind:    Gen → Absolute(expr) | Relative(axis, delta) | Identity
  carried_axes:  axes that the edge carries
  pred:          the arm predicate (derived)
  latch:         True on a dominance back edge (derived)
  exit:          True on an edge that leaves a natural loop (derived)
```

`phase_bind` and `carried_axes` are the LoopIR projection. The lowering
records them. `pred`, `latch`, and `exit` come from the CFG. Nothing states
them.

`phase_bind` is per Gen. Thus decoupled PGRA and PGRB do not need to stay in
lockstep on the same edge.

### 5.2 EdgeAttr

`EdgeAttr` gives one transfer for each Gen on one edge:

| Transfer | Meaning |
| --- | --- |
| `Assign(value)` | The Gen takes an absolute value |
| `Advance(delta)` | The Gen moves by `delta` (relative bind or latch) |
| `Identity` | No transfer |

### 5.3 `rederive_edge_state`

`rederive_edge_state(prog)` is the only writer of the derived edge state. It
does these steps:

1. `derive_edge_flags`: reconcile `edge_semantics` with the CFG edge keys.
   Derive `pred`, `latch`, and `exit`.
2. `derive_edge_attrs`: derive a complete `EdgeAttr` for each edge.
3. Make a `GenPhi` for each Gen at each join and each latch header.
4. Run `FrameMap` to its fixpoint on the transfer graph.
5. Call `prog.bump()`.

A pattern or pass that writes `EdgeAttr` directly is a defect.

### 5.4 CFG edits

A pass changes the CFG only through `CfgEdit`:

```python
with CfgEdit(prog) as edit:
    tail = edit.split(label, keep=n, stem="join", tail_body=body,
                      block_role=BlockRole(BlockRoleKind.JOIN))
    edit.diamond(label, pred, taken=peel, fall_through=skip, join=tail)
```

| Method | Action |
| --- | --- |
| `fresh_label(stem)` | A new unique label |
| `add_block(...)` | Add a block |
| `split(label, keep, stem, tail_body, block_role)` | Split a block in two |
| `remove(labels)` | Remove blocks |
| `set_terminator(label, term)` | Replace a terminator |
| `retarget(label, old, new)` | Move one successor |
| `refine_arm(label, target, cases)` | Split one arm into cases |
| `merge_arms(label, old_targets, new_target, pred)` | Collapse equivalent arms into one target |
| `branch(label, pred, taken, fall_through)` | Replace a terminator with a `CondGoto` |
| `place_before(target, new_label, ...)` | Insert a block before an existing target |
| `bind_block(label, binding)` | Attach a `BlockBinding` to a newly added block |
| `diamond(label, pred, taken, fall_through, join)` | Add a two-way branch with a join |
| `commit()` | Apply the edit |

The edit moves or inherits the projected binds of each new edge. The exit from
the `with` block calls `rederive_edge_state`. If a new edge has no bind to
inherit, the pass is incomplete. Repair the pass. Do not add the bind by hand.

## 6. Passes

`pipeline()` returns the pass order as data. `run_pipeline(prog, passes)` runs
the passes with one `AnalysisManager`, then verifies.

| Order | Pass | Changes | Action |
| --- | --- | --- | --- |
| 1 | `ScaffoldShapePass` | CFG | The only CFG-shaping stage. Encodes TensileLite scaffold assumptions to reshape LoopIR-faithful GIR into the scaffold CFG, running the five sub-passes below. |
| 1a | `RapScaffoldPass` | CFG, bodies | Shapes RAP+PAP onto the TensileLite scaffold: folds equivalent LoopIR PAP guard arms into one `PAP_PREFETCH` block, and inserts the primed-vs-cold `reuse_entry` dispatch (`PersistentPrefetchState == 0 -> reuse_pap_cold_load -> reuse_setup`) with reuse-loaded operands derived from GIR |
| 1b | `FoldShortPathPass` | CFG, bodies | Merges the `T < M` arm's value order into the prologue and drain, proves the equivalence, then removes the arm |
| 1c | `EarlyExitPass` | CFG | Adds the `T < M` entries that the scaffold takes |
| 1d | `SplitPrefetchGuardPass` | CFG | Puts the peeled prefetch that a short trip does not consume in its own block (peel, skip, join) |
| 1e | `ScaffoldMapPass` | Labels, roles | Maps generic blocks to the TensileLite scaffold sites. It does not change the CFG. |
| 2 | `HoistCopiesPass(reads=True)` | Bodies | Issues each copy at its earliest hazard-legal slot, and each read where its consumer is in the WMMA stream |
| 3 | `CollectPendingMarksPass` | `prog.pending` | Runs the region analyses and records their `PendingMark` values |
| 4 | `PlacementPass` | `prog.pending` | Resolves each `PendingMark` region to one anchor |
| 5 | `ApplyMarksPass` | Bodies | Inserts the placed Marks. It is the only body mutator of the mark passes. |

`ManualSchedulePass` is optional. `loopModelGirProgram` inserts it before
`CollectPendingMarksPass` when `GIRScheduleDumpPath` or `GIRScheduleLoadPath`
is set. It works only for a true SIA0 kernel (`ScheduleIterAlg` 0 and
StinkyTofu optimization level 0). It dumps or loads an editable block-local
schedule.

To add a pass:

1. Make a subclass of the `Pass` base class in `gir/passes/base.py`.
2. Read facts through `am.get(Analysis(), prog)`. Do not compute them inline.
3. Change the CFG only through `CfgEdit`. Change a body only in a pass.
4. Call `prog.bump()` after a mutation.
5. Add the pass to `pipeline()` at the position that its inputs need.
6. Add a unit test that runs the pass on a small Program and checks that the
   edge state and the dataflow stay correct.

## 7. Analyses

An analysis only reads the Program. `AnalysisManager` computes it lazily and
caches it until the next version change.

| Analysis | Result |
| --- | --- |
| `cfg` | Predecessors, dominators, back edges |
| `TripDomains` | For each edge: `admits` (trips that can take the edge) and `live` (those that can still reach an exit) |
| `FrameMap` | The set of phase vectors under which each block runs; a forward dataflow with union as the meet |
| `FrameHazards` | The LDS hazard edges for each rotation frame |
| `RegHazards` | The VGPR rotation hazard edges |
| `RegBand` | Validates the register rotation width; it does not choose it |
| `LdsBufferIds` | A dense id for each LDS buffer `(operand, region, ring)` |
| `LoopShape` (analysis) | The test position and trip count of a summation loop, from the CFG |
| `ShortPathFold` | Whether the `T < M` arm can fold into the prologue and drain |
| `SwapRegions` | Where the physical-pointer swaps go |
| `GrIncrementRegions` | Where the global-read address advance goes |
| `RegionIncrementRegions` | The TDM descriptor steps between storage regions |
| `Gl2PrefetchRegions` | Where the GL2 prefetch goes, once for each chunk and movement |
| `ValuePlacement` | Where the defs of a single-register resource go |

`TripDomains` correlates arms by trip symbol, not by predicate. Thus two
passes that each add a guard on the same symbol do not need to know about the
other pass. An empty intersection excludes the path.

To add an analysis:

1. Make a subclass of `Analysis` in `gir/analyses/`.
2. Give it a `cache_key` that includes every parameter that changes its result.
3. Read only the CFG, the roles, the edge state, and the bodies.
4. Do not change the Program.
5. Export it from `gir/analyses/__init__.py` if passes or the contract use it.

## 8. Verification

`run_pipeline` always runs these checks. A failure stops the build.

- `verify_gir`: structural checks (slots, block-scope coverage, rotation WAW,
  steady-loop count).
- `check_register_dataflow`: `OVERWRITE-BEFORE-USE` stops the build. A refill
  must not take a register back before its value is read.
- `check_ring_rotation`: `RING-DOES-NOT-ROTATE` stops the build. Each steady
  copy must advance each ring by its period.

`check_plan(prog)` runs the full semantic check when `LoopModelIRVerify` is
true. It includes the region and source coverage, the refill split, the drain
rotation, the unit-index range, and "each WMMA reads its own value". A
violation is a decoder or lowering defect. Repair it. Do not turn off the
check.

## 9. Frame contract

`build_contract(prog)` in `Lowering/gir/frame_contract.py` projects the
contract from the CFG, `EdgeAttr`, `TripDomains`, and the shared accesses. It
has no GIR CFG topology in its output.

- It does not make a guard from a block role or a label.
- Outer tile boundaries (`reset_edges` / `outer_back_edges` in `gir/analyses/cfg.py`),
  steady-copy guards (`_steady_copy_guard`), and outer PAP guards
  (`_outer_prefetch_guard`) are derived purely from CFG dominance and action anchors.
- It refuses a branch arm on a later edge when no trip of that arm can take
  the edge and still reach an exit (`TripDomains.live`).
- `install_frame_contract(prog, stModule)` installs the contract as a struct.
  Production uses only this call.

The record layout, the `.stir` text, and the StinkyTofu use of the contract are
in
[`shared/stinkytofu/docs/developer/gir-frame-contract.md`](../../../../../../shared/stinkytofu/docs/developer/gir-frame-contract.md).
TensileLite does not encode or parse that text.

## 10. Emission

`plan_program(prog)` (`gir/emit_plan.py`) is the pure half of the GIR to
rocisa step. It returns an ordered `EmitAction` list for each block. Action
kinds include `wmma`, `swap`, `gr_inc`, `region_inc`, `gl2_prefetch`,
`desc_enable`, and `guard_anchor`. The action ids are dense and stable across
the Program.

`plan_coverage` (`gir/coverage.py`) decides for each read act whether it
emits. It uses the merge that Theta supplies. It does not add a rule.

`Components/LoopModel/Emit.py` fills the KernelWriter scaffold sites:

| KernelWriter call | Emits |
| --- | --- |
| `loopModelFirstLoad` | The prologue/cold-load global loads and descriptor steps, at the end of `setupNewTile` |
| `loopModelTileSetup` | Post-cold-load descriptor setup pins (`TILE_SETUP`) |
| `loopModelPrologue` | The rest of the prologue role, then the prefetch guard ladder, after the shadow init |
| `loopModelSteadyIter` | One steady substep of the steady chain (or RAP K-section) |
| `loopModelDrainIter` | One drain substep |
| `loopModelPapGuard` | Outer PAP prefetch guard anchor (`PAP_GUARD`) |
| `loopModelPapPrefetch` | Next-tile PAP chunk-0 prefetch (`PAP_PREFETCH`) |

`girEmitStage` emits one block through `GirToRocisa`. `GirToRocisa` places
already-derived actions. It does not make a schedule. `Lowering/leaves.py`
turns one `Move` or `Mma` into instructions and defines the `<GIR: ...>`
assembly comment grammar. `Lowering/lds_geometry.py` gives
the per-tile LDS addresses.

Scaffold labels (for example `LoopEndL`) come from the `Pred` and the scaffold
map. They do not come from label text.

## 11. Dumps

`render_gir(prog)` prints the blocks, roles, terminators, phis, per-Gen edge
transfers, and the projected contract. `gir_text(prog)` adds the emit plan.
`gir_counts(prog)` gives the instruction counts for each block.

Set `OutputLoopIR: True` to write the dumps to the `ir/` directory. The dumps
are for people and tests. They are not a round-trip format. A match with an
older dump text is not a goal.

## 12. Development workflow

### 12.1 Find the owning layer

| Change | Put it in |
| --- | --- |
| A new CFG topology | A new `CfgPattern` with a priority |
| What a counted loop does to a Gen | The `BlockBinding` that the pattern records |
| A CFG rewrite | A pass that edits through `CfgEdit` |
| A fact from the CFG | An analysis under `gir/analyses/` |
| A new placement point | A region analysis, `CollectPendingMarksPass`, and a `Mark` kind |
| Which instruction a `Move` becomes | `Lowering/leaves.py` |
| A KernelWriter scaffold site | `Components/LoopModel/Emit.py` |
| A fence, barrier, or `s_wait_*` | StinkyTofu, through the contract |
| A schedule choice | LoopIR (see `LoopIR.md`) |

A new loop form is usually a composition of `Region`, `Loop`, `Cond`, `Switch`,
`Let`, `Movement`, and `Compute` that an existing pattern lowers. Add a new
`CfgPattern` only for a new topology. Do not add a case inside body
conversion.

### 12.2 Add a CfgPattern

1. Define a subclass of `CfgPattern` in `Lowering/cfg_patterns.py`.
2. Implement `match(fragment)`. Match on structure only.
3. Implement `emit(fragment, profile, include_dependencies=...)`.
4. In `emit`, call `allocate_gens`, convert each body with the correct
   `carried` and `before_loop` flags, and add the blocks with `CfgBuilder`.
5. Record a `BlockBinding` for each block. Set `BlockRole` on each block.
6. Call `CfgBuilder.finish`. It calls `attach_edge_state`.
7. Register the class with `@CfgPattern.register(priority=...)`. A more
   specific pattern must have a higher priority than the pattern it refines.
8. Add a unit test that lowers a hand-written LoopIR Program and runs
   `exerciseLoopModelProgram`.

### 12.3 Test

Run the unit suites in the gfx1250 container:

```sh
python3 -m pytest -q tensilelite/Tests/unit/test_gir.py \
  tensilelite/Tests/unit/test_loopmodel.py -n 8
```

Required test types for a GIR change:

- A hand-authored GIR or LoopIR Program through `exerciseLoopModelProgram`.
- Edge-state preservation after each changed pass.
- Verifier rejection of stale or incomplete edge state, when the change
  touches `rederive_edge_state` or `CfgEdit`.

Then run the parity gate in `LoopIR.md`, section 11.4. Executable parity is
the accepted-solution manifest and ELF `.text` for each YAML and each
`ScheduleIterAlg` 0 and 4, compared with the pinned baseline tree.

## 13. Invariants

1. `term` is the only CFG authority. No block stores predecessors or
   successors.
2. `rederive_edge_state` is the only writer of `pred`, `latch`, `exit`,
   `EdgeAttr`, and phis.
3. Passes change the CFG only through `CfgEdit`.
4. No analysis, pass, contract, or emitter finds a block from its label text.
5. `BlockRole` annotates. Body conversion does not read it.
6. The GIR does not import Theta or LoopIR, and does not read LoopIR after the
   lowering.
7. The frame contract has no GIR CFG topology and no role-based guard.
8. Fences, barriers, memory tokens, and waits belong to StinkyTofu.
