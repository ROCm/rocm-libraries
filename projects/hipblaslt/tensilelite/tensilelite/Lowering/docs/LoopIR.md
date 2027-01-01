# LoopIR

This document is the developer reference for the schedule layer of the
TensileLite `UseLoopModel` path. It covers Theta, the quantity model, the
LoopIR program, the producers of LoopIR, the transforms, the derived
dependences, and the development workflow. `GIR.md` covers the lowering from
LoopIR to the GIR and the steps after the lowering.

## 1. Purpose

LoopIR is the schedule of one kernel. It gives the order of the operations,
the loops, the phases of the pipeline, and the conditions. It does not give
addresses, register numbers, instruction widths, or waits.

LoopIR is the experimental surface for kernel developers. A developer can:

1. let the decoder build the Program from Theta;
2. change a decoded Program with a transform;
3. write a Program by hand.

All three Programs go through the same lowering, the same scaffold, the same
frame contract, and the same emitter. No downstream layer knows which
producer made the Program.

## 2. Layer stack

```text
kernel parameters (Solution)
  │  Components/LoopModel/Theta.py::loopModelTheta
  │  LoopModel/adapter.py::params_to_theta
  ▼
Theta                       what the kernel is
  │  LoopModel/quantities.py    schedule quantities
  │  LoopModel/decoder.py       ThetaEmitter, ThetaTargetProfile
  │  LoopModel/skeleton.py      LoopSkeleton, LoopShape plugins
  ▼
LoopIR Program + profile    the schedule
  │  LoopModel/checks.py::validate_loopir
  │  Lowering/loopir_to_gir.py::lower_to_gir        (GIR.md)
  ▼
GIR → scaffold → frame contract → rocisa → StinkyTofu
```

Each arrow is a substitution point:

| Substitution | Requirement |
| --- | --- |
| Replace `decode_theta` with a different producer | The new Program lowers and emits with no change to lowering, contract, or Emit. |
| Change a LoopIR Program and lower again | The GIR, contract, and Emit follow from the new tree. |
| Supply a GIR Program directly | The contract and Emit work with no LoopIR. |
| Edit the CFG in a scaffold pass | `rederive_edge_state` rebuilds the edge state. No pass writes it. |

### 2.1 Ownership

| Module | Owns | Does not own |
| --- | --- | --- |
| `LoopModel/theta.py` | Operands, axes, placements, movements, agent assignment | Control flow, quantities |
| `LoopModel/adapter.py` | The conversion from kernel parameters to Theta | Schedule decisions |
| `LoopModel/geometry.py` | Coverage, strides, presence, carrier merge, ring-address expressions | Leads, buffer counts, copy counts |
| `LoopModel/quantities.py` | All schedule scalars, the VA policy, refusals, register timelines | Program structure |
| `LoopModel/decoder.py` | Operation selection (`ThetaEmitter`) and the target profile | Phases, regions, copy bodies |
| `LoopModel/skeleton.py` | Shape selection, phase construction, refill order | Lowering |
| `LoopModel/loopir/` | The Program type, transforms, effects, dependences, render | Theta, GIR, targets |
| `LoopModel/checks.py` | `validate_loopir` | Repairs |
| `Components/LoopModel/Program.py` | Build, inject, verify, and cache one kernel's Program | Schedule decisions |

## 3. Theta

Theta tells what the kernel is. It has no control flow.

| Field | Meaning |
| --- | --- |
| `operands` | Each tensor and its placement trajectory |
| `ord` | The permutation of looped axes, outer to inner |
| `agent_assignment` | Which loop axis each hardware agent level serves, and the producer/consumer split |
| `fused_copy_groups` | Which operands share one copy movement, and the steps of that walk |
| `wave_count` | The number of waves in the workgroup |
| `per_region_completion` | A separate completion class for each storage region |
| `suppress_no_load_loop` | All trips stay in the loop; no peeled ramp-out |
| `tail_loop` | The modelled K-loop hands off to a separate tail loop after exit |
| `prefetch_across_persistent` | Next persistent tile's chunk-0 load overlaps the current tile's exit (`PAP`) |
| `reuse_across_persistent` | Hold one operand (`1` = A/MXSA, `2` = B/MXSB) resident in registers across persistent reuse tiles (`RAP`) |
| `rap_resident_ktiles` | Static K-tile capacity `R` held resident under RAP (`>= PGR + 1`) |

An `Operand` has a `Trajectory`. The trajectory is an ordered list of
placements: `Global`, then optionally `Shared`, then `Fragment` (registers).
A `Movement` connects two adjacent placements. Its offsets give how far ahead
the movement runs on each axis.

The `Fragment` gives the register groups (`g0`, `g1`, ...), the group policy
(`inplace`, `unroll`, `pipeline`, or a fixed count), and, after derivation,
`ring_depths` for each group. The `Shared` placement gives `ring_depth` (the
LDS buffer count) and the storage `RegionLayout`.

`Theta.__post_init__` derives one `OperandGeometry` for each operand. Use
`theta.geometry(op)` to read it. Do not compute the traversal again in a
consumer.

## 4. Quantities

`QuantityTable` is the only API for schedule scalars. The decoder, the
skeleton, the renderer, and the register allocator read leads, buffers,
placements, and refusals through it.

The executable code is the numeric authority. If a docstring and a helper do
not agree, correct the docstring. Do not change a number to agree with a
comment. A numeric change needs a proven defect and its own test.

### 4.1 Units

Each public name includes its unit. Do not add a public API that uses a bare
`slot`, `step`, `unit`, `depth`, or `width`.

| Symbol | Unit | Meaning |
| --- | --- | --- |
| `M` | tiles / instruction | Carrier group size (`read_merge`) |
| `L` requested | prefetch-units | The local-read offset that Theta states on the prefetch axis |
| `L` selected | prefetch-units | The requested lead after the whole-set staging rule, before caps |
| `L` realized | prefetch-units | The selected lead after the register, staging, warm-up, and walk caps |
| `U` | walk-positions / prefetch-unit | Positions that one prefetch-unit covers |
| `W` | walk-positions / carrier | Carrier walk step; `1` when `M ≤ 1` |
| `D` | walk-positions | Read-ahead distance, `D = L · U · W` |
| `Span` | walk-positions / chunk | Reload span of one reduction chunk |
| `X` | chunks | Chunks crossed, `X = ⌊(Span − 1 + D) / Span⌋` |
| `C` | regions | Concurrent region multiplicity |
| `VA` | register buffers | Register ring depth of one group |
| `S` | LDS buffers | LDS ring depth |
| `P` | walk-positions / trip | Ring positions that one trip visits |
| `N_copy` | steady bodies | `lcm` over groups of `VA / gcd(VA, P)` |

### 4.2 The table

`QuantityTable(theta, depths=None)` holds one `(theta, depths)` pair. When
`depths` is absent, it derives the depths with `build_S`.

| Method | Returns |
| --- | --- |
| `selected_lead(op)` | `L` selected |
| `realized_lead(op, prefetch_units)` | `min(prefetch_units, cap)` for the operand |
| `read_ahead_prefetch_units` | The largest selected lead of the shared-read operands |
| `register_buffers(op, group)` | Placed `VA` of one group |
| `geometry(op)` | `OperandGeometry`: `U`, `W`, `Span`, `C`, presence axes, coverage |
| `lead(op)` | `OperandLead`: requested, selected, and per-group `GroupLead` |
| `ring(op, group)` | `OperandRing`: placed and selected buffers, `S`, `P`, live peak, reuse floor, trip copies |
| `steady_copy_count()` | `N_copy` |
| `copy_must_lead(op)` | True when the shared copy must come before this trip's reads |
| `copy_first_operands()` | The operands for which `copy_must_lead` is true |
| `readahead_shift(op, prefetch_units, ...)` | `(D, strides, span, extents)` |
| `loads_in_place(op, prefetch_units, group)` | True when the refill returns to its source register |
| `read_placement(op, prefetch_units, ...)` | Register ring buffers and LDS source buffer after the lead |
| `preloaded_tiles(op, prefetch_units)` | Tiles that the prologue loads before the first trip, at the realized lead |
| `preload_leaders(theta, op)` | One tile for each carrier; the tiles the prologue can load |
| `refusal(op, group, prefetch_units)` | A `PrefetchRefusal`, or `None` |
| `refusals(prefetch_units=None)` | All refusals of all groups |
| `as_mapping(op)` | A flat diagnostic mapping of all the values above |

The operand cap does not depend on the group. A group's realized lead is
different from its siblings only through the refusal that it reports.

### 4.3 Formulas

These formulas name what the helpers do. The helpers are the authority.

Staging cap:

```text
for L from L_requested down to 0:
    D = L · U · W
    X = ⌊(Span − 1 + D) / Span⌋
    if X == 0: accept L
    if copy_offset == X and S > copy_offset: need = X
    else: need = X + 1
    if copy_offset >= need: accept L

L_staged = min(L_requested, Σ_g VA(op, g), accepted L)
```

When an operand reloads the whole set, the lead also has the limit
`⌊max(0, copy_offset − 1) · per_chunk⌋`.

Warm-up cap and walk cap:

```text
leaders = preload_leaders(theta, op)     # one tile for each carrier
reads   = { position(c) mod Span : c in leaders }

for L from L_staged down to 0:
    D = L · U · W
    if D > |leaders| · W: continue       # the prologue cannot warm that many positions
    if ∃ p in reads: (p + D) mod Span ∉ reads: continue
    accept L

L_realized = accepted L
```

The steady read starts `D` positions ahead. Thus `D` positions must hold data
at the start of the loop. The prologue has one tile for each carrier, and each
tile covers `W` positions. It can warm `|leaders| · W` positions. The model
refuses a larger lead.

One merged read is one position of the walk. A shift must send each read
position to a read position. A merge whose axes are not adjacent in the walk
has no non-zero shift that does this. The loop then reads one carrier twice in
a trip, and it never reads another carrier. The model refuses such a lead and
gives the reason `walk`.

VA policy for one group (`group_register_buffers`):

```text
floor    = max(live_peak(D=0), reuse_floor)
prefetch = live_peak(D)
inplace  → floor
N        → max(floor, N)
unroll   → max(floor, prefetch, rate)
pipeline → the smallest w in [max(floor, prefetch), rate] with rate % w == 0
```

Under RAP (`rap_resident_register_buffers`), each resident operand keeps all
`R` K-tiles in registers simultaneously, so its ring depth is
`ring_period · R` (one full ring period per resident K-tile).

Copy must lead:

```text
copy_must_lead(op) ⇔ X ≥ 1 ∧ copy_offset == X ∧ S > copy_offset
```

In-place refill:

```text
loads_in_place(op) ⇔ D ≠ 0 ∧ ∀ g: D % (PU · VA_g) == 0
```

Steady copies:

```text
turns(g) = VA_g / gcd(VA_g, P)
N_copy   = lcm over g of turns(g)
```

### 4.4 Geometry

`geometry.py` holds the structural facts only. Typical functions are
`reload_modes`, `axis_strides`, `coverage_factors`, `presence_axes`,
`carrier_walk_step`, `group_register_positions`, `group_physical_registers`,
`ring_period`, `ring_slot`, and `position_terms`.

Do not put a lead, a buffer count, or a copy count in `geometry.py`. A unit
test (`test_geometry_contains_no_quantity_or_timeline_policy`) checks this.

## 5. The Program

### 5.1 Schema

```text
Program(
    params:   tuple[Param, ...],
    axes:     tuple[Axis, ...],
    operands: tuple[Operand, ...],
    body:     tuple[LoopIR, ...],
    agents:   tuple[tuple[Axis, Scope], ...],
)

LoopIR :=
    Movement | Compute | Loop | Cond | Let | Switch | Region

Movement(op, transfers, completion, effect=None)
    op: TENSOR_LOAD | DS_LOAD | GLOBAL_LOAD | STORE
Transfer(local_tile, source, destination, effect=None)
    source, destination: GLOBAL | SHARED | REGISTER
Effect(tile, where=TRUE)
Compute(op, reads, writes, completion)          # op: WMMA
Tile(operand, indices)
Operand(name, axes, role)                        # role: INPUT | OUTPUT

Loop(axis, lo, hi, body)
Cond(pred, then_body, else_body)
Let(axis, value, body)
Switch(expression, cases, otherwise)
Region(tag)                                      # PROLOGUE | STEADY | DRAIN | SHORT
```

`Region` is a marker in a body sequence. It has no runtime cost. It does not
wrap a body and it does not carry a number.

LoopIR has no `Peel`, `Wait`, `Sync`, authored dependence, or copy-loop node.
A pipeline warmup is ordinary `Let` nodes under `Region(PROLOGUE)`. A
multi-copy steady body is ordinary `Let` nodes of one copy axis.

### 5.2 Axes

There is one `Axis` type. The use of the axis gives its meaning:

- A `Loop` binds successive instances of its body.
- `Program.agents` names the axes of cooperating agents. The wave is an agent.
  It is not a `Loop`.
- An axis in a tile index names a logical tile.

An agent axis is in an effect tile only when the producer writes it there.

### 5.3 Movements

Each `MovementOp` has one legal endpoint pair. The `Movement` constructor
checks it:

```text
TENSOR_LOAD   GLOBAL   → SHARED     (effect tile → effect tile)
DS_LOAD       SHARED   → REGISTER   (effect tile → local tile)
GLOBAL_LOAD   GLOBAL   → REGISTER   (effect tile → local tile)
STORE         REGISTER → GLOBAL     (local tile  → effect tile)
```

Each `Transfer` has one wave-local `local_tile`. Each transfer has exactly one
`Effect`, from the transfer or from its movement. A wave-sensitive effect tile
names the wave. The local tile does not name it. Thus a TensorLoad to DS_LOAD
dependence keeps the wave identity, and a WMMA reads only the wave-local
register tiles.

Example:

```python
copy_a = Movement(
    TENSOR_LOAD,
    transfers=(
        Transfer(local_tile=A[iteration, m], source=GLOBAL, destination=SHARED),
    ),
    completion=copy_completion,
    effect=Effect(A[iteration, wave, m]),
)
```

This movement moves the logical tile `A[iteration, m]` from global memory to
shared memory. It does not tell where the bytes are.

One movement that covers several tiles has several transfers. The coverage
stays on that operation. It does not add a Program axis.

### 5.4 Completion classes

Each movement unit has a `CompletionClass` identity. Per-region completion
gives one class for each region. A target can map several classes to the same
hardware counter. `required_dependences` derives the waits from the Program
structure. There are no authored wait nodes.

### 5.5 Split and fuse

TDMSplit and TDMFuse exist only on the TensorLoad side:

- One split TensorLoad instruction is one `Movement`.
- A fused TensorLoad is one `Movement` with several `Transfer` values.
- Disjoint partitions use transfer predicates.
- Local reads and computes name their own logical tiles.

The `_split` axis is a serial axis and a tile coordinate. Dependence analysis
has no split or fuse special case. It intersects effect tiles.

## 6. Producers

### 6.1 Production: `decode_theta`

`decode_theta(theta)` is the production producer. It does these steps:

1. `ThetaEmitter(theta, quantities).emit()` selects the movements, computes,
   and stores, and builds a phase-free nest. The result is a
   `ThetaOperationBundle`.
2. `LoopSkeleton(theta, operation_bundle=bundle).build()` runs the steps in
   section 6.2.
3. `ThetaProfileFactory.finalize` stamps a `ThetaTargetProfile` for that exact
   Program and returns `DecodedSchedule(program, profile)`.

The leaf nest of the emitter:

```text
inner_nest(depth) =
    leading reads          # lead 0, or the read does not run ahead
    + compute              # at the leaf only
    + inner_nest(depth + 1)
    + trailing reads       # the read runs ahead

iteration tree = outer axes(copies + inner_nest(0) + stores)
```

A read that runs ahead is trailing at its level. A copy stays outside the
inner nest. When `copy_must_lead` is true, the copy comes before the reads.

### 6.2 `LoopSkeleton.build`

```text
program = bundle.seed_program()
program = phases.place_and_retime(program)     # logical read shifts, no regions
shape   = LoopShape.find(phases)               # plugin registry
program = shape.construct(program, phases)     # Region-marked Program
program.shape = type(shape).__name__
return profile_factory.finalize(program)
```

`StandardPipelineShape.construct` runs these phase steps in this order:

| Step | `PhaseBuilder` method | Result |
| --- | --- | --- |
| 1 | `construct_pipelines` | One prologue (peels and preloaded fills), one steady, one drain for each runtime axis, and a `SHORT` arm when the trip can be shorter than the peel |
| 2 | `merge_prologue` | Unrolled prologue reads and copies |
| 3 | `finish_steady` | Deferred copies and materialized copy runs |
| 4 | `finish_drain` | The drain; its last step already has the suppressed reads |
| 5 | `refill` | Refill order for computes and local reads in steady and drain |
| 6 | `nest` | No change for the standard shape |

### 6.3 Shape plugins

`LoopShape.find` tries the registered shapes in priority order. If no shape
matches, it uses `StandardPipelineShape`.

| Shape | Priority | Matches | Change to the standard steps |
| --- | --- | --- | --- |
| `RapLoopShape` | 250 | `theta.reuse_across_persistent` is set | Builds the two-level persistent nest (`Loop(resident, 0, G)` containing fill `Let(reuse, 0)` and reuse `Loop(reuse, 1, U)`), each with `R` static K-tile sections (`Let(iter, 0..R-1)`) and optional PAP chunk-0 prefetches |
| `NestedPapShape` | 200 | A runtime loop inside another runtime loop with `prefetch_across_persistent` | `nest` pipelines the outer persistent loop around the finished inner pipeline, emitting cold chunk-0 load + next-tile prefetch in drain |
| `PersistentLoopShape` | 150 | A runtime loop inside another runtime loop (without PAP or RAP) | Wraps the inner pipeline in an unpipelined outer persistent `Loop(persist, 0, P)` |
| `CopyLoopShape` | 100 | `steady_copy_count() > 1` | `steady` calls `copy_steady(copies)` |
| `StandardPipelineShape` | fallback | Always | None |

`copy_steady` makes `N_copy` steady bodies as `Let(_steady_copy, i)` nodes. It
adds a residue `Switch` around the compute only when the ring needs it. The
classic HalfPLR case (`VA = 3`, `P % 3 ≠ 0`) is one instance of this shape.

Two rings can have one depth and two rates. One merged read moves the walk by
one position. Its parent moves the walk by `W` positions. A companion that
follows its parent's depth thus names a different residue stride.

The strides stay interchangeable. `copies` is `VA / g`, a step is `P / g`, and
these two values are coprime. Each stride is therefore a unit modulo `copies`.
A unit only renames the cases of the one cycle, and all the cases hold the
same body. `_ring_residue` takes the smallest stride.

`nested_pap` gives the outer loop the same phase structure. The outer steady
`Loop` runs every trip except the last. A drain `Let` runs the last trip. Each
trip runs the whole inner pipeline. The outer prologue is empty: lowering
issues the first inner prologue there, and each next inner prologue from the
trip before it. `SHORT` is the zero-trip case.

To add a shape:

1. Make a subclass of `StandardPipelineShape` (or `LoopShape`).
2. Override `from_context` (or `matches`) to select the shape from structure
   or quantities.
3. Override only the phase methods that change.
4. Register it with `LoopShape.register(MyShape, priority=...)`.
5. Keep the result in ordinary LoopIR nodes. Do not add a node kind.
6. Do not change the lowering. If the lowering cannot read the result, see
   `GIR.md`, section "Patterns".

### 6.4 Hand-authored Programs

Use one of these entry points:

| Entry | Use |
| --- | --- |
| `LoopSkeleton(theta, operation_bundle=bundle)` with a custom bundle | Keep the decoder operations, change the shape |
| `profile_for_program(theta, program)` | Get the physical rings and placements for a hand-written Program |
| `Components.LoopModel.Program.finalizeLoopModelProgram(source, profile)` | Lower, scaffold, and verify a LoopIR Program or a GIR Program |
| `Components.LoopModel.Program.exerciseLoopModelProgram(source, profile)` | Do the same steps, then build the contract and the emit plan |

`exerciseLoopModelProgram` returns `program`, `contract`, and `emit_plan`. It
is the entry for a layer substitution test.

The profile is finalized for one Program. If a rewrite changes a read tile and
keeps the operation identity, finalize the profile again. The lowering rejects
a stale profile. It does not ask Theta again.

## 7. Target profile

`ThetaTargetProfile` supplies physical facts that are not LoopIR values. The
lowering reads only these methods:

| Method | Fact |
| --- | --- |
| `shared_ring(operand)` | LDS ring depth for the Gen of that operand |
| `register_refill_in_place(operand)` | The register refill reuses its buffer |
| `shared_refill_in_place(operand)` | The LDS refill overwrites a generation in flight |
| `read_prefetch_steps(op)` | Prefetch lead of a carried local read |
| `read_advance(op)` | Advance of that read on the latch |
| `read_issue(op, environment)` | Issue coordinate of a carried local read |
| `read_issue_axes(op)` | Axes that the issue coordinate uses |
| `register_location(...)`, `unit_index`, `region_index` | Register and region numbering |
| `bulk_bytes(operand)`, `fragment_regs(operand)` | Transfer sizes |
| `copy_first` | Operands whose copy must lead |
| `as_meta()` | Geometry facts copied to `Program.meta` (axis extents, regions, MMA inputs) |
| `validate(program)` | Rejects a profile that does not match the Program |

## 8. Transforms

A transform is a function `Program → Program`. `compose(*transforms)` applies
them from left to right. Transforms change and return the same `Program`.
Operation values are immutable. One operation can have several structural
occurrences. The transforms keep its identity.

| Transform | Action |
| --- | --- |
| `rewrite`, `replace`, `insert`, `append` | Structural edits |
| `partition_movement` | Splits one movement into partitions |
| `fuse_movements` | Joins movements into one movement with several transfers |
| `substitute_operation`, `rewrite_operation` | Replaces an operation and keeps its identity |
| `pipeline(program, loop, specifications)` | Builds prologue, steady, drain, and short from operation advances |
| `defer`, `hoist`, `unroll` | Moves or unrolls nodes |

Keys are operation values, not strings.

### 8.1 Logical retiming

Read-ahead changes the logical tile and the issue position of the read. It
does not change an address.

```text
position = Σ (axis_i / coverage_i) · stride_i
shifted  = position + logical_advance
digits   = mixed-radix(shifted)          # a carry increments iteration
the drain keeps the read when position + logical_advance < logical_span
```

Example with `Mo = 2`, `Mi = 1`, and a one-tile advance:

```text
(iter, Mo=0, Mi=0) → (iter,     Mo=1, Mi=0)
(iter, Mo=1, Mi=0) → (iter + 1, Mo=0, Mi=0)
```

An operand that does not change over an enclosing axis can need two
first-touch placements around a wrap. A `Cond` gives that choice.

The wrap guard compares the advance against the reload cycle. State the two
values in one frame. The ring turns in carriers. A merge that the per-axis
factors cannot state leaves the walk in tiles. Multiply the cycle by `W` in
that case. If you do not, the cycle is too small. The guard then defers reads
to the last broadcast pass, and the first trip reads registers that no read
has filled.

## 9. Effects and dependences

Effects and dependences are analyses. A producer does not write them.

```text
EffectInstance(occurrence, endpoint)
    endpoint: MovementSource | MovementDestination | ComputeRead | ComputeWrite
Dependence(complete: EffectInstance, issue: EffectInstance, domain)
```

All order is from a completion to an issue:

```text
complete(effect A) → issue(effect B)
```

The endpoint gives the read or write role. Thus RAW and WAR are derived.
LoopIR does not derive a logical WAW. Physical buffer reuse is a GIR fact.

The relation makes the semantic tiles of the two effects equal under their
loops, bindings, predicates, local coverage, and agents. Thus split regions,
fused issues, and per-wave partitions give per-tile dependences, not one wait
for the full operand.

When affine analysis cannot prove a loop-carried distance, the relation stays
and the consumer waits. Only a relation that is proven empty is removed.

| Function | Use |
| --- | --- |
| `dependences(program)` | Exhaustive symbolic oracle for hand-written and test Programs |
| `required_dependences(program)` | Dominating completion waits from the structure |
| `effects`, `effect_points`, `dependence_points` | Diagnostics |

A decoded Program uses a bounded ledger from the TensorLoad, DS_LOAD, and
Compute roles. Production does not make every occurrence pair.

## 10. Validation and dumps

`validate_loopir(program, profile)` checks:

- the phase structure (Region order and pipeline parts);
- the effect partitions;
- the derived dependences;
- the target profile for this Program.

`Components/LoopModel/Program.py` runs it when `LoopModelIRVerify` is true. A
violation stops the build. Repair the producer. Do not turn off the check.

Set `OutputLoopIR: True` to write the dumps to a sibling `ir/` directory:

- the LoopIR text, with the geometry header (prefetch, register, and LDS
  buffer sizes for each operand);
- the GIR text with the emit plan (see `GIR.md`).

`LoopModel/render.py::render_geometry` makes the header. The dumps are for
people and tests. They are not a stable format.

## 11. Development workflow

### 11.1 Find the owning layer

Put a change in the highest layer that can state it.

| Change | Layer |
| --- | --- |
| A new tuning parameter, or its legality | `SolutionStructs/Solution.py`. Reject with a reason. |
| How a parameter becomes model input | `LoopModel/adapter.py` |
| Register counts, `VgprAlloc`, ring depth | `Components/LoopModel/Registers.py` and `quantities.py` |
| Loop order, axes | `Components/LoopModel/Order.py`, then the adapter |
| "How far ahead does X run" | `quantities.py` |
| Tile shape, coverage, agents | `geometry.py` and Theta |
| The shape of prologue, steady, drain | A `LoopShape` |
| A new structural transform | `loopir/functional.py`. First try to compose the existing ones. |
| CFG, blocks, phases of a gen | `GIR.md` |
| Fences, barriers, waits | StinkyTofu |

### 11.2 Change the schedule layer

1. Read the current code of the owning module. Do not work from memory.
2. Add or change the unit test in `Tests/unit/test_loopmodel.py` first.
3. If the change touches a quantity, add a row to the characterization table
   in `Tests/unit/characterization/LoopModel/`.
4. Make the change in one layer.
5. Run the unit suites (section 11.3).
6. Dump one kernel with `OutputLoopIR: True`. Read the LoopIR and the GIR.
7. Run the parity gate (section 11.4).

### 11.3 Unit tests

Run in the gfx1250 container, from the TensileLite project root:

```sh
python3 -m pytest -q \
  tensilelite/Tests/unit/test_loopmodel.py \
  tensilelite/Tests/unit/test_gir.py \
  tensilelite/Tests/unit/characterization/LoopModel \
  -n 8
```

The characterization tests pin the outputs of the pre-refactor code. If a
characterization value changes, you changed behavior. Find the cause before
you update the value.

### 11.4 Parity gate

The gate compares accepted solutions and ELF `.text` with a pinned baseline
tree.

1. Use the gfx12 YAML inputs in order: `loopmodel_f8`, `loopmodel_mxf8`, the
   other `loopmodel_*`, `ulm_gfx1250`, then `ulm_mxf8_tn` in shards.
2. Make sure each input runs with `ScheduleIterAlg` 0 and 4.
3. Build each input with the baseline tree and with your tree:
   `Tensile --build-only --gpu-targets gfx1250 <yaml> <out>
   --global-parameters LoopModelIRVerify=True`.
4. Compare the accepted-solution manifests and each kernel `.text`.
5. Require identity for each `(yaml, SIA)` pair.

SIA0 is required. The SIA4 scheduler can hide a bad schedule quantity.

## 12. Invariants

1. `LoopModel/loopir` imports no Theta, GIR, data type, or target code.
2. Dependences are derived. Nothing writes them by hand.
3. No address value is in `Program`, `Tile`, `Effect`, or `Dependence`.
4. Each schedule choice is LoopIR structure or a tile expression before
   lowering.
5. Hand-written and decoded Programs use the same lowering, scaffold,
   contract, and Emit.
6. The lowering does not select an order, a prefetch distance, a split, a
   fuse, a guard, or a dependence.
7. Each public quantity name has its unit.
8. Accepted solutions and ELF `.text` are identical to the baseline for each
   gate input and SIA.

## 13. Glossary

| Term | Meaning |
| --- | --- |
| Agent | A cooperating hardware unit (for example, a wave) named in `Program.agents` |
| Carrier | The group of tiles that one read instruction moves |
| Copy | A TensorLoad from global memory to LDS |
| Drain | The steps after the last steady trip that consume the data in flight |
| Lead | How far ahead a read runs, in prefetch-units |
| Peel | One trip unrolled out of a loop, bound by a `Let` |
| Producer | Any code that makes a LoopIR Program |
| Read | A DS_LOAD from LDS to registers |
| Refill | A read that writes a register buffer again |
| Ring | A set of buffers that a loop uses in rotation |
| Short arm | The path for a trip count too small to fill the pipeline |
| Steady | The loop body that runs while the pipeline is full |
| Trip | One iteration of the summation loop |
