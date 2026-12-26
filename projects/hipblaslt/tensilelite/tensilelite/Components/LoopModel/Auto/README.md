# LoopModel auto-selection (`LoopModelAutoSelect`)

`LoopModelAutoSelect` picks the LoopModel parameters a config leaves free. It chooses the loop order, the operand register rings and the TDM split. The chosen kernel must fit the VGPR budget, build correctly, and be the fastest by the search's performance model.

This README walks through what happens step by step, using a hand-tuned MXF8 kernel, the test fixture `loopmodel_mxf8_autoselect.yaml` (gfx1250, MI 16x16x128, DepthU 256, TN) as the running example. It ends with what the model does not know yet.

## Contents

- [Quick start](#quick-start)
- [What is searched](#what-is-searched)
- [`LoopModelAutoSelect: N`, step by step](#loopmodelautoselect-n-step-by-step)
- [Expand mode, step by step](#expand-mode-step-by-step)
- [The tiers at a glance](#the-tiers-at-a-glance)
- [Worked example: the tuned MXF8 kernel](#worked-example-the-tuned-mxf8-kernel)
- [Constants and calibration](#constants-and-calibration)
- [Known limitations](#known-limitations)
- [Glossary](#glossary)
- [Module map](#module-map)
- [Tests](#tests)

[notes/score.md](notes/score.md) gives the tier-0 performance model term by term: the exposed ds_load latency, the tensor-load window and bound, and what a TDM split costs, with the measurements each was fitted to.

On the 13 curated gfx1250 perf yamls LoopModel supports, `LoopModelAutoSelect: 16` picks a first kernel at 1.007 × the hand-tuned original and 0.980 × the best of the 16 it benchmarks, and every timed kernel validates.

## Quick start

There are two ways to run auto-selection. Neither needs a GPU until you benchmark.

**Benchmark the N best** by setting `LoopModelAutoSelect: [N]` (N ≥ 1) on a fork and leaving the parameters you want searched at `-1`. Before solutions are built, `BenchmarkProblems._auto_select_forks` replaces each such fork with the search's N best candidates that build and emit (`expand.expandFork`). Each candidate is stated, with `LoopModelAutoSelect: 0`, so the run builds and times all N and the GPU picks among them. N = 1 benchmarks the tier-0 winner alone.

```yaml
ForkParameters:
  - UseLoopModel: [1]
  - LoopModelAutoSelect: [8]
  - WmmaInnerOrder: [-1]
  - PrefetchLocalReadA: [-1]
  # ... any searched parameter left at -1 or not mentioned is free
```

The candidates are ranked by tier 0 alone. Each is then built and emitted, CPU only, in ranking order (`search.search`'s `accept`), and the search stops once N pass. The emit is the correctness gate: the writer lowers the candidate to GIR, whose dataflow checks refuse a ring that reads the wrong tile. One that Solution refuses or the writer cannot emit (a GIR refusal, or StinkyTofu's allocation going past 1024 VGPRs) is counted as `build` or `emit` and replaced by the next in the ranking.

`LoopModelAutoSelect` is resolved only by this expansion. A Solution built from a state that still carries it, as the Ductile backend builds them, is refused.

**Expand mode** writes a config that benchmarks the search's top candidates on the GPU:

```bash
python -m tensilelite.Utilities.loopmodel_autoselect CONFIG.yaml --out OUT.yaml \
    [--top-k 8] [--problem 0] [--size-group 0] [--arch gfx1250] \
    [--include '{"WmmaInnerOrder": 2, ...}']
```

The CLI prints tier 0's ranking; it builds and emits nothing, so a listed candidate may still fail to emit. It replaces the free parameters in OUT.yaml with one `Groups:` fork of the top-k, so a normal Tensile run of OUT.yaml measures exactly those candidates. `--include` adds a group of your own, such as a hand-tuned reference. A free parameter the group leaves out is filled with the value Solution derives for it (`resolveInclude`), so a group that leaves out `WmmaFactorK` matches a ranked candidate that states the derived `WmmaFactorK: 1` and is listed once.

## What is searched

`space.SEARCHED_PARAMS` lists the searched parameters:

| Group | Parameters | Values tried |
|---|---|---|
| Loop order | `WmmaInnerOrder`, `WmmaOuterOrder`, `WmmaFactorM/N/K` | inner 1..6, outer 0..3, factors that divide the wave tile (M, N) or `LoopIters` (K), up to 16 |
| Registers, per operand | `PrefetchLocalReadA/B`, `VgprGroupA/B`, `VgprAllocA/B` | VG divides the prefetch unit, up to 8 (`ValidParameters`); PLR 0 up to `capBase` × VG, and no further than the code generator reads ahead (`perf.stagedLead`, below); `ClusterLocalReadA/B` is not searched: a free one is set to 0, since a resident ring is the rotating ring with one buffer per unit of the trip, both spellings lower to the same instructions, and the VA range below reaches it; VA from PLR + 1 up to max(ring positions, PLR + 1) × VG, and that whole ring (resident tiles / unit × VG) when it is longer. A free ring stops at the tiles the VGPR budget holds (budget / fragment VGPRs), since no pair can fit past that, and its PLR one below its length |
| TDM split | `TDMSplitA/B` | 0, or the split of the operand's strided axis: 1 (macro tile) when K is contiguous, 2 (DepthU) when M/N is (`search.splitDomain`). A split of the contiguous axis packs each region apart and moves the operand's bytes again, so it is not searched; state it to try it |

A parameter is **free** when the config sets it to `-1` or does not mention it (`space.freeParams`). A stated value is kept and searched around. To pin a parameter, state it. The `TDMSplit` shorthand states both splits, so under it `TDMSplitA/B` are not free.

**How far a read can run ahead.** A `ds_load` can only read a K chunk whose tensor load an earlier trip issued. `PrefetchGlobalRead` issues that load so many chunks ahead of its use, so the reads reach one chunk less: `(PrefetchGlobalRead − 1)` × the units a trip loads (VG sub-units included). An operand that keeps units across the trip can also read the chunk its own trip loads when its LDS ring has more buffers than `PrefetchGlobalRead`, because that load lands in a buffer no read of the trip still uses. A ring also reads no further ahead than its buffers. The LoopModel decoder lowers a longer `PrefetchLocalRead` to this without refusing it (`quantities.requested_read_ahead`), so PLR 4 where 3 is staged names the same loop as PLR 3, and its ring has to be one buffer longer to be offered at all. `perf.stagedLead` is that bound from the nest alone. A free PLR stops there, and tier 0 prices a stated one as lowered. With PLR named at the nest's cap, the decoder's read-ahead is `min(cap, stagedLead, ring)` at all 122,914 (order, operand, VG, CLR) points of 40 configs drawn from the gfx1250 logic yamls, and on gfx1250 F8 TN 7×6 the PLR 3 and PLR 4 kernels of one ring are the same instructions.

Without `LoopModelAutoSelect` a `-1` derives instead: `WmmaInnerOrder: -1` is KMN when `HalfPLR` halves A and KNM otherwise (`Order.calculate`), and `TDMSplitA/B: -1` is 0.

## `LoopModelAutoSelect: N`, step by step

`BenchmarkProblems._auto_select_forks` searches every fork that asks for `LoopModelAutoSelect` ≥ 1 (`_auto_select_plan`, then `_auto_select_waves`; tier 0 runs once for forks that share a ranking, below), before the fork's Solutions are built.

### Step 1: Check the request

`expandFork` keeps a pristine copy of the fork with `LoopModelAutoSelect` cleared. The fork is dropped with a warning when it does not set `UseLoopModel`. If no searched parameter is free, the fork is kept as stated and nothing is searched.

### Step 2: Derive a starting state

The search needs a derived Solution: the resolved tile, `LocalReadVectorWidth`, `MIInputPerThread`, `LoopIters` and the rest. `expandFork` therefore builds a Solution with every free parameter at its usual default. This copy is only the search's starting point and never becomes the kernel.

A free TDM split changes what Solution derives: the LDS layout, a factor it pins, and two SGPRs. So each split pair `(TDMSplitA, TDMSplitB)` gets its own starting derivation and its own search, and the rankings are merged (`search.rankSplits`). A pair Solution refuses is skipped and counted as `split`.

### Step 3: Tier 0, score every order and register pair

This is `search._tier0`, using `perf.NestWalk`, `perf.sideCost` and `perf.orderCore`. No θ is built yet.

1. **Enumerate loop orders** (`space.orderChoices`). Two parameter sets that produce the same `LoopOrder` word and factors are one order. Nests that differ only by a factor of 1 are also merged (`search._walks`), and a spelling without an extent-1 axis represents the nest when one exists. The search currently does not pick K as the innermost axis: the innermost axis with extent > 1 has to be M or N, and other nests are counted as `order`.
2. **Walk the nest.** For one trip of the steady loop, `NestWalk` lists every WMMA in order. For each operand unit it records the first and last WMMA that uses it. A unit is the tiles one prefetch loads, or a VgprGroup sub-unit of them.
3. **Check each ring for correctness** (`NestWalk.distances`). A CLR=0 ring of `VgprAlloc` buffers hands out slots in first-use order. A unit's load wants to issue `PLR` units early (as the code generator lowers it, `perf.stagedLead`), but cannot issue before the last WMMA reading the unit that held its slot. That is the use-to-load (write-after-read) dependency. If the slot is not free by the unit's own first use, the ring would read the wrong tile. The choice is refused, as GIR would refuse it with WRONG SOURCE. Otherwise the walk gives each unit's load-to-use distance in WMMAs. A resident (CLR=1) operand is the same ring with one slot per unit of the trip (its VA): the next trip reloads each unit into the same registers, so its load waits for that unit's last read this trip. Ignoring that let a resident operand under outer order 1 or 2, whose reloads land on registers WMMAs are still reading (21–49 `s_wait_alu` a trip), tie with kernels 3–12% faster.
4. **Count VGPRs.** Each operand's ring needs `unit / VG × VA × fragment registers` VGPRs. An MX kernel's scale rings are asked of θ (`_ScaleRings`, through `evaluate.exact`), once per distinct (order, side, VG, VA, CLR), because θ packs scale carriers and sizes a scale ring by the tiles its operand's ring covers; without the target the estimate is one VGPR per tile per buffer. Registers are counted without alignment, because StinkyTofu's register allocator packs them. The budget is `1024 − fixed − accumulator`. `fixed` is the writer's own count (`resources.writerFixedVgpr`): the build runs the writer's setup (`_initKernel`, no code, about 10 ms) on each split pair's starting Solution and takes the VGPRs it lays out between the accumulator and the A ring, and without StinkyTofu VGPR allocation also those above the rings and the tail loop's slabs. Neither moves with the searched loop order or registers (a unit test samples 24 candidates of the tuned config), so one Solution serves the pair. Each pair then adds the bank pad before B and the MX scale region's alignment, which follow its rings. A state with no Solution behind it (unit tests, the Expand CLI) uses the model of those blocks (`resources.fixedVgpr`). On the 21 auto32 perf yamls this tree derives, the writer's count equals the model's on maf, and is 2 to 6 above it on mab and 0 to 1 above it on medium (the model misses a split B's second local-read address, the even rounding below A without StinkyTofu allocation, and two registers after the GL2 prefetch addresses); no ranking or kept candidate changes.

   The steady body's **copies** are the trips before every ring is back on its first slot, as θ unrolls it (`quantities.ring_trip_copies`). A CLR 0 ring of VA buffers walks one position per unit it loads in a trip, VG sub-units included, so it turns `VA / gcd(VA, units)` times; a CLR 1 ring turns once. An MX scale ring's turns come from θ with its VGPRs. The pair's copies are the least common multiple of all of them. On the tuned config's 400 best tier-0 candidates, and on two F8 configs, this equals θ's count on every candidate.
5. **Price each operand** (`sideCost`, `NestWalk.exposure`): the exposed ds latency is the time the WMMAs wait on the operand's loads on an in-order clock. A unit waits `max(0, latency − distance × position cycles)`, less the waits that already passed while its load was in flight, so a burst of late refills pays about one latency rather than one each. A position lasts the WMMA's cycles, or longer when the trip bound stretches the trip past its WMMAs (`max(C_wmma, C_lds, bound) / WMMAs`, as for the tensor-load windows): on medium MXF8 the bound makes it about 25 cycles, not 8. [notes/score.md](notes/score.md#exposed-ds_load-latency) works it through on the tuned kernel.
6. **Keep the useful choices per operand** (`_sideOptions`). Only choices that no other choice with the same copies beats on registers, exposure and units together are kept.
7. **Pair A with B under the budget and score each pair:**

   ```text
   overlap = max(C_wmma, C_lds) + exposed_A + exposed_B + tdm + tdmExposed
             + handshakes × clusterHandshakeCycles + tripOverhead
   bound   = max(landing + tdmTripSync + tdmBarrierCycles × (loads − 1),
                 memory + tdmTripSync / regions)
   score   = max(overlap, bound)
   ```

   - `C_wmma` is WMMAs per trip × the WMMA's matrix-queue cycles.
   - `C_lds` is ds_loads per trip × the LDS return rate.
   - `loads` is tensor loads per wave per trip (`perf.tensorLoads`: one per storage region of each descriptor set; 2 unsplit and 3 or 4 split on the tuned kernel's `TDMFuse` 1, 1 and 2 on F8 `TDMFuse` 0, where A and B share a set). An MX scale set of its own counts: under MXF8 `TDMFuse` 0 the scales ride the TDM on a second descriptor, so that is 2 loads, not 1.
   - `handshakes` (`perf.clusterHandshakes`) are the cluster handshakes per trip StinkyTofu's `InsertClusterBarrierPass` inserts in a kernel with cluster barriers (multicast clusters). Rule 3 gives each tensor load one, and tier 0 charges that by default even where StinkyTofu uses its reduced cadence (`creditReducedHandshakes` False). The fewer handshakes are no saving: on F8 TN 7x6 the 8-copy kernels the credit ranked first run at 0.72–0.78 of the same kernels given a handshake every trip, and on the 10 clustered sets whose picks it changes, not crediting it moves the first pick from 0.921 to 0.984 of the best. With the credit on, a body under the reduced cadence gets one per 2000 cycles instead, charged as the rate `max(C_wmma, C_lds) / 2000` but at least one a body. The cadence follows `ReduceClusterBarrierPerLoop` when the module option sets it, else StinkyTofu's heuristic: the body's WMMA cycles (copies × `C_wmma`) over 2500, with at least 5 of them per ds_load. So a longer body can cross into the cheaper cadence: on maf MXF8 the 3-copy bodies get 0.67 handshakes a trip and the 2-copy ones 2. On the 14 perf yamls this predicts the emitted count exactly for 404 of 422 kernels; the rest are loads that share one workgroup signal and so one handshake, which the nest cannot place.
   - `tdm` is `loads` × `tdmIssueCycles` plus `tdmBarrierCycles` (90) for each load beyond the first: every load a wave issues brings two workgroup barriers, its write-after-read and read-after-write fences, and under a multicast cluster about one cluster barrier. It is the same for every order of one split pair, so it only ranks the split pairs against each other.
   - `bound` (`perf.tdmTripBound`) is the shortest trip the tensor loads allow: their `landing`, the barrier chain every trip waits through (`tdmTripSync`, 140), and the extra loads' barriers again, since a barrier stalls the TDM side as much as the WMMA side. Split and unsplit candidates are ranked on this one score.
   - `memory` (`perf.memoryTripCycles`) is the time a trip's A and B tiles (MX scales included) take to reach the running workgroups (one per CU, at most the grid) at the chip's rates, the slower of two. The cache under the workgroups delivers `l2BytesPerCycle` (13200), and every tile a workgroup asks for pays it, divided by the multicast merge of the cluster's requests for one tile (at most 5 to a return). DRAM streams `dramBytesPerCycle` (8900), and only the tiles that differ pay it: workgroups of one grid row load the same A tile, those of one column the same B tile, and the cache fetches each once. So a square grid is bound by the cache and a grid one tile wide, the 16-row mab perf yamls, by DRAM. The search prices a full square grid: one workgroup per CU, 16 × 16 macro tiles, no batch. It does not read the benchmark's problem sizes (see [Known limitations](#known-limitations)). While the stream runs a drained set leaves it idle for the barrier chain (`tdmTripSync`); a set split into `regions` keeps another region streaming, so a split kernel waits `1 / regions` of it (`perf.memoryTripBound`). Measured: one kernel's trip follows the workgroups running and levels off where they load 10800–12900 bytes a cycle together, and no measured kernel's trip is under the bound. Until 2026-12-06 every workgroup's tiles paid DRAM's rate, which fits the mab yamls (0.98–1.02) and is 1.4 times too long on a square grid.
   - `tdmExposed` (`perf.tdmExposed`) is the tensor-load latency the trip leaves showing: all of `tdmLatency` for a one-copy steady body, which drains `tensorcnt` every trip, and `tdmLatency` less one trip otherwise, where the trip is at least `bound`. It is never less than what the operands' legal windows leave: from the return of the last read of the LDS buffer a load overwrites (StinkyTofu's ds drain plus the barrier) to the first read of what it fills, as the walk and PLR place them, timed with the hardware `landing` and priced at the trip's cycles per WMMA, `max(C_wmma, C_lds, bound) / WMMAs`: a trip the tensor loads bound stretches its windows too, so the window adds nothing to the bound. A split side has one window per storage region (`NestWalk.tdmWindows`): each region's load waits only for its own region's reads and must land only by its own region's first read, and the k-th of n to issue waits k/n of the landing. Of the measured variants only F8 16×16×64 8×10 has a window shorter than its landing, and ATT confirms it stalls about 400 cycles a trip. See [notes/score.md](notes/score.md#the-legal-tensor-load-window).
   - `tripOverhead` covers the branch and barrier.
   - `landing` (`perf.tdmLandingLatency`) is the time the TDM takes to move one trip's tensor loads: `max(tdmRowCycles × rows, bytes / tdmBytesPerCycle)`, plus the bytes a split that cuts the contiguous axis moves again. An operand's rows are its strided extent (the macro tile when its contiguous axis is K, DepthU otherwise). A split that cuts the contiguous axis (`split_packs_lds`: a DepthU split of a K-contiguous operand, a macro-tile split of an M/N-contiguous one) loads its half-rows region by region, and that costs about another pass over the operand's bytes at `tdmSplitBytesPerCycle` (200), whether or not the half-row cuts a 256-byte line. See [notes/score.md](notes/score.md#splits-that-cut-the-contiguous-axis).

   [notes/score.md](notes/score.md) gives each term's formula and the tuned kernel's 1467 overlap under its 1497 bound.
8. **Rank.** Each order keeps its 16 best pairs (`PER_ORDER`). All are sorted by `Tier0.rank`: score, then overlap, then fewer units loaded per trip, then fewer steady-body copies, then canonical order. VGPRs are not ranked: within the budget more of them buy no speed (past 512 a SIMD holds one wave either way), and on the measured kernels they predict nothing among ties. No order of these terms beats another by more than 0.007 of first-pick speed on the measured sets. What copies cost or save is in the score (the one-copy `tdmExposed`, and the handshake cadence when `creditReducedHandshakes` is on); past that they only lengthen the body, so they come last. The per-operand filter (step 6) compares only choices with equal copies, so a choice whose extra copies cross the reduced cadence is kept. A joint choice with more than 8 copies (`MAX_COPIES`) is dropped before the order keeps its 16: emit time grows with the steady body (a 15-copy body took about 4 minutes against at most 13 s for 2 to 6 copies), and on the perf yamls no kernel with more than 7 copies benchmarked best. A joint choice takes the lcm of its sides' copies, and θ's scale ring only adds turns, so a side choice over 8 copies is skipped before it is scored (`search._validChoices`). That changes no ranking on the 53 perf and cover configs, and it is most of tier 0's time where a free ring can be long: one wave, DepthU 512 on BF16 64x64, with 2.8 million side choices scored before, 192 s against 30 s.

### Step 4: Build and emit

The search hands each candidate, in ranking order, to `expandFork`'s `accept`. It applies the candidate as **stated** values, exactly as a config naming them would. That matters because stated values turn off the no-load loop (`SuppressNoLoadLoop`). It then builds the Solution and emits the kernel, CPU only (`expand.emittedLoop`), in a forked process (`expand.emitsApart`): a candidate that aborts StinkyTofu, as one `GirFencePlacementPass` UNREACHABLE on bbs TN mab does, is refused as `emit` instead of ending the build. The emit runs the writer's θ and its GIR lowering, and GIR's dataflow checks are the correctness verdict:

- WRONG SOURCE: a WMMA reads a register holding a different tile.
- OVERWRITE-BEFORE-USE: a refill takes a slot back before its value is read.
- RING-DOES-NOT-ROTATE: an unrolled copy does not advance a ring.

A candidate Solution refuses is counted as `build`; one the writer refuses or raises on, a GIR refusal or StinkyTofu's allocation past 1024 VGPRs among them, as `emit`. One the writer refuses for needing more SGPRs than the target has is counted as `sgpr` (`search.SGPR_STAGE`), and no later candidate of its split pair is judged: no searched parameter but the split moves a kernel's SGPRs (the 96 LoopModel kernels of the four mab perf yamls each declare their yaml's original SGPR count, split or not), so without the stop such a fork emits up to the cap of 4 N candidates (below) to keep none. Tier 0's ring check does not catch every ring GIR refuses: on the tuned MXF8 config, GIR refused 14 of 68 candidates within 25% of the best score, as WRONG SOURCE, each with a `VgprGroup` > 1 side. A GIR refusal stops the emit early, about 0.4 s against about 5 s for a kernel that emits.

**Tier 0's order stands**: the first N candidates that build and emit are the fork's, in tier 0's order, and N kernels are emitted. A free TDM split gives up to four split pairs, each with a tier 0 ranking of its own; the rankings are merged first and the candidates are built and emitted in that one order (`search.rankSplits`, `perPair=False`). Searching each pair until N of its own emit and merging afterwards keeps the same N and emits up to four times as many: on medium MXF8 at N = 16 that was 64 emits, 244 s of a 276 s search. The build ranks every search first, in parallel (`expand.planFork`, which also takes Solution's verdicts), and then emits the candidates of all of them in waves, one parallel map each (`BenchmarkProblems._auto_select_waves`). A wave holds every candidate the one-at-a-time acceptance (`search.acceptInOrder`) would judge if each not yet judged were accepted. It judges each of those too, so the kept candidates and the refusals are the same as one at a time, and only an emit refusal takes another wave. On the 13 perf yamls at N = 16 the searches took 452 s together, built one after another on a busy machine, against 1057 s with one emit at a time, measured side by side.

The search accepts at most 2 candidates from each order choice (`PER_ORDER_CHOICE`; an order choice is the inner and outer order with the WMMA factors). A refused candidate does not count toward its order choice's 2, so the next candidate of that order choice is tried: on BF16 at DepthU 128, Solution refuses every `PrefetchLocalRead` 2 candidate with `ClusterLocalRead` 0, and counting those left one fork with 12 of its 32. The search stops at N accepted, at 4 N candidates emitted (`EMITS_PER_KEPT`; the N kept count, Solution's refusals do not, since they emit nothing), or when the ranking runs out. Without the cap a fork whose candidates mostly fail to emit could emit its whole ranking: 128 candidates on mab MXF8, 4852 on bbs mab with M 64. A fork the cap stops short of N says so in its warning and summary line. `search.search` takes `perOrder`, `tier0PerOrder`, `maxCopies` and `band` (keep every candidate within that fraction of the best score instead of stopping at `topK`) to widen this; the defaults are the constants. Measured, the per-order cap almost never binds inside the tied band.

### Step 5: The fork becomes its candidates

Each accepted candidate replaces the fork as a fork of its own, its values stated and `LoopModelAutoSelect` 0. Its Solution then derives normally and carries no trace of the search: a config naming the same values builds the same kernel.

When fewer than N pass, the run warns and benchmarks those that did. When none pass, the fork is dropped with the most common refusal and an example of it (`AutoResult.reason`), unless Solution refused every split pair's starting derivation: then the fork is kept with the search cleared, so Solution rejects it with its own reason.

### Forks that share a ranking

A tuning config also forks over parameters tier 0 cannot tell apart. Forks of one benchmark step that tier 0 would rank alike share one ranking (`expand.searches`): the first fork is ranked, and every fork, the first included, judges that ranking with its own build and emit.

**What tier 0 reads of a fork** is a short list of keys of the derived state (`expand.TIER0_INPUTS`, 131 keys): the tile and WMMA shape, `DepthU`, the vector widths, the LDS sizes, the prefetch, TDM and register settings, `PrefetchGL2`, `StinkyTofuRegisterAllocation`, the writer's count of the VGPRs outside the rings (`_LoopModelWriterFixedVgpr`, which `expand.probeState` adds) and the like; besides those only the problem type and the ISA's caps, which a step's forks share. Tier 0 is a function of what it reads, so two forks rank alike when their derived states agree on those keys. Before ranking, the build derives each fork's starting state for every split pair, one Solution each (`_auto_select_inputs`, `expand.tier0Inputs`), and groups the forks whose N, free parameters and inputs are equal. No parameter needs to be listed as shareable: every one whose effect stays out of those keys shares, and one that reaches them through derivation (a free `VectorWidth` from `StoreVectorWidth`, `_UseSgprForGRO` from `UseSgprForGRO`) does not. A unit test records the keys tier 0 reads, on the unit-test config and three perf yamls (BF16 mab, MXF8 medium with segment interleave, F8 maf), and holds `TIER0_INPUTS` to them; a model change that reads a new key has to add it.

**Each fork judges the ranking itself.** A kernel's registers are counted over the whole kernel, prologue and epilogue included, and a kernel that does not emit ends the benchmark's build. The tuned 8×10 kernel sits at its VGPR budget, and `StorePriorityOpt: True` alone takes it over, though tier 0 ranks it the same. So a sharing fork takes the ranking (`expand.ForkPlan.share`), takes Solution's verdicts on it with its own parameters, and runs the same acceptance (step 4) with its own build and emit, in the same waves as the searched forks. It keeps exactly what a search of its own would; what sharing saves is the tier 0 ranking of every fork after the first. The build prints how many rankings served how many forks.

The global parameter `LoopModelAutoSelectShare: False` ranks every fork on its own.

## Expand mode, step by step

`Utilities/loopmodel_autoselect.py`:

1. **Read the config.** Its forks are enumerated with the same `BenchmarkProcess` code a Tensile run uses (`--problem`, `--size-group`).
2. **Search each fork.** Steps 2 and 3 above run for every fork that leaves a parameter free, keeping the top `--top-k` (default 8). Nothing is built or emitted here.
3. **Write OUT.yaml.** The free single-key forks and `LoopModelAutoSelect` are removed, and one `Groups:` fork lists the ranked candidates, with `--include` groups first unless the search already ranks the same kernel.
4. **Benchmark** OUT.yaml with Tensile as usual. This is the only GPU step.

## The tiers at a glance

| Stage | Where | Runs on | Decides | Cost on the MXF8 example |
|---|---|---|---|---|
| Tier 0 | `search._tier0`, `perf.NestWalk` / `sideCost` / `orderCore` | every order × register pair (662) | ranking, ring correctness, VGPR budget | under 1 s, plus θ's MX scale rings (see [Known limitations](#known-limitations)) |
| Build and emit | `expandFork`'s `accept`, `expand.emittedLoop` | best first, until N pass | Solution validity, correctness (GIR), StinkyTofu's VGPRs | ~5 s per kernel that emits, ~0.4 s per GIR refusal |
`LoopModelAutoSelect: N` therefore costs tier 0 plus about 5 s for each of the N kernels it emits, and less for each candidate refused on the way. The emits of all the build's searches run in parallel, so with enough processes they cost about the slowest one per wave. Expand mode emits nothing: it costs tier 0 alone.

## Worked example: the tuned MXF8 kernel

The tuned kernel is defined as follows:

| Parameter | Value |
|---|---|
| MI | `[16,16,128,1,1,8,10,2,2]` |
| MT | 256×320 |
| DepthU | 256 |
| Loop order | WIO 2 / WOO 3 / WFM 2 / WFN 2, i.e. `KKNMNM`, axes `[Ki2, No2, Mo2, Ni5, Mi4]`, 160 WMMAs per trip |
| A ring | PLR 2, CLR 0, VG 1, VA 3 |
| B ring | PLR 1, CLR 0, VG 1, VA 2 |
| TDM | TDMSplit 0, TDMFuse 1 |
| `StinkyTofuRegisterAllocation` | 3 |

**Nest walk.** A's four units are used at WMMAs (0–59), (20–79), (80–139) and (100–159). Each A unit comes back for the second N-outer step. B's units are used once each: (0–39), (40–79), (80–119), (120–159).

**Ring check.** A's ring of 3 with PLR 2 gives distances [80, 40, 80, 40]. B's ring of 2 with PLR 1 gives 40 for each unit. A ring of 1 buffer for A is refused, because a slot is refilled before its tile's second use. So is VG 4 with PLR 4 and VA 5. GIR refuses exactly the same rings.

**Budget.** The rings take A 192, B 160 and MX scales 12 + 5 (θ's), laid out in 20, plus the accumulator 640, the 6 address VGPRs below A and the 2-VGPR pad before B: 1020, the top of the B ring in the writer's layout. The emitted kernel uses `.amdhsa_next_free_vgpr` 1023. One more A buffer (VA 4) is over budget. WFN 1 needs 1184 VGPRs (1193 in the real kernel) and is refused.

**Score.** At 8 cycles per WMMA, `C_wmma` is 160 × 8 = 1280; `C_lds` is smaller. Every distance × 8 is at least the 300-cycle effective latency, so nothing is exposed, and the two tensor loads cost 2 × 40. The body has 3 copies, so one 1280-cycle trip covers the 800-cycle tensor-load latency, and the second load per wave brings its barriers (90): the overlap is 1280 + 0 + 0 + 80 + 90 + 0 + 17 = **1467**. The trip bound is higher, the 1267-cycle landing plus the barrier chain (140) and the second load's barriers (90): **1497**, the score. Every candidate of the unsplit pair shares that bound, so they rank on the overlap, where the tuned kernel is alone at the floor with the register parameters free; the one-copy choices that also expose nothing (A CLR 1) pay the full 800. The table's tier-0 column below predates the bound: it is the overlap less the 90.

**Against the GPU.** 27 variants were measured on one gfx1250 card (4096×5120×65536, GFLOPS ×1e6):

| Kernel | Tier 0 | Measured |
|---|---|---|
| KKMNMN WFN5, PLRA1/VAA2, PLRB5/VAB6 | 1377 | **9.355** |
| KKNMNM VGA2, PLRA4/VAA5 | 1809 | 9.172 |
| KKNMNM WFM4, PLRA4/VAA5 | 1377 | 8.897 |
| tuned | 1377 | 9.330 |
| WOO0 (KNM) | 1849 | 8.886 |
| VGA4 KKMNMN | 1377 | 7.414 |
| WOO0 WFN1, VGB5 | 1849 | 5.941 |

Tier 0 ranks the 27 at Spearman +0.44 against GFLOPS: it scores VGA4 at the floor, yet the kernel is 20% slower.

## Constants and calibration

`hw.Gfx1250Costs` holds every cost. `hw.calibration` records the data each fitted value came from.

| Constant | Value | Source |
|---|---|---|
| `wmmaCycles` | 8 for 16×16×128 | copied from StinkyTofu `Gfx1250Formats.def` |
| `dsLatency` | 56 for `ds_load_b128` | copied from StinkyTofu `Gfx1250Instructions.def` |
| `dsCyclesPerLoad` | 6 | copied from StinkyTofu, the DAG scheduler's `DsReadCyclesPerLoad` |
| `dsQueueDepth` | 16 | copied from StinkyTofu `HWModel` `lds.readQueueDepth` |
| `dsThroughput` / `dsMaxDrain` | 2 / 255 for `ds_load_b128`, 4 / 131 for b64, 4 / 120 otherwise | copied from StinkyTofu `Gfx1250Instructions.def` |
| `barrierSignalToWait` | 11 | copied from StinkyTofu `HWModel` `barrier.signalToWaitLatency` |
| `tdmRowCycles` | 2.2 | **measured** with ATT: tensor-load issue to landing per row, 13 kernels from 128×128 to 256×320 |
| `tdmBytesPerCycle` | 120 | **measured** with ATT: TDM transfer rate (`landing`), from F8 TN split twins |
| `tripOverhead` | 17 | copied from StinkyTofu: barrier signal-to-wait 11 + jump 6 |
| `dramBytesPerCycle`, `cuCount` | 8900, 256 | **measured**: a streaming read peaks at 19.7–20.2 TB/s on one card, at sclk 2232 MHz, over 256 CUs |
| `l2BytesPerCycle` | 13200 | **measured**: the bytes a square grid's workgroups load per cycle together level off at 10800–12900 as workgroups are added, and the fastest unclustered memory-bound kernels reach 12900–13500 |
| `multicastMergeMax` | 5 | the hardware's limit on the requests one multicast return serves |
| `clusterHandshakeCycles` | 35 | **measured** with ATT: medium MXF8 waits 71 cycles a K iteration on 2 cluster waits; 20 to 50 rank the perf yamls the same |
| `reducedHandshakeWmmaCycles`, `reducedHandshakeWmmaPerDsLoad`, `reducedHandshakeIntervalCycles` | 2500, 5, 2000 | copied from StinkyTofu `SchedulingKnobHeuristics.cpp` and `kReducedClusterBarrierIntervalCycles`; used only with `creditReducedHandshakes` |
| `creditReducedHandshakes` | False | measured: the reduced cadence is no saving |
| `dsEffectiveLatency` | 300 | **fitted** to 17 measured kernels |
| `tdmIssueCycles` | 40 | **measured**: median slowdown per extra tensor load over 13 split variants |
| `tdmBarrierCycles` | 90 | **fitted** to 77 validated split/unsplit twins: what each tensor load per wave beyond the first adds through its barriers |
| `tdmTripSync` | 140 | **fitted** to the same twins: the barrier chain a TDM-bound trip waits on top of its landing |
| `tdmSplitBytesPerCycle` | 200 | **fitted** to the same twins: the rate at which a split that cuts the contiguous axis moves its operand again |
| `tdmLatency` | 800 | **fitted** to 40 measured kernels with a timeline of the lowered GIR body (since removed); a latency from GIR's load position, not the hardware's. Tier 0's one-copy term uses it too: 600 and up rank 6 data-type / tile variants within 0.02 of the best |
| `fixedSgpr` | 86 | fitted to emitted kernels' register counts |

`perf.drainLatency` reimplements StinkyTofu's `computeDynamicDrainLatency`, per-width throughput, cap and wave clamp included. It is used as a floor under `dsEffectiveLatency`, and alone for the read return that opens a tensor load's legal window.

The fitted latencies come from one MI family and may not carry over to other data types or tile sizes.

## Known limitations

**Tier 0's 300-cycle latency is not ds latency.** With StinkyTofu's own LDS numbers instead, tier 0 exposes nothing on any of the 27 measured kernels: about 158 loads × 6 cycles is less than 1280 WMMA cycles, and even the shortest distance, 20 WMMAs, covers 56 cycles. Every kernel then scores the 1377 floor. The tie-break would pick PLRA1/VAA2 (measured 8.67) over the tuned kernel (9.33).

**The missing dependency is the tensor load (TDM).** A `ds_load` can only read a K-slice after its `tensor_load_to_lds` has landed in LDS and the barrier has passed. The next tensor load cannot overwrite that LDS buffer until the `ds_load`s reading it complete. Tier 0 charges each tensor load's issue but does not see the wait depth that decides the cost (below); it approximates it from the steady-body copies and the legal window the parameters leave (`tdmExposed`).

Timing the emitted loops without their waits showed it: dropping `s_wait_dscnt` barely changed how they ranked, dropping `s_wait_tensorcnt` lost most of it. The fast kernels keep two tensor loads in flight (`s_wait_tensorcnt 2`). The slowest drain them every other copy (`s_wait_tensorcnt 1`, then `0`).

**The wait depth is set after scheduling.** On 40 measured kernels (27 unsplit, 13 split), the emitted slack, the WMMAs from a tensor load to the `s_wait_tensorcnt` that retires it, ranks GFLOPS at +0.57. It is about 190 on the tuned kernel, 126 when the wait comes just before the trip's loads (`tensorcnt 0`), and 34 to 80 on the slowest kernels. GIR's slack does not predict it (Spearman −0.21), even with every load hoisted to its buffer's last read. StinkyTofu moves the loads (GIR places the tuned kernel's at WMMA 137, the emitted loop at 76 and 96), and `StinkyWaitCntInsertionPass` counts the waits on the scheduled loop, conservatively: a one-copy steady body waits for `tensorcnt 0` every trip, where 2 would do.

So `tdmLatency` was fitted to GIR's positions, with a timeline of the lowered GIR body that has since been removed. From 600 to 1000 cycles only the two slowest kernels wait (WOO0 WFN1, whose tensor load GIR places 31 WMMAs before its first read), and Spearman rises from −0.07 to +0.05. From 1100 cycles most kernels wait, and it falls to −0.30 at 2000. Tier 0 moves from +0.54 to +0.52 overall, and it now orders 75% of the 22 same-configuration split pairs correctly (all tied before).

**StinkyTofu has no TDM latency.** `EstimateAsmCyclesPass` charges `tensor_load_to_lds` and `s_wait_tensorcnt` only their issue cycles; the code has a TODO. A tensor-load latency should come from a `tensor_load_to_lds` microbenchmark rather than a fit.

**StinkyTofu's own estimate does not rank.** The gfx1250 pipeline runs `EstimateAsmCyclesPass`, which writes each instruction's estimate into the emitted `.s` as `<This is N-cycle>`. Summed over the steady loop, it ranks the perf yamls' measured kernels at a median Spearman of −0.10 to +0.29. The pass replays each block from an empty state, so a wait never sees a load issued in an earlier block, and the steady loop is one block per copy.

**Tier 0 undercounts θ's registers on degenerate units.** A WMMA factor equal to an axis's full extent leaves the inner part with extent 1. For example, B in `KKMNMN` with factors M1, N10, K1 walks `Ki`2, `No`10, `Mi`8, `Ni`1. The factor axis `No` becomes a region and is stripped from the prefetch unit, which leaves the unit as `Ni`1, one tile. θ calls this a degenerate unit (`register_unit_modes` in `LoopModel/geometry.py`). θ widens it back to `original_prefetch` (`No`10 × `Ni`1, ten tiles per slot) when all of these hold:

1. The operand has factor axes, and its unit has extent 1.
2. The un-widened ring has more positions per K chunk than VA. Positions are the unit-sized pieces one chunk walks, here `Ki`2 × `No`10 = 20.
3. The positions divide by VA, so every trip starts on the same ring phase.

θ's reason, from its comments, is that a region moves the load address but not the register index. Two region values could therefore share a register on every trip. At VA 5 the widening takes B from 160 to 800 VGPRs (5 × 10 × 16). At VA 3 nothing changes, because 20 does not divide by 3. Tier 0 keeps the one-tile unit, so this is the source of the largest mismatches between tier 0's count and θ's: 43 of about 25,600 register choices for the MXF8 config.

The widening has not been shown to be needed. With it turned off, the same kernel at VA 5 and 160 VGPRs passes GIR's register-dataflow, ring-rotation and region-coverage checks. The ring keeps the `No` values apart in time. Only a GPU result check of that kernel would settle it. Until then the rule makes θ, and through it the writer, reject or overcharge these candidates.

Tier 0 represents each walk by a clean spelling when one exists. For 17 of the config's 150 walks the first spelling in canonical order is degenerate though a clean one exists: `MMKNKN` (M1, N10, K1) walks the same tiles as `MKN` (M1, N1, K1), and `MKN` is the one searched. The other 16 degenerate walks can only be spelled degenerately. `LoopIters` is 2, so any word with two K letters splits K into 2 × 1. The tuned kernel's `KKNMNM` (M2, N2, K1) is not degenerate.

Tier 0 counts the tail loop's reserve the way θ's exact count (`evaluate.exact`) does: the A and B slabs (`perf.tailSlabs`, each operand's wave-tile tiles × fragment VGPRs) reuse the A and B rings, and a pair adds only what the slabs outgrow them by. On the MXF8 8×10 config it matches θ's `tailReserve` on all 1014 tier-0 candidates (0 on 888, 16 to 64 on the rest), and tier 0's A and B rings match θ's on all of them. The MX scale rings were the remaining gap: one VGPR per tile per slot was 0 to 112 VGPRs under θ's MXSA and 10 under to 9 over its MXSB. Emitted kernels follow θ (a candidate θ counts 51 more scale VGPRs declares 48 more), so tier 0 now asks θ: 5261 distinct rings, about 8 s of the config's 25 s search, after which tier 0's count equals θ's on the 400 best tier-0 candidates and θ puts none of them over budget (7 before).

**Other gaps:**

- **Register refill timing.** Tier 0 frees a ring slot one WMMA position after its last reader. It does not add cycle-level operand-read time or hazard wait states, and a stalled WMMA does not delay the slots it frees.
- **StinkyTofu reschedules.** The real load-to-use distances differ from the walk's, sometimes for the worse. 14 of the MXF8 8×10 top 50 lose 400–1100 cycles a trip to `s_wait_tensorcnt` because a fused scale read is hoisted early or the TDM wait is fenced before its first reader. The parameters leave room, and hand-moving those instructions in one of them removed the stall (+10%). Tier 0 is right not to charge it. On F8 TN 7×6 a ring long enough to keep the next trip's units apart from this trip's (VA at or above read-ahead + units a trip) was emitted with all its reads in one burst at the start of their own trip, 13–16% slower on an 8×8 grid than the same kernel with a shorter ring: the scheduler left the read-after-write barrier without a planned position. With that fixed in StinkyTofu the config's 12 measured kernels, 0.78–1.00 before, run at 0.92–1.00, as tier 0's tie says. So when a benchmark disagrees with the score, suspect the emitted schedule before changing the model.
- **Small wave tiles.** With a 4×4 wave tile a trip (32 WMMAs) is far shorter than the tensor-load latency. `tdmExposed` still charges a one-copy body 256 more than a multi-copy one (800 vs 544 on BF16 4×4), and that is backwards there: the one-copy kernels with both operands resident (CLR 1) run at 0.97 PF against 0.79 for every multi-copy kernel tier 0 ties at its best. They score 20% above the best and so are never benchmarked; the GIR timeline this search used to report ranked them first (408–422 cycles against 832). Tier 0 ranks BF16 4×4 backwards (−0.63): its slowest kernels prefetch all of the next trip's A and B past v255 and switch `s_set_vgpr_msb` inside the WMMA chain, which no tier models.
- **TDM split ranking.** Tier 0 charges a split its loads' issue and barriers and, when it cuts the contiguous axis, another pass over the operand; on 77 validated twins the split/unsplit slowdown is right within 0.06 on average ([notes/score.md](notes/score.md#what-a-split-costs)). It ranks a split above its unsplit kernel only when the trip is DRAM-bound (the `dram` term above), but compute-bound splitting of strided axes can win too: F8 NN with A split along DepthU and F8 TT with A on M and B on DepthU run 6–7% faster than the unsplit kernels, whose trips wait 460 cycles past their landing. Bounding the trip by each region's load chain points the right way but did not fit both measured sets with one set of constants, so it is not used. On the 8×10 tile, one of 13 measured splits is faster than its unsplit kernel (WFM1 PLR4/1 with B split, +11%), because splitting changed its emitted waits from `tensorcnt 0, 0` to `3, 1`. Only the emitted loop shows that.
- **Cluster barriers.** Tier 0 counts the cluster handshakes per trip and charges each one, but it cannot see which loads StinkyTofu lets share a handshake (24 of the 422 perf-yaml kernels, all medium BF16 and MXF8), and it charges each a flat 35 cycles where a handshake's real wait depends on how far its signal leads it. On medium MXF8 TN they are most of the gap to the perf-yaml kernel (71–89 cycles a K iteration against 2), and StinkyTofu's `ReduceClusterBarrierPerLoop` changes kernels' order: the unsplit winner drops 19% while another kernel becomes the fastest.
- **Grid shape.** The memory bound prices a full square grid (`perf.memoryTripCycles`), not the benchmark's problem sizes. A grid one tile wide, like the 16-row mab perf yamls (1 × 256 tiles), shares only its small operand and leans on DRAM, so its trip can be longer than tier 0 says. A grid smaller than the CUs runs fewer workgroups and less traffic than it is charged.
- **Workgroup barriers.** At equal tensor loads and handshakes, emitted loops still differ by a workgroup barrier a trip (maf MXF8: 3 or 4), and the kernels with 4 run about 10% slower. No tier predicts where GIR's fences merge.
- **Calibration coverage.** The constants have been checked on one MI family only.

## Glossary

### Kernel parameters

- **`LoopOrder`**: the WMMA loop-nest word, such as `KKNMNM`. Each letter is one loop. A doubled letter is a dimension split into an outer and an inner part. `WmmaInnerOrder` and `WmmaOuterOrder` choose the word.
- **`WmmaFactorM/N/K` (WFM, WFN, WFK)**: how a split dimension divides between its outer and inner parts. The outer part becomes a region axis.
- **`MIWaveTile`**: WMMA tiles per wave in M and N; 8×10 for the tuned kernel.
- **`LoopIters`**: K steps per loop trip, `DepthU` / MI K. It is 2 for DepthU 256 with MI K 128.
- **PLR (`PrefetchLocalRead`)**: how many prefetch units ahead of their use the `ds_load`s issue. The code generator lowers a request past the K chunk an earlier trip loaded (`perf.stagedLead`).
- **VA (`VgprAlloc`)**: the ring depth, the number of buffers of one prefetch unit.
- **VG (`VgprGroup`)**: the factor the prefetch unit is divided by, giving more, smaller slots.
- **CLR (`ClusterLocalRead`)**: 1 keeps the operand's whole K-step resident, instead of rotating a ring. It is the same loop as CLR 0 with `VgprAlloc` stated as the units of the trip × VG, so the search leaves a free CLR at 0.
- **`TDMSplitA/B`**: how an operand's tensor load is split into regions.
- **`StinkyTofuRegisterAllocation`**: turns on StinkyTofu's register allocator; 3 in the tuned kernel.

### Loop nest

- **Operand**: one input of the GEMM: A, B, or the MX scales MXSA and MXSB.
- **Tile**: one WMMA input fragment of an operand. Its size in VGPRs is the fragment size (16 for mxf8).
- **Axis and extent**: one loop of the nest (`Mo`, `Mi`, `No`, `Ni`, `Ko`, `Ki`) and its number of steps.
- **Extent-1 axis**: a loop with one step, left behind when a factor takes a dimension's whole extent.
- **Degenerate spelling**: an order or factor choice whose nest has an extent-1 axis.
- **Region axis (factor axis)**: the outer part a WMMA factor creates. It moves the load address, but is not part of the register index.
- **Nest or walk**: the WMMA sequence of one trip, outermost loop first. Tier 0 scores the walk (`NestWalk`).
- **Spelling**: one parameter set that produces a walk. Several spellings can give one walk; tier 0 keeps the first without an extent-1 axis, or the first when every spelling has one.
- **Trip or chunk**: one iteration of the steady loop, which covers DepthU of K.
- **Copies**: how many trips the steady loop is unrolled into, so that every ring returns to its starting slot.

### Register rings

- **Prefetch unit**: the tiles one ring slot receives together.
- **Slot**: one buffer of the ring, holding one prefetch unit.
- **Ring**: the VA slots an operand rotates through. A slot is refilled once its previous unit has been read.
- **Position**: one unit-sized piece of data the walk visits in a chunk.
- **Ring period**: the number of positions in one chunk (`_ring_period`). Slot = running position mod VA.
- **Ring axes**: the axes that move the ring offset, the varying axes not in the unit.
- **Read-ahead and refill**: a refill is the load that puts a new unit into a slot. With read-ahead, the load issues PLR units before the unit's first use.
- **Write-after-read (ring liveness)**: a refill cannot issue before the last WMMA reading the slot's previous unit. Tier 0's `NestWalk.distances` checks this.
- **K-step floor**: an operand holds at least one full K-step of its tiles for the tail loop, `free_tiles` × fragment VGPRs.
- **Degenerate unit**: a unit left as one tile after the region axis is stripped. θ widens it in some cases; see [Known limitations](#known-limitations).
- **Read merge, fold and carrier**: one `ds_load` may land several adjacent tiles, called a fold. The carrier is the register run that receives it. A slot never holds less than one fold.
- **Generation**: one value of a rotating buffer: which fill of the ring the data belongs to.

### θ and lowering

- **θ (`Theta`, `LoopModel/theta.py`)**: the full LoopModel description of one kernel. It holds the nest (`ord`) and, for each operand, an `OperandGeometry` and a `Trajectory`. `Components/LoopModel/Theta.py` builds it from the kernel parameters.
- **`Trajectory` and `Movement`**: an operand's path, global memory to LDS to registers, one hop per movement.
- **`Fragment`**: an operand's register placement: groups, ring depths (VA), VG and read-ahead.
- **LoopIR**: the loop program `decode_theta` builds from θ. Refills are placed among the WMMAs here (`_schedule_refill_run`).
- **GIR**: the GEMM dataflow IR (`Lowering/gir`). Its nodes include `Move` (one hop down the memory hierarchy), `Mma` (compute) and `Mark` (a fact such as a wait or a ring swap, with no data movement). Each value names the operation that produced it. `run_pipeline` checks the dataflow. Every emit lowers its candidate to GIR.
- **Block and phase**: GIR's control flow. Each software-pipeline phase is a block: prologue, steady loop and drain.
- **`PendingMark` and `Region`**: a mark not yet placed, and the window where it may legally go. `PlacementPass` picks a spot in that window.
- **Frame**: the ring phase a block executes in. The loop repeats after a finite number of frames, which bounds StinkyTofu's analyses.
- **GIR tag**: a `<GIR: ...>` comment on an emitted instruction. It carries GIR's producer and consumer facts to StinkyTofu.

### Synchronization

- **TDM and `tensor_load_to_lds`**: the tensor data mover copies a global tile straight into LDS, counted by `tensorcnt`.
- **`ds_load`**: an LDS-to-VGPR read, counted by `dscnt`.
- **Hazards**: RAW, read after write: a `ds_load` must not read LDS before the tensor load has landed. WAR, write after read: the next tensor load must not overwrite an LDS buffer that other waves are still reading. WAW, write after write: two writes to one buffer must stay in order.
- **Fence**: a workgroup barrier (`s_barrier`) placed before an instruction to settle these hazards across waves. Every wave must pass it before the guarded instruction runs. `GirFencePlacementPass` decides where fences go, within each one's legal window.
- **Wait (`s_wait_tensorcnt N`, `s_wait_dscnt N`)**: stalls the wave until at most N loads of that kind are still in flight. Waits are inserted after scheduling. A fence needs a wait before it so that the data has really landed. The fast mxf8 kernels keep `s_wait_tensorcnt 2`.

### StinkyTofu passes

These run in this order for gfx1250 (`shared/stinkytofu/src/pipeline/backend/Gfx1250Backend.cpp`):

1. **`GirFrameContractImportPass`**: reads the GIR tags.
2. **`GirFencePlacementPass`**: places the fences. It takes about 3.2 s on the tuned kernel, most of the time it takes to generate the kernel.
3. **`StinkyDAGSchedulerPass`**: the instruction scheduler. It reorders each region from a dependency DAG, without moving anything across a GIR fence.
4. **`StinkyWaitCntInsertionPass` and `GirWaitCntInsertionPass`**: insert the waits.
5. **`EstimateAsmCyclesPass`**: StinkyTofu's own cycle estimate. It charges tensor loads only their issue cycles.

### Auto-selection

- **`LoopModelAutoSelect: N` and Expand mode**: `LoopModelAutoSelect: N` benchmarks, in the same Tensile run, tier 0's first N candidates that build and emit. Expand mode is the CLI and lists tier 0's top candidates for benchmarking.
- **Free parameter**: a searched parameter left at -1. The search picks it.
- **Tier 0**: scores the nest walk and ranks every candidate; `LoopModelAutoSelect: N` builds and emits each in that order, its correctness gate.
- **Score**: tier 0's cycles per trip, `max(cWmma, cLds) + exposedA + exposedB + tdm + tdmExposed + handshakes × clusterHandshakeCycles + tripOverhead`, but never less than the trip bound, the tensor loads' `landing` plus their barriers (`perf.tdmTripBound`); ties rank on the unbounded `overlap`.
- **Exposure**: the load latency a unit's load-to-use distance does not hide. It is added per operand.
- **Side options (`_sideOptions`)**: one operand's register choices that no other choice beats on registers, exposure, units and copies together, a Pareto filter.
- **`fixedVgpr`**: the VGPRs counted for everything outside the operand rings and the accumulator, from the kernel writer's setup of the split pair's starting Solution (`resources.writerFixedVgpr`).
- **`dsEffectiveLatency`**: a fitted constant of tier 0; see [Constants and calibration](#constants-and-calibration).

## Module map

| Module | Role |
|---|---|
| `space.py` | the searched parameters, their value domains, `freeParams`, `registerShapes` |
| `perf.py` | tier 0 (`NestWalk`, `sideCost`, `orderCore`) |
| `evaluate.py` | applying an order; `exact`: stated derivation, θ, exact registers (tier 0's MX scale rings) |
| `resources.py` | VGPR and SGPR counts without alignment |
| `search.py` | the order and register search: tier 0, the `accept` loop, limits, ranking; `rankSplits`, one search per split pair |
| `expand.py` | `LoopModelAutoSelect: N`: a fork's first N candidates that build and emit, stated, for the benchmark; `emittedLoop` and `emitsApart`, the emit |
| `report.py` | `Ranked`, `AutoResult`: what was chosen, why, and the refusal counts |
| `hw.py` | gfx1250 costs and their calibration notes |

Outside this package:

- `BenchmarkProblems._auto_select_forks` expands `LoopModelAutoSelect: N` forks before building them.
- `SolutionStructs/Solution.py` refuses a state that still carries `LoopModelAutoSelect`, as one built outside that expansion does.
- `Utilities/loopmodel_autoselect.py` is the Expand CLI.
- The LoopModel core is used as it is, through `Theta.thetaFromState`, `quantities.QuantityTable` and `Registers.calculate` / `operandValuPuVaVg`, and Solution's own `assignLoopModelOrder` / `assignLoopModelRegisters`. The one thing restated here is the register walk of `quantities.solution_dials` (`space.registerShapes`), which the core keeps to itself; a test holds the two together.

## Tests

`Tests/unit/test_loopmodel_auto.py` runs on the CPU, about 7 minutes (mostly the emits), against the tuned kernel in `Tests/unit/characterization/_codegen/data/test_data/_designed/gfx1250/loopmodel_mxf8_autoselect.yaml`. It pins:

- the nest walk;
- ring correctness against GIR's verdicts;
- that a free ring is offered as CLR 0 only and with VA > PLR, the ring of one buffer per unit of the trip among them;
- that a free PLR stops at the K chunk an earlier trip loaded and a stated resident ring's one below its slots, that a stated one past it is kept and priced as lowered, and that this bound is the read-ahead θ realizes on every order of the config;
- that a resident ring reloads each slot every trip, after its unit's last read, and that a stretched trip gives the loads longer to land;
- that each nest is searched in a spelling without an extent-1 axis when one exists;
- that the dials which follow from `space.registerShapes` are the ones `quantities.solution_dials` derives, on every nest of the config, with the registers left to derive and with each stated in turn;
- the tensor loads per trip of each split pair (2, 3, 3, 4), that tier 0 charges each its issue and each beyond the first its barriers, on the overlap and the trip bound alike;
- that a split side has one tensor-load window per storage region, each wider than the side's, and that a region waits only its share of the landing;
- that a split cutting the contiguous axis adds its operand's bytes to the landing and one along the strided axis adds nothing;
- the VGPR budget: exactly 1024, VA 4 over budget, WFN1 at 1184;
- that the free search ranks the tuned kernel with the best, equal to the first on every ranked term;
- that a winner-alone search gives the same winner;
- that a candidate `accept` refuses gives its place to the next, and that a search refused everywhere judges every candidate the per-order cap lets through;
- that forks with equal tier 0 inputs share one ranking and others do not, with `LoopModelAutoSelectShare: False` ranking each; that the inputs are N, the free parameters and each split pair's `TIER0_INPUTS`, which a parameter tier 0 does not read leaves as they are;
- that tier 0 reads nothing of a derived state outside `TIER0_INPUTS` (besides the problem type and the ISA's caps), on the unit-test config and three perf yamls;
- that each of eleven parameters outside the inputs leaves the tuned kernel's inputs and tier 0 numbers (score, overlap, units, VGPRs, copies) as they are, that `PrefetchGL2` changes the inputs, and that `StorePriorityOpt` alone can still stop the kernel emitting;
- that a sharing fork keeps what a search of its own would, judged with its own build and emit, ranked once, and leaves the searched fork's choice as it is;
- that a config forking two parameters outside the inputs over two values each is ranked once and gives all four forks the same two candidates;
- that tier 0's steady-body copies equal θ's `ring_trip_copies` on the 400 best candidates;
- the cluster handshakes per trip: one per tensor load under 2500 WMMA cycles a body, the reduced rate above it, the module option overriding the heuristic, none without cluster barriers;
- that an MX scale set of its own counts as a tensor load;
- the memory bound: the cache's rate on the full square grid and DRAM's under a slower DRAM, multicast merging at most 5 requests to a return, and a split set idling half the barrier chain; and that under it the split twin ranks ahead of the unsplit one, the reverse of the order on a chip whose memory keeps up;
- that a writer exception, or an emit that aborts its process, refuses the candidate at `emit` rather than ending the expansion;
- that the steady loop is read from `label_LoopBeginL:` to its back edge;
- that ranking the split pairs together keeps the candidates the pair-by-pair search's merged list starts with, the per-order cap counted inside each pair, while asking far fewer to emit;
- that `LoopModelAutoSelect: N` keeps tier 0's first N that build and emit, a refusal at either giving its place to the next;
- determinism;
- that `LoopModelAutoSelect: 1` states its choice in the final Solution;
- that `LoopModelAutoSelect: N` yields N distinct stated kernels that emit, the first of them N = 1's pick;
- that a Solution built without the fork expansion refuses `LoopModelAutoSelect`.

`Tests/common/gemm/gfx12/ulm_autoselect_gfx1250.yaml` runs the selection end to end under tox on a gfx1250 device: a 4×4 tile for BF16, F8 and MXF8, `LoopModelAutoSelect: 2`, a parameter outside tier 0's inputs forked so that each group is one search for two forks, and every element of the four kernels a group builds validated at four sizes.
