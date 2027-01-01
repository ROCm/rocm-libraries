# Scheduler tuning parameters (gfx1250)

This page lists every tuning value of the gfx1250 (CDNA5) DAG scheduler: what it
controls, its default, how an unset value is resolved, and where to set it.
For the placement mechanisms behind the prefetch and filler knobs, see
[DAG wait and prefetch placement](../developer/dag-wait-and-prefetch-placement.md).

## Where to set a value

| Entry point | How |
|---|---|
| TensileLite | `GlobalParameters: StinkyTofuModuleOptions: {WmmaQueueCoverCycles: 32, WmmaBatchSize: 2}` in the yaml (any module option, applied last), or add the key to `stinky_module_options` in `Tensile/KernelWriter.py` |
| `stinkytofu-opt` | the `--flag=N` listed per parameter |
| C++ pass pipeline | `PassFeatureConfig::dagFeatures.<field>` |

A few values have no module option and are reachable only from
`stinkytofu-opt` or `dagFeatures` (marked *CLI only* below).

Defaults below are the production (TensileLite → `Gfx1250Backend`) defaults.
`stinkytofu-opt` and a hand-built pipeline start from the `dagFeatures`
defaults instead, where `EvenSpreadFillers`, the prefetch lead,
the wait-alu hold and the knob heuristic are off, `DsSpread` is on, and the WMMA queue model is
off (`WmmaQueueCoverCycles` 0, `DsReadCyclesPerLoad` 0). The production defaults
turn the queue on (-1, 6), where -1 is the automatic refill line, so `stinkytofu-opt` output matches TensileLite only with those two
set.

### How an unset value is resolved

Each parameter resolves independently, first match wins:

1. An explicit value you set.
2. For `ClusterBarrierRule3SignalLeadCycles` and `ReduceClusterBarrierPerLoop`: the knob
   heuristic, computed from the main loop (`loopWithPrefetch`) when it has both WMMAs
   and ds_loads. `ReduceClusterBarrierPerLoop` turns on when the WMMA latency sum is
   greater than 2500 and that sum covers at least 5 cycles per ds_load.
3. The per-arch scheduling default (`CDNA5Config`).
4. The hardware fact (`HWModel`).

## Concepts

- **WMMA window**: the `L` cycles after a WMMA issues (`L` = its
  `latencyCycles`, `I` = its `issueCycles`; `{I, L} = {1, 8}` for most gfx1250
  WMMAs). VALU may co-issue only in the window's `coIssueWindow` slots, and
  nothing may issue in a scale WMMA's blocked (LD_SCALE) slot.
- **WMMA queue**: the matrix pipe buffers 8 WMMAs, or 5 `v_wmma_scale*` pairs (measured on
  gfx1250 with `DISABLE_XDL_ARB_STALL` set), so a WMMA can issue while earlier ones are still
  outstanding. The depth is per-opcode hardware metadata generated from the architecture
  `.def`, not an option: `v_wmma_scale*` uses 5, other matrix opcodes use 8. Queued WMMAs run
  one after another in the pipe, each taking its full `L`, and the pipe window is their
  segments end to end. With depth 1 a WMMA waits for the previous one to finish: the
  single-window model.
- **WMMA clock**: knobs measured "in WMMAs" count issued WMMAs, so they do not
  change meaning with the queue.

## WMMA queue

| Module option | Default | CLI | Meaning |
|---|---|---|---|
| `WmmaQueueCoverCycles` | -1 = automatic, (queue depth - 1) x the next WMMA's latency (`stinkytofu-opt`: 0 = off) | `--wmma-queue-cover-cycles=N` | Cycles of queued WMMA work that must remain before a ds_load, filler or `tensor_load` may issue. Below N, and with room in the queue, the next ready WMMA goes first, so the pipe never runs dry. Forced picks (a promoted barrier) are not held. Useful range is up to about 64 (the pipe buffers 8 WMMAs of 8 cycles). 0 = queue model off: one WMMA at a time. |

The queue model runs only with `WmmaQueueCoverCycles != 0`, which is the production default.
With 0, the schedule is the original single-window one. While it is on, a queue reset (the loop
header's first WMMA region, a region cut by an `s_barrier_wait`, a movable `s_barrier_wait`
issuing) puts ready WMMAs ahead of ds_loads and fillers until the queue depth is outstanding,
even when a ds_load's stage falls behind its even line. A ds_load whose stage has reached its
end (the last load its barrier waits for) is not held. The `DsSpread` stages that were held
count their batches from where the fill ended. The fill is skipped (the held stages start at the
reset) when the WMMAs it would take leave a held stage too few batches before its end, so that
the longest run of back-to-back ds_loads exceeds what a full queue hides,
`ceil(queue depth x WMMA latency / cycles per load)`, at the LDS rate the pacer plans with
(`DsReadCyclesPerLoad`): 11 for depth 8, latency 8 and 6 cycles per load; no limit with
`DsReadCyclesPerLoad=0`. A fill that leaves enough WMMAs after it, or whose skip would not
shorten the run, is not changed. Barriers, prefetches and `tensor_load_to_lds` keep their own
schedule, and the loop-head deferral wins.

One barrier wait is not a queue reset: the before wait of a resolved exclusive overlap (`gap` or
`proportional`) whose after barriers and the tensor_loads they gate were scheduled in front of
it. An exclusive overlap means the region is short of WMMAs, so after that wait the before
stage's ds loads are spread first instead of refilling the queue: the wait keeps the queue and
starts no fill. This is a scheduling policy; it does not claim the wait never stalls. Every
other wait still resets, including the after wait and a before wait whose overlap order the DAG
did not keep (for example a hard constraint dropped because it would form a cycle), and the same
rule decides whether a region cut by a wait starts with an empty queue.

```
cover = cycles until the pipe has run everything queued
if cover >= N, or the queue is full:   issue the next ds_load / filler / tensor_load
elif a WMMA is ready:                  issue the WMMA          // refill the queue first
else:                                  issue the other pick    // never idle or deadlock
while outstanding >= depth: wait for the oldest WMMA to finish // only when a WMMA is issued
```

A larger N keeps the pipe busier but delays ds_loads; a smaller one issues ds_loads sooner
but lets the queue drain. N should cover the longest stall you want hidden: a ds_load stall is
a few cycles, a stage barrier or `tensor_load` stall is 65 to 75 cycles. When the queue model
is on, the wait pass also merges the waits of back-to-back WMMAs onto the first one, so the
run stays back-to-back.

### WMMA refill (batches)

The queue is refilled in batches. A refill starts when the queued cover drops below the refill
line (`WmmaQueueCoverCycles`) and the queue has room. It then issues WMMAs ahead of other work
until it is done. A full WMMA queue only makes the next WMMA wait, which costs no efficiency, so
the queue is kept busy and covers the small stalls of the ds_loads and barriers between batches.

| Module option | Default | CLI | Meaning |
|---|---|---|---|
| `WmmaRefillMode` | 0 (`Fixed`) | `--wmma-refill-mode=fixed\|dynamic` | `0` / `fixed`: each refill issues `WmmaBatchSize` WMMAs. `1` / `dynamic`: each refill issues WMMAs until the queued cover reaches `WmmaRefillToCycles`; the count follows the live timeline and the WMMA latency. |
| `WmmaBatchSize` | 1 | `--wmma-batch-size=N` | Fixed mode: WMMAs per refill. 1 is the one-WMMA-at-a-time refill. |
| `WmmaRefillToCycles` | 0 → full queue | `--wmma-refill-to-cycles=N` | Dynamic mode: the queued cover (cycles) a refill fills up to. 0 = the queue depth × the WMMA latency. |

A refill also ends when the queue is full. A dependent WMMA that needs coexec padding is held as
before.

## ds_load pacing

The ds_loads of a region are paced by the ds credit queue and, with `DsSpread`, spread evenly over
the region's WMMAs. This replaces the old cap / throttle / slot-first / hide-budget pacing.

| Module option | Default | CLI | Meaning |
|---|---|---|---|
| `DsSpread` | -1 → heuristic | `--ds-spread` / `--no-ds-spread` | Pace the region's ds_loads by WMMA batch (`DsBatchWmmas` WMMAs). Each batch takes the region's even share `ceil(ds_loads / usable batches)`, where the WMMAs before a barrier that the barrier planned for its drain (its threshold is `N = last ds + drain`) are kept free for the last load to return; a barrier with no planned drain keeps `ceil(LDS credit lifetime / WMMA window)`. A sparse region therefore spreads its loads, a dense one gets a share above what the LDS rate fits (the credits throttle it), and a batch that began behind the even line catches up according to `DsCatchUpMode`. A stage whose loads were all held, by a late opening barrier or by the queue-reset fill, starts its batches where they were released. Nothing is held once the region's last WMMA has issued; a held ds_load never holds a WMMA. A region whose ds_loads all come from the `noDsSpread` instruction group (TensileLite puts the unroll, no-global-load and no-load loops there when PrefetchLocalRead is 0: each trip's ds_loads feed that trip's own WMMAs) is not paced, as with 0. 0 = a ds_load issues as soon as it is ready and a credit is free (the credit queue is the only pacing). Unset is on, except when the heuristic hoists `WmmaHiPrecPhase` XORs. |
| `DsBatchWmmas` | 4 | `--ds-batch-wmmas=N` | WMMAs per ds_load pacing batch (independent of the queue refill batch `WmmaBatchSize`). |
| `DsReadCyclesPerLoad` | 6 (`stinkytofu-opt`: 0 = off) | `--ds-read-cycles-per-load=N` | LDS return rate: cycles per ds_load. Capped at the region's even spread (`WMMAs x WMMA latency / ds_loads`). Decides how long the stage's ds_loads take to issue: `ceil(ds_loads x N / WMMA window)` WMMA windows from the region start. The barrier is placed after the last of them; the gap from the last ds_load to the barrier is the drain already inside the barrier threshold. Replaces the old throttle latency T (one ds_load per `T / DsReadQueueDepth` cycles). Used only with `DsSpread`. |
| `DsCatchUpMode` | 0 (`Manual`) | `--ds-catch-up-mode=manual\|auto` | Applies only when a batch began behind its even line. `0` / `Manual`: `quota + DsCatchUpPace`, then at least `min(ceil(remaining / batches left), LDS batch cap)`. `1` / `Auto`: the quota plus all the stage is behind, so the batch ends back on the even line; the LDS credits and the dependencies decide how much of it issues, and what they hold back is owed by the next batch. No pace, no cap. Auto also gives a credit `3 x DsReadQueueDepth` cycles (48 on gfx1250) instead of `HWModel::lds.readCreditLifetime`, in the drain kept for a barrier with no planned drain and in the credit queue of a region whose `DsReadCyclesPerLoad`, capped at the even spread, is 3; every other region's credits live `HWModel::lds.readCreditLifetime` cycles, as in Manual. Yaml accepts `Manual`, `Auto`, `0` and `1`. |
| `DsCatchUpPace` | 2 | `--ds-catch-up-pace=N` | Manual mode: ds_loads a batch may take above the even share when it began behind the even line. 0 = no catching up. Any non-negative integer is accepted. Ignored for Auto. |
| `DsReadQueueDepth` | 0 → HW 16 | `--ds-read-queue-depth=N` | In-flight ds_load credits modeled for the LDS return queue. A credit lives `HWModel::lds.readCreditLifetime` cycles (Auto: see `DsCatchUpMode`). |
| `DsReadDrainLatency` | 0 → dynamic | `--ds-read-drain-latency=N` | Barrier timing only: cycles a barrier waits for its ds_loads to return. 0 derives it from the matching loads. |
| `DsReadOrder` | -1 → `Ascending` (1) | `--ds-read-order=Name` | ds_load priority: 0 `ProgramOrder` (AABB), 1 `Ascending` (A0 B0 A1 B1), 2 `AscendingCache` (A0 B0 B1 A1). |
| `LockDsReadOrder` | true | – | ds_loads on the same memory token issue strictly in `DsReadOrder` priority. Next-trip prefetches (loop ds_loads whose WMMA consumers are all reached across the back edge) are also ordered across tokens. false = a ready lower-priority load may go first. |

A held ds_load is released early only when no WMMA is ready to issue in its place.

**Barrier sizing:** the ds_loads in front of a barrier are given `WMMAs / ds_loads` windows each,
the same density the spread plans with, so the barrier thresholds and the pacer agree.

**Removed options and their replacements.** The old keys are still accepted by TensileLite
(`StinkyTofuParameters`, `StinkyTofuModuleOptions`) but ignored, with a warning, so a tuned yaml
loses its tuning unless it is translated:

| Old option | What it did | Now |
|---|---|---|
| `DsReadThrottleLatency` T | lifetime of one LDS queue credit: a saturated queue gives one ds_load per `T / DsReadQueueDepth` cycles | `DsReadCyclesPerLoad = T / DsReadQueueDepth` (16 on gfx1250): 96 -> 6, 112 -> 7 |
| `DsReadPerCap` A, `DsIssueCapSpanCycles` X, `DsIssueCapMode` | burst cap: at most A ds_loads per span X (default one WMMA window) | no equivalent: the per-batch share (`DsBatchWmmas`, `DsCatchUpPace`) replaces it |
| `DsReadPerWmma`, `DsReadThrottleTransitionFactor`, `DsReadThrottleTransitionEntries`, `DsSlotFirst` | per-WMMA ds count, loads past the queue depth, ds before fillers | removed |
| `BarrierHalfSlack` | WMMA windows kept inside a barrier signal/wait pair (0 = together) | removed: the separation slack is the constant 1 |
| `WmmaBarrierCoverCycles` | extra WMMAs a ready barrier waited for after its threshold (`-1` = 4) | removed: the threshold already includes the last WMMA to ds dependency and its drain |
| `WmmaQueueDepth` | max WMMAs outstanding in the pipe (8; 1 = queue model off) | removed: the hardware depth, 5 for `v_wmma_scale*` and 8 otherwise. `WmmaQueueCoverCycles: 0` turns the queue model off |
| `DsReadDrainLatency` | barrier timing only | unchanged |

The matching `stinkytofu-opt` flags, `--enable-wmma-hide-budget-prescan`, `--wmma-barrier-cover-cycles` and `--wmma-queue-depth` are gone too. The last two are still accepted and ignored.
TensileLite's `StinkyTofuDsIssueCapMode` and `StinkyTofuDsIssueCapSpanCycles` global parameters are
gone.

**Shared ds issue pipe:** when `HWModel::lds.wavesPerDsIssuePipe > 1`,
the issue cost of each ds_load is multiplied by `min(NumWaves, wavesPerDsIssuePipe)`.
On gfx1250 it is currently 1, so this is inert.

## Global reads and tensor loads

| Module option | Default | CLI | Meaning |
|---|---|---|---|
| `GlobalReadQueueDepth` | 0 (off) | `--global-read-queue-depth=N` | In-flight `tensor_load_to_lds` credits. 0 disables the throttle. |
| `GlobalReadDrainLatency` | 0 | `--global-read-drain-latency=N` | Cycles until one tensor_load credit frees. |
| `TensorLoadWmmaSpace` | Pipeline (`-O` / Tensile): -1 → 6 when the main loop has WMMA and ds_load counts, else 0. That 6 was measured on the K>=1024 OOB winners before already-spaced pairs were skipped (+1.66% geomean vs 0; worst slowdowns nvf4_r28 +4.7%, mxf4_r28 +3.5%, bbs_r20 +3.4%). It is applied to every non-degenerate main loop. Individual-pass `stinkytofu-opt` (no `-O`) does not run the policy: an absent flag leaves the `Types.hpp` value 0. Under `-O` the CLI flag is not forwarded into `ModuleOptions`. | `--tensor-load-wmma-space=N` | Extra WMMAs between exclusive after/before barrier groups: after-thresholds move N/2 WMMAs earlier, before-thresholds ceil(N/2) later. A group is left in place when every ring-paired group on the other side is already at least N WMMAs away (before threshold minus after threshold >= N, judged on the thresholds before any group moves): the shift would only delay the next ds_loads. A group with any closer pair gets the full shift, and a group with no ring pair always does. A resolved 0 is not applied: `CDNA5::tensorLoadWmmaSpace()` uses the value only when it is > 0 and otherwise uses `CDNA5Config::tensorLoadWmmaSpace` (0), so the thresholds stay unshifted. |
| `TensorLoadDsLoadGapCycles` | Pipeline: -1 → 64 whether or not the policy runs. Individual-pass `stinkytofu-opt` leaves the `Types.hpp` value 64 when the flag is absent. Under `-O` the CLI flag is not forwarded into `ModuleOptions`. | `--tensor-load-ds-load-gap-cycles=N` | Extra gap, in cycles, between an after-barrier and the before-side ds_loads on the gap-placement path. Rounded up to whole WMMAs. The value is clamped at 0, so an explicit 0 turns the extra gap off. |

Per WMMA window, at most `globalReadPerWmma` (arch default 1) tensor_loads issue while other work is ready; not a module option.

## Fillers and prefetches

| Module option | Default | CLI | Meaning |
|---|---|---|---|
| `EvenSpreadFillers` | true | – | Each WMMA is owed `ceil(fillers / WMMAs)` SALU/VALU fillers; a window closes once its quota is met. |
| `PrefetchLeadWmmas` | 25 (KernelWriter sets 4 without HalfPLR; 25 sub-byte A, else 30) | `--prefetch-lead-wmmas=N` | A global prefetch is held until N WMMAs before its tensor_load. Below 8 = single-stage grouping; 0 = off. |
| `PrefetchLeadCycles` | 0 (KernelWriter sets it with HalfPLR and GL2 prefetch) | `--prefetch-lead-cycles=N` | > 0: replaces `PrefetchLeadWmmas` in blocks with WMMAs. The lead is `ceil(N / c) - 2` windows, at least 8, with `c` the latency of the block's first WMMA (after its operand-format override). 0 = use `PrefetchLeadWmmas`. In TensileLite, a `StinkyTofuModuleOptions` override that sets `PrefetchLeadWmmas` without `PrefetchLeadCycles` also sets this to 0, so the explicit lead takes effect. |
| `PrefetchLeadMinStageWmmas` | 64 | `--prefetch-lead-min-stage-wmmas=N` | Blocks whose stages are shorter than N WMMAs run with no prefetch lead of 8 or more. A single-stage lead (below 8) is kept at any stage length. |
| `WaitAluHoldStrictCount` | 2 (only with `EnableESM2`) | `--wait-alu-hold-strict-count=N` | A filler that would get an `s_wait_alu` of count ≤ N is held until the two windows before the next `s_barrier_wait`. < 0 = off. |

## VALUs that feed a WMMA

| Module option | Default | CLI | Meaning |
|---|---|---|---|
| `WmmaParentValuLeadWindows` | 2 | – | How many WMMA windows before its first consumer a VALU that feeds a WMMA may issue. The ds pacer moves a ds_load that feeds a WMMA through such a VALU earlier by the same amount. `WmmaHiPrec` kernels set 48 for large wave tiles. |
| `WmmaParentValuFirst` | false | – | Inside a WMMA window, a ready VALU that feeds a WMMA goes before ds_loads and other fillers, past the fill quota, while a VALU slot is free. A barrier, last ds_load or prefetch that is due still goes first, and so does a tensor_load or prefetch that is the next pickable non-WMMA. With `DsSpread` on, the option also lets the last ds_load before a barrier go ahead of WMMAs once it is due, in every region of the kernel, even when no such VALU competes. Use it with a larger lead. `WmmaHiPrec` DoubleStep kernels set it for large wave tiles. |
| `WmmaHiPrecPhaseHoistXors` | -1 → heuristic | `--RegionClonePass=hiPrecPhase,hoistXors` (pass, 64) | In the coin 1 loop of `WmmaHiPrec` FlipNegate, move up to N operand-flip XORs from the start of each block into the blocks that run before it. Unset turns on 64 for large `WmmaHiPrecPhase` loops (at least 128 WMMAs, or 96 with `v_wmma_scale_*`) without a no-load loop. Always off without `EnableWaitCntInsertion` or with `ClusterBarrierSplitWaveLoop`. When unset, `DsSpread` and `DsLoadForRegionValuFirst` follow this choice, which is made before the loop is copied. If the pass then cannot copy the loop or finds no XOR that may move, for example because a path out of the loop reads an operand, the two keep the values meant for the hoist. |
| `DsLoadForRegionValuFirst` | -1 → heuristic | – | Among the ds_loads without a WMMA consumer in the region, issue those that a VALU of the region reads first. Unset follows `WmmaHiPrecPhaseHoistXors`. |

## Hazards and barriers

| Module option | Default | CLI | Meaning |
|---|---|---|---|
| `WarGateWmmas` | -1 → derived `L / I` | `--war-gate-wmmas=N` | WMMAs a ds_load waits before overwriting a vgpr a WMMA read. Active only with `EnableESM2` + `EnableESM2TrackValuVsrc`. |
| `WmmaDToValuMinSlots` | 0 (off) | `--InsertCoexecHazardPass=N` (pass) | A VALU that reads or writes the D of an earlier XDL WMMA gets at least N co-execution slots (VALUs or `v_nop`s) in between, also when the WMMA's own window is smaller. The coexec rule of the pass inserts the slots behind the nearest WMMA only; this option also covers older ones. TensileLite sets 3 for `WmmaHiPrec` kernels, the most that their WMMAs need (8 on gfx1250-strict), and an override can only raise it there. |
| `ClusterBarrierRule3SignalLeadCycles` | -1 → heuristic | – | Cluster-barrier Rule 3 signal lead: 200 if the main loop's WMMA latency sum > 500, else 100. See [Insert cluster barrier pass](../developer/cluster-barrier.md). |
| `ReduceClusterBarrierPerLoop` | -1 → heuristic | – | `1`: first Rule 3 handshake of each enclosing loop, then another after each 2000 estimated cycles. Nearby HalfPLR / ExpandPointerSwap copies still share one handshake. `0`: every loop trigger handshakes. Unset turns on when the main loop's WMMA latency sum > 2500 and that sum / ds_load count >= 5. See [Insert cluster barrier pass](../developer/cluster-barrier.md). |
| *CLI only* `mergeBarrierThreshold` | unused | `--merge-barrier-threshold=N` | Parsed but ignored. `StinkyMergeBarrierPass` merges adjacent groups only when no matrix instruction is issued between them. |

## Arch defaults and hardware facts

| Source | Value (gfx1250) |
|---|---|
| `CDNA5Config` | `globalReadPerWmma = 1`, `tensorLoadWmmaSpace = 0`, `wmmaLatencyFallbackCycles = 8` (WMMA latency where a region has none), `warGateWmmas = 0` (derive) |
| `HWModel::lds` | `readQueueDepth = 16`, `readCreditLifetime = 72`, `readDrainLatency = 0` (dynamic), `wavesPerDsIssuePipe = 1` |

gfx1250v0 uses the same scheduling defaults.

## Pattern recipes

Every pattern still respects data readiness, WAR on in-flight WMMA sources,
barriers and the ds order lock, so the output follows the pattern wherever
dependences allow.

| Pattern | Options |
|---|---|
| Default: ds_loads spread evenly over the WMMAs | none |
| WMMA queue kept covered, refilled in batches of 4 | `WmmaQueueCoverCycles=32, WmmaBatchSize=4` |
| ds_loads as soon as they are ready and a credit is free | `DsSpread=0` |
| Fillers packed early instead of spread | `EvenSpreadFillers=false` |
| Free ds order | `LockDsReadOrder=false` |
