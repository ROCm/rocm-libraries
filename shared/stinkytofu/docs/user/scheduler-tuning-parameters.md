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
| `WmmaGapMsbBudget` | false | `--wmma-gap-msb-budget` | Cap the scheduled work between two WMMAs: at most `WmmaGapMaxInsts` (6) non-WMMA instructions and at most `WmmaGapMaxMsbSwitches` (3) VGPR MSB switches (`s_set_vgpr_msb`; the switch into the next WMMA is not counted). A non-WMMA pick that would break the cap issues the next ready WMMA instead. With no WMMA ready, or for a promoted pick, the cap is relaxed. Waits inserted after scheduling (`s_wait_*`, `s_nop`) are not counted. |
| `WmmaGapMaxInsts` | 6 | `--wmma-gap-max-insts=N` | The non-WMMA instruction cap of `WmmaGapMsbBudget`; only read when that is on. -1 (any negative value) = no instruction cap; only `WmmaGapMaxMsbSwitches` applies. |
| `WmmaGapMaxMsbSwitches` | 3 | `--wmma-gap-max-msb-switches=N` | The MSB-switch cap of `WmmaGapMsbBudget`; only read when that is on. 0 = no switch inside a gap beyond the one into the next WMMA. -1 (any negative value) = no switch cap; only `WmmaGapMaxInsts` applies. |

The queue model runs only with `WmmaQueueCoverCycles != 0`, which is the production default.
With 0, the schedule is the original single-window one. While it is on, a queue reset (the loop
header's first WMMA region, a region cut by an `s_barrier_wait`, a movable `s_barrier_wait`
issuing) puts ready WMMAs ahead of ds_loads and fillers until the queue depth is outstanding,
even when a ds_load's stage falls behind its even line. A ds_load whose stage has reached its
end (the last load its barrier waits for) is not held. The `DsSpread` stages that were held
count their batches from where the fill ended. Barriers, prefetches and `tensor_load_to_lds`
keep their own schedule, and the loop-head deferral wins.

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
| `DsSpread` | true | `--ds-spread` / `--no-ds-spread` | Pace the region's ds_loads by WMMA batch (`DsBatchWmmas` WMMAs). Each batch takes the region's even share `ceil(ds_loads / usable batches)`, where the WMMAs before a barrier that the barrier planned for its drain (its threshold is `N = last ds + drain`) are kept free for the last load to return; a barrier with no planned drain keeps `ceil(LDS credit lifetime / WMMA window)`. A sparse region therefore spreads its loads, a dense one gets a share above what the LDS rate fits (the credits throttle it), and a batch that began behind the even line takes `DsCatchUpPace` more. A stage whose loads were all held, by a late opening barrier or by the queue-reset fill, starts its batches where they were released. Nothing is held once the region's last WMMA has issued; a held ds_load never holds a WMMA. false = a ds_load issues as soon as it is ready and a credit is free (the credit queue is the only pacing). |
| `DsBatchWmmas` | 4 | `--ds-batch-wmmas=N` | WMMAs per ds_load pacing batch (independent of the queue refill batch `WmmaBatchSize`). |
| `DsReadCyclesPerLoad` | 6 (`stinkytofu-opt`: 0 = off) | `--ds-read-cycles-per-load=N` | LDS return rate: cycles per ds_load. Capped at the region's even spread (`WMMAs x WMMA latency / ds_loads`). Decides how long the stage's ds_loads take to issue: `ceil(ds_loads x N / WMMA window)` WMMA windows from the region start. The barrier is placed after the last of them; the gap from the last ds_load to the barrier is the drain already inside the barrier threshold. Replaces the old throttle latency T (one ds_load per `T / DsReadQueueDepth` cycles). Used only with `DsSpread`. |
| `DsCatchUpPace` | 2 | `--ds-catch-up-pace=N` | ds_loads a batch may take above the even share when it began behind the even line. 0 = no catching up. |
| `DsPlanIgnoresTensorBarrierPull` | false | – | When true, the DS spread plans a tensor-side barrier that `TensorBarrierPullWmmas` moved earlier as if it had not moved: the stage it opens starts at the unpulled window and no ds_load of it issues before that window, so the pulled WMMAs do not stretch that stage's batches and quotas and hold no ds_load. The stage then spreads over the span it has with no pull; the loads still go no earlier than the barrier issues, and the rest of the schedule moves with the barrier's real place. The barrier itself still issues at the pulled window, and the window it closes a stage at (its ds_loads must be drained by then) stays the pulled one. A stage whose opening barrier was not pulled is unchanged. Needs `DsSpread` and `TensorBarrierPullWmmas > 0`. |
| `DsTensorSideBatchWmmas` | 0 | – | WMMAs per ds_load pacing batch of the stage a tensor-side barrier opens (the barrier whose dest LDS token the ds_loads behind it read, where `s_wait_tensorcnt` lands), which runs from that barrier to the barrier that closes it or to the region end. It replaces `DsBatchWmmas` for that stage only, with the per-batch cap that fits the width. Alone it changes only the batch width and leaves `DsCatchUpSkipWmma` as configured; with `DsTensorSideBarrierDefaultPacing` it replaces that option's default batch of 4 and the skip still falls back to its default. Other stages, and the barrier-threshold prediction (which sizes the barrier window from `DsBatchWmmas`), keep the configured `DsBatchWmmas`. Needs `DsSpread`. 0 = off. |
| `DsCatchUpSkipWmma` | 0 | `--ds-catch-up-skip-wmma=N` | A ds_load does not issue in the N WMMA gaps after a gap that issued a ds_load when either of the two loads is in a batch that began behind the even line; it waits N more WMMAs, so catching up leaves at least N + 1 WMMAs between ds_load gaps (1: `d W W d`, 2: `d W W W d`). 0 = off. More loads of the same gap still go together. With no WMMA ready the load issues. Needs `DsSpread`. |
| `DsCatchUpSkipPastEnd` | false | `--ds-catch-up-skip-past-end` | `DsCatchUpSkipWmma` stops at the stage end: a load whose stage is past its last batch is late, not paced, and is never catching up. With this option such a load counts as catching up, so the skip keeps `N + 1` WMMAs between its ds_load gaps, and the loads that are due at the stage end wait for the skip too (the last loads before the barrier may issue later). With no WMMA queued they still issue. Needs `DsSpread` and `DsCatchUpSkipWmma` > 0. false = the skip ends with the stage. |
| `DsBorrowAsDeadline` | false | – | When true, the WMMAs `DsReadBarrierBorrowWmmas` moved a dscnt-side barrier later no longer count toward the pacing of the stage that barrier closes: its batches and per-batch quotas are those of the unborrowed stage (all of the borrow, `spacePull` included). They become a grace span ending at the borrowed barrier (less its drain), the deadline of the stage's last ds_load. Loads left past the paced batches keep the `DsCatchUpSkipWmma` skip until that deadline, whatever `DsCatchUpSkipPastEnd` says, and obey no skip from it on; `due` (the last-ds promotion) also moves to the deadline. A stage whose barrier was not borrowed is unchanged. Needs `DsSpread` and `DsReadBarrierBorrowWmmas > 0`. |
| `WarGateStrictFirst` | false | `--war-gate-strict-first` | The `WarGateWmmas` gate is lifted for a ds_load whose stage is behind its even line. With this option the first ds_load of a WMMA gap is not lifted that way: it waits until `WarGateWmmas` matrix ops have issued since the WMMA that read its dest register, i.e. it starts one window later when the gate is one WMMA longer. The ds_loads after it in the same gap keep the relief, and the region's last WMMA still lifts the gate. Only the pipe-op gate is affected; a dest still read by a queued WMMA holds the load regardless. Active only with `EnableESM2` + `EnableESM2TrackValuVsrc`. |
| `DsMaxLoadsPerGap` | -1 | `--ds-max-loads-per-gap=N` | The most ds_loads that issue between two WMMAs (one WMMA gap). A ds_load past the cap waits for the next WMMA, whatever the spread, the catch-up or the credits would allow; with no WMMA queued it still issues, so the cap never stalls the region. The ds_loads due at their stage end are held too. -1 (or any value <= 0) = no limit. Independent of `DsSpread`. |
| `DsSpreadProportional` | false | `--ds-spread-proportional` | A stage whose WMMA span is not a multiple of the batch width ends in a short batch (25 WMMAs in batches of 4: 6 batches of 4 and one of 1). By default every batch takes the same share of the stage's ds_loads, so that 1-WMMA batch is asked for a full share (6 of 43). With this option a batch takes a share in proportion to its WMMA width (43 loads over 25 WMMAs: 7 7 7 7 7 7 1). Spans that are a multiple of the batch width are unchanged. Mutually exclusive with `DsSpreadMergeTailBatch` (setting both is a fatal error). The barrier-threshold prediction (`DsBatchWmmas`) is not changed. Needs `DsSpread`. |
| `DsSpreadMergeTailBatch` | false | `--ds-spread-merge-tail-batch` | The short last batch of a stage joins the batch before it: `floor(span / batch)` batches, the last one wider (25 WMMAs in batches of 4: 6 batches, the last one 5 WMMAs wide, 43 loads as 8 7 7 7 7 7). Every batch still takes the same share. Spans that are a multiple of the batch width are unchanged. Mutually exclusive with `DsSpreadProportional`. Needs `DsSpread`. |
| `DsTensorSideBarrierDefaultPacing` | false | `--ds-tensor-side-barrier-default-pacing` | The ds_loads behind a tensor-side barrier (the barrier whose dest LDS token they read, where `s_wait_tensorcnt` lands) keep the default `DsBatchWmmas` (4) and `DsCatchUpSkipWmma` (0), whatever those are set to. The stage's batch width, its per-batch cap and its catch-up skip use the defaults; stages behind other barriers, and the barrier-threshold prediction (which sizes the barrier window from `DsBatchWmmas`), still use the configured values. `DsCatchUpPace` is not affected. Needs `DsSpread`. false = every stage uses the configured values. |
| `DsReadBarrierBorrowWmmas` | 0 | – | Moves only an exclusive dscnt-side barrier pair N WMMAs later, taking them from its window to the following tensor-side pair, which keeps its place (10 / 10 / 10 with N = 7: 17 / 3 / 10). At least one WMMA stays in that window, so the tensor_load still issues behind a WMMA. 0 = off. Unlike `DsReadBarrierDelayWmmas`, the tensor-side pair does not move. The `TensorLoadWmmaSpace` pull on the dscnt side (N/2 earlier) is undone first, since that pair cannot issue before its ds_loads drain. |
| `TensorBarrierPullWmmas` | 0 | `--tensor-barrier-pull-wmmas=N` | Moves only a tensor-side barrier pair N WMMAs earlier, so the last N WMMAs of the window from the preceding exclusive dscnt-side pair go behind it; the dscnt-side pair keeps its place (10 / 10 / 10 with N = 7: 10 / 3 / 17). At least one WMMA stays in that window. 0 = off. The mirror of `DsReadBarrierBorrowWmmas`; it applies after the borrow, to the window the borrow left. The prefetch lead and the wait-alu hold plan against the moved pair; the DS spread still raises it again (`stageAnchor`) if the ds_loads it must drain cannot finish by then. |
| `DsReadQueueDepth` | 0 → HW 16 | `--ds-read-queue-depth=N` | In-flight ds_load credits modeled for the LDS return queue. A credit lives `readCreditLifetime` cycles unless `DsReadCreditLifetimeB64` gives a 64-bit destination load its own lifetime. |
| `DsReadCreditLifetimeB64` | 0 (off) | `--ds-read-credit-lifetime-b64=N` | Lifetime of one in-flight `ds_load` whose destination payload is 64 bits. 0 keeps every load on `readCreditLifetime` (72 on gfx1250), the behavior before per-width lifetimes. The experimental gfx1250 value is 64. |
| `DsReadCreditLifetimeB32AsB64` | false | `--ds-read-credit-lifetime-b32-as-b64` | A `ds_load` with a 32-bit destination (`ds_load_b32`, including the MX scale loads) takes the `DsReadCreditLifetimeB64` lifetime too. b96 and b128 keep `readCreditLifetime`. No effect while `DsReadCreditLifetimeB64` is 0. false = only 64-bit destinations take it. |
| `DsReadDrainLatency` | 0 → dynamic | `--ds-read-drain-latency=N` | Barrier timing only: cycles a barrier waits for its ds_loads to return. 0 derives it from the matching loads. |
| `DsReadOrder` | -1 → `Ascending` (1) | `--ds-read-order=Name` | ds_load priority: 0 `ProgramOrder` (AABB), 1 `Ascending` (A0 B0 A1 B1), 2 `AscendingCache` (A0 B0 B1 A1). |
| `LockDsReadOrder` | true | – | ds_loads on the same memory token issue strictly in `DsReadOrder` priority. false = a ready lower-priority load may go first. |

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
| `TensorLoadWmmaSpace` | Pipeline (`-O` / Tensile): -1 → 6 when the main loop has WMMA and ds_load counts, else 0. That 6 was measured on the K>=1024 OOB winners (+1.66% geomean vs 0; worst slowdowns nvf4_r28 +4.7%, mxf4_r28 +3.5%, bbs_r20 +3.4%). It is applied to every non-degenerate main loop. Individual-pass `stinkytofu-opt` (no `-O`) does not run the policy: an absent flag leaves the `Types.hpp` value 0. Under `-O` the CLI flag is not forwarded into `ModuleOptions`. | `--tensor-load-wmma-space=N` | Extra WMMAs between exclusive after/before barrier groups: after-thresholds move N/2 WMMAs earlier, before-thresholds ceil(N/2) later. A resolved 0 is not applied: `CDNA5::tensorLoadWmmaSpace()` uses the value only when it is > 0 and otherwise uses `CDNA5Config::tensorLoadWmmaSpace` (0), so the thresholds stay unshifted. |
| `TensorLoadDsLoadGapCycles` | Pipeline: -1 → 64 whether or not the policy runs. Individual-pass `stinkytofu-opt` leaves the `Types.hpp` value 64 when the flag is absent. Under `-O` the CLI flag is not forwarded into `ModuleOptions`. | `--tensor-load-ds-load-gap-cycles=N` | Extra gap, in cycles, between an after-barrier and the before-side ds_loads on the gap-placement path. Rounded up to whole WMMAs. The value is clamped at 0, so an explicit 0 turns the extra gap off. |

Per WMMA window, at most `globalReadPerWmma` (arch default 1) tensor_loads issue while other work is ready; not a module option.

## Fillers and prefetches

| Module option | Default | CLI | Meaning |
|---|---|---|---|
| `EvenSpreadFillers` | true | – | Each WMMA is owed `ceil(fillers / WMMAs)` SALU/VALU fillers; a window closes once its quota is met. |
| `PrefetchLeadWmmas` | 25 (KernelWriter sets 4 without HalfPLR; 25 sub-byte A, else 40) | `--prefetch-lead-wmmas=N` | A global prefetch is held until N WMMAs before its tensor_load. Below 8 = single-stage grouping; 0 = off. |
| `PrefetchLeadMinStageWmmas` | 64 | `--prefetch-lead-min-stage-wmmas=N` | Blocks whose stages are shorter than N WMMAs run with no prefetch lead of 8 or more. A single-stage lead (below 8) is kept at any stage length. |
| `PrefetchLeadSpacingWmmas` | 0 | `--prefetch-lead-spacing-wmmas=N` | With a lead of 8 or more, the k-th prefetch of a group is held until `lead - k * N` WMMAs before its tensor_load instead of `lead - k * lead / n` (lead 37, N = 1, 4 prefetches: 37, 36, 35, 34). 0 = spread over the lead. No effect on a single-stage lead. |
| `WaitAluHoldStrictCount` | 2 (only with `EnableESM2`) | `--wait-alu-hold-strict-count=N` | A filler that would get an `s_wait_alu` of count ≤ N is held until the two windows before the next `s_barrier_wait`. < 0 = off. |
| `WaitAluHoldFirstWaitOnly` | false | `--wait-alu-hold-first-wait-only` | Anchors the `WaitAluHoldStrictCount` hold to the first `s_barrier_wait` after the filler became ready. A filler that would land in the two windows before that wait, and that the wait does not depend on, is held until the wait has issued and then goes after it. A filler the wait depends on stays in those two windows. false = the filler is held again for every later wait. |
| `WaitAluHoldWideWindows` | false | `--wait-alu-hold-wide-windows` | Widens the `WaitAluHoldStrictCount` hold from the two windows before the `s_barrier_wait` to six. false = two (default); true = six (superseded by `WaitAluHoldWindows` when that is > 0), so VALU fillers that would sit in the four windows before that wait move earlier. |
| `WaitAluHoldWindows` | 0 (unset) | `--wait-alu-hold-windows=N` | Number of WMMA windows before the `s_barrier_wait` at which a held `WaitAluHoldStrictCount` filler is released. N > 0 wins over `WaitAluHoldWideWindows`; 0 = unset, i.e. 2 (or 6 with `WaitAluHoldWideWindows`). A larger N releases the filler earlier; N = 2 is the default, N = 6 equals the wide setting. Only has an effect when `WaitAluHoldStrictCount` is active (needs `EnableESM2`). |
| `DsOneWaitAluPerWindow` | false | `--ds-one-wait-alu-per-window` | One WMMA window issues at most one `ds_load` that would be preceded by `s_wait_alu`. A later `ds_load` that would also need one waits until the next WMMA. A `ds_load` that needs no wait still issues. With no WMMA left, the held `ds_load` issues anyway. |

## Hazards and barriers

| Module option | Default | CLI | Meaning |
|---|---|---|---|
| `WarGateWmmas` | -1 → derived `L / I` | `--war-gate-wmmas=N` | WMMAs a ds_load waits before overwriting a vgpr a WMMA read. Active only with `EnableESM2` + `EnableESM2TrackValuVsrc`. |
| `ClusterBarrierRule3SignalLeadCycles` | -1 → heuristic | – | Cluster-barrier Rule 3 signal lead: 200 if the main loop's WMMA latency sum > 500, else 100. See [Insert cluster barrier pass](../developer/cluster-barrier.md). |
| `ReduceClusterBarrierPerLoop` | -1 → heuristic | – | `1`: first Rule 3 handshake of each enclosing loop, then another after each 2000 estimated cycles. Nearby HalfPLR / ExpandPointerSwap copies still share one handshake. `0`: every loop trigger handshakes. Unset turns on when the main loop's WMMA latency sum > 2500 and that sum / ds_load count >= 5. See [Insert cluster barrier pass](../developer/cluster-barrier.md). |
| `ClusterBarrierSignalCmpLead` | false | – | When true, the WaveIdx `s_cmp` of a gated cluster signal is placed immediately after a matrix instruction so that up to two WMMAs sit between it and the anchor, in the same segment; `s_cbranch` / `s_barrier_signal -3` / skip label stay at the original anchor. A nearer WMMA is used when the further span touches SCC, and the contiguous gate remains when none is safe. See [Insert cluster barrier pass](../developer/cluster-barrier.md). |
| `ClusterBarrierSignalCleanWindow` | false | – | When true, a Rule 3 gated cluster signal (`s_cbranch` / `s_barrier_signal -3` / skip label) moves in front of the nearest matrix instruction whose window holds nothing else, so the WMMA before it issues only the signal (plus any `s_set_vgpr_msb`). Searches up to four WMMA windows either way from the cycle-lead anchor, in the same segment, ahead of the wait and where SCC is dead; the earlier spot wins a tie, and the anchor stays put when none qualifies. Moving later shortens the signal lead. The WaveIdx `s_cmp` follows `ClusterBarrierSignalCmpLead` from the moved anchor. See [Insert cluster barrier pass](../developer/cluster-barrier.md). |
| *CLI only* `mergeBarrierThreshold` | unused | `--merge-barrier-threshold=N` | Parsed but ignored. `StinkyMergeBarrierPass` merges adjacent groups only when no matrix instruction is issued between them. |

## Arch defaults and hardware facts

| Source | Value (gfx1250) |
|---|---|
| `CDNA5Config` | `globalReadPerWmma = 1`, `tensorLoadWmmaSpace = 0`, `wmmaLatencyFallbackCycles = 8` (WMMA latency where a region has none), `warGateWmmas = 0` (derive) |
| `HWModel::lds` | `readQueueDepth = 16`, `readCreditLifetime = 72`, `readCreditLifetimeB64 = 64` (experimental, applied only when `DsReadCreditLifetimeB64` is set), `readDrainLatency = 0` (dynamic), `wavesPerDsIssuePipe = 1` |

gfx1250v0 uses the same scheduling defaults.

## Pattern recipes

Every pattern still respects data readiness, WAR on in-flight WMMA sources,
barriers and the ds order lock, so the output follows the pattern wherever
dependences allow.

| Pattern | Options |
|---|---|
| Default: ds_loads spread evenly over the WMMAs | none |
| WMMA queue kept covered, refilled in batches of 4 | `WmmaQueueCoverCycles=32, WmmaBatchSize=4` |
| ds_loads as soon as they are ready and a credit is free | `DsSpread=false` |
| Fillers packed early instead of spread | `EvenSpreadFillers=false` |
| Free ds order | `LockDsReadOrder=false` |
