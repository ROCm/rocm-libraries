# The tier-0 score

The cycles per main-loop trip, per wave, that tier 0 ranks candidates by. Code:
`search._tier0`, `perf.orderCore`, `perf.sideCost`.

```text
overlap = max(C_wmma, C_lds) + exposed_A + exposed_B + tdm + tdmExposed + tripOverhead
bound   = max(landing + tdmTripSync + tdmBarrierCycles × (loads − 1),
              memory + tdmTripSync / regions)
score   = max(overlap, bound)
```

Candidates with the same score rank on `overlap` first.

| Term | How it is computed |
|---|---|
| `C_wmma` | WMMAs per trip × `wmmaCycles` (8 for MXF8 16×16×128) |
| `C_lds` | ds_loads per trip × `dsCyclesPerLoad` (6) |
| `exposed_A`, `exposed_B` | the ds_load latency each side leaves exposed; see [exposed ds_load latency](#exposed-ds_load-latency) |
| `loads` | tensor loads per wave per trip (`perf.tensorLoads`): one per storage region of each descriptor set |
| `tdm` | `loads` × `tdmIssueCycles` (40) + `tdmBarrierCycles` (90) × (`loads` − 1); see [what a split costs](#what-a-split-costs) |
| `tdmExposed` | `perf.tdmExposed`: the larger of the copies rule, `tdmLatency` (800) for a one-copy body, else `max(0, tdmLatency − max(C_wmma, C_lds, bound))`, and the [legal-window](#the-legal-tensor-load-window) shortfall |
| `tripOverhead` | 17: loop branch, barrier signal/wait, waitcnts |
| `landing` | `perf.tdmLandingLatency`: `max(tdmRowCycles × rows, bytes / tdmBytesPerCycle)` for one trip's tensor loads, plus the bytes a split that cuts the contiguous axis moves again at `tdmSplitBytesPerCycle` (200); see [splits](#splits-that-cut-the-contiguous-axis) |
| `bound` | the larger of `perf.tdmTripBound`, `landing` + `tdmTripSync` (140) + `tdmBarrierCycles` × (`loads` − 1), the shortest trip the tensor loads and their barriers allow, and `perf.memoryTripBound` |
| `memory` | `perf.memoryTripCycles`, with the benchmark's problem sizes: the trip's tiles at the chip's rates, the cache's (`l2BytesPerCycle`, 13200) on every tile the running workgroups ask for and DRAM's (`dramBytesPerCycle`, 8900) on the tiles that differ among them |

`C_wmma` and `C_lds` depend on the loop order only; the register choice changes the exposure,
the steady-body copies and the VGPRs.

- **ds_loads per trip** (`orderCore`): per side, resident tiles × ds_loads per tile, plus
  resident tiles / 2 for the MX scales.
- **copies** is the LCM of the two sides' copies; a side's copies are `VA / gcd(VA, positions)`,
  or 1 under CLR.

Ties go to the lower `overlap`, then fewer units loaded per trip (each pays the latency), then
fewer copies, then the canonical order (`Tier0.rank`). VGPRs are not ranked: within the budget
more of them buy no speed.

## Worked example: the tuned MXF8 kernel

`LoopOrder` `KKNMNM`, one trip `[Ki 2, No 2, Mo 2, Ni 5, Mi 4]`:

- `C_wmma` = 160 WMMAs × 8 = 1280.
- `C_lds` = 162 loads × 6 = 972: A 16 tiles × 4 plus B 20 tiles × 4 is 144 loads, plus 8 + 10 = 18
  scale loads.
- `exposed_A` = `exposed_B` = 0 (A PLR 2 / VA 3, B PLR 1 / VA 2; see [below](#exposed-ds_load-latency)).
- `tdm` = 2 tensor loads per wave (A with MXSA, B with MXSB) × 40, plus 90 for the second
  load's barriers = 170.
- `tdmExposed` = 0: the body has 3 copies, and one trip of at least 1497 cycles covers the 800.
  The legal windows, 180 WMMAs for A and 200 for B less their 127- and 135-cycle read returns,
  cover the 1267 cycles 576 rows take to land.

```text
overlap = max(1280, 972) + 0 + 0 + 170 + 0 + 17 = 1467
bound   = 1267 + 140 + 90 = 1497
score   = max(1467, 1497) = 1497
```

The trip is bound by its tensor loads and their barriers, which every candidate of the split pair
shares, so the candidates rank on the overlap.  The only register choices that change it are the
ones that expose latency; A with PLR 1 / VA 2 exposes 560 and scores 2027.  A with CLR 1 / VA 4
exposes nothing but makes a one-copy body, so its overlap is 1467 + 800 = 2267.

## Exposed ds_load latency

Code: `perf.NestWalk.uses`, `perf.NestWalk.distances`, `perf.NestWalk.exposure`, `perf.sideCost`.
Per operand side and register choice (PLR, CLR, VG, VA):

1. **First and last use** (`NestWalk.uses`). One trip is every point of the ordered axes,
   outermost first, one WMMA each. A unit is one value of the operand's axes outside the unit,
   plus which of the `VG` sub-units it falls in; the walk records the first and last WMMA that
   reads it. A unit the walk comes back to spans both reads and costs no second load.
2. **Load-to-use distance** (`NestWalk.distances`), over the third of three trips laid end to
   end, where the ring is in steady state:

   ```text
   steps    = PLR                    if CLR (resident operand)
            = min(PLR, VA − 1)       otherwise
   issued   = first(g − steps)       the PLR read-ahead
   free     = last(g − VA) + 1       the slot's previous owner is done (write-after-read)
   if free > first(g): refuse        the ring would read the wrong tile (WRONG SOURCE)
   distance = first(g) − max(issued, free)
   ```

3. **The latency a load hides**: `max(dsEffectiveLatency, drainLatency(...))`, where
   `drainLatency` mirrors StinkyTofu's `computeDynamicDrainLatency` for one burst of the unit's
   ds_loads. `dsEffectiveLatency` (300) is fitted; it prices a load under the steady loop's
   whole traffic, far above the per-instruction 56.
4. **Exposure** (`NestWalk.exposure`): one in-order clock over three trips. A position lasts
   `max(C_wmma, C_lds, bound) / WMMAs` cycles plus every wait before it, and a unit's first
   WMMA waits `max(0, issueTime + latency − firstUseTime)`. A load issued before an earlier
   unit's wait keeps draining through it, so a burst of short refills pays about one latency:
   `KNNMM` with A at PLR 3 / VA 4 exposes `2 × (300 − 48) = 504` a trip, not `8 × 252`, and
   ATT measured about 590.

On the tuned kernel A (PLR 2, VA 3) gets distances [80, 40, 80, 40]: on its second and fourth
units the slot frees later than PLR would issue the load, so write-after-read, not PLR, sets the
distance. B (PLR 1, VA 2) gets 40 for each. At 8 cycles a WMMA both cover 300, so both expose 0;
A at PLR 1 / VA 2 has distances of 20 and exposes 4 × (300 − 160) = 560.

Not modelled: queueing beyond the one constant; A and B delaying each other (their waits are
summed, and they do not share the LDS return queue); the MX scale loads, which count only in
`C_lds`. Exposure is all or nothing: with distances of 40 and 80 WMMAs any latency up to 320
gives 0, which is why many candidates tie at the floor.

## The legal tensor-load window

In an LDS ring of `NumLdsBlk` buffers (`LDSBufferA/B` when set; `perf.ldsDepth`) the tensor
load of K chunk c overwrites chunk c − depth. `NestWalk.tdmWindow` finds both ends from the nest
walk and the side's PLR and ring:

- **The earliest legal issue:** once the last ds_load of chunk c − depth has returned and every
  wave has passed the barrier (write-after-read). The return is StinkyTofu's drain of the
  side's last unit (`perf.drainLatency`, its `computeDynamicDrainLatency`): the load's latency,
  one issue slot per wave (clamped to 1..4) for each load ahead in the 16-deep return queue, past
  the queue `waves / dsThroughput` a load, capped at `dsMaxDrain` (ds_load_b128: 56, 2 a cycle,
  255). Then `barrierSignalToWait` (11). The tuned kernel's A returns in 127 and B in 135.
- **The latest legal need:** the first ds_load of chunk c (read-after-write).
- **The latency between:** the hardware's issue-to-landing time, `landing`
  (`perf.tdmLandingLatency`; 1267 for 256 + 320 rows, see
  [splits](#splits-that-cut-the-contiguous-axis)). The copies rule keeps the calibrated
  `tdmLatency`, timed from GIR's load position.

PLR moves both ends alike, since it pulls a chunk's last read earlier as well as its first, so it
does not shorten the window. On the tuned nest A has 220 WMMAs at PLR 0, 4 and 8, and 180 at
PLR 2 in a three-buffer ring, whose refills wait for their slots. Each LDS buffer adds a trip.
Which trip issues the load (`PrefetchGlobalRead`) is the schedule's choice and does not bound
the window.

Positions are WMMAs, priced at the trip's cycles per position,
`max(C_wmma, C_lds, landing) / WMMAs`: a trip the tensor loads bound runs at `landing`, and
its windows stretch with it, so they cover the landing and the bound alone charges the stall.
`perf.tdmWindowExposed` runs both operands' loads, issued and needed at those edges, through one
in-order clock. A load that lands during the other's wait costs nothing more. A side choice's
window counts toward pruning only where its shortfall exceeds the least the copies rule charges.

This is the most cover the parameters allow, not the cover the schedule gives. StinkyTofu can
only shorten it: in the MXF8 8×10 top 50 it took 14 kernels below the latency the parameters
cover. `tdmExposed` charges the larger of
this and the copies rule.

### Measured on gfx1250 (2026-11-24)

**Landing latency follows rows, not bytes.** ATT of 13 kernels (release of a stalled
`s_wait_tensorcnt` minus the issue of the load it retires, steady loop, one card):

| Kernel | Rows a trip | Bytes a trip | Landing (median) |
|---|---|---|---|
| MXF8 / BF16 128×128 | 256 | 66 / 32 KB | 590–628 |
| BF16 256×256 | 512 | 64 KB | 985 |
| F8 K128 / MXF8 K256 256×320 | 576 | 72 / 148 KB | 1207–1337 |

Twice the bytes in the same rows land in the same time. One workgroup of 4 waves runs on each
CU in all of them, and 64 to 5120 workgroups (problem sizes 1024×1280 to 8192×10240) move it by
under 40 cycles, so it is not occupancy or contention across the GPU. A fit through the origin
is within 65 cycles of all but BF16 256×256 (−146).

**The bound holds where it charges.** Only F8 16×16×64 8×10 has a window shorter than its
landing: a two-buffer ring gives one 857-cycle trip against 1267, and tier 0 now charges its
fastest kernels about 400 (857 → 1259–1267). The hardware agrees: those kernels run 1093–1165
cycles a trip, and `s_wait_tensorcnt` plus the barrier waves queue behind it stall 370–456 a
trip. The variants the window does not charge stall about 3 cycles a trip on `tensorcnt`
(BF16 8×8, MXF8 4×4).

Against the measured kernels, with all register choices scored (no pruning):

| Variant | Changed | Largest increase | Best score | Top-50 overlap | Spearman before → after (pick) |
|---|---|---|---|---|---|
| MXF8 16×16×128 8×10 | 83836 of 112590 | +108 | 1377 | 15 | +0.27 → +0.26 (fastest both) |
| F8 16×16×128 8×10 | 129078 of 170317 | +108 | 1337 | 37 | not re-measured |
| MXF8 4×4 | 0 | 0 | 897 | 50 | −0.08 → −0.08 |
| BF16 4×4 | 0 | 0 | 857 | 50 | +0.92 → +0.92 |
| F8 16×16×64 8×10 | 737703 of 813778 | +1224 | 857 → 1127 | 9 | +0.53 → +0.36 (100% → 97%) |
| BF16 8×8 | 1068726 of 1210044 | +299 | 1081 | 50 | +0.80 → +0.81 |

(MXF8 8×10 against the 50 kernels of the ATT study; the rest against 20–32 kernels each,
measured twice.) On F8 K64 every candidate starves, and the 14 fastest score within 8 cycles of
each other (1259 or 1267) while measuring within 4%: the window is right about the stall but
its 8-cycle differences only reorder near-ties. The first version of the window, timed with
`tdmLatency` (800) and a 300-cycle read return, overcharged the 4×4 tiles, whose loads land in
about 600; it took BF16 4×4 from +0.92 to +0.17. The table in the next section predates the
window.

A split side (`TDMSplitA/B`) has one window per storage region (`NestWalk.tdmWindows`): region
r of chunk c overwrites only region r of chunk c − depth, so its load may issue once that
region's last read has returned and must land by that region's first read.  With A split along M
on the tuned nest each half has 240 WMMAs where the side as a whole has 180.  The regions' loads
leave the TDM in the order they may issue, and the k-th of n waits k/n of the landing
(`perf.regionWindows`).  Unsplit, the one region is the side's window with all of it.

Not modelled: the MX scales a fused load (`TDMFuse`) carries, whose reads tier 0 does not
place.

## What a split costs

Measured on gfx1250 (2026-12-02, one card): 77 split/unsplit twins, the
search's best candidates of each split pair and the same order and registers with the split
removed, in F8 TN at DepthU 512 and 256, MXF8 TN at DepthU 512 and 256 (`LDSSegmentInterleave`
0 and 1), F8 NT (128×128 tiles, 2048×2048×65536) and the MXF8 8×10 tile (4096×5120×65536).
Every kernel was validated in full; the four MXF8 DepthU-512 DepthU-split kernels that fail
(`VectorWidth` 4, `LDSSegmentInterleave` 0) are left out.  Per trip, at 1.77 GHz:

| Split | F8 TN DU512 | F8 TN DU256 | MXF8 TN DU512 / DU256 | F8 NT | MXF8 8×10 |
|---|---|---|---|---|---|
| one operand, strided axis | +140–210 | +57–90 | +196–209 / −2–29 | +0–230 | +61–153 |
| both, strided axis | +106–136 | +12–14 | +83–104 / +73–78 | ≈ 0 | +130–208 |
| one operand, contiguous axis | +355 | +317–346 | (fails) / +264–303 | +400 | (refused) |
| both, contiguous axis | +620–925 | +535–577 | (fails) / +433–497 | +1150 | (refused) |

- **Barriers.** Every tensor load a wave issues brings two workgroup barriers (its
  write-after-read and read-after-write fences) and, in the medium `ClusterDim` 4×4 kernels,
  about one cluster barrier: in the emitted steady loops F8 `TDMFuse` 0 goes from 1 load and
  2 + 1 barriers a trip unsplit to 2 and 4 + 2 with any split, the 8×10 kernel from 2 loads to 3
  and 4.  A split along the strided axis moves nothing more yet adds about 100 cycles a trip per
  extra load.  `tdmBarrierCycles` (90) charges it on both the WMMA and the TDM side.
- **The trip bound.** An unsplit TDM-bound trip runs above its landing by the barrier chain it
  waits through: F8 TN DU512 1340–1370 cycles against a 1092 landing, DU256 about 770 against
  563.  `tdmTripSync` (140) adds it to the bound, so a TDM-bound trip pays the barriers too:
  before, the issue sat in the overlap under the landing, and a strided split cost nothing.
- **The copies rule** subtracts the bounded trip, not the WMMA core: a trip the tensor loads
  stretch covers the latency as well.  On the DU256 kernels the old rule charged 416 cycles the
  trips did not show.

Fitted with `tdmSplitBytesPerCycle` (next section) to these twins, the split/unsplit slowdown is
right within 0.062 on average (0.189 before), the per-trip error is 161 cycles RMS (337), and the
runs rank at a mean Spearman +0.78 (+0.53: F8 TN DU256 +0.54 → +0.88, DU512 +0.47 → +0.79, MXF8
TN DU512 −0.24 → +0.74, F8 NT +0.64 → +0.75, 8×10 +0.41 → +0.61), worst pick 93% (86%).  On
five independent sets ranked across all their split pairs (F8 NN and TT, F8 NT and TN at
`TDMFuse` 1, MXF8 TN at `TDMFuse` 1; 66 kernels, all valid) the mean Spearman goes from +0.38 to
+0.42 (TT +0.61 → +0.78, NN +0.50 → +0.57) and the picks do not change.

**Not modelled: a split that wins.** Splitting only strided axes can beat the unsplit kernel:
F8 NN with A split along DepthU (A is M-contiguous) runs 1730 cycles a trip against 1870–1893
unsplit, F8 TT with A on M and B on DepthU 1747 against 1858–1916.  Those unsplit trips wait 460
cycles past their landing; a split lets one region's reads start while the other lands.  The
region windows widen, but in these TDM-bound trips the stretched windows cover the landing either
way, so they move no measured kernel.  Bounding the trip by each region's load chain,
`max_r (ret + X + share × landing) × WMMAs / window`, orders the twins of one split pair right
(F8 TT 2,2: 1196 → 2142 against 1465 → 3157 measured), but the constants that fit one measured set
took the other from +0.76 to +0.13, so it is not in the score.

## Splits that cut the contiguous axis

`perf.tdmTransfer` counts what a trip's tensor loads move. An operand's **rows** are its strided
extent: the macro tile when K is contiguous (TLU 0), DepthU when M/N is (TLU 1). `landing`
(`perf.tdmLandingLatency`) is `max(2.2 × rows, bytes / 120)` for the unsplit transfer.  A split
that cuts the contiguous axis (`TDMSplit.split_packs_lds`: a DepthU split of a TLU-0 operand, a
macro-tile split of a TLU-1 one) loads each region's half-rows separately, and on gfx1250 that
costs about another pass over the operand's bytes, at `tdmSplitBytesPerCycle` (200), on top of
it; a split of the strided axis moves nothing more.  Until 2026-12-02 the split doubled the rows
and the bytes inside the max instead, which over-charged long rows (F8 TN DU512 ×1.50 against
×1.26 measured), F8 NT's 128-byte rows (×1.50 against ×1.19), and hid DU256's (×1.04 against
×1.41) under the overlap.

**The cache line is not the cost.** A half-row that cuts a 256-byte line rereads the line: on F8
TN DU256 (256-byte rows) GL2C requests go from 8.55M to 10.65M with A split and 12.75M with both,
one more per row, all hits; sectors, misses and DRAM reads do not change.  At DU512 the halves
stay on line boundaries and the requests do not change at all.  Yet the split costs the same
cycles a trip at both widths (+330 against +366 one, +634 against +642 both): the TDM's time
follows the extra pass, not the extra requests, so there is no cache-line term.

The 2026-11-25 measurements below predate this and the trip bound.

The bound ties every candidate of an F8 NT fork at 2253, so ties rank on `overlap`, the score
without the bound. The windows price their positions at the bounded trip. Priced at the
WMMA core instead (857 cycles against a 2253 landing), every unsplit NN/TT/NT kernel looked
starved by an amount that follows window length, not speed, and the F8 NT pick fell to 58–86%
of the fastest.

Measured on gfx1250 (2026-11-25, one card):

- **Rows rank the splits.** Over the 36 F8 split classes (4 layouts × 9 split pairs) rows a trip
  rank the measured PF at Spearman −0.80; adding L2 requests barely moves it. ATT on TN twins:
  unsplit trips 1372 cycles against a 1240 landing (TDM-bound), one DepthU split about 1870, both
  2201. The model gives 1092 (the bound under the WMMA core), 1638 and 2185.
- **Not L2.** GL2C request counts are unchanged by a TN DepthU split: each 512-byte row splits
  on a 256-byte line boundary, so the halves issue the same 256-byte requests. Padding the
  leading dimension by 256 bytes runs like the power-of-two size (no channel conflict); by 128
  bytes, misaligning the rows, it slows every kernel, an NT macro-tile split most.
- **Not the guards.** The split kernels guard each half's `tensorcnt` and ds waits separately in
  only some schedules, and where they do the window between the two waits is small: separate
  guards recover a few percent, not the 20-40% the split costs.

Measured on the medium yamls (F8 128×128×512 and MXF8 128×128×256, 2048×2048×65536,
validated only, one card): the candidates the old and new searches rank, measured 2026-11-25 and
2026-11-27 (five anchor kernels drift under 0.5% between the days), scored from their terms:

| Set | Kernels | Spearman old → new | Best fork winner, old → new (% of fastest) |
|---|---|---|---|
| F8 TN | 152 | −0.56 → −0.82 | 95.3 → 94.9 |
| F8 NN | 138 | −0.54 → −0.75 | 95.3 → 95.4 |
| F8 TT | 136 | −0.52 → −0.74 | 97.1 → 97.1 |
| F8 NT | 151 | −0.56 → −0.73 | 100.0 → 100.0 |
| MXF8 TN | 103 | −0.25 → −0.44 | 93.6 → 93.6 |

The gain is all between split pairs: a split that cuts the contiguous axis now ranks below the
unsplit kernels it measures below. Inside one split pair the bound is the same for every
kernel, so the order is the old one, and so are the picks. MXF8 splits that cut the contiguous
axis measure 60–80% of the fastest while the landing charges them about 10%: the TN-calibrated
rates under-price MXF8's split loads.

On the variants of the table above, every kernel is unsplit and below the bound only where it
already tied at the best score (12 of 20 on BF16 8×8 and on F8 K64), so their Spearman and
picks do not move. The MX scales (about 3% of an MXF8 trip's bytes) are not counted.

## Why a one-copy body pays the whole tensor-load latency

`StinkyWaitCntInsertionPass` sets the `s_wait_tensorcnt` depth on the scheduled loop.  A one-copy
steady body waits for `tensorcnt 0` every trip, 0.04 to 1.0 trips (median about 0.3) after the
load it retires issued; a multi-copy body keeps each load in flight 1.0 to 1.25 trips.  On 6
variants measured twice on one gfx1250 card (2026-11-19, 4096×5120×65536, 14-24 kernels each,
the faster of the two runs kept), one-copy kernels run at a median 70-79% of the variant's best
and multi-copy ones at 87-96%, on every 8×10 / 8×8 wave tile:

| Variant (wave tile, DepthU) | Tier 0 before | Tier 0 now |
|---|---|---|
| MXF8 16×16×128 8×10, 256 | +0.46 | +0.52 |
| F8 16×16×128 8×10, 256 | +0.82 | +0.81 |
| MXF8 16×16×128 4×4, 256 | +0.78 | +0.78 |
| F8 16×16×64 8×10, 128 | −0.04 | +0.34 |
| BF16 16×16×32 8×8, 64 | −0.31 | +0.62 |
| BF16 16×16×32 4×4, 64 | −0.56 | −0.63 |

(Spearman against GFLOPS within each variant.)  The 4×4 tiles' trips (256 cycles) are far
shorter than the load latency, so every body drains whatever its copies.  The term still
charges a one-copy body `tdmLatency` and a multi-copy one `tdmLatency − 256`, 800 against 544,
and on BF16 4×4 that is backwards: the one-copy kernels with both operands resident (CLR 1)
measured 0.97 PF on 2026-11-20, against 0.79 for every multi-copy kernel tied at the best
score.  They score 1201 against 997, 20% above the best, so a tuning set drawn near the best
score never holds them.  The term should not charge a short trip's one-copy body more
than its multi-copy body; that change is not made yet.  BF16 4×4's slowest kernels also hold all of A
and B's next-trip ds_loads in registers past v255 and switch `s_set_vgpr_msb` inside the WMMA
chain, which no tier models.  The 40-kernel MXF8 calibration set (all but one multi-copy)
stays at +0.51.
