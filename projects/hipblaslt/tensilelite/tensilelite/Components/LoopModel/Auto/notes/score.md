# How the LoopModel tier-0 score works

This is a plain-language guide to the score that `LoopModelAutoSelect` uses to rank candidate
kernels. It assumes no prior knowledge of the feature. It explains the model, where the code is,
and where the model is still guesswork.

## 1. What the score is for

`LoopModelAutoSelect` has to choose among many possible kernels. Each choice is a loop order, a
set of register rings, and a TDM split. Building and benchmarking every candidate would take
far too long, so the search first gives each candidate a **score** that is an estimate of its
speed. The score is computed from the loop's structure alone. Nothing is compiled and nothing
runs on the GPU.

The score is **cycles per trip, per wave**. A trip is one pass of the main loop, and a wave is
one group of threads that runs together on the GPU. Lower is faster. The score is used to rank
candidates, so it only has to order them correctly, not predict their exact speed.

## 2. Terms used below

| Term | Meaning |
|---|---|
| **Trip** | One pass of the steady main loop. It covers `DepthU` of the K dimension. |
| **WMMA** | The matrix-multiply instruction. A trip runs a fixed number of them, for example 160 in the tuned MXF8 kernel. |
| **ds_load** | An instruction that reads data from LDS (on-chip shared memory) into registers. |
| **Tensor load (TDM)** | A hardware-driven copy from global memory into LDS, issued with `tensor_load_to_lds`. |
| **Tile** | One WMMA input fragment of an operand. |
| **Prefetch unit** | The group of tiles that one load fills together. |
| **Ring** | The set of register slots an operand rotates through. Each slot holds one prefetch unit. |
| **VgprAlloc (VA)** | How many slots a ring has. |
| **PrefetchLocalRead (PLR)** | How many units ahead of their use the `ds_load`s are issued. |
| **VgprGroup (VG)** | How many sub-units each prefetch unit is split into. More sub-units means smaller, more numerous slots. |
| **ClusterLocalRead = 1 (CLR 1)** | Keep all of an operand's tiles for the trip in registers and reload them every trip. |
| **Copies** | How many trips the loop body must be unrolled into before every ring is back at its starting slot. One copy means the body is one trip. |
| **Split (TDMSplitA/B)** | Cut an operand's tensor load into regions. |
| **Latency** | The time from issuing a load until its data can be read. |

## 3. The formula

```text
overlap = max(C_wmma, C_lds)          the busier of the matrix and LDS queues
        + exposed_A + exposed_B       waiting on ds_loads that were not issued early enough
        + tdm                         cost of issuing the tensor loads and their barriers
        + tdmExposed                  tensor-load latency the trip cannot hide
        + handshakes × 35             cluster handshakes (only with cluster barriers)
        + 17                          loop branch, barrier, and waitcnt overhead

bound   = max( landing + 140 + 90 × (loads − 1),     the TDM's fastest possible trip
               memory + 140 / regions )               the memory system's fastest possible trip

score   = max(overlap, bound)
```

In plain words:

- **overlap** is the time the trip takes if the hardware runs everything in parallel, plus the
  stalls that could not be hidden.
- **bound** is the fastest the trip could possibly run, given how long the tensor loads and the
  memory traffic take. No amount of clever scheduling gets under it.
- **score** is whichever is larger. A candidate that is bound by its tensor loads cannot be
  made faster by changing its registers, so those candidates tie on the score.

## 4. Each term

### C_wmma: matrix-queue time

```text
C_wmma = WMMAs per trip × cycles per WMMA
```

Each WMMA takes 8 cycles for the 16×16×128 shape, and 4 cycles for 16×16×64. This depends only
on the loop order.

### C_lds: LDS-queue time

```text
C_lds = ds_loads per trip × 6
```

The 6 is the cycles one `ds_load` occupies the LDS return path. It is per load, not per trip.
The count is the number of tiles each operand reads per trip, times the number of `ds_load`s
each tile needs. MX scales add a little more. This also depends only on the loop order.

`overlap` starts from `max(C_wmma, C_lds)`, because the matrix and LDS queues run at the same
time. Whichever one is busier sets the floor.

### exposed: waiting on ds_loads

This is the most involved term. A `ds_load` takes about 300 cycles to return (the calibrated
`dsEffectiveLatency`). If the data is needed before that, the matrix unit waits.

A load can be issued only when two things are true:

1. **The PLR says it may issue.** With PLR `p`, a load issues `p` units before its first use.
2. **Its slot is free.** The slot's previous contents must have been read for the last time.
   A load cannot overwrite data a WMMA is still reading. This is called write-after-read.

The earliest issue time is the later of those two. The gap between issue and first use is the
**distance**, counted in WMMAs. Roughly, if the distance times the cycles per WMMA is at least
300, the data arrives in time and the wait is zero. The full count also includes waits that
happened earlier in the trip.

To count the total wait, the code simulates the trip in order over three trips and keeps the
last one, so the ring is in steady state. Two details matter:

- A burst of loads that are all slightly late stalls the unit once, not once per load. The
  first wait lets the others keep arriving in the background.
- A ring that is too small for the walk is refused outright. Its loads would overwrite data
  still in use, which is the "wrong source" error StinkyTofu's checks would also catch.

### tdm: cost of issuing the tensor loads

```text
tdm = loads × 40 + 90 × (loads − 1)
```

Each tensor load costs 40 cycles to issue, because it sets up a descriptor with about 70 scalar
instructions. Each load after the first also brings two workgroup barriers and sometimes a
cluster barrier, which cost 90 cycles. The tuned kernel has two loads, so `tdm` is 170.

### tdmExposed: tensor-load latency the trip cannot hide

The tensor load takes about 800 cycles from issue to data in LDS. The trip hides it only if the
loop body is long enough, and the rule depends on how many copies the body has:

- **One copy**: the body waits for the tensor load to finish every trip, so the full 800 cycles
  are charged.
- **Two or more copies**: the body keeps loads in flight across trips, so the charge is
  `max(0, 800 − max(C_wmma, C_lds, bound))`.

The result is at least the **window shortfall**. Each operand's tensor load must be issued after
the LDS buffer it overwrites has been read, and must land before the first read of its new data.
The span between those two points is the legal window. If the hardware's landing time is longer
than the window, the difference is exposed. The model uses the widest window the parameters
allow. The real schedule can only make it narrower.

### handshakes and tripOverhead

`handshakes × 35` is the cost of cluster handshakes (`s_barrier` signal and wait). It applies
only to kernels with cluster barriers. By default each tensor load counts as one handshake.
The code can also credit StinkyTofu's reduced cadence, but that option is off because
measurements did not support it. The `17` covers the loop branch, the barrier, and waitcnts.

### bound: the fastest the trip can run

**Landing** is how long the TDM takes to move one trip's tensor loads into LDS:

```text
landing = max(2.2 × rows, bytes / 120)  +  extra cost of a split that cuts the contiguous axis
```

`rows` is the number of contiguous runs the loads walk. `bytes` is the total data moved. When the
data is moved in few, long rows, the bytes term dominates. A split that cuts the contiguous axis
moves about one more pass over the operand's bytes, at 200 bytes per cycle.

The TDM bound adds the barrier chain every trip waits through: 140 cycles, plus 90 for each
tensor load beyond the first.

The **memory bound** is how long the tiles take to reach the running workgroups. It assumes a
full square grid with one workgroup per CU on 256 CUs. Every tile a workgroup asks for passes
through the L2 cache at 13,200 bytes per cycle. Tiles that differ between workgroups also come
from DRAM at 8,900 bytes per cycle. The slower of the two sets the bound.

## 5. Worked example: the tuned MXF8 kernel

Loop order `KKNMNM`, with one trip of `[Ki 2, No 2, Mo 2, Ni 5, Mi 4]`.

| Term | Value | How it is obtained |
|---|---|---|
| `C_wmma` | 1280 | 160 WMMAs × 8 cycles |
| `C_lds` | 972 | 162 `ds_load`s × 6 cycles |
| `exposed_A`, `exposed_B` | 0, 0 | Every load is issued at least 40 WMMAs (320 cycles) ahead of use |
| `tdm` | 170 | 2 loads × 40 + 90 for the second load's barriers |
| `tdmExposed` | 0 | Three copies, and a trip of at least 1497 cycles covers the 800 |
| `overlap` | 1467 | 1280 + 0 + 0 + 170 + 0 + 17 |
| `landing` | 1267 | 576 rows × 2.2, the larger of the rows and bytes terms |
| `bound` | 1497 | 1267 + 140 + 90 |
| **score** | **1497** | max(1467, 1497) |

The bound is the larger number. So this kernel's trip is limited by its tensor loads and their
barriers, not by the matrix or LDS queues. Every candidate with the same split shares that bound,
so they tie on the score and are ordered by `overlap`. Only a register choice that exposes
latency, or one that makes the body a single copy, moves the candidate's overlap. For example,
with A at PLR 1 / VA 2 the exposed latency is 560 cycles and the score is 2027.

## 6. Ties

When two candidates have the same score, the search breaks the tie in this order:

1. Lower `overlap`
2. Fewer units loaded per trip, since each one pays the latency
3. Fewer copies
4. The canonical order of the parameters

VGPR use is not part of the ranking. Within the register budget, using more registers does not
make a kernel faster.

## 7. What is measured, what is copied, and what is fitted

The constants in `hw.py` come from three sources. Each one's origin is recorded in the
`calibration` dictionary there.

| Kind | Examples | Source |
|---|---|---|
| **Copied** from StinkyTofu | WMMA cycles, ds_load throughput and drain, barrier latency, 6 cycles per `ds_load` | The scheduler's hardware model |
| **Measured** on one gfx1250 card | DRAM rate (8900 B/cycle), L2 rate (13,200 B/cycle), tensor-load rows and bytes | Timing runs and ATT traces |
| **Fitted** to kernel rankings | `dsEffectiveLatency` 300, `tdmLatency` 800, `tdmIssueCycles` 40, `tdmBarrierCycles` 90, `tdmTripSync` 140, `clusterHandshakeCycles` 35 | Best fit to benchmarked rankings |

The fitted values may overfit. The `calibration` entry for `dsEffectiveLatency` also records an
open question. With StinkyTofu's own ds_load latency of 56 cycles, tier 0 finds no exposed
latency in any of the 27 kernels it checked. The 300 may therefore be standing in for
tensor-load stalls rather than for LDS latency.

## 8. What the score does not model

- **One-copy bodies are overcharged on short trips.** A one-copy body always pays the full 800
  cycles, even when the trip is much shorter than that. On BF16 4×4 this ranks the fastest
  kernels too low, so tuning sets drawn near the best score never include them.
- **StinkyTofu's scheduling.** The score assumes the loads are placed where the nest walk puts
  them. The scheduler can move them, and it sets the `s_wait_tensorcnt` counts after the
  score is computed.
- **Workgroup barriers.** Two loops with equal loads and handshakes can still differ by a
  workgroup barrier, and the score cannot tell them apart.
- **Grid shape.** The memory bound assumes a full square grid. A grid one tile wide leans on
  DRAM, and the score does not see that.
- **Splits that win.** Some split kernels run faster than their unsplit versions, and the
  score does not predict that.
- **Other hardware.** The constants come from one MI family, so the model is checked only for
  gfx1250.

## 9. Where the code is

| What | Where |
|---|---|
| Combines all the terms and applies the tie-break | `search._tier0`, `search.py` |
| `C_wmma`, `C_lds`, ds_load count | `perf.orderCore`, `perf.py` |
| Load issue times, distances, exposed latency | `perf.NestWalk.uses`, `distances`, `exposure`; `perf.sideCost` |
| Legal window and its shortfall | `perf.NestWalk.tdmWindows`, `perf.tdmWindowExposed`, `perf.tdmExposed` |
| Tensor-load count, issue cost, landing | `perf.tensorLoads`, `perf.tdmTransfer`, `perf.tdmLandingLatency` |
| TDM bound | `perf.tdmTripBound` |
| Memory bound | `perf.memoryTripCycles`, `perf.memoryTripBound` |
| Cluster handshakes | `perf.clusterHandshakes` |
| Every constant, and where it came from | `hw.Gfx1250Costs` and the `calibration` dictionary, `hw.py` |
