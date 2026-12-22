# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Hardware costs the LoopModel parameter search prices a candidate with.

The numbers MIRROR StinkyTofu, which schedules the kernel and is the source of truth; they are
copied rather than re-derived so the search and the scheduler agree on what a cycle is:

  WMMA issue/latency     shared/stinkytofu/hardware/src/gfx/Gfx1250/Gfx1250Formats.def (.cost)
  ds_load latency, rate  shared/stinkytofu/hardware/src/gfx/Gfx1250/Gfx1250Instructions.def
                         (.cost, .dsThroughput, .dsMaxDrain)
  LDS return queue       shared/stinkytofu/src/hardware/HWModel.cpp (kGfx1250Model.lds)
  LDS return rate        shared/stinkytofu/include/stinkytofu/bindings/python/Module.hpp
                         (DsReadCyclesPerLoad, the DAG scheduler's default)

The WMMA pipe is modelled the way `WmmaQueueTimeline` models it: each WMMA occupies the matrix
queue for its latency, back to back, and everything else co-issues in that shadow.

`dsEffectiveLatency`, `tdmLatency`, `tdmRowCycles`,
`tdmBytesPerCycle`, `tdmBarrierCycles`, `tdmTripSync`, `tdmSplitBytesPerCycle`, `l2BytesPerCycle`
and the register terms below are CALIBRATED on measured kernels, not copied: see `calibration`
for the data each came from.
`dsEffectiveLatency` (300) is far above StinkyTofu's per-instruction ds_load latency (56) because
it prices a load under the steady loop's whole traffic, not an idle LDS pipe.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Gfx1250Costs:
  #: Cycles one WMMA holds the matrix queue, by (M, N, K, mx).  Formats.def: WMMA {1, 8},
  #: WMMA_FLOAT8MIX_16x16x128 {1, 8}, WMMA_FLOAT8MIX_16x16x64 {1, 4}, MXWMMA {1, 8}.
  wmmaCycles: dict = field(default_factory=lambda: {
      (16, 16, 128, True): 8, (16, 16, 128, False): 8,
      (16, 16, 64, True): 4, (16, 16, 64, False): 4,
      (16, 16, 32, False): 8,
  })
  wmmaDefaultCycles: int = 8
  #: ds_load latency by bytes per lane.  Instructions.def: ds_load_b128 {1, 56}; DS format 52.
  dsLatency: dict = field(default_factory=lambda: {16: 56})
  dsDefaultLatency: int = 52
  #: ds_loads retired per cycle past the queue depth, and the cap on a burst's drain, by bytes
  #: per lane.  Instructions.def .dsThroughput / .dsMaxDrain: b128/b96 {2, 255}, b64 {4, 131},
  #: b32 and narrower {4, 120} (HWModel's dsLoadDefault* fallback).
  dsThroughput: dict = field(default_factory=lambda: {16: 2, 12: 2})
  dsDefaultThroughput: int = 4
  dsMaxDrain: dict = field(default_factory=lambda: {16: 255, 12: 255, 8: 131})
  dsDefaultMaxDrain: int = 120
  #: computeDynamicDrainLatency clamps the waves sharing the return queue to 1..4.
  dsDrainWaves: tuple = (1, 4)
  #: HWModel.barrier.signalToWaitLatency: every wave's last read of an LDS buffer has to pass
  #: the s_barrier before a tensor load may overwrite it.
  barrierSignalToWait: int = 11
  #: LDS return rate in cycles per ds_load, the DAG scheduler's `DsReadCyclesPerLoad` default.
  dsCyclesPerLoad: int = 6
  #: HWModel.lds.readQueueDepth -- ds_loads one wave may have in flight before it stalls.
  dsQueueDepth: int = 16
  #: Widest ds_load, in bytes per lane.
  dsMaxBytes: int = 16
  #: Cycles from a unit's ds_loads issuing to its first WMMA being able to read them, under the
  #: steady loop's load.  Charged per unit whatever its size: a smaller VgprGroup sub-unit does
  #: not land sooner on hardware.  CALIBRATED (see `calibration`).
  dsEffectiveLatency: int = 300
  #: Tier 0's one-copy term: tensor_load_to_lds issue to data in LDS, timed from where GIR
  #: places the load -- later than StinkyTofu schedules it, so below the hardware latency.
  #: CALIBRATED.
  tdmLatency: int = 800
  #: Tier 0: hardware tensor_load_to_lds issue to landing per row the loads walk
  #: (`perf.tdmTransfer`), whatever the row's bytes, unless the bytes take longer at
  #: `tdmBytesPerCycle` (`perf.tdmLandingLatency`).  It times the legal windows and bounds the
  #: trip.  CALIBRATED (see `calibration`).
  tdmRowCycles: float = 2.2
  tdmBytesPerCycle: float = 120
  #: Tier 0: issue cycles of one tensor_load_to_lds, its descriptor's scalar setup
  #: (~70 SALU per load) included.  CALIBRATED (see `calibration`).
  tdmIssueCycles: int = 40
  #: Tier 0: what each tensor_load_to_lds a wave issues per trip beyond its first adds to the
  #: trip through the barriers it brings -- two workgroup barriers (its write-after-read and
  #: read-after-write fences) and, under a multicast cluster, about one cluster barrier.  Charged
  #: on the WMMA side and the TDM side alike: a barrier stalls both.  CALIBRATED.
  tdmBarrierCycles: int = 90
  #: Tier 0: the barrier chain a trip's tensor loads wait through on top of their landing, so a
  #: TDM-bound trip runs at `tdmLandingLatency` + this (`perf.tdmTripBound`).  CALIBRATED.
  tdmTripSync: int = 140
  #: Tier 0: a split that cuts the contiguous axis (`split_packs_lds`) moves its operand's bytes
  #: again at this rate, on top of the unsplit landing.  CALIBRATED.
  tdmSplitBytesPerCycle: float = 200
  #: Tier 0's memory bound (`perf.memoryTripCycles`), in bytes per shader cycle over the whole
  #: chip: what DRAM streams, which the tiles no two workgroups share pay, and what the cache
  #: under the workgroups delivers, which every tile pays; and the CUs that share both, one
  #: resident workgroup each.  MEASURED (see `calibration`).
  dramBytesPerCycle: float = 8900.0
  l2BytesPerCycle: float = 13200.0
  cuCount: int = 256
  #: Requests one multicast return serves: a cluster's workgroups that ask for the same tile
  #: share one return up to this many, so a row of 8 takes two.  The hardware's limit.
  multicastMergeMax: int = 5
  #: Tier 0: what one cluster handshake (`s_barrier_signal/wait -3`) StinkyTofu inserts in the
  #: steady loop adds to the trip.  CALIBRATED (see `calibration`).
  clusterHandshakeCycles: int = 35
  #: StinkyTofu `SchedulingKnobHeuristics.cpp`: the reduced cluster-handshake cadence turns on
  #: when the loop body's WMMA latency sum is over this with at least the next of it per ds_load.
  reducedHandshakeWmmaCycles: int = 2500
  reducedHandshakeWmmaPerDsLoad: int = 5
  #: StinkyTofu `kReducedClusterBarrierIntervalCycles`: under the reduced cadence a body gets one
  #: handshake per this many estimated cycles.
  reducedHandshakeIntervalCycles: int = 2000
  #: Tier 0 charges the handshakes the reduced cadence leaves out (`perf.clusterHandshakes`) when
  #: False.  Measured, the cadence is no saving: F8 TN 7x6's 8-copy kernels run at 0.72-0.78 of
  #: the same kernels with a handshake every trip.
  creditReducedHandshakes: bool = False
  #: Per-trip overhead outside the WMMA shadow: loop branch, s_barrier signal/wait, waitcnts.
  #: HWModel.barrier.signalToWaitLatency (11) + jumpOverheadCycles (6).
  tripOverhead: int = 17
  #: Register file.  VGPRs are counted without alignment: StinkyTofuRegisterAllocation packs.
  maxVgpr: int = 1024
  maxSgpr: int = 106
  #: Bytes one LDS address register reaches through ds instruction offsets (regCaps
  #: maxLDSConstOffset); each further 64 KiB of a tensor's LDS extent takes one more.
  ldsConstOffsetReach: int = 65536
  #: The writer moves the B ring off A's VGPR bank (archCaps VgprBank on ISA 12.5): one or two
  #: registers after an unpacked A ring.
  vgprBankPadsB: bool = True
  #: SGPRs that do not depend on the searched parameters, and those each split operand adds.
  fixedSgpr: int = 86
  sgprPerSplitOperand: int = 2

  def wmma(self, m, n, k, mx) -> int:
    return self.wmmaCycles.get((int(m), int(n), int(k), bool(mx)), self.wmmaDefaultCycles)

  def dsLoadLatency(self, bytesPerLane) -> int:
    return self.dsLatency.get(int(bytesPerLane), self.dsDefaultLatency)

  def dsLoadThroughput(self, bytesPerLane) -> int:
    return self.dsThroughput.get(int(bytesPerLane), self.dsDefaultThroughput)

  def dsLoadMaxDrain(self, bytesPerLane) -> int:
    return self.dsMaxDrain.get(int(bytesPerLane), self.dsDefaultMaxDrain)


GFX1250 = Gfx1250Costs()

#: Where each calibrated constant came from, so a refit knows what to rerun.
calibration = {
    "dramBytesPerCycle": (
        "One gfx1250 card (2026-12-03): a streaming read of 2-4 GiB with 16-byte nontemporal loads "
        "peaks at 19.7-20.2 TB/s; sclk 2232 MHz (rocm-smi), 256 CUs (hipGetDeviceProperties): "
        "8900 bytes a cycle.  The 16-row mab perf yamls run at 17.8-18.7 TB/s, and the bound "
        "predicts their measured trips to 0.98-1.02.  Since "
        "2026-12-06 it prices only the tiles no two running workgroups share (on mab, B; its A "
        "tile, 2-6% of the bytes, is one tile for the whole grid)."),
    "clusterHandshakeCycles": (
        "ATT on medium MXF8 TN (2026-12-01): the unsplit "
        "LoopModel kernel waits 71 cycles a K iteration on its 2 cluster waits.  On the perf yamls "
        "the emitted handshake counts follow Rule 3 and the reduced "
        "cadence exactly except where loads share a workgroup signal, and maf MXF8's 2-copy bodies "
        "(2 handshakes a trip) run a median 0.7-10% below its 3-copy ones (0.67)."),
    "fixedSgpr": (
        "The tuned MXF8 kernel (loopmodel_mxf8_autoselect.yaml) and register variants, emitted CPU-only with "
        "StinkyTofuRegisterAllocation=3 (2026-11-17): .amdhsa_next_free_sgpr 86 for every "
        "register variant"),
    "dsEffectiveLatency": (
        "17 kernels of the same family measured on one gfx1250 card (4096x5120x65536, "
        "2026-11-17): the tuned config, the search's first top-8 and a one-factor sweep around "
        "the tuned config.  Exposure at 300 cycles ranks them with Spearman +0.87 against "
        "GFLOPS and puts the measured best alone at 0; 250-400 rank within 0.03 of it."),
    "l2BytesPerCycle": (
        "One gfx1250 card (2026-12-06): three builds of logic-yaml shapes timed "
        "on 4 x 4 to 32 x 32 grids of their macro tiles.  One kernel's trip grows with the "
        "workgroups running (F8 TN 4x8 at DepthU 256: 1272 cycles on 16 workgroups, 1353 on 64, "
        "1446 on 144, 2074 on 256, 1992-2331 on 576-1024) and the bytes its workgroups load "
        "level off at 10800-12900 a cycle over the chip, above what DRAM streams: on a square "
        "grid 16 workgroups ask for each tile, and the cache serves it once.  The fastest "
        "kernels of the unclustered memory-bound sets (F8 TN 4x8, 3x1 and 1x1, BF16 TN "
        "3x1, MXF8 TN 4x8) run at 12900-13500 a cycle once tdmTripSync is taken off their trips."),
    "OPEN: what dsEffectiveLatency stands for": (
        "Both latencies above are fits to kernel rankings and may overfit.  With StinkyTofu's "
        "own LDS model instead -- ds_load_b128 56 cycles, returns 6 apart, depth 16, one queue "
        "across A, B and the MX scales -- tier 0 leaves no latency exposed on any of the 27 "
        "kernels (~158 loads x 6 < 1280 WMMA cycles; the shortest distance, 20 WMMAs, covers "
        "56), so every kernel scores the 1297 floor and the tie-break picks PLRA1/VAA2 "
        "(8.67) over the tuned kernel (9.33).  Timing the emitted loop in order at ds 56 "
        "locates the real signal: Spearman +0.82 with every wait, +0.79 without s_wait_dscnt, "
        "+0.585 without s_wait_tensorcnt.  The fast kernels keep two TDM loads in flight (s_wait_tensorcnt 2), "
        "the slowest drain them every other copy (s_wait_tensorcnt 1/0).  So the 300 stands "
        "in for TDM stalls, not ds latency.  Next: derive from the code generator what sets "
        "the tensorcnt depth of the steady loop, model it in tier 0, and price ds with "
        "StinkyTofu's numbers (perf.drainLatency is its computeDynamicDrainLatency already)."),
    "tdmIssueCycles": (
        "40 kernels of the same family measured on one gfx1250 card (4096x5120x65536, "
        "2026-11-19): 27 unsplit and 13 TDMSplitA/B variants of 7 loop configurations.  12 of "
        "the 13 splits are slower than their unsplit kernel; the median slowdown per extra "
        "tensor_load per trip is 43 cycles at tier 0's scale.  The emitted "
        "loops agree: each extra load adds ~70 scalar instructions.  Any value > 0 orders the "
        "22 same-configuration split pairs 75% right at tier 0 (ties 50% without it)."),
    "tdmLatency": (
        "Same 40 kernels, a timeline of the lowered GIR body (since removed) swept 0-2000 at "
        "tdmIssueCycles 40: 600-1000 is a plateau "
        "where only the two slowest kernels (WOO0 WFN1, a tensor_load GIR places 31 WMMAs "
        "before its first ds_load) wait, raising Spearman from -0.06 to +0.05; from 1100 most "
        "kernels wait and it falls to -0.30 at 2000.  The emitted slack (tensor_load to the "
        "s_wait_tensorcnt that retires it) ranks GFLOPS at +0.57 but GIR's does not predict it "
        "(-0.21): StinkyTofu hoists the loads and StinkyWaitCntInsertionPass sets the counts "
        "on the scheduled loop, e.g. tensorcnt 0 every trip for a one-copy body.  Only timing the "
        "emitted loop (+0.82 on these 40) sees that.  With both TDM terms tier 0 ranks them "
        "+0.52 (+0.54 without, its split pairs tied) and the GIR timeline +0.05 (-0.07 "
        "without).  Tier 0's "
        "`perf.tdmExposed` reuses it: 6 variants (MXF8/F8 16x16x128 8x10 and 4x4, F8 16x16x64 "
        "8x10, BF16 16x16x32 8x8 and 4x4; 14-24 kernels each, measured twice, 2026-11-19) "
        "rank at a mean +0.41 within-variant Spearman (+0.19 without), flat from 600 up, "
        "and the 40 above stay at +0.51."),
    "tdmRowCycles": (
        "ATT on one gfx1250 card (2026-11-24), release of a stalled s_wait_tensorcnt minus the "
        "issue of the load it retires, steady loop, 13 captures with >= 100 samples: 128x128 "
        "tiles (MXF8 K256 33 KB and BF16 K64 16 KB loads) land in 590-628 cycles, BF16 256x256 "
        "in 985, F8 K128 and MXF8 K256 256x320 (72 and 148 KB a trip) in 1207-1337.  Same rows, "
        "twice the bytes, same latency; 64 to 5120 workgroups (problem size) leave it within "
        "40 cycles.  A fit through the origin, 2.21 per row, is within 65 cycles of all but "
        "BF16 256x256 (-146)."),
    "tdmBytesPerCycle": (
        "Same ATT method on F8 128x128x512 split twins (2026-11-26, 16 captures, same order and "
        "registers per twin): TN unsplit (256 rows, 128 KB a trip) lands in about 1240 cycles, "
        "twice what its rows alone give, so a trip that moves many bytes in few rows is bound by "
        "the bytes.  148 KB in 1207-1337 (MXF8 256x320) and 128 KB in 1240 put the rate at "
        "111-123 B/cycle; 120 leaves the 13 kernels above where the rows put them.  The twins "
        "also fix what a split costs.  A split that cuts the contiguous axis (TN DU, NT MT) "
        "lands in 1510-1800 against 1240 in TN and stretches the trip by the same 400-550, though "
        "its L2 requests, sectors and hits are unchanged (GL2C counters), and padding the "
        "leading dimension does not change it.  NT walks DepthU rows of 128 bytes: 1024 rows "
        "land in about 3000-3500 and the trip runs 2200-2700.  A split along the strided axis "
        "costs only its issue."),
    "tdmBarrierCycles": (
        "Emitted steady loops (CPU, 2026-12-02, medium F8/MXF8 TN/NT and the MXF8 8x10 config, "
        "every split pair): each tensor_load a wave issues per trip comes with two workgroup "
        "barriers (s_barrier_wait -1) and, in the medium ClusterDim 4x4 kernels, about one "
        "cluster barrier (-3); F8 TDMFuse 0 goes from 1 load / 2 + 1 barriers unsplit to 2 / 4 + "
        "2 with any split, the 8x10 kernel from 2 to 3 and 4 loads.  Fitted with tdmTripSync "
        "and tdmSplitBytesPerCycle to 77 split/unsplit twins (same order and registers), each "
        "validated in full, on one card: F8 TN DU 512/256, MXF8 TN DU 512/256 with "
        "LDSSegmentInterleave 0 and 1, F8 NT DU 512 (2048x2048x65536) and MXF8 8x10 "
        "(4096x5120x65536); the four MXF8 DU 512 DU-split kernels that fail validation are left "
        "out.  A split along the strided axis, which moves nothing more, adds 0-210 cycles a "
        "trip, about 100 per extra load; the 8x10 MT splits 60-150.  The fit puts the split/twin "
        "slowdown within 0.062 on average (0.189 before) and ranks the runs at a mean Spearman "
        "+0.78 (+0.53 before), worst pick 93% (86%).  Five independent sets (F8 NN, TT, NT "
        "TDMFuse 1, F8 TN TDMFuse 1 LDSSegmentInterleave 1, MXF8 TN TDMFuse 1; all split pairs, "
        "66 kernels, all valid): Spearman +0.42 (+0.38 before), picks unchanged."),
    "tdmTripSync": (
        "Same twins: unsplit TDM-bound trips run above their landing by the barrier chain every "
        "trip waits through -- F8 TN DU512 1340-1370 cycles against a 1092 landing, DU256 "
        "766-775 against 563.  140 is the fit with tdmBarrierCycles; it stays a constant, though "
        "unsplit F8 NN/TT trips run 460 above their landing and F8 NT ones 130 under it."),
    "tdmSplitBytesPerCycle": (
        "Same twins: a split that cuts the contiguous axis costs about another pass over the "
        "operand's bytes on top of the unsplit landing, not a doubling of its rows inside it: "
        "F8 TN +330-370 cycles a trip per split operand at DU 512 and 256 alike, F8 NT +400 "
        "(one) and +1150 (both).  Halves that cut a 256-byte line (F8 TN DU 256) add one GL2C "
        "request per row -- 8.55M to 10.65M (one split) and 12.75M (both), sectors, misses and "
        "DRAM reads unchanged -- and no time beyond the DU 512 twins, whose halves stay on line "
        "boundaries and whose requests do not change: so no cache-line term."),
}


def costsFor(isa):
  """The cost table for `isa`, or None when the search has none for it."""
  if tuple(isa or ()) == (12, 5, 0):
    return GFX1250
  return None
