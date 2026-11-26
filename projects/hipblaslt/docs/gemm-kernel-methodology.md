# GEMM kernel authoring and tuning methodology

This document defines how to author, tune and select hipBLASLt GEMM kernels for one GPU from a
description of its hardware. It was developed on gfx1151 (Strix Halo) for bf16 and fp16 prefill
GEMMs with the weights as the transposed operand (`C[rows x tokens] = A^T[rows x K] * B[K x tokens]`,
`transA = T`, `transB = N`).

The methodology has one rule above all others: **no number is fitted to kernel timings.** Every
number is one of:

- **S**, a hardware specification or a value the device reports;
- **C**, a count of instructions or bytes in the kernel;
- **M**, a device constant measured once by a named micro-benchmark.

Status: the measurement protocol, the hardware characterization, the design rules and the ledger
terms are established with measurements. Section 11 lists what is still open.

## 1. Measurement protocol

A timing is valid only if all of these hold.

1. **Pinned clock.** gfx1151 at 2100 MHz with `gpu-freq-scoped run 2100 -- <holder>` (the tool's
   default mode: soft minimum = maximum). `--cap` only sets the maximum: the driver's governor
   still lowers the clock when the GPU is not busy all the time, and a bench that spends more time
   on the host than in the kernel then runs at 1250 to 2040 MHz. `--od` must not be used.
2. **Clock read back.** Sample `hwmon/freq1_input` and `gpu_busy_percent` during the run. The
   reading is a slow average: at a real pin it is at the pin from the first sample. A point whose
   median busy clock differs from the pin by more than 60 MHz is rejected (`unpinned`).
3. **Kernel time.** Per-call time from the rocprofv3 kernel trace, not host time.
4. **Cold data.** `--rotating 512` (operands rotate over 512 MB). Report the median of the calls.
5. **One process per point**, one campaign per board at a time.
6. **Layout.** Weight rows padded to an odd multiple of 128 B. Activations and output keep their
   natural strides.
7. **Auditable.** Store a per-call series with each point (time, kernel time, clock).

Without the pin the same kernel changes by more than 20% between runs, and one board differed
from the others by 8.6%. With the pin four boards agree within 0.3 to 2.9%.

Tools: [`utilities/gemm_methodology/`](../utilities/gemm_methodology/README.md).

## 2. Hardware characterization

Each constant below comes from a hand-written one-wave assembly kernel (`ubgen.py`), launched
through HIP and timed as `(T(2N) - T(N)) / N` so that launch and set-up cancel. Values are for
gfx1151 at 2100 MHz.

| Constant | Micro-benchmark | gfx1151 |
| --- | --- | --- |
| Time of one WMMA on a SIMD | `ub_wmma8` | 16.0 to 16.3 ns (33.7 to 34.2 cycles) |
| WMMA-only ceiling of the device | derived: SIMDs x 8192 flop / WMMA time | 40.2 to 40.9 TFLOPS |
| Vector ALU instruction (`v_xor`, `v_add`) | `ub_w24_valu*` | 1.3 ns of SIMD time, never hidden |
| Scalar ALU, satisfied wait, nop, barrier | `ub_w24_salu*`, `_waitcnt*`, `_nop*`, `_barrier*` | 0 between WMMAs |
| Memory op group after a WMMA, wave alone on its SIMD | `ub_w24_dsload*`, `_bufload*`, `_dsstore*` | 11.6 to 14 ns per group |
| The same with 2 or more waves on the SIMD | `ub_mw4_*` at 160 waves | 0 to 3% of the loop |
| LDS load / store round trip | `ub_lat_dsload`, `ub_lat_dsstore` | 18 ns, 19 ns |
| Global load round trip, cached / from DRAM | `ub_chase_0`, `ub_chase_65536` | 38 ns, 302 to 312 ns |
| DRAM read bandwidth | `ub_stream_load8_d24` | 238 GB/s |
| DRAM store bandwidth | `ub_stream_store8_d24` | 218 to 223 GB/s |
| Workgroup dispatch | `ub_disp_w*` | about 1 ns per wave |

Facts about the execution model, from the same micro-benchmarks:

- **A SIMD runs one WMMA at a time.** 80, 160, 320 and 640 waves of WMMAs take 1x, 2x, 4x and 8x
  per wave. More waves add no throughput.
- **A workgroup runs on one WGP.** A W-wave workgroup puts W / 4 waves on each of the 4 SIMDs of
  its WGP. A WGP delivers 4 WMMA streams whatever the shape of the workgroup.
- **Residency follows the LDS pool:** 128 KB per WGP divided by the kernel's LDS bytes.
- **Overlap.** The memory instructions of one wave run under the WMMA of another wave on the same
  SIMD. They do not run under the WMMA of their own wave.
- **SIMD balance.** Workgroups of 4, 8 or 16 waves always spread evenly. Workgroups of 1 or 2
  waves can leave SIMDs unevenly loaded (up to 2x slower).

The compute roofline uses the specified 32-cycle WMMA: `SIMDs x 8192 flop x clock / 32` = 43.0
TFLOPS at 2100 MHz. The measured WMMA takes about 34 cycles, so **a kernel made only of WMMAs
reaches 93.5 to 95.1% of that roofline.** Every result is reported against both numbers.

## 3. Roofline

`t_roof = max(2 M N K / peak, (2 K (M + N) + 2 M N) / BW_read)` for 2-byte operands and output.

In T/N the flops per weight byte equal the number of tokens: `2 M N K / (2 M K) = N`. With the
weights coming from DRAM the problem is compute-bound only above `peak / BW_read` = 181 tokens on
gfx1151.

## 4. Design rules for a kernel

These follow from section 2. No timing of a GEMM kernel is needed to state them.

1. **Waves per workgroup in {4, 8, 16}**: a multiple of the SIMDs of a WGP.
2. **At least 4 waves resident per SIMD**: `occupancy x waves >= 16` per WGP. Then loads, LDS
   traffic, scalar code and waits cost no SIMD time.
3. **Vector ALU in the K loop near zero.** Each one costs 1.3 ns against 16.1 ns for a WMMA.
4. **The LDS layout must not make the lanes of a load conflict, and a wave needs `a b >= a + b`.**
   The K loop is the maximum of two pipelines, the WMMAs and the LDS reads. Per 16 of K a wave
   runs `a b` WMMAs and issues `2 (a + b)` LDS loads of 16 B per lane (`a x b`: the 16x16 blocks
   of the tile the wave holds). Each lane of a load reads the same offset of a different row of
   the LDS buffer, and the load takes 1.9 ns for every row that lands on the same LDS bank
   (micro-benchmark `ub_ldsl_*`: 5.7, 7.6, 15.2 and 30.5 ns for 3, 4, 8 and 16 rows; the banks
   behave as 4 of 32 B). With 4 rows per bank (TensileLite `LdsPad 8`) a load takes 7.6 ns
   against 16.1 ns for a WMMA, so the loads fit under the WMMAs when `a b >= a + b`.
   TensileLite's automatic padding (16) doubles the rows per bank for most tiles.
5. **One LDS buffer.** Two buffers halve the workgroups a WGP holds for the same tile; below 4
   waves per SIMD the loads of a kernel are no longer hidden.
6. **All WGPs must hold work for the whole kernel, in whole rounds.** The first round spreads the
   workgroups over the WGPs. A later partial round fills WGPs to their occupancy and leaves the
   others idle: 1.5 rounds take the time of 2. A problem whose tiles are not a multiple of the
   resident slots (`WGPs x occupancy`) loses the difference unless K is split over a grid of
   that size (Stream-K).
7. **A wave alone on its SIMD runs its two pipelines in turn.** One workgroup of 4 waves per WGP
   takes about twice its WMMA time. A problem needs at least 4 waves per SIMD.

Measured on gfx1151 (K-loop rate against the WMMA-only rate, whole rounds, kernels with
`LdsPad 8`): blocks 4x3 95%, 2x5, 2x3, 2x4, 2x6, 3x4 90 to 104%, 4x4 89%, 3x3 88%, 4x2, 5x2,
3x2, 6x2, 5x3 80 to 84%, 2x2 70%; blocks with `a b < a + b`: 4x1 53%, 1x4 59%, 2x1 49%, 1x2 44%.
The same tile and block with the padding changed only: 102% (`LdsPad 8`, block size per pad
512/256) to 18% (`LdsPad 16`, 128/128). Workgroups of 16 waves are not better than 4.
`PrefetchLocalRead 1` does not help. The same kernel with 240, 100 and 180 tiles on 120 slots:
98.5%, 98.8%, 74.5%.

## 5. Legal macro tiles

`MT_M = 16 a g0`, `MT_N = 16 b g1`, where `a x b` is the per-wave block of 16x16 WMMA tiles and
`g0 x g1` the waves of the workgroup. The stride is 16 in both dimensions.

Bounds:

- **VGPRs** (256 per wave): `8 a b` for the f32 accumulator, `8 (a + b) (PLR + 1)` for the
  operands, `(a g0 + b g1) DepthU / (4 g0 g1)` for the staging of the global loads, about 12 more.
- **LDS** (64 KB per workgroup): at least `2 DepthU (MT_M + MT_N)` bytes per buffer.
- **Waves**: rule 1 of section 4.
- **LDS layout**: rule 4 of section 4.
- **Occupancy**: rule 2 of section 4, with `occupancy = min(131072 / LDS bytes, VGPR file)`.

TensileLite generates per-wave blocks up to `a b = 12` with `PrefetchLocalRead 1` and up to 16
(4x4) with `PrefetchLocalRead 0`, which matches the formula.

**Pruning rule.** A macro tile leaves the set only with a reason that holds on every shape. "The
selection model does not pick it" is not a reason. Valid reasons are: it breaks a rule of section
4; or another tile has the same or lower cost in every ledger term for every problem size.

Reasons established on gfx1151: fewer than 4 waves per workgroup (rule 1); two LDS buffers (rule
5); a per-wave block with `a b < a + b` (rule 4: 4x1, 1x4, 2x1, 1x2, 1x1); an LDS layout with
more than 4 rows per bank (rule 4).

## 6. Ideal shapes

For a kernel with tile `m x n`, `W` waves and occupancy `o`, the device holds `R = WGPs x o`
workgroups. An ideal shape has `rows = m i`, `tokens = n j` and `i j = R r` for an integer `r`:
whole tiles in both dimensions and whole device rounds. Only the kernel itself can lose time on
such a shape.

- **Compute-ideal:** `tokens >= 512` (above the 181 of section 3).
- **Memory-ideal:** one tile of tokens and weights much larger than the caches.
- **K:** at least three values, multiples of DepthU, with the activation stride not a multiple of
  4 KB (K not a multiple of 2048 for 2-byte elements). The fit `T = fixed + slope x K` separates
  the cost per K iteration from the cost per kernel and tile.

The page-aligned activation stride is a separate ledger term, because real models have K = 2048
and 4096.

## 7. Profiling a kernel

1. **Count** the instructions of the K loop by class (`loopcount.py`).
2. **Ablate** (`ablate.py`, an assembler launcher that rewrites the kernel source): no WMMA, no
   global loads, no LDS traffic, no stores, no epilogue, loop skeleton only. The ablated kernels
   give wrong results on purpose; they are timed on the ideal shapes.
3. **Thread trace** (`pin_runner.py --att`, rocprofv3 advanced thread trace): hit count and stall
   per instruction. A WMMA shows as one unit and its time appears in the next wait, so the trace
   locates waits and the code outside the loop; it does not split the K loop.

Results for the tuned gfx1151 bf16 kernels on a compute-ideal shape (2560 x 640, whole-kernel
`fixed + slope x K`; the WMMA-only slope is 80.5 ns per unit of K):

| Kernel | Full | No epilogue | No global loads | No WMMA | Skeleton |
| --- | --- | --- | --- | --- | --- |
| MT128x80x64 | 27.0 us + 98.3 | 9.8 + 87.0 | 25.1 + 80.1 | 35.2 + 60.2 | 23.9 + 0.9 |
| MT128x64x64 | 20.9 us + 94.0 | 11.1 + 90.0 | 21.6 + 79.8 | 24.1 + 70.7 | 20.8 + 3.0 |

Reading: the skeleton is free; without global loads the loop runs at the WMMA-only rate; the
global-load path alone needs 75 to 88% of the WMMA time, which is rule 4 of section 4; the
epilogue is 10 to 24 us; the rest of the fixed part is present in every variant.

## 8. Loss ledger

For a problem and a kernel, the measured time is explained as a sum of terms. Each term is a
count times a constant of section 2.

| Term | Formula |
| --- | --- |
| WMMA | `2 M N K / 8192 x t_wmma / SIMDs` |
| Edge | WMMAs of whole tiles over the matrix and of K rounded up to DepthU |
| Residency | `ceil(tiles / WGPs) x WGPs / tiles` on the tile WMMAs |
| Wave alone | the memory-op groups when fewer than 8 waves per WGP are resident |
| LDS reads | the wave's LDS loads x the load time of its LDS layout (rule 4) |
| Rounds | first round spread over the WGPs, a later partial round as long as a full one (rule 6) |
| Load path | requested operand bytes at the cache-resident load rate (1.0 TB/s) |
| Power-of-two stride | bytes of an operand whose row stride is a power of two (2048 B and up) at 43 to 103 GB/s |
| Store | output bytes at the DRAM store rate, when not overlapped with compute |
| Epilogue | vector ALU per 32 output elements x 1.3 ns |
| Launch floor | time of an empty kernel (11 us with the host launch path; 9 to 10 us left in every ablated kernel) |
| Memory | operand bytes at the DRAM read rate, for memory-bound problems |

On the 197 real prefill shapes of the gfx1151 bf16 baseline (library pick, median 69.1% of
roofline) the terms explain 116 shapes within 10%. In the median the WMMA term is 68.7% of the
measured time, edge 4.7% (up to 35%), store 4.1%, epilogue 2.4%, residency 1.2% (up to 16%).

## 9. The counted model in Origami

`shared/origami` prices a gfx1151 TensileLite kernel of the 16x16x16 instruction (bf16/fp16, one
workgroup per tile, not W4A16) with the terms of section 8 (`compute_counted_latency`,
`counted_costs_t`). Each cost carries its tag and the name of its micro-benchmark. Every other
architecture and path keeps the previous model.

Against 1018 measured (shape, kernel) points of 52 generated kernels: model / measured median
0.93 (0.79 to 1.05 from p10 to p90; 0.73 and 0.55 to 1.06 before); kernel picked / fastest kernel
1.07 in the geometric mean (1.19 before).

## 10. Results on gfx1151 bf16 (2100 MHz)

Compute-ideal shapes, best generated kernel (103 kernels with `LdsPad 8`, all checked against the
CPU), % of the 43.0 TFLOPS roofline:

| Shape (rows x tokens) | K 8256 | K 2112 | K 576 |
| --- | --- | --- | --- |
| 1280 x 768 | 95.1 (MT128x96x64) | 85.2 | 61.2 |
| 3840 x 768 | 94.6 (MT256x48x64) | 86.0 | 63.8 |
| 5120 x 768 | 93.7 (MT128x96x64) | 85.7 | 64.7 |
| 2560 x 640 | 93.0 (MT128x128x32) | 82.6 | 65.9 |

The WMMA-only ceiling of the device is 93.5 to 95.1% of that roofline: at large K the kernels are
at the ceiling. At short K the fixed part bounds them; the ceiling for a K is
`t_roof / (t_wmma + t_epilogue + t_floor)`.

Real prefill shapes (197), library pick, median % of roofline: baseline library (GridBased and
Equality) 69.1; 52 generated kernels with the automatic LDS padding, three states of the counted
model: 64.4, 67.6, 68.1.

## 11. Open items

- Real shapes: the generated set has no small tiles; the data-parallel launch loses the rounds
  term; K a multiple of 2048 costs the generated kernels more than the tuned ones.
- Stream-K in the counted model (grid equal to the resident slots, counted fixup). Measured
  gain of a fixed grid near the slots: 10 to 20% where the tiles are not whole rounds.
- The epilogue: 27 ns of SIMD time per accumulator register today.
- The LDS load time as a function of the layout (bank structure of gfx115x not documented;
  micro-benchmark `ub_ldsl_*` in progress), and its plumbing from the kernel to the model.
- A sporadic slow mode at large K (single points 2 to 4 times slower, decided per process).
- gfx1150: the same procedure with its own micro-benchmarks.
