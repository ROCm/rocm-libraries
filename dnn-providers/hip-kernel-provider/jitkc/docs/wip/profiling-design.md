> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Profiling jitkc kernels: tool or runbook

This page decides how kernel developers get hardware evidence (counters, power, clocks) for jitkc kernels
across platforms and GPU families, and whether that needs a `jitkc-tools profile` command or only documentation.

**Recommendation in one paragraph.** Write the runbook first, then build a thin `jitkc-tools profile` that does only what
every optimization session repeats: run one variant under the platform profiler with a curated, per-family counter
set, sample power and clocks during a sustained run, and turn the raw numbers into the per-matrix-instruction
ratios and ceiling fractions the decision journal already asks for. Nothing larger. The deciding evidence: the
journal template already requires "time vs roofline and vs power-capped ceiling, counter ratios per matrix
instruction, power and clock" in every entry; counter names, units and failure modes differ between GPU families
and ROCm releases in ways that silently corrupt hand-computed numbers; and running `jitkc-tools run` under the profiler
today hangs at process exit. A runbook alone does not remove those traps; a large tool would chase profiler APIs
that change every release.

## 1. What a kernel developer needs from profiling

The optimization loop (`kb/playbooks/optimization-loop.md`) separates numerical, compiler and physical evidence.
Compiler evidence (resources, `isa_stats.py` loop mix, the LDS bank model) and timing (`jitkc-tools run --time`) already
exist on every platform. Profiling adds the physical evidence that timing alone cannot give:

| Question in the loop | Evidence needed | Without a profiler |
|---|---|---|
| Bound the regime | achieved time against bandwidth and matrix-rate floors **at the clock the GPU actually ran** | floors at nominal clock only; proxies (load-free, cache-resident) |
| Classify the bottleneck | instruction mix per matrix instruction as executed, wait shares, L2 hit rate, DRAM bytes, LDS bank conflicts, occupancy | static loop mix from the ISA; proxy ablations |
| Measure the power-capped ceiling | socket power against its limit, graphics clock against its maximum, and the rate of a register-only matrix loop under the same conditions | none |
| Compare candidates | interleaved timing (unchanged), plus counter deltas that confirm the claimed mechanism | ISA deltas only |

Timing stays the judge: counters and power explain a time, they never replace one.

## 2. What exists per platform and GPU

Probes for this page ran a jitkc GEMM probe kernel (MFMA on CDNA, LDS-staged WMMA on RDNA; default knobs;
M = N = K = 4096, f16, random inputs) through the same loading path as `jitkc-tools run`: `hipModuleLoadData` from memory,
`hipModuleGetFunction`, `hipModuleLaunchKernel` with a kernarg buffer. On one CDNA node `jitkc-tools run` itself was also
run under the profiler (§2.3). "Verified" means observed in these probes; "earlier work" means observed in a previous
MI300A optimization; "unverified" means documentation knowledge or inference only.

### 2.1 Capability table

| Platform, GPU | ROCm, rocprofv3 | HIP event timing | Kernel trace | Hardware counters | Thread trace (ATT) | PC sampling | Power and clocks (amd-smi) | Status |
|---|---|---|---|---|---|---|---|---|
| Linux, gfx90a (MI210) | 10.1, 1.4.1 | works | works | work (532 listed) | captured and decoded | host-trap works | works | verified |
| Linux, gfx942 (MI325X) | 7.2, 1.1.0 | works | works | work (multi-pass) | trace decoder library missing in this install | host-trap works | works | verified |
| Linux, gfx942 (MI300A) | nightly of that time | works | works | work | not tried | not tried | works (socket power, per-XCD clocks) | earlier work |
| Linux, gfx942 (MI300X) | — | — | — | same counter set as MI325X expected | — | — | — | unverified (not probed) |
| Linux, gfx950 (MI355X) | 10.1, 1.4.1 | works | works | work (689 listed) | captured and decoded | host-trap works, with disassembly | works | verified |
| Linux, gfx1101 (Radeon Pro V710) | 10.0, 1.3.5 | works | works | work (139 listed); no matrix-instruction counter | captured, not decoded | not available | works | verified |
| Linux, gfx1201 (Radeon RX 9070 XT) | 10.1, 1.4.1 | works | works | **not usable**: only clock, wave-count and busy counters are non-zero; instruction, cache and LDS counters read 0; one combined group aborted the process | captured and decoded | no samples | works | verified |
| Linux, gfx1151 | — | — | — | expected as gfx1101 (same family) | — | — | APU: package power semantics unknown | unverified (no native host) |
| Linux, gfx1250 | — | — | — | counter definitions present in rocprofiler-sdk 1.4.1 | — | — | — | unverified (no hardware) |
| WSL2, gfx1151 | 7.13 SDK, 1.3.0 | **returns 0 ms**; `jitkc-tools run` falls back to the host timer | **nothing written**, exit code 0 | **nothing written**, exit code 0 | — | — | **fails** (driver not loaded) | verified |
| Windows, RDNA (gfx11, gfx12) | — | not known | rocprofiler-sdk is Linux-only | Radeon GPU Profiler (RGP) through the Radeon Developer Panel; HIP capture support and code-object resolution for `hipModuleLoadData` objects not known | RGP instruction timing | — | AMD Software overlay; amd-smi availability not known | unverified |

Notes on the table:

- **WSL2 exposes no profiling path at all.** The GPU is reached through `/dev/dxg`; there is no `/dev/kfd` and no KFD
  topology, so rocprofiler-sdk finds no agents. `rocprofv3 --kernel-trace` and `--pmc` run the application and exit 0
  without writing anything, which a script can mistake for success. `amd-smi`, `rocm-smi`, `rocprof-compute` and
  `rocprof-sys` all report that no driver or device is present. `hipEventElapsedTime` returns 0 for every span.
- **PIX** supports Direct3D 12 only; it does not apply to HIP.
- **RGP** documents Direct3D 12 and Vulkan capture, and compute capture in some releases. Whether it captures HIP
  dispatches of code objects loaded from memory, and resolves their ISA, has to be tried on the Windows machine.
- **rocprof-compute** (formerly Omniperf) ships in some installs (3.6.0 in the 7.13 SDK, present on the ROCm 7.2
  node) but not in the ROCm 10.x system installs probed, and on the 7.2 node it stopped on missing Python packages
  (pandas, sqlalchemy and others). It is a good interactive tool where it is set up; it is not a dependency to build
  on.
- **rocprof-sys** (system-level tracing) was not evaluated beyond presence; host/device timelines are not what the
  kernel loop is missing.

### 2.2 Measured power, clocks and ceilings

Sustained runs (8 s of back-to-back launches) sampled with `amd-smi metric -p -c` (about four samples per second):

| GPU | GEMM TFLOP/s | GEMM power / limit | GEMM gfx clock / max | Register-only matrix loop: TFLOP/s, power, clock | Reading |
|---|---|---|---|---|---|
| MI355X | 611 | 1400 / 1400 W | 1911 / 2400 MHz | 1169, 983 W, 2388 MHz | GEMM is power-capped; the matrix loop alone is clock-limited |
| MI325X | 260 | 993 / 1000 W | 1993 / 2100 MHz | 993, 838 W, 2022 MHz | GEMM is at the cap while its matrix units are busy only ~20% of cycles |
| MI210 | 49 | 196 / 300 W | 1700 / 1700 MHz | not run | not power-limited; issue- or latency-bound |
| Radeon Pro V710 | 42 | 129 / 130 W | 1912 MHz (sustained) | no register-only variant of the WMMA kernels yet | power-capped |
| Radeon RX 9070 XT | 131 | 304 / 304 W | 2289 / 2400 MHz | as above | power-capped |
| MI300A (earlier work) | — | 550 / 550 W | ~1350 / 2100 MHz | 784, 548 W, ~1710 MHz | even the matrix loop is power-capped |

The register-only loop is the CDNA probe kernel with a `probe` knob set so that the compiler removes the LDS and
global traffic, leaving 16 MFMAs and 5 other instructions per loop iteration. The table shows why a datasheet peak is not a
usable denominator: whether the matrix loop alone reaches the power limit differs by product (MI300A yes, MI325X and
MI355X no), and real kernels fall below their nominal clock by different amounts. The ceiling is also per
instruction: the probed 32x32x8 f16 MFMA takes 32 busy cycles on gfx942 and gfx950 and 64 on gfx90a (measured as
`SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA`), so a kernel built on an older atom has a lower ceiling than the
datasheet rate of the newest one.

Clock under counter collection is not the sustained clock. On the V710 the counter runs (three launches) report an
effective clock of 2.39 GHz from `GRBM_GUI_ACTIVE / time`, while the sustained run holds 1.91 GHz at the power limit.
Counters and power must therefore come from separate runs: a short counter run for ratios, a sustained run for power
and clock.

### 2.3 How jitkc kernels appear in profilers

- **Names.** A dispatch shows the kernel symbol from the code object, which is the descriptor's kernel name
  for every variant. Two variants in one process are indistinguishable by name in a kernel trace; only
  dispatch order and the register and LDS columns tell them apart.
- **Code objects loaded from memory resolve.** PC sampling (gfx90a, gfx942, gfx950) records the disassembled
  instruction for each sample, and thread trace writes each in-memory code object to disk and attributes hit counts,
  latency and stall cycles per instruction (gfx90a, gfx950, gfx1201). No file on disk and no debug information are
  needed. A default code object carries no line tables, so the "source" column stays empty; one compiled with line
  tables (§2.5) names the jkl line of each instruction.
- **`jitkc-tools run` under rocprofv3 hangs at exit.** The profiled run completes and prints its record, then rocprofv3's
  finalization waits for child processes, while the persistent compile worker waits for its host to exit. Reproduced
  with `--dry-run` (compile only, no GPU work), so the cause is the worker, not the GPU. A process that only loads a
  precompiled code object exits normally.
- **Timing under the profiler is not timing.** Counter collection serializes dispatches and changes the queue (the
  log says the device-memory ring buffer is replaced with a system-memory one). Staged timing under `--pmc` reported
  393 µs for a kernel that `jitkc-tools run` times at 232 µs without the profiler.
- **Timing on native Linux.** `hipEventElapsedTime` works on every native node probed; event and host timers agree
  within 1% for back-to-back launches.

### 2.4 Counter collection traps (all verified)

1. **Unknown counter names are dropped with a warning and exit code 0.** Requesting a name that does not exist on the
   device yields output without it. This makes wrong-family names silent: `TCC_EA_RDREQ_sum` exists on gfx90a,
   while gfx942 and gfx950 call it `TCC_EA0_RDREQ_sum`. Any collector has to check that every requested counter is
   in the output.
2. **`rocprofv3-avail pmc-check` accepts sets that collection then rejects.** Greedy packing guided by `pmc-check`
   produced groups that aborted the profiled process ("Event is out of block counter registers number limit") on
   gfx90a and gfx950. Smaller hand-made groups also depend on the family: the group of TCC DRAM and 32-byte request
   counters, and `FETCH_SIZE` with `WRITE_SIZE`, are rejected on gfx942 and gfx950 ("Request exceeds the capabilities
   of the hardware"); `FETCH_SIZE` with `WRITE_SIZE` is accepted on gfx90a. With rocprofv3 1.4.1 the rejection kills the application (SIGABRT); with
   1.1.0 the run hung until the time limit.
3. **Derived counters carry family-specific factors.** The SDK's `OccupancyPercent` is
   `400 · SQ_WAVE_CYCLES / GRBM_GUI_ACTIVE / CU_NUM / 32` on CDNA and `100 · …` on RDNA; `VALUBusy` and `LdsUtil` use
   `CU_NUM` on CDNA and `SIMD_NUM / 4` on gfx12. Recomputing them by hand from raw counters with one formula is wrong
   on one of the families.
4. **`GRBM_GUI_ACTIVE` is summed over XCDs** on multi-XCD parts (8 on MI325X and MI355X, 6 on MI300A); the SDK's own
   derived counters take the per-XCD maximum. Divide by the XCD count before using it as a clock.
5. **There is no matrix-instruction counter on RDNA.** On gfx1101 `SQ_INSTS_VALU` (19.46 M) includes the WMMAs
   (16.78 M analytically for this GEMM). On CDNA `SQ_INSTS_VALU` also includes the MFMAs.
6. **gfx12 counters are not usable with ROCm 10.1** (gfx1201): instruction, cache and LDS counters read 0, and a large
   packed group aborted with "Invalid Register used". Cause not established.

### 2.5 Source lines

Thread trace and PC sampling attribute to instructions. To attribute to source, compile with line tables:
`jitkc compile --debug-lines`, the C API's `JITKC_COMPILE_DEBUG_LINES`, or `JITKC_DEBUG_LINES=1` in the environment
of the process that compiles (`jitkc-tools run`, or a hipDNN host through the provider), which needs no code change.

- **What is recorded.** Each BIR op's location (`jitkc bir --locations`) becomes the debug location of the
  instructions it lowers to: the kernel-file line, and for an op built inside a module (std or the kernel's own) the
  module line as an inline frame of that kernel line. A `jitkc.func` is a function of its own (inline frames at each
  call when `inline = true`). Line tables only: no variables, no types. File names are relative (`gemm.jitkc`,
  `std/mma.lua`) under the compilation directory `.`, so tools resolve them against their working directory
  (`./std/mma.lua`) and the object names no machine path.
- **What tools show.** A tool that flattens to the innermost frame (the thread-trace decoder's source column,
  `llvm-objdump --line-numbers`) shows the module line for module-built code; `llvm-symbolizer --inlining` and
  `llvm-dwarfdump --debug-info` (`DW_TAG_inlined_subroutine`, `DW_AT_call_line`) give the kernel line that called it.
- **The code is the one that ships.** LLVM's code generation does not read debug locations: every section of the
  code object other than `.debug_*` is byte-identical with and without line tables, at the same addresses
  (`tests/debug_lines` on gfx942 and gfx1151; every descriptor of the tree on every target, defaults plus up to 25
  enumerated variants each: 12,974 code objects, none differs outside `.debug_*`). The metadata differs in the key and the object's size and digest
  only. A trace of a line-table build therefore measures the shipped kernel instruction for instruction.
- **Cost.** Object size grows with the number of distinct lines: over that corpus the `.debug_*` sections add about
  31% of the `.text` bytes (vector_add on gfx942: 4.4 KB to 5.4 KB). The key differs, so caches and AOT never mix the two builds.
- **Thread trace with sources.** Compile with line tables, load the code object in a process that does not hold a
  compile worker open (`jitkc-tools run` hangs at exit under rocprofv3, §2.3), and run it under
  `rocprofv3 --att`; run from the kernel's directory (or copy the sources beside the trace) so the decoder finds
  `gemm.jitkc` and `std/...`. VERIFIED(hw, gfx950): the decoder's per-instruction source (`code.json`) names the
  module line and the kernel line it was inlined into, for example `std/math.lua:97 -> /debug_lines.jitkc:19`
  (67 of 68 instructions of the test kernel carry a source; a default build's carry none). That run had an empty
  compilation directory, which the decoder joined into `/debug_lines.jitkc`; the directory is now `.`, which
  llvm tools resolve to `./debug_lines.jitkc` (the decoder's spelling with `.` is not yet observed).

## 3. The minimal metric set and how to derive it

Every metric below has a measurement method attached; a journal entry quotes the method with the number. Notation:
`t` kernel time; `F` flops; `B_min` compulsory bytes; `N_xcd` XCD count; `CU`, `SIMD = 4 · CU`; `G = GRBM_GUI_ACTIVE / N_xcd`;
`N_mat` matrix instructions (wave level).

### 3.1 Every platform (WSL and Windows included)

| Metric | Formula | Source |
|---|---|---|
| Achieved rate | `F / t`, `B_min / t` | `jitkc-tools run --time` (host timer where events fail) |
| Roofline fractions | `t_floor / t` with `t_floor = max(B_min / BW_sustained, F / R_sustained)` | sustained numbers from `kb/gpu/<target>.md`, not datasheet peaks |
| Static loop mix | VALU, LDS, SALU, VMEM and waits per matrix instruction in the innermost loop | `jitkc compile --emit isa`, `isa_stats.py` |
| Resources | VGPR, AGPR, spills, scratch, LDS, occupancy | `jitkc` resources block |

### 3.2 Counters, CDNA (gfx90a, gfx942, gfx950)

| Metric | Formula |
|---|---|
| Effective clock | `G / t` |
| Matrix instructions | `N_mat = SQ_INSTS_MFMA` (check against `F / (2 · m · n · k)` of the atom) |
| Matrix busy | `SQ_VALU_MFMA_BUSY_CYCLES / (G · SIMD)` (equals the SDK's `MfmaUtil`) |
| Other VALU per matrix instruction | `(SQ_INSTS_VALU − SQ_INSTS_MFMA) / N_mat` |
| LDS, SALU, vector-memory reads per matrix instruction | `SQ_INSTS_LDS / N_mat`, `SQ_INSTS_SALU / N_mat`, `SQ_INSTS_VMEM_RD / N_mat` |
| L1 to L2 read requests per matrix instruction | `TCP_TCC_READ_REQ_sum / N_mat` |
| L2 hit rate | `TCC_HIT_sum / (TCC_HIT_sum + TCC_MISS_sum)` |
| Bytes from beyond L2 | gfx90a: `FETCH_SIZE`; gfx942, gfx950: `TCC_EA0_RDREQ_{32B,64B,128B}_sum` in their own pass (requests to the memory side include MALL hits; `TCC_EA0_RDREQ_DRAM_sum` separates DRAM) |
| LDS bank conflicts | `SQ_LDS_BANK_CONFLICT / SQ_INSTS_LDS` (cycles per LDS instruction) and the SDK's `LDSBankConflict` (share of time) |
| Wait shares | `SQ_WAIT_INST_ANY / SQ_WAVE_CYCLES`, `SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES` |
| Mean waves per SIMD | `SQ_WAVE_CYCLES / (G · CU)` (the SDK's `OccupancyPercent` · 8 / 100 on CDNA) |

Counter groups that collected in one pass on gfx90a, gfx942 and gfx950:

```
GRBM_GUI_ACTIVE SQ_WAVES SQ_BUSY_CYCLES SQ_WAVE_CYCLES SQ_INSTS_VALU SQ_INSTS_MFMA SQ_VALU_MFMA_BUSY_CYCLES SQ_INSTS_LDS
SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR SQ_INSTS_SALU SQ_INSTS_SMEM SQ_WAIT_INST_LDS SQ_WAIT_INST_ANY SQ_LDS_BANK_CONFLICT SQ_ACTIVE_INST_LDS
TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum TCC_EA0_WRREQ_sum TCP_TOTAL_CACHE_ACCESSES_sum TCP_TCC_READ_REQ_sum   (TCC_EA_* on gfx90a)
SQ_WAIT_ANY SQ_ACTIVE_INST_ANY SQ_ACTIVE_INST_VMEM SQ_ACTIVE_INST_MISC SQ_INST_CYCLES_VMEM_RD SQ_ACTIVE_INST_VALU
SQ_INSTS_VALU_MFMA_MOPS_F16 SQ_INSTS_VALU_MFMA_MOPS_BF16 SQ_INSTS_VALU_MFMA_F16 SQ_INSTS_VALU_MFMA_BF16
GPU_UTIL OccupancyPercent MfmaUtil
```

Example output (the same GEMM, default knobs; values under counter collection):

| Metric | MI355X | MI325X | MI210 |
|---|---|---|---|
| Effective clock | 1.92 GHz | 1.88 GHz | 1.60 GHz |
| Matrix busy | 58% | 20% | 29% |
| Other VALU / LDS / SALU / VMEM reads per MFMA | 1.11 / 0.75 / 0.47 / 0.25 | 1.11 / 0.75 / 0.47 / 0.25 | 1.64 / 0.75 / 0.47 / 0.25 |
| L1→L2 read requests per MFMA | 3.85 | 4.0 | 4.0 |
| L2 hit rate | 74% | 69% | 94% |
| LDS bank-conflict cycles per LDS instruction | 2.67 | 2.67 | 2.67 |
| Instruction-wait share of wave cycles | 66% | 20% | 25% |
| Mean waves per SIMD | 3.0 | 0.8 | 0.9 |

The rows illustrate the classification the numbers support: on MI355X the kernel is at the power limit with matrix
units 58% busy and waves waiting most of the time; on MI325X and MI210 fewer than one wave per SIMD is resident and
the matrix units idle, so occupancy and latency come before anything else. All three report 2.67 bank-conflict cycles per LDS
instruction at default knobs, which the static LDS model (`jitkc-tools lds`) should be able to explain.

### 3.3 Counters, RDNA 3 (gfx11; verified on gfx1101)

| Metric | Formula |
|---|---|
| Effective clock | `GRBM_GUI_ACTIVE / t` |
| Matrix instructions | no counter: `N_mat = F / (2 · 16 · 16 · 16)` for 16x16x16 WMMA, or loop count × trip count from `isa_stats.py` |
| Other VALU per matrix instruction | `(SQ_INSTS_VALU − N_mat) / N_mat` |
| LDS, SALU, vector memory per matrix instruction | `SQ_INSTS_LDS / N_mat`, `SQ_INSTS_SALU / N_mat`, `(SQ_INSTS_TEX_LOAD + SQ_INSTS_FLAT) / N_mat` |
| L2 hit rate | `GL2C_HIT / (GL2C_HIT + GL2C_MISS)` |
| Bytes from DRAM | `FETCH_SIZE` (sums `GL2C_EA_RDREQ_{32,64,96,128}B`) |
| LDS bank conflicts | `SQC_LDS_BANK_CONFLICT / SQC_LDS_IDX_ACTIVE` (the SDK's `LDSBankConflict`) |
| Wait shares | `SQ_WAIT_ANY / SQ_WAVE_CYCLES`, `SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES` |
| Occupancy | the SDK's `OccupancyPercent` |

Example (V710): other VALU 0.16, LDS 1.75, SALU 0.13 and vector memory 0.28 per WMMA; L2 hit 66%; 619 MB read from
DRAM; no LDS bank conflicts; waves wait 48% of their cycles, 21% on LDS; occupancy 31%; power-capped at 129 W.

RDNA 4 (gfx12) has no usable counters with the ROCm release probed; use §3.1 plus thread trace, which works there.

### 3.4 Power and the power-capped ceiling

| Metric | Formula | Source |
|---|---|---|
| Power state | median `SOCKET_POWER` / socket power limit; throttle status | `amd-smi metric -p` during a sustained run; `amd-smi static --limit` |
| Clock state | median graphics clock (mean over XCDs) / maximum clock | `amd-smi metric -c` during the same run |
| Matrix ceiling | rate of the register-only variant of the same atom and dtype, sustained, with its own power and clock | a `probe` knob on a matrix-core kernel |
| Ceiling fractions | `achieved / matrix ceiling`; `clock / max clock`; `power / limit` | the three above |

The decomposition `achieved ≈ rate(atom, max clock) · (clock / max clock) · matrix busy` accounts for the MI355X
numbers within about 5%: 1258 TFLOP/s for the 32x32x8 atom at 2.4 GHz, times 0.80 for the clock and 0.58 for matrix
busy, gives 580 TFLOP/s against 585 to 611 measured.

## 4. Options

### (a) Runbook only

A page per platform and GPU family with exact commands, the verified counter groups, the formulas of §3 and the traps
of §2.4.

- **Value.** Shares what the probes found; no code to maintain; works for any kernel and any harness.
- **Cost.** Every session recomputes the same ratios by hand, from output whose formats (CSV, a SQLite database,
  Perfetto traces) and defaults differ between rocprofv3 releases. The traps are exactly the kind a reader
  misses: a dropped counter produces a plausible table with a missing row; a clock taken from a counter run is wrong on
  a power-capped part; a formula copied from CDNA is wrong on RDNA.
- **WSL and Windows.** The runbook says what cannot be measured there and points to native Linux.
- **Design fit.** Good: documentation beside the compiler.

### (b) Thin `jitkc-tools profile`

A command beside `jitkc-tools run` that, for one variant:

1. compiles it in the parent process and runs the GPU part in a child that loads only the HIP runtime and the code
   object (no compile worker in the profiled process, one variant per process, so the trace name is unambiguous);
2. runs the child under rocprofv3 once per counter group from a per-family table, with a timeout per group, and checks
   that every requested counter came back;
3. runs a sustained timed loop while sampling power and clocks, and optionally the family's register-only ceiling
   variant (cached per machine, GPU, driver, atom and dtype);
4. writes a JSON record (`jitkc.profile/v0`) next to `jitkc-tools run`'s: environment (ROCm and rocprofv3 versions, GPU,
   driver), raw counters, the derived metrics of §3, power and clock, and an explicit `unavailable` reason for
   anything not measured;
5. prints a one-line summary in the form the decision journal uses.

- **Value.** The journal's "Before" and "After" become one command each, measured the same way every time; the traps
  of §2.4 are handled once, in code, with a test.
- **Cost.** A counter table per family that must follow ROCm releases (names, groups that fit), and output parsing
  that follows rocprofv3's formats. Bounded: about twenty counters, three families of formulas, one profiler. The
  table is data, checked by a script against `rocprofv3-avail` output, so a release that renames a counter fails a
  check instead of a measurement.
- **WSL and Windows.** No profiler backend: the record carries §3.1 only (time with the host timer, static loop mix,
  resources) and the reason, and the command succeeds. A Windows backend (RGP) is added only if the Windows trial
  (open question 2) shows HIP capture works.
- **Design fit.** A development tool in `tools/`, Python like `jitkc-tools run`; nothing enters the compile path. No test
  runs a profiler: the derivations are tested on recorded counter files from these probes (no GPU needed), and
  the counter table is validated like the other KB data.

### (c) Something larger

Examples: wrapping rocprof-compute, a profiling service that stores results across machines, automated thread-trace
analysis, a GUI.

- **Value.** Deeper analysis (memory charts, per-instruction stall attribution) than the loop asks for routinely.
- **Cost.** rocprof-compute needs a Python environment that is often missing and its output layout has changed
  between versions; thread-trace decoding depends on a separately shipped decoder library (missing in one install
  probed). Each is a dependency that breaks independently of jitkc.
- **WSL and Windows.** Nothing extra works there.
- **Design fit.** Poor: a second product inside a compiler project.

## 5. Recommendation

Both (a) and (b), in this order, each step gated on the previous one.

1. **Runbook** (`kb/playbooks/profiling.md`): §2 and §3 of this page turned into commands, including the separate
   counter and power runs, the verified counter groups per family, how to compute each ratio, and the traps. It is
   useful on its own and is the specification for step 3. Gate: a session on one CDNA and one RDNA target
   reproduces the example tables from the runbook alone.
2. **Fix the exit hang** independently of any tool: `jitkc-tools run` stops its compile workers (destroys its context) before
   exit, or a documented environment switch does. Gate: `rocprofv3 --kernel-trace -- jitkc-tools run … --dry-run` exits.
3. **`jitkc-tools profile`, counters and power only** (steps 1, 2, 4 and 5 of option (b)): CDNA first, where the counters are
   richest and the power cap matters most, then gfx11. Gate: the record reproduces the hand-computed tables of §3 on
   gfx950 and gfx1101, and on WSL it returns the §3.1 record with the reason instead of empty profiler output.
4. **Ceiling variants**: a `probe` knob that keeps only the matrix loop, on one MFMA and one WMMA kernel, and
   the ceiling cache. Gate: ceilings recorded for one CDNA and one RDNA target.
5. **Not now**: rocprof-compute integration, automatic thread-trace or PC-sampling analysis (runbook commands only),
   RGP on Windows (after the trial).

### Recording results in the decision journals

The journal template's "Before" and "After" fields take the summary line, with the record file named so the full
numbers are recoverable. For example:

```
- Before: 0.236 ms (582 TFLOP/s), 50% of the register-only ceiling for this atom, matrix busy 58%; MI355X at
  1400/1400 W, 1.91/2.40 GHz (power-capped); per MFMA: VALU 1.11, LDS 0.75, SALU 0.47, L1→L2 reads 3.85; L2 hit 74%; LDS conflicts 2.67 cycles
  per LDS instruction; 3.0 waves/SIMD. Method: jitkc-tools profile (rocprofv3 1.4.1, ROCm 10.1), record <file>.
```

Findings that hold for a target rather than a kernel (the ceilings of §2.2, the per-instruction busy cycles, the
counter traps) go to `kb/gpu/<target>.md` with a `VERIFIED(jitkc-tools profile)` label, per the notes policy.

## 6. Open questions

1. **gfx12 counters.** Are the zero values a ROCm 10.1 defect, a permission or driver setting, or a property of the
   consumer board? Retest with another ROCm release and on a second gfx12 board before writing RDNA 4 formulas.
2. **Windows.** Does RGP capture HIP dispatches of code objects loaded with `hipModuleLoadData`, and resolve their
   ISA? Do HIP events work there? Which power and clock readings can a script obtain? To be tried on a Windows
   gfx1151 machine.
3. **Native-Linux gfx1151.** Counters are expected to match gfx1101; on an APU the meaning of socket power (GPU only or
   package) decides whether the power-capped ceiling is measurable.
4. **Variant names.** Should the compiler give each variant a distinguishable symbol (for example a key suffix), or is
   one variant per profiled process enough? A suffix changes code-object bytes and the AOT flow, so it is a compiler
   decision; the tool does not need it.
5. **Source column of the thread-trace decoder on other families.** It shows jitkc line tables on gfx950 (§2.5);
   gfx90a and gfx12 decode thread traces too but were not traced with line tables.
6. **gfx1250.** Counter definitions exist in the profiler library; nothing could be run.
7. **Sharing the counter table.** The hipDNN benchmarking tool keeps its own per-family counter sets (CDNA only, with
   the gfx90a spelling `TCC_EA_RDREQ_sum`, which other CDNA families report as missing). One verified table used by both
   would avoid diverging copies.
