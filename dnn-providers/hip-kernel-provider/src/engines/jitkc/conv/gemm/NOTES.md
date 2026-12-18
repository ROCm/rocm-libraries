# conv_gemm notes

Design (algorithm, knobs, planner, precision, measured status): [DESIGN.md](DESIGN.md). This file is the dated
journal.

## Scope and members

- Operation: 1x1, stride-1, unpadded, ungrouped convolution forward and backward data as one GEMM; packed NHWC /
  NDHWC or NCHW / NCDHW activations, the K x C filter; fp32, fp16 and bf16, f32 accumulation, one rounding.
- Member kernels: `conv_gemm.jitkc`, one kernel file for two descriptors, `conv_gemm_fwd.jitkcd.json` and
  `conv_gemm_bwd.jitkcd.json` (knob `dir`), on `std.block.gemm`. hipDNN engines `jitkc:conv_gemm_fwd`,
  `jitkc:conv_gemm_bwd` (JIT only). Split plans end with `common/kernels/conv_split_reduce`.
- Targets: MFMA gfx908, gfx90a, gfx942, gfx950; WMMA gfx11, gfx12 (16-bit types), gfx1250 (16-bit and exact fp32;
  compiled only); the fma tile on every target.
- KB pages relied on: `kb/language/reference.md`, `kb/language/modules.md`, `kb/language/pitfalls.md`,
  `kb/gpu/cdna-common.md` (buffer limits), the std module headers (`std/block/gemm.lua`, `std/lds.lua`,
  `std/buffer.lua`, `std/index.lua`).

## Findings

- A copy plan whose tile has fewer chunks than threads (64 x 16 16-bit elements on 256 threads) gives the idle
  threads rows past the tile; `std.lds` `Plan:load_global` loaded them anyway, past the end of the matrix. Fixed in
  std (idle chunks read the tile's first chunk); this kernel's loaders mask idle chunks to out-of-range buffer
  offsets. Scope: every std.copy / std.block.gemm user. VERIFIED(code reading; the go/no-go fault on gfx942 fits
  it). Evidence: journal 2026-12-05 "hipError 700 root causes".
- Without a scheduling fence between reduction steps, the fma tile's LDS reads of every step are hoisted to the
  loop top: 238-271 VGPRs on gfx942 / gfx90a for a 64 x 64 f32 tile against about 100 on gfx1151; with one
  `sched.barrier` a step, 78. 16-bit fma tiles stay high (about 250 on CDNA: the conversions become v_fma_mix with
  their sources kept live). Scope: CDNA, fma tile. VERIFIED(compile resources). Evidence: journal 2026-12-05
  "fma tile registers".

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| One GEMM over NHWC positions | A = activation rows, B = filter; no gather | packed NHWC | `conv_gemm.jitkc` layout cl | shipped | hip kernel provider explicit-GEMM engines (one-by-one pixel rows) |
| One GEMM over NCHW positions across images | B columns = (n, s), decoded with a magic divisor per chunk, invariant over the k-loop | packed NCHW | layout cf | shipped | GEMM-CONV study §5 (cross-image tile); CUTLASS FastDivmod via `std.index` |
| Transposed operand packed in registers | vec rows x kv reductions loaded, kv-element LDS stores | backward-data filter, NCHW activation, NCHW backward-data filter | loader mode xc | shipped | model reasoning (fewer LDS stores than element scatter) |
| Masked buffer loads | out-of-range rows, idle chunks and the reduction tail read 0 | every tile | loaders | shipped | `std/buffer.lua` |
| 64-bit window base per tile | 32-bit offsets inside a tile's window | tensors past 2^31 elements (NHWC) | activation, output, partials | shipped | lane rules (parameter widths) |
| Split-K, fixed-order reduce | f32 partials laid out like the output | under-filled grids | knob split, planner | shipped | `../igemm` (igemmSplitsFor), `common/kernels/conv_split_reduce` |

## Decision journal

### 2026-12-05  hipError 700 root causes (go/no-go gemm_blocks)  [closed]
- Hypothesis: the go/no-go run's hipError 700 on gemm_blocks came from 32-bit offsets past 2^31 (split-K) and from
  an out-of-bounds read (s64x64k16 on the long-reduction shape).
- Source: the run's logs (fault kernel names and grids); `tests/kernels/gemm_blocks`; `std/lds.lua`.
- Scope: gemm_blocks and every std.copy user, all targets.
- Before: the split-K reduce faulted with a grid of 603,979,776 threads (splits x M x N past 2^31: `ws[k * M * N +
  i]` in i32); later "hipModuleLoadData: hipError 700" lines were the sticky error of that fault. s64x64k16
  faulted in gemm_blocks itself: its 64 x 16 tiles have 128 chunks for 256 threads and the idle half loaded rows
  past the matrix.
- Change: 64-bit split offsets in gemm_blocks and its reduce, applicability for its 32-bit element offsets; std.lds
  idle chunks read in bounds (jitkc core commit). conv_gemm masks idle chunks and every edge with buffer offsets.
- After: compiles (no device run on the laptop); the device check is in the staged correctness job.
- Decision: keep.
- KB used: `kb/language/reference.md` (nsw on i32 arithmetic).

### 2026-12-05  fma tile registers  [closed]
- Hypothesis: the fma tile's VGPRs on CDNA come from LDS reads of all reduction steps hoisted above the FMAs.
- Source: model reasoning (the steps are unrolled straight-line code; nothing orders them).
- Before: 238-271 VGPRs (gfx90a / gfx942, f32, 64 x 64 x 32).
- Change: `llvm.amdgcn.sched.barrier` after each 4-element step.
- After: 78 VGPRs (f32); 16-bit tiles unchanged (about 250: v_fma_mix keeps sources live).
- Decision: keep; the 16-bit fma tile is the floor tier (matrix-core tiles serve 16-bit on every matrix target).
- Follow-ups: convert 16-bit LDS reads to f32 once per step into a packed register tile.
- KB used: none (ad hoc).

### 2026-12-08  transposed-load order and the backward-data regression  [open: measuring]
- Hypothesis: the 8-byte, reduction-first transposed load (3eb7d1c0a2a) slowed NHWC backward data, whose filter is
  read transposed by every tile.
- Source: gfx942 measurement 68817172 (kernel traces; its counter and ATT passes collected nothing, see the harness
  note below); ISA of the shipped code objects (`llvm-objdump`), 128 x 128 x 32 one-stage bf16 backward, NHWC.
- Scope: every transposed operand: the backward-data filter (NHWC: B; NCHW: A) and the NCHW activation (B).
- Before: the same tile on a large-image NHWC backward-data layer ran its main kernel in 1315.7 us at 8959063cdb0
  and 1710.0 us after the change (+30%); a forced sweep of every mma tile gave 1.363 ms (old best) against 1.645 ms
  (new best). NCHW backward data with both operands transposed got faster with the same tile (autotune 0.300 to
  0.264 ms). The extra kernel on the backward side of that trace (one dispatch, about 640 us) is the harness's
  one-time fill of the 2.4 GB output buffer (`__amd_rocclr_fillBufferUnAligned`), outside the timed loop; the BLAS
  side has it too.
- ISA (gfx942, same tile): the old order loads the filter tile with 8 `buffer_load_dwordx4` and stores it with 16
  `ds_write2_b32` (bank-conflicted); the new order with 16 `buffer_load_dwordx2` (each wave reading 64 bytes of 8
  reduction rows: half of each 128-byte line) and 4 `ds_write2_b64` + 8 `ds_write_b64`; 174 against 168 VGPRs.
- Change: knobs `xa` / `xb` (red: the new order, the default; row: the old order). The row order compiles to the
  old code object instruction for instruction. Catalog: f32 256 x 128 x 16 and 128 x 256 x 16 one-stage tiles and
  a 16-bit 256 x 256 x 32 one-stage tile (the BLAS kernels on the same NCHW layers use 256 x 96 to 288 x 128 f32
  and 256 x 224 f16 macro tiles; ours stopped at 128 x 128).
- After: staged measurement (sweep of every tile and the order variants on the four worst shapes; counters and ATT
  of red against row, BLAS against conv_gemm).
- Decision: pending the measurement; the planner then derives the order per operand and layout.
- Harness note: the counter and ATT passes of 68817172 each started a new autotune and filtered counters by kernel
  name; profile_ab's working passes reuse the trace pass's plan and collect every kernel. Their rocprofv3 output
  went to a file the harness's error scan did not read, so the cause is not in the shipped logs. The next job runs
  the passes as profile_ab does, probes the four forms once, and keeps each empty pass's files and output.

### 2026-12-08  NCHW LDS bank conflicts; transposed-load order rule  [open: measuring]
- Source: gfx942 measurement 68818049 at 193ac56c257 (counters: SQ_LDS_BANK_CONFLICT / SQ_LDS_IDX_ACTIVE, MFMA
  busy, VMEM; traces; a forced sweep with the order variants), ISA of the shipped code objects, and a bank model of
  the main loop (an out-of-tree script, ldsmodel.py: 32 banks of 4 bytes, an instruction's
  lanes served 128 bytes at a time, a group costing the most distinct dwords on one bank).
- The model reproduces the measured conflict share of all seven measured tiles to three digits (f32 NCHW 0.824,
  0.824, 0.841; f16 NCHW backward red 0.400, row 0.850; bf16 NHWC backward red 0.455, row 0.769). The conflicts
  are the MFMA fragment reads, not the transposed stores: f32 reads 8-way (32x32x2 atom, rows 40 dwords apart),
  16-bit reads 2-way. f32 LDS waits were 29-39% of wave cycles (BLAS: 0.2%); 16-bit 2%.
- Change: f32 matrix-core tiles on the 16x16x4 atom with rows padded by 2 elements (model: no read conflicts; the
  BLAS kernels on the same layers use 16x16 f32 MFMA, the forward one with LDS pad 2 on its transposed operand);
  stores claim only the alignment the padded rows keep. Compiles without scratch or spills on gfx908, gfx90a,
  gfx942, gfx950.
- Order rule (same sweep): the NHWC backward-data filter loads faster in the row order (1309 us against 1619 us on
  the same tile); NCHW operands in the red order (264 us against 296 us). Knobs `xa` / `xb` gain `auto` (the
  catalog's value), which picks it.
- Not changed: the larger tiles of 193ac56c257 did not help NCHW f32 (fwd 337 to 335 us; bwd 420 to 510 us); the
  MFMA instruction count gap against BLAS is the atom size (32x32x2 against 16x16x4), not lost work.
- Harness: counters failed in 68817172 because the passes filtered by kernel name (`--kernel-include-regex`
  collects nothing here: the probe of 68818049); ATT failed because dnnb's SIGINT restore raises under the thread
  trace (`signal.signal(SIGINT, None)`), killing the process before rocprofv3 writes the trace; profile_ab's
  "mem" counter group exceeds the hardware in one pass. All three fixed in gemm_prof.py.
- After: staged measurement meas3 (the f32 layout against 193ac56c257's on the same tiles; BLAS against conv_gemm).

### 2026-12-08  gfx1250 matrix tiles  [open]
- Hypothesis: std.block.gemm runs gfx1250's std.mma atom with no kernel change; fp32 gets matrix cores through the
  exact 16x16x4 atom.
- Change: the atom constraint admits gfx1250 (any dtype) with `bk` a multiple of the atom's K (32, fp32 4); the
  shipped catalog rows that pass it ship there (wave32's 64-accumulator bound applies).
- After: `jitkc hipdnn --arch gfx1250` ships 58 UKDs a direction (40 matrix-core: 14 f16, 14 bf16, 12 fp32; gfx1201
  unchanged at 54). An 8-config sample compiles with no spills (106-191 VGPRs). The host test checks gfx1250 serves
  the 16-bit and fp32 tiles and declines `bk` 16 on the 16-bit atom. COMPILED; not yet run on gfx1250.
- Decision: pending the emulator and hardware runs; the planner's gfx1250 split model was in place.

### 2026-12-08  f32 transposed operands k-major; 16-bit order rule from measurement  [open: measuring]
- Source: gfx942 measurement 68819751 at dc09889578b (counters; ATT of conv_gemm on every item and of the BLAS
  kernel on the f16 NCHW backward layer; the others' waves missed the traced CU), the forced sweeps of 68818049 and
  68819055 with the order variants.
- f32 NCHW backward (0.55x BLAS after the LDS-read fix): per wave, 384 8-byte transposed loads stalled 72k of 235k
  cycles at issue, 608 `v_mov` (the register transpose) and 24k cycles at the barrier; about 64 vector-cache
  accesses per VMEM read against BLAS's 22. Both operands are transposed, in the red order (8-byte chunks).
- Change: f32 matrix-core tiles keep transposed operands k-major in LDS ([reduction][rows + 16]): 16-byte loads
  along the contiguous rows, one 16-byte store a chunk, no register transpose; bank model: no read or store
  conflicts. The block's layout object for that operand is replaced (same frag_base / frag_at contract). Compiles
  without scratch or spills on gfx908, gfx90a, gfx942, gfx950; LDS 28 KB for 64 x 128 x 32 one-stage (the replaced
  row-major arrays are not allocated).
- 16-bit tiles are global-load bound: the f16 NCHW backward 256 x 256 tile stalls 67k of 183k cycles a wave at the
  barrier and 49k at 8-byte load issue (BLAS: 1.3k and 0.3k; 66 vector-cache accesses per VMEM read against 17).
  BLAS loads 16 bytes along the contiguous dimension, stores untransposed (`ds_write_b128`) and gathers fragments
  with `ds_read_u16` / `ds_read_u16_d16_hi`. Next: the k-major tile for 16-bit with gathered (gfx942) or
  transposing (gfx950) fragment reads.
- Order rule: the "row for the NHWC backward-data filter" rule of dc09889578b was wrong on two of the three NHWC
  layers. 40 same-tile pairs: row wins where its chunks hold at least 2 reductions on a 256-thread tile, red
  elsewhere (see DESIGN.md). `auto` derives it; no knob added.
- Harness: ATT works with the ".*NAME.*" kernel filter (the word-bounded one selects nothing); the TA/TCP counter
  group is split again (error 38).
- After: staged measurement meas4.

### 2026-12-08  16-bit transposed operands k-major; std.block.gemm caller layouts  [open: measuring]
- Source: gfx942 measurement 68820225 at 1b435ef7976 (traces, counters, ATT of conv_gemm; the BLAS kernels' waves
  missed the traced CU except on the f16 NCHW backward layer); compiles of every MFMA catalog tile on gfx942.
- After the f32 k-major tile: f32 NCHW forward 0.97x BLAS (211.1 against 216.8 us), backward 0.75x (178.8 against
  238.4 us); the same tiles row-major against k-major: forward 235.1 to 211.8 us, backward 327.1 to 240.1 us.
- Bug in 1b435ef7976: the k-major arrays were allocated next to std.block.gemm's own, and the compiler kept the
  unused ones on some tiles: four f32 catalog tiles failed to compile on gfx942 (LDS past 64 KB).
- Change (jitkc core, separate commit): std.block.gemm takes `layout_a` / `layout_b`, a caller's layout it
  allocates in place of its own, and reads fragments through the layout's `load_frag` (std.lds layouts: the same
  code objects, checked on gemm_blocks for gfx942 and gfx1151).
- Change (conv): MFMA tiles keep a transposed operand of order `auto` k-major for 16-bit too: 16-byte loads along
  the rows, one store a chunk, the four reductions of a fragment gathered (`ds_read_u16`, as the BLAS kernel on
  the f16 NCHW backward layer does). Every MFMA catalog tile compiles on gfx942 (78 vectors: forward NCHW, backward
  NCHW and NHWC, f32 and f16) without scratch or spills, at most 56 KB of LDS.
- f32 NCHW backward, what is left (ATT, per wave): MFMA instructions carry 49% of the cycles (mostly stalled),
  VALU 18% (the reduction-tail selects of every load, every step), LDS 12%, global loads 9%.
- After: staged measurement + perf round.

### 2026-12-08  f32 backward data: occupancy  [open: measuring]
- Source: gfx942 perf round 68820432 at 838b44e1643 (54 shapes; usage-weighted best BLAS / conv_gemm 0.982, time
  ratio 0.978, validation 51 of 51) and its forced sweep of every f32 tile on the f32 NCHW backward-data layer with
  the most usage weight.
- That layer: 0.2316 ms against 0.1998 ms (BLAS), 90.5 against 105 TFLOP/s: 55% and 64% of gfx942's f32
  matrix-core peak (163.4 TFLOP/s); it moves about 0.21 GB (0.9 TB/s), so it is compute-bound for both.
- Sweep: the bk 32 one-stage 128 x 64 and 64 x 128 tiles are fastest (0.266 / 0.276 ms, about 210 VGPRs and 28 KB
  of LDS: two waves a SIMD); the tiles at one wave a SIMD are 12-13% slower (128 x 128 x 32 one-stage, 272 VGPRs;
  128 x 64 x 32 two-stage, 57 KB of LDS); 256-wide tiles slower still. The k-major tile beats both overrides
  (red, row) on every tile. With the loop lean (per two k-steps: 128 MFMA, 24 VALU), occupancy is the lever.
- Change: one-stage bk 16 tiles 64 x 64, 64 x 128, 128 x 64 and 128 x 128 (82-168 VGPRs, 10-18 KB of LDS: three
  to six waves a SIMD; no scratch or spills on gfx90a, gfx942 and gfx950, both directions and layouts).
- After: staged measurement.

### 2026-12-08  f32 occupancy result; scheduled main loop (design note, not implemented)  [decision: user]
- Source: gfx942 measurement 68821202 at 7cd69f8b229 (forced sweep of every f32 tile on six f32 NCHW layers;
  counters and ATT of matched tiles).
- The one-stage bk 16 tiles are the fastest on all six layers, 3-11% ahead of the best bk 32 tile (forced sweep);
  matched on the backward-data layer with the most usage weight, 128 x 64 x 16 runs 223.1 us against 227.5 us for
  128 x 64 x 32 and 181.2 us for BLAS: 58% of the f32 matrix-core peak against BLAS's 71%. Resident waves rise
  about 1.6-2.2x, MFMA-busy cycles only 3-12%; BLAS reaches higher MFMA busy with far fewer waves (1152 a dispatch
  against 5000-10000). The gap is
  the MFMA work a wave keeps in flight, not occupancy.
- Design note: where schedule control would live. std.block.gemm's `compute` reads every fragment of a k-step and
  then issues its MFMAs; nothing orders them against each other or against the next step. The pieces:
  - fragment double-buffering in `compute`: the reads of step kk + 1 issued before the MFMAs of step kk (two
    fragment sets in registers), so a wave always has MFMAs whose operands are resident;
  - an interleave pattern over that body (std.sched.region exists: a sync group of n LDS reads per MFMA in one
    basic block), chosen from the atom's latency and the per-wave tile;
  - larger per-wave tiles (more independent accumulators a wave) once the loop overlaps; today they lose because
    one wave a SIMD cannot hide a serial read-then-MFMA step;
  - a way to state which of these the block applies (a `schedule` table in `gemm.new`, default the current order,
    so other users keep their code objects).
- What it needs from jitkc: sched_group_barrier patterns honoured in the emitted order for MFMA and DS reads
  (std.sched says they are hints; the order must be checked in the code object), and a way to keep two fragment
  sets live without the register allocator serialising them (VGPR budget per tile, measured per target).
- Decision: the user's (std / compiler-level work). Not started.

### 2026-12-08  Scheduled main loop, step 1: fragment prefetch (measured)  [decision: user approved the work]
- Source: gfx942 measurement at aa0946d7403 against 560ed585457 (forced sweep, matched tiles, counters, ATT).
- std.block.gemm `overlap` (3271936e6f1): next k-step's fragments read between the current step's MFMAs.
- Result: neutral within the ±5% matched-pair noise. Best tile per layer: f32 +0.2 to +7.9% (one layer -4.5%),
  16-bit within ±1.2%. The f32 backward-data layer with the most usage weight: 216 us (59% of the f32 matrix-core
  peak) against BLAS's 181.4 us (71%). ATT: MFMA-dependency stalls fall 6-17%; barrier, VALU and LDS stalls rise:
  the tile still waits for a barrier, its writes and a second barrier between MFMA runs.

### 2026-12-08  Scheduled main loop, step 2: fused compute and next-tile commit (staged)
- Change: two-stage MFMA tiles defer tile t's compute to tile t + 1's commit and run both as one region
  (std.block.gemm `compute_fused`): MFMAs with the next step's reads and the next tile's LDS writes between them,
  one barrier before the last k-step, the next tile's first fragments read under that step and carried in
  registers. MFMA tiles load two tiles ahead. Two-stage bk 16 f32 tiles 128 x 64, 64 x 128 and 64 x 64 join the
  catalog; the descriptor declines a tile whose stages' LDS exceeds the target's.
- Code object (gfx942, f32 128 x 64 x 16 two-stage, backward data NCHW): one barrier a tile, the writes between
  MFMAs, 98 VGPRs, 28 KB LDS, no spills. Whole catalog (232 objects a target, gfx942 and gfx950): no spills or
  scratch. gfx1250 (WMMA) code objects are unchanged.
- After: ABAB-alternated matched pairs (median and spread) against step 1, f32 and the 16-bit NCHW items.
- Result (gfx942, ABAB, 9 rounds, speedup old / new): the old two-stage loop becomes the fused one: #16
  128 x 128 x 16 1.111 (1.107-1.113), #37 1.073, 16-bit NHWC 1.02-1.06. Against step 1's best one-stage tile the
  fused two-stage twin ties on long reductions (#16 1.004, #37 1.001, #3 1.056) and loses on short ones (#14 0.947,
  #18 0.972, #39 0.884 with 4 k-tiles). Cause: two LDS buffers halve occupancy (128 x 64 x 16: 2 waves a SIMD
  against 4), and the one-stage loop hides its barriers and a workgroup's prologue and epilogue with the other
  waves; at equal occupancy (128 x 128 x 16, 1 wave a SIMD both) fusion gains 7-11%. One-stage code objects are
  unchanged (byte-identical; control pair 1.006), so autotune keeps them where they win. bf16 NCHW #31 0.981 and #9
  0.957: depth 2 rounded 3 and 5 k-tiles up to 4 and 6, a padding tile of MFMAs on zeros.

### 2026-12-08  Padding tile not computed; step 3: one-workgroup-a-CU f32 tiles (staged)
- The last tile's compute runs only where it holds part of the reduction (std.pipeline.kloop `last`, and the fused
  loop's final compute): the padding tile costs its load and LDS write.
- Two-stage f32 256 x 128 and 128 x 256 bk 16 (gfx942: 248-265 VGPRs, 52-54 KB LDS, no spills; the loop runs 128
  MFMAs a tile with one barrier). The LDS gate uses the kernel's real row pad (2 on f32 matrix-core tiles), which
  admits them.
- After: ABAB against step 1's best one-stage tiles on the six f32 layers, the bf16 NCHW items, BLAS; ATT and DRAM /
  L2 counters on #16 (BLAS against 256 x 128 x 16).

### 2026-12-09  Step 3 measured: the tail round; Stream-K design; chunked sums  [decision: coordinator]
- Source: gfx942 measurement at 0580a1c475d (ATT, counters, ABAB against step 1's one-stage tiles).
- 256 x 128 and 128 x 256 f32 two-stage lose 5-29% on the f32 layers: their 313-314 tiles run two rounds on 304
  CUs, the second nearly empty. Inside a round the matrix pipe is 83-87% busy (long reductions); 128 x 64
  two-stage is 89% busy but also runs a 69%-filled third round. BLAS runs one round (288 workgroups).
- Padding tile skipped: #31 bf16 1.000, #9 two-stage 0.992, #9 one-stage odd tiles +5.2%.
- Decision: deterministic Stream-K tail (DESIGN.md "Stream-K tail"), split-independent by chunked sums. Chunked
  sums on fused f32 tiles only: on gfx942 no f32 tile loses occupancy; 16-bit tiles would (128 x 128 x 16
  backward 3 to 2 workgroups a CU; 34 tiles on gfx950) and need no tail fix.

### 2026-12-09  Stream-K tail implemented (staged for measurement)
- Kernel stages main / unit / reduce of the same descriptor (knob `stage`; catalog entries fix main, so every UKD
  name gains `_stage=main`; the engine is unreleased). Unit and reduce take the tail from their grid, no argument.
- Plan: region `sk_partials` bounded per target; runtime schedule decided at the first execute on a device from its
  CU count and the compiled launch's occupancy (shared engine: RuntimeSchedule, per-launch grids, i32 kernarg
  slots), logged at trace level.
- Checks: main-stage code objects of every variant unchanged by the stages (compared against the chunked-sums
  commit on gfx942 and gfx950); unit / reduce compile on gfx90a, gfx942, gfx950, both layouts and directions, no
  spills. Bit-equality of Stream-K on and off: the kernel test's stream-k runs, on the next gfx942 round.
- Verified (gfx942 run 68823175 at 95cd6eeb184): the kernel test's four Stream-K runs (forward and backward, NHWC
  and NCHW, 128 x 64 x 16 two-stage, a 3-tile tail of 3-5 chunks) are byte-equal to the whole runs, max error
  against the reference 2.3e-6 or less; the provider tests of conv_gemm, conv plans, the kernarg template and the
  launch limits pass (160).

### 2026-12-09  Stream-K measured: the reduce; pieces; chunk minimum
- meas10 / skdiag (gfx942, 6054baa16d0): with Stream-K on, executes ran 0.48-0.89 of the unsplit plan. Per kernel
  (#16-class, 256 x 128): main 173.6 us, unit 23.5 us, reduce 248.3 us against 301.7 us unsplit; the reduce ran
  one workgroup a tail tile with each chunk's load waited on before its add (latency-bound, ~1000 serial round
  trips a thread). Without it Stream-K already wins (197 against 302 us). Launch gaps ~0. Chunked main alone on a
  reduction of 256 (2-k-tile chunks): 17% slower (folds through AGPRs).
- gfx950 (meas10x): chunking costs 3-7% on 128 x 64 x 16 two-stage (4 to 3 workgroups a CU); Stream-K stayed off
  (the region allowed one partial a slot, so only tails under 1/8 of the slots split).
- Changes: reduce over many workgroups a tile with 4-element loads, every partial loaded before the adds; pieces
  with an in-register prefix (c = min(NC, slots / tail) >= 2); chunks of at least 4 k-tiles. Staged for gfx942 and
  gfx950.

### 2026-12-09  Twins: chunked and unchunked f32 two-stage tiles  [decision: coordinator]
- meas11 (gfx942, 337f5aa16b8, sktrace): reduction 1024 layers gain with Stream-K (#16-class 256 x 128 1.43 against
  the unchunked tile); reductions of 256 lose 4% (the tail round they save runs at ~0.6 of a full round; unit plus
  reduce ~29 us; the chunked main costs 4-10% on every tile, 3.5% with no fold at all on 256 x 128).
- meas11x (gfx950): Stream-K off on most layers (last round over half full); chunking costs 2-15% there; #16-class
  256 x 128 with Stream-K 1.25; the one-stage tiles stay ahead on these layers (#16 171 us).
- Decision: knob `chunk` twins of the fused f32 two-stage tiles (9 a direction, 129 variants); autotune picks.
  The unchunked twin is byte-identical to the tile before chunked sums.
- Verified (gfx942 run 68824219 at 337f5aa16b8): the kernel test's 12 Stream-K runs (forward and backward, NHWC
  and NCHW, 2, 3 and 6 pieces of 6 chunks) are byte-equal to the whole runs, max error against the reference
  6.0e-6 or less; the provider tests pass (160).
- gfx950 (meas12x, 91428815cbd): autotune old against new, what users get: #16 1.000, #37 1.001, #3 1.013, #14
  0.988, #39 1.004, f16 control 0.993. Open near-tie: #18 0.960 (195.3 against 202.1 us). The old winner
  (64 x 128 x 16 two-stage) ships unchanged as the chunk-0 twin (byte-identical) and leads the forced sweep (209 us;
  three more tiles within 10%), so the gap is a different pick among near-ties or the autotune order bias (the
  twins change the candidate order), not a slower kernel. The harness now logs autotune picks; #18 rides along in
  the next gfx950 round.

### 2026-12-09  gfx942 twins round; chunked twin only for long reductions  [decision: coordinator]
- meas12 (gfx942, 91428815cbd), autotune old against new: #16 1.068, #3 1.050, #14 1.008, #18 1.038, #39 1.002,
  #37 0.950; BLAS against new: #3 1.459, #14 1.080, #18 1.010, #39 0.952, #37 0.969, #16 0.907. Twins chunk 0 to 1
  (Stream-K): #16 1.446 / 1.087, #37 0.976 / 0.927, #18 0.906 / 0.962.
- #37: the picks were not logged in that run (the harness logs them now). Its forced sweep's best is the one-stage
  128 x 128 x 16 (224 us), the best chunked twin 251 us; the new autotune's 228.7 us matches the forced best.
- Rule (b), from meas11 / 12 / 12x: the chunked twin wins only at kper 64 and loses at kper 16 everywhere; it is
  now applicable only for kper >= 64, so autotune is not offered it on short reductions.

### 2026-12-09  Landed state; conv_gemm optimization parked  [decision: user]
- Landed: 3184c014cb3 (jitkc_convs integration run 10).
- State against BLAS (gfx942, autotune, whole executes): #3 1.46, #14 1.08, #18 1.01, #37 0.97, #39 0.95, #16 0.91
  (DESIGN.md, Status); gfx950 against the engine before this work 0.96-1.01.
- Parked next steps: the output path (vector stores; the NCHW address path for #39); an
  XCD-aware raster (#37 / #14); the Stream-K unit stage's fixed cost (#16).

### 2026-12-09  TF32-class siblings (bf16x3, xf32)  [decision: user]
- Asked for: a TF32 form of conv_gemm, as the implicit-GEMM siblings (separate engines, note `tensor_core`,
  default-on, xf32 on gfx942, bf16x3 elsewhere).
- bf16x3 through the shared `conv_tf32_split` pass, not an in-kernel split: the split parts along the reduction
  turn the problem into the exact engine's bf16 GEMM over 3r (the planner passes C = 3C or K = 3K), so the 16-bit
  tiles, split-K, Stream-K and fusion apply unchanged. Splitting at the LDS store instead would cost an estimated 17 VALU
  operations an element a tile on CDNA (more than the bf16 MFMA time of the 3 products at bk 32); the pass costs a
  read and a 1.5x write of each operand. Revisit only if the pass dominates on the measured layers.
- xf32: rounding at the LDS store (once an element a tile) rather than at each fragment read (the igemm sibling's
  place): the fragments are re-read by every wave of the tile's row or column.
- Tolerance: one TF32-class row (0.04 at n_ref 4608) from a CPU replay of xf32's per-product error; bf16x3 sits
  about 70x inside it.
- Host checks: every descriptor compiles on its targets (gfx90a, gfx942, gfx950, gfx1201, gfx1250; xf32 gfx942)
  in both directions, layouts, chunk twins and Stream-K stages, zero scratch and spills; the exact engines' ISA is
  identical (gfx942 f32 main / unit / split); goldens; kernel-tree checks.

### 2026-12-09  TF32 rounds: gfx942 (68827877) and gfx950 (68827888)  [decision: pending]
- Correctness: integration run 11 green on gfx90a, gfx942, gfx950 (after 00ac598445a, the test UKDs' auxiliaries).
- gfx942, autotune, whole executes (speedup = other / ours): xf32 against exact #16 1.46, #37 1.37, #3 1.40,
  #14 1.63, #18 1.17, #39 1.22; bf16x3 against exact 0.79, 1.06, 0.75, 1.11, 0.36, 0.83; hipBLASLt TF32 against
  xf32 0.62 (89 against 143 us), 0.85, 0.51 (82 against 160 us), 0.95, 0.95, 0.86.
- gfx950: bf16x3 against exact #16 0.79, #37 1.19, #3 0.78, #14 1.18, #18 0.39, #39 0.93.
- xf32 at 126-151 TFLOP/s on #16 / #37 / #3 / #14 (xf32 peak about 650): host ISA of the picked 128 x 128 x 16
  one-stage tile (backward data, NCHW, gfx942): the loop (two k-tiles) has 64 xf32 MFMAs and 380 VALU, the exact
  tile 128 f32 MFMAs and 12 VALU. At the issue costs assumed here (16 cycles an xf32 MFMA, 4 a wave64 VALU) that is
  about 1000 MFMA cycles against 1500 VALU cycles: the RNE rounding at the LDS store (about 12 operations an
  element: the add, the NaN quieting, the selects) bounds the loop. hipBLASLt's TensileLite feeds f32 to the xf32
  MFMA without a rounding pass (source; this round captured no BLAS ISA or kernel names: ab stage only).
- bf16x3: the split pass costs about 12 bytes an element of the read activation; on #3 / #16 (41 M elements) that
  is 0.5 GB, 60-80 us at 6-8 TB/s, against losses of 47 (gfx950) and 67 us (gfx942); on #18 (164 M) about 2 GB, 250-330 us, against 316 us on gfx950. Short
  reductions with large outputs (#37, #14) win 1.06-1.19.
- Options for the user: (1) xf32 rounding: cheaper round-half-up, or truncation as hipBLASLt (error bound 2^-10
  an operand, tolerance row to re-derive); (2) bf16x3 not offered on gfx942, where xf32 is faster on every layer;
  (3) bf16x3 split in registers at the LDS store (no pass), for gfx950 and RDNA.

### 2026-12-13  16-bit MFMA tiles: rows padded by 4 elements, not 8  [done: static; speed pending A/B]
- Cause (static LDS audit of 14f65095679, Finding A): 16-bit MFMA tiles padded rows by 8 elements (16 bytes) to
  keep `ds_write_b128` aligned. The 32x32x8 fragment read is 8 bytes a lane; at a 16 x odd byte row pitch (80, 48,
  144 bytes) two rows of a read pass share each bank pair (2-way), at 8 x odd (72, 40, 136) every pass is
  conflict-free. With 8-byte rows the 16-byte stores split into `ds_write2_b64`, priced as the aligned b128.
- Change: PAD 4 on MFMA targets for 16-bit operands (fp16, bf16 and the bf16x3 `_tf32` siblings); WMMA, fma, f32
  (pad 2) and xf32 (pad 4, owned by the xf32 lane) unchanged. Stores already claim the alignment the rows keep.
- Model (check_lds_emitted --report, loop LDS cycles before -> after, floor after; no new spills; MFMAs a loop
  unchanged): fwd f16 256x128x32 gfx942 / gfx90a / gfx908 576 -> 384, gfx950 528 -> 336; bf16 128x128x16 192 -> 128;
  f16 64x64x64 360 -> 192 (= floor); bwd f16 256x128x32 436 -> 308 (gfx950 404 -> 276); bwd 64x64x64 232 -> 148
  (= floor); `_tf32` 256x128x32 as fwd f16. Every fragment read is conflict-free after; the remaining excess is the
  `ds_write2_b64` stores. VGPRs +2..+10 (256x128: 222 -> 232, still 2 waves a SIMD); LDS 4-11% smaller; occupancy
  unchanged (these tiles are LDS-bound on gfx942 / gfx90a).
- Speed: port-vs-port A/B staged (r3-lds); the earlier note that LDS waits were 2% of 16-bit wave cycles bounds the
  expected gain on compute-bound layers.

### 2026-12-13  gfx942 forward: the pad-4 loss is shape-specific, not a tile class; no gate  [decision: keep; jitkc LDS-model gap filed]
- Report: the port-vs-port A/B (old 14f65095679, new pad 4) had the f16 128x128x32 stages-1 forward tile 0.960x
  matched on gfx942. Repro (4 rounds each, m20 old/new, per-round spread), same node:
  - A long-reduction, wide-output 1x1 f16 NHWC layer (compute-bound, near MFMA peak): 128x128 s1 0.965
    (0.957-0.968), 128x128 s2 0.919 (0.918-0.937), 256x256 s1 0.984 (0.981-0.999), 256x128 s2 0.982
    (0.956-1.018; long 1.008).
  - Same tile class on other layers: bf16 128x128 s1 1.057 (1.045-1.077) and 1.004 (1.002-1.007).
  - Backward data on the first layer: 128x128 s1 1.032, 256x128 s2 1.034.
  - Engine level (autotuned): 1.014, 1.089, 1.006 forward; 1.041 backward.
- So the loss follows the layer, not the tile or `stages`, and only where both operands are row-major tiles (forward
  NHWC); autotune still lands above 1.0 on that layer. A gfx942-forward gate would give up +5.7 .. +8.9% elsewhere.
- Code: the k-loop differs only in the store form (8 `ds_write_b128` -> 8 `ds_write2_b64` a step, 144 -> 146
  VGPRs, same waits and schedule). The model prices the change at -128 LDS cycles a k-step (reads 8 -> 4 cycles each;
  each store 16 either way). Pad 2 (68-byte rows: `ds_write2_b32` stores, 2-way reads again) and `std.lds`
  swizzle "auto" (reads paired into conflicted `ds_read2st64_b64`) both model worse (384 / 360 vs 256 cycles).
- Most likely cause: on gfx942 a 2-way-conflicted `ds_write2_b64` at a 72-byte pitch costs more than the model's 2 x
  8 cycles, which shows only where the tile runs near MFMA peak (the first layer). Recorded in GAPS.md (r3-lds) for the
  jitkc LDS model; revisit the pad when the model is re-probed.

### 2026-12-14  xf32 tiles: rows padded by 2 elements, not 4  [done: static; speed pending A/B]
- Cause: the hipBLASLt comparison profile (gfx942 MI325X, #3 forward, NCHW, 128 x 128 x 16 one-stage) had 45% of
  LDS cycles bank-conflicted (SQ_LDS_BANK_CONFLICT / SQ_LDS_IDX_ACTIVE; hipBLASLt 0) and 14x its LDS waits; the loop
  is LDS-feed bound, so halving the VALU earlier did not reach the time. The 16x16x8 xf32 atom reads two f32 of one
  row a lane (8 bytes). At pad 4 (rows BK + 4 dwords apart, 4 mod 32) rows r and r + 8 of a 16-row read pass share
  a bank pair: 2-way. At pad 2 (2 mod 32) the 16 rows start on 16 distinct even banks: conflict-free. The in-source
  "2 mod 32 banks a K group, as above" carried the f32 16x16x4 reasoning over; it was not measured for xf32.
- Change: PAD 2 for xf32, as the exact f32 tiles (descriptor `pad` let 2; the planner's Stream-K LDS bound follows).
  With 8-byte rows the 16-byte tile stores become `ds_write2_b64`; on the NHWC forward tiles (both operands
  row-major) LLVM then kept more base VGPRs (128 x 128 x 16 one-stage 168 -> 170: 2 waves a SIMD for the 3 its LDS
  allows). Those tiles ask for the waves their LDS allows (`amdgpu-waves-per-eu`) where that is 2 or 3; at 4 the
  eight-wave 256 x 128 tiles spilled, and k-major tiles spilled under the request, so neither gets it.
- Model (check_lds_emitted, gfx942, loop LDS cycles before -> after, every catalog tile x layout x direction x
  chunk, 112 vectors): NHWC forward 384 -> 256 (128 x 128 x 16), 540 -> 288 (128 x 64 x 32, = floor), 192 -> 128
  (64 x 64 x 16); NCHW forward / NHWC backward 372 -> 308, 540 -> 372; NCHW backward (both operands k-major)
  unchanged. No spills or scratch anywhere, WGs a CU unchanged everywhere (one 64 x 64 x 16 vector 6 -> 7), VGPRs
  -6..+12.
- Lesson from r3-lds: the model's LDS saving becomes wall time only where LDS is the limiter; xf32 is such a case
  (profile above). The f16 pad-4 change lost 3-8% on one gfx942 NHWC forward layer where `ds_write2_b64` at a
  72-byte pitch seemed to cost more than modelled: the A/B includes NHWC forward layers for that reason.

### 2026-12-14  Raster: XCD-contiguous runs and an L2-sized group, derived by the planner  [done: static; speed pending A/B]
- Cause (hipBLASLt comparison, gfx942 MI325X, f32 #16 backward data, NCHW, 64 x 64 two-stage tile): 5.4x
  hipBLASLt's DRAM read requests and 4.6x its L2 misses. The grouped raster (8 row tiles; here 4, the row tiles)
  is right inside one L2, but the hardware deals workgroups round-robin over the 8 XCDs, so the 4 row tiles of
  each column (which share its activation panel) ran on 4 XCDs and each XCD's L2 read the panel from DRAM.
- Change: params `xcds` and `group` (planner `gemmRasterFor`; DESIGN.md "Raster"). The main stage gives XCD x the
  contiguous raster run [start(x), start(x) + count(x)) (count = total / xcds, +1 for the first total % xcds), the
  implicit-GEMM family's `xcd` order; split plans and one-L2 targets keep the order. `group` =
  round(sqrt(CUs an L2 x bn / bm)), clamped to the row tiles: the near-square block of tiles one L2 runs at once.
  No knob: both come from the device and the tile.
- Code (golden, descriptor defaults): +38 SALU, +8 VALU and +2 SGPRs outside the loop on gfx942 / gfx950 (the
  two divisions by `xcds`); RDNA and gfx1250 +1-4 instructions (group a runtime value); loops unchanged. Kernel
  tree test: every case on an 8-XCD order and a 3-row group (uneven runs, short last group).

### 2026-12-14  bf16x3: split in the kernel instead of the pre-pass? Evaluated, not implemented  [decision: wait for the block uplift]
- Question (hipBLASLt comparison, item 7): hipBLASLt's gfx950 FAST_TF32 splits f32 operands into bf16 hi / lo in
  registers (144-178 VALU a loop); conv_gemm runs `conv_tf32_split` first (about 12 bytes an element of extra
  traffic) and then a plain bf16 tile over the tripled reduction (default tile loop: 16 MFMAs, 14 VALU).
- Cost of the split at the LDS store, bit-identical to the pre-pass (`convc.bf16`: hi_sat with its med3 clamp, lo,
  finite, the NaN / Inf rules): the pre-pass's vector loop is 276 VALU for 8 elements on gfx942 and gfx950 (integer
  ops, no conversion instruction), about 28 an element once its runtime part-order selects become compile-time.
  The default 128 x 64 tile with a 16-element f32 k-tile (48 bf16) stores 12 elements a thread a k-tile: about
  340 VALU a wave (1360 issue cycles) against 12 bf16 32x32x8 MFMAs (about 770 cycles): VALU-bound by about 1.8x on
  gfx942, worse on gfx950 once the double-K atoms halve the MFMA time. The implicit-GEMM `_tf32` siblings' in-kernel
  split hit the same bound. Every workgroup that loads an element splits it again (A by the column tiles, B by the
  row tiles); the pre-pass splits it once.
- What would make it pay: VALU a k-tile scales with (bm + bn) bk, MFMA work with bm bn bk, so larger wave tiles
  (AGPR accumulators) amortise it; on gfx950 a split on `v_cvt_pk_bf16_f32` (med3 clamp, the conversion, a select
  for infinities and NaNs, the residual and its conversion: about 12 VALU an element) roughly halves it. Both
  together reach about break-even on a 256 x 256 tile. Not timed: no form of it is a win on the current block.
- Kernel side, no std change is needed to write the three planes: conv_gemm's own loader can commit each f32
  chunk as [hi | hi' | lo] (A) / [hi | lo | hi'] (B) into an LDS tile of 3 x bk bf16 columns. What the block lacks
  is a k-step whose LDS width differs from its global width (std.block.gemm takes one bk for both).

### 2026-12-14  gfx950 16-bit tiles: double-K atom and tr16 k-major reads (std.block.gemm v6)  [done: static; speed pending A/B]
- Change: gfx950 16-bit MFMA tiles with bk >= 32 pad rows by 8 (16-byte rows), so std.block.gemm runs them on the
  double-K atoms; their k-major operands (NCHW transposed operand, backward-data filter) use
  `std.block.gemm.kmajor_layout` with `ds_read_b64_tr_b16`. Other targets, bk 16 tiles, f32 and xf32 unchanged
  (goldens on gfx942, gfx1151, gfx11-generic and gfx1250 identical). The jitkc session timed the adoption on gfx950:
  f16 #47 945 -> 749 us, bf16x3 #16 1.48x, #3 1.23x.
- LDS bound: `kmajor_layout`'s pad comes from the LDS model (0 .. 64; 32 on every catalog tile), and the
  descriptors bounded k-major rows by 16. Compiled on gfx950, the catalog's NCHW tiles used up to 49152 bytes
  against a bound of 40960 (64x64x64, 64x64x32, 128x64x32, 64x128x32, 32x64x32). The 16-bit-capable descriptors
  now bound k-major rows by `kpad` (64 on gfx950 16-bit tiles, 16 elsewhere) and the Stream-K workspace estimate
  uses the same pad: every catalog NCHW vector is within the bound.

### 2026-12-14  bf16x3: split in registers on gfx11 / gfx12  [done: static; speed pending gfx1201 A/B]
- Re-evaluated with std.block.gemm v6 (the 2026-12-14 entry above estimated 28 VALU an element, 1.8x VALU-bound on
  gfx942). A split that tests for non-finite values once a commit and takes an integer fast path otherwise
  (`convc.bf16.split3_finite`: med3, the rounding with value(hi) kept in the high half, the subtraction, the rounding
  of lo, high halves packed) costs about 8 VALU an element with the pass's bits.
- Per target: gfx1201 128 x 64, 16 f32 channels a k-step: about 250 VALU against 24 WMMAs a k-step (the pass's tile
  about 46), against a pass of about 0.4 GB at about 0.6 TB/s on a 40000 x 1024 activation (the 779 us kernel of
  the hipBLASLt-comparison layer; the pass is about as long). gfx950 256 x 128: 435 VALU against 48 double-K MFMAs
  a loop (about 1740 VALU and 1536 MFMA issue cycles a wave) and 88064 bytes of LDS (one workgroup a CU, against
  two with the pass's 61440), against a 60-80 us pass. Decision: in registers on gfx11 / gfx12
  (`gemmSplitsInRegisters`), the pass on CDNA and gfx1250.
- Form: knob `operands` (bf16: the parts; f32: in registers) on the `_tf32` descriptors; the planner declines the
  other form's vectors on each target. Precision and special values are the pass's (same parts, same products);
  the sums are not bit-equal to the pass's (per-k-step interleaving of the three products against the pass's
  tripled reduction).
- Compile (catalog `operands` f32 vectors, both directions and layouts, split 0 / 1): gfx1201 110-231 VGPRs,
  gfx1151 159-253, no spills, no scratch. The one-stage 128 x 64 x 32 tile spilled (two k-tiles of f32 prefetch:
  5-13 VGPRs) and is not in the catalog.

### 2026-12-14  Timing of the gfx950 adoption and of bf16x3 in registers  [done: measured; #14 fix pending timing]
- A/Bs against 6b605342caf (autotune, whole executes, medians of 9 rounds): gfx950 68867344, gfx942 68867358,
  gfx1201 68867367; numbers in DESIGN.md "Status and measurements". gfx950: 16-bit 1.06-1.37x, bf16x3 1.01-1.28x,
  controls 0.97-1.01 (bf16 #6 0.97: autotune near-tie, reason recorded). gfx942: 0.98-1.02x on every item.
  gfx1201 in registers against the pass: #16 1.38, #3 1.99, #37 1.31, #18 3.40, #39 1.64, #14 0.94.
- #14 root cause (backward data, 1024 output channels, 256-channel reduction): the forward layer of the same GEMM
  (#37) and #14 run tiles with the same instruction counts, but #14's 256 x 64 tile reads its 256-row filter
  operand transposed. Its auto chunk order was row: each lane's 4 rows took three 8-byte plane stores 448 bytes
  apart, 16 cycles each on the gfx1201 LDS model (8-way) against 1 for 4-byte reduction-order stores: about 192
  against 24 store cycles a wave a k-tile. Autotune times (read from the candidate order, the same for both
  layers): #14's 256 x 64 tile 1.11 ms against #37's 0.76; #14 fell back to 64 x 256 (1.02 ms), whose 256-column
  activation operand had the same row-order conflicts.
- Fix: in registers, auto is red (consecutive threads along the reduction: conflict-free stores, half-line loads;
  about 15% more VALU a loop from 2-element packs). The form stays per target (no per-problem choice needed: the
  in-register tile itself was slow). Every in-register catalog vector compiles spill-free on gfx1201, gfx1151,
  gfx950, gfx942, gfx90a and gfx1250; goldens unchanged. gfx1201 A/B staged (base e3284527461).
- Timed (A/B 68867911, gfx1201, against e3284527461, the row-order form): #14 1057 -> 787 us, 1.34x (1.32-1.35);
  #16 1054 -> 753 us, 1.40x (1.38-1.41; autotune now takes the 256 x 64 tile); #3 1.00 (0.99-1.00, same tile, no
  transposed operand of more than 64 rows); controls f16 #47 1.00, f32 #37 1.00. Against the pass (68867367, another
  node, 974 us) #14 is about 1.24x.
