# Attention (SDPA)

How to make scaled dot-product attention fast on AMD GPUs. §1 holds the method and levers that apply to any
target; §2 is CDNA (gfx942, gfx950); §3 is RDNA (gfx1151). Read `playbooks/optimization-loop.md` first and the
target's `gpu/` page alongside. Kernels and their journal live in the attention family notes.

Every lever states its mechanism, when it helps, when it hurts, and its evidence. Evidence is tagged with the
architecture and shape set it came from; "(one arch)" or "(one shape set)" marks evidence that has not been
repeated elsewhere. "(older LLVM)" marks numbers measured on a compiler older than the current one: re-measure
before relying on them. Sources: rocKE's attention kernels and their documents for gfx942, gfx950 and gfx1151
(`library/builders/gfx*/attention/` and `library/builders/common/attention_3d_decode/` in rocKE), named in words. rocKE paths are relative to
`dnn-providers/hip-kernel-provider/rocke/` in the public ROCm/rocm-libraries repository.

## 1. Shared method and levers

### Classify the regime per shape class

- **Prefill** (many queries per KV head): matrix work grows with Sq·Sk; the kernel is usually bound by issue,
  registers or the MFMA schedule, rarely by HBM.
- **Decode** (one or a few queries): K/V is read once per call; the kernel is bound by HBM bandwidth or, when
  the grid is small, by latency. Parallelism has to come from splitting the KV sequence.
- **Sliding window**: the window prunes the KV loop to a handful of tiles, so the per-workgroup prelude
  (Q load, sequence lookup, sink initialization) dominates. Shrink the prelude, not the loop.
- **One kernel rarely wins every class.** The dispatcher is a performance lever: route long prefill, short
  prefill, decode and sliding window to different geometries or kernels.

### Levers that hold on every target

1. **Skip fully masked tiles.** Clamp the KV loop to the tiles a query tile can see (causal, window). It was
   the largest single win on gfx1151, where causal ran at about half the efficiency of non-causal until the
   loop was clamped, and is standard on CDNA.
2. **Mask only where needed.** Below the causal diagonal no mask is needed (~94% of KV tiles at S = 8192):
   split the loop into a mask-free body and a masked diagonal tail, and collapse causal plus prefix masks into
   one compare. Hurts when the split duplicates a large loop body on a latency-bound kernel (see §2.11).
3. **Transposed scores.** Compute `S^T = K Q^T`, so each lane owns one query's online-softmax state (one max,
   one sum per lane) and the scores already sit in the B-operand layout of `O^T = V^T P^T`: `P` stays in
   registers. Needs a matrix atom whose output layout matches the next atom's operand layout, or a cheap
   reshape (§2.3, §3).
4. **Tile size along keys matched to useful work**, not to the LDS maximum. Halve it for sliding window.
5. **Native exp2 with a bounded argument.** After subtracting the running max the softmax argument is ≤ 0, so
   the guarded `exp2` lowering's range reduction is dead work: emit the native instruction. The bound fails
   for extreme logits (one kernel's output turns inf/NaN beyond ~2e8 pre-softmax logits in fp16): document
   the supported scale range.
6. **Lazy rescale.** Keep a lazy running max that re-anchors only when a tile exceeds it by more than a
   threshold (8 in log2 units), and skip the `O`/`l` rescale when no lane needs it. The skip needs a
   wave-uniform branch (a wave vote); a branch-free select still issues the multiply and gains nothing.
   Evidence: +2% on gfx950 dense prefill with a wave vote; +1-6% (geomean 3%) on every row of a second gfx950 prefill
   kernel (17 real-model rows); on gfx942 flat without a vote and +3% with one (the same rows on MI325X,
   0.995-1.051x; VALU per MFMA -13%). The second kernel has since been removed from the tree, so those two
   measurements are UNVERIFIED in tree. Write the anchor test without fast
   flags: its first evaluation is (finite - (-inf)).
7. **Split-KV for decode.** Give each KV segment its own workgroup and merge the partial `(m, l, o)` exactly
   (re-base to the global max, sum the denominators). Size the segment count from the work available (about
   four workgroups per CU on CDNA, §2.7), not from a fixed formula.
8. **Keep `-inf` explicit.** Fully masked rows, empty key ranges and attention sinks need explicit handling;
   fast-math flags can turn `-inf` arithmetic into poison. Carry the running max across tiles: a tile-local
   max lets a tile that scores far below an earlier one overflow fp32 and produce NaN.

### Measuring attention

- **Decode and paged prefill: time with a cold, production-size KV cache.** A small synthetic page pool is
  L2-resident and turns an HBM-bound kernel into a cache-bound one. On gfx950 a pool of 8192 pages understated
  one kernel's paged-prefill advantage by ~20% against a 65536-page pool (one arch, one shape set).
- **The full cohort before keeping a change.** Several attention levers (two KV tiles per accumulator update,
  a register-P variant) won on a smoke set of 4-8 shapes and regressed on the production-shape sweep.
- Build the measured configuration through the production dispatcher. A benchmark that hand-builds its spec
  silently misses levers the dispatcher turns on (a gfx942 D64 bank-conflict pad worth 1.7-2.1x was missed
  this way).
- Generic rules (paired rounds, compiler pinning, ISA signatures, knob economy): `playbooks/optimization-loop.md`
  §4, §7, §8, §9.

## 2. CDNA (gfx942, gfx950)

Hardware facts: `gpu/cdna-common.md`, `gpu/gfx942.md`, `gpu/gfx950.md`. Levers in rank order of measured
value. gfx950 has the 32x32x16 atom, transpose reads (`ds_read_b64_tr_b16`), `v_permlane32_swap`, 160 KB of
LDS and 128-bit load-to-LDS; gfx942 has 32x32x8, none of the other three, and 64 KB of LDS. Most structural
differences between the two follow from that list.

### 2.1 Persistent grid with an L2-aware work order

- **Mechanism.** A grid of one long-lived workgroup per CU (or per occupancy slot) loops over flattened work
  items, so the per-workgroup start-up (launch, scalar setup, K/V pipeline priming, ~4.5 tile-equivalents)
  is paid once per CU instead of once per query block. The order in which work items are unflattened then
  decides both load balance and L2 locality: putting the KV head in the slowest digit keeps each grid-stride
  phase within about one KV head, so GQA's shared K/V stays L2-resident across its query heads. Causal work is
  balanced by pairing query block p with NQB−1−p (constant combined cost) or by longest-first order.
- **When it helps.** Many work items per CU; GQA with enough work per KV head. Large causal MHA prefers a
  band of query heads per XCD (Swizzled Head-first) because one head never fills an XCD.
- **Further evidence (gfx950, a prefill kernel since removed from the tree: UNVERIFIED in tree).** Longest-query-tile-first alone: 1.03-1.22x on full causal rows
  (d256 1.22x), nothing on windowed and non-causal rows, and L2 hit 10% -> 63% as a side effect (concurrent
  workgroups start together on equally long tiles). Putting each GQA group on one XCD on top raised L2 hit to ~91%
  for ~1% more time: once the tail is gone the L2 lever is small on that kernel (one arch). On gfx942 (MI325X, 4 MB
  L2 per 38 CUs) the same two orders: longest-first 1.07x geomean over 17 rows (full causal 1.04-1.20x), L2 hit
  43% -> 73%; the GQA-group-per-XCD order on top 93% and a further 1.017x (up to 1.125x on short batched causal
  prefill). The L2 lever is worth more where L2 per unit of work is smaller.
- **When it hurts.** One wave of work (work items ≤ CUs) leaves no tail to shape; very long items (S ≥ 16K)
  make the tail negligible. A sliding window shorter than the keys equalizes work, so balancing orders add
  nothing. On gfx942 at D64 the non-persistent grid measured ahead.
- **Evidence.** gfx950, bf16, D128, causal, S = 8192, 128/8 GQA: default grid ~543 TFLOP/s, persistent ~877,
  + V pad ~912, + KV-head-major order and lazy rescale ~948. KV-head-major vs query-block-major: 1.04x, L2 hit
  57% → ~93%, HBM misses 5.9x lower. A balanced GQA-pair order with wide LDS DMA: 750 → 903 TFLOP/s (1.20x),
  L2 hit 32% → 65%, fetch volume halved, MFMA utilization 32.8% → 40.5% (32/8 GQA, fp16). (One arch; these
  predate the current default orders, which measured ahead of the pair order on its shapes.)

### 2.2 Pad K and V in LDS first

- **Mechanism.** QK reads K rows with wide LDS reads; at a row stride that is a multiple of the bank period
  the reads conflict many ways. A small row pad shifts rows across banks. The transposed V read has a
  stricter bank pattern than K and needs its own, larger pad.
- **When it helps.** Always check it first: it is the base win on both targets.
- **When it hurts.** Where LDS limits occupancy, the pad costs capacity; but dropping pads to gain occupancy
  failed (below).
- **Evidence.** gfx950 dense prefill: K rows of D+8 elements removed an 8-way conflict, +80%; V pad of 32
  elements ~+5%. gfx942 D64: a pad at each 2-row-group boundary took K reads from 32-way to 4-way, 1.72-1.86x
  (bf16) and 1.88-2.13x (fp16) on the D64 path. gfx942 D128: dropping K/V pads did not reach two workgroups
  per CU (registers co-limit) and only reintroduced conflicts: catastrophic.

### 2.3 Keep P in registers: transposed scores plus a matching PV read

- **Mechanism.** With `S^T = K Q^T` on a 32x32 atom, the score accumulator is already the B operand of the
  PV MFMA, so the LDS round trip for P disappears. The 32-lane halves of a wave own different key rows; a
  half-local PV makes each half consume only the P rows it owns (no cross-half exchange) and reads the
  matching half of V with a transposing read. On gfx942, without transpose reads, store V transposed (§2.5).
- **When it helps.** Only as a set: the 32x32 atom, register-resident P and the transposed V reader together.
  Any two of the three lose to the original.
- **When it hurts.** Register-resident P with a 16x16 atom (output layout ≠ next operand layout) is a net
  regression: the reshape costs more than the LDS trip it removes.
- **Evidence.** gfx942, fp16 D128: transposed register-P over plain 32x32x8 +57% (up to 1.82x at S = 8192),
  executed LDS instructions −62% (older LLVM). gfx950 dense: half-local PV removed ~96 `ds_bpermute` per
  iteration, +35%. gfx950 paged prefill, bf16 D64, one sequence, S = 2048: half-local PV 1.24x on top of the
  plain 32x32 path (one shape).

### 2.4 Interleave softmax into the MFMA window only when the loop is schedule-bound

- **Mechanism.** Between the QK and PV MFMA clusters sits a VALU stretch (mask, max, exp2, rescale) during
  which the matrix pipe idles. A scheduling hint (`iglp_opt`, or explicit schedule groups) lets the compiler
  fill that window with independent MFMAs. It only pays when that window is long and occupancy is not the
  limiter; read the limiter first (MFMA busy, occupancy, longest inter-MFMA gap in the loop ISA).
- **When it helps.** Long-KV-loop prefill with a real softmax-VALU window.
- **When it hurts.** Short loops, sliding window and loops bound by barriers or traffic: the hint has nothing
  to fill and perturbs a good schedule.
- **Evidence.** gfx950, single-batch d128 prefill, bf16/fp16: the hint plus 4 waves per workgroup (from 2)
  lowered VGPRs 296 → 250, AGPRs 40 → 0, doubled occupancy, raised MFMA busy ~5% → ~18%: 1.9x (S 512) to
  3.6x (S 8192). The hint alone on each shipped geometry: d128 single batch +3-10%, d128 multi-sequence and
  d256 neutral, d64 0.93-0.97x, d128 sliding window 0.72-0.83x. gfx942 dense prefill: neutral (the loop is
  barrier-bound). GEMM evidence on gfx950 goes the other way at small tiles (`gpu/gfx950.md`, compiler notes).

### 2.5 Choose buffering by what it does to occupancy

- **Mechanism.** Double buffering hides load latency but doubles a tile's LDS. Where LDS limits occupancy,
  removing a buffer can buy a second resident workgroup, which hides more latency than the buffer did. V is
  consumed in the same iteration it is loaded, so a second V slot often never holds a live tile. Single-
  buffering K needs the next-K prefetch re-issued after the barrier that retires this tile's QK reads (no
  write-after-read race).
- **When it helps.** gfx942 (64 KB LDS). On gfx950 the LDS budget rarely binds.
- **When it hurts.** Where occupancy cannot rise (registers co-limit), single buffering only exposes latency.
- **Store-side transpose on gfx942.** Without transpose reads, store V transposed through registers
  (`v_perm_b32`) so the PV operand read is one contiguous wide read. Its value is fewer and wider LDS
  instructions; the transposing store itself conflicts unless its layout is derived from its lane-to-bank map
  (`gpu/gfx942.md` LDS: a column-group XOR on a 33-dword row stride). On one prefill kernel (since removed from the
  tree; UNVERIFIED in tree) the element-by-element
  store at d256 cost 7.5 conflict cycles per MFMA; the permuting store with the XOR took it to 0.5, 1.32x. At D64 the kernel is VGPR-bound and the register round trip costs
  more than it saves.
- **Evidence.** gfx942, fp16 D128: K single-buffered took LDS 48 → 32 KB and occupancy from 1 to 2 workgroups
  per CU, +17-33% (older LLVM). gfx942, bf16 D128 causal, persistent, 304 CUs: store-side V transpose cut
  executed LDS instructions 71% (median +9-11% vs production); adding K double buffering and V register prefetch
  (still 2 waves per SIMD) cut barrier and wait stalls 21% (+15-18%); with a K row pad and a diagonal split,
  +17-21% (one arch, one compiler build). gfx950: one V slot by design; a d128 K-single-buffer occupancy fix
  addressed a register wall that existed only on an older LLVM and is not needed on the current one.

### 2.6 Widest LDS DMA, current-V before next-K

- **Mechanism.** Asynchronous global-to-LDS copies count against the vector-memory counter and retire in
  issue order. Issue the current tile's V before the next tile's K: PV waits only for V while the next K lands
  in its shadow. Wait for a partial count (keep the freshest prefetch in flight) instead of draining to zero.
  Use the widest copy the target has (128 bits per lane on gfx950): it divides the copy instructions and the
  waits on them. Bracketing the PV cluster at raised wave priority helps it win issue slots.
- **When it helps.** Double-buffered loops on gfx950.
- **When it hurts.** A single-buffered loop has nothing to overlap with a partial wait. Raised PV priority
  was +3.5% on gfx950 dense and negative on gfx942's paged prefill. Doubling the KV tile doubles copy
  instructions per tile and can saturate the vector-memory issue queue (below).
- **Evidence.** gfx950 dense D128: 128-bit copies cut load-to-LDS instructions 64 → 16 and, with an
  interleave schedule, the LDS-wait share 30.3% → 7.6% (part of the 1.20x in §2.1). gfx942 has only 1-dword
  copies (wider ones abort the compiler): stage 16 bytes per lane through registers instead.

### 2.7 Split-KV decode: size segments by work, avoid slow reduce counts, stream above the LLC

- **Mechanism.** Let w = sequences × KV heads (workgroups per segment slice). When w·32 > CUs, use about
  `4·CUs / w` segments (at least 2, at most 64-128) with page-sized tiles. When w·32 ≤ CUs, each workgroup's
  KV loop is latency-bound: use 64 segments (128 for very long KV at tiny w) with wider 64-token tiles and at
  most one segment per 64 tokens. Taking the page-table load out of the KV loop (one page id per lane for the
  wave) lets four workgroups per CU hide the rest of the latency. Route to split-KV only when the 2-D grid
  (query blocks × KV heads) cannot fill the device: 2-D when that grid reaches about 4 × CUs, for short
  context (Sk ≤ 512) or under a sliding window.
- **When it hurts.** The merge kernel loops over segments with a compile-time trip count. For some counts
  between ~66 and ~101 the compiler unrolls it into one load, one full wait, repeated: markedly slower than 64
  or 128. Which counts serialize depends on compiler and head size: check the disassembly for one
  `vmcnt(0)` wait per load. Non-power-of-two counts from the work formula can land in that zone.
- **Cache policy.** Load K/V non-temporally when a call reads more than the last-level cache (256 MB);
  keep the default when it fits, so the next decode step hits (`gpu/cdna-common.md`).
- **Grid.** One workgroup per sequence for all-decode batches: a grid sized for prefill leaves empty
  workgroups and, at one query per q-block, put all useful work on even IDs and so on half the XCDs.
- **Evidence.** gfx950 and gfx942 decode split rule and 3-D decode case study (rocKE `library/builders/common/attention_3d_decode/CASE_STUDY.md`,
gfx950 `ALGORITHM.md` §5-6); 3-D vs 3-D ≈1.20x over
  another compiler's split-KV kernel on gfx950 (one arch).

### 2.8 Fold GQA heads into one workgroup

- **Mechanism.** Without folding, the g query heads that share a KV head are g workgroups, each streaming
  the same K/V from HBM. Packing them into one M tile (tokens × heads rows) reads K/V once per KV head; the
  smaller token tile keeps the grid size.
- **When it helps.** Traffic-bound paged prefill with GQA; largest at short sequences.
- **When it hurts.** A partial fold (2 of 4 heads) gained about nothing; the fold only works when heads ×
  tokens fills the tile exactly. Diagnose traffic first: five scheduling levers moved instruction counts and
  no wall clock on the same kernel because it was traffic-bound (L2 misses were the only outlier counter).
- **Evidence.** gfx942, bf16 D128, 32/8 GQA, sliding window, paged: L2 misses −37% (not the naive 4x: L2
  already caught some re-reads, Q/O traffic is unchanged), +5-21% on one part and +0.6-13% on another with a
  different memory topology; no regression at 24 points; exact against the unfolded kernel (one arch, one
  head ratio).

### 2.9 Trim softmax VALU

Each is small; together they decide how long the MFMA-idle window is.
- Native exp2 (§1.5); fuse exp2 → accumulate → cast → pack in one pass instead of materializing an f32 `P`
  matrix (pure live-range relief, bit-identical).
- One running max and sum per query lane; hoist row invariants out of the per-register loop; compute mask
  invariants once per KV iteration; collapse causal and prefix masks into one compare.
- Lazy rescale with a wave vote (§1.6).
- Fold attention sinks into the running-max initialization.
- Magic-number division for compile-time divisors in index math (`v_mul_hi_u32` + add + shift instead of the
  ~20-cycle integer divide).

### 2.10 Tile and warp-count rules

Shape-determined values belong in the planner, not in the tuning space. Rules measured on gfx950:
- **Dense prefill tile:** prefer `block_m` 256 from Sq ≥ 8192 (D64 causal), ≥ 1024 (D64 non-causal), ≥ 4096
  (D128 causal), always for D128 non-causal; `block_n` 128 at D64, 64 at D128; degrade by closeness when the
  preferred tile does not divide the lengths. Non-causal wants the fat tile sooner (no triangular saving).
  Geomean regret vs the fastest tile per shape 1.026 on 282 shapes, against 1.137 for a single fixed
  preference (one arch).
- **Warps per workgroup by query length** (paged prefill): 1 up to 64 query tokens, 2 up to 128, 4 up to 256.
  Longer prefill: 2 warps for a single sequence (more, smaller workgroups fill the under-saturated device;
  3-5% over 4), 4 warps from two sequences up (4-16% over 2). The single-batch d128 path with the softmax
  interleave is the exception (§2.4).
- **Two 16-row atoms per wave** (32 query rows per wave) only together with the 32x32 path; with 16x16 atoms
  it doubled the tile and ran ~1.4x slower.
- **gfx942 d128 prefill** (one kernel, since removed from the tree; UNVERIFIED in tree): block_m 256 (8 waves)
  beats 128 by 1.25-1.43x: the 512-thread workgroup fits 2 waves/SIMD (<= 256 registers) while the 128-row
  objects need 257-260 and run 1 wave/SIMD.
- **`waves_per_eu`**: a VGPR-limited body (~137 VGPRs, 3 workgroups per CU) at 3 reached 4 workgroups per CU
  (+15%, no spills), 4 another ~5% on full attention; sliding window stays at 3 to avoid an occupancy cliff.
  On a VALU-heavier fp8-dequant body, 3 instead of 2 was 1.24x.
- **KV tile = 4 × page size was slower** than 2 × page size (333 → 953 µs on one long-prefill bucket): each
  async copy instruction moves a fixed amount, so the larger tile doubles copy instructions per tile per wave
  and saturates the vector-memory issue queue.
- **Head-dim bucket as a work-size rule.** On one gfx950 generic prefill kernel, the d256 Q/K-masked instance
  beat the exact d128 instance by up to 24% on long causal d128 problems and lost on the rest. Treat it as a
  work-size selection rule (or a learned-heuristic case) and as an optimization lead for the d128 instance,
  not as a defect.

### 2.11 CDNA dead ends, as mechanisms

- **Quantizing Q to fp8 to use an fp8×fp8 QK atom** when the K/V dequant already hides under load latency:
  slower and less accurate (~1e-2 error from Q quantization).
- **fp8 K/V storage when HBM is not the bottleneck**: dequant adds VALU to a VALU-bound loop.
- **Register-resident P without the matching atom and reader** (§2.3): regression.
- **Forcing accumulators out of AGPRs** when the kernel already has no AGPR moves: flat
  (`gpu/cdna-common.md`).
- **Compiler flag and hint sweeps** (waves per EU, register caps, scheduler modes) on a structurally limited
  kernel: under 1%.
- **Peeling the causal-full tiles into a separate no-mask loop** on a latency-bound paged kernel: ~7% slower
  (code size and instruction cache), and negative on gfx942. The diagonal split pays on the compute-bound
  dense kernel.
- **Two KV tiles per accumulator update**: smoke-set win, full-cohort regression.
- **Reading K straight from HBM into the MFMA, bypassing LDS**: produced wrong outputs on gfx942; held out.
- **Re-reading Q per tile instead of keeping it resident**: slower, no occupancy gain.
- **A synchronous scatter that stores V transposed**: several times slower and fragile; the store-path
  transpose through registers (§2.5) replaces it.
- **Doubling the KV tile past the LDS budget**: occupancy below 2 workgroups per CU.
- **Smaller query tiles to fill the grid on gfx942**: a filled grid at `block_m` 64 was slower than a
  one-third-filled one at 256, because 2 waves per workgroup at 1 workgroup per CU leave half the matrix
  cores unreachable.
- **Older-LLVM artifacts**: a 256-VGPR register wall with spills at d128, and a +35% from a `sched_barrier`
  fence, both vanished on the current compiler. Pin and record the compiler (`playbooks/optimization-loop.md`
  §7).

## 3. RDNA (gfx1151)

### What the evidence says

- Attention on gfx1151 is **issue- and register-bound, not FLOP-bound**. Head dim 128 spills easily.
  Instruction count is the currency: fusions that cut static instructions with bit-identical output are kept
  even when wall clock moves within noise.
- Designs from CDNA (multi-wave with V staged in LDS, register-blocked multi-wave) lost: the strided V gather
  was already cache-resident and cheap, and one wave had nothing to hide the barrier behind.
- Software pipelining of K helped at head dim 64 and spilled at 128. Fusing K-fragment loads into the QK
  matmul helped only at 128, by relieving spills; at 64 there is nothing to relieve and it hurt.
- Wider key blocks regressed at every width (spills, extra V gathers and P-transpose reads).
- A `ds_bpermute` register P transpose is a dead end: the same LDS engine with more instructions.
- Recombining the best single levers beat the best single lever by no more than noise.
- **Causal early exit (skip fully masked tiles) was the largest single win.**
- WMMA operands must be packed vectors; a per-element path silently regresses.

### Shape of the current gfx1151 design

- Prefill: multi-wave workgroups, 32-key tiles, padded shared K/V in LDS, **transposed scores** so each lane
  owns one query's online-softmax state and `P` stays in registers.
- Lazy rescale: skip the `O` rescale unless the running max grew by more than 8 (log2 units).
- Decode: GQA heads packed into 16-row tiles; split-KV with a fused merge; size splits to 2x HIP's
  `multiProcessorCount` (HIP reports WGPs on RDNA).

### gfx11 constraints to design around

- WMMA output is not in the A layout of the next WMMA: QK→PV needs an LDS round trip, a lane shuffle
  (`permlanex16` + `v_perm_b32`), or the transposed-scores trick. No 32x32 atom exists to avoid it.
- Replicate Q/K/V fragments across half-waves (`gpu/gfx1151.md`).
- No async copy or transpose reads: every staged tile costs VGPRs and a barrier.
- Online softmax runs on the same SIMD as WMMA: exp/max/rescale VALU competes directly with matrix work.

### Levers, in order

1. Dispatcher split: long prefill, short prefill, decode, sliding window.
2. Causal and sliding-window tile skipping.
3. Key-tile size matched to useful work (halve it for sliding window).
4. Register budget at head dim 128 (watch spills), K-fragment fusion at 128 only.
5. Early issue of V loads before QK, only when compute is ahead of memory.
6. Decode: KV splits to fill the 40 CUs without over-splitting; per-wave page-table loads (paged KV).

### Knob evidence

On the ported gfx1151 prefill engine (91 problems), the K and V LDS pad amounts and the lazy-rescale switch
did not change the best time anywhere (pinned at 8, 8 and on); key-tile size, workgroup size and waves per EU
carried the remaining choice. See the knob-economy rule in `playbooks/optimization-loop.md` §4.

## 4. Correctness checklist

Masks (causal, sliding window, padding), sequence tails not a multiple of the tile, fully masked rows, GQA head
mapping, attention sinks, LSE output if requested, f16/bf16 inputs with f32 softmax state, tensors above the
32-bit buffer range (`gpu/cdna-common.md`). Compare against an f32/f64 CPU reference.

> **How to do it with jitKC.** Tolerances come from `kb/policy/tolerances.md` (classes `attention` for O,
> `lse` for the LSE). An attention kernel needs an operation file under `B/ops/` (none ships yet); it goes
> in a new `attention` family of the kernel tree, with its `NOTES.md`. Time a variant with `B/tools/jitkc-tools run`
> under the GPU lock; compare engines through hipDNN autotune with a fresh cache.
