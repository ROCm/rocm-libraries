# jitkc-std changelog

One line per API change: `[major|minor|patch] module: change`. The library version is in `VERSION`
(and `version.lua`); each module's `M.VERSION` is its own API level.

## Unreleased

- [minor] epilogue (3): `store_acc_staged` is correct on wave64 MFMA atoms. It read the strip in rounds of 32 lanes
  and assumed a 16x16 atom: on a 16x16 MFMA atom lanes 32-63 read rows 16-31 of the 16-row strip (outside it) and
  stored them past the slab, and a 32x32 atom wrote rows 16-31 past the strip. Slabs are now the atom's m rows and
  column blocks its n columns, reads go in rounds of the atom's wave, and lanes past a partial slab (16x16 MFMA,
  wn = 1) skip the last round's store. New `staged_layout(W, p)`: the strip's shape and its write / read maps, on
  device or jkl-integer lanes. Atoms without one dense C tile a wave ("dot", MFMA 4x4x4) are declined
  (jitkc.require) by `store_acc_staged` and, for 4x4x4, `store_acc`. tests: the epilogue self-test runs both stores
  on the 16x16 and 32x32 MFMA atoms and checks the strip map lane by lane at generation for every MFMA shape the
  target has (check_std), negative/epilogue_blocks. WMMA code objects are unchanged (gfx11 / gfx12 / gfx1250).
- [minor] block.gemm (11): `replicate = "xchg" | "xchg_k"` (gfx11 WMMA): each half-wave reads half of every replicated
  fragment (one 16-byte LDS read a lane in place of two) and takes the other half from lane ^ 16 (v_permlanex16);
  "xchg" places the halves in K order (v_cndmask: 12 VALU a fragment), "xchg_k" leaves the upper half-wave in its own
  K order (4 VALU a fragment; correct because the instruction pairs A and B within a half-wave, VERIFIED by the GPU
  test on gfx1151 and gfx1101). Default "lds" (as before): timed, "xchg" ran 0.92-0.98x and "xchg_k" 0.96-1.06x of it. tests: gemm_sched_wmma knobs depth and rep, gemm_sched_wmma_xchg (ISA
  rules), 128x128 WMMA variants (64x64 a wave, 128 accumulators a lane), compile gates on gfx1151 and gfx1201.
- [patch] block.gemm: `G:store` with B in registers (`kmajor = "regs"`, no hook) stores each accumulator row's tn
  consecutive columns as one vector (one 16-byte store at tn = 8 f16) instead of tn element stores tn columns
  apart (a wave's element stores touched tn times the cache lines; the explicit-GEMM conv engine's register-operand
  tile, with stores spread the same way, ran 2.7x its pick on a 16-bit pointwise layer: the leading suspect, not
  measured apart)
  Only code objects of blocks with a register B operand change.
- [minor] block.gemm (10), frag (3): `kmajor = "regs"`: a K-major operand loaded from memory straight into the
  registers of the waves that use it (no LDS tile), its rows permuted so that each K element of a lane's run is one
  load of tm (tn) consecutive rows, the MFMA operands packed with v_perm, the outputs mapped back (`G:out_coord`;
  `G:store` and `frag.store{map}` apply it). gfx942's route for a 16-bit transposed operand (as hipBLASLt). No
  schedule hints for a block with a register operand. tests/kernels/gemm_sched: kread regs variants, the
  gemm_sched_mfma_regs descriptor and its ISA rules. Kernels that do not ask for it keep their code objects.
- [patch] block.gemm: no hot-loop schedule region when a copy plan's last round is partial (its idle chunks are
  guarded by a device if, which a schedule region cannot hold): a 288-row tile on 256 threads with AGPR accumulators
  failed to compile once the AGPR blocks kept their hints. tests: jitkc_gemm_sched_compile_<gfx90a|gfx942|gfx950>
  (nogpu) compiles every test_gemm_sched variant. Kernels that compiled before keep their code objects.
- [minor] block.gemm (9): `acc = "auto"` is target-aware: AGPR accumulators on gfx90a / gfx942 when the register
  estimate passes 256 (LLVM's VGPR form there copies the accumulators through AGPRs, bf16 also spilled), VGPRs on
  gfx950 (LLVM keeps those tiles clean there; AGPRs measured 0.90-1.15x). tools/gemm_tile_plan.py counts the waves
  a SIMD a tile allows and ranks two-wave tiles first after fill, and documents the GEMM orientation to plan on.
- [minor] mfma (6), frag (2), block.gemm (8): AGPR accumulators keep only the waits the ISA requires.
  `A:mma(a, b, c, {direct = true})` is the bare inline-assembly MFMA for operands that are each one load's result
  (no VALU write in between); without it the MFMA keeps its `s_nop 1`. `A:acc_in(values)` (2 waits after VALU
  writes of the accumulators). `frag.mma(F, af, bf, opts)` passes opts on. std.block.gemm runs bare MFMAs where both
  layouts read each fragment as one load (`direct_frag`: unswizzled or one-chunk std.lds tiles, one-read tr16
  k-major tiles, a caller's layout that says so), calls `G:acc_enter()` after the zero accumulators and in `fold`,
  and keeps the memory groups of its schedule patterns (main-loop hot-loop, overlap, fused) with AGPR accumulators
  instead of dropping the hints. kb/tools/isa_stats.py counts MFMA hazards (`hazard.valu_to_mfma`,
  `hazard.mfma_to_valu`; ISA rules on the gemm_sched_mfma descriptors). Code objects without `acc` are unchanged.
- [minor] mfma (5), mma (5), block.gemm (7): AGPR accumulators. `mfma.atom{..., acc_file = "agpr"}` (and `mma.atom`):
  on gfx90a / gfx942 / gfx950 (one register file of 512) each MFMA is one inline-assembly instruction whose result and
  SrcC are one AGPR tuple, so the accumulators stay in AGPRs through the K loop; the atom keeps the hazard waits LLVM
  cannot see (s_nop 1 before each MFMA, `A:acc_out(values)` 24 waits before the accumulators are read). gfx908 (separate
  AGPRs) runs the intrinsic, which uses AGPRs already. `gemm.new{acc = "vgpr" (default) | "agpr" | "auto"}` ("auto":
  "agpr" on a unified-file target when the block's register estimate passes 256); `G:acc_ready()`; store, total and
  fold read the accumulators through it; schedule hints are off with AGPR accumulators. tools/gemm_tile_plan.py:
  macro tiles (non-power-of-two too) that fill a GPU's CUs in the fewest rounds within the LDS and register budgets.
  Code objects of kernels that leave `acc` unset are unchanged.
- [minor] fma_tile (1): new module. A thread's register-tile GEMM on the VALU: `plan{tm, tn, kv, group, pin, fence,
  pack}`, `zero()`, `step(acc, a, b)`, `get(acc, i, j)`, `slot(i, j)`. Each output takes its reduction elements in
  order (the bits of a per-output loop); the issue order is a skewed outer product that alternates reduction elements
  between neighbouring FMAs (legal VOPD pairs on gfx11 / gfx12 for vector-loaded fragments) and never updates one
  accumulator twice within a group, held by a scheduling barrier every `group` FMAs on VOPD targets; column pairs as
  `std.math.fma2` (v_pk_fma_f32) where the target has packed f32; 16-bit operands widened once; f16 without
  packed f32 keeps the per-output order with v_fma_mix_f32 (`f16` = "auto" | "tile"). Test kernel
  tests/kernels/valu_gemm. No existing kernel imports it: their code objects are unchanged.
- [minor] block.gemm (6): K-major operands. `new{a_kmajor = true}` / `new{b_kmajor = true}`: A (B) stored K x M (K x N),
  kept k-major in LDS (`M.kmajor_layout`: [K][rows + pad], the copy plan's 16-byte chunks along the rows, no register
  transpose) and read per `kmajor` = "auto" (default) | "tr16" | "gather": "tr16" (gfx950 16-bit MFMA atoms) one
  `ds_read_b64_tr_b16` per 4 K elements of a fragment, with the lane map the gfx950 attention kernel's V reads verified on hardware (kb/gpu/gfx950.md);
  "gather" one element-wide read per K element (every target). The pad is the cheapest of 0 .. 64 elements under the
  target's LDS model (std.lds.cost over one K tile's fragment reads and copy stores; gfx950 tr16 at 128 or 256 rows:
  32, conflict-free, 136 against 232 predicted cycles unpadded for a 128 x 32 tile). `M.kmajor_layout{...}` builds the
  layout for a caller's own loader (layout_a / layout_b; `store_offset(buf, k, row)`). `G:hotloop` counts a layout's
  `reads_per_frag`. Code objects of kernels that do not ask for a k-major operand are unchanged.
- [minor] block.gemm (5), mfma (4), mma (4): gfx950 16-bit tiles run the double-K atom. `std.block.gemm` runs an atom
  made without a shape as its double-K form (`32x32x8` -> `32x32x16`, `16x16x16` -> `16x16x32`: the same matrix-pipe
  cycles each, half the MFMAs a K tile) when bk >= 32 is a multiple of its K and the block's own pad layouts keep
  16-byte rows; `M.atom(p)` is the atom `new(p)` runs, `wide_k = false` keeps the given one, an explicit shape is
  never changed. `std.mfma.wide_shape(ab, shape)`; `mfma.atom{ab, bk}` / `mma.atom{ab, bk}` with no shape pick the
  double-K form where bk allows; atoms made without a shape carry `auto_shape`. Code objects change on gfx950 only,
  for 16-bit tiles of default atoms with bk >= 32 and 16-byte rows (tests/kernels gemm_blocks and gemm_sched_mfma
  at shape `auto`, its new default); every other target and kernel is unchanged.
- [minor] block.gemm (4), pipeline (4): the level-3 GEMM APIs. `new{layout_a, layout_b}`: a caller's LDS layout for
  an operand instead of the padded row-major one (any object with `offset`, `frag_base`, `frag_at`, `load_frag` and
  `total`; allocated by the block in its place; fragments read through its `load_frag`, a gathering layout gives
  `reads_per_frag`). `new{overlap = true}`: `compute` runs the tile's k-steps as one fenced schedule region that
  reads step s + 1's fragments while step s's MFMAs issue (`fragments(buf, kk)`, `step_reads()`,
  `compute_overlapped`). `compute_fused(buf, nbuf, item)` with `prime_fragments(buf)`: tile `buf`'s k-steps with the
  caller's next-tile LDS writes spread between its MFMAs, one barrier before the last k-step, and the next tile's
  step-0 fragments carried in variables across the loop's back edge (`carried`, `carry_set`). `chunked()`, `fold()`,
  `total()`: a second accumulator set for chunked sums, so a tile computed in pieces at chunk boundaries and reduced
  in chunk order has the bits of the tile computed whole. `std.pipeline.kloop{last = function(t) ... end}`: the
  drain's last compute runs under that device condition. Callers that use none of these keep their code objects;
  tests/kernels/gemm_sched `gemm_sched_mfma` knob `loop` (`overlap`, `fused`) runs them against the CPU product.
- [minor] target: the LDS model entries of the last probe round are measured (lds_banks probe on gfx906, gfx908,
  gfx90a, gfx942, gfx950, gfx1030, gfx1101, gfx1150, gfx1151, gfx1200, gfx1201) and VERIFIED where every pattern fits:
  the assumed rules held. Not pending any more; UNVERIFIED with the misfit in their labels: gfx1200 / gfx1201
  `write_b8` / `write_b16` (2- and 4-way conflicts cost less than the rule) and gfx1201 `read_b8` (drift 7.2%). std.lds
  now forms RDNA ds_load_2addr_b64 / ds_store_2addr_b64 pairs and the 16-byte split on 8-byte rows (tests/lds_emitted
  checks the emitted forms there): `swizzle = "auto"` layouts on RDNA can change.
- [minor] target (7), lds: LDS model classes for the probe's next round: `read2st64_b32` / `write2st64_b32` (every
  target), `write2st64_b64` (CDNA), `read2_b64` / `write2_b64` on RDNA (ds_load_2addr_b64 / ds_store_2addr_b64) and
  the sub-dword `read_b8` / `read_b16` / `write_b8` / `write_b16`, each an assumed rule marked `pending = true`
  (UNVERIFIED until the lds_banks probe measures it; `lds()` entries carry `pending`). std.lds forms no pair or
  split access from a pending entry, so no code object changes.
- [minor] target (6): `facts()` on gfx906 (GCN5): arch `"gcn5"`, mma `"dot"`, `has_fdot2`, the gfx9 cache-policy
  bits, no LDS DMA (std.buffer's DMA path stays CDNA-only); labels in the header (Vega ISA reference, compiler).
  tests/std/check_std.py and check_cache_policy.py cover gfx906. Code objects for other targets are unchanged.
- [minor] lds (8): 16-byte accesses on 8-byte-aligned rows. Where the target's LDS model has `read2_b64` /
  `write2_b64` (CDNA), `layout_prices` prices a 16-byte access on a layout whose rows are 8-byte aligned as the
  compiler's split into one ds_read2_b64 / ds_write2_b64 (entry `split = {addrs, cycles}`: the high half and the two
  passes; `cycles` the pair, at least its floor); elsewhere it does not fit, as before. `derive` adds the pads of an
  odd multiple of 8 bytes as candidates after all others (chosen only when strictly cheaper: an 8-byte fragment read
  is conflict-free at a row pitch of 8 x odd bytes and a write2_b64 costs the b128 floor) and returns `align = 8` for
  such a layout; `Layout:load_frag` and `copy_plan` stores declare that alignment (`L.max_align`). New
  `layout_align(fields, elem_bytes)`. Layouts that do not use `swizzle = "auto"` are unchanged; a derived layout
  changes where an 8-byte pad prices cheaper (CDNA f16 tiles with paired fragment reads: `std.block.gemm`
  `lds = "auto"` on gfx908 / gfx90a / gfx942 / gfx950).
- [minor] block.gemm (3), sched, target, mfma: the hot-loop schedule on every CDNA target. `sched = "auto"` gives the
  main loop hints on gfx908, gfx90a, gfx942 and gfx950 from 1024 MMA issue cycles per wave and K tile (every measured
  configuration there 0.98-1.42x of no hints); never on RDNA. std.sched.hotloop counts paired fragment reads in units
  of two K steps (ds_read2 serves two steps) and issues the LDS stores right after the step's global loads.
  std.mfma `issue_cycles` are the CDNA1 ones on gfx908 / gfx90a (twice gfx942's for 16-bit and i8 atoms).
  `gemm.new{lds = "auto"}`: tile layouts from the LDS model (std.lds) instead of pad 8; default stays pad. Code
  objects that set neither are unchanged.
- [minor] lds (7), target: the LDS model has the pair and transposing classes the compiler emits on CDNA:
  `read2_b64`, `read2st64_b64`, `write2_b64` (one pass per offset) and gfx950's `read_tr8_b64`, `read_tr4_b64`,
  `read_tr6_b96` (UNVERIFIED until probed). `lds.layout_prices(fields, elem, accesses)` prices each access and joins
  two 8-byte accesses with a lane-constant address difference into the ds_read2_b64 / ds_read2st64_b64 /
  ds_write2_b64 LLVM forms (`layout_cost` sums it); `frag_access(W [, ksteps])` lists two K steps for 8-byte runs
  by default, so `derive` sees those pairs. `swizzle = "auto"` can choose differently on CDNA for 8-byte fragments
  (gfx950: XOR over pad 8, whose paired reads conflict).
- [minor] mfma (3), wmma (4), mma, block.gemm: low-precision matrix atoms. std.mfma: fp8 / bf8 (A and B
  independently, `opts.b`; FNUZ on gfx942, OCP on gfx950) at 32x32x16 / 16x16x32, i8 -> i32 (32x32x8, 16x16x16 on
  gfx908 / gfx90a; 32x32x16, 16x16x32 on gfx942 / gfx950; 32x32x32, 16x16x64 on gfx950; 4x4x4 everywhere),
  `mfma.scaled_atom{a, b, shape}` (gfx950 f8f6f4 with E8M0 scales, every fp8 / bf8 / fp6 / bf6 / fp4 pair), and
  the cbsz / abid / blgp modifiers as `mods = {cbsz, abid, blgp}` with `M.blgp_src` / `A:a_src_block` (blgp on a
  single-block shape declines on gfx942 / gfx950, where the instruction does not do the documented remap). std.wmma:
  fp8 / bf8 on gfx12 (16x16x16) and gfx1250 (16x16x64, fp8 x fp8 16x16x128), iu8 / iu4 (i8, u8, i4, u4 per
  operand) on gfx11 and gfx12 (iu4 also 16x16x32 on gfx12), `wmma.scaled_atom{a, b, block}` (gfx1250 scale /
  scale16). Low-precision atoms carry `bits`, `lowp`, `b_math`, `runs(ln)` and `load_row(bp, rowbase, ln)`;
  std.mma.atom passes `b` and `k`; std.block.gemm declines them. Every other atom's code is unchanged.
- [minor] sched (3), pipeline (3), block.gemm (2), target (4), mfma, mma: hot-loop schedules derived from tile
  geometry. `std.sched.hotloop{...}` turns one K tile's instruction counts (MMAs, fragment loads, global loads, LDS
  stores) and the atom's issue cycles into a `jitkc.schedule` pattern (after rocKE / CK comp_v3: ds_read2 pairing,
  ds_read issue cycles, reads per MFMA shadow). `std.pipeline.kloop{schedule = H}` makes each steady-state step a
  fenced schedule region. `G:mainloop(..., {sched = "none" | "auto" | "hotloop"})` (default "none"; "auto" reads the
  new std.target fact `sched_hotloop`, a rule set from measurement: gfx90a always, gfx942 from 1024 MMA issue cycles
  per wave and K tile, never elsewhere; a register guard drops the hints when the pattern would not fit the
  register file) and `G:hotloop(depth)`. std.mfma atoms carry
  `issue_cycles` (optional std.mma contract field). Code objects that do not set `sched` are unchanged.
- [minor] target (4): `lds()`: the target's LDS bank-conflict model (phase lane masks, conflict period, passes and
  throughput floor per access class, each with its evidence label), one row per table target, gfx906 included;
  `LDS_CLASSES`. Rows measured with the lds_banks probe (gfx906, gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1101,
  gfx1150, gfx1151, gfx1200, gfx1201) are VERIFIED where every pattern fits.
  kb/tools/jitkc_lds.py reads and gates the same rows. No code object changes.
- [minor] lds (6): `layout{..., swizzle = "auto", elem, accesses}` derives the pad or XOR swizzle (vec,
  rows_per_key) from the target's LDS model and the kernel's reads and writes (`L.derived` reports the choice, its
  predicted cycles and its evidence label); `derive`, `layout_cost`, `cost`, `frag_access(W)`, `copy_access{...}`.
  Code objects of layouts that do not use it are unchanged.
- [patch] lds: `frag_base` / `load_frag` follow `rows_per_key` (they keyed the swizzle on row % chunks while
  `offset` keys it on (row / rows_per_key) % chunks), and `load_frag` loads a run shorter than `vec` as one load
  (it returned nothing). No kernel in this tree combines a fragment read with either case: code objects unchanged.
- [minor] buffer (6), copy (3), target (5): named cache policies. `buffer.resource(base, n, {policy = ...})` and an
  `opts = {policy = ...}` last argument on `load`, `load_partial`, `load_elem`, `store`, `store_partial`, `store_elem`
  and `load_lds`; `copy.plan{policy = ...}` (modes "async", "dma", and "regs" from an rsrc). Policies `"default"` (no
  bits), `"stream"` (LLVM's `!nontemporal` bits) and `"coherent"` (LLVM's relaxed agent-scope bits), per generation
  from the new std.target fact `cache_policy` (gfx9 glc/slc, gfx942 / gfx950 sc0/sc1/nt, gfx10 / gfx11 glc/slc/dlc,
  gfx12 / gfx1250 th/scope). Checked on every std target by tests/std/check_cache_policy.py. Code objects without a
  policy, or with `"default"`, are unchanged.
- [patch] buffer: `Resource:load_partial`'s dword loads take opaque offsets (as `store_partial`), so LLVM cannot merge
  them back into one straddling vector load on gfx1250. Other targets' code objects are unchanged.
- [minor] buffer (5): `Resource:store_partial(off, v)` for a vector store that may straddle the end of the resource
  with its in-range dwords needed: dword by dword on targets whose range check covers the whole vector (gfx1250,
  `buffer_whole_vector_range`; for stores UNVERIFIED, the sources state it for loads), one store elsewhere. Code objects that do
  not call it are unchanged.
- [minor] buffer (4), target (3): `Resource:load_partial(off, t)` for a vector load that may straddle the end of the
  resource with its in-range dwords needed: dword by dword on targets whose range check covers the whole vector
  (new std.target fact `buffer_whole_vector_range`: gfx1250, SOURCED from the hip kernel provider's gfx1250 code),
  one load elsewhere. The header states the per-dword (gfx9-gfx12) and whole-vector (gfx1250) semantics. Code
  objects that do not call it are unchanged.
- [patch] shuffle, reduce: the DPP row_xmask / permlanex16 paths (std.shuffle.reduce, std.reduce "auto" / "dpp") run
  on gfx1250 too (gfx12 ISA heritage; std.target's has_dpp_row_xmask / has_permlanex16); it took the ds_swizzle /
  bpermute fallback, keyed on is_rdna. Code objects of other targets are unchanged.
- [minor] wmma (3), mma (3), block.gemm: gfx1250 atoms. `std.wmma` has a `gfx1250` family: 16x16x32 f16 / bf16 and
  exact-fp32 16x16x4 (`atom("f32")`, no TF32 rounding), with the instruction's operand modifiers (all off).
  `std.mma` admits family `wmma_gfx1250` (it declined it); `std.block.gemm` accepts the atom. New contract field
  `run_is_hw` and method `k_run(ln, e)`: on gfx1250 16-bit a contiguous run load (`lane_offset`, `k0`) is a K
  permutation of the hardware map that A and B share, so products are unchanged; `a_coord` / `b_coord` give the
  hardware map (CK Tile's gfx1250 traits), `publish` adds the `k_run` map. COMPILED; no hardware run.
- [patch] lds: `Plan:load_global` reads the tile's first chunk for an idle chunk of the last round (`valid`
  false) instead of its own place past the tile, which could lie past the end of the matrix (a 64 x 16 16-bit
  tile on 256 threads read 64 rows past it). The values were never stored; the reads could fault. Code objects of
  plans whose chunks fill every round are unchanged.
- [patch] rng, index, convert, mfma: the compiler makes i32 / i64 add, sub and mul `nsw` by default; the code that
  relies on wraparound is built in `jitkc.ir_flags("wrap")`: Philox rounds (rng), `mulhi64` and the `divisor64`
  setup and the magic bias of `divisor_from` / `divisor64_from` (index), the bf16 rounding adds (convert) and the
  TF32 rounding add (mfma). The magic-division sums `mulhi(m, x) + x` are `nuw` (unsigned, below 2^32 / 2^64).
  No API change; the code objects that use them keep the wrapping form.
- [minor] view (2): `View:window(origin, sizes)`: a tile whose base is formed once and whose in-window offsets are
  i32 under `nsw`; slices and tiles of a window keep the i32 offsets. The header says not to index the whole
  tensor per element in i64.
- [minor] lds (5): `read_shifted(ptr, dword_base, nd, shift, align)`: nd dwords starting `shift` bytes into a dword
  of an LDS array, as one aligned load of nd + 1 dwords plus `v_alignbyte` (a 16-bit window at an odd element).
- [minor] math (2): `fma2(a, b, c)`: an f32 fma on two lanes (`vec<f32,2>`, scalars used in both lanes); one
  `v_pk_fma_f32` on gfx90a / gfx942 / gfx950, two fmas elsewhere.
- [patch] target: the module self-tests ran on hardware for the first time (gfx908, gfx90a, gfx942, gfx1201: 12 of
  12 pass); every module they import is VERIFIED(hw) there; the HW table's comment says which rows still await
  a run.
- [patch] target: std.mfma, std.mma and std.block.gemm are VERIFIED(hw) on gfx908 and gfx90a (jitkc_test_mfma);
  the std.mfma header names the evidence per target. No code object changes.
- [minor] target (2): gfx908 has facts (`arch = "cdna1"`, `has_fdot2`).
- [minor] mfma (2): gfx908 atoms. Every shape lists the targets that have it and declines elsewhere
  (`jitkc.require`); `has(ab, shape)` and `default_shape(ab, name)`. CDNA1 bf16 shapes `32x32x4` and `16x16x8`
  (gfx908, gfx90a; `vec<i16,2>` operands); bf16 defaults to `32x32x4` on gfx908. Atoms carry `math` (`ab`).
  gfx90a / gfx942 / gfx950 code objects are byte-identical.
- [minor] mfma (2): xf32 atoms (gfx942): `atom{ab = "xf32", shape = "32x32x4" | "16x16x8"}`, `ab = "f32"`,
  `math = "xf32"`, `round(v)` (nearest-even TF32, NaN quiet, inf kept).
- [minor] mfma (2): the `4x4x4` shape (f16 everywhere, bf16 `.1k` from gfx90a): 16 independent blocks
  (`blocks = 16`, `block(ln)`, `k_lane_invariant`); block.gemm and frag.convert decline block atoms.
- [minor] mfma (2): 2:4-sparse atoms `sparse_atom{ab = "f16" | "bf16"}` (`v_smfmac_f32_16x16x32`, gfx942,
  gfx950): `index{p0, p1, p2, p3}`, `a_coord(ln, e, pos)`, `has_sparse()`.
- [patch] sched: the `fence` header comment says what it does not do: instruction selection can still move pure
  instructions such as MFMAs across it. Comment only; no code object changes.
- [patch] sched: `prio(n)` emits `s_setprio` with an i16 immediate (through `jitkc.setprio`); LLVM 24 rejected the
  i32 form. No kernel in this tree calls it, so no code object changes.

## 1.1.0 (2026-11-19): adopts the compiler's device functions, schedule regions, LDS names, notes and hooks; every 1.0 kernel is byte-identical (std side)

- [minor] sched (2): `region(pattern, fn, opts)` (jitkc.schedule); `wait_vm` / `wait_lgkm` / `wait_all` are
  `jitkc.wait` (every generation; the same immediate on CDNA).
- [minor] xwg (2): `last_block{...}` (single pass, acq_rel counter), `atomic_max`, `atomic_min`.
- [minor] tiles (2): `groups(d)` (jitkc.num_groups), `persistent_carry` (iter_args).
- [minor] copy (2): mode `"async"` (global -> LDS without a resource, CDNA); target: `global_load_lds_sizes`.
- [minor] pipeline (2): `pingpong{...}` (two wave groups, schedule regions + s_setprio), `kloop_carry`.
- [minor] lds (4): `Layout:alloc(elem, extra, name)`, `arena{name}` (named LDS symbols).
- [minor] hook (1, new): fail-closed hook calls for blocks (jitkc.hooks); frag / epilogue / block.rows /
  block.moe route their hook calls through it.
- [minor] mma (2): `publish(atom)` (lane maps as an artifact note); wmma / mfma `lanes_static`.
- [minor] block.moe (2): `entry` (uniform table entry with a range fact), `count` (expert counters).
- [minor] version: `jitkc.import("std")` is this table; the descriptor `"std"` pin is declarative.

## 1.0.0 (2026-11-19): first versioned release

- [minor] version (1): `std/VERSION`, `pin(major)` (fail closed), `at_least(major, minor)`.
- [minor] types (1), target (1): type-string helpers; derived per-arch facts and the hardware-verification table.
- [minor] mma (1), mfma (1): one atom contract over wmma / mfma / dot; wave64 MFMA atoms (32x32x8, 16x16x16,
  32x32x16, 16x16x32, 32x32x2, 16x16x4), `split`, `load`, lane-map accessors. wmma (2): contract fields.
- [minor] buffer (3): `flags` / `pointee` / `unsigned` options, `load_elem` / `store_elem`, `load_lds` (CDNA DMA).
- [minor] convert (2): bf16 rounding modes (rne, rne_nan, away, trunc, cast), `bf16_word` (mask | perm),
  `bf16x2`, `sat`, `to_int_sat`.
- [minor] math (1): exp2 / rcp / rsq (hw | ieee), max / min (propagate | number | maxnum), tanh, erf, sigmoid,
  silu, gelu, dx10_clamp.
- [minor] shuffle (1): `xor32`, `permlane32_swap`, `permlanex16{old}`; `from_lane` emits the address first.
- [minor] index, view, copy, grid (1); lds (3): arena, `rows_per_key` swizzle, `read_tr16`.
- [minor] reduce (1): `peer` exported; welford, scan, xwg, frag, mask (1); quant (2): `order = "clamp_first"`.
- [minor] sched, tiles (1); pipeline (1) unchanged API.
- [minor] block.rows, block.gemm, block.quant, block.moe, block.attn, block.igemm (1).
- [minor] reduce, rng, convert, quant: from the std prototype.
