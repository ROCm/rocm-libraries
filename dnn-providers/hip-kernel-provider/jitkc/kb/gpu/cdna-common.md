# CDNA facts shared by gfx942 and gfx950

Facts that hold on both CDNA3 (gfx942) and CDNA4 (gfx950). Per-target numbers (CU counts, LDS size, atoms,
clocks) are in `gpu/gfx942.md` and `gpu/gfx950.md`; counters and power in `gpu/cdna-profiling.md`. Labels as in
the per-target pages. Sources: AMD CDNA3/CDNA4 ISA references and rocKE's optimization runbook
(`platform/dsl_docs/optimization/optimization_runbook.md`), kernel-trace skill
(`platform/dsl_docs/optimization/utilities/skills/kernel-trace-analysis.md`) and attention documents (`library/builders/gfx942/attention/`,
`library/builders/gfx950/attention/`). rocKE paths are relative to `dnn-providers/hip-kernel-provider/rocke/` in the
public ROCm/rocm-libraries repository.

## Target ID

| Fact | Label |
|---|---|
| A compile for the bare processor (`gfx942`, `gfx90a`) is xnack "any" (e_flags `xnack, sramecc` rather than `xnack-, sramecc+`): the backend must assume a page fault can replay a memory clause, so it breaks every load clause in which a load's destination overlaps a later load's address with an `s_nop`. A device running xnack off never needs those breaks. One 16-bit 3-tap implicit-GEMM kernel had 153 such breaks for `gfx942` and none for `gfx942:sramecc+:xnack-`; the bare build issued 10-35% more TCP-to-TCC read requests at equal VMEM instruction counts, and the excess went away with the full target ID | VERIFIED(compiler: e_flags `0x54c` against `0xe4c`); counters and timing VERIFIED on MI325X, one kernel family |
| Compile and compare for the device's full target ID (`rocminfo`, or `hipDeviceProp_t::gcnArchName`, e.g. `gfx942:sramecc+:xnack-`) on both sides of every comparison: jitKC `--target gfx942:sramecc+:xnack-`, hipcc `--offload-arch=gfx942:sramecc+:xnack-` (HIPRTC compiles for the device's ID). An ISA comparison with a bare target on either side compares code the device does not run. Check the e_flags of every object you time: `llvm-readelf -h` prints `xnack-, sramecc+` | VERIFIED(compiler) |

## MFMA latency and dependency hazards

| Fact | Label |
|---|---|
| Pipeline depth (cycles; the ISA references' "Cycles" column, one pass = 4 cycles): f16/bf16 `16x16x16` 16, `32x32x8` 32; fp8 `16x16x32` 16, `32x32x16` 32; f32 `16x16x4` 32, `32x32x2` 64; the multi-block forms twice their single-block K-halves (f16 `32x32x4_2B` 64, `16x16x4_4B` 32, every `4x4x4_16B` 8); f64 `16x16x4` 32 on gfx942, 64 on gfx950. CDNA4 f16/bf16 `16x16x32` 16, `32x32x16` 32; i8 `16x16x64` 16, `32x32x32` 32; F8F6F4 `16x16x128` 16 (32 if A or B is fp8), `32x32x64` 32 (64 if A or B is fp8). A 32x32 atom occupies the matrix pipe twice as long as the 16x16 atom of the same type. gfx908 and gfx90a are not covered here: their f16/bf16/i8 atoms take twice as many passes (the CDNA1 ISA: `16x16x16f16` 8 passes, `32x32x8f16` 16), see `gpu/gfx908.md` | SOURCED(MI300 CDNA3 ISA sec. 7.1.2 Table 28 p.42; CDNA4 ISA sec. 7.1.2 Table 28 p.43) |
| An MFMA that accumulates into the same destination as the previous MFMA (SrcC = previous vDst) forwards: back-to-back accumulation needs 0-2 waits (2 after a 2-pass MFMA, else 0) | SOURCED(CDNA3 ISA sec. 7.5 Table 37 p.56; CDNA4 ISA sec. 7.6 p.67) |
| An MFMA result read by VALU, memory or LDS instructions, or as SrcA/SrcB of another MFMA, has no forwarding path: independent instructions (or `s_nop`) between them for 8-, 16-, 32- and 64-cycle atoms: gfx950 5, 8, 12, 20; gfx942 5, 7, 11, 19. An overlapping (not identical) SrcC: gfx950 4, 6, 10, 18; gfx942 3, 5, 9, 17 | SOURCED(CDNA4 ISA sec. 7.6 p.67; CDNA3 ISA sec. 7.5 Table 37 p.56) |
| VALU write then MFMA read: 2 waits. VALU writes an SGPR then a vector memory instruction reads it: 5 waits, **not checked by hardware**. `v_cmpx` writes EXEC then MFMA: 4 waits | SOURCED(CDNA4 ISA sec. 7.6 p.66 and sec. 4.5 (the SGPR -> VMEM case); the same in the CDNA3 ISA sec. 7.5 Table 37 p.55 and sec. 4.5) |
| A loop with an `s_nop` per MFMA above about 0.5 places consumers inside the hazard window of the MFMA they read: the compiler pads the gap with `s_nop`. Interleave the next MFMA group's independent work, or order the jkl code so an accumulator is read one group later. One ported matrix kernel had 266-291 `s_nop` where its C original has 52-54, with no measured time cost | VERIFIED(compiler, gfx942); time cost UNVERIFIED |
| Inline-assembly MFMAs (std.mfma `acc_file = "agpr"`) get no waits from LLVM's hazard pass, so the code keeps them: a VALU write (including `v_accvgpr_write` / `v_accvgpr_mov`, `v_perm`, `v_mov`) before an MFMA reads the register as SrcA, SrcB or SrcC: 2 waits on gfx90a, gfx942 and gfx950; an LDS or global load writing the operand: only its `s_waitcnt` (the tables have no row for it); the next MFMA of the same opcode reading the result as SrcC: 0; anything else reading an MFMA result: 5, 11, 19 for 2-, 8-, 16-pass atoms on gfx90a, the gfx942 / gfx950 numbers above. `kb/tools/isa_stats.py` counts the misses (`hazard.valu_to_mfma`, `hazard.mfma_to_valu`; 0 on 50 LLVM-scheduled conv and GEMM listings) | SOURCED(CDNA2 ISA sec. 7.2 Tables 26-27 pp.47-48; CDNA3 ISA sec. 7.5 Table 37 p.55; CDNA4 ISA sec. 7.6 Table 38 p.66); counters VERIFIED(compiler) |
| Consequence: a softmax that reads the score accumulator straight after the QK MFMA stalls 8-12 slots per dependent read unless independent MFMAs (the previous tile's PV, another score block) are scheduled into the gap. The compiler inserts the waits; hand-placed schedules and inline assembly must respect them | derived from the rows above |

## Matrix operand packing

| Fact | Label |
|---|---|
| `16x16x32` atoms (f16/bf16 on gfx950, fp8/i8 on both): lane group `c = lane / 16` holds K elements `8c..8c+7`, **not** two concatenated 4-element halves. When folding two sub-problems into K = 32 (for example two filter taps of 16 channels), lane group 0 carries tap 0 channels 0-7, group 1 tap 0 channels 8-15, group 2 tap 1 channels 0-7, group 3 tap 1 channels 8-15 | SOURCED(ISA reference) |
| gfx950 scaled f8f6f4 MFMAs (`v_mfma_scale_f32_{16x16x128,32x32x64}_f8f6f4`, `std.mfma.scaled_atom`): each lane holds 32 values; 8-bit formats in K runs of 16 that the lane groups take in turn (group g: K 16g..16g+15 and 16(g+G)..), 6- and 4-bit formats one run of 32 (group g: K 32g..32g+31); lane l supplies the E8M0 scale of row l % m and K block l / m | VERIFIED(hw, MI355X: `jitkc_test_mma_lp`, every format pair, both shapes, codes decoded bit for bit and exact products, 2026-12-11) |
| fp8 / bf8 MFMA encodings: FNUZ on gfx942 (E4M3 bias 8, E5M2 bias 16, 0x80 the only NaN, no infinity), OCP on gfx950 (E4M3FN, E5M2): the same intrinsic reads the same byte differently (std.target `fp8_format`) | VERIFIED(hw: every code of both formats decoded through the MFMA, MI325X and MI355X, `jitkc_test_mma_lp`) |
| gfx950 8-bit-float MFMAs (fp8 / bf8, and every scaled f8f6f4 pair with an 8-bit operand or E3M2 x E3M2) do not sum their products to f32 accuracy: the error stays within K 2^-15 of the largest product (worst 2^-9.7 at K = 64, 2^-11.7 at K = 16; random codes, 42 forms, two runs). gfx942's fp8 MFMAs and gfx950's other 6- / 4-bit pairs meet the f32 accumulation bound (worst 2^-21) | VERIFIED(hw: MI355X, MI325X, `jitkc_test_mma_lp`) |
| MFMA modifiers: `cbsz` / `abid` (broadcast one block's A to 2^cbsz blocks, 4x4x4) behave as the CDNA3 ISA describes on gfx90a, gfx942 and gfx950; `blgp` (B lane-group pattern) does on gfx90a, and on gfx942 / gfx950 for the 4x4x4 blocks (blgp 5), but not on their single-block shapes (all five tested values differ from the documented remap on 32x32x16 and 16x16x32) | VERIFIED(hw: `jitkc_test_mma_lp`, instruction vs explicit remap, bit for bit) |
| The wrong packing compiles, runs and passes a 1e-2 tolerance, then fails at 1e-3 (max abs ~5e-3, ~10% of elements wrong): validate K-pack lane maps at 1e-3 | SOURCED(measured) |

## Buffer addressing limits

| Fact | Label |
|---|---|
| A buffer load past the resource's `num_records` returns zero; no fault is raised | SOURCED(ISA references) |
| Many kernels set `num_records` to `0x7FFF0000` as the largest safe 32-bit range, not to 2^31. With that value a 32-bit byte offset reads correctly only up to `0x7FFF0000`: a tensor of exactly 2 GiB silently reads zeros from its top 64 KiB. The limit of an i32 buffer path is its `num_records`, not 2^31 | SOURCED(measured) |
| Flat (global) loads with a 32-bit byte offset wrap at 2^31 bytes; kernels that index with i32 *element* offsets wrap at 2^31 elements | SOURCED(ISA reference) |
| Remedy for large tensors (paged KV caches reach ~11 GiB): fold the large part (for example page index x page stride) into a wave-uniform 64-bit base and keep only a small offset in the 32-bit field. Gate it on the actual tensor size, so small tensors keep the cheaper i32 path. Without it a 4 GiB bf16 cache read garbage (max abs ~1.4) | SOURCED(measured) |

## Caches and workgroup placement

| Fact | Label |
|---|---|
| Workgroups are dealt round-robin to the XCDs by linear workgroup ID (x varies fastest); each XCD has its own 4 MB L2 | SOURCED(ISA reference); 4 MB VERIFIED(rocminfo) on both targets |
| A grid whose useful workgroups all have even linear IDs (for example an x extent of 2 per item with only even x doing work) feeds half the XCDs | SOURCED(rocKE `library/builders/gfx950/attention/ALGORITHM.md` §5) |
| Capacity check for streaming operands: K plus V of one (batch, KV head) at head size 128 in bf16 is 512·S bytes, so one head fills an XCD's L2 at S ≈ 8K | SOURCED(rocKE `platform/dsl_docs/architecture/attention_thread_block_mapping_case_study.md`) |
| Last-level cache (MALL / Infinity Cache): 256 MB on MI300X, MI325X and MI355X | VERIFIED(rocminfo) |
| Non-temporal ("stream") loads for data read once per call: the right default when the call reads more than the last-level cache; data that fits should keep the default policy, so the next call over the same data (the next decode step) can hit in it. Measured with K/V that was not cache-resident: gfx950 faster on batched decode and neutral on single-sequence decode; gfx942 neutral to slightly faster. The 256 MB threshold itself was not measured | SOURCED(measured) |

## Cache policy (gfx942, gfx950)

std.buffer and std.copy take a named `policy` ("default", "stream", "coherent"); std.target's `cache_policy` fact holds the bits per generation. Each policy is defined as LLVM's own encoding of a global-memory form: "stream" = a `!nontemporal` access (`p:load(i, T, {md = "nontemporal"})`), "coherent" = a relaxed agent-scope atomic access. `tests/std/check_cache_policy.py` compiles both forms on every std target and checks that the code object's buffer, buffer -> LDS and global -> LDS instructions carry the same modifiers.

| Fact | Label |
|---|---|
| Cache-policy bits of a vector-memory instruction: `sc0`, `sc1` (scope) and `nt` (non-temporal). The aux operand of the buffer and LDS-DMA intrinsics maps bit 0 to `sc0`, bit 1 to `nt`, bit 4 to `sc1` | VERIFIED(compiler, LLVM 24: aux 1/2/16 disassemble as sc0/nt/sc1) |
| "stream" = `nt` on loads and stores; "coherent" = `sc1` on loads and stores (LLVM's agent-scope encoding). The DMA forms (`buffer_load_dword ... lds`, `global_load_lds_dword`) carry the same bits as a load | VERIFIED(compiler, tests/std/check_cache_policy.py) |
| `nt` is for data read once (the "stream" row in Caches and workgroup placement). An operand other workgroups reuse keeps the default: rocKE's square GEMM ran 9% faster with no bits on B's direct-to-LDS loads than with its streaming policy (`slc`/`nt`), which suits only one-shot operands (skinny / MoE GEMM) | SOURCED(rocKE optimization runbook §8.6, §17.2 item 14); jitKC timing UNVERIFIED |
| Measured, a std.buffer copy (y = x, f32, 16-byte loads and stores, 4 per thread), each policy against "default" on both sides, interleaved, bit-identical outputs, every pair run twice in opposite orders; speedup = default time / policy time; sizes per tensor (x and y each). gfx942 (MI325X): 1 GiB, stream loads + stores 1.13x (1.13, 1.13), stream loads 1.06x, stream stores 1.01-1.02x, coherent 1.01-1.03x; 64 MB (both tensors inside the 256 MB last-level cache) every policy slower, 0.83-0.99x (coherent 0.83-0.86x, stream loads 0.87-0.91x); 16 MB stream loads + stores 0.95x, stream stores 1.06-1.12x. gfx950 (MI355X): 1 GiB neutral, 0.97-1.02x; 64 MB stream loads 0.81x, stream loads + stores 0.86-0.87x, stream stores 1.01-1.03x; 16 MB stream loads + stores 0.85-0.87x, stream stores 1.12x | VERIFIED(timed, one copy kernel, jitkc-tools run --check variant --exact --time) |
| Rule from the row above: keep "default". Use "stream" only on data the kernel touches once and that no later kernel reuses while it is still cached, and only when the data is well past the last-level cache (it helped at 1 GiB on gfx942, was neutral on gfx950, and cost up to 19% when the data fit the cache). Measure before keeping it; "coherent" is for correctness (data another workgroup wrote in this dispatch), never for speed | VERIFIED(timed) for the copy kernel; other access patterns UNVERIFIED |

## LDS layout

| Fact | Label |
|---|---|
| XOR swizzle vs padding: below ~96 KB of LDS per CU use XOR (capacity is scarce); from ~128 KB pad (capacity is plentiful and padding costs 1-2 ALU per access against 5-7 for XOR); between, measure both. gfx942 (64 KB) is an XOR target, gfx950 (160 KB) a padding target. Padding still costs occupancy wherever LDS is the occupancy limiter | SOURCED(rocKE `platform/dsl_docs/optimization/optimization_runbook.md` §6.4a) |
| Reads and writes can have different conflict periods (on gfx950 `ds_read_b64/b128` 64 dwords, other accesses 32): a layout can need different swizzles for its read and write sides | SOURCED(ISA reference) |
| Per-target conflict rules (phases, period, passes, floor) for every access class are the LDS block of `std/target.lua`, priced by `tools/jitkc_lds.py`; `std.lds` `swizzle = "auto"` derives the pad or XOR swizzle from them and the kernel's read and write accesses together (tie: XOR below 128 KB of LDS, pad from 128 KB, the rule above). Measured on gfx906, gfx908, gfx90a, gfx942 and gfx950: reads follow rocKE's gfx90a rules (gfx950: its own b64/b128 rule, `gpu/gfx950.md`) within 5% on every pattern; writes have a throughput floor (b32 4, b64 and write2 6, b96 10 cycles an instruction; b128 and `ds_write2_b64` 13, 10 on gfx906/gfx908); `ds_read2_b64` / `ds_read2st64_b64` / `ds_write2_b64` serve each offset as one pass of the b64 rule, on gfx950 too, so store conflicts below the floor are free | VERIFIED(probe lds_banks: lds_probe, `tools/jitkc_lds_data.json`) |
| Row skew for 8-byte fragment reads: an MFMA fragment read of 8 bytes a lane (`ds_read_b64`, one row per lane) conflicts 2-way when the row pitch is 16 x odd bytes and is conflict-free at 8 x odd bytes. An 8-byte pad leaves 16-byte stores only 8-byte aligned, so the compiler emits each as one `ds_write2_b64` (adjacent offsets), which costs the `ds_write_b128` floor (13 cycles) when its halves are conflict-free: the 8-byte pad is free for the stores. `std.lds` prices such a store as that pair, and `swizzle = "auto"` tries the 8 x odd byte pads after the others (they win only when strictly cheaper). Measured at the copy-store pitches 40-144 bytes, alone and interleaved with MFMAs, a `ds_write2_b64` costs the same as the `ds_write_b128` it replaces (gfx90a, gfx942, gfx950); the predicted gain is on the read side, and it reaches wall time only where LDS limits the loop (a compute-bound gfx942 conv GEMM tile ran 0.92-0.98x with the 8-byte pad, 1.00-1.06x elsewhere) | conflict rules and the store cost VERIFIED(probe lds_banks); the split VERIFIED(compiler, gfx90a / gfx942 / gfx950 LLVM 24, tests/lds_emitted); wall time SOURCED(measured, one kernel family) |
| Async global-to-LDS copies (`buffer_load ... lds`, `global_load_lds_*`) write lane n to LDS slot n, so the destination cannot be swizzled. Swizzle the source instead: with 16-byte chunks, store chunk c of row r at LDS chunk `c ^ (r mod chunks_per_row)` by letting the lane that writes chunk c fetch global chunk `c ^ (r mod chunks_per_row)`; readers apply the same permutation. `chunks_per_row` must be a power of two (24 chunks, as at head size 192 in 2-byte elements, lets the XOR leave the row) | SOURCED(ISA reference) |
| A loader that stages through registers can permute on the LDS store instead (gfx942's wide K/V feed does) | SOURCED(rocKE `platform/dsl_docs/optimization/optimization_runbook.md` §6.4a) |
| The LDS read instruction follows the alignment the compiler can prove: 8 bytes at 4-byte alignment become `ds_read2_b32`, at 8 `ds_read_b64`; 16 bytes at 16 `ds_read_b128`. Pass the alignment the layout guarantees (`p:load(i, T, align)`, or `align` of `std.lds.read_shifted`), and form element-to-dword indices with `>>` / `jitkc.ushr` (or under `jitkc.ir_flags("nsw")`), not a signed `/`: the division costs 4 VALU and hides the index's low bits. A 16-bit window that starts at an odd element needs one aligned read of one more dword plus `v_alignbyte` per dword (`std.lds.read_shifted`). They differ in bank conflicts: `ds_read2_b32` is two b32 passes (32 lanes, one dword each), `ds_read_b64` four phases of 16 lanes with both dwords; both take 4 cycles conflict-free, but an address pattern can conflict in one and not the other (`tools/jitkc_lds.py`) | VERIFIED(compiler, gfx942 LLVM 24); conflict rules VERIFIED(probe lds_banks, gfx906, gfx908, gfx90a, gfx942, gfx950) |
| `SQ_LDS_BANK_CONFLICT / SQ_ACTIVE_INST_LDS` is a rate per LDS-active cycle: removing LDS instructions can raise it while total conflict cycles fall. Judge an LDS change by conflict cycles and LDS instructions per MFMA, not by the rate | SOURCED(measured) |

## Packed f32

| Fact | Label |
|---|---|
| gfx90a, gfx942 and gfx950 have `v_pk_fma_f32`: two f32 fmas per lane in one VALU issue. `jitkc.fma` on `vec<f32,2>` operands (or `std.math.fma2`) always becomes it. Scalar f32 fmas become it only when LLVM's SLP vectorizer pairs them: it does for small isomorphic chains, and declined for most of a 3x3x3 direct-conv inner loop whose weights come from scalar loads (108 of 756 FMA instructions packed) | VERIFIED(compiler, gfx942 LLVM 24) |
| Pair the accumulators explicitly: two output channels, or two output columns, that share one operand (`acc2 = math.fma2(x, jitkc.vec(w0, w1), acc2)`). In that direct conv every FMA became packed (432 `v_pk_fma_f32`, no scalar fma): VALU instructions -25%, +11 VGPRs. Targets without the instruction get two scalar fmas from the same code | VERIFIED(compiler, gfx942 LLVM 24); timing UNVERIFIED |

## Wait counters

| Fact | Label |
|---|---|
| gfx9 counts vector-memory stores in `vmcnt` (there is no `vscnt`): a wait for loads issued before some stores becomes `vmcnt(<number of younger stores>)` only when the compiler can count them statically, and `vmcnt(0)` otherwise, which also waits for the stores. In a rolled loop that stores a finished tile and then loads the next, the counts merged at the loop header force `vmcnt(0)`. Issue the stores after the next loads have been consumed (written to LDS), or unroll by two so the counts are static. One grouped-conv rows kernel ran at 0.57x its C original's speed with matching loads, MFMAs and barriers; the waits were the difference found | SOURCED(ISA reference); compiler and timing VERIFIED on one kernel family (gfx942) |

## Registers

| Fact | Label |
|---|---|
| Occupancy comes from the compiler's report (`; Occupancy:` in the assembly, or the code object's VGPR/AGPR/LDS fields), not from a hand model. Hand models that treat gfx942 AGPRs as a separate 256-entry pool, or give gfx950 64 KB of LDS, disagree with the per-target pages | SOURCED(per-target pages) |
| Forcing MFMA accumulators out of AGPRs (`maxnreg`-style caps, AGPR allocation 0) on an MFMA-heavy kernel spills the accumulators through VGPRs: 4.5x slower in one measurement. Where the kernel already has no AGPR moves the change is flat | SOURCED(measured) |
