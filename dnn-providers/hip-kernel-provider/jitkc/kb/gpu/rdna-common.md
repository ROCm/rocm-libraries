# RDNA facts shared by gfx11 and gfx12

Hardware and code-generation facts that hold on RDNA3 / RDNA3.5 (gfx11) and RDNA4 (gfx12); a target's own page
(`gfx1151.md`) holds its machine facts. Labels as in `gfx1151.md`; `assembler` = the ROCm SDK's `llvm-mc` accepting
or refusing the instruction for that `-mcpu`, which encodes the ISA's operand rules.

## VALU dual issue (VOPD)

| Fact | Label |
|---|---|
| A VOPD instruction (`v_dual_<X> ... :: v_dual_<Y> ...`) issues two VALU operations of one wave32 wave at once: two FMAs in one issue slot. wave32 only | VERIFIED(assembler gfx1151, gfx1201; compiler) |
| The FMA forms are `v_dual_fmac_f32` (the accumulator is the destination) and `v_dual_fmaak_f32` / `v_dual_fmamk_f32` (a literal operand). gfx11 and gfx12 have no `v_dual_fma_f32` (a separate addend); gfx1250 has it. LLVM forms VOPD only from two-address FMAs: an accumulator whose old value dies at the FMA (`v_fmac_f32`), never a `v_fma_f32` or a `v_fma_mix_f32` (VOP3 / VOP3P) | VERIFIED(assembler gfx1151, gfx1201, gfx1250); LLVM side VERIFIED(compiler: no VOP3 FMA in any pair) |
| Operand rules of a pair: the two `src0` operands in different VGPR banks (bank = register number mod 4), the two `src1` operands in different banks, one destination even and the other odd. gfx11 also refuses the same VGPR in both `src0` (or both `src1`) slots; gfx12 accepts the same VGPR. SGPR `src0` operands in both halves are accepted | VERIFIED(assembler gfx1151, gfx1201: `src0 operands must use different VGPR banks`, `one dst register must be even and the other odd`) |
| A fragment read as one vector LDS load (`ds_load_b128`, 4 elements) lands in 4 consecutive registers starting at a multiple of 4, so element e of every fragment is in bank e mod 4: two FMAs of the same reduction element never pair (both `src0` in one bank, both `src1` in one bank); FMAs of two different elements always meet the bank rules | VERIFIED(compiler, gfx1201: conv_gemm's fma tile pairs only FMAs of different elements; tests/kernels/valu_gemm with the FMAs emitted element by element and that order held: 0 pairs) |
| LLVM forms the pairs after register allocation, from instructions next to each other in the schedule. The scheduler reorders a straight-line block freely: given one reduction step (8 x 8 outputs, 4 elements) as one block it groups the FMAs by element, row by row, whatever order they were emitted in, and pairing collapses (21% of FMAs paired on gfx1201, 16% on gfx1151). `llvm.amdgcn.sched.barrier(0)` every 8 FMAs holds the emitted order: 91% / 85%. The same barriers around FMAs emitted element by element give 0% | VERIFIED(compiler, LLVM 24, tests/kernels/valu_gemm) |
| Accumulator allocation order decides which FMAs can pair: neighbouring FMAs pair only with destinations of opposite parity and sources in different banks, so the order a kernel lays out its accumulators in (which index is innermost) decides how many neighbours meet the rules. A grouped VALU backward-weights convolution went from 522 to 736 dual FMAs (`v_dual_fmac_f32`) a code object with the output channel k innermost in its accumulator order; its time did not change. A pitfall to check (isa_stats `vopd_pairs`) when pairing is low, not a proven speedup | VERIFIED(compiler: dual-FMA counts, gfx11 / gfx12); speed: neutral on that kernel (timing), a gain elsewhere UNVERIFIED |
| `s_delay_alu` marks a VALU instruction that reads a result of one of the last few VALU issues (`VALU_DEP_1` .. `VALU_DEP_4`). Per-output FMA chains of 4 (the conv fma tile's order) put 152 a loop on gfx1201 and 80 on gfx1151 for 1024 FMAs; an accumulator updated again about 8 FMAs later puts 6-8 | VERIFIED(compiler, LLVM 24); the cycles a delay costs UNVERIFIED (not probed) |
| Holding the order costs registers: the scheduler can no longer read a step's fragments row by row as it consumes them (valu_gemm 8 x 8 f32: 118 -> 138 VGPRs, 12 -> 10 waves per SIMD on gfx1201 / gfx1151) | VERIFIED(compiler, LLVM 24) |
| 16-bit operands: LLVM folds an f16 -> f32 conversion feeding an FMA into `v_fma_mix_f32` (VOP3P: never paired, the 16-bit source stays live); a bf16 -> f32 conversion (a shift) is hoisted with its load. Widening once through `jitkc.opaque` at first use: f16 175 -> 128 VGPRs and 1044 -> 872 VALU a loop, 84% paired (gfx1201); bf16 224 -> 128 VGPRs | VERIFIED(compiler, LLVM 24, valu_gemm) |
| That f16 tile order is slower than the per-output order with `v_fma_mix_f32`: 0.88x on gfx1151, 0.89x on gfx1201 (valu_gemm 4096^3, 982 against 1128 instructions a loop, both 10 waves a SIMD); which of the held order, the conversions at first use or the register change costs the time is not isolated. std.fma_tile keeps the per-output order for f16 without packed f32 (then 0.99x / 1.01x: the same loop). bf16, widened once in the tile order, runs 1.03x / 1.07x | VERIFIED(timing); cause UNVERIFIED |
| conv_gemm's 128 x 128 x 16 f32 fma tile went from 80% to 91% paired and 234 to 0 `s_delay_alu` and ran 0.99-1.02x on gfx1201 (1.06-1.09x on gfx1151). Each 4-element step reads its 16 fragments into the same registers, waits for them, then computes; reading the next step's fragments first (24 in flight, as hipBLASLt's 24-37) ran 0.96-1.00x on gfx1201 and 0.93-0.96x on gfx1151: LDS latency at this occupancy is not what limits it. Open: hipBLASLt's same-k pairs from a row-major register layout (`kb/playbooks/gemm-wmma.md` §VALU (fma) tiles) | VERIFIED(timing, ISA) |

## VALU GEMM order (the rules std.fma_tile implements)

1. Update every accumulator once per reduction element, never one accumulator twice in a row (no k-chains):
   per-output loops in reduction order put a dependency stall on nearly every FMA.
2. Alternate reduction elements between neighbouring FMAs (vector-loaded fragments: element e sits in bank e mod 4)
   and keep each accumulator's elements in order (the same bits as the per-output loop, on every target).
3. Hold that order with a scheduling barrier every 8 FMAs; one fence per step alone lets the scheduler regroup the
   FMAs by element.
4. Keep the accumulators two-address (`fmac`): widen bf16 operands to f32 once, outside the FMA. f16 is the
   exception measured so far: the per-output order with the conversion folded into `v_fma_mix_f32` ran faster.
5. Fragment prefetch into a second register set did not pay on the conv tile (measured, above); the next candidate
   is a register layout that pairs FMAs of the same k.

Numbers and the conv_gemm comparison: `kb/playbooks/gemm-wmma.md` §VALU (fma) tiles. Code: `B/std/fma_tile.lua`.
