-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.mfma: wave64 MFMA atoms (CDNA1-4: gfx908, gfx90a, gfx942, gfx950) with the std.mma atom contract.
--
--   local mfma = jitkc.import("std.mfma")
--   local A = mfma.atom{ab = "f16"}                     -- 32x32x8 f16 -> f32 (default shape)
--   local A = mfma.atom{ab = "bf16", shape = "32x32x16"}  -- gfx950's K-packed atom
--   local A = mfma.atom{ab = "xf32", shape = "16x16x8"}   -- gfx942: f32 data, TF32 multiply
--   local ln = A:lanes(tid % 64)                        -- {lane, idx = lane % m, grp = lane / m}
--   acc = A:mma(a, b, acc)                              -- vec<f32,16> for 32x32, vec<f32,4> for 16x16
--   local ops = A:split(lds:load(off, "vec<f16,8>", 16))  -- one 16-byte K run -> 1 or 2 operands
--   local row, col = A:c_row(ln, i, base), A:c_col(ln, base)   -- accumulator slot i's element
--   local S = mfma.sparse_atom{ab = "f16"}              -- gfx942 / gfx950: 2:4-sparse 16x16x32 (smfmac)
--   acc = S:mma(a4, b8, acc, S:index{0, 1, 2, 3})       -- A compressed to 4 values a lane
--   local Q = mfma.atom{ab = "fp8", b = "bf8", shape = "16x16x32"}   -- gfx942 / gfx950: fp8 x bf8 -> f32
--   local I = mfma.atom{ab = "i8"}                      -- i8 -> i32 (32x32x8 gfx908 / gfx90a, 32x32x16 gfx942+)
--   local a = Q:load_row(bytes, row * Q.k, ln)          -- a lane's operand from a K-contiguous byte row
--   local X = mfma.scaled_atom{a = "fp4", b = "fp8", shape = "16x16x128"}   -- gfx950 MX: E8M0 scales
--   acc = X:mma(X:load_row(ap, r * 64, ln, "a"), X:load_row(bp, c * 128, ln, "b"), acc, sa, sb)
--
-- Lane maps (wave64; m = n = 32 or 16; G = 64 / m lane groups; grp = lane / m, idx = lane % m;
-- kpl = k / G elements per lane):
--   A (src0)  lane: row idx, K elements grp * kpl .. grp * kpl + kpl - 1
--   B (src1)  lane: column idx, the same K elements
--   C slot i  row (i / 4) * 4G + 4 * grp + i % 4, column idx       (32x32: 8*(i/4) + 4*grp + i%4)
-- The 4x4x4 shape is 16 independent 4x4x4 products (blocks): lane l works in block l / 4 (grp), row /
-- column l % 4 (idx) and holds all 4 K elements (k_lane_invariant); C slot i is row i, column idx of its
-- block. A:block(ln) is the lane's block; the other coordinates are within the block (blocks = 16).
-- Shapes (f32 accumulate) and targets:
--   "32x32x8", "16x16x16"   f16 all; bf16 (".1k", raw-bit vec<i16,4> operands) gfx90a, gfx942, gfx950
--   "32x32x4", "16x16x8"    bf16 (CDNA1 form: 2 bf16 a lane, vec<i16,2> operands) gfx908, gfx90a;
--                           xf32 (f32 data, multiplied at TF32 precision, vec<f32,2>) gfx942
--   "32x32x16", "16x16x32"  f16 / bf16 (vec<bf16,8> as is) gfx950
--   "32x32x2", "16x16x4"    f32 (kpl = 1) all
--   "4x4x4"                 f16 all; bf16 (".1k") gfx90a, gfx942, gfx950; i8 all; 16 blocks
-- Low-precision shapes (lowp = true; A / B bytes, so frag_type vec<i8,kpl>, operand i32 / i64 / vec<i32,4>; bits 8):
--   "32x32x16", "16x16x32"  fp8 / bf8 (A and B independently: opts.b), f32; i8 -> i32: gfx942, gfx950
--   "32x32x8", "16x16x16"   i8 -> i32 (4 a lane, i32 operands): gfx908, gfx90a
--   "32x32x32", "16x16x64"  i8 -> i32 (16 a lane, vec<i32,4>): gfx950
-- fp8 / bf8 are E4M3 / E5M2 in the target's encoding (A.fp8_format, std.target fp8_format): FNUZ on gfx942
-- (bias 8 / 16, 0x80 the only NaN, no infinity), OCP on gfx950 (E4M3FN: no infinity, S.1111.111 NaN; E5M2
-- IEEE-like). i8 is signed. Lane maps as above (one contiguous run of kpl bytes); A:runs(ln) = {{k0, kpl}},
-- A:load_row(bp, rowbase, ln) loads it from a K-contiguous byte row at byte rowbase of a ptr<i8>.
-- Scaled atoms (mfma.scaled_atom{a, b, shape = "32x32x64" | "16x16x128"}; gfx950: v_mfma_scale_f32_*_f8f6f4):
-- A and B each "fp8" (E4M3), "bf8" (E5M2), "fp6" (E2M3), "bf6" (E3M2) or "fp4" (E2M1), OCP, 32 values a lane in
-- bits words (vec<i32,8 | 6 | 4>, packed from the low bit); D = sum_k (a sa)(b sb) + C in f32 with E8M0 scales
-- (2^(s - 127)) per row (column) and K block of 32. Lane maps: 8-bit: K runs of 16 taken by the G lane groups in
-- turn (group g: 16 g .. 16 g + 15 and 16 (g + G) ..); 6- / 4-bit: one run of 32 (group g: 32 g ..). Lane l
-- supplies the scale of row (column) l % m and K block l / m (S:scale_coord): byte opsel of its i32 sa / sb.
-- S:runs(ln, bits), S:load_row(bp, rowbase, ln, "a" | "b"). M.has_scaled().
-- Labels: VERIFIED(hw) by jitkc_test_mma_lp (every code of every format decoded bit for bit as OCP MX v1.0 /
-- PyTorch float8_e4m3fn, e5m2, e4m3fnuz, e5m2fnuz read it; exact products bit for bit; random products) on gfx942
-- (MI325X: fp8 / bf8 FNUZ, i8), gfx950 (MI355X: fp8 / bf8 OCP, i8, every scaled pair and shape) and gfx90a (MI210:
-- i8), 2026-12-11; gfx908 SOURCED (lane maps: CDNA ISA operand tables, via rocKE), not run.
-- Precision: on gfx950 the atoms with an 8-bit-float operand, and the scaled E3M2 x E3M2 pair, do not sum their
-- products to f32 accuracy: the error stays within K 2^-15 of the largest product (model: products aligned to the
-- largest with ~16 fraction bits; worst measured 2^-9.7 at K = 64, 2^-11.7 at K = 16, two runs of 42 forms on
-- MI355X); gfx942 fp8 and the other gfx950 6- / 4-bit pairs meet the f32 accumulation bound (worst 2^-21).
-- Default shape (M.default_shape): "32x32x8"; bf16 on gfx908 (no .1k forms) "32x32x4"; xf32 "32x32x4"; f32
-- "32x32x2". M.has(ab [, shape]) / M.has_sparse(): whether this target has the atom (never declines).
-- Double-K atoms (gfx950 f16 / bf16): 32x32x16 and 16x16x32 take as many matrix-pipe cycles as 32x32x8 and
-- 16x16x16 (CDNA4 ISA sec. 7.1.2, SOURCED) and do twice the K, so a tile needs half the MFMAs (a 32x32x8 GEMM
-- kept the matrix pipe busy 1.94x as long as a double-K one for the same FLOPs, VERIFIED(counters, MI355X)). M.wide_shape(ab, shape) gives a 16-bit shape's double-K form on
-- this target (nil where there is none). mfma.atom{ab, bk = BK} with no shape: the default shape, or its double-K
-- form where BK >= 32 is a multiple of its K. An atom whose shape was not given carries auto_shape = true:
-- std.block.gemm may widen it for its tile.
-- xf32: A.ab = "f32" (the element type in memory and registers), A.math = "xf32". The instruction itself
-- drops the low 13 mantissa bits; A:round(v) rounds f32 values to nearest-even TF32 first (NaN stays a
-- quiet NaN, inf stays inf), once where a fragment is loaded, not at every MFMA that reuses it.
-- Modifiers (cbsz, abid, blgp): 0 unless opts.mods is a table {cbsz, abid, blgp} (meanings at M.blgp_src).
-- opts.mods = "const" creates one i32 0 at atom() and passes it three times (one shared constant); "inline"
-- (default) passes jkl 0s (a fresh constant per call, the FlyDSL ports' form). Same instruction; the BIR text
-- (and so the byte-identity of a migration) depends on it.
-- Accumulator register file (opts.acc_file): "vgpr" (default) leaves it to LLVM, which on gfx90a / gfx942 / gfx950
-- selects the MFMAs' VGPR form and, past 256 registers, copies accumulators between VGPRs and AGPRs inside the K loop
-- (a 128x128 wave tile of 32x32x8 f16 on gfx942: 280-336 v_accvgpr moves and 474-569 VALU per loop of 64 MFMAs; bf16
-- also spills, VERIFIED(compiler); no LLVM attribute or option tried changes that, kb/gpu/gfx942.md). "agpr" keeps them
-- in AGPRs on those unified-file targets: each MFMA is one inline-assembly instruction whose result and SrcC are one
-- AGPR tuple ("=a" tied to C), so the accumulators never leave the AGPR file inside the loop (the same tile: no AGPR
-- moves, 30 VALU). gfx908 has a separate AGPR file and MFMAs only in their AGPR form: "agpr" is the intrinsic there.
-- 16- and 32-bit float atoms only (not the low-precision, 4x4x4 or modifier forms); A.acc_file says which applies.
-- Hazards. LLVM's hazard pass does not see into inline assembly, so the atom keeps the waits the ISA tables require
-- (CDNA2 ISA sec. 7.2 Tables 26-27, CDNA3 ISA sec. 7.5 Table 37, CDNA4 ISA sec. 7.6 Table 38; kb/gpu/cdna-common.md):
--   VALU writes a VGPR / AGPR, an MFMA reads it (SrcA, SrcB or SrcC): 2 waits (gfx90a, gfx942, gfx950). VALU covers
--     v_accvgpr_write / v_accvgpr_mov (zeroed or copied accumulators) and v_perm / v_mov / v_lshl_or (operands
--     packed or concatenated in registers).
--   An LDS or global load writes the operand: no wait beyond s_waitcnt, which LLVM inserts for the asm's inputs.
--   The previous MFMA writes SrcC with the same opcode (the accumulation chain): 0 waits (SrcC forwarding).
--   An MFMA result read by VALU, memory or LDS: up to 19 waits (gfx90a, gfx942: 16-pass atoms) or 20 (gfx950).
-- So: A:mma(a, b, c, {direct = true}) is the bare MFMA, for operands that are each one load's result; without it
-- (operands that may be built by VALU) the MFMA is preceded by s_nop 1 (2 waits). A:acc_in(values) puts 2 waits
-- after accumulators were written by VALU (zero-initialised, folded): the first MFMA of the chain can then be
-- direct. A:acc_out(values) puts 24 waits (s_nop 7 x 3) before the accumulators are read. std.block.gemm calls all
-- three; tools/golden.py ISA rules count what is left (isa_stats hazard.valu_to_mfma, hazard.mfma_to_valu).
-- Contract fields (std.mma): family = "mfma", wave = 64, m, n, k, k_per_lane, frag_type, operand_type,
-- acc_type, acc_slots, intrinsic, k_lane_invariant, ab_replicated = false, c_layout = "mfma"; also
-- math (ab, or "xf32"), b_math (B's type), bits, lowp, fp8_format, blocks (1, or 16 for 4x4x4: std.block.gemm
-- and std.frag decline it) and issue_cycles
-- (matrix-pipe cycles of one atom, std.sched.hotloop; sources at issue_cycles below).
-- Sparse atoms (mfma.sparse_atom{ab = "f16" | "bf16"}; shape "16x16x32"): v_smfmac_f32_16x16x32, gfx942
-- and gfx950. B is dense as for a 16x16 atom (kpl = 8: K grp * 8 ..). A holds 4 values a lane: its 8 K
-- elements are two groups of 4, each with at most 2 nonzeros, kept in ascending K order; values 0, 1
-- belong to the first group, 2, 3 to the second. S:index{p0, p1, p2, p3} (jkl integers, positions 0..3
-- in the group, p0 < p1, p2 < p3) packs the positions into the instruction's index operand (2 bits each,
-- p0 lowest); a device i32 is passed as is. S:a_coord(ln, e, pos) -> row, k for value e with positions
-- pos (a table of 4). Fields: kind = "smfmac", a_per_lane = 4, a_type (vec<ab,4>), a_operand_type, and
-- the 16x16 atom's m, n, k, k_per_lane, frag_type (B), operand_type (B), acc_type, acc_slots, intrinsic.
-- Targets: VERIFIED(hw) by jitkc_test_mfma (every form the target has vs a CPU reference, and the gemm_blocks
-- tile bit-exact on integers; 2026-12-03) on gfx908 (MI100), gfx90a (MI210) and gfx942 (MI325X: also xf32,
-- 4x4x4, smfmac); gfx950 VERIFIED(hw) for 32x32x8 / 32x32x16 in an LDS-tiled GEMM, its other forms COMPILED.
-- Others: jitkc.require (clean decline), as is a shape or element type the target lacks.
-- Do not use when: the target is wave32 (gfx1250's WMMA is a different atom: std.mma).

local M = {}
M.VERSION = 6

local types = jitkc.import("std.types")

-- Target sets: a shape's form exists on these base processors (nil = every MFMA target).
local NO_908 = {gfx90a = true, gfx942 = true, gfx950 = true}
local CDNA1_BF16 = {gfx908 = true, gfx90a = true}
local G942 = {gfx942 = true}
local G950 = {gfx950 = true}
local SPARSE = {gfx942 = true, gfx950 = true}
local G94 = {gfx942 = true, gfx950 = true}
local CDNA12 = {gfx908 = true, gfx90a = true}

-- 8-bit floats: "fp8" (E4M3) and "bf8" (E5M2), A and B independently (mixed pairs are their own instruction).
-- Encoding per target: std.target fp8_format ("fnuz" on gfx942, "ocp" on gfx950).
local F8 = {fp8 = true, bf8 = true}
local F8_SHAPES = {["16x16x32"] = true, ["32x32x16"] = true}

-- {intrinsic suffix, operand type (nil = frag type), targets, element type (nil = ab)}
local SHAPES = {
  ["32x32x8"]  = {f16 = {"32x32x8f16"}, bf16 = {"32x32x8bf16.1k", "vec<i16,4>", NO_908}},
  ["16x16x16"] = {f16 = {"16x16x16f16"}, bf16 = {"16x16x16bf16.1k", "vec<i16,4>", NO_908}},
  ["32x32x4"]  = {bf16 = {"32x32x4bf16", "vec<i16,2>", CDNA1_BF16}, xf32 = {"32x32x4.xf32", nil, G942, "f32"}},
  ["16x16x8"]  = {bf16 = {"16x16x8bf16", "vec<i16,2>", CDNA1_BF16}, xf32 = {"16x16x8.xf32", nil, G942, "f32"}},
  ["32x32x16"] = {f16 = {"32x32x16.f16", nil, G950}, bf16 = {"32x32x16.bf16", nil, G950}},
  ["16x16x32"] = {f16 = {"16x16x32.f16", nil, G950}, bf16 = {"16x16x32.bf16", nil, G950}},
  ["32x32x2"]  = {f32 = {"32x32x2f32", "f32"}},
  ["16x16x4"]  = {f32 = {"16x16x4f32", "f32"}},
  ["4x4x4"]    = {f16 = {"4x4x4f16"}, bf16 = {"4x4x4bf16.1k", "vec<i16,4>", NO_908}, i8 = {"4x4x4i8", "i32"}},
}
-- i8 (signed) -> i32 accumulation: {suffix, operand type, targets}; the element type is i8.
local I8 = {
  ["32x32x8"]  = {"32x32x8i8", "i32", CDNA12},
  ["16x16x16"] = {"16x16x16i8", "i32", CDNA12},
  ["32x32x16"] = {"32x32x16.i8", "i64", G94},
  ["16x16x32"] = {"16x16x32.i8", "i64", G94},
  ["32x32x32"] = {"32x32x32.i8", "vec<i32,4>", G950},
  ["16x16x64"] = {"16x16x64.i8", "vec<i32,4>", G950},
  ["4x4x4"]    = {"4x4x4i8", "i32", nil},
}

local function names(set)
  local t = {}
  for _, n in ipairs({"gfx908", "gfx90a", "gfx942", "gfx950"}) do
    if set[n] then t[#t + 1] = n end
  end
  return table.concat(t, ", ")
end

local function shape_dims(s)
  local d, cur = {}, ""
  for i = 1, #s do
    local ch = s:sub(i, i)
    if ch == "x" then d[#d + 1] = tonumber(cur); cur = "" else cur = cur .. ch end
  end
  d[#d + 1] = tonumber(cur)
  return d[1], d[2], d[3]
end

local Atom = {}
Atom.__index = Atom

-- Matrix-pipe cycles of one atom (A.issue_cycles; std.sched.hotloop's MFMA shadow). The ISA reference's
-- pipeline depths (kb/gpu/cdna-common.md, SOURCED): f16 / bf16 16x16x16 16, 32x32x8 32; fp8 16x16x32 16,
-- 32x32x16 32; f32 16x16x4 32, 32x32x2 64; f8f6f4 16x16x128 16 (32 when A or B is 8-bit), 32x32x64 32 (64).
-- Every other shape takes CK's C_MFMA_Inst_Cycle closed form (blkgemmpipe_scheduler.hpp, via rocKE
-- helpers/atoms.py mfma_cycle: 16 for n = 16, 32 for n = 32; SOURCED(CK), not an ISA number); 4x4x4 8.
-- The ISA references' "Cycles" column agrees for gfx942 / gfx950 on every shape here (MI300 CDNA3 ISA and CDNA4 ISA
-- sec. 7.1.2 Table 28, 4x4x4 included). gfx908 / gfx90a take twice the passes for their f16 / bf16 / i8 16x16 and
-- 32x32 atoms (CDNA1 ISA sec. 7.2 Table 29: 16x16x16f16 8 passes = 32 cycles, 32x32x8f16 16 = 64, SOURCED;
-- kb/gpu/gfx908.md); gfx90a the same (UNVERIFIED: the CDNA2 guide has no per-opcode table; its peak rate gives the
-- same 256 flop per SIMD-cycle).
local CDNA12_CYCLES = {gfx908 = true, gfx90a = true}
local function issue_cycles(m, k, math, wide8, name)
  if m == 4 then return 8 end
  if math == "f32" or CDNA12_CYCLES[name] then return m == 32 and 64 or 32 end
  local c = m == 32 and 32 or 16
  if wide8 then return 2 * c end
  return c
end
M.issue_cycles = issue_cycles

-- The default shape for an element type on this target.
function M.default_shape(ab, name)
  if F8[ab] then return "32x32x16" end
  if ab == "i8" then return (name == "gfx908" or name == "gfx90a") and "32x32x8" or "32x32x16" end
  if ab == "xf32" then return "32x32x4" end
  if ab == "bf16" and name == "gfx908" then return "32x32x4" end
  if ab == "f32" then return "32x32x2" end
  return "32x32x8"
end

-- The double-K form of a 16-bit shape on this target (gfx950: 32x32x8 -> 32x32x16, 16x16x16 -> 16x16x32), else nil.
local WIDE = {["32x32x8"] = "32x32x16", ["16x16x16"] = "16x16x32"}
function M.wide_shape(ab, shape)
  if ab ~= "f16" and ab ~= "bf16" then return nil end
  local w = WIDE[shape]
  if not w or not G950[jitkc.import("std.target").facts().name] then return nil end
  return w
end

-- The SHAPES-style entry of (ab, shape, b): {suffix, operand type, targets, element type, acc}; nil if none.
local function entry(ab, sh, b)
  if F8[ab] then
    if not F8_SHAPES[sh] or not F8[b or ab] then return nil end
    return {sh .. "." .. ab .. "." .. (b or ab), "i64", G94, "i8", "f32"}
  end
  if b and b ~= ab then return nil end
  if ab == "i8" then
    local e = I8[sh]
    return e and {e[1], e[2], e[3], "i8", "i32"}
  end
  local row = SHAPES[sh]
  return row and row[ab]
end

-- Whether this target has the (ab, shape [, b]) atom (shape default: M.default_shape); never declines.
function M.has(ab, shape, b)
  local base = jitkc.import("std.target").facts()
  if base.mma ~= "mfma" then return false end
  local e = entry(ab, shape or M.default_shape(ab, base.name), b)
  if not e then return false end
  return e[3] == nil or e[3][base.name] == true
end

-- Modifiers (opts.mods as a table {cbsz, abid, blgp}, jkl integers, default 0), checked here:
--   blgp 0..7  B lane-group pattern: lane l of the product reads lane M.blgp_src(blgp, l)'s B operand
--              (0 as is; 1 lanes 0-31 to 32-63; 2 lanes 32-63 to 0-31; 3 rotate: lane l reads l + 16 mod 64;
--              4..7 lanes 16 (blgp - 4) .. + 15 to every group of 16)
--   cbsz, abid multi-block shapes (4x4x4): block b reads A from block (b with its low cbsz bits replaced by
--              abid): the A of one block in each group of 2^cbsz blocks broadcast (A:a_src_block(b))
-- cbsz / abid: VERIFIED(hw) by jitkc_test_mma_lp (instruction = documented remap, bit for bit) on gfx90a (MI210),
-- gfx942 (MI325X) and gfx950 (MI355X). blgp: VERIFIED(hw) the same way on gfx90a (every shape) and on gfx942 /
-- gfx950 for the 4x4x4 blocks (blgp 5); on their single-block shapes the instruction does not do this remap (all
-- five tested values differ on 32x32x16 and 16x16x32, 2026-12-11), so blgp != 0 declines there (jitkc.require);
-- gfx908 SOURCED(CDNA1/2 ISA), not run. f64 MFMAs read blgp as negate bits (no f64 atom here).
function M.blgp_src(blgp, lane)
  if blgp == 0 then return lane end
  if blgp == 1 then return lane % 32 end
  if blgp == 2 then return 32 + lane % 32 end
  if blgp == 3 then return (lane + 16) % 64 end
  return 16 * (blgp - 4) + lane % 16
end
local function check_mods(mods, blocks)
  local cbsz, abid, blgp = mods.cbsz or 0, mods.abid or 0, mods.blgp or 0
  for _, v in ipairs({cbsz, abid, blgp}) do
    if type(v) ~= "number" or v < 0 or v % 1 ~= 0 then error("std.mfma.atom: mods are jkl integers >= 0") end
  end
  if blgp > 7 then error("std.mfma.atom: blgp is 0..7") end
  if cbsz > 0 and blocks == 1 then error("std.mfma.atom: cbsz / abid broadcast A between blocks: 4x4x4 only") end
  if cbsz > 4 or abid >= (1 << cbsz) then error("std.mfma.atom: cbsz is 0..4 and abid < 2^cbsz") end
  return cbsz, abid, blgp
end

-- mfma.atom{ab, b, acc, shape, bk, acc_file, mods = "inline" | "const" | {cbsz, abid, blgp}} (or mfma.atom(ab, acc, shape)).
-- bk (no shape): the K tile the atom runs over; picks the double-K form of the default shape where it fits.
function M.atom(p, acc, shape)
  if type(p) == "string" then p = {ab = p, acc = acc, shape = shape} end
  local ab = p.ab
  local base = jitkc.import("std.target").facts()
  jitkc.require(base.mma == "mfma", "std.mfma: no MFMA on " .. target.name)
  local sh = p.shape or M.default_shape(ab, base.name)
  if not p.shape and p.bk then
    local w = M.wide_shape(ab, sh)
    local _, _, wk = w and shape_dims(w)
    if w and p.bk >= 32 and p.bk % wk == 0 then sh = w end
  end
  if not SHAPES[sh] and not I8[sh] then error("std.mfma.atom: unknown shape '" .. tostring(sh) .. "'") end
  local e = entry(ab, sh, p.b)
  if not e then
    error("std.mfma.atom: no " .. tostring(ab) .. (p.b and (" x " .. tostring(p.b)) or "") .. " atom of shape " .. sh)
  end
  local acc_t = e[5] or "f32"
  if (p.acc or acc_t) ~= acc_t then
    error("std.mfma.atom: the " .. tostring(ab) .. " atom accumulates in " .. acc_t .. " (acc = \"" .. acc_t .. "\")")
  end
  local who = ab .. ((p.b and p.b ~= ab) and (" x " .. p.b) or "")
  if e[3] then
    jitkc.require(e[3][base.name] == true,
                  "std.mfma: the " .. sh .. " " .. who .. " atom exists on " .. names(e[3]) .. " only, not "
                  .. target.name)
  end
  local elem = e[4] or ab
  local m, n, k = shape_dims(sh)
  local blocks = m == 4 and 16 or 1
  local groups = 64 // (m * blocks)
  local kpl = k // groups
  local frag = types.vec(elem, kpl)
  local lowp = F8[ab] or ab == "i8"
  local a = setmetatable({
    family = "mfma", kind = "mfma", wave = 64,
    ab = elem, math = ab, acc = acc_t, shape = sh,
    b_math = p.b or ab,                -- B's type when it differs (fp8 x bf8)
    bits = types.bits(elem),           -- bits per A/B element in memory
    fp8_format = F8[ab] and base.fp8_format or nil,   -- "fnuz" (gfx942) | "ocp" (gfx950)
    m = m, n = n, k = k,
    groups = groups,                   -- lane groups along K (lane / m); 1 for 4x4x4
    blocks = blocks,                   -- independent products (16 for 4x4x4: lane / 4)
    k_per_lane = kpl,
    frag_type = frag,                  -- an A/B fragment as loaded
    operand_type = e[2] or frag,       -- what the intrinsic takes
    acc_type = "vec<" .. acc_t .. "," .. (m * n * blocks // 64) .. ">",
    acc_slots = m * n * blocks // 64,
    intrinsic = "llvm.amdgcn.mfma." .. acc_t .. "." .. e[1],
    k_lane_invariant = groups == 1, ab_replicated = false, c_layout = "mfma",
    issue_cycles = issue_cycles(m, k, ab, false, base.name),
    lowp = lowp or nil,                -- 8-bit operands: no element type of their own (std.block.gemm declines)
    auto_shape = not p.shape or nil,   -- the shape was not given: a block may widen it (M.wide_shape)
  }, Atom)
  if p.mods == "const" then a.mod0 = jitkc.const("i32", 0)
  elseif type(p.mods) == "table" then
    a.cbsz, a.abid, a.blgp = check_mods(p.mods, blocks)
    jitkc.require(a.blgp == 0 or blocks > 1 or base.name == "gfx908" or base.name == "gfx90a",
                  "std.mfma: blgp (B lane-group pattern) on a single-block shape is described for gfx908 / gfx90a only, "
                  .. "not " .. target.name)
  end
  if p.acc_file and p.acc_file ~= "vgpr" then
    if p.acc_file ~= "agpr" then error("std.mfma.atom: acc_file is \"vgpr\" or \"agpr\", got " .. tostring(p.acc_file)) end
    if lowp or blocks > 1 or (p.mods and p.mods ~= "inline") then
      error("std.mfma.atom: acc_file = \"agpr\" takes the 16- / 32-bit float atoms without modifiers")
    end
    a.acc_file = "agpr"
    if target.agpr == "unified" then
      -- the assembler's name: gfx90a the intrinsic's suffix (32x32x8f16, 32x32x8bf16_1k), gfx94x shape_type
      local mn
      if base.name == "gfx90a" then
        local t = {}
        for i = 1, #e[1] do local ch = e[1]:sub(i, i); t[i] = ch == "." and "_" or ch end
        mn = "v_mfma_f32_" .. table.concat(t)
      else mn = "v_mfma_f32_" .. sh .. "_" .. ab end
      a.asm_text = mn .. " $0, $1, $2, $3"
    end
  end
  return a
end

-- Pass-through of AGPR values in one inline-assembly block of `text` (AGPR outputs tied to the inputs, up to 64 a
-- block).
local function agpr_pass(self, vals, text)
  local out = {}
  for base = 1, #vals, 64 do
    local n = math.min(64, #vals - base + 1)
    local cons, types_, args = {}, {}, {}
    for i = 1, n do cons[#cons + 1] = "=a"; types_[i] = self.acc_type end
    for i = 1, n do cons[#cons + 1] = tostring(i - 1); args[i] = vals[base + i - 1] end
    local r = {jitkc.asm(text, table.concat(cons, ","), types_, table.unpack(args))}
    for i = 1, n do out[base + i - 1] = r[i] end
  end
  return out
end

-- Accumulators written by VALU (zero-initialised, folded) made safe for a direct MFMA: 2 waits.
function Atom:acc_in(vals)
  if not self.asm_text then return vals end
  return agpr_pass(self, vals, "s_nop 1")
end

-- The accumulator values `vals` (a jkl list) made safe to read outside the MFMA chain (24 waits); `vals` as they are
-- without AGPR accumulators.
function Atom:acc_out(vals)
  if not self.asm_text then return vals end
  return agpr_pass(self, vals, "s_nop 7\n\ts_nop 7\n\ts_nop 7")
end

-- This lane's coordinates from its lane id in the wave (0..63): idx = lane % m, grp = lane / m.
function Atom:lanes(lane)
  return {lane = lane, idx = lane % self.m, grp = lane / self.m}
end
-- The same for a jkl lane number (std.mma.publish): jkl integer coordinates through the same c_row / a_coord.
function Atom:lanes_static(lane) return {lane = lane, idx = lane % self.m, grp = lane // self.m} end

-- The lane's block (4x4x4: 0..15; every other shape: 0).
function Atom:block(ln)
  if self.blocks == 1 then return 0 end
  return ln.grp
end

function Atom:zero_acc()
  if self.acc == "i32" then return jitkc.splat(jitkc.const("i32", 0), self.acc_slots) end
  return jitkc.splat(jitkc.const("f32", 0.0), self.acc_slots)
end

-- The block whose A block b reads under cbsz / abid (b itself without them); B's source lane: M.blgp_src.
function Atom:a_src_block(b)
  local w = 1 << (self.cbsz or 0)
  return b - b % w + (self.abid or 0)
end

function Atom:operand(v)
  if v:type() == self.operand_type then return v end
  return v:bitcast(self.operand_type)
end

-- D = A * B + C.
function Atom:mma(a, b, c, opts)
  if self.asm_text then
    local text = (opts and opts.direct) and self.asm_text or ("s_nop 1\n\t" .. self.asm_text)
    return jitkc.asm(text, "=a,v,v,0", {self.acc_type}, a, b, c)
  end
  local z = self.mod0
  if z then return jitkc.intrinsic(self.intrinsic, self.acc_type, a, b, c, z, z, z) end
  return jitkc.intrinsic(self.intrinsic, self.acc_type, a, b, c, self.cbsz or 0, self.abid or 0, self.blgp or 0)
end

-- This lane's operand runs in hardware K order: {{k0, len}, ...} (one contiguous run for these atoms).
function Atom:runs(ln) return {{self:k0(ln), self.k_per_lane}} end

-- This lane's A operand (or B stored N x K) from a K-contiguous row of `bits`-bit elements that starts at byte
-- `rowbase` of the byte pointer `bp` (ptr<i8,...>): one load of the lane's run, as the operand type. The run's
-- byte offset must be 4-aligned (true for every 8-bit atom).
function Atom:load_row(bp, rowbase, ln)
  local bytes = self.k_per_lane * self.bits // 8
  local v = bp:load(rowbase + self:k0(ln) * (self.bits // 8), "vec<i8," .. bytes .. ">", math.min(16, bytes))
  return self:operand(v:bitcast(bytes == 4 and "i32" or ("vec<i32," .. (bytes // 4) .. ">")))
end

-- xf32 atoms: f32 value(s) rounded to nearest-even TF32 (10 mantissa bits), NaN quiet, inf kept; a
-- vector element by element. The rounding add is u32 bit arithmetic, so it wraps (jitkc.ir_flags("wrap")):
-- it overflows only in NaN lanes, which the select discards, but float bit patterns are not signed ints.
local function tf32(x)
  local u = x:bitcast("i32")
  local nonfinite = (u & 0x7F800000):eq(0x7F800000)
  local nan = jitkc.select((u & 0x7FFFFF):ne(0), u | 0x400000, u)
  local rounded = jitkc.ir_flags("wrap", function() return u + (jitkc.ushr(u, 13) & 1) + 0xFFF end)
  local r = jitkc.select(nonfinite, nan, rounded)
  return (r & -8192):bitcast("f32")
end
function Atom:round(v)
  if self.math ~= "xf32" then
    error("std.mfma.round: only xf32 atoms round their operands (atom math " .. self.math .. ")")
  end
  local _, len = types.parts(v:type())
  if not len then return tf32(v) end
  local e = {}
  for i = 0, len - 1 do e[i + 1] = tf32(v:extract(i)) end
  return jitkc.vec(table.unpack(e))
end

-- A lane's contiguous K run v (vec<ab, P * k_per_lane>) -> P operands, piece p holding the run's
-- elements p*kpl .. p*kpl + kpl - 1. Feeding piece p of A and of B to the same atom keeps the dot
-- product (both operands see the same K permutation): one 16-byte LDS read feeds two x8 atoms.
-- Pieces are built first and converted after (the order of a hand-written split).
function Atom:split(v)
  local _, len = types.parts(v:type())
  local kpl = self.k_per_lane
  if len == kpl then return {self:operand(v)} end
  assert(len and len % kpl == 0, "std.mfma.split: run length must be a multiple of k_per_lane")
  local pieces = {}
  for p = 0, len // kpl - 1 do
    local e = {}
    for j = 0, kpl - 1 do e[j + 1] = v:extract(p * kpl + j) end
    pieces[p + 1] = jitkc.vec(table.unpack(e))
  end
  if pieces[1]:type() ~= self.operand_type then
    for p = 1, #pieces do pieces[p] = pieces[p]:bitcast(self.operand_type) end
  end
  return pieces
end

-- Loads this lane's A/B fragment (frag_type, k_per_lane elements) at element offset `off` of `ptr`
-- (global or LDS); `align` in bytes (default: the fragment's size, at most 16).
function Atom:load(ptr, off, align)
  return ptr:load(off, self.frag_type, align or math.min(16, types.bytes(self.frag_type)))
end

-- First K element of this lane's A/B run (device: grp * kpl; 0 for 4x4x4).
function Atom:k0(ln)
  if self.blocks > 1 then return 0 end
  return ln.grp * self.k_per_lane
end

-- Element offset of this lane's run in a row-major tile with leading dimension ld (A as M x K, or B
-- stored N x K): row idx, K offset k0 (4x4x4: within the lane's block).
function Atom:lane_offset(ln, ld)
  if self.blocks > 1 then return ln.idx * ld end
  return ln.idx * ld + ln.grp * self.k_per_lane
end

-- Accumulator slot i (jkl 0 .. acc_slots-1): first row of its group of 4 rows (slot i = row0 + i % 4).
function Atom:c_group_row0(ln, g)
  if self.blocks > 1 then return 0 end
  return (4 * self.groups) * g + 4 * ln.grp
end
function Atom:c_row(ln, i, base)
  local r
  if self.blocks > 1 then r = i else r = (4 * self.groups) * (i // 4) + i % 4 + 4 * ln.grp end
  if base then return base + r end
  return r
end
function Atom:c_col(ln, base)
  if base then return base + ln.idx end
  return ln.idx
end

-- Lane-map contract (std.mma): A element e of this lane -> (row, k); B -> (k, col); C slot -> (row, col).
function Atom:a_coord(ln, e) return ln.idx, self:k0(ln) + e end
function Atom:b_coord(ln, e) return self:k0(ln) + e, ln.idx end
function Atom:c_coord(ln, i) return self:c_row(ln, i), ln.idx end

-- ---- 2:4-sparse atoms (smfmac) ---------------------------------------------------------------

local Sparse = {}
Sparse.__index = Sparse

-- mfma.sparse_atom{ab = "f16" | "bf16", shape = "16x16x32", mods}
function M.sparse_atom(p)
  local ab, sh = p.ab, p.shape or "16x16x32"
  local base = jitkc.import("std.target").facts()
  jitkc.require(base.mma == "mfma", "std.mfma: no MFMA on " .. target.name)
  if sh ~= "16x16x32" then
    error("std.mfma.sparse_atom: only the 16x16x32 shape is described, got '" .. tostring(sh) .. "'")
  end
  if ab ~= "f16" and ab ~= "bf16" then
    error("std.mfma.sparse_atom: ab must be \"f16\" or \"bf16\", got " .. tostring(ab))
  end
  jitkc.require(SPARSE[base.name] == true,
                "std.mfma: the 2:4-sparse " .. sh .. " atom exists on gfx942, gfx950 only, not " .. target.name)
  local s = setmetatable({
    family = "mfma", kind = "smfmac", wave = 64,
    ab = ab, math = ab, acc = "f32", shape = sh,
    m = 16, n = 16, k = 32, groups = 4, blocks = 1,
    k_per_lane = 8, a_per_lane = 4,
    frag_type = types.vec(ab, 8),                                   -- B, dense
    operand_type = ab == "bf16" and "vec<i16,8>" or "vec<f16,8>",
    a_type = types.vec(ab, 4),                                      -- A, compressed
    a_operand_type = ab == "bf16" and "vec<i16,4>" or "vec<f16,4>",
    acc_type = "vec<f32,4>", acc_slots = 4,
    intrinsic = "llvm.amdgcn.smfmac.f32.16x16x32." .. ab,
    k_lane_invariant = false, ab_replicated = false, c_layout = "mfma",
    issue_cycles = 16,
  }, Sparse)
  if p.mods == "const" then s.mod0 = jitkc.const("i32", 0) end
  return s
end

-- ---- gfx950 scaled f8f6f4 atoms (v_mfma_scale_f32_{16x16x128,32x32x64}_f8f6f4) -----------------

-- Formats: {format code (cbsz for A, blgp for B), bits}. OCP: fp8 E4M3 (fn), bf8 E5M2, fp6 E2M3, bf6 E3M2,
-- fp4 E2M1; the scales are E8M0 (2^(s - 127), 0xFF NaN).
local F8F6F4 = {fp8 = {0, 8}, bf8 = {1, 8}, fp6 = {2, 6}, bf6 = {3, 6}, fp4 = {4, 4}}
M.F8F6F4 = F8F6F4

local Scaled = {}
Scaled.__index = Scaled

-- mfma.scaled_atom{a, b = a, shape = "32x32x64" | "16x16x128"}: D = (A * scale_a) (B * scale_b) + D, f32.
function M.scaled_atom(p)
  local fa, fb = p.a, p.b or p.a
  local base = jitkc.import("std.target").facts()
  jitkc.require(base.mma == "mfma", "std.mfma: no MFMA on " .. target.name)
  if not F8F6F4[fa] or not F8F6F4[fb] then
    error("std.mfma.scaled_atom: a and b are fp8, bf8, fp6, bf6 or fp4; got " .. tostring(fa) .. ", " .. tostring(fb))
  end
  local sh = p.shape or "32x32x64"
  if sh ~= "32x32x64" and sh ~= "16x16x128" then
    error("std.mfma.scaled_atom: shape is \"32x32x64\" or \"16x16x128\", got " .. tostring(sh))
  end
  jitkc.require(base.name == "gfx950", "std.mfma: the scaled f8f6f4 atoms exist on gfx950 only, not " .. target.name)
  local m, n, k = shape_dims(sh)
  local ba, bb = F8F6F4[fa][2], F8F6F4[fb][2]
  local wa, wb = ba, bb                 -- 32 values a lane: bits words
  return setmetatable({
    family = "mfma", kind = "mfma_scale", wave = 64, shape = sh,
    a_fmt = fa, b_fmt = fb, a_bits = ba, b_bits = bb,
    m = m, n = n, k = k, groups = 64 // m, blocks = 1,
    k_per_lane = 32, scale_block = 32,
    a_type = "vec<i32," .. wa .. ">", b_type = "vec<i32," .. wb .. ">",
    acc = "f32", acc_slots = m * n // 64, acc_type = "vec<f32," .. (m * n // 64) .. ">",
    intrinsic = "llvm.amdgcn.mfma.scale.f32." .. sh .. ".f8f6f4.v" .. wa .. "i32.v" .. wb .. "i32",
    k_lane_invariant = false, ab_replicated = false, c_layout = "mfma",
    issue_cycles = issue_cycles(m, k, "f8f6f4", ba == 8 or bb == 8),
  }, Scaled)
end

function M.has_scaled() return jitkc.import("std.target").facts().name == "gfx950" end

function Scaled:lanes(lane) return {lane = lane, idx = lane % self.m, grp = lane / self.m} end
function Scaled:lanes_static(lane) return {lane = lane, idx = lane % self.m, grp = lane // self.m} end
function Scaled:zero_acc() return jitkc.splat(jitkc.const("f32", 0.0), self.acc_slots) end

-- Value e (0..31) of this lane's operand of `bits`-bit format -> K. 8-bit: runs of 16 K taken by the lane groups
-- in turn (group g: K 16 g .. + 15 and 16 (g + G) .. + 15); 6- and 4-bit: one run of 32 (group g: K 32 g ..).
-- SOURCED(CDNA4 ISA operand tables, via rocKE core/arch/mfma_scale.py and target.py _mfma_scaled_*).
local function scaled_k(self, ln, e, bits)
  if bits == 8 then return 16 * (ln.grp + self.groups * (e // 16)) + e % 16 end
  return 32 * ln.grp + e
end
function Scaled:a_coord(ln, e) return ln.idx, scaled_k(self, ln, e, self.a_bits) end
function Scaled:b_coord(ln, e) return scaled_k(self, ln, e, self.b_bits), ln.idx end
-- The E8M0 scale this lane supplies: A row idx (B column idx), K block grp (K 32 grp .. 32 grp + 31).
function Scaled:scale_coord(ln) return ln.idx, ln.grp end
function Scaled:c_row(ln, i, base)
  local r = (4 * self.groups) * (i // 4) + i % 4 + 4 * ln.grp
  if base then return base + r end
  return r
end
function Scaled:c_col(ln, base)
  if base then return base + ln.idx end
  return ln.idx
end
function Scaled:c_coord(ln, i) return self:c_row(ln, i), ln.idx end

-- This lane's runs in hardware order for a `bits`-bit operand: {{k0, len}, ...}.
function Scaled:runs(ln, bits)
  if bits == 8 then return {{16 * ln.grp, 16}, {16 * (ln.grp + self.groups), 16}} end
  return {{32 * ln.grp, 32}}
end

-- This lane's A operand ("a") or B operand ("b", B stored N x K) from a K-contiguous packed row (values packed
-- from the low bit, 32 x bits per run) that starts at byte `rowbase` of the byte pointer `bp`.
function Scaled:load_row(bp, rowbase, ln, which)
  local bits = which == "b" and self.b_bits or self.a_bits
  local words = {}
  for _, r in ipairs(self:runs(ln, bits)) do
    local nw = r[2] * bits // 32
    local v = bp:load(rowbase + r[1] * bits // 8, "vec<i8," .. 4 * nw .. ">", bits == 6 and 8 or 16)
    v = v:bitcast("vec<i32," .. nw .. ">")
    for i = 0, nw - 1 do words[#words + 1] = v:extract(i) end
  end
  return jitkc.vec(table.unpack(words))
end

-- D = (A scale_a)(B scale_b) + C. sa / sb: this lane's E8M0 scales (i32; byte opsel_a / opsel_b of it, default 0).
function Scaled:mma(a, b, c, sa, sb, opsel)
  local oa, ob = 0, 0
  if opsel then oa, ob = opsel[1] or 0, opsel[2] or 0 end
  return jitkc.intrinsic(self.intrinsic, self.acc_type, a, b, c, F8F6F4[self.a_fmt][1], F8F6F4[self.b_fmt][1],
                         oa, sa, ob, sb)
end

-- Whether this target has the 2:4-sparse atom (gfx942, gfx950); never declines.
function M.has_sparse()
  local base = jitkc.import("std.target").facts()
  return base.mma == "mfma" and SPARSE[base.name] == true
end

-- The index operand for positions {p0, p1, p2, p3} (jkl integers): 2 bits each, p0 lowest.
function Sparse:index(pos)
  assert(#pos == 4, "std.mfma.index: pass 4 positions {p0, p1, p2, p3}")
  local p = {pos[1], pos[2], pos[3], pos[4]}
  for i = 1, 4 do
    assert(type(p[i]) == "number" and p[i] >= 0 and p[i] <= 3, "std.mfma.index: positions are 0..3")
  end
  assert(p[1] < p[2] and p[3] < p[4], "std.mfma.index: positions ascend within a group (p0 < p1, p2 < p3)")
  return p[1] | (p[2] << 2) | (p[3] << 4) | (p[4] << 6)
end

function Sparse:lanes(lane) return {lane = lane, idx = lane % 16, grp = lane / 16} end
function Sparse:lanes_static(lane) return {lane = lane, idx = lane % 16, grp = lane // 16} end
function Sparse:zero_acc() return jitkc.splat(jitkc.const("f32", 0.0), 4) end
function Sparse:operand(v)
  if v:type() == self.operand_type then return v end
  return v:bitcast(self.operand_type)
end
function Sparse:a_operand(v)
  if v:type() == self.a_operand_type then return v end
  return v:bitcast(self.a_operand_type)
end

-- D = A B + C; a: the lane's 4 compressed values, b: its 8 dense K elements, idx: Sparse:index or an i32.
function Sparse:mma(a, b, c, idx)
  local z = self.mod0 or 0
  return jitkc.intrinsic(self.intrinsic, self.acc_type, self:a_operand(a), self:operand(b), c, idx, z, z)
end

function Sparse:k0(ln) return ln.grp * 8 end
-- Compressed A value e (0..3) of this lane with positions pos (4 jkl integers) -> row, k.
function Sparse:a_coord(ln, e, pos)
  local p = {pos[1], pos[2], pos[3], pos[4]}
  return ln.idx, ln.grp * 8 + (e // 2) * 4 + p[e + 1]
end
function Sparse:b_coord(ln, e) return ln.grp * 8 + e, ln.idx end
function Sparse:c_row(ln, i, base)
  local r = (i // 4) * 16 + i % 4 + 4 * ln.grp
  if base then return base + r end
  return r
end
function Sparse:c_col(ln, base)
  if base then return base + ln.idx end
  return ln.idx
end
function Sparse:c_coord(ln, i) return self:c_row(ln, i), ln.idx end

return M
