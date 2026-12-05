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
--   "4x4x4"                 f16 all; bf16 (".1k") gfx90a, gfx942, gfx950; 16 blocks
-- Default shape (M.default_shape): "32x32x8"; bf16 on gfx908 (no .1k forms) "32x32x4"; xf32 "32x32x4"; f32
-- "32x32x2". M.has(ab [, shape]): whether this target has the atom (never declines).
-- xf32: A.ab = "f32" (the element type in memory and registers), A.math = "xf32". The instruction itself
-- drops the low 13 mantissa bits; A:round(v) rounds f32 values to nearest-even TF32 first (NaN stays a
-- quiet NaN, inf stays inf), once where a fragment is loaded, not at every MFMA that reuses it.
-- Modifiers (cbsz, abid, blgp): always 0 here. opts.mods = "const" creates one i32 0 at atom()
-- and passes it three times (gemm_mfma's form); "inline" (default) passes jkl 0s (a fresh constant per
-- call, the FlyDSL ports' form). Same instruction; the BIR text (and so the byte-identity of a
-- migration) depends on it.
-- Contract fields (std.mma): family = "mfma", wave = 64, m, n, k, k_per_lane, frag_type, operand_type,
-- acc_type, acc_slots, intrinsic, k_lane_invariant, ab_replicated = false, c_layout = "mfma"; also
-- math (ab, or "xf32") and blocks (1, or 16 for 4x4x4: std.block.gemm and std.frag decline it).
-- Targets: gfx942, gfx950 VERIFIED(hw) (32x32x8 / 32x32x16 in an LDS-tiled GEMM; std self-test mma.jitkc);
-- gfx908, gfx90a COMPILED (every form: std self-test mma.jitkc, tests/test_mfma.cpp). Others:
-- jitkc.require (clean decline), as is a shape or element type the target lacks.
-- Do not use when: the target is wave32 (gfx1250's WMMA is a different atom: std.mma).

local M = {}
M.VERSION = 2

local types = jitkc.import("std.types")

-- Target sets: a shape's form exists on these base processors (nil = every MFMA target).
local NO_908 = {gfx90a = true, gfx942 = true, gfx950 = true}
local CDNA1_BF16 = {gfx908 = true, gfx90a = true}
local G942 = {gfx942 = true}
local G950 = {gfx950 = true}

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
  ["4x4x4"]    = {f16 = {"4x4x4f16"}, bf16 = {"4x4x4bf16.1k", "vec<i16,4>", NO_908}},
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

-- The default shape for an element type on this target.
function M.default_shape(ab, name)
  if ab == "xf32" then return "32x32x4" end
  if ab == "bf16" and name == "gfx908" then return "32x32x4" end
  if ab == "f32" then return "32x32x2" end
  return "32x32x8"
end

-- Whether this target has the (ab, shape) atom (shape default: M.default_shape); never declines.
function M.has(ab, shape)
  local base = jitkc.import("std.target").facts()
  if base.mma ~= "mfma" then return false end
  local row = SHAPES[shape or M.default_shape(ab, base.name)]
  local e = row and row[ab]
  if not e then return false end
  return e[3] == nil or e[3][base.name] == true
end

-- mfma.atom{ab, acc = "f32", shape, mods = "inline" | "const"} (or mfma.atom(ab, acc, shape)).
function M.atom(p, acc, shape)
  if type(p) == "string" then p = {ab = p, acc = acc, shape = shape} end
  local ab = p.ab
  local base = jitkc.import("std.target").facts()
  jitkc.require(base.mma == "mfma", "std.mfma: no MFMA on " .. target.name)
  local sh = p.shape or M.default_shape(ab, base.name)
  if (p.acc or "f32") ~= "f32" then error("std.mfma.atom: only f32 accumulation is described (acc = \"f32\")") end
  local row = SHAPES[sh]
  if not row then error("std.mfma.atom: unknown shape '" .. tostring(sh) .. "'") end
  local e = row[ab]
  if not e then error("std.mfma.atom: no " .. tostring(ab) .. " atom of shape " .. sh) end
  if e[3] then
    jitkc.require(e[3][base.name] == true,
                  "std.mfma: the " .. sh .. " " .. ab .. " atom exists on " .. names(e[3]) .. " only, not "
                  .. target.name)
  end
  local elem = e[4] or ab
  local m, n, k = shape_dims(sh)
  local blocks = m == 4 and 16 or 1
  local groups = 64 // (m * blocks)
  local kpl = k // groups
  local frag = types.vec(elem, kpl)
  local a = setmetatable({
    family = "mfma", kind = "mfma", wave = 64,
    ab = elem, math = ab, acc = "f32", shape = sh,
    m = m, n = n, k = k,
    groups = groups,                   -- lane groups along K (lane / m); 1 for 4x4x4
    blocks = blocks,                   -- independent products (16 for 4x4x4: lane / 4)
    k_per_lane = kpl,
    frag_type = frag,                  -- an A/B fragment as loaded
    operand_type = e[2] or frag,       -- what the intrinsic takes
    acc_type = "vec<f32," .. (m * n * blocks // 64) .. ">",
    acc_slots = m * n * blocks // 64,
    intrinsic = "llvm.amdgcn.mfma.f32." .. e[1],
    k_lane_invariant = groups == 1, ab_replicated = false, c_layout = "mfma",
  }, Atom)
  if p.mods == "const" then a.mod0 = jitkc.const("i32", 0) end
  return a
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

function Atom:zero_acc() return jitkc.splat(jitkc.const("f32", 0.0), self.acc_slots) end

function Atom:operand(v)
  if v:type() == self.operand_type then return v end
  return v:bitcast(self.operand_type)
end

-- D = A * B + C.
function Atom:mma(a, b, c)
  local z = self.mod0
  if z then return jitkc.intrinsic(self.intrinsic, self.acc_type, a, b, c, z, z, z) end
  return jitkc.intrinsic(self.intrinsic, self.acc_type, a, b, c, 0, 0, 0)
end

-- xf32 atoms: f32 value(s) rounded to nearest-even TF32 (10 mantissa bits), NaN quiet, inf kept; a
-- vector element by element.
local function tf32(x)
  local u = x:bitcast("i32")
  local nonfinite = (u & 0x7F800000):eq(0x7F800000)
  local nan = jitkc.select((u & 0x7FFFFF):ne(0), u | 0x400000, u)
  local r = jitkc.select(nonfinite, nan, u + (jitkc.ushr(u, 13) & 1) + 0xFFF)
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

return M
