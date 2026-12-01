-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.mfma: wave64 MFMA atoms (CDNA2/3/4: gfx90a, gfx942, gfx950) with the std.mma atom contract.
--
--   local mfma = jitkc.import("std.mfma")
--   local A = mfma.atom{ab = "f16"}                     -- 32x32x8 f16 -> f32 (default shape)
--   local A = mfma.atom{ab = "bf16", shape = "32x32x16"}  -- gfx950's K-packed atom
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
-- Shapes (f32 accumulate): "32x32x8" f16/bf16 (all CDNA), "16x16x16" f16/bf16 (all CDNA),
-- "32x32x16" / "16x16x32" f16/bf16 (gfx950 only), "32x32x2" / "16x16x4" f32 (all CDNA, kpl = 1).
-- bf16 on the x8 / x16 shapes uses the ".1k" intrinsics, whose operands are raw bits (vec<i16,4>);
-- gfx950's x16 / x32 bf16 take vec<bf16,8> as is (kb/gpu/gfx950.md, VERIFIED(compiler)).
-- Modifiers (cbsz, abid, blgp): always 0 here. opts.mods = "const" creates one i32 0 at atom()
-- and passes it three times (gemm_mfma's form); "inline" (default) passes Lua 0s (a fresh constant per
-- call, the FlyDSL ports' form). Same instruction; the BIR text (and so the byte-identity of a
-- migration) depends on it.
-- Contract fields (std.mma): family = "mfma", wave = 64, m, n, k, k_per_lane, frag_type, operand_type,
-- acc_type, acc_slots, intrinsic, k_lane_invariant = false, ab_replicated = false, c_layout = "mfma".
-- Targets: gfx942, gfx950 VERIFIED(hw) (32x32x8 / 32x32x16 in an LDS-tiled GEMM; std self-test mma.jitkc);
-- gfx90a COMPILED. Others: jitkc.require (clean decline).
-- Do not use when: the target is wave32 (gfx1250's WMMA is a different atom: std.mma).

local M = {}
M.VERSION = 1

local types = jitkc.import("std.types")

-- {intrinsic suffix, operand type (nil = frag type), gfx950 only}
local SHAPES = {
  ["32x32x8"]  = {f16 = {"32x32x8f16"}, bf16 = {"32x32x8bf16.1k", "vec<i16,4>"}},
  ["16x16x16"] = {f16 = {"16x16x16f16"}, bf16 = {"16x16x16bf16.1k", "vec<i16,4>"}},
  ["32x32x16"] = {f16 = {"32x32x16.f16", nil, true}, bf16 = {"32x32x16.bf16", nil, true}},
  ["16x16x32"] = {f16 = {"16x16x32.f16", nil, true}, bf16 = {"16x16x32.bf16", nil, true}},
  ["32x32x2"]  = {f32 = {"32x32x2f32", "f32"}},
  ["16x16x4"]  = {f32 = {"16x16x4f32", "f32"}},
}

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

-- mfma.atom{ab, acc = "f32", shape = "32x32x8", mods = "inline" | "const"} (or mfma.atom(ab, acc, shape)).
function M.atom(p, acc, shape)
  if type(p) == "string" then p = {ab = p, acc = acc, shape = shape} end
  local ab, sh = p.ab, p.shape or "32x32x8"
  local base = jitkc.import("std.target").facts()
  jitkc.require(base.mma == "mfma", "std.mfma: no MFMA on " .. target.name)
  if (p.acc or "f32") ~= "f32" then error("std.mfma.atom: only f32 accumulation is described (acc = \"f32\")") end
  local row = SHAPES[sh]
  if not row then error("std.mfma.atom: unknown shape '" .. tostring(sh) .. "'") end
  local e = row[ab]
  if not e then error("std.mfma.atom: no " .. tostring(ab) .. " atom of shape " .. sh) end
  jitkc.require(not e[3] or base.name == "gfx950", "std.mfma: the " .. sh .. " " .. ab .. " atom is gfx950-only")
  local m, n, k = shape_dims(sh)
  local groups = 64 // m
  local kpl = k // groups
  local frag = types.vec(ab, kpl)
  local a = setmetatable({
    family = "mfma", kind = "mfma", wave = 64,
    ab = ab, acc = "f32", shape = sh,
    m = m, n = n, k = k,
    groups = groups,                   -- lane groups along K (lane / m)
    k_per_lane = kpl,
    frag_type = frag,                  -- an A/B fragment as loaded
    operand_type = e[2] or frag,       -- what the intrinsic takes
    acc_type = "vec<f32," .. (m * n // 64) .. ">",
    acc_slots = m * n // 64,
    intrinsic = "llvm.amdgcn.mfma.f32." .. e[1],
    k_lane_invariant = false, ab_replicated = false, c_layout = "mfma",
  }, Atom)
  if p.mods == "const" then a.mod0 = jitkc.const("i32", 0) end
  return a
end

-- This lane's coordinates from its lane id in the wave (0..63): idx = lane % m, grp = lane / m.
function Atom:lanes(lane)
  return {lane = lane, idx = lane % self.m, grp = lane / self.m}
end
-- The same for a Lua lane number (std.mma.publish): Lua integer coordinates through the same c_row / a_coord.
function Atom:lanes_static(lane) return {lane = lane, idx = lane % self.m, grp = lane // self.m} end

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

-- First K element of this lane's A/B run (device: grp * kpl).
function Atom:k0(ln) return ln.grp * self.k_per_lane end

-- Element offset of this lane's run in a row-major tile with leading dimension ld (A as M x K, or B
-- stored N x K): row idx, K offset k0.
function Atom:lane_offset(ln, ld) return ln.idx * ld + ln.grp * self.k_per_lane end

-- Accumulator slot i (Lua 0 .. acc_slots-1): first row of its group of 4 rows (slot i = row0 + i % 4).
function Atom:c_group_row0(ln, g) return (4 * self.groups) * g + 4 * ln.grp end
function Atom:c_row(ln, i, base)
  local r = (4 * self.groups) * (i // 4) + i % 4 + 4 * ln.grp
  if base then return base + r end
  return r
end
function Atom:c_col(ln, base)
  if base then return base + ln.idx end
  return ln.idx
end

-- Lane-map contract (std.mma): A element e of this lane -> (row, k); B -> (k, col); C slot -> (row, col).
function Atom:a_coord(ln, e) return ln.idx, ln.grp * self.k_per_lane + e end
function Atom:b_coord(ln, e) return ln.grp * self.k_per_lane + e, ln.idx end
function Atom:c_coord(ln, i) return self:c_row(ln, i), ln.idx end

return M
