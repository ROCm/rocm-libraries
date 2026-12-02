-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.wmma: wave32 WMMA atoms (16x16x16) for RDNA3/3.5 (gfx11) and RDNA4 (gfx12).
--
--   local wmma = jitkc.import("std.wmma")
--   local W = wmma.atom("f16")                 -- A/B dtype "f16" | "bf16"; accumulator "f32" (default)
--   local ln = wmma.lanes(jitkc.thread_id(0))    -- this lane's fragment coordinates
--   local a = W:load(lds_ptr, tile_base + W:lane_offset(ln, ld) + k0)   -- A (or B stored N x K)
--   acc = W:mma(a, b, acc)                     -- picks the intrinsic for dtype, target and LLVM
--
-- Kernels never spell an intrinsic name or a lane-map formula; they are here, per target.
--
-- Lane maps (wave32; `idx` = lane % 16, `half` = lane / 16), for C = A * B with A 16x16 (M x K),
-- B 16x16 (K x N), C 16x16 (M x N):
--
--   | operand        | gfx11 (RDNA3/3.5)                         | gfx12 (RDNA4)                         |
--   |----------------|-------------------------------------------|---------------------------------------|
--   | A, lane l      | row idx, elements e = k 0..15; the two    | row idx, elements e = k 8*half + 0..7 |
--   |                | halves hold the SAME data (replicated)    | (K split across the halves)           |
--   | B, lane l      | column idx, e = k 0..15 (replicated)      | column idx, e = k 8*half + 0..7       |
--   | C/D f32 slot r | row 2r + half, column idx                 | row r + 8*half, column idx            |
--
-- gfx11: VERIFIED on gfx1151 (kb/gpu/gfx1151.md, probe:wmma_layout). gfx12: VERIFIED(hw-test) on
-- gfx1201 (RX 9070 XT, nightly LLVM 24): jitkc_test_gemm_wmma, gemm_wmma_lds f16/bf16 and the fused
-- epilogue, all PASS.
-- With B stored N x K row-major (C = A * B^T), A and B fragments load the same way: one
-- contiguous run of `k_per_lane` elements per lane, at W:lane_offset(ln, ld).
--
-- Intrinsics: one table, keyed by target family and "<ab>-><acc>", each entry with the oldest
-- LLVM major it is valid for (jitkc.llvm_version()); the newest entry at or below the running
-- LLVM wins. No f16/bf16 WMMA spelling has changed through LLVM 24, so every entry starts at 0;
-- a renamed or retyped intrinsic is one more row, not a kernel edit.
-- gfx1250 (16x16x32 WMMA with operand modifiers) and the integer (iu8/iu4) forms are not here yet.
-- Targets: gfx11 (RDNA3/3.5) VERIFIED(hw) gfx1151; gfx12 VERIFIED(hw) gfx1201; every other
-- target declines (jitkc.require).
-- Do not use when: the kernel should run on MFMA / dot targets too: use std.mma (same contract).

local M = {}
M.VERSION = 2

local INTRINSICS = {
  gfx11 = {
    ["f16->f32"]  = {{llvm = 0, name = "llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16",  operand = "vec<f16,16>"}},
    ["bf16->f32"] = {{llvm = 0, name = "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16", operand = "vec<i16,16>"}},
    -- f16 accumulate: C/D vec<f16,16>, results in the even slots (opsel = false).
    ["f16->f16"]  = {{llvm = 0, name = "llvm.amdgcn.wmma.f16.16x16x16.f16.v16f16.v16f16", operand = "vec<f16,16>",
                      acc = "vec<f16,16>", opsel = true}},
  },
  gfx12 = {
    ["f16->f32"]  = {{llvm = 0, name = "llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16",  operand = "vec<f16,8>"}},
    ["bf16->f32"] = {{llvm = 0, name = "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16", operand = "vec<i16,8>"}},
  },
}

-- "gfx11" | "gfx12" | nil for the target being compiled, from the target table's wmma_layout fact
-- (gfx1250's 16x16x32 WMMA is a different atom and "" means no WMMA: both nil here).
function M.family()
  local l = target.wmma_layout
  if l == "gfx11" or l == "gfx12" then return l end
  return nil
end

local function pick(entries)
  local major = jitkc.llvm_version()
  local best
  for _, e in ipairs(entries) do
    if e.llvm <= major and (not best or e.llvm >= best.llvm) then best = e end
  end
  return best
end

local Atom = {}
Atom.__index = Atom

-- wmma.atom(ab [, acc]): the 16x16x16 atom for A/B dtype `ab` ("f16" | "bf16") and accumulator
-- `acc` ("f32" default; "f16" on gfx11). Rejects the compile (jitkc.require) when the target has
-- no such WMMA.
function M.atom(ab, acc)
  acc = acc or "f32"
  local fam = M.family()
  jitkc.require(target.has_wmma and target.wave_size == 32 and fam ~= nil,
              "std.wmma: no wave32 16x16x16 WMMA atom described for " .. target.name)
  local key = ab .. "->" .. acc
  local entries = INTRINSICS[fam][key]
  jitkc.require(entries ~= nil, "std.wmma: no " .. key .. " WMMA on " .. target.name)
  local e = pick(entries)
  jitkc.require(e ~= nil, "std.wmma: no " .. key .. " WMMA spelling for this LLVM")
  local kpl = fam == "gfx11" and 16 or 8
  return setmetatable({
    family = fam,                                   -- "gfx11" | "gfx12" (std.wmma's own name)
    -- std.mma atom contract (shared with std.mfma; std.lds / std.epilogue read these, never family):
    kind = "wmma_" .. fam, wave = 32,
    k_lane_invariant = fam == "gfx11",              -- every lane's A/B run starts at K = 0 (W:k0 is jkl 0)
    ab_replicated = fam == "gfx11",                 -- lanes 16-31 hold the same A/B data as lanes 0-15
    c_layout = fam == "gfx11" and "row_pairs" or "row_blocks",   -- slot r: row 2r + half | row r + 8 half
    ab = ab, acc = acc,
    m = 16, n = 16, k = 16,
    k_per_lane = kpl,                               -- A/B elements per lane
    frag_type = "vec<" .. ab .. "," .. kpl .. ">",  -- an A/B fragment as stored (load type)
    operand_type = e.operand,                       -- what the intrinsic takes
    acc_type = e.acc or "vec<f32,8>",
    acc_slots = 8,
    intrinsic = e.name,
    opsel = e.opsel,
  }, Atom)
end

-- wmma.lanes(tid): this lane's fragment coordinates, from the workitem id (wave32).
--   .idx  = lane % 16 (A row, B column, C column)   .half = lane / 16 (0 or 1)
--   .lo   = half == 0 (i1)                           .lane = lane % 32
--   .sel  = per-lane v_perm selectors for trading 16-bit halves with lane ^ 16 (std.shuffle)
-- Call it at kernel top level: the values are reused by every helper that takes `ln`, and a
-- device value made inside a jitkc.if_/for_ body cannot be used after it.
function M.lanes(tid)
  local lane = tid & 31
  local half = (tid >> 4) & 1
  local ln = {lane = lane, idx = tid & 15, half = half, lo = half:eq(0)}
  local P = jitkc.import("std.shuffle").PERM
  ln.sel = {lo = jitkc.select(ln.lo, P.LO_HALVES, P.LO_HALVES_SW), hi = jitkc.select(ln.lo, P.HI_HALVES, P.HI_HALVES_SW)}
  return ln
end

-- Lane-map contract (std.mma): A element e of this lane -> (row, k); B -> (k, col); C slot -> (row, col).
function Atom:a_coord(ln, e) return ln.idx, self:k0(ln) + e end
function Atom:b_coord(ln, e) return self:k0(ln) + e, ln.idx end
function Atom:c_coord(ln, r) return self:c_row(ln, r), ln.idx end
function Atom:lanes(tid) return M.lanes(tid) end
-- jkl-integer lane coordinates (std.mma.publish): the fields the coordinate methods read.
function Atom:lanes_static(lane) return {lane = lane & 31, idx = lane & 15, half = (lane >> 4) & 1} end
function Atom:zero_acc() return self:zero() end

-- Accumulator zero.
function Atom:zero()
  if self.acc == "f32" then return jitkc.splat(jitkc.const("f32", 0.0), 8) end
  return jitkc.splat(jitkc.const("f16", 0.0), 16)
end

-- An A/B fragment in the intrinsic's operand type (bf16 travels as i16). Idempotent.
function Atom:operand(v)
  if v:type() == self.operand_type then return v end
  return v:bitcast(self.operand_type)
end

-- D = A * B + C.
function Atom:mma(a, b, c)
  if self.opsel then
    return jitkc.intrinsic(self.intrinsic, self.acc_type, self:operand(a), self:operand(b), c, false)
  end
  return jitkc.intrinsic(self.intrinsic, self.acc_type, self:operand(a), self:operand(b), c)
end

-- First K element this lane holds of an A/B fragment (jkl 0 on gfx11, device 8*half on gfx12).
function Atom:k0(ln)
  if self.family == "gfx11" then return 0 end
  return ln.half * 8
end

-- Element offset of this lane's fragment run inside a row-major tile of 16 rows with leading
-- dimension `ld` (A as M x K, or B as N x K): row idx, first K element k0.
function Atom:lane_offset(ln, ld)
  if self.family == "gfx11" then return ln.idx * ld end
  return ln.idx * ld + ln.half * 8
end

-- Loads an A/B fragment (frag_type) at element offset `off` of `ptr` (global or LDS). `align`
-- in bytes, default 16.
function Atom:load(ptr, off, align)
  return ptr:load(off, self.frag_type, align or 16)
end

-- C/D slot r (jkl 0..7) of this lane: its row and column in the 16x16 tile, plus `base`
-- (a tile origin, default 0).
function Atom:c_row(ln, r, base)
  if self.family == "gfx11" then
    if base then return base + 2 * r + ln.half end
    return 2 * r + ln.half
  end
  if base then return base + ln.half * 8 + r end
  return ln.half * 8 + r
end
function Atom:c_col(ln, base)
  if base then return base + ln.idx end
  return ln.idx
end

-- The gfx11 "row-pair" layout of C (slot r = row 2r + half) seen from the other side: slot r of
-- this lane and of its lane ^ 16 peer together hold rows 2r and 2r + 1. Helpers that move C into
-- an operand or into contiguous rows live in std.shuffle (exchange) and below.

-- acc_to_b(vals, how): the f32 C fragment of S^T = K Q^T (slot i = key 2i + half of query row
-- idx) as the B operand of the next WMMA (all 16 keys of row idx, in both halves), gfx11 only.
-- `vals` are the 8 f32 slots (jkl list, 1-based). Two exchanges, same result up to rounding:
--   how = "perm":  pack pairs to 16-bit words, one permlanex16 + two v_perm per word.
--                  bf16 is rounded to nearest even by integer arithmetic (no NaN handling: P is
--                  finite). Fewest instructions.
--   how = "select" (FlyDSL): exchange every f32 with the peer and interleave with selects, then
--                  convert the vector. Exact conversion, more permlanes.
function Atom:acc_to_b(vals, how, ln)
  jitkc.require(self.family == "gfx11", "std.wmma: acc_to_b is the gfx11 replicated-operand layout")
  local shuffle = jitkc.import("std.shuffle")
  if how == "select" then
    local full = {}
    for j = 0, 7 do
      local own = vals[j + 1]
      local other = shuffle.xor16(own, {bound_ctrl = false})
      full[2 * j + 1] = jitkc.select(ln.lo, own, other)
      full[2 * j + 2] = jitkc.select(ln.lo, other, own)
    end
    return self:operand(jitkc.vec(table.unpack(full)):cast(self.frag_type))
  end
  assert(how == "perm", "std.wmma: acc_to_b how must be \"perm\" or \"select\"")
  local sel = shuffle.half_selectors(ln)
  local out = {}
  for m = 0, 3 do
    local w = shuffle.pack2(vals[2 * m + 1], vals[2 * m + 2], self.ab, "fast")  -- keys {4m + half, 4m + 2 + half}
    local x = shuffle.xor16(w)
    out[#out + 1] = shuffle.perm(x, w, sel.lo)                            -- keys {4m, 4m + 1}
    out[#out + 1] = shuffle.perm(x, w, sel.hi)                            -- keys {4m + 2, 4m + 3}
  end
  return self:operand(jitkc.vec(table.unpack(out)))
end

return M
