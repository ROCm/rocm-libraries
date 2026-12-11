-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.wmma: wave32 WMMA atoms for RDNA3/3.5 (gfx11), RDNA4 (gfx12) and gfx1250.
--
--   local wmma = jitkc.import("std.wmma")
--   local W = wmma.atom("f16")                 -- A/B dtype "f16" | "bf16" (| "f32" on gfx1250); accumulator "f32"
--   local ln = wmma.lanes(jitkc.thread_id(0))    -- this lane's fragment coordinates
--   local a = W:load(lds_ptr, tile_base + W:lane_offset(ln, ld) + k0)   -- A (or B stored N x K)
--   acc = W:mma(a, b, acc)                     -- picks the intrinsic for dtype, target and LLVM
--
-- Kernels never spell an intrinsic name or a lane-map formula; they are here, per target.
--
-- Lane maps (wave32; `idx` = lane % 16, `half` = lane / 16), for C = A * B with A M x K, B K x N, C 16x16:
--
--   | operand        | gfx11 (16x16x16)               | gfx12 (16x16x16)           | gfx1250 16-bit (16x16x32)        | gfx1250 f32 (16x16x4) |
--   |----------------|--------------------------------|----------------------------|----------------------------------|-----------------------|
--   | A, lane l      | row idx, e = k 0..15; halves   | row idx, e = k 8*half+0..7 | row idx, e = k 16*(e/8) + 8*half | row idx, e = k        |
--   |                | hold the SAME data             | (K split across halves)    | + e%8 (two runs of 8 a lane)     | 2*half + 0..1         |
--   | B, lane l      | column idx, e = k 0..15        | column idx, as A           | column idx, as A                 | column idx, as A      |
--   | C/D f32 slot r | row 2r + half, column idx      | row r + 8*half, column idx | row r + 8*half, column idx       | as 16-bit             |
--
-- gfx11: VERIFIED on gfx1151 (kb/gpu/gfx1151.md, probe:wmma_layout). gfx12: VERIFIED(hw-test) on
-- gfx1201 (RX 9070 XT, nightly LLVM 24) by the WMMA GEMM kernels std was extracted from (since removed from
-- the tree); in-tree checks: tests/std/selftest/mma.jitkc (jitkc_test_std) and tests/kernels/gemm_sched
-- (jitkc_test_gemm_sched).
-- gfx1250: SOURCED (CK Tile WmmaTraits<gfx125_t> over WmmaTraitsBase<gfx12_t> with
-- LayoutFromDataType: 16-bit K1PerLane 8, KLane 2, K0PerLane 2; f32 K1PerLane 2), COMPILED; no hardware run.
-- a_coord / b_coord give the hardware map above.
-- Loads: one contiguous run of `k_per_lane` elements per lane, at W:lane_offset(ln, ld) (K from W:k0(ln)), on
-- every family. On gfx11, gfx12 and gfx1250 f32 the run IS the hardware map. On gfx1250 16-bit (`run_is_hw` false)
-- a run puts memory K k0 + e into hardware K slot a_coord(e): a fixed permutation of K, the same for A and B, so
-- A * B is unchanged as long as both operands are loaded the same way (the hip kernel provider's gfx1250 kernels
-- load so). W:k_run(ln, e) is the memory K of element e under a run load; use it for K-tail masks, and the
-- hardware map for anything that pairs K across lanes or with another axis.
-- With B stored N x K row-major (C = A * B^T), A and B fragments load the same way.
--
-- Intrinsics: one table, keyed by target family and "<ab>-><acc>", each entry with the oldest
-- LLVM major it is valid for (jitkc.llvm_version()); the newest entry at or below the running
-- LLVM wins. No f16/bf16 WMMA spelling has changed through LLVM 24, so every entry starts at 0;
-- a renamed or retyped intrinsic is one more row, not a kernel edit. gfx1250 entries take the operand
-- modifiers (neg_a, A, neg_b, B, c_mod, C, reuse_a, reuse_b; `mods`), all off here.
-- The integer (iu8/iu4) and fp8 forms are not here yet.
-- Issue cycles: nil (no sourced WMMA number; std.sched.hotloop spreads a WMMA step's reads by count).
-- Targets: gfx11 (RDNA3/3.5) VERIFIED(hw) gfx1151; gfx12 VERIFIED(hw) gfx1201; gfx1250 COMPILED; every
-- other target declines (jitkc.require).
-- Do not use when: the kernel should run on MFMA / dot targets too: use std.mma (same contract).

local M = {}
M.VERSION = 3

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
  -- gfx1250: 16x16x32 f16 / bf16 and exact-fp32 16x16x4 (no TF32 rounding), with operand modifiers.
  gfx1250 = {
    ["f16->f32"]  = {{llvm = 0, name = "llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16",   operand = "vec<f16,16>",
                      k = 32, mods = true}},
    ["bf16->f32"] = {{llvm = 0, name = "llvm.amdgcn.wmma.f32.16x16x32.bf16.v8f32.v16bf16", operand = "vec<bf16,16>",
                      k = 32, mods = true}},
    ["f32->f32"]  = {{llvm = 0, name = "llvm.amdgcn.wmma.f32.16x16x4.f32.v8f32.v2f32",     operand = "vec<f32,2>",
                      k = 4, mods = true}},
  },
}

-- "gfx11" | "gfx12" | "gfx1250" | nil for the target being compiled, from the target table's wmma_layout fact
-- ("" means no WMMA: nil).
function M.family()
  local l = target.wmma_layout
  if l == "gfx11" or l == "gfx12" or l == "gfx1250" then return l end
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

-- The run and hardware maps over the two half-waves must each cover K 0..k-1 exactly once (bijections), so a
-- run load is a K permutation of the hardware order (checked at atom creation; jkl integers only).
local function check_k_maps(A)
  local hw, run = {}, {}
  for half = 0, 1 do
    local ln = {lane = half * 16, idx = 0, half = half}
    for e = 0, A.k_per_lane - 1 do
      local h, r = A:k_hw(ln, e), A:k_run(ln, e)
      assert(not hw[h] and not run[r], "std.wmma: K map is not a bijection")
      hw[h], run[r] = true, true
    end
  end
  for k = 0, A.k - 1 do assert(hw[k] and run[k], "std.wmma: K map misses K " .. k) end
end

-- wmma.atom(ab [, acc]): the atom for A/B dtype `ab` ("f16" | "bf16"; "f32" on gfx1250) and accumulator
-- `acc` ("f32" default; "f16" on gfx11): 16x16x16 on gfx11 / gfx12, 16x16x32 (16-bit) or 16x16x4 (f32)
-- on gfx1250. Rejects the compile (jitkc.require) when the target has no such WMMA.
function M.atom(ab, acc)
  acc = acc or "f32"
  local fam = M.family()
  jitkc.require(target.has_wmma and target.wave_size == 32 and fam ~= nil,
              "std.wmma: no wave32 WMMA atom described for " .. target.name)
  local key = ab .. "->" .. acc
  local entries = INTRINSICS[fam][key]
  jitkc.require(entries ~= nil, "std.wmma: no " .. key .. " WMMA on " .. target.name)
  local e = pick(entries)
  jitkc.require(e ~= nil, "std.wmma: no " .. key .. " WMMA spelling for this LLVM")
  local k = e.k or 16
  local kpl = fam == "gfx11" and 16 or k // 2
  local layout = fam == "gfx11" and "row_pairs" or "row_blocks"
  local A = setmetatable({
    family = fam,                                   -- "gfx11" | "gfx12" | "gfx1250" (std.wmma's own name)
    -- std.mma atom contract (shared with std.mfma; std.lds / std.epilogue read these, never family):
    kind = "wmma_" .. fam, wave = 32,
    k_lane_invariant = fam == "gfx11",              -- every lane's A/B run starts at K = 0 (W:k0 is jkl 0)
    ab_replicated = fam == "gfx11",                 -- lanes 16-31 hold the same A/B data as lanes 0-15
    c_layout = layout,                              -- slot r: row 2r + half | row r + 8 half
    -- a contiguous run load is the hardware K order (false: a K permutation shared by A and B; see the header)
    run_is_hw = not (fam == "gfx1250" and kpl > 8),
    ab = ab, acc = acc,
    m = 16, n = 16, k = k,
    k_per_lane = kpl,                               -- A/B elements per lane
    frag_type = "vec<" .. ab .. "," .. kpl .. ">",  -- an A/B fragment as stored (load type)
    operand_type = e.operand,                       -- what the intrinsic takes
    acc_type = e.acc or "vec<f32,8>",
    acc_slots = 8,
    intrinsic = e.name,
    opsel = e.opsel,
    mods = e.mods,
  }, Atom)
  if fam ~= "gfx11" then check_k_maps(A) end
  return A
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
-- The hardware map (header table); k_run is the memory K of element e under a contiguous run load.
function Atom:k_hw(ln, e)
  if self.run_is_hw then return self:k0(ln) + e end
  local hi = e // 8                                 -- jkl integer e: which run of 8
  return ln.half * 8 + hi * 16 + (e - hi * 8)
end
function Atom:k_run(ln, e) return self:k0(ln) + e end
function Atom:a_coord(ln, e) return ln.idx, self:k_hw(ln, e) end
function Atom:b_coord(ln, e) return self:k_hw(ln, e), ln.idx end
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
  if self.mods then
    return jitkc.intrinsic(self.intrinsic, self.acc_type, false, self:operand(a), false, self:operand(b),
                           jitkc.const("i16", 0), c, false, false)
  end
  if self.opsel then
    return jitkc.intrinsic(self.intrinsic, self.acc_type, self:operand(a), self:operand(b), c, false)
  end
  return jitkc.intrinsic(self.intrinsic, self.acc_type, self:operand(a), self:operand(b), c)
end

-- First K element of this lane's run load (jkl 0 on gfx11, device k_per_lane * half on gfx12 and gfx1250).
function Atom:k0(ln)
  if self.family == "gfx11" then return 0 end
  return ln.half * self.k_per_lane
end

-- Element offset of this lane's fragment run inside a row-major tile of 16 rows with leading
-- dimension `ld` (A as M x K, or B as N x K): row idx, first K element k0.
function Atom:lane_offset(ln, ld)
  if self.family == "gfx11" then return ln.idx * ld end
  return ln.idx * ld + ln.half * self.k_per_lane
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
