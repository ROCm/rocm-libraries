-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.mma: one matrix-multiply atom contract over every target family (L0).
--
--   local mma = jitkc.import("std.mma")
--   local A = mma.atom{ab = "f16", acc = "f32"}      -- the family's default atom for this target
--   local ln = A:lanes(tid)                          -- per-lane coordinates (call at kernel top level)
--   local c = A:zero_acc()
--   c = A:mma(a, b, c)                               -- a, b: A:operand(frag) or loads of A.frag_type
--   local row, col = A:c_coord(ln, i)                -- where accumulator slot i lives
--   mma.check(A)                                     -- error unless A carries the whole contract
--   mma.publish(A)                                   -- the atom's lane maps as an artifact note (tools)
--
-- Families (std.target facts().mma) and their backends:
--   "wmma_gfx11", "wmma_gfx12"  std.wmma, 16x16x16, wave32           VERIFIED(hw) gfx1151, gfx1201
--   "mfma"                      std.mfma, 32x32x8 default, wave64     VERIFIED(hw) gfx942, gfx950
--   "dot"                       VALU, one C element per lane, k = 2 (f16: v_dot2_f32_f16) or 1
--                               (bf16 / f32: fma); wave32 or 64        COMPILED (gfx1030); any target
--   "wmma_gfx1250"              std.wmma, 16x16x32 f16 / bf16 and exact-fp32 16x16x4, wave32  COMPILED (no hw)
-- Low-precision A / B ("fp8", "bf8", "i8"; WMMA also "u8", "i4", "u4"): the backend's atoms (8-bit MFMA on CDNA,
-- fp8 / iu8 / iu4 WMMA), acc "f32" (floats) or "i32" (integers); fields bits (element width), lowp = true,
-- b_math (B's type), and load_row(bp, rowbase, ln) for K-contiguous packed rows. The scaled f8f6f4 forms
-- (std.mfma.scaled_atom, std.wmma.scaled_atom) take scale operands and are not std.mma atoms.
-- opts.family forces a family ("dot" works everywhere: the portable fallback).
-- opts.shape picks an MFMA shape (std.mfma); WMMA has one shape. opts.bk (no shape): the K tile the atom runs
-- over; on gfx950 16-bit the default MFMA shape's double-K form where bk >= 32 is a multiple of its K (std.mfma).
--
-- The contract (fields every atom carries; std.lds, std.epilogue, std.frag and blocks read only these):
--   kind            family name above            wave           32 | 64
--   m, n, k         atom shape                   k_per_lane     A/B elements per lane per atom
--   ab, acc         element types                frag_type      an A/B fragment as loaded ("vec<f16,8>")
--   operand_type    what mma() takes             acc_type       accumulator ("vec<f32,8>")
--   acc_slots       accumulator lanes            intrinsic      LLVM name (nil for "dot")
--   k_lane_invariant  every lane's run starts at K = 0 (A:k0 is jkl 0)
--   ab_replicated   upper half-wave holds the same A/B data (gfx11)
--   c_layout        "row_pairs" (gfx11) | "row_blocks" (gfx12, gfx1250) | "mfma" | "lane" (dot)
--   run_is_hw       (WMMA only; nil elsewhere = true) false when a contiguous run load is a K permutation of the
--                   hardware map shared by A and B (gfx1250 16-bit): products unchanged, A:k_run(ln, e) gives the
--                   memory K, a_coord / b_coord the hardware K
--   issue_cycles    (optional) matrix-pipe cycles of one atom (std.mfma; nil on WMMA and "dot": no sourced
--                   number), read by std.sched.hotloop
-- and methods: lanes(tid_or_lane), zero_acc(), operand(v), mma(a, b, c), k0(ln), lane_offset(ln, ld),
-- a_coord(ln, e) -> row, k;  b_coord(ln, e) -> k, col;  c_coord(ln, i) -> row, col;
-- c_row(ln, i [, base]), c_col(ln [, base]).
-- Semantics: D = A * B + C with f32 accumulation in the atom's own order (hardware-defined for
-- MFMA / WMMA; for "dot": fdot2 or one fma per K element, in K order).
-- publish(A [, key]): jitkc.note(key or "std.mma.<kind>.<m>x<n>x<k>", {kind, wave, m, n, k, ab, acc, c_layout,
-- a = {[lane] = {{row, k}...}}, b = {[lane] = {{k, col}...}}, c = {[lane] = {{row, col}...}}}) with every lane's
-- coordinates (jkl-computable maps only; a device-valued coordinate leaves its map out). Emits no device code.
-- Do not use when: a kernel needs an atom-specific trick the contract does not name (acc_to_b,
-- gather8, split): call the backend module (std.wmma / std.mfma) for those.
-- Targets: per family above; an unknown family is an error.

local M = {}
M.VERSION = 5

local FIELDS = {"kind", "wave", "m", "n", "k", "k_per_lane", "ab", "acc", "frag_type", "operand_type", "acc_type",
                "acc_slots", "c_layout"}
local METHODS = {"lanes", "zero_acc", "operand", "mma", "k0", "lane_offset", "a_coord", "b_coord", "c_coord",
                 "c_row", "c_col"}

-- error() unless A carries the whole contract (a mismatch is a compile-time error).
function M.check(A, who)
  for _, f in ipairs(FIELDS) do
    if A[f] == nil then error((who or "std.mma") .. ": atom lacks contract field '" .. f .. "'") end
  end
  for _, f in ipairs(METHODS) do
    if type(A[f]) ~= "function" then error((who or "std.mma") .. ": atom lacks contract method '" .. f .. "'") end
  end
  return A
end

function M.family() return jitkc.import("std.target").facts().mma end

-- ---- "dot": VALU atom (one accumulator element per lane) ------------------------------------

local Dot = {}
Dot.__index = Dot

local function dot_atom(ab, acc)
  if acc ~= "f32" then error("std.mma: the dot atom accumulates in f32") end
  local k = (ab == "f16" and jitkc.import("std.target").facts().has_fdot2) and 2 or 1
  local frag = k == 1 and ab or ("vec<" .. ab .. "," .. k .. ">")
  return setmetatable({
    kind = "dot", family = "dot", wave = target.wave_size,
    m = 1, n = 1, k = k, k_per_lane = k, ab = ab, acc = acc,
    frag_type = frag, operand_type = frag, acc_type = "f32", acc_slots = 1,
    k_lane_invariant = true, ab_replicated = false, c_layout = "lane",
  }, Dot)
end
-- The lane's own tile coordinates are the caller's: lanes() carries the lane id only.
function Dot:lanes(tid) return {lane = tid, idx = 0, grp = 0} end
function Dot:zero_acc() return jitkc.const("f32", 0.0) end
function Dot:operand(v) return v end
function Dot:mma(a, b, c)
  if self.k == 2 then return jitkc.intrinsic("llvm.amdgcn.fdot2", "f32", a, b, c, false) end
  if self.ab == "f32" then return jitkc.fma(a, b, c) end
  return jitkc.fma(a:cast("f32"), b:cast("f32"), c)
end
function Dot:k0() return 0 end
function Dot:lane_offset() return 0 end
function Dot:a_coord(_, e) return 0, e end
function Dot:b_coord(_, e) return e, 0 end
function Dot:c_coord() return 0, 0 end
function Dot:c_row(_, _, base) return base or 0 end
function Dot:c_col(_, base) return base or 0 end

-- ---- dispatch --------------------------------------------------------------------------------

-- mma.atom{ab, acc = "f32" [, family, shape, bk, acc_file, mods, b, k]} (acc_file: MFMA only, std.mfma)
-- (b: B's type for mixed low-precision pairs; k: the WMMA K of a low-precision form; std.mfma / std.wmma headers).
function M.atom(p)
  local ab, acc = p.ab, p.acc or "f32"
  local fam = p.family or M.family()
  local A
  if fam == "wmma_gfx11" or fam == "wmma_gfx12" or fam == "wmma_gfx1250" then
    A = jitkc.import("std.wmma").atom(ab, p.acc, {b = p.b, k = p.k})
  elseif fam == "mfma" then
    A = jitkc.import("std.mfma").atom{ab = ab, b = p.b, acc = p.acc, shape = p.shape, mods = p.mods, bk = p.bk,
                                             acc_file = p.acc_file}
  elseif fam == "dot" then
    A = dot_atom(ab, acc)
  else
    error("std.mma.atom: unknown family '" .. tostring(fam) .. "'")
  end
  return M.check(A, "std.mma.atom")
end

-- The atom's lane maps as an artifact note (notes are the generic channel to tools).
function M.publish(A, key)
  M.check(A, "std.mma.publish")
  local maps = {}
  local function collect(name, count, fn)
    local m = {}
    for lane = 0, A.wave - 1 do
      local ln = A.lanes_static and A:lanes_static(lane) or A:lanes(lane)
      local row = {}
      for e = 0, count - 1 do
        local x, y = fn(ln, e)
        if type(x) ~= "number" or type(y) ~= "number" then return end
        row[#row + 1] = {x, y}
      end
      m[#m + 1] = row
    end
    maps[name] = m
  end
  local kpl = type(A.k_per_lane) == "number" and A.k_per_lane or 0
  collect("a", kpl, function(ln, e) return A:a_coord(ln, e) end)
  collect("b", kpl, function(ln, e) return A:b_coord(ln, e) end)
  collect("c", A.acc_slots, function(ln, i) return A:c_coord(ln, i) end)
  if A.run_is_hw == false then
    -- the memory K of each element under a contiguous run load (the same for A and B)
    collect("k_run", kpl, function(ln, e) return A:k_run(ln, e), 0 end)
  end
  local note = {kind = A.kind, wave = A.wave, m = A.m, n = A.n, k = A.k, ab = A.ab, acc = A.acc, c_layout = A.c_layout,
                a = maps.a, b = maps.b, c = maps.c, k_run = maps.k_run}
  jitkc.note(key or ("std.mma." .. A.kind .. "." .. A.m .. "x" .. A.n .. "x" .. A.k), note)
end

return M
