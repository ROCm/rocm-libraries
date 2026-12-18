-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- convc.bf16: the three-bf16 (TF32-class) split of f32 values, bit for bit as the hip kernel provider's conv
-- kernels compute it (ConvIgemmCore.h k1FloatToBf, k1BfLo, k1BfFinite), for the conv ports' pre-passes and for
-- kernels that split in registers.
--
--   local bf16 = jitkc.import("convc.bf16")     -- descriptor: "module_paths": ["../modules"]
--   local h = bf16.hi(v)                         -- f32 (or vec<f32,N>) -> its bf16 bits, in the low half of an i32
--   local l = bf16.lo(v, h)                      -- bits of the bf16 of v - hi(v); 0 where that is not a number
--   local h = bf16.hi_sat(v)                     -- hi, but a finite v never rounds to an infinity (the split pre-pass)
--   local f = bf16.finite(h)                     -- h with an infinity replaced by +0 (the cross terms' high part)
--   local x = bf16.value(h)                      -- the f32 a bf16 bit pattern stands for
--   local s = bf16.store_bits(h)                 -- i32 bits -> bf16 (or vec<bf16,N>) for a store
--   local any = bf16.nonfinite(v)               -- i1: an element of v is an infinity or a NaN
--   local h, l = bf16.split3_finite(v)           -- bf16 values of hi_sat(v) and lo(v, hi_sat(v)) for finite v
--
-- Semantics:
--   hi(v): round to nearest even on the bits, b = (u + 0x7FFF + ((u >> 16) & 1)) >> 16. An exponent of all ones
--     (infinity or NaN) keeps its high half, and a NaN whose payload sits only in the low half gets the quiet
--     bit 0x40, so a NaN stays a NaN and an infinity stays infinite (no quieting of a NaN with a high payload).
--   lo(v, h): hi(v - value(h)), with v - value(h) replaced by +0 where it is NaN (v infinite or NaN), so the
--     low part of an infinity is 0 and an infinite operand stays infinite through hi x hi alone.
--   hi_sat(v): hi(v), except that a finite v whose rounding overflows (|v| >= 0x7f7f8000, about 3.3962e38) takes the
--     largest finite bf16 of its sign (0x7f7f / 0xff7f); lo(v, hi_sat(v)) is then finite too (|v - hi| < 2^120), so
--     every finite operand splits into finite parts and its products stay finite, as in fp32. Infinities and NaNs
--     keep hi's bits.
--   finite(h): +0 where h is an infinity (|h| bits 0x7F80), else h. The block that meets the other operand's
--     low part takes it: inf x lo would give NaN where lo is 0 or of the other sign.
--   split3_finite(v): for a v whose elements are all finite, store_bits(hi_sat(v)) and store_bits(lo(v, hi_sat(v)))
--     (hi' = hi there) in about 8 VALU an element: v_med3 for the clamp, the integer rounding of hi with its bits
--     kept in the high half (that is value(hi)), the subtraction, the same rounding for lo, the high halves packed.
--     A kernel that splits in registers tests nonfinite(v) (one compare an element) and takes hi_sat / lo / finite
--     where it holds: the same bits as the pre-pass either way.
--   With a' = [a hi | a hi' | a lo] and b' = [b hi | b lo | b hi'] along a reduction, a' . b' = a hi b hi +
--   a hi' b lo + a lo b hi' (lo x lo dropped, about 2^-16 of each product).
-- Values may be scalars or vectors (f32 / vec<f32,N> in, i32 / vec<i32,N> bits out). Integer ops and selects
-- only; no conversion instruction, so every target gives the same bits.
-- Targets: all.
-- Do not use when: an IEEE conversion with NaN quieting is the contract (v:cast("bf16")); the cast gives the
-- same bits for every non-NaN input.

local M = {}
M.VERSION = 3

local types = jitkc.import("std.types")

local function as(v, elem) return types.vec(elem, types.lanes(v:type())) end

function M.hi(v)
  local I = as(v, "i32")
  local u = v:bitcast(I)
  local low_payload = (u & 0xFFFF):ne(0):ucast(I) << 6
  local special = jitkc.ushr(u, 16) | low_payload
  local rounded = jitkc.ushr(u + 0x7FFF + (jitkc.ushr(u, 16) & 1), 16)
  return jitkc.select((u & 0x7F800000):eq(0x7F800000), special, rounded)
end

-- The rounding of hi_sat: v clamped to +-0x7f7f7fff (the largest f32 that rounds to a finite bf16) by one
-- v_med3_f32 an element, then rounded as hi. Only finite values reach this path (hi's exponent test picks the special
-- bits for infinities and NaNs from v itself), and the clamp leaves every value below the bound bit-exact (denormals
-- included: the kernels keep the IEEE denormal mode).
local function clamped(v)
  local n = types.lanes(v:type())
  local B = jitkc.const("i32", 0x7F7F7FFF):bitcast("f32")
  local NB = jitkc.const("i32", -8421377):bitcast("f32")   -- 0xff7f7fff
  local function med(x) return jitkc.intrinsic("llvm.amdgcn.fmed3.f32", "f32", x, NB, B) end
  if n == nil or n == 1 then return med(v) end
  local e = {}
  for i = 0, n - 1 do e[i + 1] = med(v:extract(i)) end
  return jitkc.vec(table.unpack(e))
end

function M.hi_sat(v)
  local I = as(v, "i32")
  local u = v:bitcast(I)
  local low_payload = (u & 0xFFFF):ne(0):ucast(I) << 6
  local special = jitkc.ushr(u, 16) | low_payload
  local c = clamped(v):bitcast(I)
  local rounded = jitkc.ushr(c + 0x7FFF + (jitkc.ushr(c, 16) & 1), 16)
  return jitkc.select((u & 0x7F800000):eq(0x7F800000), special, rounded)
end

function M.value(h)
  return (h << 16):bitcast(as(h, "f32"))
end

function M.lo(v, h)
  local r = v - M.value(h)
  return M.hi(jitkc.select(jitkc.fcmp("ord", r, r), r, types.const(r, 0.0)))
end

function M.finite(h)
  return jitkc.select((h & 0x7FFF):eq(0x7F80), types.const(h, 0), h)
end

function M.store_bits(h)
  return h:trunc(as(h, "i16")):bitcast(as(h, "bf16"))
end

-- The rounding of hi on a value known finite and below the bf16 overflow: the bf16 bits left in the high half
-- (the f32 value(hi) stands for), the low half cleared. Bit-pattern adds: built in a wrap scope (no nsw).
local function round_high(c)
  return jitkc.ir_flags("wrap", function()
    return (c + 0x7FFF + (jitkc.ushr(c, 16) & 1)) & -65536
  end)
end

-- The bf16 elements whose bits are the high halves of x's i32 elements.
local function high_halves(x)
  local n = types.lanes(x:type())
  if n == nil or n == 1 then return jitkc.ushr(x, 16):trunc("i16"):bitcast("bf16") end
  local w = x:bitcast(types.vec("i16", 2 * n))
  local e = {}
  for i = 0, n - 1 do e[i + 1] = w:extract(2 * i + 1) end
  return jitkc.vec(table.unpack(e)):bitcast(types.vec("bf16", n))
end

function M.nonfinite(v)
  local INF = jitkc.const("i32", 0x7F800000):bitcast("f32")
  local n = types.lanes(v:type())
  local function one(x) return jitkc.fcmp("ueq", jitkc.intrinsic("llvm.fabs.f32", "f32", x), INF) end
  if n == nil or n == 1 then return one(v) end
  local any = one(v:extract(0))
  for i = 1, n - 1 do any = jitkc.or_(any, one(v:extract(i))) end
  return any
end

function M.split3_finite(v)
  local I, F = as(v, "i32"), as(v, "f32")
  local hh = round_high(clamped(v):bitcast(I))
  local ll = round_high((v - hh:bitcast(F)):bitcast(I))
  return high_halves(hh), high_halves(ll)
end

return M
