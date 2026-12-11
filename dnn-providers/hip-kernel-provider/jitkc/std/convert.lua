-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.convert: numeric conversions whose rounding is part of the kernel's contract.
--
--   local convert = jitkc.import("std.convert")
--   local words = convert.bf16_rne_pack(v)          -- vec<f32,N> -> vec<i32,N/2>, bf16 pairs, RNE on the bits
--   local b = convert.bf16_round_bits(x:bitcast("i32"), "rne_nan")   -- i32: the bf16 in the high half
--   local w = convert.bf16_word(b_lo, b_hi)          -- two rounded words -> one i32 of two bf16
--   local w = convert.bf16x2(lo, hi, {round = "away", pack = "perm"})  -- two f32 -> one i32 of two bf16
--   local y = convert.sat(x, lo, hi)                 -- clamp (float or int), for saturating narrows
--
-- Rounding modes of an f32 to bf16 (all keep the result in the HIGH 16 bits of an i32; the low bits
-- are don't-care until packed):
--   "rne"      round to nearest even by integer arithmetic, b + 0x7FFF + ((b >> 16) & 1); no NaN
--              quieting (a NaN whose payload sits in the low 16 bits can become Inf). Bit-identical to
--              FlyDSL's software bf16 path; for finite values.
--   "rne_nan"  "rne", and a NaN input keeps a quiet NaN (b | 0x00400000) instead. FlyDSL's bwd form.
--   "away"     round half away from zero on the magnitude: b + 0x8000 (FlyDSL CDNA P packing).
--   "trunc"    truncation (the high half as is).
--   "cast"     the conversion op (IEEE RNE with NaN handling; one instruction on gfx950, a VALU
--              sequence elsewhere). Only in bf16x2 (it works on f32, not on bits).
-- Packing two rounded words: "mask" (hi & 0xFFFF0000) | (lo >> 16), or "perm" (one v_perm_b32
-- taking both high halves). Same bits, different instructions.
-- bf16_rne_pack is the vector form of "rne" + "mask" (element 2k in the low half of word k).
-- Targets: all (integer ops; "perm" is v_perm_b32, every target).
-- Do not use when: the reference is IEEE and inputs may be NaN (use "cast" / v:cast("bf16")).

local M = {}
M.VERSION = 2

local types = jitkc.import("std.types")
local vec_len = types.lanes

function M.bf16_rne_pack(v)
  local t = v:type()
  local n = vec_len(t)
  assert(n and n % 2 == 0 and t == "vec<f32," .. n .. ">", "std.convert.bf16_rne_pack: needs vec<f32,2k>, got " .. t)
  local u = v:bitcast("vec<i32," .. n .. ">")
  local lsb = jitkc.ushr(u, jitkc.splat(16, n)) & jitkc.splat(1, n)
  -- u32 bit arithmetic: the sum passes 2^31 for a positive NaN with a high payload, so it wraps
  -- (jitkc.ir_flags("wrap"); under the default nsw that lane would be poison).
  local h = jitkc.ushr(jitkc.ir_flags("wrap", function() return u + (lsb + jitkc.splat(0x7FFF, n)) end),
                       jitkc.splat(16, n))
  local e = {}
  for k = 0, n // 2 - 1 do e[k + 1] = h:extract(2 * k) | (h:extract(2 * k + 1) << 16) end
  return jitkc.vec(table.unpack(e))
end

-- f32 bits b (i32) rounded to bf16, the result in the high half (see the modes above). u32 bit arithmetic:
-- the sums pass 2^31 for a positive NaN with a high payload, so they wrap (jitkc.ir_flags("wrap"), not the
-- default nsw).
local function wrap_add(a, b) return jitkc.ir_flags("wrap", function() return a + b end) end
function M.bf16_round_bits(b, mode)
  if mode == "trunc" then return b end
  if mode == "away" then return wrap_add(b, 0x8000) end
  local r = wrap_add(wrap_add(b, 0x7FFF), jitkc.ushr(b, 16) & 1)
  if mode == "rne" then return r end
  if mode == "rne_nan" then return jitkc.select((b & 0x7FFFFFFF):gt(0x7F800000), b | 0x00400000, r) end
  error("std.convert.bf16_round_bits: mode must be \"rne\", \"rne_nan\", \"away\" or \"trunc\", got " .. tostring(mode))
end

-- Two rounded words (bf16 in each high half) -> one i32: lo's bf16 in bits 15:0, hi's in 31:16.
function M.bf16_word(lo, hi, pack)
  if pack == nil or pack == "mask" then return (hi & -65536) | jitkc.ushr(lo, 16) end
  if pack == "perm" then return jitkc.intrinsic("llvm.amdgcn.perm", "i32", hi, lo, 0x07060302) end
  error("std.convert.bf16_word: pack must be \"mask\" or \"perm\", got " .. tostring(pack))
end

-- Two f32 -> one i32 of two bf16 (lo in the low half). opts.round: a mode above or "cast"
-- (default "rne"); opts.pack: "mask" (default) or "perm".
function M.bf16x2(lo, hi, opts)
  local o = opts or {}
  local round = o.round or "rne"
  if round == "cast" then return jitkc.vec(lo:cast("bf16"), hi:cast("bf16")):bitcast("i32") end
  local l = M.bf16_round_bits(lo:bitcast("i32"), round)
  local h = M.bf16_round_bits(hi:bitcast("i32"), round)
  return M.bf16_word(l, h, o.pack)
end

-- Saturation: min(max(x, lo), hi) on floats (minnum/maxnum: a NaN x gives lo) or signed integers.
-- lo / hi: jkl numbers or device values of x's type (vectors: splatted jkl numbers).
function M.sat(x, lo, hi)
  local function c(v)
    if type(v) ~= "number" then return v end
    return types.const(x, v)
  end
  return jitkc.min(jitkc.max(x, c(lo)), c(hi))
end

-- Saturating float -> integer narrow: round to nearest even (llvm.rint), clamp to the integer
-- type's range (or [lo, hi]), convert. to: "i8" | "i16" | "i32" (vectors: vec<f32,N> -> vec<iK,N>).
-- Matches PyTorch's quantize (round half to even, clamp) for finite x; NaN maps to lo.
local RANGE = {i8 = {-128, 127}, i16 = {-32768, 32767}, i32 = {-2147483648, 2147483520}}
function M.to_int_sat(x, to, lo, hi)
  local r = RANGE[to]
  if not r then error("std.convert.to_int_sat: to must be \"i8\", \"i16\" or \"i32\", got " .. tostring(to)) end
  local n = vec_len(x:type())
  local rint = jitkc.intrinsic(n and ("llvm.rint.v" .. n .. "f32") or "llvm.rint.f32", x:type(), x)
  local y = M.sat(rint, lo or r[1], hi or r[2])
  return y:cast(n and ("vec<" .. to .. "," .. n .. ">") or to)
end

return M
