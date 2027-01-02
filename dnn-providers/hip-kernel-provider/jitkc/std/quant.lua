-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.quant: quantization helpers (symmetric int8 today; fp8 / MX once the type system has them).
--
--   local quant = jitkc.import("std.quant")
--   local q = quant.int8_sym(amax)              -- {scale, inv}: scale = amax / 127 (1 when amax == 0)
--   local i8 = quant.to_int8(v, q.inv)          -- f32 scalar or vec -> i8 (vec<i8,N>), RNE, clamped
--
-- Semantics (the CPU reference must match them bit for bit):
--   scale = amax / 127 in f32 (amax == 0 -> scale 1, so an all-zero row quantizes to 0)
--   inv   = 127 / amax in f32 (amax == 0 -> 1)
--   q     = clamp(rint(v * inv), -127, 127)     -- rint = round half to even (llvm.rint, default FP env)
-- Granularity is the caller's choice: pass a row amax (per-token), a column amax (per-channel) or a
-- K-block amax (per-group). Targets: all.
-- Do not use when: fp8 / MX formats are needed (the low-precision type system is a separate design).

local M = {}
M.VERSION = 2

local vec_len = jitkc.import("std.reduce").vec_len
M.INT8_MAX = 127.0

function M.int8_sym(amax)
  local zero = amax:eq(0.0)
  local scale = jitkc.select(zero, jitkc.const("f32", 1.0), amax / M.INT8_MAX)
  local inv = jitkc.select(zero, jitkc.const("f32", 1.0), jitkc.const("f32", M.INT8_MAX) / amax)
  return {scale = scale, inv = inv}
end

local function splat_like(s, n) if n then return jitkc.splat(s, n) end return s end

-- opts.order = "clamp_first" (scalars): clamp(v * inv, -127, 127) as minnum(127, maxnum(-127, x)), then
-- rint, fptosi to i32, smax -128 / smin 127, truncate. The same values as the default order (rint, then
-- clamp in f32); another instruction sequence.
function M.to_int8(v, inv, opts)
  if opts and opts.order == "clamp_first" then
    local x = jitkc.min(jitkc.const("f32", M.INT8_MAX), jitkc.max(jitkc.const("f32", -M.INT8_MAX), v * inv))
    local i = jitkc.intrinsic("llvm.rint.f32", "f32", x):cast("i32")
    i = jitkc.intrinsic("llvm.smax.i32", "i32", -128, i)
    return jitkc.intrinsic("llvm.smin.i32", "i32", 127, i):cast("i8")
  end
  local n = vec_len(v:type())
  local x = v * splat_like(inv, n)
  local r = jitkc.intrinsic(n and ("llvm.rint.v" .. n .. "f32") or "llvm.rint.f32", v:type(), x)
  r = jitkc.min(jitkc.max(r, splat_like(jitkc.const("f32", -M.INT8_MAX), n)), splat_like(jitkc.const("f32", M.INT8_MAX), n))
  return r:cast(n and ("vec<i8," .. n .. ">") or "i8")
end

return M
