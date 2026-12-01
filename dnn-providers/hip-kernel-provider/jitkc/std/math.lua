-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.math: transcendental and min/max forms with named accuracy / NaN contracts (L0).
--
--   local math_ = jitkc.import("std.math")
--   local p = math_.exp2(x)                  -- raw v_exp_f32 (scalar or vector, per lane)
--   local m = math_.max(a, b, "propagate")   -- NaN-propagating max (llvm.maximum); "number" = maxnum
--   local r = math_.rcp(x)                   -- raw v_rcp_f32 (1 ulp; rcp(0) = inf)
--   local t = math_.tanh(x)                  -- f32, <= 2 ulp on the self-test table
--   local e = math_.erf(x)                   -- f32, <= 3e-7 absolute
--   local g = math_.gelu(x [, "erf" | "tanh"]), math_.silu(x), math_.sigmoid(x)
--
-- Contracts:
--   exp2   "hw" (default): v_exp_f32, results below 2^-126 flush to 0, no denormal fixup (what every
--          shipped kernel uses for probabilities). "ieee": jitkc.exp2 (+4 VALU per element for the
--          denormal range). Vectors apply the scalar instruction per lane (extract / insert, in lane order).
--   rcp    "hw" (default): v_rcp_f32, ~1 ulp, rcp(0) = +inf. "ieee": 1 / x (exact division sequence).
--   rsq    "hw": v_rsq_f32 (~1 ulp); "ieee": jitkc.rsqrt.
--   max / min  "propagate" (llvm.maximum / minimum: NaN in -> NaN out; FlyDSL's form) or "number"
--          (maxnum / minnum: a NaN operand is ignored; jitkc.max / jitkc.min) or "maxnum" (the same
--          semantics spelled as the llvm.maxnum / minnum intrinsic call, the FlyDSL ports' form).
--   tanh   odd minimax polynomial (Cephes tanhf coefficients) for |x| < 0.625, else 1 - 2 / (e^{2|x|} + 1)
--          with the sign restored; |x| > 9 gives +-1. NaN in -> NaN out.
--   erf    |x| < 0.5: Taylor to x^9 (relative error < 1e-7); else 1 - t * exp(-x^2 + P(t)) (Numerical
--          Recipes erfc, |err| < 1.2e-7); |x| > 4 gives +-1.
--   gelu   "erf": x/2 (1 + erf(x / sqrt 2)) (PyTorch default); "tanh": x/2 (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))
--   silu   x * sigmoid(x); sigmoid = 1 / (1 + e^-x) with the IEEE division (ieee) or rcp ("hw").
-- Targets: all (v_exp / v_rcp / v_rsq exist on every target; llvm.maximum lowers everywhere).
-- Do not use when: f64 is needed (f32 only), or bit-exact agreement with a libm is required.

local M = {}
M.VERSION = 1

local types = jitkc.import("std.types")

local function per_lane(x, f)
  local _, n = types.parts(x:type())
  if not n then return f(x) end
  local r = x
  for l = 0, n - 1 do r = r:insert(l, f(x:extract(l))) end
  return r
end

function M.exp2(x, mode)
  if mode == "ieee" then return jitkc.exp2(x) end
  return per_lane(x, function(s) return jitkc.intrinsic("llvm.amdgcn.exp2.f32", "f32", s) end)
end

function M.rcp(x, mode)
  if mode == "ieee" then return 1.0 / x end
  return per_lane(x, function(s) return jitkc.intrinsic("llvm.amdgcn.rcp.f32", "f32", s) end)
end

function M.rsq(x, mode)
  if mode == "ieee" then return jitkc.rsqrt(x) end
  return per_lane(x, function(s) return jitkc.intrinsic("llvm.amdgcn.rsq.f32", "f32", s) end)
end

local function suffix(x)
  local e, n = types.parts(x:type())
  return n and ("v" .. n .. e) or e
end

function M.max(a, b, nan)
  if nan == "number" then return jitkc.max(a, b) end
  if nan == "maxnum" then return jitkc.intrinsic("llvm.maxnum." .. suffix(a), a:type(), a, b) end
  return jitkc.intrinsic("llvm.maximum." .. suffix(a), a:type(), a, b)
end
function M.min(a, b, nan)
  if nan == "number" then return jitkc.min(a, b) end
  if nan == "maxnum" then return jitkc.intrinsic("llvm.minnum." .. suffix(a), a:type(), a, b) end
  return jitkc.intrinsic("llvm.minimum." .. suffix(a), a:type(), a, b)
end

-- MODE.DX10_CLAMP (CDNA): on (the default) makes v_exp / v_rcp clamp NaN to 0; off lets NaN pass
-- (FlyDSL's attention clears it). Writes the hardware mode register for the rest of the kernel.
function M.dx10_clamp(on)
  jitkc.require(target.is_cdna and target.wave_size == 64, "std.math: dx10_clamp writes a CDNA mode register")
  jitkc.intrinsic("llvm.amdgcn.s.setreg", "void", 1 | (8 << 6), on and 1 or 0)
end

local LOG2E = 1.4426950408889634

-- e^x through the raw exp2 (for the internal formulas below; finite x).
local function expf(x) return M.exp2(x * LOG2E) end

local function abs(x) return jitkc.abs(x) end
local function copysign(mag, sign_of)
  local bits = (mag:bitcast("i32") & 0x7FFFFFFF) | (sign_of:bitcast("i32") & -0x80000000)
  return bits:bitcast("f32")
end

function M.tanh(x)
  assert(x:type() == "f32", "std.math.tanh: f32 scalar")
  local ax = abs(x)
  local z = x * x
  local p = (((-5.70498872745e-3 * z + 2.06390887954e-2) * z - 5.37397155531e-2) * z + 1.33314422036e-1) * z
            - 3.33332819422e-1
  local small = jitkc.fma(x * z, p, x)
  local e = expf(jitkc.min(ax, jitkc.const("f32", 9.0)) * 2.0)
  local big = copysign(1.0 - 2.0 / (e + 1.0), x)
  local r = jitkc.select(ax:lt(0.625), small, big)
  return jitkc.select(x:ne(x), x, r)            -- NaN passes through
end

function M.erf(x)
  assert(x:type() == "f32", "std.math.erf: f32 scalar")
  local ax = abs(x)
  local z = x * x
  -- Taylor: 2/sqrt(pi) (x - x^3/3 + x^5/10 - x^7/42 + x^9/216)
  local ts = ((((z * (1.0 / 216.0) - 1.0 / 42.0) * z + 0.1) * z - 1.0 / 3.0) * z + 1.0) * x * 1.1283791670955126
  -- Numerical Recipes erfc(|x|) = t exp(-x^2 - 1.26551223 + t (1.00002368 + t (...)))
  local t = 1.0 / (ax * 0.5 + 1.0)
  local poly = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807
               + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
  local erfc = t * expf(poly - z)
  local big = copysign(1.0 - erfc, x)
  local r = jitkc.select(ax:lt(0.5), ts, big)
  return jitkc.select(x:ne(x), x, r)
end

function M.sigmoid(x, mode)
  local d = expf(-x) + 1.0
  if mode == "hw" then return M.rcp(d) end
  return 1.0 / d
end

function M.silu(x, mode) return x * M.sigmoid(x, mode) end

function M.gelu(x, form)
  if form == "tanh" then
    return x * 0.5 * (M.tanh((x + x * x * x * 0.044715) * 0.7978845608028654) + 1.0)
  end
  return x * 0.5 * (M.erf(x * 0.7071067811865476) + 1.0)
end

return M
