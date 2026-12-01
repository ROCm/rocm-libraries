-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.index: index arithmetic: flat <-> multi-dimensional coordinates, runtime divisors with magic
-- numbers, and convolution input coordinates (L1).
--
--   local index = jitkc.import("std.index")
--   local k, q, p, n = table.unpack(index.split(id, {K, Q, P}))     -- innermost first; n = id / (K Q P)
--   local id2 = index.flatten({k, q, p, n}, {K, Q, P})              -- the inverse (Horner)
--   local h, ok = index.conv_in(p, r, {stride = 2, pad = 1, dil = 1}, H)   -- input row of tap r, in bounds?
--   local ih0 = index.conv_origin(p, {stride = sh, pad = ph})            -- window origin (taps add r * dil)
--   local P = index.conv_out(H, R, {stride = 2, pad = 1, dil = 1})        -- output extent
--   local D = index.divisor(Q)            -- once per kernel: magic numbers for a uniform runtime divisor
--   local qd, qr = D:divrem(t)            -- t / Q and t % Q with one mul-hi (unsigned, t < 2^31)
--
-- Semantics:
--   split(x, dims [, {order}]): c_i = t % d_i, t = t / d_i for each dim in order, then the remaining t.
--     Signed division (jitkc's / and %): x and the dims must be >= 0. order = "rem_first" (default: the
--     remainder op is emitted before the quotient, the order hand-written kernels use) | "div_first".
--     dims may mix Lua numbers (folded to shifts / magic multiplies by LLVM) and device values.
--   conv_in(o, r, geo, extent): i = o * stride - pad + r * dil (Lua r: r * dil folds), ok = 0 <= i < extent.
--   conv_out(extent, k, geo) = (extent + 2 pad - dil (k - 1) - 1) / stride + 1 (Lua or device).
--   divisor(d): d a wave-uniform i32 device value (or Lua number), 1 <= d < 2^31. l = ceil(log2 d),
--     m = floor(2^32 (2^l - d) / d) + 1; x / d = (mulhi(m, x) + x) >> l for 0 <= x < 2^31 (Granlund-
--     Montgomery; CUTLASS FastDivmod). Setup costs one 64-bit division per kernel
--     (scalar); each use is a mul-hi, an add and a shift. A Lua-number divisor returns plain / and %
--     (LLVM already strength-reduces constants).
-- Targets: all (integer ops; llvm.ctlz for divisor setup).
-- Do not use when: x or d can be negative (signed div/rem round toward zero; use split's plain ops), or
-- x can reach 2^31 (the magic form needs mulhi(m, x) + x < 2^32).

local M = {}
M.VERSION = 1

function M.split(x, dims, opts)
  local div_first = opts and opts.order == "div_first"
  local out, t = {}, x
  for i, d in ipairs(dims) do
    if div_first then
      local q = t / d
      out[i] = t % d
      t = q
    else
      out[i] = t % d
      t = t / d
    end
  end
  out[#dims + 1] = t
  return out
end

function M.flatten(coords, dims)
  local n = #dims
  local v = coords[n + 1]
  for i = n, 1, -1 do v = v * dims[i] + coords[i] end
  return v
end

function M.conv_in(o, r, geo, extent)
  local i = o * (geo.stride or 1) - (geo.pad or 0) + r * (geo.dil or 1)
  local ok = nil
  if extent then ok = jitkc.and_(i:ge(0), i:lt(extent)) end
  return i, ok
end

-- The window origin o * stride - pad (taps add r * dil later, e.g. as a running cursor).
function M.conv_origin(o, geo) return o * (geo.stride or 1) - (geo.pad or 0) end

function M.conv_out(extent, k, geo)
  local stride, pad, dil = geo.stride or 1, geo.pad or 0, geo.dil or 1
  return (extent + (2 * pad - dil * (k - 1) - 1)) / stride + 1
end

local Div = {}
Div.__index = Div

function M.divisor(d)
  if type(d) == "number" then
    return setmetatable({const = d}, Div)
  end
  -- l = ceil(log2 d) = 32 - clz(d - 1) (d = 1: l = 0)
  local l = 32 - jitkc.intrinsic("llvm.ctlz.i32", "i32", d - 1, false)
  local d64 = d:ucast("i64")
  local one = jitkc.const("i64", 1)
  local m = jitkc.udiv((one << 32) * ((one << l:ucast("i64")) - d64), d64) + 1
  return setmetatable({d = d, l = l, m = m:cast("i32")}, Div)
end

local function mulhi(a, b) return (jitkc.ushr(a:ucast("i64") * b:ucast("i64"), jitkc.const("i64", 32))):cast("i32") end

function Div:div(x)
  if self.const then return x / self.const end
  return jitkc.ushr(mulhi(self.m, x) + x, self.l)
end
function Div:rem(x)
  if self.const then return x % self.const end
  return x - self:div(x) * self.d
end
function Div:divrem(x)
  if self.const then return x / self.const, x % self.const end
  local q = self:div(x)
  return q, x - q * self.d
end

return M
