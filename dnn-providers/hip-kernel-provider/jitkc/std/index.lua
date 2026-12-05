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
--   local D64 = index.divisor64(Q)        -- the same for i64 dividends (a 64-bit flat index < 2^63)
--   local q64, r64 = D64:divrem(t64)      -- t64 / Q and t64 % Q: four 32x32 products, no 64-bit division
--   local Dh = index.divisor64_from(jitkc.let("q_m"), jitkc.let("q_l"), Q)   -- magic numbers from the host
--
-- Semantics:
--   split(x, dims [, {order}]): c_i = t % d_i, t = t / d_i for each dim in order, then the remaining t.
--     Signed division (jitkc's / and %): x and the dims must be >= 0. order = "rem_first" (default: the
--     remainder op is emitted before the quotient, the order hand-written kernels use) | "div_first".
--     dims may mix jkl numbers (folded to shifts / magic multiplies by LLVM) and device values.
--   conv_in(o, r, geo, extent): i = o * stride - pad + r * dil (jkl r: r * dil folds), ok = 0 <= i < extent.
--   conv_out(extent, k, geo) = (extent + 2 pad - dil (k - 1) - 1) / stride + 1 (jkl or device).
--   divisor(d): d a wave-uniform i32 device value (or jkl number), 1 <= d < 2^31. l = ceil(log2 d),
--     m = floor(2^32 (2^l - d) / d) + 1; x / d = (mulhi(m, x) + x) >> l for 0 <= x < 2^31 (Granlund-
--     Montgomery; CUTLASS FastDivmod). Setup costs one 64-bit division per kernel
--     (scalar); each use is a mul-hi, an add and a shift. A jkl-number divisor returns plain / and %
--     (LLVM already strength-reduces constants).
--   divisor64(d): d an i32 or i64 wave-uniform device value (or jkl number), 1 <= d < 2^32; dividends i64,
--     0 <= x < 2^63. m = floor(2^64 (2^l - d) / d) + 1 (64-bit), x / d = (mulhi64(m, x) + x) >> l. Setup: two
--     64-bit divisions per kernel (scalar); each use: four 32x32 -> 64 products, adds and a shift.
-- Targets: all (integer ops; llvm.ctlz for divisor setup).
-- Do not use when: x or d can be negative (signed div/rem round toward zero; use split's plain ops), or
-- x can reach 2^31 with divisor (the magic form needs mulhi(m, x) + x < 2^32: use divisor64), or x can reach
-- 2^63 or d 2^32 with divisor64.

local M = {}
M.VERSION = 3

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

-- mulhi(m, x) + x is an unsigned sum below 2^32 that can pass 2^31: nuw, not the default nsw (an i32 nsw
-- add there would be poison).
function Div:div(x)
  if self.const then return x / self.const end
  return jitkc.ushr(jitkc.ir_flags("nuw", function() return mulhi(self.m, x) + x end), self.l)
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

-- 64-bit dividends. d: an i32 or i64 wave-uniform device value (or jkl number), 1 <= d < 2^32; x: i64,
-- 0 <= x < 2^63. l = ceil(log2 d) (0 <= l <= 32), m = floor(2^64 (2^l - d) / d) + 1 (a 64-bit value: 2^l - d < d),
-- x / d = (mulhi64(m, x) + x) >> l, exact for every such x: mulhi64(m, x) <= x < 2^63, so the sum stays below
-- 2^64. Setup (once per kernel, scalar): ctlz and two 64-bit divisions (the 128-by-64 quotient as two 32-bit
-- long-division steps; both partial dividends fit in 64 bits because 2^l - d < d < 2^32). Each use: the 64x64
-- high product from four 32x32 products, an add and a shift, instead of a 64-bit division (~40 instructions
-- against several hundred).
local Div64 = {}
Div64.__index = Div64

local function u64(v) return v:ucast("i64") end
local function lo32(v) return v & jitkc.const("i64", 0xFFFFFFFF) end
local function hi32(v) return jitkc.ushr(v, jitkc.const("i64", 32)) end

-- The high 64 bits of the 128-bit product of two u64 values (four 32x32 -> 64 products; no carry is lost).
-- u64 arithmetic: the products and sums pass 2^63, so it wraps (jitkc.ir_flags("wrap"), not the default nsw).
local function mulhi64(a, b)
  return jitkc.ir_flags("wrap", function()
    local al, ah, bl, bh = lo32(a), hi32(a), lo32(b), hi32(b)
    local t = al * bl
    local u = ah * bl + hi32(t)
    local v = al * bh + lo32(u)
    return ah * bh + hi32(u) + hi32(v)
  end)
end

-- Magic numbers computed by the host, as kernel lets (descriptor "let": {name: {"expr", "kernel"}}), so a
-- kernel does no division at all: the in-kernel setup of divisor / divisor64 costs one / two 64-bit
-- divisions per workgroup, which dominates a kernel whose workgroups do little work. The descriptor
-- expression language computes them:
--   divisor_from(mb, l, d):   l = udiv_shift(d) (an i32 let), mb = udiv_magic32(d) (an i32 let; d < 2^31)
--   divisor64_from(mb, l, d): l = udiv_shift(d), mb = udiv_magic64(d) (an i64 let; d < 2^32)
-- mb is the magic number m biased by -2^31 (-2^63), so it fits a signed let; the constructor adds the bias
-- back with a wrapping add. The same values from plain arithmetic, for d < 2^31: l = d == 1 ? 0 :
-- log2(d - 1) + 1; mb32 = 4294967296 * (pow2(l) - d) / d + 1 - 2147483648; mb64 = (qh - 2147483648) *
-- 4294967296 + ql + 1 with qh = 4294967296 * (pow2(l) - d) / d, ql = (4294967296 * (pow2(l) - d) % d) *
-- 4294967296 / d.
-- The bias is removed with a wrapping add (jitkc.ir_flags("wrap")): mb + -2^31 overflows for every mb < 0.
function M.divisor_from(mb, l, d)
  local m = jitkc.ir_flags("wrap", function() return mb + jitkc.const("i32", -2147483648) end)
  return setmetatable({d = d, l = l, m = m}, Div)
end

function M.divisor64_from(mb, l, d)
  local m = jitkc.ir_flags("wrap", function() return mb + jitkc.const("i64", math.mininteger) end)
  return setmetatable({d = d, l = l, m = m}, Div64)
end

function M.divisor64(d)
  if type(d) == "number" then
    return setmetatable({const = d}, Div64)
  end
  -- u64 arithmetic (r0, qh * d64 and m pass 2^63): wrapping, not the default nsw.
  return jitkc.ir_flags("wrap", function()
    local d64 = (d:type() == "i64") and d or u64(d)
    local one = jitkc.const("i64", 1)
    -- l = ceil(log2 d) = 64 - clz(d - 1) (d = 1: l = 0)
    local l = jitkc.const("i64", 64) - jitkc.intrinsic("llvm.ctlz.i64", "i64", d64 - 1, false)
    local a = (one << l) - d64                      -- 2^l - d, < d
    local r0 = a << 32
    local qh = jitkc.udiv(r0, d64)
    local r1 = (r0 - qh * d64) << 32
    local ql = jitkc.udiv(r1, d64)
    local m = (qh << 32) + ql + 1
    return setmetatable({d = d64, l = l, m = m}, Div64)
  end)
end

local function wide(v) return (v:type() == "i64") and v or u64(v) end

-- mulhi64(m, x) + x: an unsigned sum below 2^64 that can pass 2^63 (nuw, not the default nsw).
function Div64:div(x)
  if self.const then return x / self.const end
  return jitkc.ushr(jitkc.ir_flags("nuw", function() return mulhi64(self.m, x) + x end), wide(self.l))
end
function Div64:rem(x)
  if self.const then return x % self.const end
  return x - self:div(x) * wide(self.d)
end
function Div64:divrem(x)
  if self.const then return x / self.const, x % self.const end
  local q = self:div(x)
  return q, x - q * wide(self.d)
end

return M
