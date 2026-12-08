-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.types: compile-time helpers for jitkc type strings (pure jkl, emit no device code).
--
--   local types = jitkc.import("std.types")
--   local e, n = types.parts("vec<f16,8>")      -- "f16", 8   (scalars: "f32", nil)
--   types.vec("f32", 4)                         -- "vec<f32,4>"  (n == nil or 1 -> "f32")
--   types.bytes("vec<bf16,8>")                  -- 16
--   types.const(v, 0.5)                         -- a constant (splatted for vectors) of v's type
--   types.mangle("vec<f16,8>")                  -- "v8f16" (LLVM overload suffix)
--
-- Plain string ops: jkl's pattern functions are not in the kernel sandbox.
-- Targets: all. Do not use for: device values' contents (this module only reads type strings).

local M = {}
M.VERSION = 1

local BITS = {i1 = 1, i8 = 8, i16 = 16, i32 = 32, i64 = 64, f16 = 16, bf16 = 16, f32 = 32, f64 = 64}

-- "vec<f16,8>" -> "f16", 8; scalar "f32" -> "f32", nil.
function M.parts(t)
  if t:sub(1, 4) ~= "vec<" or t:sub(-1) ~= ">" then return t, nil end
  local body = t:sub(5, -2)
  for i = 1, #body do
    if body:sub(i, i) == "," then return body:sub(1, i - 1), tonumber(body:sub(i + 1)) end
  end
  error("std.types.parts: malformed type '" .. t .. "'")
end

function M.elem(t) return (M.parts(t)) end
function M.lanes(t) local _, n = M.parts(t); return n end

function M.vec(e, n)
  if n == nil or n == 1 then return e end
  return "vec<" .. e .. "," .. n .. ">"
end

function M.bits(t)
  local e, n = M.parts(t)
  local b = BITS[e]
  if not b then error("std.types.bits: not a scalar or vector type '" .. t .. "'") end
  return b * (n or 1)
end
function M.bytes(t) return M.bits(t) // 8 end

function M.is_float(t) local e = M.parts(t); return e == "f16" or e == "bf16" or e == "f32" or e == "f64" end

-- A constant of v's type (a vector type splats it).
function M.const(v, x)
  local e, n = M.parts(type(v) == "string" and v or v:type())
  local k = jitkc.const(e, x)
  if n then return jitkc.splat(k, n) end
  return k
end

-- LLVM overload suffix: "i32" -> "i32", "vec<f16,8>" -> "v8f16".
function M.mangle(t)
  local e, n = M.parts(t)
  if n then return "v" .. n .. e end
  return t
end

return M
