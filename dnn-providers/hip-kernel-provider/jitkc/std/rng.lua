-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.rng: counter-based random numbers.
--
--   local rng = jitkc.import("std.rng")
--   local w = rng.philox(seed, offset)            -- seed, offset i64 device values -> {w0, w1, w2, w3} i32
--   local w = rng.philox4x32(c0, c1, k0, k1)       -- counter words c0, c1 and key words k0, k1 (i32)
--
-- Philox4x32-10 with the Triton / AOTriton stream (counter = {lo(offset), hi(offset), 0, 0},
-- key = {lo(seed), hi(seed)}): the stream every FlyDSL / AOTriton attention kernel draws dropout from.
-- Words are u32 bit patterns held in i32 values (compare as signed, as those kernels do).
-- Targets: all (plain integer ops; the high product is an i64 multiply).
-- Do not use when: a cryptographic generator or cuRAND's XORWOW stream is required.

local M = {}
M.VERSION = 1

local function u32(x) return x >= 0x80000000 and x - 0x100000000 or x end
local A, B = 0xD2511F53, 0xCD9E8D57                  -- round multipliers
local KA, KB = u32(0x9E3779B9), u32(0xBB67AE85)      -- Weyl key increments
M.ROUND_A, M.ROUND_B, M.KEY_A, M.KEY_B = A, B, KA, KB

local function i32(x) return x:cast("i32") end
-- High 32 bits of the unsigned product of the constant c and the i32 x.
local function mulhi(c, x) return i32(jitkc.ushr((x:cast("i64") & 0xFFFFFFFF) * c, 32)) end

-- Ten rounds on counter (c0, c1, 0, 0) with key (k0, k1). Philox is arithmetic modulo 2^32 (the low
-- products and the Weyl key steps wrap; the u32 x u32 high product passes 2^63 as an i64), so the
-- rounds run under jitkc.ir_flags("wrap"): the default nsw would make every such overflow poison.
function M.philox4x32(c0, c1, k0, k1)
  return jitkc.ir_flags("wrap", function()
    local c2, c3 = jitkc.const("i32", 0), jitkc.const("i32", 0)
    for _ = 1, 10 do
      local p0, p2 = c0, c2
      c0 = mulhi(B, p2) ~ c1 ~ k0
      c2 = mulhi(A, p0) ~ c3 ~ k1
      c1 = p2 * u32(B)
      c3 = p0 * u32(A)
      k0 = k0 + KA
      k1 = k1 + KB
    end
    return {c0, c1, c2, c3}
  end)
end

-- 64-bit seed and counter offset (i64 device values), split into words.
function M.philox(seed, off)
  local c0, c1 = i32(off), i32(jitkc.ushr(off, 32))
  local k0, k1 = i32(seed), i32(jitkc.ushr(seed, 32))
  return M.philox4x32(c0, c1, k0, k1)
end

return M
