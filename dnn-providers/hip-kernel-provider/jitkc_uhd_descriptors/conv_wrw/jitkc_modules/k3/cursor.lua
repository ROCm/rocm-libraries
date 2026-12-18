-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.cursor: a step cursor (the original's K3Track): a step's coordinates, advanced one step at a time with compares
-- and selects instead of decoding every step index with divisions.
--
--   local cursor = jitkc.import("k3.cursor")
--   local adv = cursor.advancer({"m", "chunk", "rho", "od", "n"},          -- fastest first
--                               {m = function(c) return len_of(c.rho) end,  -- each field's extent (from the
--                                chunk = function() return chunks end, ...}) -- current coordinates)
--   local c1 = adv(c0)                                                     -- the next step's coordinates
--   local vars = cursor.vars(fields, c0)  /  cursor.get(fields, vars)  /  cursor.set(fields, vars, c)
--
-- The last field has no extent (it may pass its range: the step is then past the problem, as an index decode of a
-- step past the end gives). Fields are i32, wave-uniform.

local M = {}
local I32 = "i32"

function M.advancer(fields, limit)
  return function(c)
    local out, carry = {}, nil
    for idx, f in ipairs(fields) do
      local v = idx == 1 and c[f] + 1 or c[f] + carry:ucast(I32)
      if limit[f] then
        carry = v:ge(limit[f](c))
        v = jitkc.select(carry, jitkc.const(I32, 0), v)
      end
      out[f] = v
    end
    return out
  end
end

-- Loop-carried variables (a fixed field order keeps the IR deterministic).
function M.vars(fields, c)
  local v = {}
  for _, f in ipairs(fields) do v[f] = jitkc.var(I32, c[f]) end
  return v
end
function M.get(fields, vars)
  local c = {}
  for _, f in ipairs(fields) do c[f] = vars[f]:get() end
  return c
end
function M.set(fields, vars, c)
  for _, f in ipairs(fields) do vars[f]:set(c[f]) end
end

return M
