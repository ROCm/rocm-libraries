-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- Shared helpers of the std self-test kernels (tests/std/selftest; not part of std).
--   local U = jitkc.import("stest.util").new(got, want, NT, tid)
--   U:put(slot, got_value, want_value)          -- both device values (any 32-bit or smaller scalar)
--   U:put_near(slot, g, w, tol)                 -- f32, |g - w| <= tol * max(1, |w|)
--   U:put_close(slot, g, w, ulps)               -- f32 within ulps (new(..., tol) required)
--   local ref = U:lds_all(v)                    -- every thread's v in an LDS array (reference paths)
local M = {}
local S = {}
S.__index = S

function M.new(got, want, nt, tid, tol)
  return setmetatable({got = got, want = want, nt = nt, tid = tid, tol = tol}, S)
end

local function bits(v)
  local t = v:type()
  if t == "i32" then return v end
  if t == "f32" then return v:bitcast("i32") end
  if t == "i1" then return v:ucast("i32") end
  if t == "f16" or t == "bf16" then return v:bitcast("i16"):ucast("i32") end
  if t == "i8" or t == "i16" then return v:cast("i32") end
  if t == "i64" then return v:cast("i32") end
  error("stest.util: cannot store type " .. t)
end
M.bits = bits

function S:put(slot, g, w)
  local i = self.tid + slot * self.nt
  self.got[i] = bits(g)
  self.want[i] = bits(w)
end

-- f32: passes when |g - w| <= tol * max(1, |w|) (the reference slot then holds g); else shows w.
function S:put_near(slot, g, w, tol)
  local close = jitkc.abs(g - w):le(jitkc.max(jitkc.abs(w), 1.0) * tol)
  self:put(slot, g, jitkc.select(close, g, w))
end

-- f32 results within `ulps` (jkl integer) of the reference.
function S:put_close(slot, g, w, ulps)
  assert(self.tol, "stest.util: pass the tol param to new() for put_close")
  self:put(slot, g, w)
  self.tol[self.tid + slot * self.nt] = ulps
end

return M
