-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- convc.rows: the work walk the conv ports' bandwidth kernels share (strided copy, split reduce): a rank-6
-- logical index space [e0][e1][e2][e3][e4][e5] seen as rows = e0 e1 e2 e3 e4 rows of e5 elements, cut into
-- units of rows_per_unit rows by one row tile, grid-strided over the workgroups.
--
--   local rows = jitkc.import("convc.rows")
--   local w = rows.walk{extents = {e0, e1, e2, e3, e4, e5}, lanes = 256, lane = lane, per_lane = V * U}
--   w:each(function(coords, tile0, cl, tpr, live, row)  -- once per (unit, row) of this lane; coords {c0..c4}
--     ...                                          -- (i64); the row's tile starts at element tile0 (i64); this
--   end [, {all_lanes = true}])                    -- lane is cl (i32) of tpr lanes on the flat row `row`
--   With all_lanes, every lane of the workgroup runs the body for every unit (so it may hold barriers): live
--   (i1) says whether its row exists; without it the body runs only for existing rows and live is nil.
--
-- Semantics:
--   per_lane: the row elements one lane takes per unit (a jkl number). A row has cpr = ceil(e5 / per_lane)
--   lane chunks; tpr = min(lanes, 2^ceil(log2 cpr)) lanes share a row (a power of two, so a lane's row and its
--   place on the row are a shift and a mask), and lanes / tpr rows share a unit. A unit is (row group, row tile):
--   the row tile covers tpr * per_lane elements from tile0. Units are walked grid-strided from block_id(0) in
--   steps of num_groups(0); the unit decode is wave-uniform (scalar). each() runs the body for this lane's row
--   when the row exists; the body bounds the elements itself (tile0 + ... < e5).
--   Row coordinates: 32-bit magic divisors (std.index) while rows < 2^31, else 64-bit division. Every
--   coordinate and count is i64.
-- Targets: all.
-- Do not use when: the innermost extent is the only long one and lanes could each take one whole row (a
--   plain grid-strided flat walk is simpler).

local M = {}
M.VERSION = 1

local index = jitkc.import("std.index")

local W = {}
W.__index = W

function M.walk(p)
  local I64 = "i64"
  local e = p.extents
  assert(#e == 5, "convc.rows.walk: extents holds 6 values, e0 .. e5") -- 0-based: #e counts e[1] .. e[5]
  local lanes, per_lane = p.lanes, p.per_lane
  local self = setmetatable({}, W)
  self.e = e
  self.inner = e[5]
  self.rows = e[0] * e[1] * e[2] * e[3] * e[4]
  local cpr = (self.inner + (per_lane - 1)) / per_lane
  local c = jitkc.min(cpr, jitkc.const(I64, lanes)):trunc("i32")
  local lg = jitkc.select(c:le(1), jitkc.const("i32", 0),
                          32 - jitkc.intrinsic("llvm.ctlz.i32", "i32", c - 1, false))
  self.lg = lg
  self.tpr = jitkc.const("i32", 1) << lg
  self.rpu = jitkc.ushr(jitkc.const("i32", lanes), lg)
  self.lane = p.lane
  self.n_tiles = (cpr + (self.tpr - 1):cast(I64)) / self.tpr:cast(I64)
  self.n_groups = (self.rows + (self.rpu - 1):cast(I64)) / self.rpu:cast(I64)
  self.units = self.n_groups * self.n_tiles
  self.per_lane = per_lane
  self.fast = self.rows:lt(jitkc.const(I64, 2147483648))
  -- Divisors of 1 where unused (or where an extent is 0 and no unit runs): a divisor of 0 would divide by 0.
  local one = jitkc.const(I64, 1)
  self.div = {}
  for d = 1, 4 do
    self.div[d] = index.divisor(jitkc.select(self.fast, jitkc.max(e[d], one), one):trunc("i32"))
  end
  return self
end

-- The row's coordinates {c0, c1, c2, c3, c4} (i64), innermost divisor first.
function W:coords(row)
  local I64 = "i64"
  return jitkc.if_(self.fast, function()
    local t = row:trunc("i32")
    local out = {}
    for d = 4, 1, -1 do
      local q, r = self.div[d]:divrem(t)
      out[d] = r:cast(I64)
      t = q
    end
    return t:cast(I64), out[1], out[2], out[3], out[4]
  end, function()
    local t = row
    local out = {}
    for d = 4, 1, -1 do
      out[d] = t % self.e[d]
      t = t / self.e[d]
    end
    return t, out[1], out[2], out[3], out[4]
  end)
end

function W:each(body, opts)
  local I64 = "i64"
  local all_lanes = opts and opts.all_lanes
  local rl = jitkc.ushr(self.lane, self.lg)
  local cl = self.lane & (self.tpr - 1)
  local first = jitkc.block_id(0):cast(I64)
  local step = jitkc.num_groups(0):cast(I64)
  jitkc.for_(first, self.units, step, function(u)
    local g = u / self.n_tiles
    local t = u - g * self.n_tiles
    local row = g * self.rpu:cast(I64) + rl:cast(I64)
    local tile0 = t * self.tpr:cast(I64) * self.per_lane
    if all_lanes then
      -- Every lane runs the body (workgroup barriers inside it are reached by all); a lane past the last row
      -- gets the last row's coordinates and live = false.
      local live = row:lt(self.rows)
      local c0, c1, c2, c3, c4 = self:coords(jitkc.min(row, self.rows - 1))
      body({[0] = c0, c1, c2, c3, c4}, tile0, cl, self.tpr, live, row)
    else
      jitkc.if_(row:lt(self.rows), function()
        local c0, c1, c2, c3, c4 = self:coords(row)
        body({[0] = c0, c1, c2, c3, c4}, tile0, cl, self.tpr, nil, row)
      end)
    end
  end)
end

return M
