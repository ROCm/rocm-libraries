-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.grid: workgroup -> tile mapping: grouped raster, XCD remap, split-K / batch decode (L1).
--
--   local grid = jitkc.import("std.grid")
--   local pid = jitkc.block_id(0)
--   pid = grid.xcd_remap(pid, tilesM * tilesN, knob.xcd)   -- each XCD gets a contiguous run of tiles
--   local m0, n0 = grid.grouped(pid, {tiles_m = tilesM, tiles_n = tilesN, group_m = 8, bm = BM, bn = BN})
--   local tm, tn = grid.grouped(pid, {tiles_m = tilesM, tiles_n = tilesN, group_m = 8})  -- tile indices
--   local tile, ks = grid.split(pid, splits)              -- split-K: (tile id, K slice) of a 1-D grid
--
-- Semantics:
--   xcd_remap(pid, G, xcds): the hardware deals consecutive workgroup ids round-robin to `xcds` XCDs;
--     pid' = (pid % xcds) * (G / xcds) + pid / xcds gives XCD x the ids [x G/xcds, (x+1) G/xcds).
--     Needs G % xcds == 0 (put it in the descriptor's applicability). xcds == 1 (jkl): pid unchanged,
--     no code. The XCD count of a target: std.target facts().xcds (8 on gfx942 / gfx950).
--   grouped(pid, p): groups of group_m tile-rows are walked column-major, so the tiles in flight share
--     A rows and B columns in L2: first = (pid / (tiles_n group_m)) group_m, size = min(tiles_m - first,
--     group_m), in = pid % (tiles_n group_m); tm = first + in % size, tn = in / size. With bm / bn it
--     returns element origins tm * bm, tn * bn (in the order a hand-written raster computes them).
--   split(pid, s): (pid / s, pid % s).
-- Targets: all (integer ops). The XCD remap pays on gfx942 (+7..12% at 4096^3, kb/gpu/gfx942.md); on
-- gfx950 a grouped raster already gives each XCD a compact block (no measurable change).
-- Do not use when: the grid is 2-D / 3-D by design (block_id(1), block_id(2) already index the tiles).

local M = {}
M.VERSION = 1

function M.xcd_remap(pid, G, xcds)
  if type(xcds) == "number" and xcds <= 1 then return pid end
  local r = pid % xcds                       -- emitted first (the hand-written order; the binary depends on it)
  local per = (type(G) == "number" and type(xcds) == "number") and G // xcds or G / xcds
  return r * per + pid / xcds
end

function M.grouped(pid, p)
  local GM = p.group_m or 1
  local per_group = p.tiles_n * GM
  local first = (pid / per_group) * GM
  local size = jitkc.min(p.tiles_m - first, GM)
  local in_group = pid % per_group
  if p.bm then
    local m0 = (first + in_group % size) * p.bm
    local n0 = (in_group / size) * p.bn
    return m0, n0
  end
  return first + in_group % size, in_group / size
end

function M.split(pid, s) return pid / s, pid % s end

return M
