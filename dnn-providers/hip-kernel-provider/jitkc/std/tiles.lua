-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.tiles: work decomposition over workgroups: persistent tile loops, split-K and stream-K ranges (L3).
--
--   local tiles = jitkc.import("std.tiles")
--   local nwg = tiles.groups(0)                          -- workgroups in this dispatch (x): jitkc.num_groups
--   local nwg = tiles.grid_count()                       -- the same from the dispatch packet (std 1.0 form)
--   tiles.persistent(total, function(t) ... end)          -- t = block_id, block_id + nwg, ... < total
--   local k0, k1 = tiles.split_k(ks, splits, K, BK)        -- K slice of split ks (multiples of BK)
--   local r = tiles.stream_k(pid, nwg, num_tiles, iters_per_tile)   -- {first, last} global iterations
--   local tile, it0, it1 = tiles.stream_k_tile(r, iters_per_tile)   -- first tile of the range and its span
--
-- Semantics:
--   groups(d): jitkc.num_groups(d), the hidden_block_count kernel argument (no division; range [1, 2^31-1]).
--   grid_count(): dispatch packet grid_size_x / workgroup_size_x (llvm.amdgcn.dispatch.ptr, hsa_kernel_
--   dispatch_packet_t: workgroup_size_x u16 at byte 4, grid_size_x u32 at byte 12). Wave-uniform.
--   persistent: a device loop; the body must not keep device values across iterations except through
--   jitkc.var; persistent_carry(total, {init...}, fn) carries values as iter_args (fn(t, c...) -> c'...).
--   split_k: ceil((K / BK) / splits) K tiles per split; the last split may be shorter or empty (k0 >= k1).
--   stream_k: total = num_tiles * iters_per_tile iterations dealt evenly: workgroup pid gets
--   [pid * total / nwg, (pid + 1) * total / nwg) (64-bit products). Its partial tiles need a fixup:
--   deterministic two-pass (write per-range partials, a second launch sums a tile's partials in range
--   order) works everywhere; the single-pass fixup is std.xwg.last_block per tile (acq_rel counters).
-- Targets: all. Do not use when: tiles map 1:1 to workgroups (std.grid).

local M = {}
M.VERSION = 2

function M.grid_count()
  local dp = jitkc.intrinsic("llvm.amdgcn.dispatch.ptr", "ptr<i8,constant>")
  local wgx = dp:bitcast("ptr<i16,constant>")[2]:ucast("i32")
  local gx = dp:bitcast("ptr<i32,constant>")[3]
  return jitkc.udiv(gx, wgx)
end

function M.groups(d) return jitkc.num_groups(d or 0) end

-- Persistent loop with loop-carried values (jitkc.for_ iter_args): returns the values after the last tile.
function M.persistent_carry(total, inits, body, nwg)
  local n = nwg or M.groups(0)
  return jitkc.for_(jitkc.block_id(0), total, n, inits, body)
end

function M.persistent(total, body, nwg)
  local n = nwg or M.grid_count()
  jitkc.for_(jitkc.block_id(0), total, n, body)
end

function M.split_k(ks, splits, K, BK)
  local kt = K / BK
  local per = (kt + (splits - 1)) / splits
  local k0 = ks * per * BK
  local k1 = jitkc.min((ks + 1) * per, kt) * BK
  return k0, k1
end

function M.stream_k(pid, nwg, num_tiles, iters_per_tile)
  local total = num_tiles:cast("i64") * iters_per_tile
  local first = (pid:cast("i64") * total / nwg:cast("i64")):cast("i32")
  local last = ((pid + 1):cast("i64") * total / nwg:cast("i64")):cast("i32")
  return {first = first, last = last}
end

-- The tile containing global iteration r.first, and that tile's iteration span inside the range.
function M.stream_k_tile(r, iters_per_tile)
  local tile = r.first / iters_per_tile
  local it0 = r.first - tile * iters_per_tile
  local it1 = jitkc.min(r.last - tile * iters_per_tile, iters_per_tile)
  return tile, it0, it1
end

return M
