-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.scan: prefix sums (and any associative op) over lanes, waves and a workgroup (L2).
--
--   local scan = jitkc.import("std.scan")
--   local inc = scan.wave(x, scan.sum)                        -- inclusive prefix over the wave
--   local exc = scan.wave(x, scan.sum, {exclusive = true})    -- exclusive (lane 0 gets identity 0)
--   local p, total = scan.block(x, scan.sum, {threads = NT, tid = tid})   -- workgroup prefix + total
--
-- Semantics: Hillis-Steele over the wave: for d = 1, 2, 4, ...: x = lane >= d ? op(lane - d's x, x) : x,
-- so lane i holds op(x_0, ..., x_i) with the left operand the earlier lanes (non-commutative ops keep
-- order). Lane moves are ds_bpermute (any target, any 32-bit type). block: wave scans, wave totals
-- through LDS (one barrier), then each wave adds the totals of the waves before it in index order.
-- Exclusive form: the inclusive result of lane - 1 (identity for lane 0; opts.identity, default 0).
-- Barrier contract (block): entry: scratch not in use; exit: scratch free; one jitkc.barrier().
-- Targets: all (wave32 and wave64). Do not use when: a single total is wanted (std.reduce is cheaper).

local M = {}
M.VERSION = 1

function M.sum(a, b) return a + b end
M.max = function(a, b) return jitkc.max(a, b) end

local function from(x, src)
  local xi = x:type() == "i32" and x or x:bitcast("i32")
  local r = jitkc.intrinsic("llvm.amdgcn.ds.bpermute", "i32", src * 4, xi)
  if x:type() == "i32" then return r end
  return r:bitcast(x:type())
end

function M.wave(x, op, opts)
  local o = opts or {}
  local WS = target.wave_size
  local lane = o.lane or (jitkc.thread_id(0) % WS)
  local d = 1
  while d < WS do
    local y = from(x, jitkc.max(lane - d, 0))
    x = jitkc.select(lane:ge(d), op(y, x), x)
    d = d * 2
  end
  if o.exclusive then
    local id = o.identity or 0
    local prev = from(x, jitkc.max(lane - 1, 0))
    local idv = type(id) == "number" and jitkc.const(x:type(), id) or id
    return jitkc.select(lane:ge(1), prev, idv)
  end
  return x
end

-- Workgroup inclusive (or exclusive) prefix; returns (prefix, total). opts: threads (required), tid,
-- scratch (LDS array of the waves' totals), exclusive, identity, barrier.
function M.block(x, op, opts)
  local o = opts
  local WS = target.wave_size
  local NT = assert(o.threads, "std.scan.block: opts.threads (workgroup size) is required")
  local NW = math.max(1, (NT + WS - 1) // WS)
  local tid = o.tid or jitkc.thread_id(0)
  local tot = o.scratch or jitkc.lds(x:type(), NW)
  local lane, wave = tid % WS, tid / WS
  local inc = M.wave(x, op, {lane = lane})
  if NW == 1 then
    local total = from(inc, jitkc.const("i32", WS - 1))
    if o.exclusive then return M.wave(x, op, {lane = lane, exclusive = true, identity = o.identity}), total end
    return inc, total
  end
  jitkc.if_(lane:eq(WS - 1), function() tot[wave] = inc end)
  if o.barrier then jitkc.barrier(o.barrier) else jitkc.barrier() end
  local total = tot[0]
  for w = 1, NW - 1 do total = op(total, tot[w]) end
  -- pre = op(totals of waves 0 .. wave-1), in index order (waves > 0)
  local pre, acc = inc, nil
  for w = 0, NW - 2 do
    acc = acc and op(acc, tot[w]) or tot[w]
    pre = jitkc.select(wave:gt(w), acc, pre)
  end
  local res = jitkc.select(wave:gt(0), op(pre, inc), inc)
  if o.exclusive then
    local id = o.identity or 0
    local idv = type(id) == "number" and jitkc.const(x:type(), id) or id
    local prev = from(res, jitkc.max(lane - 1, 0))
    -- lane 0 of a wave: the waves before it (identity for wave 0); else the previous lane's inclusive value
    res = jitkc.select(lane:ge(1), prev, jitkc.select(wave:gt(0), pre, idv))
  end
  return res, total
end

return M
