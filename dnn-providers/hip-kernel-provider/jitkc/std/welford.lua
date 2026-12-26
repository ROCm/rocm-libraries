-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.welford: streaming mean / variance (Welford) with lane, wave and workgroup merges (L2).
--
--   local welford = jitkc.import("std.welford")
--   local st = welford.init()                       -- {n, mean, m2} (f32 device values)
--   st = welford.push(st, x)                        -- one sample
--   st = welford.wave(st, {peer = "auto"})          -- every lane: the wave's state
--   st = welford.block(st, {threads = NT, tid = tid})   -- every thread: the workgroup's state
--   local mean, var = welford.finish(st)            -- population variance m2 / n (0 for n = 0)
--   local st2 = welford.from_sums(n, s, ss)         -- from count, sum, sum of squares (two-pass form)
--
-- Semantics: push: n' = n + 1, d = x - mean, mean' = mean + d / n', m2' = m2 + d (x - mean').
-- merge(a, b) (Chan et al.): n = na + nb, d = mb - ma, mean = ma + d nb / n, m2 = m2a + m2b + d^2 na nb / n;
-- an empty side (n = 0) returns the other unchanged (no 0/0). The merge order is the butterfly's
-- (lane ^ lanes/2 ... lane ^ 1, std.reduce order "down"), then waves in index order: deterministic,
-- and part of the contract. Counts are f32 (exact to 2^24 samples per lane).
-- Barrier contract (block): entry: scratch not in use; exit: scratch free; result in registers.
-- Allocates 3 * waves f32 of LDS before emitting code (or takes opts.scratch = {n, mean, m2}).
-- Targets: all (wave32 and wave64; the peer moves of std.reduce).
-- Do not use when: inputs are bounded and fp32 sums suffice (sum / sum-of-squares with std.reduce is
-- cheaper: one reduction of two values), or more than 2^24 samples merge per lane.

local M = {}
M.VERSION = 1

local reduce = jitkc.import("std.reduce")

function M.init()
  local z = jitkc.const("f32", 0.0)
  return {n = z, mean = z, m2 = z}
end

function M.push(st, x)
  local n = st.n + 1.0
  local d = x - st.mean
  local mean = st.mean + d / n
  return {n = n, mean = mean, m2 = st.m2 + d * (x - mean)}
end

function M.merge(a, b)
  local n = a.n + b.n
  local nz = n:gt(0.0)
  local safe = jitkc.select(nz, n, jitkc.const("f32", 1.0))
  local d = b.mean - a.mean
  local fb = b.n / safe
  local mean = a.mean + d * fb
  local m2 = a.m2 + b.m2 + d * d * a.n * fb
  return {n = n, mean = jitkc.select(nz, mean, a.mean), m2 = jitkc.select(nz, m2, a.m2)}
end

function M.from_sums(n, s, ss)
  local nz = n:gt(0.0)
  local safe = jitkc.select(nz, n, jitkc.const("f32", 1.0))
  local mean = s / safe
  return {n = n, mean = jitkc.select(nz, mean, 0.0), m2 = jitkc.select(nz, jitkc.max(ss - s * mean, 0.0), 0.0)}
end

-- Butterfly merge over groups of opts.lanes lanes (default the wave); opts: peer, lanes, lane.
function M.wave(st, opts)
  local o = opts or {}
  local lanes = o.lanes or target.wave_size
  local m = lanes // 2
  while m >= 1 do
    local other = {n = reduce.peer(st.n, m, o), mean = reduce.peer(st.mean, m, o), m2 = reduce.peer(st.m2, m, o)}
    st = M.merge(st, other)
    m = m // 2
  end
  return st
end

-- Workgroup merge: waves, then wave 0's lanes merge the per-wave states in order, broadcast via LDS.
-- opts: threads (required), tid, lane, wave, scratch = {n, mean, m2}, barrier, peer.
function M.block(st, opts)
  local o = opts
  local WS = target.wave_size
  local NT = assert(o.threads, "std.welford.block: opts.threads (workgroup size) is required")
  local NW = math.max(1, (NT + WS - 1) // WS)
  local tid = o.tid or jitkc.thread_id(0)
  local sc = o.scratch or {jitkc.lds("f32", NW), jitkc.lds("f32", NW), jitkc.lds("f32", NW)}
  local lane = o.lane or (tid % WS)
  local wave = o.wave or (tid // WS)
  st = M.wave(st, {peer = o.peer, lane = lane})
  if NW == 1 then return st end
  local function bar() if o.barrier then jitkc.barrier(o.barrier) else jitkc.barrier() end end
  jitkc.if_(lane:eq(0), function()
    sc[1][wave] = st.n; sc[2][wave] = st.mean; sc[3][wave] = st.m2
  end)
  bar()
  local acc = {n = sc[1][0], mean = sc[2][0], m2 = sc[3][0]}
  for w = 1, NW - 1 do acc = M.merge(acc, {n = sc[1][w], mean = sc[2][w], m2 = sc[3][w]}) end
  return acc
end

function M.finish(st)
  local nz = st.n:gt(0.0)
  local var = jitkc.select(nz, st.m2 / jitkc.select(nz, st.n, jitkc.const("f32", 1.0)), 0.0)
  return st.mean, var
end

return M
