-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.block.rows: row-wise workgroup blocks: strided row sums, statistics, normalized stores (L4).
--
--   local rows = jitkc.import("std.block.rows")
--   local RED = {threads = NT, tid = tid, strategy = knob.reduce}          -- std.reduce options
--   local sc = rows.scratch(RED, 2)              -- LDS for 2 sums, at kernel top level, before any code
--   local s = rows.sums(cols, NT, tid, 2, function(c) return {v(c), v(c) * v(c)} end, RED, sc)
--   local st = rows.stats(cols, NT, tid, load, "meanvar", RED, sc)   -- {mean, var, rstd(eps)} / "rms" / "amax"
--   rows.store(cols, NT, tid, function(c) return y_of(c) end, {ptr = y, base = row * cols, dtype = "f16",
--              hook = "y", coords = function(c) return {row = row, col = c} end})
--   local need = rows.lds_need(RED, 2)           -- {elem = "f32", count, phase} for a std.lds arena
--
-- Semantics:
--   sums: each thread accumulates f(c) for c = tid, tid + NT, ... < cols (a device loop, column order),
--   then std.reduce.block_n combines the n values (strategy and its order are the reduce contract).
--   stats "meanvar": mean = s / cols, var = max(ss / cols - mean^2, 0) (one pass; for ill-conditioned
--   rows use std.welford); "rms": ms = ss / cols; "amax": max |v| (identity 0).
--   store: y = f(c) in f32 -> optional fusion hook (coords(c), valid) -> converted to dtype.
-- Hook contract: every element value a block produces passes jitkc.epilogue(hook, v, coords, valid)
-- when opts.hook is given; the kernel declares the hook (descriptor "fusion") with coords {row, col}.
-- Barrier contract: sums / stats emit the reduce strategy's barriers; scratch must be free on entry and
-- is free on exit (a later call may reuse it).
-- Evidence: the test kernels tests/kernels/rows_bwd (sums) and tests/kernels/rows_quant (the same pieces inline).
-- Targets: all (std.reduce). Do not use when: the row fits a register-resident path the kernel wants
-- to keep (load once, reduce, normalize from registers): use std.reduce on the kernel's own chunks.

local M = {}
M.VERSION = 1

local reduce = jitkc.import("std.reduce")

local function slots(RED)
  local WS = target.wave_size
  local NW = math.max(1, (RED.threads + WS - 1) // WS)
  if (RED.strategy or "wave0") == "tree" then return RED.threads end
  return NW
end

function M.lds_need(RED, n, phase)
  return {elem = "f32", count = slots(RED) * (n or 1), phase = phase or "main"}
end

-- n LDS arrays for block_n (allocate at kernel top level, before code that might move op ids).
function M.scratch(RED, n)
  local out = {}
  for i = 1, n do out[i] = jitkc.lds("f32", slots(RED)) end
  return out
end

function M.sums(cols, NT, tid, n, f, RED, scratch)
  local acc = {}
  for i = 1, n do acc[i] = jitkc.var("f32", 0.0) end
  jitkc.for_(tid, cols, NT, function(c)
    local v = f(c)
    for i = 1, n do acc[i]:set(acc[i]:get() + v[i]) end
  end)
  local vals = {}
  for i = 1, n do vals[i] = acc[i]:get() end
  local o = {}
  for _, k in ipairs({"threads", "tid", "strategy", "peer", "order", "barrier", "fast_math", "lane", "wave"}) do o[k] = RED[k] end
  o.scratch = scratch
  return reduce.block_n(vals, reduce.sum, o)
end

function M.stats(cols, NT, tid, load, kind, RED, scratch, eps)
  local inv_n = 1.0 / cols:cast("f32")
  if kind == "amax" then
    local a = jitkc.var("f32", 0.0)
    jitkc.for_(tid, cols, NT, function(c) a:set(jitkc.max(a:get(), jitkc.abs(load(c)))) end)
    local o = {threads = RED.threads, tid = RED.tid, strategy = RED.strategy, peer = RED.peer, scratch = scratch and {scratch[1]}}
    return {amax = reduce.block(a:get(), reduce.max, o)}
  end
  if kind == "rms" then
    local s = M.sums(cols, NT, tid, 1, function(c) local v = load(c); return {v * v} end, RED, scratch)
    local ms = s[1] * inv_n
    return {ms = ms, rstd = eps and jitkc.rsqrt(ms + eps) or nil}
  end
  if kind ~= "meanvar" then error("std.block.rows.stats: kind must be \"meanvar\", \"rms\" or \"amax\"") end
  local s = M.sums(cols, NT, tid, 2, function(c) local v = load(c); return {v, v * v} end, RED, scratch)
  local mean = s[1] * inv_n
  local var = jitkc.max(s[2] * inv_n - mean * mean, 0.0)
  return {mean = mean, var = var, rstd = eps and jitkc.rsqrt(var + eps) or nil}
end

function M.store(cols, NT, tid, f, p)
  jitkc.for_(tid, cols, NT, function(c)
    local y = f(c)
    if p.hook then y = jitkc.import("std.hook").epilogue(p.hook, y, p.coords(c), p.valid and p.valid(c) or nil) end
    p.ptr[p.base + c] = y:cast(p.dtype)
  end)
end

return M
