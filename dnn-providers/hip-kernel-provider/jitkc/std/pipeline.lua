-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.pipeline: software pipelining of a tiled K loop (prologue / steady state / drain).
--
--   local pipeline = jitkc.import("std.pipeline")
--   pipeline.kloop{
--     tiles   = K / BK,             -- device trip count; must be a multiple of depth (descriptor applicability)
--     depth   = knob.prefetch,      -- P >= 1: tile t + P is loaded while tile t is computed
--     load    = function(t) return regs end,    -- issue tile t's global loads; regs: any nest of jkl tables of device values
--     compute = function(t) end,                -- consume tile t from shared memory (LDS)
--     commit  = function(t, regs) end,          -- write tile t to shared memory after compute(t - 1), with its barriers
--     prime   = function(t, regs) end,          -- optional: the first write (tile 0); default commit
--     primed  = function() end,                 -- optional: after the prologue (e.g. jitkc.barrier("lds"))
--     issued  = function() end,                 -- optional: after each steady-state load (e.g. a sched fence)
--     last    = function(t) return cond end,    -- optional: the last tile's compute runs only where cond (device
--                                               -- bool) holds: a tile that only pads tiles up to a multiple of depth
--     schedule = H,                             -- optional: std.sched.hotloop result for one tile
--   }
--
-- Schedule (P = depth; "slot" = registers carried across device-loop iterations):
--   prologue:  prime(0, load(0)); slot[q] = load(q) for q = 1 .. P-1; primed()
--   steady:    for t = 0, tiles - P - 1, step P (device loop), unrolled P times at compile time:
--                for j = 0 .. P-1: r = load(t+j+P); issued(); compute(t+j);
--                                  commit(t+j+1, j < P-1 and slot[j+1] or r_0)
--                slot[q] = r_q for q = 1 .. P-1
--   drain:     for j = 0 .. P-1: compute(tiles-P+j); commit(tiles-P+j+1, slot[j+1]) except the last
--              (the last compute under jitkc.if_(last(tiles-1)) when given)
-- The steady loop is unrolled by P (modulo variable expansion), so an in-flight tile is never
-- copied between registers (a copy would wait on its load). Each tile is loaded once, P tiles
-- ahead of its compute, and written to LDS one tile ahead. Trip count tiles >= P is required.
-- schedule = H (std.sched.hotloop{...}: {pattern, fence}): each steady-state step (load, issued, compute,
-- commit of one tile) becomes one schedule region (jitkc.schedule) with H.pattern, so a step must be
-- straight-line code (no device if inside load / compute / commit). Absent: no hints, the same code as
-- without the option.
-- Targets: all (control flow only). VERIFIED(hw) gfx908 / gfx90a / gfx942 through tests/kernels/gemm_blocks
-- (jitkc_test_mfma); schedule regions through tests/kernels/gemm_sched (jitkc_test_gemm_sched).
--
-- Ping-pong (two wave groups take turns: one runs its memory stage while the other runs its MMA stage):
--   pipeline.pingpong{group = wave_id // half,   -- device i32, 0 or 1, wave-uniform
--                     steps = n,                 -- device or jkl trip count
--                     mem = function(t) end,     -- loads / LDS writes of step t
--                     math = function(t) return ... end,  -- straight-line MMA stage of step t (a schedule region)
--                     pattern = {{"mfma", 1}, {"ds_read", 2}}, reps = 4, prio = 1}
--   Group 1 starts one barrier late, so at every barrier pair one group is in mem() and the other in math();
--   math runs as a jitkc.schedule region with s_setprio `prio` around it (the MMA-stage wave wins issue);
--   group 0 ends with the extra barrier, so both groups pass the same number of barriers. mem and math
--   own their data hazards (the barriers are the only synchronization this adds).
-- Carries: kloop_carry{tiles, init = {...}, body = function(t, c...) return c'... end} is jitkc.for_ with
-- iter_args (deterministic phi order, the author's).
-- Do not use when: the loop carries more than staged tiles and no explicit carry fits: write the loop.

local M = {}
M.VERSION = 4

-- Keys of a table in a deterministic order (integers ascending, then strings sorted): jkl's
-- pairs() order for string keys varies between runs, and op order must not.
local function keys(t)
  local ks = {}
  for k in pairs(t) do ks[#ks + 1] = k end   -- sorted below
  table.sort(ks, function(a, b)
    if type(a) == type(b) then return a < b end
    return type(a) == "number"
  end)
  return ks
end

-- Register carry for a nest of device values: vars with the same structure.
function M.vars(regs)
  if type(regs) == "table" then
    local out = {}
    for _, k in ipairs(keys(regs)) do out[k] = M.vars(regs[k]) end
    return out
  end
  return jitkc.var(regs:type())
end
function M.set(vars, regs)
  if type(regs) == "table" then
    for _, k in ipairs(keys(regs)) do M.set(vars[k], regs[k]) end
  else
    vars:set(regs)
  end
end
function M.get(vars)
  if type(vars) == "table" then
    local out = {}
    for _, k in ipairs(keys(vars)) do out[k] = M.get(vars[k]) end
    return out
  end
  return vars:get()
end

function M.kloop(p)
  local P = p.depth or 1
  assert(P >= 1, "std.pipeline: depth must be >= 1")
  local prime = p.prime or p.commit
  -- Prologue.
  prime(0, p.load(0))
  local slots = {}
  for q = 1, P - 1 do
    local r = p.load(q)
    slots[q] = M.vars(r)
    M.set(slots[q], r)
  end
  if p.primed then p.primed() end
  -- Steady state.
  local S = p.schedule
  jitkc.for_(0, p.tiles - P, P, function(t)
    local cur = {}
    for q = 1, P - 1 do cur[q] = M.get(slots[q]) end
    local issued = {}
    for j = 0, P - 1 do
      local function step()
        issued[j] = p.load(t + j + P)
        if p.issued then p.issued() end
        p.compute(t + j)
        p.commit(t + j + 1, j + 1 <= P - 1 and cur[j + 1] or issued[0])
      end
      if S then jitkc.schedule(S.pattern, step, {fence = S.fence or false}) else step() end
    end
    for q = 1, P - 1 do M.set(slots[q], issued[q]) end
  end)
  -- Drain.
  local cur = {}
  for q = 1, P - 1 do cur[q] = M.get(slots[q]) end
  for j = 0, P - 1 do
    local tile = p.tiles - P + j
    if j == P - 1 and p.last then
      jitkc.if_(p.last(tile), function() p.compute(tile) end)
    else
      p.compute(tile)
    end
    if j < P - 1 then p.commit(tile + 1, cur[j + 1]) end
  end
end

function M.pingpong(p)
  local g = p.group
  local prio = p.prio or 1
  jitkc.if_(g:eq(1), function() jitkc.barrier() end)
  jitkc.for_(0, p.steps, 1, function(t)
    p.mem(t)
    jitkc.barrier()
    jitkc.setprio(prio)
    jitkc.schedule(p.pattern or {{"mfma", 1}}, function() return p.math(t) end, {reps = p.reps or 1})
    jitkc.setprio(0)
    jitkc.barrier()
  end)
  jitkc.if_(g:eq(0), function() jitkc.barrier() end)
end

function M.kloop_carry(p)
  return jitkc.for_(0, p.tiles, p.step or 1, p.init, p.body)
end

return M
