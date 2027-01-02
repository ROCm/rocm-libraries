-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.xwg: reductions across workgroups (L2): deterministic two-pass partials, single-pass last-block,
-- atomics.
--
--   local xwg = jitkc.import("std.xwg")
--   -- pass 1 (every workgroup): its block-reduced value -> workspace slot
--   xwg.store_partial(ws, slot, v, tid)                      -- thread 0 writes ws[slot] = v
--   -- pass 2 (a second launch; one workgroup per output): reduce `count` partials in slot order
--   local tot = xwg.reduce_partials(ws, base, count, reduce.sum, {threads = NT, tid = tid})
--   -- single pass: the last workgroup to finish reduces every partial (deterministic order)
--   xwg.last_block{ws = ws, counter = cnt, slot = jitkc.block_id(0), value = v, groups = jitkc.num_groups(0), tid = tid,
--                  body = function() ... xwg.reduce_partials(ws, 0, groups, reduce.sum, {...}) ... end}
--   -- single pass, order-nondeterministic: relaxed agent-scope atomic accumulate / max / min
--   xwg.atomic_sum(ptr:at(i), v, tid)                        -- thread 0 adds v
--   xwg.atomic_max(amax_ptr, v, tid)                         -- thread 0: *amax = max(*amax, v) (fp8 scales)
--
-- Semantics:
--   Two-pass: each thread strides over the partials (i = tid, tid + NT, ...) accumulating in i order,
--   then std.reduce.block (opts.strategy, default "waves") combines threads. Same inputs -> same bits.
--   last_block: thread 0 stores the partial, then adds 1 to `counter` (acq_rel, agent scope: the partial is
--   released before the count, and the last adder acquires every other workgroup's partial). The workgroup
--   whose add returns groups - 1 runs `body` after an agent-scope acquire fence in every thread, then
--   resets the counter to 0 (so the next launch starts from 0). `counter` (i32, global) must be 0 before the
--   first launch. Deterministic when body reduces the partials in slot order (reduce_partials).
--   atomic_sum / atomic_max / atomic_min: jitkc.atomic (relaxed, agent scope, md no_fine_grained so f32
--   add / max use the hardware instruction where it exists): exact for integers and max / min, order-
--   dependent rounding for float sums.
-- Targets: all. VERIFIED(hw) last_block, atomic_max gfx1151 (tests/std/selftest/xwg.jitkc, one and several
-- workgroups through jitkc_test_mm's pattern). Do not use when: one workgroup covers the reduction (std.reduce.block).

local M = {}
M.VERSION = 2

local reduce = jitkc.import("std.reduce")

function M.store_partial(ws, slot, v, tid)
  local t = tid or jitkc.thread_id(0)
  jitkc.if_(t:eq(0), function() ws[slot] = v end)
end

function M.reduce_partials(ws, base, count, op, opts)
  local o = opts
  local NT = assert(o.threads, "std.xwg.reduce_partials: opts.threads is required")
  local tid = o.tid or jitkc.thread_id(0)
  local id = o.identity or 0.0
  local acc = jitkc.var("f32", id)
  jitkc.for_(tid, count, NT, function(i) acc:set(op(acc:get(), ws[base + i])) end)
  return reduce.block(acc:get(), op, {threads = NT, tid = tid, strategy = o.strategy or "waves", identity = id,
                                      peer = o.peer, barrier = o.barrier, scratch = o.scratch})
end

function M.atomic_sum(p, v, tid)
  local t = tid or jitkc.thread_id(0)
  jitkc.if_(t:eq(0), function() jitkc.atomic_add(p, v) end)
end

-- One single-pass cross-workgroup reduction step (see the header). p: ws, counter, slot, value, groups,
-- tid, body (runs in the last workgroup), scratch (optional ptr<i32,lds> of 1 element for the broadcast).
function M.last_block(p)
  local t = p.tid or jitkc.thread_id(0)
  local flag = p.scratch or jitkc.lds("i32", 1)
  jitkc.if_(t:eq(0), function()
    p.ws[p.slot] = p.value
    local n = jitkc.atomic("add", p.counter, 1, {order = "acq_rel", scope = "agent"})
    flag[0] = n:eq(p.groups - 1):ucast("i32")
  end)
  jitkc.barrier()
  jitkc.if_(flag[0]:ne(0), function()
    jitkc.fence("acquire", "agent")
    p.body()
    jitkc.if_(t:eq(0), function() p.counter:store(0, jitkc.const("i32", 0), {order = "relaxed", scope = "agent"}) end)
  end)
end

local function atomic_op(op, p, v, tid)
  local t = tid or jitkc.thread_id(0)
  jitkc.if_(t:eq(0), function() jitkc.atomic(op, p, v, {md = "no_fine_grained"}) end)
end
function M.atomic_max(p, v, tid) atomic_op("max", p, v, tid) end
function M.atomic_min(p, v, tid) atomic_op("min", p, v, tid) end

return M
