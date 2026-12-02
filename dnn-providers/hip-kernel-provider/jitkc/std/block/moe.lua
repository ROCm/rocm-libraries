-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.block.moe: mixture-of-experts pieces: top-k routing, gathered rows, weighted scatter-add (L4).
--
--   local moe = jitkc.import("std.block.moe")
--   local r = moe.topk(logits, 2, {softmax = true})   -- logits: jkl list (E f32, one token per thread)
--   -- r.ids[i] (i32 expert), r.w[i] (f32 weight, renormalized over the k picks when softmax = true)
--   local row = moe.gather_row(x, tok, H)              -- ptr to token tok's row of x (row stride H)
--   moe.scatter_add(y, tok, H, col, v, r.w[i])         -- y[tok, col] += w * v (relaxed f32 atomic)
--
-- Semantics: topk picks by repeated argmax (ties: lowest expert id), so the order is the descending
-- logit order; softmax = true weights exp(l - max) / sum over the k picks (the "top-k then softmax"
-- routing; for softmax-then-top-k pass softmax = "full"). gather_row is a plain address computation
-- (an index tensor read with an ordinary load). scatter_add uses jitkc.atomic_add (monotonic, agent
-- scope): the combine order across experts is not deterministic; a deterministic combine writes per-
-- (token, k) rows and sums them in a second pass (std.xwg).
-- Device-side problem tables: moe.entry(tbl, i, {range = {lo, hi}}) loads tbl[i] with a range fact and makes it
-- wave-uniform (jitkc.uniform), so a buffer resource or pointer built from it stays in SGPRs (grouped GEMM over
-- an expert table). moe.count(counts, expert) adds 1 to counts[expert] (relaxed agent-scope atomic) and
-- returns the slot index: the counting step of an align / sort-by-expert pass.
-- Not here yet (std work; the compiler features exist): the full align / sort pass, the
-- grouped GEMM block, and the fused gate/up GEMM -> SiLU-and-mul -> down chain.
-- Hook contract: scatter_add takes opts.hook = name: jitkc.epilogue(hook, v, {token, col}) before weighting.
-- Targets: all (f32 global atomic add: every jitkc target). Do not use when: E > 64 per thread (registers).

local M = {}
M.VERSION = 2

local smath = jitkc.import("std.math")

function M.topk(logits, k, opts)
  local o = opts or {}
  local E = #logits
  if k > E then error("std.block.moe.topk: k > number of experts") end
  local vals = {}
  if o.softmax == "full" then
    local m = logits[1]
    for e = 2, E do m = jitkc.max(m, logits[e]) end
    local s = jitkc.const("f32", 0.0)
    local ex = {}
    for e = 1, E do ex[e] = smath.exp2((logits[e] - m) * 1.4426950408889634); s = s + ex[e] end
    for e = 1, E do vals[e] = ex[e] / s end
  else
    for e = 1, E do vals[e] = logits[e] end
  end
  local NEG = jitkc.const("f32", -math.huge)
  local taken = {}
  for e = 1, E do taken[e] = jitkc.const("i1", 0) end
  local ids, picked = {}, {}
  for i = 1, k do
    local best, bid = NEG, jitkc.const("i32", 0)
    for e = 1, E do
      local v = jitkc.select(taken[e], NEG, vals[e])
      local better = v:gt(best)
      best = jitkc.select(better, v, best)
      bid = jitkc.select(better, jitkc.const("i32", e - 1), bid)
    end
    for e = 1, E do taken[e] = jitkc.or_(taken[e], bid:eq(e - 1)) end
    ids[i], picked[i] = bid, best
  end
  local w = {}
  if o.softmax == true then
    local s = jitkc.const("f32", 0.0)
    local ex = {}
    for i = 1, k do ex[i] = smath.exp2((picked[i] - picked[1]) * 1.4426950408889634); s = s + ex[i] end
    for i = 1, k do w[i] = ex[i] / s end
  else
    for i = 1, k do w[i] = picked[i] end
  end
  return {ids = ids, w = w}
end

function M.gather_row(x, tok, ld) return x:at(tok * ld) end

function M.scatter_add(y, tok, ld, col, v, w, opts)
  local o = opts or {}
  if o.hook then v = jitkc.import("std.hook").epilogue(o.hook, v, {token = tok, col = col}) end
  jitkc.atomic_add(y:at(tok * ld + col), w and v * w or v)
end

-- A wave-uniform table entry (an expert id, a problem's offset): range fact + readfirstlane.
function M.entry(tbl, i, opts)
  local o = opts or {}
  local v = o.range and tbl:load(i, "i32", {range = o.range}) or tbl[i]
  return jitkc.uniform(v)
end

-- counts[expert] += 1; returns the previous count (this token's slot among the expert's tokens).
function M.count(counts, expert)
  return jitkc.atomic("add", counts:at(expert), 1, {order = "relaxed", scope = "agent"})
end

return M
