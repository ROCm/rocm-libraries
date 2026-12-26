-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.mask: attention masks as key spans, and predicated fills (L2).
--
-- Status: this module shows the direction jitkc's std library is going (what is possible). It is
-- informative, not a finished effort, and no shipped kernel uses it.
--
--   local mask = jitkc.import("std.mask")
--   local W = mask.span{q = q_row, seq_q = sq, seq_kv = skv, causal = true, align_br = align_br,
--                       right = right_bound, left = left_bound, no_window = NO_WINDOW}
--   -- W.align, W.causal_off, W.window_lo, W.first, W.last_end, W.span (device i32)
--   local ok = mask.visible(kv - W.first, W.span)          -- one unsigned compare per key
--   s = mask.fill(ok, s)                                    -- -inf where not visible
--   local okc = mask.causal(q, kv, off)                     -- kv <= q + off (plain causal)
--
-- Semantics (the hipDNN SDPA convention, which the hip kernel provider's FlyDSL SDPA kernels also follow):
--   align      = align_br != 0 ? seq_kv - seq_q : 0          (bottom-right diagonal)
--   causal_off = align + right                               (key kv visible iff kv <= q + causal_off)
--   window_lo  = left >= 0 ? align - left : no_window        (key kv visible iff kv >= q + window_lo)
--   first      = q + window_lo
--   last_end   = causal ? min(q + causal_off + 1, seq_kv) : seq_kv
--   span       = max(last_end - first, 0)
--   visible(kv) <=> (kv - first) <u span                     (both bounds in one unsigned compare)
-- The ops are emitted in that order (the binary of a migrated kernel depends on it).
-- Targets: all (integer ops). Do not use when: the mask is data (a boolean / additive mask tensor):
-- that is a fusion prologue on the scores, not a span.

local M = {}
M.VERSION = 1

local NEG_INF = -math.huge

function M.span(p)
  local sel = jitkc.select
  local align = sel(p.align_br:ne(0), p.seq_kv - p.seq_q, 0)
  local causal_off = align + p.right
  local window_lo = sel(p.left:ge(0), align - p.left, p.no_window)
  local first = p.q + window_lo
  local last_end = p.causal and jitkc.min(p.q + causal_off + 1, p.seq_kv) or p.seq_kv
  local span = jitkc.max(last_end - first, 0)
  return {align = align, causal_off = causal_off, window_lo = window_lo, first = first, last_end = last_end, span = span}
end

function M.visible(rel, span) return rel:ult(span) end

function M.causal(q, kv, off)
  if off then return kv:le(q + off) end
  return kv:le(q)
end

-- v where ok, else `fill` (default -inf; vectors: per lane with a vector ok).
function M.fill(ok, v, fill)
  return jitkc.select(ok, v, fill or NEG_INF)
end

return M
