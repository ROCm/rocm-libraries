-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.softmax: online (streaming) softmax state for attention-style K loops.
--
-- Status: this module shows the direction jitkc's std library is going (what is possible). It is
-- informative, not a finished effort, and no shipped kernel uses it.
--
--   local softmax = jitkc.import("std.softmax")
--   local S = softmax.online{scale = scale * LOG2E}   -- scores x become probabilities exp2(x*scale - m*scale)
--   -- per key tile, `vals` = this lane's scores (jkl list of f32, masked ones -inf):
--   local st = S:step(vals, {masked = true})          -- st.p: probabilities (same order), st.alpha: rescale
--   S:rescale(o_acc, st)                              -- o_acc[i] (vars) *= alpha (skipped when lazy allows)
--   local fin = S:finish()                            -- fin.l (row sum), fin.empty, fin.inv_l, fin.m
--   local lse = S:lse(fin)                            -- natural-log logsumexp of the scaled scores
--
-- Row ownership: one query row per lane pair {l, l ^ 16} (the gfx11 WMMA S^T layout: lane l owns row
-- l % 16, its 8 slots are keys 2i + l/16). The row max / sum combine a lane with its peer through
-- `combine` (default std.shuffle.xor16). For other layouts pass combine = function(x, op) ... end
-- returning the reduction of x over the row's lanes.
--
-- Options (each a measured trade-off):
--   exp    = "fma": p = exp2(fma(x, c, -m*c)), one FMA per score; a fully masked row is
--            guarded only in tiles declared masked.
--          | "sub" (FlyDSL): p = exp2((x - m) * c), the difference first (exact 0 at the max);
--            the -inf row guard runs every tile.
--   reduce = "tree" (balanced, 3-way max nodes) | "fold" (left fold, reference order)
--   sum    = "lane": each lane keeps the partial sum of its own keys; rows combine in finish().
--          | "row":  combine with the peer every tile.
--   lazy   = t (log2 units) or nil: skip the O / l rescale (wave-uniform branch) while no row's
--            max grows by more than 2^t. P stays <= 2^t, bounded for its 16-bit cast.
--   bound_ctrl = flag of the default xor16 combine (nil: std.shuffle's default, true; false gives the
--            same values).
--   rcp    = "fast" (finish: v_rcp_f32, empty rows selected by the caller) | "ieee" (1/l, 0 for empty)
-- Targets: all for the arithmetic; the default combine (xor16) is wave32 gfx10+: pass `peer` on
-- other layouts. COMPILED gfx11 (tests/std/selftest/blocks.jitkc runs it through std.block.attn without
-- checking its values); UNVERIFIED(hw) in tree.
-- Do not use when: the whole row is in one lane (no combine needed: use std.reduce.lanes).

local M = {}
M.VERSION = 1
local NEG_INF = -math.huge

-- "vec<f16,8>" -> "f16", 8; anything else -> nil. Plain string ops: jkl patterns are not part of
-- the kernel sandbox (they cannot be interrupted by the compile budget).
local function vec_parts(t)
  if t:sub(1, 4) ~= "vec<" or t:sub(-1) ~= ">" then return nil end
  local body = t:sub(5, -2)
  for i = 1, #body do
    if body:sub(i, i) == "," then return body:sub(1, i - 1), tonumber(body:sub(i + 1)) end
  end
  return nil
end

local S = {}
S.__index = S

function M.online(p)
  local shuffle = jitkc.import("std.shuffle")
  local s = setmetatable({
    c = p.scale,
    exp_form = p.exp or "fma",
    reduce = p.reduce or "tree",
    sum = p.sum or "lane",
    lazy = p.lazy,
    rcp = p.rcp or "fast",
    m = jitkc.var("f32", jitkc.const("f32", NEG_INF)),   -- running max (raw score units)
    l = jitkc.var("f32", jitkc.const("f32", 0.0)),       -- running sum (per lane or per row, see `sum`)
  }, S)
  local bc = p.bound_ctrl
  if bc == nil then bc = true end
  s.peer = p.peer or function(x) return shuffle.xor16(x, {bound_ctrl = bc}) end
  s.shuffle = shuffle
  return s
end

local function exp2(x) return jitkc.intrinsic("llvm.amdgcn.exp2.f32", "f32", x) end
M.exp2 = exp2

function S:max_of(vals)
  if self.reduce == "tree" then
    return self.shuffle.tree(vals, jitkc.max, function(a, b, c) return jitkc.max(jitkc.max(a, b), c) end)
  end
  return self.shuffle.fold(vals, jitkc.max)
end

function S:sum_of(vals)
  if self.reduce == "tree" then return self.shuffle.tree(vals, function(a, b) return a + b end) end
  return self.shuffle.fold(vals, function(a, b) return a + b end, jitkc.const("f32", 0.0))
end

-- One key tile. vals: this lane's scores (jkl list, f32; masked keys -inf). opts.masked: the tile
-- may contain masked keys (enables the fully-masked-row guard of exp = "fma").
-- Returns {p = probabilities (same order as vals), alpha = old-to-new scale, skip = i1 or nil}.
function S:step(vals, opts)
  opts = opts or {}
  local c = self.c
  if self.exp_form == "sub" then
    local lmax = self:max_of(vals)
    local m_old = self.m:get()
    local m_new = jitkc.max(m_old, jitkc.max(lmax, self.peer(lmax)))
    -- A row with every key so far masked keeps finite exponents (zeros, not NaNs).
    local m_safe = jitkc.select(m_new:eq(NEG_INF), 0.0, m_new)
    local alpha = exp2((m_old - m_safe) * c)
    local p, lsum = {}, nil
    if self.reduce == "fold" then
      -- Accumulate as the probabilities are made (the reference order).
      lsum = jitkc.const("f32", 0.0)
      for i, x in ipairs(vals) do
        p[i] = exp2((x - m_safe) * c)
        lsum = lsum + p[i]
      end
    else
      for i, x in ipairs(vals) do p[i] = exp2((x - m_safe) * c) end
      lsum = self:sum_of(p)
    end
    if self.sum == "row" then lsum = lsum + self.peer(lsum) end
    self.l:set(alpha * self.l:get() + lsum)
    self.m:set(m_new)
    return {p = p, alpha = alpha}
  end

  local m_old, l_old = self.m:get(), self.l:get()
  local local_max = self:max_of(vals)
  local tile_max = jitkc.max(local_max, self.peer(local_max))
  local skip, m_new
  if self.lazy then
    local grow = jitkc.not_(((tile_max - m_old) * c):le(self.lazy))   -- NaN (-inf - -inf) counts as growth
    skip = self.shuffle.none(grow)                                    -- wave-uniform
    m_new = jitkc.select(skip, m_old, jitkc.max(m_old, tile_max))
  else
    m_new = jitkc.max(m_old, tile_max)
  end
  local neg_mc = -(m_new * c)
  -- A row whose max is still -inf (every visible key so far masked) must not form -inf - -inf.
  if opts.masked then neg_mc = jitkc.select(m_new:eq(NEG_INF), jitkc.const("f32", 0.0), neg_mc) end
  local p = {}
  for i, x in ipairs(vals) do p[i] = exp2(jitkc.fma(x, c, neg_mc)) end
  local alpha = exp2(jitkc.fma(m_old, c, neg_mc))
  local lsum = self:sum_of(p)
  if self.sum == "row" then lsum = lsum + self.peer(lsum) end
  local l_scaled = l_old * alpha
  if skip then l_scaled = jitkc.select(skip, l_old, l_scaled) end
  self.l:set(l_scaled + lsum)
  self.m:set(m_new)
  return {p = p, alpha = alpha, skip = skip}
end

-- Scales accumulator vars by st.alpha (vec<f32,n> or f32 vars; a jkl list, 0- or 1-based).
-- With lazy rescaling, inside a wave-uniform branch that is skipped when no row's max grew.
function S:rescale(accs, st)
  local function body()
    local splat = {}
    for i = (accs[0] and 0 or 1), #accs do
      local v = accs[i]:get()
      local _, n = vec_parts(v:type())
      if n and not splat[n] then splat[n] = jitkc.splat(st.alpha, n) end
      accs[i]:set(v * (n and splat[n] or st.alpha))
    end
  end
  if st.skip then jitkc.if_(jitkc.not_(st.skip), body) else body() end
end

-- After the K loop: {m, l (the row's total), empty (i1: no key reached the row), inv_l}.
-- rcp = "fast": inv_l = v_rcp_f32(l) (infinite for an empty row: select on `empty` when storing);
-- rcp = "ieee": inv_l = 1 / l, and 0 for an empty row.
function S:finish()
  local m, l = self.m:get(), self.l:get()
  if self.sum == "lane" then l = l + self.peer(l) end
  local empty, inv_l
  if self.rcp == "fast" then
    empty = l:eq(jitkc.const("f32", 0.0))
    inv_l = jitkc.intrinsic("llvm.amdgcn.rcp.f32", "f32", l)
  else
    local has = l:ne(0.0)
    empty = jitkc.not_(has)
    inv_l = jitkc.select(has, 1.0 / l, 0.0)
  end
  return {m = m, l = l, empty = empty, inv_l = inv_l}
end

-- Natural-log logsumexp of the scaled scores (scale * x) of the row; -inf for an empty row.
function S:lse(fin)
  local LN2 = 0.6931471805599453
  return jitkc.select(fin.empty, jitkc.const("f32", NEG_INF), (fin.m * self.c + jitkc.log2(fin.l)) * LN2)
end

return M
