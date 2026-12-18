-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.frag: register-tile values over an MMA atom, with named layout conversions (L2).
--
--   local frag = jitkc.import("std.frag")
--   local C = frag.zero(A, "c", {tm = 2, tn = 2})            -- 2 x 2 atoms of accumulators (jitkc.var each)
--   frag.mma(C, af, bf)                                       -- C[i][j] += af[i] * bf[j] (operand lists)
--   local v = frag.get(C, i, j)                               -- device value of atom (i, j)
--   frag.each(C, function(i, j, slot, row, col, x) ... end)   -- every element with its tile coordinates
--   local P = frag.convert(C, "b", {via = "perm", i = 0, j = 0, ln = ln, dtype = "f16"})  -- C atom -> B operand(s)
--   frag.store(C, {ptr = c, ld = N, row0 = m0, col0 = n0, dtype = "f16", hook = "c"})  -- epilogue per element
--
-- A Frag is {atom, role ("a" | "b" | "c"), tm, tn, vars[i][j] (jitkc.var, i, j 0-based), ln}. Layouts are
-- the atom's (A.c_layout and the lane maps), never inferred: frag.convert names its mechanism and fails
-- at compile time, naming both layouts, when the atom has no such conversion:
--   kind            c -> b                        mechanism (opts.via)
--   wmma_gfx11      "perm" | "select"             std.wmma acc_to_b (the replicated B layout)
--   wmma_gfx12      "direct"                      C slot r = key r + 8 half = the B run of this lane
--   mfma            "direct"                      C group g (4 slots) = this lane's B run of K slice g
--                                                 (atoms with k_per_lane 4: 32x32x8, 16x16x16)
--   (others)        error
-- "direct" converts to opts.dtype and packs; it returns a jkl list of operands (one per K slice of
-- the next product: 1 on WMMA, acc_slots / 4 on MFMA).
-- Targets: the std.mma families. Do not use when: the tile is consumed from LDS (store it with
-- std.epilogue.store_acc_staged instead).

local M = {}
M.VERSION = 3

local Frag = {}
Frag.__index = Frag

function M.zero(A, role, p)
  if role ~= "c" then error("std.frag.zero: only accumulator (\"c\") fragments are zero-initialized") end
  local f = setmetatable({atom = A, role = role, tm = p.tm or 1, tn = p.tn or 1, vars = {}, ln = p.ln}, Frag)
  for i = 0, f.tm - 1 do
    f.vars[i] = {}
    for j = 0, f.tn - 1 do f.vars[i][j] = jitkc.var(A.acc_type, A:zero_acc()) end
  end
  return f
end

function M.get(F, i, j) return F.vars[i][j]:get() end
function M.set(F, i, j, v) F.vars[i][j]:set(v) end

-- C[i][j] += af[i] * bf[j]; af / bf: jkl lists (0-based) of operands in the atom's operand type. opts (optional)
-- goes to every A:mma (std.mfma: {direct = true} for operands that are each one load's result).
function M.mma(F, af, bf, opts)
  local A = F.atom
  for i = 0, F.tm - 1 do
    for j = 0, F.tn - 1 do F.vars[i][j]:set(A:mma(af[i], bf[j], F.vars[i][j]:get(), opts)) end
  end
end

-- fn(i, j, slot, row, col, value): every accumulator element; row / col are tile coordinates
-- (atom (i, j) at (i * m, j * n) plus the atom's c_coord).
function M.each(F, fn)
  local A, ln = F.atom, F.ln or error("std.frag.each: pass ln (A:lanes(...)) in frag.zero")
  for i = 0, F.tm - 1 do
    for j = 0, F.tn - 1 do
      local v = F.vars[i][j]:get()
      for s = 0, A.acc_slots - 1 do
        local r, c = A:c_coord(ln, s)
        fn(i, j, s, r + i * A.m, c + j * A.n, A.acc_slots == 1 and v or v:extract(s))
      end
    end
  end
end

-- Elementwise map over every accumulator: fn(x) -> x' (f32), written back.
function M.map(F, fn)
  local A = F.atom
  for i = 0, F.tm - 1 do
    for j = 0, F.tn - 1 do
      local v = F.vars[i][j]:get()
      if A.acc_slots == 1 then F.vars[i][j]:set(fn(v)) else
        local e = {}
        for s = 0, A.acc_slots - 1 do e[s + 1] = fn(v:extract(s)) end
        F.vars[i][j]:set(jitkc.vec(table.unpack(e)))
      end
    end
  end
end

local function layout_error(F, to, why)
  error(string.format("std.frag.convert: no %s -> %s conversion for atom %s (c_layout %s)%s", F.role, to,
                      tostring(F.atom.kind), tostring(F.atom.c_layout), why and (": " .. why) or ""))
end

-- Atom (i, j) of a C fragment -> operand(s) of role `to`. opts: via, i, j, ln, dtype ("f16" | "bf16").
function M.convert(F, to, opts)
  local A = F.atom
  if F.role ~= "c" or to ~= "b" then layout_error(F, to) end
  local o = opts or {}
  local v = F.vars[o.i or 0][o.j or 0]:get()
  local dt = o.dtype or A.ab
  if A.kind == "wmma_gfx11" then
    local via = o.via or "perm"
    if via ~= "perm" and via ~= "select" then layout_error(F, to, "via must be \"perm\" or \"select\" on gfx11") end
    local vals = {}
    for s = 0, 7 do vals[s + 1] = v:extract(s) end
    local W = A.ab == dt and A or jitkc.import("std.wmma").atom(dt)
    return {W:acc_to_b(vals, via, o.ln or F.ln)}
  end
  if A.kind == "wmma_gfx12" or A.kind == "mfma" then
    if o.via and o.via ~= "direct" then layout_error(F, to, "the only mechanism is \"direct\"") end
    if A.kind == "mfma" and (A.k_per_lane ~= 4 or (A.blocks or 1) ~= 1) then
      layout_error(F, to, "C groups of 4 rows match a B run only for atoms with k_per_lane 4 (32x32x8, 16x16x16)")
    end
    local per = A.kind == "mfma" and 4 or A.acc_slots
    local out = {}
    for g = 0, A.acc_slots // per - 1 do
      local e = {}
      for s = 0, per - 1 do e[s + 1] = v:extract(g * per + s) end
      local pk = jitkc.vec(table.unpack(e)):cast("vec<" .. dt .. "," .. per .. ">")
      out[#out + 1] = A:operand(pk)
    end
    return out
  end
  layout_error(F, to)
end

-- Epilogue: every element (f32) through the fusion hook, converted, stored at
-- ptr[(row0 + row) * ld + col0 + col]. opts: ptr, ld, row0, col0, dtype, hook, coords(row, col), valid(row, col),
-- map(i, j, row, col) -> row, col (optional: the element's place when the tile's rows or columns are permuted).
function M.store(F, p)
  M.each(F, function(i, j, s, r, c, x)
    if p.map then r, c = p.map(i, j, r, c) end
    local row, col = p.row0 + r, p.col0 + c
    if p.hook then
      x = jitkc.import("std.hook").epilogue(p.hook, x, p.coords and p.coords(row, col) or {m = row, n = col}, p.valid and p.valid(row, col) or nil)
    end
    p.ptr[row * p.ld + col] = x:cast(p.dtype)
  end)
end

return M
