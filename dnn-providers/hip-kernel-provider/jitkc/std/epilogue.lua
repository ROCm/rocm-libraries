-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.epilogue: writing matrix-atom accumulators out: fusion hooks, conversion, packed stores.
--
--   local epilogue = jitkc.import("std.epilogue")
--   -- one element per store, hook on every f32 element (simple, any tile origin):
--   epilogue.store_acc(W, ln, acc, {ptr = c, ld = N, row0 = m, col0 = n, dtype = "f16",
--                                   hook = "c", coords = function(row, col) return {m = row, n = col} end})
--   -- a wave's whole C tile through an LDS strip, stored as 16-byte row pieces (store-bound tiles):
--   epilogue.store_acc_staged(W, ln, function(i, j) return acc[i][j] end, {lds = S, strip = off,
--       wm = WM, wn = WN, dtype = "f16", row0 = m, col0 = n, hook = "c", coords = ...,
--       put = function(row, col, v) c:store(row * N + col, v, 16) end})
--   local L = epilogue.staged_layout(W, {wn = WN})   -- the strip's shape (L.rows * L.ld elements a wave)
--   -- 8 contiguous elements per lane (one 16-byte store), from a C fragment held transposed:
--   local ys = epilogue.hook_each("o", xs, function(i) return {..., d = d0 + 2 * i + ln.half} end)
--   local v = epilogue.gather8(W, ln, ys, "f16", "perm")   -- vec<i32,4>; "select" gives vec<f16,8>
--
-- The fusion hook (jitkc.epilogue) always sees the f32 value and the element's coordinates, before
-- the conversion; it is the identity when no fusion is attached (kb/language/fusion.md).
-- Targets: hook_each: any. store_acc: every std.mma atom with one block (c_row / c_col; not the MFMA 4x4x4
-- blocks, jitkc.require). store_acc_staged / staged_layout: atoms whose wave holds one dense m x n C tile
-- (acc_slots * wave = m * n): the 16x16 WMMA atoms (wave32) and the 16x16 and 32x32 MFMA atoms of every K
-- (wave64); not "dot" or 4x4x4 (jitkc.require). gather8 and acc_to_b: 16x16 WMMA layouts only (jitkc.require).
-- VERIFIED(hw) gfx1151 (WMMA). MFMA: COMPILED (gfx908, gfx90a, gfx942, gfx950), and the staged strip layout is
-- checked lane by lane for every MFMA shape at generation (tests/std/selftest/epilogue.jitkc).
-- Do not use when: the accumulator still needs a cross-lane reduction (std.reduce first).

local M = {}
M.VERSION = 3

-- vals (jkl list) -> list with the descriptor hook `name` applied per element. coords_of(i) gives
-- element i's coordinate table (i is the 0-based slot); valid (optional i1) is passed through.
function M.hook_each(name, vals, coords_of, valid)
  local out = {}
  for i, v in ipairs(vals) do out[i] = jitkc.import("std.hook").epilogue(name, v, coords_of(i - 1), valid) end
  return out
end

-- Stores a C fragment `acc` (std.wmma accumulator value) element by element into a row-major
-- matrix: element (row, col) of the tile goes to ptr[row * ld + col], with row = row0 + C row of
-- the slot and col = col0 + C column of the lane. p.hook / p.coords: optional fusion hook.
function M.store_acc(W, ln, acc, p)
  jitkc.require((W.blocks or 1) == 1, "std.epilogue.store_acc: the " .. W.m .. "x" .. W.n .. " atom holds "
                .. tostring(W.blocks) .. " independent blocks, which c_row / c_col do not tell apart")
  local col = W:c_col(ln, p.col0)
  for r = 0, W.acc_slots - 1 do
    local row = W:c_row(ln, r, p.row0)
    local v = acc:extract(r)
    if p.hook then v = jitkc.import("std.hook").epilogue(p.hook, v, p.coords(row, col), p.valid) end
    p.ptr[row * p.ld + col] = v:cast(p.dtype)
  end
end

-- The LDS strip store_acc_staged uses for atom W, one wave and p (p.wn, p.vec, p.ld as there):
--   rows, width     one slab: W.m rows of W.n * wn elements; the strip holds rows * ld elements
--   ld, vec         row stride (elements) and elements a read vector
--   per, rounds     vectors a slab, and read rounds of one vector a lane (ceil(per / W.wave))
--   partial         per is not a multiple of the wave: lanes whose vector index is past per sit out the last round
--   write(ln, j, r) -> row, col, off   where accumulator slot r of column block j goes in the slab
--   read(lane, s)   -> row, col, off, v  the vector lane `lane` reads in round s (index v; valid iff v < per)
-- write / read take device or jkl-integer lanes (W:lanes_static), so the layout can be checked on the host.
function M.staged_layout(W, p)
  jitkc.require(W.acc_slots * W.wave == W.m * W.n and (W.blocks or 1) == 1,
                "std.epilogue.store_acc_staged: needs an atom whose wave holds one dense C tile (atom "
                .. tostring(W.kind) .. " " .. W.m .. "x" .. W.n .. ", " .. tostring(W.blocks or 1) .. " block(s), "
                .. W.acc_slots .. " slots x wave" .. W.wave .. ")")
  local VEC = p.vec or 8
  local width = W.n * p.wn
  assert(width % VEC == 0, "std.epilogue: the strip width " .. width .. " must be a multiple of vec " .. VEC)
  local L = {rows = W.m, width = width, ld = p.ld or (width + 8), vec = VEC}
  local RV = width // VEC                     -- vectors per strip row
  L.per = W.m * RV                            -- vectors per slab
  L.rounds = (L.per + W.wave - 1) // W.wave
  L.partial = L.per % W.wave ~= 0
  function L.write(ln, j, r)
    local row, col = W:c_row(ln, r), W:c_col(ln, j * W.n)
    return row, col, row * L.ld + col
  end
  function L.read(lane, s)
    local v = lane + s * W.wave
    local row, col = v // RV, (v % RV) * VEC
    return row, col, row * L.ld + col, v
  end
  return L
end

-- Stores a wave's wm x wn grid of C fragments (a W.m*wm x W.n*wn tile) through a private LDS strip,
-- so each global store is `vec` contiguous elements of one row instead of one element:
-- per W.m-row slab, every lane writes its converted slots into the strip (row-major, row stride
-- p.ld), a wave barrier, then the wave's lanes read `vec`-element row pieces and hand them to p.put.
--   acc_of(i, j)  the C fragment of slab i, column block j (0-based)
--   p.lds, p.strip  LDS pointer (element type p.dtype) and this wave's strip offset (elements,
--                   W.m * p.ld elements, 16-byte aligned: staged_layout(W, p).rows * .ld); the caller owns the
--                   barrier that makes the space free (e.g. jitkc.barrier("lds") after the last operand read)
--   p.wm, p.wn, p.dtype, p.vec (default 8), p.ld (default W.n * wn + 8: pads the row by 16 bytes at f16)
--   p.row0, p.col0  tile origin, passed to p.coords / p.put
--   p.hook, p.coords(row, col), p.valid(row, col) (optional): fusion hook per f32 element
--   p.put(row, col, v)  stores v (vec<dtype,vec>) at tile element (row, col); the caller masks tails
-- A slab is W.m * (W.n * wn / vec) vectors, read in rounds of one vector a lane; when that is not a multiple of
-- the wave (a 16x16 MFMA atom, wn = 1: 32 vectors, 64 lanes), the lanes past it skip the last round's put.
function M.store_acc_staged(W, ln, acc_of, p)
  local L = M.staged_layout(W, p)
  local ld = L.ld
  local VT = "vec<" .. p.dtype .. "," .. L.vec .. ">"
  for i = 0, p.wm - 1 do
    local r0 = p.row0 + i * W.m
    for j = 0, p.wn - 1 do
      local acc = acc_of(i, j)
      for r = 0, W.acc_slots - 1 do
        local row, col = L.write(ln, j, r)
        local v = acc:extract(r)
        if p.hook then
          local gr, gc = r0 + row, p.col0 + col
          v = jitkc.import("std.hook").epilogue(p.hook, v, p.coords(gr, gc), p.valid and p.valid(gr, gc) or nil)
        end
        p.lds:store(p.strip + row * ld + col, v:cast(p.dtype))
      end
    end
    jitkc.barrier("wave")
    for s = 0, L.rounds - 1 do
      local r, c, _, v = L.read(ln.lane, s)
      local function put() p.put(r0 + r, p.col0 + c, p.lds:load(p.strip + r * ld + c, VT, 16)) end
      if L.partial and s == L.rounds - 1 then jitkc.if_(v:lt(L.per), put) else put() end
    end
    jitkc.barrier("wave")                       -- the next slab overwrites the strip
  end
end

-- gather8(W, ln, vals, dtype, how): the 8 f32 slots of one C fragment column (lane idx), rows
-- 2r + half on gfx11, as 8 CONTIGUOUS rows 8*half .. 8*half + 7 of that column, converted to
-- 16-bit `dtype`: one 16-byte store per lane when C is stored transposed (O^T in attention).
--   gfx11, how = "perm":  pack pairs to words, then per pair of words one permlanex16 +
--                         two v_perm. Returns vec<i32,4>.
--   gfx11, how = "select" (FlyDSL): exchange every f32 with lane ^ 16, select, convert the
--                         vector. Returns vec<dtype,8>.
--   gfx12: slots are already rows half*8 + r; only the conversion (vec<dtype,8>).
function M.gather8(W, ln, vals, dtype, how)
  jitkc.require(W.c_layout == "row_pairs" or W.c_layout == "row_blocks",
              "std.epilogue.gather8: needs a 16x16 WMMA C layout (atom c_layout " .. tostring(W.c_layout) .. ")")
  if W.c_layout == "row_blocks" then
    local e = {}
    for i = 1, 8 do e[i] = vals[i] end
    return jitkc.vec(table.unpack(e)):cast("vec<" .. dtype .. ",8>")
  end
  local shuffle = jitkc.import("std.shuffle")
  if how == "select" then
    local own, oth = {}, {}
    for r = 0, 7 do
      own[r] = vals[r + 1]
      oth[r] = shuffle.xor16(own[r], {bound_ctrl = false})
    end
    local rows = {}
    for j = 0, 7 do
      if j % 2 == 0 then
        rows[j + 1] = jitkc.select(ln.lo, own[j // 2], oth[4 + j // 2])
      else
        rows[j + 1] = jitkc.select(ln.lo, oth[j // 2], own[4 + j // 2])
      end
    end
    return jitkc.vec(table.unpack(rows)):cast("vec<" .. dtype .. ",8>")
  end
  assert(how == "perm", "std.epilogue: gather8 how must be \"perm\" or \"select\"")
  local sel = shuffle.half_selectors(ln)
  local words = {}
  for w = 0, 3 do words[w] = shuffle.pack2(vals[2 * w + 1], vals[2 * w + 2], dtype) end
  -- Trade with lane ^ 16 so each half owns 8 contiguous rows.
  local out = {}
  for k2 = 0, 1 do
    local send = jitkc.select(ln.lo, words[2 + k2], words[k2])
    local keep = jitkc.select(ln.lo, words[k2], words[2 + k2])
    local recv = shuffle.xor16(send)
    out[#out + 1] = shuffle.perm(recv, keep, sel.lo)
    out[#out + 1] = shuffle.perm(recv, keep, sel.hi)
  end
  return jitkc.vec(table.unpack(out))
end

return M
