-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- dw.rows: the channel-row depthwise convolution cores (conv_depthwise_rows_fwd / _bwd). Port of the hip kernel
-- provider's CONV_DEPTHWISE_ROWS cores (techniques from open MIOpen RDNA pull requests: channel-row blocks,
-- scalar filters, the dilation grid, ConvTranspose1d by stride phases).
--
--   local rows = jitkc.import("dw.rows")
--   rows.build(P, knob, "fwd")
--
-- Every block works inside one channel plane or row (its index comes from the block id alone), so the
-- filter is uniform across the block and its taps are scalar loads. Variants (knob.variant):
--   tile   channels-first plane tile: the block stages its input halo in LDS as f32 (coalesced along the
--          width, padding as zeros), each thread computes an rh x rw tile. With a dilation d > 1 and a
--          thread count along the axis that d divides, a thread's outputs step along the dilation grid,
--          so a patch row is rw + kw - 1 LDS reads, not rw * kw. Any stride, dilation and padding.
--   band   channels-first band of bh whole output rows (no tile edge along the width); threads walk
--          (row group, column) units, column fastest, rh rows each.
--   phase  backward data of a row-separable strided problem (a depthwise ConvTranspose1d) by stride phases:
--          with i + pad = s q + r, dx[i] = sum_m w[r + s m] dy[q - m]. A thread owns q positions and writes
--          their s q dx elements; the block stages its dy span in LDS. Channels-first or channels-last.
--   lanes  the phases, channels-last, lanes over (position, channel), channel fastest.
-- The filter is compile-time (knobs kh, kw) or read at runtime (0). The forward forms also serve backward
-- data at unit stride as the forward convolution of dy (dw.common). Accumulation: f32, one fma a term in
-- the original's order, one rounding at the store.
-- Targets: all (VALU, LDS).

local dw = jitkc.import("dw.common")
local sched = jitkc.import("std.sched")

local M = {}
M.VERSION = 1

local MMAX = 32 -- taps a phase a runtime-filter phase config holds

local function zero() return jitkc.const("f32", 0.0) end

-- "tx256_ty1_rh1_rw2_lds4096" -> {tx = 256, ty = 1, rh = 1, rw = 2, lds = 4096} (plain string ops).
local function parse(code)
  local out, name, num = {}, "", ""
  local function flush()
    if name ~= "" then out[name] = tonumber(num) end
    name, num = "", ""
  end
  for i = 1, #code do
    local ch = code:sub(i, i)
    if ch == "_" then flush()
    elseif ch >= "0" and ch <= "9" then num = num .. ch
    else name = name .. ch end
  end
  flush()
  return out
end
M.parse = parse

-- v clamped into [0, extent): an out-of-range read loads an in-range element and selects 0 after.
local function clamp(v, extent)
  return jitkc.select(v:lt(0), jitkc.const("i32", 0), jitkc.select(v:ge(extent), extent - 1, v))
end

-- Backward data, PyTorch semantics: the forward forms multiply dy's padding (staged zeros) by the filter, which
-- with a non-finite tap is NaN where PyTorch sums the existing dy only. A finite output already matches PyTorch:
-- each variant folds its outputs into a probe (dw.probe) and a thread with a non-finite one rewrites its outputs
-- from in-bounds products (dw.fixup, one wave-uniform branch after the stores). Forward matches PyTorch as is
-- (it multiplies the padding as zeros too). CTX: the run's geometry.
local CTX = {}

-- The epilogue hook (forward only) on an f32 result before its rounding, at the output element (n, k, z, p, q)
-- in i64 (the shared conv epilogue hook: a per-element operand's offsets may pass 2^31). The widening is dead
-- unless a chain reads a coordinate.
local function hook(dir, v, coords, valid)
  if dir ~= "fwd" then return v end
  local wide = {}
  for name, c in pairs(coords) do wide[name] = c:type() == "i64" and c or c:cast("i64") end
  return (jitkc.epilogue("y", v, wide, valid))
end

local function i64(v) return type(v) == "number" and v or v:cast("i64") end

-- The block's filter: compile-time KH x KW taps (uniform loads), or nil for a runtime filter.
local function filter_taps(E, g, c, KH, KW)
  if KH == 0 then return nil end
  return dw.taps(E, g.w:at(i64(c) * (KH * KW)), 1, KH, KW, g.flip, {uniform = true})
end

-- One tap of a runtime filter (kh x kw), reflected where flip.
-- The filter row ky of channel c (reflected where flip) as a pointer, and its tap kx: the 64-bit row base is
-- formed once a row, a tap adds a 32-bit column.
local function runtime_row(g, c, ky)
  local row = jitkc.select(g.flip, g.kh - 1 - ky, ky)
  return g.w:at(i64(c) * i64(g.kh * g.kw) + i64(row * g.kw))
end
-- count (1 or 4) consecutive taps kx .. kx + count - 1 of a filter row, as f32: one load (the reflected order
-- loads the mirrored run and reverses it).
local function row_taps(E, g, wrow, kx, count)
  if count == 1 then return {E.widen(wrow[jitkc.select(g.flip, g.kw - 1 - kx, kx)])} end
  local v = wrow:load(jitkc.select(g.flip, g.kw - count - kx, kx), "vec<" .. E.T .. "," .. count .. ">", E.EB)
  local out = {}
  for u = 0, count - 1 do
    out[u + 1] = E.widen(jitkc.select(g.flip, v:extract(count - 1 - u), v:extract(u)))
  end
  return out
end

-- ---- forward plane tile (channels-first) ----

-- A runtime-extent filter row's taps kx = 0 .. kw - 1 in order, four a loop iteration and the rest one at a time
-- (the original's unroll; one tap an iteration paid the loop's overhead an fma), the four taps one load.
-- step(kx, wv, a) adds tap kx (value wv) into the accumulator list a and returns it.
local function kx_taps(E, g, wrow, a0, step)
  local kw4 = (g.kw / 4) * 4
  local a = {jitkc.for_(0, kw4, 4, a0, function(kx, ...)
    local acc = {...}
    local w4 = row_taps(E, g, wrow, kx, 4)
    for u = 0, 3 do acc = step(kx + u, w4[u + 1], acc) end
    return table.unpack(acc)
  end)}
  return jitkc.for_(kw4, g.kw, 1, a, function(kx, ...)
    return table.unpack(step(kx, row_taps(E, g, wrow, kx, 1)[1], {...}))
  end)
end

local function tile_fwd(dir, g, E, K, f)
  local TX, TY, RH, RW, LDS = f.tx, f.ty, f.rh, f.rw, f.lds
  local THREADS, BH, BW = TX * TY, TY * RH, TX * RW
  local KH, KW = K.kh, K.kw
  local kh = KH > 0 and KH or g.kh
  local kw = KW > 0 and KW or g.kw
  local tile = jitkc.lds("f32", LDS)
  local lh = (BH - 1) * g.sh + (kh - 1) * g.dh + 1
  local lw = (BW - 1) * g.sw + (kw - 1) * g.dw + 1
  local tilesW = (g.Wo + (BW - 1)) / BW
  local tilesH = (g.Ho + (BH - 1)) / BH
  local per = tilesW * tilesH
  local blk = jitkc.block_id(0)
  local plane = jitkc.udiv(blk, per)
  local t = blk - plane * per
  local th = jitkc.udiv(t, tilesW)
  local tw = t - th * tilesW
  local c = jitkc.urem(plane, g.C)
  local n = jitkc.udiv(plane, g.C)
  local oy0, ox0 = th * BH, tw * BW
  local iy0, ix0 = oy0 * g.sh - g.ph, ox0 * g.sw - g.pw
  local src = g.A:at(i64(plane) * i64(g.Hi * g.Wi))
  local tid = jitkc.thread_id(0)

  -- The halo, f32, zeros outside the image. A 1-D tile (one halo row) loads along the row only.
  jitkc.if_(lh:eq(1), function()
    local rowIn = dw.inside(iy0, g.Hi)
    local line = src:at(i64(clamp(iy0, g.Hi)) * i64(g.Wi))
    jitkc.for_(tid, lw, THREADS, function(col)
      local ix = ix0 + col
      local v = E.widen(line[clamp(ix, g.Wi)])
      tile[col] = jitkc.select(jitkc.and_(rowIn, dw.inside(ix, g.Wi)), v, zero())
    end)
  end, function()
    jitkc.for_(tid, lh * lw, THREADS, function(idx)
      local row = jitkc.udiv(idx, lw)
      local col = idx - row * lw
      local iy, ix = iy0 + row, ix0 + col
      local v = E.widen(src[i64(clamp(iy, g.Hi)) * i64(g.Wi) + i64(clamp(ix, g.Wi))])
      tile[idx] = jitkc.select(jitkc.and_(dw.inside(iy, g.Hi), dw.inside(ix, g.Wi)), v, zero())
    end)
  end)
  jitkc.barrier("lds")

  local tx = tid % TX
  local ty = tid / TX
  -- Lanes on the dilation grid when the thread count along the axis is a multiple of the dilation.
  local gridW = jitkc.and_(jitkc.and_(g.sw:eq(1), g.dw:gt(1)), (TX % g.dw):eq(0))
  local gridH = jitkc.and_(jitkc.and_(g.sh:eq(1), g.dh:gt(1)), (TY % g.dh):eq(0))
  local x0 = jitkc.select(gridW, (tx / g.dw) * (RW * g.dw) + tx % g.dw, tx * RW)
  local xs = jitkc.select(gridW, g.dw, jitkc.const("i32", 1))
  local y0 = jitkc.select(gridH, (ty / g.dh) * (RH * g.dh) + ty % g.dh, ty * RH)
  local ys = jitkc.select(gridH, g.dh, jitkc.const("i32", 1))

  local acc0 = {}
  for i = 1, RH * RW do acc0[i] = zero() end
  local function at(a, i, j) return a[i * RW + j + 1] end
  local function put(a, i, j, v) a[i * RW + j + 1] = v end
  local acc
  local w = filter_taps(E, g, c, KH, KW)
  if w then
    -- The four forms of the original (rowsAccumulate): rows on the dilation grid read once each (segH),
    -- columns likewise (segW).
    local function accumulate(segH, segW)
      local a = {table.unpack(acc0)}
      local function line_terms(line, i_of)
        if segW then
          local seg = {}
          for e = 0, RW + KW - 2 do seg[e] = tile[line + x0 + e * g.dw] end
          i_of(function(i, ky)
            for kx = 0, KW - 1 do
              for j = 0, RW - 1 do put(a, i, j, jitkc.fma(w[ky * KW + kx], seg[j + kx], at(a, i, j))) end
            end
          end)
        else
          i_of(function(i, ky)
            for kx = 0, KW - 1 do
              for j = 0, RW - 1 do
                put(a, i, j, jitkc.fma(w[ky * KW + kx], tile[line + (x0 + j * xs) * g.sw + kx * g.dw], at(a, i, j)))
              end
            end
          end)
        end
      end
      if segH then
        for pi = 0, RH + KH - 2 do
          line_terms((y0 + pi * g.dh) * lw, function(body)
            for i = 0, RH - 1 do
              local ky = pi - i
              if ky >= 0 and ky < KH then body(i, ky) end
            end
          end)
        end
      else
        for i = 0, RH - 1 do
          for ky = 0, KH - 1 do
            line_terms(((y0 + i * ys) * g.sh + ky * g.dh) * lw, function(body) body(i, ky) end)
          end
        end
      end
      return table.unpack(a)
    end
    local segW = jitkc.and_(g.sw:eq(1), xs:eq(g.dw))
    local segH = jitkc.and_(g.sh:eq(1), ys:eq(g.dh))
    acc = {jitkc.if_(segH, function()
      return jitkc.if_(segW, function() return accumulate(true, true) end,
                       function() return accumulate(true, false) end)
    end, function()
      return jitkc.if_(segW, function() return accumulate(false, true) end,
                       function() return accumulate(false, false) end)
    end)}
  else
    acc = {jitkc.for_(0, g.kh, 1, acc0, function(ky, ...)
      local a0 = {...}
      local wrow = runtime_row(g, c, ky)
      return kx_taps(E, g, wrow, a0, function(kx, wv, a)
        for i = 0, RH - 1 do
          local line = ((y0 + i * ys) * g.sh + ky * g.dh) * lw
          for j = 0, RW - 1 do
            put(a, i, j, jitkc.fma(wv, tile[line + (x0 + j * xs) * g.sw + kx * g.dw], at(a, i, j)))
          end
        end
        return a
      end)
    end)}
  end

  local dst = g.D:at(i64(plane) * i64(g.Ho * g.Wo))
  local probe
  for i = 0, RH - 1 do
    local oy = oy0 + y0 + i * ys
    for j = 0, RW - 1 do
      local ox = ox0 + x0 + j * xs
      local ok = jitkc.and_(oy:lt(g.Ho), ox:lt(g.Wo))
      local v = hook(dir, at(acc, i, j), {n = n, k = c, z = jitkc.const("i32", 0), p = oy, q = ox}, ok)
      if dir == "bwd" then probe = dw.probe(probe, v) end
      jitkc.if_(ok, function() dst[i64(oy) * i64(g.Wo) + i64(ox)] = E.narrow(v) end)
    end
  end
  if dir == "bwd" then
    dw.fixup(probe, function()
      jitkc.for_(0, RH, 1, function(i)
        local oy = oy0 + y0 + i * ys
        jitkc.for_(0, RW, 1, function(j)
          local ox = ox0 + x0 + j * xs
          jitkc.if_(jitkc.and_(oy:lt(g.Ho), ox:lt(g.Wo)), function()
            local v = dw.exact_forward(g, E, CTX.nhwc, {n = n, k = c, z = jitkc.const("i32", 0), p = oy, q = ox})
            dst[i64(oy) * i64(g.Wo) + i64(ox)] = E.narrow(v)
          end)
        end)
      end)
    end)
  end
end

-- ---- forward band of whole rows (channels-first) ----

local function band_fwd(dir, g, E, K, f)
  local BH, RH, THREADS, LDS = f.bh, f.rh, f.t, f.lds
  local G = BH // RH
  local KH, KW = K.kh, K.kw
  local kh = KH > 0 and KH or g.kh
  local kw = KW > 0 and KW or g.kw
  local tile = jitkc.lds("f32", LDS)
  local lh = (BH - 1) * g.sh + (kh - 1) * g.dh + 1
  local lw = (g.Wo - 1) * g.sw + (kw - 1) * g.dw + 1
  local bands = (g.Ho + (BH - 1)) / BH
  local blk = jitkc.block_id(0)
  local plane = jitkc.udiv(blk, bands)
  local band = blk - plane * bands
  local c = jitkc.urem(plane, g.C)
  local n = jitkc.udiv(plane, g.C)
  local oy0 = band * BH
  local iy0 = oy0 * g.sh - g.ph
  local ix0 = -g.pw
  local src = g.A:at(i64(plane) * i64(g.Hi * g.Wi))
  local tid = jitkc.thread_id(0)
  jitkc.for_(tid, lh * lw, THREADS, function(idx)
    local row = jitkc.udiv(idx, lw)
    local col = idx - row * lw
    local iy, ix = iy0 + row, ix0 + col
    local v = E.widen(src[i64(clamp(iy, g.Hi)) * i64(g.Wi) + i64(clamp(ix, g.Wi))])
    tile[idx] = jitkc.select(jitkc.and_(dw.inside(iy, g.Hi), dw.inside(ix, g.Wi)), v, zero())
  end)
  jitkc.barrier("lds")

  local gridH = jitkc.and_(jitkc.and_(g.sh:eq(1), g.dh:gt(1)), (G % g.dh):eq(0))
  local ys = jitkc.select(gridH, g.dh, jitkc.const("i32", 1))
  local segH = jitkc.and_(g.sh:eq(1), ys:eq(g.dh))
  local units = G * g.Wo
  local dst = g.D:at(i64(plane) * i64(g.Ho * g.Wo))
  local w = filter_taps(E, g, c, KH, KW)
  -- The threads walk the units (row group, column), column fastest.
  jitkc.for_(tid, units, THREADS, function(u)
    local gq = jitkc.udiv(u, g.Wo)
    local x = u - gq * g.Wo
    local y0 = jitkc.select(gridH, (gq / g.dh) * (RH * g.dh) + gq % g.dh, gq * RH)
    local colBase = x * g.sw
    local acc0 = {}
    for i = 1, RH do acc0[i] = zero() end
    local acc
    if w then
      local function seg_rows()
        local a = {table.unpack(acc0)}
        for pi = 0, RH + KH - 2 do
          local line = colBase + (y0 + pi * g.dh) * lw
          local v = {}
          for kx = 0, KW - 1 do v[kx] = tile[line + kx * g.dw] end
          for i = 0, RH - 1 do
            local ky = pi - i
            if ky >= 0 and ky < KH then
              for kx = 0, KW - 1 do a[i + 1] = jitkc.fma(w[ky * KW + kx], v[kx], a[i + 1]) end
            end
          end
        end
        return table.unpack(a)
      end
      local function strided_rows()
        local a = {table.unpack(acc0)}
        for i = 0, RH - 1 do
          for ky = 0, KH - 1 do
            local line = colBase + ((y0 + i * ys) * g.sh + ky * g.dh) * lw
            for kx = 0, KW - 1 do a[i + 1] = jitkc.fma(w[ky * KW + kx], tile[line + kx * g.dw], a[i + 1]) end
          end
        end
        return table.unpack(a)
      end
      acc = {jitkc.if_(segH, seg_rows, strided_rows)}
    else
      acc = {jitkc.for_(0, g.kh, 1, acc0, function(ky, ...)
        local a0 = {...}
        local wrow = runtime_row(g, c, ky)
        return kx_taps(E, g, wrow, a0, function(kx, wv, a)
          for i = 0, RH - 1 do
            a[i + 1] = jitkc.fma(wv, tile[colBase + ((y0 + i * ys) * g.sh + ky * g.dh) * lw + kx * g.dw], a[i + 1])
          end
          return a
        end)
      end)}
    end
    local probe
    for i = 0, RH - 1 do
      local oy = oy0 + y0 + i * ys
      local ok = oy:lt(g.Ho)
      local v = hook(dir, acc[i + 1], {n = n, k = c, z = jitkc.const("i32", 0), p = oy, q = x}, ok)
      if dir == "bwd" then probe = dw.probe(probe, v) end
      jitkc.if_(ok, function() dst[i64(oy) * i64(g.Wo) + i64(x)] = E.narrow(v) end)
    end
    if dir == "bwd" then
      dw.fixup(probe, function()
        jitkc.for_(0, RH, 1, function(i)
          local oy = oy0 + y0 + i * ys
          jitkc.if_(oy:lt(g.Ho), function()
            local v = dw.exact_forward(g, E, CTX.nhwc, {n = n, k = c, z = jitkc.const("i32", 0), p = oy, q = x})
            dst[i64(oy) * i64(g.Wo) + i64(x)] = E.narrow(v)
          end)
        end)
      end)
    end
  end)
end

-- ---- backward data by stride phases (gather terms: A = dy, rows of Wi; D = dx, rows of Wo) ----

local function phase_range(g, S)
  local qmin = g.pw / S
  local numQ = (g.Wo - 1 + g.pw) / S - qmin + 1
  return qmin, numQ
end

local function phase_bwd(g, E, K, f)
  local S, Q, THREADS = K.stride, f.q, f.t
  local KW = K.kw
  local MC = KW > 0 and (KW + S - 1) // S or MMAX
  local QB = THREADS * Q
  local span = jitkc.lds("f32", QB + MC - 1)
  local kw = KW > 0 and KW or g.kw
  local m = KW > 0 and (KW + S - 1) // S or (kw + (S - 1)) / S
  local ly, lx, pad = g.Wi, g.Wo, g.pw
  local qmin, numQ = phase_range(g, S)
  local qBlocks = (numQ + (QB - 1)) / QB
  local blk = jitkc.block_id(0)
  local row = jitkc.udiv(blk, qBlocks)
  local qb = blk - row * qBlocks
  local c, ybase, xbase, ps
  local n, h
  if K.layout == "NCHW" then
    c = jitkc.urem(jitkc.udiv(row, g.Ho), g.C)
    h = jitkc.urem(row, g.Ho)
    n = jitkc.udiv(row, g.Ho * g.C)
    ybase, xbase, ps = i64(row) * i64(ly), i64(row) * i64(lx), jitkc.const("i64", 1)
  else
    c = jitkc.urem(row, g.C)
    h = jitkc.urem(jitkc.udiv(row, g.C), g.Ho)
    n = jitkc.udiv(row, g.C * g.Ho)
    local nh = i64(jitkc.udiv(row, g.C))
    ybase = nh * i64(ly) * i64(g.C) + i64(c)
    xbase = nh * i64(lx) * i64(g.C) + i64(c)
    ps = i64(g.C)
  end
  local qb0 = qmin + qb * QB
  local o0 = qb0 - (m - 1)
  local tid = jitkc.thread_id(0)
  jitkc.for_(tid, QB + m - 1, THREADS, function(idx)
    local o = o0 + idx
    local v = E.widen(g.A[ybase + i64(clamp(o, ly)) * ps])
    span[idx] = jitkc.select(dw.inside(o, ly), v, zero())
  end)
  jitkc.barrier("lds")
  local q0 = qb0 + tid * Q
  jitkc.if_(q0:lt(qmin + numQ), function()
    local acc = {}
    for j = 0, Q - 1 do
      acc[j] = {}
      for r = 0, S - 1 do acc[j][r] = zero() end
    end
    local wp = g.w:at(i64(c) * i64(kw))
    if KW > 0 then
      local w = dw.taps(E, wp, 1, 1, KW, g.flip, {uniform = true})
      local win = {}
      for e = 0, Q + MC - 2 do win[e] = span[tid * Q + e] end
      for r = 0, S - 1 do
        for mm = 0, MC - 1 do
          local k = r + S * mm
          if k < KW then
            for j = 0, Q - 1 do acc[j][r] = jitkc.fma(w[k], win[j - mm + MC - 1], acc[j][r]) end
          end
        end
      end
    else
      local base = tid * Q + m - 1
      for r = 0, S - 1 do
        -- the taps r, r + S, ... below kw: (kw - r + S - 1) / S of them (none when kw <= r)
        local count = jitkc.select(kw:gt(r), (kw - r + (S - 1)) / S, jitkc.const("i32", 0))
        local init = {}
        for j = 0, Q - 1 do init[j + 1] = acc[j][r] end
        local out = {jitkc.for_(0, count, 1, init, function(mm, ...)
          local a = {...}
          local k = r + mm * S
          local wv = E.widen(wp[jitkc.select(g.flip, kw - 1 - k, k)])
          for j = 0, Q - 1 do a[j + 1] = jitkc.fma(wv, span[base + j - mm], a[j + 1]) end
          return table.unpack(a)
        end)}
        for j = 0, Q - 1 do acc[j][r] = out[j + 1] end
      end
    end
    local probe
    for j = 0, Q - 1 do
      for r = 0, S - 1 do
        local i = (q0 + j) * S + r - pad
        probe = dw.probe(probe, acc[j][r])
        jitkc.if_(dw.inside(i, lx), function() g.D[xbase + i64(i) * ps] = E.narrow(acc[j][r]) end)
      end
    end
    -- The span's staged zeros (above): a thread with a non-finite output recomputes its outputs.
    dw.fixup(probe, function()
      jitkc.for_(0, Q * S, 1, function(u)
        local i = q0 * S + u - pad
        jitkc.if_(dw.inside(i, lx), function()
          g.D[xbase + i64(i) * ps] = E.narrow(dw.exact_gather(g, E, CTX.nhwc, n, c, jitkc.const("i32", 0), h, i))
        end)
      end)
    end)
  end)
end

local function lanes_bwd(g, E, K, f)
  local S, KW = K.stride, K.kw
  local kw = KW > 0 and KW or g.kw
  local ly, lx, pad, ch = g.Wi, g.Wo, g.pw, g.C
  local qmin, numQ = phase_range(g, S)
  local t = i64(jitkc.block_id(0)) * f.t + i64(jitkc.thread_id(0))
  local c = (t % i64(ch)):trunc("i32")
  local rest = t / i64(ch)
  local qi = (rest % i64(numQ)):trunc("i32")
  local nh = rest / i64(numQ)
  jitkc.if_(nh:lt(i64(g.N) * i64(g.Ho)), function()
    local q = qmin + qi
    local ybase = nh * i64(ly) * i64(ch) + i64(c)
    local xbase = nh * i64(lx) * i64(ch) + i64(c)
    local wp = g.w:at(i64(c) * i64(kw))
    local count = KW > 0 and (KW + S - 1) // S or (kw + (S - 1)) / S
    local function dy_at(o)
      local v = E.widen(g.A[ybase + i64(clamp(o, ly)) * i64(ch)])
      return jitkc.select(dw.inside(o, ly), v, zero())
    end
    local acc = {}
    for r = 0, S - 1 do acc[r] = zero() end
    if KW > 0 then
      local MC = (KW + S - 1) // S
      local d = {}
      for mm = 0, MC - 1 do d[mm] = dy_at(q - mm) end
      for r = 0, S - 1 do
        for mm = 0, MC - 1 do
          local k = r + S * mm
          if k < KW then
            local wv = E.widen(wp[jitkc.select(g.flip, jitkc.const("i32", KW - 1 - k), jitkc.const("i32", k))])
            acc[r] = jitkc.fma(wv, d[mm], acc[r])
          end
        end
      end
    else
      local init = {}
      for r = 0, S - 1 do init[r + 1] = acc[r] end
      local out = {jitkc.for_(0, count, 1, init, function(mm, ...)
        local a = {...}
        local dv = dy_at(q - mm)
        for r = 0, S - 1 do
          local k = r + mm * S
          local okk = k:lt(kw)
          local wv = E.widen(wp[jitkc.select(okk, jitkc.select(g.flip, kw - 1 - k, k), jitkc.const("i32", 0))])
          a[r + 1] = jitkc.select(okk, jitkc.fma(wv, dv, a[r + 1]), a[r + 1])
        end
        return table.unpack(a)
      end)}
      for r = 0, S - 1 do acc[r] = out[r + 1] end
    end
    local probe
    for r = 0, S - 1 do
      local i = q * S + r - pad
      probe = dw.probe(probe, acc[r])
      jitkc.if_(dw.inside(i, lx), function() g.D[xbase + i64(i) * i64(ch)] = E.narrow(acc[r]) end)
    end
    -- The window's staged zeros (above): a lane with a non-finite output recomputes its outputs.
    dw.fixup(probe, function()
      local hh = (nh % i64(g.Ho)):trunc("i32")
      local nn = (nh / i64(g.Ho)):trunc("i32")
      jitkc.for_(0, S, 1, function(r)
        local i = q * S + r - pad
        jitkc.if_(dw.inside(i, lx), function()
          g.D[xbase + i64(i) * i64(ch)] = E.narrow(dw.exact_gather(g, E, true, nn, c, jitkc.const("i32", 0), hh, i))
        end)
      end)
    end)
  end)
end

-- Builds the kernel: P the params by name, knob the descriptor's knobs, dir "fwd" or "bwd".
function M.build(P, knob, dir)
  -- Scalar fmas, as the original: SLP pairs them into v_pk_fma_f32, whose operand pairs held the 9x9 band
  -- at 400+ VGPRs on gfx942 (spilled).
  jitkc.autovectorize(false)
  local E = dw.elem(knob.dtype)
  local v = knob.variant
  local f = parse(knob.tile)
  local form = (v == "phase" or v == "lanes") and "gather" or "forward"
  local g = dw.geometry(P, dir, form)
  g.w = P.w
  CTX = {g = g, E = E, nhwc = knob.layout == "NHWC"}
  local K = {kh = knob.kh, kw = knob.kw, stride = knob.stride, layout = knob.layout}
  if v == "tile" then tile_fwd(dir, g, E, K, f)
  elseif v == "band" then band_fwd(dir, g, E, K, f)
  elseif v == "phase" then phase_bwd(g, E, K, f)
  elseif v == "lanes" then lanes_bwd(g, E, K, f)
  else error("dw.rows: unknown variant " .. tostring(v)) end
end

return M
