-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k5.wreg: the fused WMMA Winograd F(2,3) with register operands, gfx11 / gfx12 / gfx1250, f16 / bf16 (port of the
-- hip kernel provider's ConvWinogradWmmaReg.h: k5WregConv, its native gfx1250 form included). The input transform lands
-- straight in the WMMA B fragments (no LDS for V, no barrier in the channel loop) and the U fragments come straight
-- from the filter pass's buffer.
--
--   jitkc.import("k5.wreg").run(E)   -- stage main; the filter pass is k5.wmma's (the same U layout)
--
-- Work item = (group, BK out channels, 16 TG tiles); 4 (4 / BINS) TG waves. Wave w of a 16-tile group owns transform
-- row I (bins 4 I + J BINS .. + BINS - 1) for 16 tiles; per bin a BK x 16 block of f32 accumulators (BK / 16 WMMA
-- tiles). Lane: tile column lane % 16, channel half h = lane / 16 of each 16-channel chunk. The row-I transform needs
-- input rows (RA, RB) only:
--   t[col] = d[RA][col] +- d[RB][col]                     (column pass, B^T row I)
--   V[I][0..3] = t0 - t2, t1 + t2, t2 - t1, t1 - t3         (row pass)
-- f16math: packed f16 math on channel pairs (two roundings); otherwise f32 math rounded once (bf16 always). With every
-- input stride even the rows share one half phase and the column pass runs on the loaded dwords (one v_perm a column
-- and channel pair picks both channels' halves, or zero for a padding column).
-- Fragment K order: a WMMA half-wave reads A and B from its own lanes only, so each half orders K its own way as long
-- as A and B agree. gfx11: half h holds [its own 8 channels, the other half's 8] (v_permlanex16); gfx12: its own 8;
-- gfx1250 (16x16x32, the original's native K16 a lane): chunks of 32 channels, half h its own 16, no exchange.
-- Epilogue: the wave applies the right A (row I's bins -> 2 values) in registers, the values go to LDS
-- (8 (4 / BINS) x BK x BT f32), then A^T over the 4 rows to dst.
-- The input rows are W-contiguous (s_w 1; the engine stages other layouts), read through the other strides as aligned
-- dwords. Chunks within reach of either end of the input read per element (the edge path).

local MP = jitkc.import("k5.multipass")
local WM = jitkc.import("k5.wmma")
local buffer = jitkc.import("std.buffer")
local shuffle = jitkc.import("std.shuffle")
local wmma = jitkc.import("std.wmma")
local sched = jitkc.import("std.sched")

local M = {}

local I32, F32 = "i32", "f32"
local H2 = "vec<f16,2>"
local OOB = 0x40000000

-- B^T row i: (RA, RB, PLUS): row0 = d0 - d2, row1 = d1 + d2, row2 = d2 - d1, row3 = d1 - d3.
local ROWS = {[0] = {0, 2, false}, {1, 2, true}, {2, 1, false}, {1, 3, false}}

-- One 16-bit element of a dword (hi: the upper half) as f32.
local function half_f32(word, hi, DT)
  if DT == "bf16" then
    if hi then return (word & jitkc.const(I32, -65536)):bitcast(F32) end
    return (word << 16):bitcast(F32)
  end
  local h = hi and jitkc.ushr(word, 16) or (word & 0xffff)
  return h:trunc("i16"):bitcast("f16"):cast(F32)
end

local function alignbit(hi, lo, s) return jitkc.intrinsic("llvm.fshr.i32", I32, hi, lo, s) end

-- The row pass on four column values (channel pairs or f32): all four bins of the row.
local function row_pass(p0, p1, p2, p3)
  return {[0] = p0 - p2, p1 + p2, p2 - p1, p1 - p3}
end

local function main_stage(E)
  local knob = E.knob
  local DT = knob.dtype
  local F16MATH = knob.f16math == 1
  local BK, BT, BINS = knob.bk, knob.bt, knob.bins
  local TG, NJ = BT // 16, 4 // BINS
  local WPG = 4 * NJ
  local THREADS = 32 * WPG * TG
  local MT = BK // 16
  local A = wmma.atom(DT)
  local GFX11 = A.family == "gfx11"
  local NATIVE = A.family == "gfx1250"
  -- chunk channels, channels a half-wave owns, channel pairs (dwords) a half-wave's fragment holds
  local CC, HC, HP = 16, 8, 4
  if NATIVE then CC, HC, HP = 32, 16, 8 end
  jitkc.require(CC == WM.chunk(DT), "conv_winograd wreg: the U layout's channel chunk")
  jitkc.require(jitkc.block_size(0) == THREADS, "conv_winograd wreg: workgroup size")
  jitkc.require(BINS == 2 or BINS == 4, "conv_winograd wreg: 2 or 4 bins a wave")
  jitkc.require(not F16MATH or DT == "f16", "conv_winograd wreg: f16math is f16's")
  jitkc.require((BK * BT) % THREADS == 0, "conv_winograd wreg: epilogue split")

  local cgi, cgo = E.ci / E.G, E.co / E.G
  local cgiPad = (cgi + (CC - 1)) / CC * CC
  local nKB = (cgo + (BK - 1)) / BK
  local nTB = (E.tiles + (BT - 1)) / BT
  local items = E.G * nKB * nTB
  local nCh = cgiPad / CC
  local sn, sc, sh = E.s_n:trunc(I32), E.s_c:trunc(I32), E.s_h:trunc(I32)
  local inElems = (E.ni - 1) * sn + (E.ci - 1) * sc + (E.hi - 1) * sh + E.wi
  -- Records round up to a dword (never past the allocation's last dword).
  local rIn = buffer.resource(E.src, (inElems * 2 + 3) / 4 * 4)
  local rU = buffer.resource(E.u, E.G * 16 * cgo * cgiPad * 2)
  local Zs = jitkc.lds(F32, 8 * NJ * BK * BT, {name = "wregz"})
  local tid = jitkc.thread_id(0)
  local lane = tid % 32
  local wave = jitkc.uniform(tid / 32)
  local w = wave % WPG
  local tgi = wave / WPG
  local h, col = lane / 16, lane % 16
  local ln = A:lanes(tid)
  local OOBv = jitkc.const(I32, OOB)
  local zero = jitkc.const(F32, 0.0)
  -- Every stride even: every row of every channel starts at the left padding's half phase (uniform).
  local evenAll = ((sn | sc | sh) & 1):eq(0)
  local pwOdd = (E.pw & 1):eq(1)
  local binBytes = cgo * cgiPad * 2

  local function body(I, J, item)
    local RA, RB, PLUS = ROWS[I][1], ROWS[I][2], ROWS[I][3]
    local B0 = J * BINS
    local kb = item % nKB
    local r0 = item / nKB
    local tb = r0 % nTB
    local g = r0 / nTB
    local k0, t0 = kb * BK, tb * BT
    local t = t0 + tgi * 16 + col
    local tOk = t:lt(E.tiles)
    local tt = jitkc.select(tOk, t, jitkc.const(I32, 0))
    local twc = tt % E.tw
    local rr = tt / E.tw
    local thc, img = rr % E.th, rr / E.th
    local ih0, iw0 = thc * 2 - E.ph, twc * 2 - E.pw
    -- Element offset of column 0 of this lane's channel 8 h (of the group) in rows RA / RB.
    local base = img * sn + (g * cgi + HC * h) * sc + iw0
    local rowA = jitkc.and_(tOk, jitkc.and_((ih0 + RA):ge(0), (ih0 + RA):lt(E.hi)))
    local rowB = jitkc.and_(tOk, jitkc.and_((ih0 + RB):ge(0), (ih0 + RB):lt(E.hi)))
    local eA = base + (ih0 + RA) * sh
    local eB = base + (ih0 + RB) * sh
    local cv = {}
    for j = 0, 3 do cv[j] = jitkc.and_(tOk, jitkc.and_((iw0 + j):ge(0), (iw0 + j):lt(E.wi))) end
    local function msk(lo, hi)
      return jitkc.select(lo, jitkc.const(I32, 0xffff), jitkc.const(I32, 0))
             | jitkc.select(hi, jitkc.const(I32, -65536), jitkc.const(I32, 0))
    end
    local m01, m23 = msk(cv[0], cv[1]), msk(cv[2], cv[3])
    -- Even-stride selectors for phase S: column j's halves of both channels, or zeros for a padding column.
    local selP = {}
    for S = 0, 1 do
      selP[S] = {}
      for j = 0, 3 do
        local s = ((j + S) & 1) == 1 and shuffle.PERM.HI_HALVES or shuffle.PERM.LO_HALVES
        selP[S][j] = jitkc.select(cv[j], jitkc.const(I32, s), jitkc.const(I32, 0x0c0c0c0c))
      end
    end
    -- The item's first and last images (uniform), for the edge-path tests.
    local perImage = E.th * E.tw
    local imgFirst = t0 / perImage
    local imgLast = (jitkc.min(t0 + BT, E.tiles) - 1) / perImage
    local rowSpan = (E.hi - 1) * sh + E.wi + 8
    -- The fast path splits a load's byte offset into the lane's part (row, column, the lane's channel half) and the
    -- chunk's channel offset (wave-uniform, the scalar offset). The lane's part is negative for a column left of
    -- the image in the group's first channel of image 0 (down to -2 pw - 3 bytes once aligned), so chunks past the
    -- first move bias bytes from the channel offset to the lane's (the original's 16-byte bias, sized to the
    -- padding), which needs a first channel offset of at least bias bytes; chunk 0 keeps every offset unbiased and
    -- needs the item's first element pw + 16 elements into the input. Chunks that fail either, or reach past the
    -- input's end, read per element.
    local bias = (jitkc.max(E.pw, 0) * 2 + 6) / 4 * 4
    local function chunkEdge(ch)
      local cEnd = jitkc.min(ch * CC + CC, cgi)
      local first = ch:eq(0)
      local startEdge = jitkc.or_(jitkc.and_(first, (imgFirst * sn + g * cgi * sc):lt(E.pw + 16)),
                                  jitkc.and_(jitkc.not_(first), (ch * CC * sc * 2):lt(bias)))
      return jitkc.or_(startEdge, (imgLast * sn + (g * cgi + cEnd - 1) * sc + rowSpan):gt(inElems))
    end
    -- The start test can fail only in chunks 0 and 1, the end test only in the last.
    local itemEdge = jitkc.or_(jitkc.or_(chunkEdge(jitkc.const(I32, 0)), chunkEdge(jitkc.min(nCh - 1, 1))),
                               chunkEdge(nCh - 1))

    -- Raw input of one chunk: per channel c of the lane's 8, rows A and B as 3 dwords and their half shift.
    local function fetchFast(ch)
      local out = {}
      local cb = jitkc.select(ch:eq(0), jitkc.const(I32, 0), bias)
      for c = 0, HC - 1 do
        local cu = ch * CC + c
        local ok = (cu + HC * h):lt(cgi)
        local soU = cu * (sc * 2)
        local ph = soU & 2
        for _, row in ipairs({{eA, rowA}, {eB, rowB}}) do
          local b = row[1] * 2 + ph
          local off = jitkc.select(jitkc.and_(ok, row[2]), (b & -4) + cb, OOBv)
          out[#out + 1] = rIn:load(off, "vec<i32,3>", (soU & -4) - cb)
          out[#out + 1] = (b & 2) * 8
        end
      end
      return out
    end
    local function fetchEdge(ch)
      local out = {}
      for c = 0, HC - 1 do
        local cu = ch * CC + c
        local ok = (cu + HC * h):lt(cgi)
        for _, row in ipairs({{eA, rowA}, {eB, rowB}}) do
          local rok = jitkc.and_(ok, row[2])
          local hv = {}
          for j = 0, 3 do
            local el = row[1] + cu * sc + j
            hv[j] = rIn:load(jitkc.select(jitkc.and_(rok, el:ge(0)), el * 2, OOBv), "i16"):ucast(I32)
          end
          out[#out + 1] = jitkc.vec(hv[0] | (hv[1] << 16), hv[2] | (hv[3] << 16), jitkc.const(I32, 0))
          out[#out + 1] = jitkc.const(I32, 0)
        end
      end
      return out
    end
    local function fetch(ch, mayEdge)
      if not mayEdge then return fetchFast(ch) end
      return {jitkc.if_(chunkEdge(ch), function() return table.unpack(fetchEdge(ch)) end,
                        function() return table.unpack(fetchFast(ch)) end)}
    end
    -- f[(c * 2 + row) * 2 + 1] = dwords, + 2 = shift (row 0 = RA, 1 = RB).
    local function raw(f, c, rw) return f[(c * 2 + rw) * 2 + 1], f[(c * 2 + rw) * 2 + 2] end

    -- V of this wave's bins: v[b * HP + q + 1] = bin B0 + b, channel pair q (lo = channel 2 q).
    local function keep(v, q, all)
      for b = 0, BINS - 1 do v[b * HP + q + 1] = all[B0 + b] end
    end
    local function transformEven(f, S)
      local ND = S == 1 and 3 or 2
      local v = {}
      for q = 0, HP - 1 do
        local t = {}
        for e = 0, 1 do
          local wa = raw(f, 2 * q + e, 0)
          local wb = raw(f, 2 * q + e, 1)
          t[e] = {}
          for d = 0, ND - 1 do
            local av, bv = wa:extract(d):bitcast(H2), wb:extract(d):bitcast(H2)
            t[e][d] = (PLUS and (av + bv) or (av - bv)):bitcast(I32)
          end
        end
        local p = {}
        for j = 0, 3 do
          local d = (j + S) >> 1
          p[j] = shuffle.perm(t[1][d], t[0][d], selP[S][j]):bitcast(H2)
        end
        local all = row_pass(p[0], p[1], p[2], p[3])
        for k = 0, 3 do all[k] = all[k]:bitcast(I32) end
        keep(v, q, all)
      end
      return v
    end
    local function transformGeneral(f)
      local v = {}
      local dA, dB = {}, {}
      for c = 0, HC - 1 do
        local wa, sa = raw(f, c, 0)
        local wb, sb = raw(f, c, 1)
        dA[c] = {[0] = alignbit(wa:extract(1), wa:extract(0), sa), alignbit(wa:extract(2), wa:extract(1), sa)}
        dB[c] = {[0] = alignbit(wb:extract(1), wb:extract(0), sb), alignbit(wb:extract(2), wb:extract(1), sb)}
      end
      for q = 0, HP - 1 do
        if F16MATH then
          local tc = {}
          for e = 0, 1 do
            local c = 2 * q + e
            local a01, a23 = dA[c][0]:bitcast(H2), dA[c][1]:bitcast(H2)
            local b01, b23 = dB[c][0]:bitcast(H2), dB[c][1]:bitcast(H2)
            tc[e] = {[0] = ((PLUS and (a01 + b01) or (a01 - b01)):bitcast(I32) & m01):bitcast(H2),
                     ((PLUS and (a23 + b23) or (a23 - b23)):bitcast(I32) & m23):bitcast(H2)}
          end
          local all = row_pass(jitkc.shuffle(tc[0][0], tc[1][0], {0, 2}), jitkc.shuffle(tc[0][0], tc[1][0], {1, 3}),
                               jitkc.shuffle(tc[0][1], tc[1][1], {0, 2}), jitkc.shuffle(tc[0][1], tc[1][1], {1, 3}))
          for k = 0, 3 do all[k] = all[k]:bitcast(I32) end
          keep(v, q, all)
        else
          local o = {}
          for e = 0, 1 do
            local c = 2 * q + e
            local tcol = {}
            for j = 0, 3 do
              local af = half_f32(dA[c][j >> 1], (j & 1) == 1, DT)
              local bf = half_f32(dB[c][j >> 1], (j & 1) == 1, DT)
              tcol[j] = jitkc.select(cv[j], PLUS and (af + bf) or (af - bf), zero)
            end
            o[e] = row_pass(tcol[0], tcol[1], tcol[2], tcol[3])
          end
          local all = {}
          for k = 0, 3 do all[k] = shuffle.pack2(o[0][k], o[1][k], DT) end
          keep(v, q, all)
        end
      end
      return v
    end
    local function transform(f, ch, mayEdge)
      if not F16MATH then return transformGeneral(f) end
      local s1 = pwOdd
      if mayEdge then s1 = jitkc.and_(pwOdd, jitkc.not_(chunkEdge(ch))) end
      return {jitkc.if_(evenAll, function()
        return jitkc.if_(s1, function() return table.unpack(transformEven(f, 1)) end,
                         function() return table.unpack(transformEven(f, 0)) end)
      end, function() return table.unpack(transformGeneral(f)) end)}
    end

    -- U fragments: out channel k0 + m 16 + col; this half's channels first (gfx11: then the other half's). Rows past
    -- cgo read other bins' data (or zeros past the buffer): they only feed accumulator rows the epilogue drops.
    local uLane = (col * cgiPad + HC * h) * 2
    local uLane2 = uLane + (8 - 16 * h) * 2
    local uItem = jitkc.uniform(((g * 16 + 4 * I + B0) * cgo + k0) * cgiPad * 2)
    local function loadU(ch, b)
      local r = {}
      for m = 0, MT - 1 do
        local so = uItem + ch * (CC * 2) + b * binBytes + m * 16 * cgiPad * 2
        local lo = rU:load(uLane, "vec<i32,4>", so)
        if NATIVE then
          local hi = rU:load(uLane + 16, "vec<i32,4>", so)
          r[m] = A:operand(jitkc.shuffle(lo, hi, {0, 1, 2, 3, 4, 5, 6, 7}))
        elseif GFX11 then
          local hi = rU:load(uLane2, "vec<i32,4>", so)
          r[m] = A:operand(jitkc.shuffle(lo, hi, {0, 1, 2, 3, 4, 5, 6, 7}))
        else
          r[m] = A:operand(lo)
        end
      end
      return r
    end
    local function bfrag(v, b)
      local q = {}
      for k = 0, HP - 1 do q[k] = v[b * HP + k + 1] end
      if GFX11 then
        return A:operand(jitkc.vec(q[0], q[1], q[2], q[3], shuffle.xor16(q[0]), shuffle.xor16(q[1]),
                                   shuffle.xor16(q[2]), shuffle.xor16(q[3])))
      end
      local qs = {}
      for k = 0, HP - 1 do qs[k + 1] = q[k] end
      return A:operand(jitkc.vec(table.unpack(qs)))
    end

    local NA, NV = BINS * MT, BINS * HP
    -- Software pipeline: chunk ch's WMMAs run while chunk ch + 1's input (issued first) and, bin by bin, its U
    -- fragments load. The last chunk reloads itself (unconditional loads).
    local function chunks(mayEdge)
      local c0 = jitkc.const(I32, 0)
      local v0 = transform(fetch(c0, mayEdge), c0, mayEdge)
      local init = {}
      for q = 1, NA do init[q] = A:zero_acc() end
      for q = 1, NV do init[NA + q] = v0[q] end
      for b = 0, BINS - 1 do
        local u = loadU(c0, b)
        for m = 0, MT - 1 do init[NA + NV + b * MT + m + 1] = u[m] end
      end
      local fin = {jitkc.for_(0, nCh, 1, init, function(ch, ...)
        local cur = {...}
        local nx = jitkc.min(ch + 1, nCh - 1)
        local f = fetch(nx, mayEdge)
        sched.fence() -- keeps the scheduler from moving loads across pipeline stages
        local out = {}
        local v = {}
        for q = 1, NV do v[q] = cur[NA + q] end
        local un = {}
        for b = 0, BINS - 1 do
          local bf = bfrag(v, b)
          for m = 0, MT - 1 do
            local k = b * MT + m + 1
            out[k] = A:mma(cur[NA + NV + k], bf, cur[k])
          end
          local u = loadU(nx, b)
          for m = 0, MT - 1 do un[b * MT + m + 1] = u[m] end
          sched.fence()
        end
        local vn = transform(f, nx, mayEdge)
        for q = 1, NV do out[NA + q] = vn[q] end
        for q = 1, NA do out[NA + NV + q] = un[q] end
        return table.unpack(out)
      end)}
      local acc = {}
      for q = 1, NA do acc[q] = fin[q] end
      return acc
    end
    local acc = {jitkc.if_(itemEdge, function() return table.unpack(chunks(true)) end,
                           function() return table.unpack(chunks(false)) end)}

    -- Epilogue, this wave's part: Z0 = M0 + M1 + M2 and Z1 = M1 - M2 - M3 over its bins, to LDS. Its lane offsets
    -- derive from an opaque copy of the thread id: hoisted out of the item loop they would stay live across the
    -- channel loop.
    local etid = jitkc.opaque(tid)
    local eln = A:lanes(etid % 32)
    local ecol = etid % 16
    for m = 0, MT - 1 do
      for e = 0, A.acc_slots - 1 do
        local z0, z1
        for b = 0, BINS - 1 do
          local j = B0 + b
          local mv = acc[b * MT + m + 1]:extract(e)
          if j < 3 then z0 = z0 and (z0 + mv) or mv end
          if j == 1 then
            z1 = z1 and (z1 + mv) or mv
          elseif j >= 2 then
            z1 = z1 and (z1 - mv) or -mv
          end
        end
        local row = A:c_row(eln, e)
        local kk, tl = m * 16 + row, tgi * 16 + ecol
        Zs[(((I * 2 + 0) * NJ + J) * BK + kk) * BT + tl] = z0 or zero
        Zs[(((I * 2 + 1) * NJ + J) * BK + kk) * BT + tl] = z1 or zero
      end
    end
  end

  jitkc.for_(jitkc.block_id(0), items, jitkc.num_groups(0), function(item)
    -- One body a (row, part) (wave-uniform branches); every wave decodes the same item.
    for wi = 0, WPG - 1 do
      local I, J = wi // NJ, wi % NJ
      jitkc.if_(w:eq(wi), function() body(I, J, item) end)
    end
    local kb = item % nKB
    local tb = (item / nKB) % nTB
    local g = (item / nKB) / nTB
    local k0, t0 = kb * BK, tb * BT
    jitkc.barrier("lds")
    local etid = jitkc.opaque(tid)
    for it = 0, (BK * BT) // THREADS - 1 do
      local pi = etid + it * THREADS
      local kk, ttl = pi / BT, pi % BT
      local k, t2 = k0 + kk, t0 + ttl
      jitkc.if_(jitkc.and_(k:lt(cgo), t2:lt(E.tiles)), function()
        local z = {}
        for i = 0, 3 do
          z[i] = {}
          for s = 0, 1 do
            local sum
            for j = 0, NJ - 1 do
              local x = Zs[(((i * 2 + s) * NJ + j) * BK + kk) * BT + ttl]
              sum = sum and (sum + x) or x
            end
            z[i][s] = sum
          end
        end
        local twc = t2 % E.tw
        local r1 = t2 / E.tw
        local thc, img = r1 % E.th, r1 / E.th
        local yv = {}
        for r = 0, 1 do
          for s = 0, 1 do
            yv[r * 2 + s] = r == 0 and (z[0][s] + z[1][s] + z[2][s]) or (z[1][s] - z[2][s] - z[3][s])
          end
        end
        local outs = {}
        local function at(kx)
          local oh, ow = thc * 2 + kx.r, twc * 2 + kx.s
          return {img = img, kk = g * cgo + k, oh = oh, ow = ow, ok = jitkc.and_(oh:lt(E.ho), ow:lt(E.wo))}
        end
        for r = 0, 1 do
          for s = 0, 1 do outs[#outs + 1] = {v = yv[r * 2 + s], key = {r = r, s = s}, at = at} end
        end
        MP.guard(E, 0, outs, function()
          for r = 0, 1 do
            for s = 0, 1 do
              local oh, ow = thc * 2 + r, twc * 2 + s
              jitkc.if_(jitkc.and_(oh:lt(E.ho), ow:lt(E.wo)), function()
                MP.store_out(E, 0, img, g * cgo + k, oh, ow, yv[r * 2 + s])
              end)
            end
          end
        end)
      end)
    end
    jitkc.barrier("lds")
  end)
end

function M.run(E)
  if E.knob.stage == "main" then
    main_stage(E)
  elseif E.knob.stage == "filter" then
    WM.filter(E)
  else
    jitkc.require(false, "conv_winograd wreg: no stage " .. tostring(E.knob.stage))
  end
end

return M
