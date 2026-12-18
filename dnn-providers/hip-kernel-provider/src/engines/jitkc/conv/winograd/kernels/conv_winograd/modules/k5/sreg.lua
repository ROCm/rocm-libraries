-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k5.sreg: the fused VALU Winograd F(2,3) with register operands (port of the hip kernel provider's
-- ConvWinogradSreg.h: k5SregConv, K5_SREG_UNROLL 2), wave64 gfx9: the transformed input never leaves the lane that
-- made it and the transformed filter is a wave-uniform operand through the scalar cache. f32 (FMA) and f16
-- (v_dot2_f32_f16 on channel pairs; f16math: the input transform in packed f16).
--
--   jitkc.import("k5.sreg").run(E)   -- stage main only; the filter pass is k5.fused's (the same U layout)
--
-- Work item = (group, BK out channels, 64 tiles); 4 waves, one per transform row i (bins 4i .. 4i + 3); lane = tile.
-- Per channel (f16: channel pair) the lane loads its two input rows (the row-i combination of B^T), transforms them
-- into its 4 bins, and accumulates acc[bin][k] += U[bin][k][c] V[bin] over the BK out channels, U uniform across the
-- wave (one 16-dword scalar load a bin). No LDS and no barrier in the channel loop; the next channel's rows load
-- while this one computes. Epilogue: Z = M A per row in registers, then A^T over the rows through LDS.
-- The input rows are W-contiguous (s_w 1; the engine stages other layouts), read through the other strides.

local W = jitkc.import("k5.wino")
local MP = jitkc.import("k5.multipass")
local buffer = jitkc.import("std.buffer")

local M = {}

local I32, F32 = "i32", "f32"
local OOB = 0x40000000

-- B^T row i: (RA, RB, PLUS): row0 = d0 - d2, row1 = d1 + d2, row2 = d2 - d1, row3 = d1 - d3.
local ROWS = {[0] = {0, 2, false}, {1, 2, true}, {2, 1, false}, {1, 3, false}}

local function half_f32(word, hi)
  local h = hi and jitkc.ushr(word, 16) or (word & 0xffff)
  return h:trunc("i16"):bitcast("f16"):cast(F32)
end

local function main_stage(E)
  local knob = E.knob
  local DT = knob.dtype
  local HALF = DT == "f16"
  local F16MATH = knob.f16math == 1
  local VW = HALF and 2 or 1
  local BK, BT, THREADS = knob.bk, 64, 256
  jitkc.require(jitkc.block_size(0) == THREADS and target.wave_size == 64, "conv_winograd sreg: 4 waves of 64")
  local EB = HALF and 2 or 4
  local cgi, cgo = E.ci / E.G, E.co / E.G
  local cgiV = (cgi + (VW - 1)) / VW
  local nKB = (cgo + (BK - 1)) / BK
  local nTB = (E.tiles + (BT - 1)) / BT
  local items = E.G * nKB * nTB
  local sn, sc, sh = E.s_n:trunc(I32), E.s_c:trunc(I32), E.s_h:trunc(I32)
  local inElems = (E.ni - 1) * sn + (E.ci - 1) * sc + (E.hi - 1) * sh + E.wi
  local rIn = buffer.resource(E.src, (inElems * EB + 3) / 4 * 4)
  local U = E.u:bitcast("ptr<i32,global>")
  local Zs = jitkc.lds(F32, 8 * BK * BT, {name = "sregz"})
  local tid = jitkc.thread_id(0)
  local lane = tid % 64
  local wave = jitkc.uniform(tid / 64)
  local OOBv = jitkc.const(I32, OOB)
  local zero = jitkc.const(F32, 0.0)

  local function body(I, item)
    local RA, RB, PLUS = ROWS[I][1], ROWS[I][2], ROWS[I][3]
    local kb = item % nKB
    local r0 = item / nKB
    local tb = r0 % nTB
    local g = r0 / nTB
    local k0, t0 = kb * BK, tb * BT
    local t = t0 + lane
    local tOk = t:lt(E.tiles)
    local tt = jitkc.select(tOk, t, jitkc.const(I32, 0))
    local twc = tt % E.tw
    local rr = tt / E.tw
    local thc, img = rr % E.th, rr / E.th
    local ih0, iw0 = thc * 2 - E.ph, twc * 2 - E.pw
    local base = img * sn + g * cgi * sc + iw0
    local rowA = jitkc.and_(tOk, jitkc.and_((ih0 + RA):ge(0), (ih0 + RA):lt(E.hi)))
    local rowB = jitkc.and_(tOk, jitkc.and_((ih0 + RB):ge(0), (ih0 + RB):lt(E.hi)))
    local eA = base + (ih0 + RA) * sh
    local eB = base + (ih0 + RB) * sh
    local cv = {}
    for j = 0, 3 do cv[j] = jitkc.and_(tOk, jitkc.and_((iw0 + j):ge(0), (iw0 + j):lt(E.wi))) end
    local perImage = E.th * E.tw
    local imgFirst = t0 / perImage
    local imgLast = jitkc.min(t0 + BT, E.tiles) - 1
    imgLast = imgLast / perImage
    -- Items within reach of either end of the input read per element: the group's first element of the first image
    -- near the start, or the element past the last row of its last channel in the last image near the end (through
    -- every stride, so any W-contiguous layout holds).
    local itemEdge = jitkc.or_((imgFirst * sn + g * cgi * sc):lt(E.pw + 16),
                               (imgLast * sn + (g * cgi + cgi - 1) * sc + (E.hi - 1) * sh + E.wi + 8):gt(inElems))

    -- One input row of one channel: 4 dwords as loaded (f16: 3 aligned dwords and the half shift).
    local function loadRow(e, ok, c, edge)
      local cok = jitkc.and_(ok, c:lt(cgi))
      -- edge: a jkl boolean (one copy of the channel loop each, as the original's two instantiations).
      local function slow()
        local w = {}
        for j = 0, 3 do
          local el = e + c * sc + j
          local off = jitkc.select(jitkc.and_(cok, el:ge(0)), el * EB, OOBv)
          w[j] = HALF and rIn:load(off, "i16"):ucast(I32) or rIn:load(off, I32)
        end
        if HALF then
          return jitkc.vec(w[0] | (w[1] << 16), w[2] | (w[3] << 16), jitkc.const(I32, 0), jitkc.const(I32, 0)),
                 jitkc.const(I32, 0)
        end
        return jitkc.vec(w[0], w[1], w[2], w[3]), jitkc.const(I32, 0)
      end
      local function fast()
        local so = c * (sc * EB)
        if HALF then
          local b = e * 2 + (so & 2)
          local x = rIn:load(jitkc.select(cok, b & -4, OOBv), "vec<i32,3>", so & -4)
          return jitkc.vec(x:extract(0), x:extract(1), x:extract(2), jitkc.const(I32, 0)), (b & 2) * 8
        end
        return rIn:load(jitkc.select(cok, e * 4, OOBv), "vec<i32,4>", so), jitkc.const(I32, 0)
      end
      if edge then return slow() end
      return fast()
    end
    local function fetch(cvi, edge)
      local f = {}
      if HALF then
        for e = 0, 1 do
          local wa, sa = loadRow(eA, rowA, cvi * 2 + e, edge)
          local wb, sb = loadRow(eB, rowB, cvi * 2 + e, edge)
          f[#f + 1] = wa; f[#f + 1] = sa; f[#f + 1] = wb; f[#f + 1] = sb
        end
      else
        local wa = loadRow(eA, rowA, cvi, edge)
        local wb = loadRow(eB, rowB, cvi, edge)
        f = {wa, jitkc.const(I32, 0), wb, jitkc.const(I32, 0)}
      end
      return f
    end
    local function alignbit(hi, lo, s) return jitkc.intrinsic("llvm.fshr.i32", I32, hi, lo, s) end
    local function compute(cvi, f, acc)
      local vb = {}
      if HALF then
        local ra, rb = {}, {}
        for e = 0, 1 do
          local wa, sa, wb, sb = f[e * 4 + 1], f[e * 4 + 2], f[e * 4 + 3], f[e * 4 + 4]
          ra[e] = {[0] = alignbit(wa:extract(1), wa:extract(0), sa), alignbit(wa:extract(2), wa:extract(1), sa)}
          rb[e] = {[0] = alignbit(wb:extract(1), wb:extract(0), sb), alignbit(wb:extract(2), wb:extract(1), sb)}
        end
        if F16MATH then
          local H2 = "vec<f16,2>"
          local function msk(lo, hi)
            return jitkc.select(lo, jitkc.const(I32, 0xffff), jitkc.const(I32, 0))
                   | jitkc.select(hi, jitkc.const(I32, -65536), jitkc.const(I32, 0))
          end
          local m01, m23 = msk(cv[0], cv[1]), msk(cv[2], cv[3])
          local tc = {}
          for e = 0, 1 do
            local a01, a23 = ra[e][0]:bitcast(H2), ra[e][1]:bitcast(H2)
            local b01, b23 = rb[e][0]:bitcast(H2), rb[e][1]:bitcast(H2)
            tc[e] = {[0] = ((PLUS and (a01 + b01) or (a01 - b01)):bitcast(I32) & m01):bitcast(H2),
                     ((PLUS and (a23 + b23) or (a23 - b23)):bitcast(I32) & m23):bitcast(H2)}
          end
          local p0 = jitkc.shuffle(tc[0][0], tc[1][0], {0, 2})
          local p1 = jitkc.shuffle(tc[0][0], tc[1][0], {1, 3})
          local p2 = jitkc.shuffle(tc[0][1], tc[1][1], {0, 2})
          local p3 = jitkc.shuffle(tc[0][1], tc[1][1], {1, 3})
          vb = {[0] = (p0 - p2):bitcast(I32), (p1 + p2):bitcast(I32), (p2 - p1):bitcast(I32), (p1 - p3):bitcast(I32)}
        else
          local o = {}
          for e = 0, 1 do
            local tcol = {}
            for j = 0, 3 do
              local af = half_f32(ra[e][j >> 1], (j & 1) == 1)
              local bf = half_f32(rb[e][j >> 1], (j & 1) == 1)
              tcol[j] = jitkc.select(cv[j], PLUS and (af + bf) or (af - bf), zero)
            end
            o[e] = {[0] = tcol[0] - tcol[2], tcol[1] + tcol[2], tcol[2] - tcol[1], tcol[1] - tcol[3]}
          end
          for j = 0, 3 do vb[j] = jitkc.vec(o[0][j]:cast("f16"), o[1][j]:cast("f16")):bitcast(I32) end
        end
      else
        local wa, wb = f[1], f[3]
        local tcol = {}
        for j = 0, 3 do
          local af, bf = wa:extract(j):bitcast(F32), wb:extract(j):bitcast(F32)
          tcol[j] = jitkc.select(cv[j], PLUS and (af + bf) or (af - bf), zero)
        end
        vb = {[0] = tcol[0] - tcol[2], tcol[1] + tcol[2], tcol[2] - tcol[1], tcol[1] - tcol[3]}
      end
      -- acc[b][k] += U[g][4 I + b][cvi][k0 + k] V[b]; U wave-uniform: one BK-dword scalar load a bin.
      local uBase = jitkc.uniform(((g * 16 + 4 * I) * cgiV + cvi) * cgo + k0)
      local binStride = cgiV * cgo
      for b = 0, 3 do
        local uv = U:load(uBase + binStride * b, "vec<i32," .. BK .. ">", {md = "invariant_load", align = 4})
        for k = 0, BK - 1 do
          local u = uv:extract(k)
          local x = acc[b * BK + k + 1]
          if HALF then
            acc[b * BK + k + 1] = jitkc.intrinsic("llvm.amdgcn.fdot2", F32, u:bitcast("vec<f16,2>"),
                                                  vb[b]:bitcast("vec<f16,2>"), x, false)
          else
            acc[b * BK + k + 1] = jitkc.fma(u:bitcast(F32), vb[b], x)
          end
        end
      end
      return acc
    end

    local function channels(edge)
      local acc0 = {}
      for q = 1, 4 * BK do acc0[q] = zero end
      local first = fetch(jitkc.const(I32, 0), edge)
      local NF = #first
      local init = {}
      for q = 1, #acc0 do init[q] = acc0[q] end
      for q = 1, NF do init[#init + 1] = first[q] end
      local fin = {jitkc.for_(0, cgiV, 1, init, function(cvi, ...)
        local cur = {...}
        local acc, f = {}, {}
        for q = 1, 4 * BK do acc[q] = cur[q] end
        for q = 1, NF do f[q] = cur[4 * BK + q] end
        local nxt = fetch(jitkc.min(cvi + 1, cgiV - 1), edge)
        acc = compute(cvi, f, acc)
        local out = {}
        for q = 1, 4 * BK do out[q] = acc[q] end
        for q = 1, NF do out[#out + 1] = nxt[q] end
        return table.unpack(out)
      end)}
      local acc = {}
      for q = 1, 4 * BK do acc[q] = fin[q] end
      return table.unpack(acc)
    end
    -- One copy of the channel loop for edge items (per-element loads), one without the test.
    local fin = {jitkc.if_(itemEdge, function() return channels(true) end, function() return channels(false) end)}

    for k = 0, BK - 1 do
      local a0, a1, a2, a3 = fin[k + 1], fin[BK + k + 1], fin[2 * BK + k + 1], fin[3 * BK + k + 1]
      Zs[((I * 2 + 0) * BK + k) * BT + lane] = a0 + a1 + a2
      Zs[((I * 2 + 1) * BK + k) * BT + lane] = a1 - a2 - a3
    end
    return k0, t0, g
  end

  -- PyTorch's NaN / Inf: each item's stores fold into a probe and the wave's flag; the fix-up runs after the loop.
  MP.sticky_begin(E)
  jitkc.for_(jitkc.block_id(0), items, jitkc.num_groups(0), function(item)
    local k0, t0, g
    -- One body a transform row (wave-uniform branches); every wave decodes the same item.
    for I = 0, 3 do
      jitkc.if_(wave:eq(I), function() body(I, item) end)
    end
    local kb = item % nKB
    local tb = (item / nKB) % nTB
    g = (item / nKB) / nTB
    k0, t0 = kb * BK, tb * BT
    jitkc.barrier("lds")
    MP.sticky_stores(E, function()
      local per = (BK * BT) // THREADS
      for it = 0, per - 1 do
        local pi = tid + it * THREADS
        local kk, ttl = pi / BT, pi % BT
        local k, t2 = k0 + kk, t0 + ttl
        jitkc.if_(jitkc.and_(k:lt(cgo), t2:lt(E.tiles)), function()
          local z = {}
          for i = 0, 3 do
            z[i] = {}
            for s = 0, 1 do z[i][s] = Zs[((i * 2 + s) * BK + kk) * BT + ttl] end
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
          for r = 0, 1 do
            for s = 0, 1 do
              local oh, ow = thc * 2 + r, twc * 2 + s
              jitkc.if_(jitkc.and_(oh:lt(E.ho), ow:lt(E.wo)), function()
                MP.store_out(E, 0, img, g * cgo + k, oh, ow, yv[r * 2 + s])
              end)
            end
          end
        end)
      end
    end)
    jitkc.barrier("lds")
  end)
  -- The fix-up re-walks the lane's outputs (the loop's item order and epilogue mapping, rolled).
  local per = (BK * BT) // THREADS
  MP.sticky_end(E, 0, function(visit)
    local t3 = MP.thread_after(E)
    jitkc.for_(jitkc.block_id(0), items, jitkc.num_groups(0), function(item)
      local kb = item % nKB
      local tb = (item / nKB) % nTB
      local g = (item / nKB) / nTB
      local k0, t0 = kb * BK, tb * BT
      jitkc.for_(0, per, 1, function(it)
        local pi = t3 + it * THREADS
        local k, t2 = k0 + pi / BT, t0 + pi % BT
        jitkc.if_(jitkc.and_(k:lt(cgo), t2:lt(E.tiles)), function()
          local twc = t2 % E.tw
          local r1 = t2 / E.tw
          local thc, img = r1 % E.th, r1 / E.th
          jitkc.for_(0, 4, 1, function(q)
            visit(img, g * cgo + k, thc * 2 + (q >> 1), twc * 2 + (q & 1))
          end)
        end)
      end)
    end)
  end)
end

function M.run(E)
  if E.knob.stage == "main" then
    main_stage(E)
  elseif E.knob.stage == "filter" then
    jitkc.import("k5.fused").run(E)
  else
    jitkc.require(false, "conv_winograd sreg: no stage " .. tostring(E.knob.stage))
  end
end

return M
