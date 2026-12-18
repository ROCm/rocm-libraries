-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.taptiled: conv_wrw's tap-tiled GEMM (loop 12), a port of the hip kernel provider's k3WrwTapTiled
-- (ConvWrwCore.h, its gfx1250 bring-up). Runtime filter, strides, dilations and padding; packed NCHW or NHWC.
--
--   jitkc.import("k3.taptiled").run(E)   -- E: the descriptor's params by name, plus E.knob
--
-- The GEMM's N axis is the flattened (filter tap, input channel) column, tap-major: column = tap C/G + c. A block owns
-- bk output channels (k0..) by bc columns (col0..) of group g, so a small-C layer's taps share one matrix fragment
-- (and one dy tile) instead of each tap padding its channels to a fragment. It walks the reduction steps
-- [bz sps, min((bz + 1) sps, steps)) of split bz, a step bq consecutive flattened (n, oz, op, oq) positions
-- (loop 8's flat steps). Per step:
--   - the step's positions are decoded once into LDS (x image base, dy element offset or -1 past the end, and the
--     input coordinates at tap (0, 0, 0)), the original's position cache;
--   - A[k][q] (dy) and B[column][q] (x at the column's tap) are gathered element by element through 64-bit offsets
--     into LDS ([channel][position], pitch bq + 16 bytes), zero for padding, channel tails and positions past the end;
--     channels-last lanes take consecutive channels (a thread keeps its column's decode for every step),
--     channels-first lanes take consecutive positions;
--   - waves wk x wc multiply (std.mma: gfx1250's 16x16x32 fp16 / bf16 or exact 16x16x4 fp32 WMMA, every wave every
--     atom with full EXEC).
-- Output (k3.out): the f32 partial (or dw at one split) of each (tap, k, c), tap from the column.

local M = {}

function M.run(E)
  local kn = E.knob
  local I32, I64 = "i32", "i64"
  local DT = kn.dtype
  local EB = DT == "f32" and 4 or 2
  local CL = kn.layout == 1
  local TILE = kn.tile
  local BK, BC = TILE // 1000000000, TILE // 1000000 % 1000
  local WK, WC, BQ = TILE // 100000 % 10, TILE // 10000 % 10, TILE % 10000
  local mma = jitkc.import("std.mma")
  local A = mma.atom{ab = DT, acc = "f32"}
  local WAVE, DIM, KA, KPL = A.wave, A.m, A.k, A.k_per_lane
  local THREADS = WK * WC * WAVE
  jitkc.require(target.wmma_layout == "gfx1250" and WAVE == 32 and jitkc.block_size(0) == THREADS,
                "conv_wrw taptiled: gfx1250's native atoms, wk x wc waves")
  local WTK, WTC = BK // WK, BC // WC
  local FK, FC = WTK // DIM, WTC // DIM
  local QL = math.min(BQ, THREADS)
  jitkc.require(BK % (WK * DIM) == 0 and BC % (WC * DIM) == 0 and BQ % KA == 0 and THREADS % BK == 0
                and THREADS % BC == 0 and THREADS % QL == 0 and BQ % QL == 0,
                "conv_wrw taptiled: whole fragments and load groups")
  local LD = BQ + 16 // EB
  local lds = jitkc.lds(DT, (BK + BC) * LD, {name = "k3t"})
  local AB, BB = 0, BK * LD
  local pX = jitkc.lds(I64, BQ, {name = "k3tx"})     -- x image base (n x_sn + g C/G x_sc)
  local pY = jitkc.lds(I64, BQ, {name = "k3ty"})     -- dy element offset at channel k0, or -1
  local pD = jitkc.lds(I32, BQ, {name = "k3td"})     -- oz sd - pd
  local pH = jitkc.lds(I32, BQ, {name = "k3th"})     -- op sh - ph
  local pW = jitkc.lds(I32, BQ, {name = "k3tw"})     -- oq sw - pw
  local function wide(v) return v:cast(I64) end

  local C, K, G = E.C, E.K, E.G
  local cg, kg = C / G, K / G
  local taps = E.T * E.R * E.S
  local columns = taps * cg
  local tid = jitkc.thread_id(0)
  local kt = (kg + (BK - 1)) / BK
  local bx, bz = jitkc.block_id(0), jitkc.block_id(2)
  local g = jitkc.block_id(1)
  local ctile = bx / kt
  local k0 = (bx - ctile * kt) * BK
  local col0 = ctile * BC
  local positions = wide(E.N) * wide(E.Z) * wide(E.P) * wide(E.Q)
  local steps = (positions + (BQ - 1)) / BQ
  local begin = wide(bz) * wide(E.sps)
  local fin = jitkc.min(begin + wide(E.sps), steps)
  local zeroT = jitkc.const(DT, 0.0)

  -- A column's tap offsets and channel offset.
  local function columnOf(col)
    local live = col:lt(columns)
    local cc = jitkc.select(live, col, jitkc.const(I32, 0))
    local tap = cc / cg
    local c = cc - tap * cg
    local fs = tap % E.S
    local fr = (tap / E.S) % E.R
    local ft = tap / (E.S * E.R)
    return live, wide(c) * E.x_sc, ft * E.dil_d, fr * E.dil_h, fs * E.dil_w
  end
  local function xAt(q, live, cOff, td, th, tw)
    local id, ih, iw = pD[q] + td, pH[q] + th, pW[q] + tw
    local ok = jitkc.and_(jitkc.and_(live, pY[q]:ge(0)),
                          jitkc.and_(jitkc.and_(jitkc.and_(id:ge(0), id:lt(E.D)), jitkc.and_(ih:ge(0), ih:lt(E.H))),
                                     jitkc.and_(iw:ge(0), iw:lt(E.W))))
    local off = pX[q] + cOff + wide(id) * E.x_sd + wide(ih) * E.x_sh + wide(iw) * E.x_sw
    return jitkc.select(ok, E.x[jitkc.select(ok, off, jitkc.const(I64, 0))], zeroT)
  end
  local function dyAt(q, ch)
    local yp = pY[q]
    local ok = jitkc.and_(yp:ge(0), (k0 + ch):lt(kg))
    local off = yp + wide(ch) * E.y_sk
    return jitkc.select(ok, E.y[jitkc.select(ok, off, jitkc.const(I64, 0))], zeroT)
  end
  -- Channels-last: this thread's column, decoded once.
  local bcol = tid % BC
  local bLive, bcOff, bd, bh, bw = columnOf(col0 + bcol)

  local lane = tid % WAVE
  local wave = jitkc.uniform(tid / WAVE)
  local wk, wc = wave / WC, wave % WC
  local ln = A:lanes(lane)
  local kb = A:k0(ln)   -- a run of K (positions) from k0, both operands (std.mma)
  local FALIGN = math.min(16, KPL * EB)
  local aBase = AB + (wk * WTK + ln.idx) * LD + kb
  local bBase = BB + (wc * WTC + ln.idx) * LD + kb
  local acc = {}
  for x = 0, FK - 1 do
    acc[x] = {}
    for y = 0, FC - 1 do acc[x][y] = jitkc.var(A.acc_type, A:zero_acc()) end
  end

  jitkc.for_(begin, fin, 1, function(step)
    local q0 = step * BQ
    -- The position cache.
    for q = 0, BQ - 1, THREADS do
      local qi = tid + q
      jitkc.if_(qi:lt(BQ), function()
        local pos = q0 + wide(qi)
        local live = pos:lt(positions)
        local p = jitkc.select(live, pos, jitkc.const(I64, 0))
        local ow = (p % wide(E.Q)):trunc(I32)
        p = p / wide(E.Q)
        local oh = (p % wide(E.P)):trunc(I32)
        p = p / wide(E.P)
        local od = (p % wide(E.Z)):trunc(I32)
        local n = p / wide(E.Z)
        pX[qi] = n * E.x_sn + wide(g * cg) * E.x_sc
        pY[qi] = jitkc.select(live, n * E.y_sn + wide(g * kg + k0) * E.y_sk + wide(od) * E.y_sz + wide(oh) * E.y_sp
                                    + wide(ow) * E.y_sq, jitkc.const(I64, -1))
        pD[qi] = od * E.stride_d - E.pad_d
        pH[qi] = oh * E.stride_h - E.pad_h
        pW[qi] = ow * E.stride_w - E.pad_w
      end)
    end
    jitkc.barrier("lds")
    if CL then
      local ach = tid % BK
      for q = 0, BQ - 1, THREADS // BK do
        local qi = tid / BK + q
        jitkc.if_(qi:lt(BQ), function() lds[AB + ach * LD + qi] = dyAt(qi, ach) end)
      end
      for q = 0, BQ - 1, THREADS // BC do
        local qi = tid / BC + q
        jitkc.if_(qi:lt(BQ), function() lds[BB + bcol * LD + qi] = xAt(qi, bLive, bcOff, bd, bh, bw) end)
      end
    else
      local qi = tid % QL
      for ch0 = 0, BK - 1, THREADS // QL do
        local ch = tid / QL + ch0
        for q = 0, BQ - 1, QL do
          jitkc.if_(ch:lt(BK), function() lds[AB + ch * LD + qi + q] = dyAt(qi + q, ch) end)
        end
      end
      for ch0 = 0, BC - 1, THREADS // QL do
        local ch = tid / QL + ch0
        jitkc.if_(ch:lt(BC), function()
          local live, cOff, td, th, tw = columnOf(col0 + ch)
          for q = 0, BQ - 1, QL do
            lds[BB + ch * LD + qi + q] = xAt(qi + q, live, cOff, td, th, tw)
          end
        end)
      end
    end
    jitkc.barrier("lds")
    for q = 0, BQ - 1, KA do
      local af = {}
      for x = 0, FK - 1 do af[x] = A:operand(lds:load(aBase + x * DIM * LD + q, A.frag_type, FALIGN)) end
      for y = 0, FC - 1 do
        local bf = A:operand(lds:load(bBase + y * DIM * LD + q, A.frag_type, FALIGN))
        for x = 0, FK - 1 do acc[x][y]:set(A:mma(af[x], bf, acc[x][y]:get())) end
      end
    end
    jitkc.barrier("lds")
  end)

  local OUT = jitkc.import("k3.out").writer(E, g, bz)
  for y = 0, FC - 1 do
    local col = col0 + wc * WTC + y * DIM + A:c_col(ln)
    jitkc.if_(col:lt(columns), function()
      local tap = col / cg
      local c = col - tap * cg
      local tb = OUT.tap(tap)
      for x = 0, FK - 1 do
        local v = acc[x][y]:get()
        for e = 0, A.acc_slots - 1 do
          local k = k0 + wk * WTK + x * DIM + A:c_row(ln, e)
          jitkc.if_(k:lt(kg), function() OUT.put(tb, k, c, v:extract(e)) end)
        end
      end
    end)
  end
end

return M
