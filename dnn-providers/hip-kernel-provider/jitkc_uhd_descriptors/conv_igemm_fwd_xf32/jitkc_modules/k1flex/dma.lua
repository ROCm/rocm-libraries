-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k1flex.dma: the K1 flex tile, LDS-DMA form (gfx950; the hip kernel provider's k1ConvFlex, ConvIgemmFlex.h,
-- CONV_IGEMM_FLEX 1), built for conv_igemm.jitkc (knob flex 1, atom mfma16x32).
--
--   jitkc.import("k1flex.dma").build(ctx)   -- ctx as k1flex.reg.build's
--
-- GEMM: rows 256 flattened output positions, columns BN (256, 192 or 128) output channels of one group, a
-- step one 64-channel slice (one 128-byte fibre a row) at one filter tap, slices outer and taps inner, so
-- consecutive steps read the same rows shifted by one tap (mostly L1 hits). 16-bit only, gfx950 16x16x32 atoms.
-- Both operands reach LDS by 16-byte buffer -> LDS DMA, no register staging: X rows keep their offset at tap
-- 0 and one in-image bit per tap of each axis (a step is a uniform delta and one mask test), W rows read the
-- forward K T R S C/g filter in place or backward data's staged [g][tap][c][k] copy. Granule g of row r at
-- slot g ^ (r % 8). Stages: two X tiles (32 KiB each) and three W tiles, separate LDS objects so each DMA is
-- tracked against its own stage; a step's first half issues the next step's X tile, its second half the W
-- tile of the step after next, so W (from L2) has a whole step to land.
-- Waves: two groups of four, the BN / 2-channel halves (ping-pong); a wave owns 64 positions x BN / 2
-- channels. A step is two halves of 32 channels, each "fragment reads, DMA issue | barrier | MMAs at
-- raised priority | barrier", the second group one barrier behind. The loop body is six steps (two X and
-- three W stages rotate); split bounds are multiples of six but the last, and steps past the range load
-- zeros.
-- Epilogue (k1flex.common): BN 256 / 128, unsplit, 8-channel aligned runs: each wave stages its tile in the
-- free stages and stores whole 16-byte runs of a position's channels (the original's); otherwise four channels a
-- lane straight from the accumulators.

local M = {}

local sched = jitkc.import("std.sched")
local buffer = jitkc.import("std.buffer")
local C = jitkc.import("k1flex.common")

function M.build(ctx)
  local DT, BN = ctx.dt, ctx.bn
  jitkc.require(target.name == "gfx950", "the LDS-DMA flex tile is a gfx950 form")
  jitkc.require(DT ~= "f32" and (BN == 256 or BN == 192 or BN == 128) and ctx.bk == 64 and not ctx.direct,
                "LDS-DMA flex tile: 16-bit, 64-channel steps, 256 / 192 / 128 columns, the staged filter")
  local WAVE, DIM, KS, GR = 64, 16, 64, 8
  local NG, NGW = 256 * GR, BN * GR
  local RPI = WAVE // GR                         -- rows a DMA instruction
  local IPW, IPWW = 256 // RPI // 8, BN // RPI // 8
  local WM, WN = 64, BN // 2
  local FM, FN = WM // DIM, WN // DIM
  local MMA = jitkc.import("std.mfma").atom{ab = DT, shape = "16x16x32"}
  local R16 = "vec<i32,4>"
  local FRAG = MMA.frag_type

  local S = C.setup(ctx, {bn = BN, ks = KS, round = 6})
  local lane, wave, grp, wx, n0 = S.lane, S.wave, S.grp, S.wx, S.n0
  local red, ncols, vEnd = S.red, S.ncols, S.vEnd
  local xr, wr = S.xr, S.wr
  local sx = {jitkc.lds("i32", NG * 4), jitkc.lds("i32", NG * 4)}
  local sw = {jitkc.lds("i32", NGW * 4), jitkc.lds("i32", NGW * 4), jitkc.lds("i32", NGW * 4)}

  -- X rows of this lane: 32 wave + 8 i + lane / 8, granule slot lane % 8 (granule (lane % 8) ^ (lane / 8)).
  local gran = ((lane % GR) ~ (lane / GR)) * 8
  local xOff, xMask = {}, {}
  for i = 0, IPW - 1 do
    local _
    _, xOff[i], xMask[i] = S.row(wave * 32 + RPI * i + lane / GR)
  end
  local wOff, wOk = {}, {}
  for i = 0, IPWW - 1 do
    local n = n0 + IPWW * RPI * wave + RPI * i + lane / GR
    wOk[i] = n:lt(ncols)
    wOff[i] = S.wGroupBase + jitkc.select(wOk[i], n * S.wRowStride, 0)
  end
  -- The cursors' wraps as uniform branches (the original's nesting) on the 128- and 192-wide tiles: 77 fewer SALU a
  -- six-step body (462 -> 385 on 192, the original's 396) for 28 VGPRs, within the 256 these 8-wave blocks keep
  -- (one a CU by LDS). The 256-wide tile keeps the selects: as branches it spills.
  local BRANCHY = BN ~= 256
  local cx, cw = C.cursor(S, S.vFirst, BRANCHY), C.cursor(S, S.vFirst, BRANCHY)
  local function dmaX(xs)
    local v, qt, qr, qs, c0 = cx.get()
    local xDelta = S.xDeltaOf(qt, qr, qs, c0)
    local one = jitkc.const("i32", 1)
    local bits = (one << qt) | (one << (qr + 10)) | (one << (qs + 20))
    local cok = jitkc.and_(v:lt(vEnd), (c0 + gran):lt(red))
    for i = 0, IPW - 1 do
      local ok = jitkc.and_(cok, (xMask[i] & bits):eq(bits))
      xr:load_lds(xs:at((IPW * wave + i) * WAVE * 4), 16, buffer.masked((xOff[i] + xDelta + gran) * 2, ok))
    end
    cx.advance()
  end
  local function dmaW(ws)
    local v, qt, qr, qs, c0 = cw.get()
    local wDelta = S.tapOf(qt, qr, qs) * S.wTapStride + c0
    local cok = jitkc.and_(v:lt(vEnd), (c0 + gran):lt(red))
    for i = 0, IPWW - 1 do
      wr:load_lds(ws:at((IPWW * wave + i) * WAVE * 4), 16,
                  buffer.masked((wOff[i] + wDelta + gran) * 2, jitkc.and_(cok, wOk[i])))
    end
    cw.advance()
  end

  local acc = {}
  for i = 0, FM - 1 do
    acc[i] = {}
    for j = 0, FN - 1 do acc[i][j] = jitkc.var(MMA.acc_type, MMA:zero_acc()) end
  end
  local fr16, fg = lane % DIM, lane / DIM
  local xRow0, wRow0 = wx * WM + fr16, grp * WN + fr16
  local function at(r, hf) return r * GR + ((4 * hf + fg) ~ (fr16 % 8)) end
  -- One half step: fragment reads of 32 channels, then the DMA issue and waits (mid), then the MMAs.
  local function half(xs, ws, hf, mid)
    local xf, wf = {}, {}
    for i = 0, FM - 1 do xf[i] = MMA:operand(xs:load(at(xRow0 + i * DIM, hf) * 4, R16, 16):bitcast(FRAG)) end
    for j = 0, FN - 1 do wf[j] = MMA:operand(ws:load(at(wRow0 + j * DIM, hf) * 4, R16, 16):bitcast(FRAG)) end
    sched.fence()
    mid()
    jitkc.wait{lgkm = 0}
    C.barrier()
    jitkc.setprio(1)
    for j = 0, FN - 1 do
      for i = 0, FM - 1 do acc[i][j]:set(MMA:mma(wf[j], xf[i], acc[i][j]:get())) end
    end
    sched.fence()
    jitkc.setprio(0)
    C.barrier()
  end
  local function step(xs, ws, dxs, dws)
    half(xs, ws, 0, function() dmaX(dxs) end)
    half(xs, ws, 1, function()
      dmaW(dws)
      jitkc.wait{vm = IPWW}
    end)
  end

  -- Prologue: X and W of the first step, W of the next; the second group one barrier behind.
  dmaX(sx[1])
  dmaW(sw[1])
  dmaW(sw[2])
  jitkc.wait{vm = IPWW}
  C.barrier()
  jitkc.if_(grp:eq(1), C.barrier)
  -- Step v reads X stage (v - first) % 2 and W stage (v - first) % 3; bodies of six steps.
  jitkc.for_(S.vFirst, vEnd, 6, function()
    step(sx[1], sw[1], sx[2], sw[3])
    step(sx[2], sw[2], sx[1], sw[1])
    step(sx[1], sw[3], sx[2], sw[2])
    step(sx[2], sw[1], sx[1], sw[3])
    step(sx[1], sw[2], sx[2], sw[1])
    step(sx[2], sw[3], sx[1], sw[2])
  end)
  jitkc.if_(grp:eq(0), C.barrier)
  jitkc.wait{vm = 0}
  -- The staged epilogue's regions (BN 256: two waves a 32 KiB stage; 128: four; 192's 12-granule rows store
  -- directly): a wave's 64 positions x BN / 2 channels.
  local stage
  if BN ~= 192 then
    stage = function(w)
      if BN == 256 then
        local r = jitkc.select(w:lt(2), sx[1], jitkc.select(w:lt(4), sx[2], jitkc.select(w:lt(6), sw[1], sw[2])))
        return r:at((w % 2) * (NG // 2) * 4)
      end
      return jitkc.select(w:lt(4), sx[1], sx[2]):at((w % 4) * (NG // 4) * 4)
    end
  end
  C.epilogue(S, {mma = MMA, acc = acc, wm = WM, wn = WN, fm = FM, fn = FN, stage = stage})
end

return M
