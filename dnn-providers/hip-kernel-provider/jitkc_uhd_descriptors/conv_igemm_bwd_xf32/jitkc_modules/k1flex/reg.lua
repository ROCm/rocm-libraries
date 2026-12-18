-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k1flex.reg: the K1 flex tile, register-staged form (gfx942; the hip kernel provider's k1ConvFlexReg,
-- ConvIgemmFlexReg.h, CONV_IGEMM_FLEX 2), built for conv_igemm.jitkc (knob flex 1, atom mfma16).
--
--   return jitkc.import("k1flex.reg").build(ctx)   -- ctx: params, knobs and block ids, below
--
-- GEMM: rows are 256 flattened output positions (they run on across planes and images, so no spatial
-- tile is padded), columns BN (128 or 256) output channels of one group (backward data: input channels),
-- a step one KB-byte slice of reduction channels at one filter tap, slices outer and taps (t, r, s)
-- inner. KB is 128 (64 16-bit or 32 f32 channels), or 64 on the 16-bit 256 x 256 tile.
-- One LDS stage of X (256 rows) and W (BN rows) of KB-byte rows, GR = KB / 16 granules a row, granule g
-- of row r at slot g ^ key(r) (r % 8, or (r / 2) % 4 for four granules a row): the fragment reads of 16
-- consecutive rows cover the banks once. The next step's tile is prefetched into registers one step
-- ahead (16-byte buffer loads), so a load has a whole step to land.
-- Waves: two groups of four, the BN / 2-channel halves; a wave owns 64 positions x BN / 2 channels.
-- A step is four phases, each ended by a barrier, the second group one phase behind the first:
--   [mem A] every fragment read; [compute A] the first half's MMAs at raised priority; [mem B] the
--   group's share of the next step's tile from registers into the stage, then the loads of the step
--   after next (forward: only their offsets); [compute B] the second half's MMAs, forward issuing the
--   step after next's loads one per five MMAs (blocks of at most four splits or 32 steps and more).
-- A row keeps its offset at tap 0 and one in-image bit per tap of each axis (at most 10 taps an axis:
-- bits 0..9 depth, 10..19 height, 20..29 width), so a step's load is a uniform tap delta and one mask
-- test; forward rows that reach the input at every visited tap, on whole slices, drop the masks.
-- Backward data runs at unit stride only (one phase): the gather is the forward one over dy with the
-- padding negated and the taps reversed. Direct filter (wdirect 1): a thread's unit is KV k rows (a
-- dword) of one column granule of the K T R S C/g filter, stored per column into the forward stage.
-- Split-K: split z runs a contiguous range of the steps and stores fp32 partials (the plan's reduce).
-- Hardware facts: gfx942 MFMA 16x16x16 f16/bf16, 16x16x4 f32 (wave64); 64 KiB LDS.

local M = {}

local buffer = jitkc.import("std.buffer")
local sched = jitkc.import("std.sched")
local shuffle = jitkc.import("std.shuffle")
local C = jitkc.import("k1flex.common")
local flexBarrier = C.barrier

-- ctx fields: dt ("f32" | "f16" | "bf16"), fwd, direct, split, bn, bk (knobs); P (params: x w y N C K G D H
-- W Z P Q T R S pad_d.. stride_d.. dil_d..); bx, by, bz (block ids after the XCD order, bz the group);
-- splitIdx, nSplits (split); tid; hook(v, im, k, z, p, q, ok) -> v (the fused epilogue, forward).
function M.build(ctx)
  local P = ctx.P
  local DT, FWD, DIRECT, SPLIT = ctx.dt, ctx.fwd, ctx.direct, ctx.split
  local ES = DT == "f32" and 4 or 2
  local BN, BM, THREADS, WAVE, DIM = ctx.bn, 256, 512, 64, 16
  local KB = ctx.bk * ES
  local GE = 16 // ES                            -- elements a granule
  local GR = KB // 16                            -- granules a row
  local NH = GR // 4                             -- granule groups (one per four lane groups) a row
  local RPP = THREADS // GR                      -- rows a pass of the block's granule loads
  local KS = GR * GE                             -- reduction channels a step
  local NG, NGW = BM * GR, BN * GR
  local XL, WL = NG // THREADS, NGW // THREADS
  local WM, WN = BM // 4, BN // 2
  local FM, FN = WM // DIM, WN // DIM
  local KV = 4 // ES
  local KQ = KS // KV
  local WU = DIRECT and KQ * (BN // GE) // THREADS or 0
  local WR = DIRECT and WU * KV or WL
  jitkc.require(target.name == "gfx942", "the register-staged flex tile is a gfx942 form")
  jitkc.require((BN == 128 or BN == 256) and (GR == 8 or GR == 4) and XL >= 1 and WL >= 1, "flex tile")
  jitkc.require(not DIRECT or (GR == 8 and KQ == 32 and WU >= 1), "direct filter: 128-byte steps")
  local MMA = jitkc.import("std.mfma").atom{ab = DT, shape = DT == "f32" and "16x16x4" or "16x16x16"}
  local KPL = MMA.k_per_lane
  local MPG = GE // KPL                          -- MMAs a granule
  local R16 = "vec<i32,4>"

  local sx = jitkc.lds("i32", NG * 4)
  local sw = jitkc.lds("i32", NGW * 4)
  local function key(r)
    if GR == 8 then return r % 8 end
    return (r / 2) % 4
  end

  local S = C.setup(ctx, {bn = BN, ks = KS})
  local tid, g, n0, lane, grp, wx = S.tid, S.g, S.n0, S.lane, S.grp, S.wx
  local red, ncols, cg, kg, taps2 = S.red, S.ncols, S.cg, S.kg, S.taps2
  local q0, q1, r0, r1, vFirst, vEnd = S.q0, S.q1, S.r0, S.r1, S.vFirst, S.vEnd
  local xr, wr, filterTaps, wTapStride, wRowStride = S.xr, S.wr, S.filterTaps, S.wTapStride, S.wRowStride
  local xDeltaOf, tapOf = S.xDeltaOf, S.tapOf
  local rowT = tid / GR
  local gran = ((tid % GR) ~ key(rowT)) * GE    -- the thread's granule, in elements
  local xOff, xMask, live = {}, {}, {}
  for i = 0, XL - 1 do live[i], xOff[i], xMask[i] = S.row(rowT + RPP * i) end
  local wOff, wOk = {}, {}
  if DIRECT then
    for i = 0, WU - 1 do
      local u = tid + THREADS * i
      local n = n0 + (u / KQ) * GE
      wOk[i] = n:lt(ncols)
      wOff[i] = jitkc.select(wOk[i], (g * kg + (u % KQ) * KV) * filterTaps * cg + n, 0)
    end
  else
    local wGroupBase = S.wGroupBase
    for i = 0, WL - 1 do
      local n = n0 + rowT + RPP * i
      wOk[i] = n:lt(ncols)
      wOff[i] = wGroupBase + jitkc.select(wOk[i], n * wRowStride, 0)
    end
  end
  -- Forward fast offsets: whole slices and every live row in the image at every visited tap.
  local FASTOFF = FWD
  local fast, xB, wB
  local FAR = jitkc.const("i32", -0x80000000)
  if FASTOFF then
    local function bits(lo, hi, shift)
      return jitkc.for_(lo, hi, 1, {jitkc.const("i32", 0)}, function(q, m) return m | (jitkc.const("i32", 1) << (q + shift)) end)
    end
    local visited = bits(q0, q1, 0) | bits(r0, r1, 10) | bits(0, taps2, 20)
    local laneFast = (red % KS):eq(0)
    xB, wB = {}, {}
    for i = 0, XL - 1 do
      laneFast = jitkc.and_(laneFast, jitkc.or_(jitkc.not_(live[i]), (xMask[i] & visited):eq(visited)))
      xB[i] = jitkc.select(live[i], (xOff[i] + gran) * ES, FAR)
    end
    for i = 0, WL - 1 do wB[i] = jitkc.select(wOk[i], (wOff[i] + gran) * ES, FAR) end
    fast = shuffle.ballot(jitkc.not_(laneFast)):eq(0)
  end

  -- The load cursor: the step the next tile load fetches.
  local cur = C.cursor(S, vFirst, true)
  local rx, rw = {}, {}
  for i = 0, XL - 1 do rx[i] = jitkc.var(R16) end
  for i = 0, WR - 1 do rw[i] = jitkc.var(R16) end
  -- The cursor step's X and W granules into registers (zeros past the range), as byte offsets.
  local function offsets()
    local v, qt, qr, qs, c0 = cur.get()
    local xDelta = xDeltaOf(qt, qr, qs, c0)
    local tap = tapOf(qt, qr, qs)
    -- Masked: each row's in-image test of the step's taps, the slice and range tests.
    local function masked()
      local off = {}
      local inRange = v:lt(vEnd)
      local cok = jitkc.and_(inRange, (c0 + gran):lt(red))
      local bitsQ = (jitkc.const("i32", 1) << qt) | (jitkc.const("i32", 1) << (qr + 10)) | (jitkc.const("i32", 1) << (qs + 20))
      for i = 0, XL - 1 do
        local ok = jitkc.and_(cok, (xMask[i] & bitsQ):eq(bitsQ))
        off[i + 1] = buffer.masked((xOff[i] + xDelta + gran) * ES, ok)
      end
      if DIRECT then
        local kRow = filterTaps * cg
        local wDelta = tap * cg + c0 * kRow
        for i = 0, WU - 1 do
          local k = c0 + ((tid + THREADS * i) % KQ) * KV
          for e = 0, KV - 1 do
            local ok = jitkc.and_(inRange, jitkc.and_(wOk[i], (k + e):lt(red)))
            off[XL + i * KV + e + 1] = buffer.masked((wOff[i] + wDelta + e * kRow) * ES, ok)
          end
        end
      else
        local wDelta = tap * wTapStride + c0
        for i = 0, WL - 1 do
          off[XL + i + 1] = buffer.masked((wOff[i] + wDelta + gran) * ES, jitkc.and_(cok, wOk[i]))
        end
      end
      return table.unpack(off)
    end
    local off
    if FASTOFF then
      -- Fast: a per-row base plus the step's uniform delta (rows past the output and columns past the
      -- channels start past the buffer; loads past the last step read data no MMA uses). A uniform
      -- branch, as the original's: a select would run the masked form's per-row tests on every step too.
      off = {jitkc.if_(fast, function()
        local xDB = xDelta * ES
        local wDB = (tap * wTapStride + c0) * ES
        local o = {}
        for i = 0, XL - 1 do o[i + 1] = xB[i] + xDB end
        for i = 0, WL - 1 do o[XL + i + 1] = wB[i] + wDB end
        return table.unpack(o)
      end, masked)}
    else
      off = {masked()}
    end
    cur.advance()
    return off
  end
  local offv = {}
  for q = 0, XL + WR - 1 do offv[q] = jitkc.var("i32") end
  local function setOffsets()
    local off = offsets()
    for q = 0, XL + WR - 1 do offv[q]:set(off[q + 1]) end
  end
  local function issue(q)
    if q < XL then rx[q]:set(xr:load(offv[q]:get(), R16))
    else rw[q - XL]:set(wr:load(offv[q]:get(), R16)) end
  end
  local function load()
    setOffsets()
    for q = 0, XL + WR - 1 do issue(q) end
  end
  -- The registers into the stage: granule slot (row, tid % GR) is index tid + THREADS i.
  local function store()
    for i = 0, XL - 1 do sx:store((tid + THREADS * i) * 4, rx[i]:get(), 16) end
    if DIRECT then
      for i = 0, WU - 1 do
        local u = tid + THREADS * i
        local kLoc, nLoc = (u % KQ) * KV, (u / KQ) * GE
        for e = 0, GE - 1 do
          local n = nLoc + e
          local v
          if KV == 2 then
            local lo, hi = rw[i * KV]:get():extract(e // 2), rw[i * KV + 1]:get():extract(e // 2)
            if e % 2 == 0 then v = (lo & 0xFFFF) | (hi << 16)
            else v = jitkc.ushr(lo, 16) | (hi & -65536) end
          else
            v = rw[i]:get():extract(e)
          end
          sw:store((n * GR + ((kLoc / GE) ~ (n % 8))) * 4 + (kLoc % GE) / KV, v)
        end
      end
    else
      for i = 0, WL - 1 do sw:store((tid + THREADS * i) * 4, rw[i]:get(), 16) end
    end
  end

  local acc = {}
  for i = 0, FM - 1 do
    acc[i] = {}
    for j = 0, FN - 1 do acc[i][j] = jitkc.var(MMA.acc_type, MMA:zero_acc()) end
  end
  local fr16, fg = lane % DIM, lane / DIM
  local xRow0, wRow0 = wx * WM + fr16, grp * WN + fr16
  local function at(r, hf) return r * GR + ((4 * hf + fg) ~ key(r)) end
  local xf, wf = {}, {}
  for hf = 0, NH - 1 do
    xf[hf], wf[hf] = {}, {}
    for i = 0, FM - 1 do xf[hf][i] = jitkc.var(R16) end
    for j = 0, FN - 1 do wf[hf][j] = jitkc.var(R16) end
  end
  local VG = "vec<" .. DT .. "," .. GE .. ">"
  local PSF = 5
  -- The MMAs of compute phase p: granule group p (two a row) or the p-th half of each granule's MMAs
  -- (one group); with loads, one per PSF MMAs.
  local function mmas(p, loads)
    jitkc.setprio(1)
    local hf = NH == 2 and p or 0
    local EN = NH == 2 and MPG or MPG // 2
    local e0 = NH == 2 and 0 or p * EN
    local n, q = 0, 0
    local wsplit, xsplit = {}, {}
    for j = 0, FN - 1 do wsplit[j] = MMA:split(wf[hf][j]:get():bitcast(VG)) end
    for i = 0, FM - 1 do xsplit[i] = MMA:split(xf[hf][i]:get():bitcast(VG)) end
    for e = e0, e0 + EN - 1 do
      for j = 0, FN - 1 do
        for i = 0, FM - 1 do
          acc[i][j]:set(MMA:mma(wsplit[j][e + 1], xsplit[i][e + 1], acc[i][j]:get()))
          n = n + 1
          if loads and n % PSF == 0 and q < XL + WR then
            sched.fence()
            issue(q)
            q = q + 1
            sched.fence()
          end
        end
      end
    end
    if loads then
      while q < XL + WR do
        issue(q)
        q = q + 1
      end
    end
    sched.fence()
    jitkc.setprio(0)
  end

  -- Prologue: step vFirst into the stage, step vFirst + 1 into the registers; the second group starts
  -- one phase behind.
  load()
  jitkc.wait{vm = 0}
  store()
  load()
  jitkc.wait{lgkm = 0}
  flexBarrier()
  jitkc.if_(grp:eq(1), flexBarrier)
  local spread = FWD and jitkc.or_(SPLIT and ctx.nSplits:le(4) or jitkc.const("i1", 1), (vEnd - vFirst):ge(32)) or nil
  jitkc.for_(vFirst, vEnd, 1, function()
    -- [mem A]
    for hf = 0, NH - 1 do
      for i = 0, FM - 1 do xf[hf][i]:set(sx:load(at(xRow0 + i * DIM, hf) * 4, R16, 16)) end
      for j = 0, FN - 1 do wf[hf][j]:set(sw:load(at(wRow0 + j * DIM, hf) * 4, R16, 16)) end
    end
    jitkc.wait{lgkm = 0}
    flexBarrier()
    -- [compute A]
    mmas(0, false)
    flexBarrier()
    -- [mem B]: the next step's tile into the stage, then the loads of the step after next (forward:
    -- their offsets).
    jitkc.wait{vm = 0}
    store()
    if FWD then
      setOffsets()
      jitkc.if_(jitkc.not_(spread), function() for q = 0, XL + WR - 1 do issue(q) end end)
    else
      load()
    end
    jitkc.wait{lgkm = 0}
    flexBarrier()
    -- [compute B]
    if FWD then
      jitkc.if_(spread, function() mmas(1, true) end, function() mmas(1, false) end)
    else
      mmas(1, false)
    end
    flexBarrier()
  end)
  jitkc.if_(grp:eq(0), flexBarrier)
  jitkc.wait{vm = 0}

  C.epilogue(S, {mma = MMA, acc = acc, wm = WM, wn = WN, fm = FM, fn = FN})
end

return M
