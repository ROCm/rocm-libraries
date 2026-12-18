-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k1flex.common: what the two flex tiles (k1flex.reg, gfx942 register-staged; k1flex.dma, gfx950 LDS DMA)
-- share: the barrier, the block's gather setup over flattened output positions (k1Setup at unit phase, the
-- visited depth / height tap range, the split's step range), the input and filter buffers, a row's offset and
-- in-image tap bits, and the epilogue (16-bit / f32 stores of 4 channels a lane, split partials, the fused
-- epilogue, the backward-data NaN fix-up). The hip kernel provider's ConvIgemmFlex.h / ConvIgemmFlexReg.h.
--
--   local C = jitkc.import("k1flex.common")
--   local S = C.setup(ctx, {bn = BN, ks = KS, round = 6})   -- ctx as k1flex.reg.build's
--   ... main loop over S.vFirst .. S.vEnd ...
--   C.epilogue(S, {mma = MMA, acc = acc, wm = WM, wn = WN, fm = FM, fn = FN})

local M = {}

local buffer = jitkc.import("std.buffer")
local sched = jitkc.import("std.sched")
local shuffle = jitkc.import("std.shuffle")

-- s_barrier between compiler scheduling barriers, no implicit wait (the waits are explicit; LDS DMA of the
-- next stage stays in flight across it).
function M.barrier()
  sched.fence()
  jitkc.asm("s_barrier", "~{memory}", "void", {side_effects = true})
  sched.fence()
end

-- The block's setup. opts: bn (columns a block), ks (reduction channels a step), round (split bounds on
-- multiples of it, but the last: whole loop bodies). Returns the state table S the loops and the epilogue read.
function M.setup(ctx, opts)
  local P = ctx.P
  local DT, FWD, DIRECT, SPLIT = ctx.dt, ctx.fwd, ctx.direct, ctx.split
  local ES = DT == "f32" and 4 or 2
  local BN, BM, WAVE = opts.bn, 256, 64
  local KS = opts.ks
  local tid = ctx.tid
  local bx, by, g = ctx.bx, ctx.by, ctx.bz
  -- The gather (k1Setup at unit phase): forward x at the filter's stride, padding and dilation;
  -- backward data dy at unit stride, the padding negated and the taps reversed.
  local gin, gout, gstr, gpad, gstep
  local chans, red, ncols
  local cg, kg = P.C / P.G, P.K / P.G
  if FWD then
    gin, gout = {P.D, P.H, P.W}, {P.Z, P.P, P.Q}
    gstr, gpad, gstep = {P.stride_d, P.stride_h, P.stride_w}, {P.pad_d, P.pad_h, P.pad_w}, {P.dil_d, P.dil_h, P.dil_w}
    chans, red, ncols = P.C, cg, kg
  else
    gin, gout = {P.Z, P.P, P.Q}, {P.D, P.H, P.W}
    gstr = {1, 1, 1}
    gpad = {-P.pad_d, -P.pad_h, -P.pad_w}
    gstep = {-P.dil_d, -P.dil_h, -P.dil_w}
    chans, red, ncols = P.K, kg, cg
  end
  local taps = {P.T, P.R, P.S}
  local chanOff = g * red
  local spatial = gout[1] * gout[2] * gout[3]
  local spatial64 = spatial:cast("i64")
  local rows64 = P.N:cast("i64") * spatial64
  -- Split launches may cover only the trailing row tiles (the tail split): their first row tile is the
  -- row tiles past the grid's, and their partials start there. An unsplit or whole-grid launch starts at 0.
  local tile0 = jitkc.const("i64", 0)
  if SPLIT then
    local rowTiles = (P.N:cast("i64") * (gout[1] * gout[2] * gout[3]):cast("i64") + (BM - 1)) / BM
    tile0 = rowTiles - jitkc.num_groups(0):cast("i64")
  end
  local m0 = (bx:cast("i64") + tile0) * BM
  jitkc.if_(m0:ge(rows64), function() jitkc.ret() end)
  local n0 = by * BN
  local lane = tid % WAVE
  local wave = shuffle.readfirstlane(tid / WAVE)
  local grp, wx = wave / 4, wave % 4

  -- Steps over the depth and height taps that reach the input for some row of the tile (one image;
  -- height only within one depth plane).
  local lastM = jitkc.min(m0 + BM, rows64) - 1
  local imgF, imgL = (m0 / spatial64):cast("i32"), (lastM / spatial64):cast("i32")
  local restF = (m0 - imgF:cast("i64") * spatial64):cast("i32")
  local restL = (lastM - imgL:cast("i64") * spatial64):cast("i32")
  local plane = gout[2] * gout[3]
  local odF, odL = restF / plane, restL / plane
  local function tapRange(ax, oF, oL)
    local lo, hi = jitkc.for_(0, taps[ax], 1, {taps[ax], jitkc.const("i32", 0)}, function(q, qlo, qhi)
      local iF = oF * gstr[ax] - gpad[ax] + q * gstep[ax]
      local iL = oL * gstr[ax] - gpad[ax] + q * gstep[ax]
      local reach = jitkc.and_(jitkc.max(iF, iL):ge(0), jitkc.min(iF, iL):lt(gin[ax]))
      return jitkc.select(reach, jitkc.min(qlo, q), qlo), jitkc.select(reach, q + 1, qhi)
    end)
    local some = hi:gt(lo)
    return jitkc.select(some, lo, 0), jitkc.select(some, hi, 1)
  end
  local oneImage = imgF:eq(imgL)
  local tq0, tq1 = tapRange(1, odF, odL)
  local tr0, tr1 = tapRange(2, (restF - odF * plane) / gout[3], (restL - odL * plane) / gout[3])
  local onePlane = jitkc.and_(oneImage, odF:eq(odL))
  local q0 = shuffle.readfirstlane(jitkc.select(oneImage, tq0, 0))
  local q1 = shuffle.readfirstlane(jitkc.select(oneImage, tq1, taps[1]))
  local r0 = shuffle.readfirstlane(jitkc.select(onePlane, tr0, 0))
  local r1 = shuffle.readfirstlane(jitkc.select(onePlane, tr1, taps[2]))
  local taps2 = taps[3]
  local nTaps = (q1 - q0) * (r1 - r0) * taps2
  local total = nTaps * ((red + (KS - 1)) / KS)
  local vFirst, vEnd = jitkc.const("i32", 0), total
  if SPLIT then
    local t64 = total:cast("i64")
    local function bound(z)
      local b = (t64 * z:cast("i64") / ctx.nSplits:cast("i64")):cast("i32")
      if opts.round and opts.round > 1 then b = b / opts.round * opts.round end
      return jitkc.select(z:ge(ctx.nSplits), total, b)
    end
    vFirst, vEnd = bound(ctx.splitIdx), bound(ctx.splitIdx + 1)
  end

  local SRC = FWD and P.x or P.y
  local imageElems64 = (gin[1] * gin[2] * gin[3] * chans):cast("i64")
  local LIM = jitkc.const("i64", 0x7fffffff)
  local xr = buffer.resource(SRC:at(imgF:cast("i64") * imageElems64),
                             jitkc.min((P.N - imgF):cast("i64") * imageElems64 * ES, LIM):cast("i32"))
  local filterTaps = P.T * P.R * P.S
  local wr = buffer.resource(P.w, jitkc.min(P.K:cast("i64") * (filterTaps * cg):cast("i64") * ES, LIM):cast("i32"))
  local S = {P = P, ctx = ctx, DT = DT, FWD = FWD, DIRECT = DIRECT, SPLIT = SPLIT, ES = ES, BN = BN, BM = BM,
             KS = KS, WAVE = WAVE, DIM = 16, tid = tid, g = g, gin = gin, gout = gout, gstr = gstr, gpad = gpad,
             gstep = gstep, chans = chans, red = red, ncols = ncols, cg = cg, kg = kg, taps = taps,
             chanOff = chanOff, spatial = spatial, rows64 = rows64, m0 = m0, n0 = n0, lane = lane, wave = wave,
             grp = grp, wx = wx, imgF = imgF, restF = restF, q0 = q0, q1 = q1, r0 = r0, r1 = r1, taps2 = taps2,
             nTaps = nTaps, total = total, vFirst = vFirst, vEnd = vEnd, LIM = LIM, xr = xr, wr = wr,
             filterTaps = filterTaps, tile0 = tile0, wTapStride = FWD and cg or cg * kg, wRowStride = FWD and filterTaps * cg or kg}
  S.wGroupBase = FWD and g * kg * filterTaps * cg or g * filterTaps * cg * kg
  function S.tapOf(qt, qr, qs) return (qt * P.R + qr) * P.S + qs end
  function S.xDeltaOf(qt, qr, qs, c0)
    return ((qt * gstep[1] * gin[2] + qr * gstep[2]) * gin[3] + qs * gstep[3]) * chans + c0
  end
  -- Row rl of the block: whether it is an output position, its element offset at tap 0 (from the input
  -- buffer's base), and its in-image tap bits (bits 0..9 depth, 10..19 height, 20..29 width).
  function S.row(rl)
    local live = (m0 + rl:cast("i64")):lt(rows64)
    local rest = restF + rl
    local im = rest / jitkc.max(spatial, 1)
    rest = rest - im * spatial
    local ow = rest % gout[3]
    local t2 = rest / gout[3]
    local oh, od = t2 % gout[2], t2 / gout[2]
    local d = od * gstr[1] - gpad[1]
    local h = oh * gstr[2] - gpad[2]
    local w = ow * gstr[3] - gpad[3]
    local off = jitkc.select(live, (((im * gin[1] + d) * gin[2] + h) * gin[3] + w) * chans + chanOff, 0)
    local mk = jitkc.const("i32", 0)
    local ds = {d, h, w}
    for a = 1, 3 do
      mk = jitkc.for_(0, taps[a], 1, {mk}, function(q, m)
        local ok = (ds[a] + q * gstep[a]):ult(gin[a]):ucast("i32")
        return m | (ok << (q + 10 * (a - 1)))
      end)
    end
    return live, off, jitkc.select(live, mk, 0)
  end
  -- Backward data's NaN fix-up runs after the main loop, rarely; its problem values wait in the lanes of one
  -- VGPR (readlane there) instead of SGPRs live through the loop, which spilled the 256-wide tile's SGPRs to
  -- memory (kb pitfalls row 40; conv_igemm_nchw_bwd parks its row geometry the same way).
  if not FWD then
    local i32 = function(v) return type(v) == "number" and jitkc.const("i32", v) or v end
    local names = {"restF", "spatial", "o1", "o2", "o3", "i1", "i2", "i3", "p1", "p2", "p3", "s1", "s2", "s3",
                   "T", "R", "S", "chans", "chanOff", "kg", "cg", "filterTaps"}
    local v = {restF = restF, spatial = spatial, o1 = gout[1], o2 = gout[2], o3 = gout[3], i1 = gin[1],
               i2 = gin[2], i3 = gin[3], p1 = gpad[1], p2 = gpad[2], p3 = gpad[3], s1 = gstep[1], s2 = gstep[2],
               s3 = gstep[3], T = P.T, R = P.R, S = P.S, chans = chans, chanOff = chanOff, kg = kg, cg = cg,
               filterTaps = filterTaps}
    if SPLIT then
      for _, n in ipairs({"q0", "q1", "r0", "r1", "nTaps", "vFirst", "vEnd"}) do names[#names + 1] = n end
      v.q0, v.q1, v.r0, v.r1, v.nTaps, v.vFirst, v.vEnd = q0, q1, r0, r1, nTaps, vFirst, vEnd
    end
    local parked = jitkc.const("i32", 0)
    for i, n in ipairs(names) do
      parked = jitkc.intrinsic("llvm.amdgcn.writelane.i32", "i32", i32(v[n]), i - 1, parked)
    end
    parked = jitkc.opaque(parked)
    function S.unpark()
      local u = {}
      for i, n in ipairs(names) do u[n] = jitkc.intrinsic("llvm.amdgcn.readlane.i32", "i32", parked, i - 1) end
      return u
    end
  end
  return S
end

-- A step cursor (tap qt, qr, qs; slice c0) at step v, advanced by compare-and-wrap. branchy: the wraps are
-- uniform branches nested as the original's, so a step that moves only the width tap costs an add and a
-- compare (k1flex.reg: 8 fewer SALU a step). Otherwise selects evaluate every level on every step; the
-- gfx950 DMA tile keeps those at 256 wide (its two cursors as branches cost 12-28 VGPRs and spill it).
function M.cursor(S, v, branchy)
  local c = {v = jitkc.var("i32", 0), qt = jitkc.var("i32", 0), qr = jitkc.var("i32", 0),
             qs = jitkc.var("i32", 0), c0 = jitkc.var("i32", 0)}
  local nT = jitkc.max(S.nTaps, 1)
  local sl = v / nT
  local tap = v - sl * nT
  c.v:set(v)
  c.c0:set(sl * S.KS)
  c.qs:set(tap % S.taps2)
  local t = tap / S.taps2
  local rw = jitkc.max(S.r1 - S.r0, 1)
  c.qr:set(S.r0 + t % rw)
  c.qt:set(S.q0 + t / rw)
  function c.get() return c.v:get(), c.qt:get(), c.qr:get(), c.qs:get(), c.c0:get() end
  function c.advance()
    local v_, qt, qr, qs, c0 = c.get()
    c.v:set(v_ + 1)
    local ns = qs + 1
    if branchy then
      local qs2, qr2, qt2, c02 = jitkc.if_(ns:eq(S.taps2), function()
        local nr = qr + 1
        local qr3, qt3, c03 = jitkc.if_(nr:eq(S.r1), function()
          local nt = qt + 1
          local qt4, c04 = jitkc.if_(nt:eq(S.q1), function() return S.q0, c0 + S.KS end,
                                     function() return nt, c0 end)
          return S.r0, qt4, c04
        end, function() return nr, qt, c0 end)
        return 0, qr3, qt3, c03
      end, function() return ns, qr, qt, c0 end)
      c.qs:set(qs2)
      c.qr:set(qr2)
      c.qt:set(qt2)
      c.c0:set(c02)
      return
    end
    local wS = ns:eq(S.taps2)
    c.qs:set(jitkc.select(wS, 0, ns))
    local nr = qr + jitkc.select(wS, 1, 0)
    local wR = nr:eq(S.r1)
    c.qr:set(jitkc.select(wR, S.r0, nr))
    local nt = qt + jitkc.select(wR, 1, 0)
    local wT = nt:eq(S.q1)
    c.qt:set(jitkc.select(wT, S.q0, nt))
    c.c0:set(c0 + jitkc.select(wT, S.KS, 0))
  end
  return c
end

-- The epilogue. E: mma (the atom), acc (acc[i][j] vars), wm, wn (a wave's positions and channels), fm, fn.
function M.epilogue(S, E)
  local P, ctx, MMA, acc = S.P, S.ctx, E.mma, E.acc
  local FWD, SPLIT, DIRECT, DT, ES = S.FWD, S.SPLIT, S.DIRECT, S.DT, S.ES
  local FM, FN, WM, WN, DIM = E.fm, E.fn, E.wm, E.wn, S.DIM
  local wx, grp, n0, m0, rows64, ncols, g = S.wx, S.grp, S.n0, S.m0, S.rows64, S.ncols, S.g
  local restF, spatial, gout, imgF, LIM = S.restF, S.spatial, S.gout, S.imgF, S.LIM
  local taps, gpad, gstep, gin, chans, chanOff = S.taps, S.gpad, S.gstep, S.gin, S.chans, S.chanOff
  local q0, q1, r0, r1, taps2, nTaps, red, KS = S.q0, S.q1, S.r0, S.r1, S.taps2, S.nTaps, S.red, S.KS
  local vFirst, vEnd, xr, wr, kg, cg, filterTaps, tapOf = S.vFirst, S.vEnd, S.xr, S.wr, S.kg, S.cg, S.filterTaps, S.tapOf
  local lane = S.lane
  -- Lane l holds channels c_row(e) of fragment column j for position c_col of fragment row i.
  local ln = MMA:lanes(lane)
  local outChans = FWD and P.K or P.C
  local chanBase = g * ncols
  local OUTP = FWD and P.y or P.x
  -- (Split: the slabs hold the launch's rows only, from row tile tile0.)
  local rowsFrom = S.tile0 * S.BM
  local outElems64 = (rows64 - rowsFrom) * outChans:cast("i64")
  local base64 = (m0 - rowsFrom) * outChans:cast("i64")
  local span64 = outElems64 - base64
  local res
  local OE = SPLIT and 4 or ES
  if SPLIT then
    res = buffer.resource(OUTP:at((ctx.splitIdx:cast("i64") * outElems64 + base64) * (4 // ES)),
                          jitkc.min(span64 * 4, LIM):cast("i32"))
  else
    res = buffer.resource(OUTP:at(base64), jitkc.min(span64 * ES, LIM):cast("i32"))
  end
  local vec4 = (ncols & 3):eq(0)
  -- Backward data sums only the dy positions that exist (PyTorch): the GEMM multiplies a tap past the dy
  -- edge as zero, which an infinite filter value turns NaN. Each stored value folds into a probe (one fma);
  -- a wave with a NaN rereads its outputs and rewrites each NaN one with the exact sum (split: over this
  -- split's steps), rarely taken.
  local probe = not FWD and jitkc.var("f32", jitkc.const("f32", 0)) or nil
  local function isNan(v) return jitkc.fcmp("uno", v, v) end
  -- One fragment's stored values (the fused epilogue applied, the NaN probe folded), its row and channel.
  local function fragment(i, j)
    local rl = wx * WM + i * DIM + ln.idx
    local rowOk = (m0 + rl:cast("i64")):lt(rows64)
    local d = acc[i][j]:get()
    local n = n0 + grp * WN + j * DIM + MMA:c_row(ln, 0)
    local im, oz, op, oq
    if not SPLIT and ctx.hook then
      -- The position's coordinates, for the fused epilogue (decoded only when a chain reads them).
      local rest = restF + rl
      im = rest / jitkc.max(spatial, 1)
      rest = rest - im * spatial
      oq = rest % gout[3]
      local t2 = rest / gout[3]
      op, oz = t2 % gout[2], t2 / gout[2]
    end
    local vals = {}
    for e = 0, MMA.acc_slots - 1 do
      local ok = jitkc.and_(rowOk, (n + e):lt(ncols))
      local v = d:extract(e)
      if probe then probe:set(jitkc.fma(v, jitkc.const("f32", 0), probe:get())) end
      if not SPLIT and ctx.hook then v = ctx.hook(v, imgF + im, chanBase + n + e, oz, op, oq, ok) end
      vals[e + 1] = SPLIT and v or v:cast(DT)
    end
    return vals, rl, n, rowOk
  end
  -- Four channels a lane straight from the accumulators.
  local function direct()
    for i = 0, FM - 1 do
      for j = 0, FN - 1 do
        local vals, rl, n, rowOk = fragment(i, j)
        local o = rl * outChans + chanBase + n
        local whole = jitkc.and_(rowOk, jitkc.and_(vec4, (n + 3):lt(ncols)))
        jitkc.if_(whole, function()
          local packed = jitkc.vec(table.unpack(vals))
          local raw = OE == 4 and packed:bitcast("vec<i32,4>") or packed:bitcast("vec<i32,2>")
          res:store(o * OE, raw)
        end, function()
          for e = 0, MMA.acc_slots - 1 do
            local ok = jitkc.and_(rowOk, (n + e):lt(ncols))
            local v = vals[e + 1]
            res:store(buffer.masked((o + e) * OE, ok), OE == 2 and v:bitcast("i16") or v)
          end
        end)
      end
    end
  end
  if E.stage and not SPLIT then
    -- Whole 16-byte runs of output channels (the original's staged epilogue): each wave stages its WM
    -- positions x WN channels in LDS (the stages are free once every wave is past the loop), granule g of
    -- position p at slot g ^ key(p), then stores each position's channels with GO lanes of 16 bytes. The
    -- key spreads a store instruction's positions over distinct bank slots. Needs 8-channel aligned runs.
    local GO = WN * 2 // 16
    local PO = S.WAVE // GO
    local function key(p) return GO == 16 and (p % 8) * 2 + (p / 8) % 2 or p % 8 end
    local aligned = ((ncols | outChans | chanBase) & 7):eq(0)
    jitkc.if_(aligned, function()
      local region = E.stage(S.wave)
      M.barrier()
      local fg = MMA:c_row(ln, 0) / 4
      local hfg, hh = fg / 2, (fg % 2) * 2
      for i = 0, FM - 1 do
        for j = 0, FN - 1 do
          local vals = fragment(i, j)
          local p = i * DIM + ln.idx
          region:store((p * GO + ((2 * j + hfg) ~ key(p))) * 4 + hh, jitkc.vec(table.unpack(vals)):bitcast("vec<i32,2>"), 8)
        end
      end
      jitkc.barrier("wave")
      local gl, pl = lane % GO, lane / GO
      local nn = n0 + grp * WN + gl * 8
      for q = 0, WM // PO - 1 do
        local p = pl + q * PO
        local rl = wx * WM + p
        local ok = jitkc.and_((m0 + rl:cast("i64")):lt(rows64), nn:lt(ncols))
        local v = region:load((p * GO + (gl ~ key(p))) * 4, "vec<i32,4>", 16)
        res:store(buffer.masked((rl * outChans + chanBase + nn) * OE, ok), v)
      end
    end, direct)
  else
    direct()
  end
  if FWD then return end
  -- The fix-up's problem values, unparked (setup).
  local function exact(U, im, od, oh, ow, n)
    local nT = jitkc.max(U.nTaps or nTaps, 1)
    local taps, gin = {U.T, U.R, U.S}, {U.i1, U.i2, U.i3}
    local gpad, gstep = {U.p1, U.p2, U.p3}, {U.s1, U.s2, U.s3}
    local kg, cg, filterTaps, chans, chanOff = U.kg, U.cg, U.filterTaps, U.chans, U.chanOff
    local q0, q1, r0, r1, taps2 = U.q0, U.q1, U.r0, U.r1, U.S
    local function tapOf(qt, qr, qs) return (qt * U.R + qr) * U.S + qs end
    local function loop(lo, hi, init, body) return jitkc.for_(lo, hi, 1, {init}, body) end
    return loop(0, taps[1], jitkc.const("f32", 0), function(qt, s0)
      local id = od - gpad[1] + qt * gstep[1]
      return loop(0, taps[2], s0, function(qr, s1)
        local ih = oh - gpad[2] + qr * gstep[2]
        return loop(0, taps[3], s1, function(qs, s2)
          local iw = ow - gpad[3] + qs * gstep[3]
          local tapOk = jitkc.and_(id:ult(gin[1]), jitkc.and_(ih:ult(gin[2]), iw:ult(gin[3])))
          local aRow = (((im * gin[1] + id) * gin[2] + ih) * gin[3] + iw) * chans + chanOff
          local tap = tapOf(qt, qr, qs)
          return loop(0, kg, s2, function(k, s3)
            local a = xr:load(buffer.masked((aRow + k) * ES, tapOk), ES == 4 and "i32" or "i16"):bitcast(DT):cast("f32")
            local wo = DIRECT and ((g * kg + k) * filterTaps + tap) * cg + n or ((g * filterTaps + tap) * cg + n) * kg + k
            local b = wr:load(wo * ES, ES == 4 and "i32" or "i16"):bitcast(DT):cast("f32")
            local take = tapOk
            if SPLIT then
              local tIdx = ((qt - q0) * (r1 - r0) + (qr - r0)) * taps2 + qs
              local visited = jitkc.and_(jitkc.and_(qt:ge(q0), qt:lt(q1)), jitkc.and_(qr:ge(r0), qr:lt(r1)))
              local step = (k / KS) * nT + tIdx
              take = jitkc.and_(take, jitkc.and_(visited, jitkc.and_(step:ge(U.vFirst), step:lt(U.vEnd))))
            end
            return jitkc.select(take, jitkc.fma(a, b, s3), s3)   -- fma: HIP's -ffp-contract
          end)
        end)
      end)
    end)
  end
  jitkc.if_(shuffle.ballot(isNan(probe:get())):ne(0), function()
    jitkc.fence("acq_rel", "workgroup")
    local U = S.unpark()
    local cr0 = MMA:c_row(ln, 0)
    jitkc.for_(0, FM * FN * MMA.acc_slots, 1, function(u)
      local i = u / (FN * MMA.acc_slots)
      local j = (u / MMA.acc_slots) % FN
      local e = u % MMA.acc_slots
      local rl = wx * WM + i * DIM + ln.idx
      local n = n0 + grp * WN + j * DIM + cr0 + e
      local ok = jitkc.and_((m0 + rl:cast("i64")):lt(rows64), n:lt(ncols))
      local off = buffer.masked((rl * outChans + chanBase + n) * OE, ok)
      local v = OE == 4 and res:load(off, "i32"):bitcast(SPLIT and "f32" or DT) or res:load(off, "i16"):bitcast(DT)
      v = v:cast("f32")
      jitkc.if_(jitkc.and_(ok, isNan(v)), function()
        local rest = U.restF + rl
        local im = rest / jitkc.max(U.spatial, 1)
        rest = rest - im * U.spatial
        local ow = rest % U.o3
        local t2 = rest / U.o3
        local x = exact(U, im, t2 / U.o2, t2 % U.o2, ow, n)
        res:store(off, SPLIT and x or (OE == 2 and x:cast(DT):bitcast("i16") or x))
      end)
    end)
  end)
end

return M
