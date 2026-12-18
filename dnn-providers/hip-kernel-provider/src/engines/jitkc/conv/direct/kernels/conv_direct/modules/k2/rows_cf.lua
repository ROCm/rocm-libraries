-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k2.rows_cf: the CONV_DIRECT "rows" kernel on packed channels-first activations, read and written in place (port of
-- k2ConvRowsCf / k2ConvRowsCf3d, ConvDirectRows.h, hip kernel provider conv branch 59049d015af). 16-bit only.
--
-- Raw stage [h][c][x']: LDS DMA of runs of 8 columns of one channel row, from the 8-aligned column
-- x_al = ow0 - pw - x_off (x_off = (-pw) mod 8) over XW = RUNS * 8 columns. With 16-byte DMA (gfx950, cf 1) image
-- widths are a multiple of 8, so a run lies wholly inside or outside its row; with dword DMA (cf 1 elsewhere, cf 2)
-- they are even and each dword is checked (outside runs and dwords, rows outside the image, channels past c and
-- planes outside the input read as zero). After a chunk's DMA lands, the block transposes the raw stage into the
-- channels-last stage of k2.rows: with 16-byte DMA a 16-lane group takes 8 channels x 16 columns of one halo row by
-- two transposing reads (ds_read_b64_tr_b16); elsewhere a lane gathers 8 channels of one halo column by eight 2-byte
-- reads. One raw stage (the next chunk's DMA overlaps the step loop) and one channels-last stage, two barriers a
-- chunk. The step loop is k2.rows' (R x FN x PW MFMAs a step, weights the M operand). The epilogue stores
-- channels-first: each lane's 4 channels of one pixel, 16 lanes 16 consecutive columns of a channel row.
-- 3-D (KD > 1): a tile is one output plane; its chunks walk the depth taps whose input plane lies in the image.
-- DIL > 1: filter taps DIL pixels apart; LINE 1: one-row images as one halo line (2-D).

local C = jitkc.import("k2.common")
local buffer = jitkc.import("std.buffer")
local sched = jitkc.import("std.sched")
local lds = jitkc.import("std.lds")

local M = {}

local i32 = C.i32

function M.build(P, K)
  local T, TO = K.xt, K.dtype
  local SZ = C.bytes(T)
  local KD, R, S = K.kd, K.r, K.s
  local PW, FN, WP, WQ, WK, BC = K.pw, K.fn, K.wp, K.wq, K.wk, K.bc
  local DIL, LINE = K.dil, K.line
  local LARGE = K.large == 1
  jitkc.require(SZ == 2 and K.un == 1 and K.split == 0 and K.pp == 0 and K.epi == 0 and K.math == 0,
                "k2 rows_cf: 16-bit, un 1, no split, pp 0, epi 0")
  jitkc.require(KD == 1 or (DIL == 1 and LINE == 0), "k2 rows_cf: 3-D tiles take dil 1, no line")
  jitkc.require(LINE == 0 or R == 1, "k2 rows_cf: line tiles")
  jitkc.require(target.has_mfma and target.wave_size == 64, "k2 rows_cf: CDNA 16x16 MFMA only")
  local A = C.atom(K.atom, T)
  jitkc.require(A.dim == 16, "k2 rows_cf: 16x16 atoms only")
  local WAVE, DIM, KA, KPL = 64, 16, A.ka, A.kpl
  -- cf 1 takes 16-byte DMA and the transposing reads where they exist (gfx950); cf 2 the dword form everywhere.
  local DMA16 = target.name == "gfx950" and K.cf == 1
  local SUB = DMA16 and 1 or 4
  local BP, BQ, BN = WP * PW, WQ * DIM, WK * FN * DIM
  local NW = WP * WQ * WK
  local HH = LINE == 1 and 1 or BP + (R - 1) * DIL
  local HW = (LINE == 1 and BP * BQ or BQ) + (S - 1) * DIL
  local ROWH, ROWQ = LINE == 1 and 0 or 1, LINE == 1 and BQ or 0
  local GE = 8 -- 16-bit elements per granule
  local G = BC // GE
  local ROWG = HW * G
  local NG = HH * ROWG -- channels-last granules
  local RUNS = ((7 + HW + 7) // 8 + 1) // 2 * 2 -- raw runs per channel row, even: whole 16-column blocks
  local XW = RUNS * 8
  local NSLOT = HH * BC * RUNS -- raw 16-byte slots
  local KK = BC // KA
  local NQ = S * KK
  local RUNROW = DIL <= PW
  local NR = RUNROW and PW + (R - 1) * DIL or R * PW
  local function at(p, r) return RUNROW and p + r * DIL or r * PW + p end
  local function rowOf(i) return RUNROW and i or (i // PW) * DIL + i % PW end
  local FB = KPL * SZ
  local FRAG = WAVE * FB
  jitkc.require(BC % KA == 0 and G >= 1 and (G & (G - 1)) == 0 and G <= 8, "k2 rows_cf: chunk")
  jitkc.require(XW % 16 == 0, "k2 rows_cf: whole 16-column transpose blocks")
  local NI = (NSLOT + WAVE - 1) // WAVE
  local IPW = (NI + NW - 1) // NW
  local DSTEPS = NQ > 1 and NQ - 1 or 1
  local DPS = (IPW + DSTEPS - 1) // DSTEPS
  local RAWF = FB == 16 and "vec<i32,4>" or FB == 8 and "vec<i32,2>" or "i32"

  local raw = jitkc.lds(T, NI * WAVE * GE, {name = "k2rcfraw"})
  local nh = jitkc.lds(T, NG * GE, {name = "k2rcfnh"})

  local tid = jitkc.thread_id(0)
  local wave = jitkc.uniform(tid / WAVE)
  local wq, wp, wk = wave % WQ, (wave / WQ) % WP, wave / (WQ * WP)
  local function olane() return jitkc.opaque(tid) & (WAVE - 1) end

  -- Tile walk as k2.rows (UN 1, no split).
  local kBlocks = (P.k + (BN - 1)) / BN
  local tiles = (P.tiles_w * P.tiles_h):cast("i64") * (P.n * kBlocks):cast("i64")
  if KD > 1 then tiles = tiles * P.dout:cast("i64") end
  local gsz = jitkc.num_groups(0)
  local nx = target.name == "gfx950" and i32(8) or jitkc.max(P.xcds, i32(1))
  local bid = jitkc.block_id(0)
  local xcd = jitkc.urem(bid, nx)
  local loc = jitkc.udiv(bid, nx)
  local function cum(x) return x * jitkc.udiv(gsz, nx) + jitkc.min(x, jitkc.urem(gsz, nx)) end
  local bpx = cum(xcd + 1) - cum(xcd)
  local tEnd = (tiles * cum(xcd + 1):cast("i64") / gsz:cast("i64")):cast("i32")
  local tFirst = (tiles * cum(xcd):cast("i64") / gsz:cast("i64")):cast("i32") + loc
  local nCh = (P.c + (BC - 1)) / BC
  -- 3-D: a tile is also one output plane od; its chunks [0, nv) run over the in-image depth taps [t0, ...) times
  -- the channel chunks (an output plane with no such tap runs one zero-input tap).
  local function decode(t)
    local kb = jitkc.urem(t, kBlocks)
    local r1 = jitkc.udiv(t, kBlocks)
    local tq = jitkc.urem(r1, P.tiles_w)
    local r2 = jitkc.udiv(r1, P.tiles_w)
    local tp = jitkc.urem(r2, P.tiles_h)
    local tc = {kb = kb, oh0 = tp * BP, ow0 = tq * (LINE == 1 and BP * BQ or BQ)}
    if KD > 1 then
      local r3 = jitkc.udiv(r2, P.tiles_h)
      tc.od = jitkc.urem(r3, P.dout)
      tc.img = jitkc.udiv(r3, P.dout)
      local lo, hi = P.pad_d - tc.od, P.di + P.pad_d - tc.od
      local t0, t1 = jitkc.max(lo, i32(0)), jitkc.min(hi, i32(KD))
      local any = t1:gt(t0)
      tc.t0 = jitkc.select(any, t0, i32(0))
      tc.nv = jitkc.select(any, t1 - t0, i32(1)) * nCh
    else
      tc.img = jitkc.udiv(r2, P.tiles_h)
      tc.od, tc.t0, tc.nv = i32(0), i32(0), nCh
    end
    return tc
  end
  local function srcOf(tc, v)
    if KD == 1 then return {cc = v, tap = i32(0), plane = i32(0)} end
    local tv = v / nCh
    local plane = tc.od - P.pad_d + tc.t0 + tv
    return {cc = v - tv * nCh, tap = tc.t0 + tv, plane = plane, pok = plane:ult(P.di)}
  end

  local xoff = (GE - P.pad_w % GE) % GE
  local plane = P.hi * P.wi -- a channel row's plane (elements)
  local dI = KD > 1 and P.di or i32(1)
  local chanBytes = plane * dI * SZ -- a channel's bytes (its input planes); the planner bounds a chunk's in 32 bits
  -- The buffer of chunk src of tile tc, the first channel's index in it, and the buffer row of the plane's row 0:
  -- the image (default build), or a window from the chunk's first channel at the halo's first row rb of its plane
  -- (K2_LARGE: 64-bit base; a plane outside the input reads nothing and takes plane 0's window).
  local function rsrcOf(tc, src)
    local pl = KD > 1 and jitkc.select(src.pok, src.plane, i32(0)) or i32(0)
    if LARGE then
      local rb = tc.oh0 - P.pad_h
      local from = ((tc.img:cast("i64") * P.c:cast("i64") + (src.cc * BC):cast("i64")) * dI:cast("i64")
                    + pl:cast("i64")) * plane:cast("i64") + rb:cast("i64") * P.wi:cast("i64")
      return C.window(P.x, from, SZ), i32(0), i32(0) - rb
    end
    local img = tc.img:cast("i64") * (plane * dI):cast("i64") * P.c:cast("i64")
    return buffer.resource(P.x:at(img), plane * dI * P.c * SZ), src.cc * BC, pl * P.hi
  end
  -- This wave's DMA issue slots [i0, i1) of chunk src of tile tc. Raw slot u = (h BC + c) RUNS + xr: run xr of
  -- channel row c of halo row h.
  local OOB = i32(C.OOB)
  local function dma(tc, src, i0, i1)
    local rsrc, cBase, rowAdj = rsrcOf(tc, src)
    local ln = olane()
    local xal = tc.ow0 - P.pad_w - xoff
    local wv = jitkc.opaque(wave, "s")
    local cLeft = P.c - src.cc * BC
    local function slotOk(u, ih, iw, c)
      local ok = jitkc.and_(jitkc.and_(ih:ult(P.hi), iw:ult(P.wi)), c:lt(cLeft))
      if NSLOT % WAVE ~= 0 then ok = jitkc.and_(ok, u:lt(NSLOT)) end
      return src.pok and jitkc.and_(ok, src.pok) or ok
    end
    local function offOf(c, ih, iw)
      return (cBase + c) * chanBytes + ((ih + rowAdj) * P.wi + iw) * SZ
    end
    for it = i0, math.min(i1, IPW) - 1 do
      local i = wv + it * NW
      jitkc.if_(i:lt(NI), function()
        if DMA16 then
          local u = i * WAVE + ln
          local xr = u % RUNS
          local c = (u / RUNS) % BC
          local h = u / (RUNS * BC)
          local ih = tc.oh0 - P.pad_h + h
          local iw = xal + GE * xr
          local off = jitkc.select(slotOk(u, ih, iw, c), offOf(c, ih, iw), OOB)
          rsrc:load_lds(jitkc.uniform(raw:at(i * (WAVE * GE))), 16, off, i32(0))
          return
        end
        -- Sub-instruction j fills slots 16 j .. 16 j + 15 of the 64: lane l slot i WAVE + 16 j + l / 4, dword l % 4.
        -- Per dword: with an even width (no 16-byte run alignment) a run may cross the row's end; each dword (2
        -- columns) lies wholly inside or outside the row.
        for j = 0, SUB - 1 do
          local u = i * WAVE + j * (WAVE // SUB) + ln / SUB
          local xr = u % RUNS
          local c = (u / RUNS) % BC
          local h = u / (RUNS * BC)
          local ih = tc.oh0 - P.pad_h + h
          local iw = xal + GE * xr
          local dw = ln % SUB
          local iwd = iw + dw * (4 // SZ)
          local off = jitkc.select(slotOk(u, ih, iwd, c), offOf(c, ih, iw) + dw * 4, OOB)
          rsrc:load_lds(jitkc.uniform(raw:at((i * WAVE + j * (WAVE // SUB)) * GE)), 4, off, i32(0))
        end
      end)
    end
  end

  -- Raw [h][c][x'] to the channels-last stage: granule g of halo column x = x' - x_off holds channels
  -- 8 g .. 8 g + 7, at slot x G + (g + x) mod G of its row (k2.rows' layout).
  local function transpose()
    local ln = olane()
    if DMA16 then
      -- Task (h, granule g, 16-column block xb), one per 16-lane group: lane j of the group gets the 8 channels of
      -- column 16 xb + j by two transposing reads.
      local NT = HH * G * (XW // 16)
      local NTW = (NT + 4 * NW - 1) // (4 * NW)
      local s16, grp = ln % 16, ln / 16
      for it = 0, NTW - 1 do
        local task = (wave * 4 + it * (NW * 4)) + grp
        local function one()
          local xb = task % (XW // 16)
          local g = (task / (XW // 16)) % G
          local h = task / ((XW // 16) * G)
          local p = (h * BC + g * GE + s16 / 4) * XW + xb * 16 + 4 * (s16 % 4)
          local lo = lds.read_tr16(raw, p)
          local hi = lds.read_tr16(raw, p + 4 * XW)
          local v = jitkc.shuffle(lo, hi, {0, 1, 2, 3, 4, 5, 6, 7})
          local x = xb * 16 + s16 - xoff
          jitkc.if_(x:ult(HW), function()
            nh:store((h * ROWG + x * G + (g + x) % G) * GE, v, 16)
          end)
        end
        if NT % (4 * NW) == 0 then one() else jitkc.if_(task:lt(NT), one) end
      end
      return
    end
    -- Gather: task (h, granule g, halo column x), lanes over x first; the lane reads the 8 channels 8 g .. 8 g + 7
    -- of raw column x + x_off (eight 2-byte reads, consecutive lanes consecutive columns of a channel row).
    local NT2 = HH * G * HW
    local NTW2 = (NT2 + NW * WAVE - 1) // (NW * WAVE)
    local r16 = raw:bitcast("ptr<i16,lds>")
    local n16 = nh:bitcast("ptr<i16,lds>")
    for it = 0, NTW2 - 1 do
      local task = (wave + it * NW) * WAVE + ln
      local function one()
        local x = task % HW
        local g = (task / HW) % G
        local h = task / (HW * G)
        local p = (h * BC + g * GE) * XW + x + xoff
        local v = jitkc.splat(jitkc.const("i16", 0), 8)
        for e = 0, 7 do v = v:insert(e, r16:load(p + e * XW, "i16")) end
        n16:store((h * ROWG + x * G + (g + x) % G) * GE, v, 16)
      end
      if NT2 % (NW * WAVE) == 0 then one() else jitkc.if_(task:lt(NT2), one) end
    end
  end

  -- Weights (conv_direct_format rows): this wave's run of FN fragments for (kc, s, t r) is contiguous.
  local wr = buffer.resource(P.w, P.ca * P.kpad * (KA * KD * R * S * SZ))
  local function loadW(r, nb, cc, q, tap)
    local wl = olane() * FB
    local trow = KD > 1 and tap * R + r or i32(r)
    local so = ((((nb / (FN * DIM)) * P.ca + cc * KK + (q % KK)) * S + q // KK) * (KD * R) + trow) * (FN * FRAG)
    local w = {}
    for j = 0, FN - 1 do
      w[j] = wr:load(j == 0 and wl or (wl + j * FRAG), RAWF, so):bitcast(A.frag)
    end
    return w
  end

  local NACC = PW * FN
  local function aidx(p, j) return p * FN + j + 1 end
  local ZERO = A.zero()

  -- One chunk from the channels-last stage; the DMA of chunk dsrc of dmaTile goes out in its steps when pf, and
  -- (after the barrier that ends the chunk) its transpose.
  local function chunk(acc, nb, src, dmaTile, dsrc, pf)
    for q = 0, NQ - 1 do
      local s, kk = q // KK, (q % KK) * KA
      local wfr = {}
      for r = 0, R - 1 do wfr[r] = loadW(r, nb, src.cc, q, src.tap) end
      if q < DSTEPS then
        jitkc.if_(pf, function() dma(dmaTile, dsrc, q * DPS, (q + 1) * DPS) end)
      end
      local xin = {}
      do
        local l = olane()
        local x = wq * DIM + l % DIM + s * DIL
        local ch = A.kbase(l) + kk
        local slot = x * G + ((ch / GE + x) % G)
        local base = slot * GE + ch % GE
        for rr = 0, NR - 1 do
          local rowOff = (wp * PW + rowOf(rr)) * ((LINE == 1 and BQ * G or ROWG) * GE)
          xin[rr] = nh:load(base + rowOff, A.frag, math.min(FB, 16))
        end
      end
      if q == NQ - 1 then jitkc.wait{vm = 0} end
      sched.fence()
      for r = 0, R - 1 do
        for j = 0, FN - 1 do
          for p = 0, PW - 1 do
            local k = aidx(p, j)
            acc[k] = A.mma(wfr[r][j], xin[at(p, r)], acc[k])
          end
        end
      end
      sched.fence()
    end
    jitkc.barrier("lds_nowait")
    jitkc.if_(pf, function()
      transpose()
      jitkc.barrier("lds_nowait")
    end)
    return acc
  end

  -- The fused epilogue on the tile's accumulators (lane: channels nb + 16 j + 4 (l / 16) + i of column ow).
  local hooked = jitkc.hooks()["y"] ~= nil and jitkc.hooks()["y"].requested
  local function epilogue(acc, tc, nb)
    if not hooked then return acc end
    local l = olane()
    local ow = tc.ow0 + wq * DIM + l % DIM
    local I64 = function(x) return x:cast("i64") end
    for p = 0, PW - 1 do
      local oh = tc.oh0 + (wp * PW + p) * ROWH
      local owp = ow + (wp * PW + p) * ROWQ
      for j = 0, FN - 1 do
        local k = aidx(p, j)
        local v = acc[k]
        for i = 0, 3 do
          local n = nb + j * DIM + (l / DIM) * 4 + i
          local ok = jitkc.and_(jitkc.and_(oh:lt(P.ho), owp:lt(P.wo)), n:lt(P.k))
          v = v:insert(i, jitkc.epilogue("y", v:extract(i), {i0 = jitkc.const("i64", 0), i1 = I64(tc.img),
                                         i2 = I64(tc.od), i3 = I64(oh), i4 = I64(owp), i5 = I64(n)}, ok))
        end
        acc[k] = v
      end
    end
    return acc
  end
  -- Channels-first store: the lane holds channels n .. n + 3 of column ow for each row p; element (n + i) of the
  -- output plane od lies at ((img k + n + i) dout + od) ho wo + oh wo + ow.
  local function store(acc, tc, nb)
    local HO, WO, KK_ = jitkc.opaque(P.ho, "s"), jitkc.opaque(P.wo, "s"), jitkc.opaque(P.k, "s")
    local dO = KD > 1 and P.dout or i32(1)
    local oplane = HO:cast("i64") * WO:cast("i64")
    local l = olane()
    local ow = tc.ow0 + wq * DIM + l % DIM
    for p = 0, PW - 1 do
      local oh = tc.oh0 + (wp * PW + p) * ROWH
      local owp = ow + (wp * PW + p) * ROWQ
      jitkc.if_(jitkc.and_(oh:lt(HO), owp:lt(WO)), function()
        local pix = oh:cast("i64") * WO:cast("i64") + owp:cast("i64")
        for j = 0, FN - 1 do
          local n = nb + j * DIM + (l / DIM) * 4
          local v = acc[aidx(p, j)]
          local o = TO == "f32" and v or v:cast("vec<" .. TO .. ",4>")
          for i = 0, 3 do
            jitkc.if_((n + i):lt(KK_), function()
              local chan = (tc.img * KK_ + n + i):cast("i64") * dO:cast("i64") + tc.od:cast("i64")
              P.y:store(chan * oplane + pix, o:extract(i))
            end)
          end
        end
      end)
    end
  end

  -- State through the walk: {t, v, the tile's fields, accumulators}.
  local TF = KD > 1 and {"kb", "oh0", "ow0", "img", "od", "t0", "nv"} or {"kb", "oh0", "ow0", "img"}
  local function tileDefaults() return {od = i32(0), t0 = i32(0), nv = nCh} end
  local function pack(s)
    local l = {s.t, s.cc}
    for _, f in ipairs(TF) do l[#l + 1] = s.tc[f] end
    for k = 1, NACC do l[#l + 1] = s.acc[k] end
    return l
  end
  local function unpack(l)
    local s = {t = l[1], cc = l[2], tc = tileDefaults(), acc = {}}
    for i, f in ipairs(TF) do s.tc[f] = l[2 + i] end
    for k = 1, NACC do s.acc[k] = l[2 + #TF + k] end
    return s
  end
  local function zeros()
    local a = {}
    for k = 1, NACC do a[k] = ZERO end
    return a
  end

  local function step(s)
    local last = (s.cc + 1):ge(s.tc.nv)
    local hasNext = (s.t + bpx):lt(tEnd)
    local nxt = decode(s.t + bpx)
    local dt = tileDefaults()
    for _, f in ipairs(TF) do dt[f] = jitkc.select(jitkc.and_(last, hasNext), nxt[f], s.tc[f]) end
    local nb = s.tc.kb * BN + wk * (FN * DIM)
    -- pf through jitkc.uniform (a lane-mask flag would put the chunk's barriers and waits in flow blocks).
    local pf = jitkc.uniform(jitkc.select(jitkc.or_(jitkc.not_(last), hasNext), i32(1), i32(0))):ne(0)
    local acc = chunk(s.acc, nb, srcOf(s.tc, s.cc), dt, srcOf(dt, jitkc.select(last, i32(0), s.cc + 1)), pf)
    local keep = {s.t, s.cc + 1}
    for _, f in ipairs(TF) do keep[#keep + 1] = s.tc[f] end
    for k = 1, NACC do keep[#keep + 1] = acc[k] end
    return unpack({jitkc.if_(last, function()
      store(epilogue(acc, s.tc, nb), s.tc, nb)
      local l = {s.t + bpx, i32(0)}
      for _, f in ipairs(TF) do l[#l + 1] = dt[f] end
      for _, z in ipairs(zeros()) do l[#l + 1] = z end
      return table.unpack(l)
    end, function() return table.unpack(keep) end)})
  end

  -- The block's chunks as one counted stream (one stage: the body exists once). 3-D: a scalar pass sums the
  -- block's chunk counts (the original's while loop).
  local ntile = jitkc.select(tFirst:lt(tEnd), (tEnd - tFirst + bpx - 1) / bpx, i32(0))
  local steps
  if KD == 1 then
    steps = ntile * nCh
  else
    steps = jitkc.for_(i32(0), ntile, 1, {i32(0)}, function(i, acc)
      return acc + decode(tFirst + i * bpx).nv
    end)
  end
  local tc0 = decode(tFirst)
  jitkc.if_(steps:gt(0), function()
    dma(tc0, srcOf(tc0, i32(0)), 0, IPW)
    jitkc.wait{vm = 0}
    jitkc.barrier("lds_nowait")
    transpose()
  end)
  jitkc.barrier("lds_nowait")
  local s0 = {t = tFirst, cc = i32(0), tc = tc0, acc = zeros()}
  jitkc.for_(i32(0), steps, 1, pack(s0), function(k, ...)
    return table.unpack(pack(step(unpack({...}))))
  end)
end

return M
