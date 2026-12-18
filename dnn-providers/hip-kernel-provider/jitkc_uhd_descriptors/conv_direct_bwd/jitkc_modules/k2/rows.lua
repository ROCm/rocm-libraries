-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k2.rows: the CONV_DIRECT "rows" kernel, 2-D (port of k2ConvRows, ConvDirectRows.h, hip kernel provider conv
-- branch 59049d015af): stride-1 direct convolution with filter-row reuse on the CDNA 16x16 matrix cores, the halo
-- filled by LDS DMA (16 bytes a lane on gfx950, a dword a lane elsewhere).
--
-- D = W x X^T per 16x16 atom: the weights are the M operand (output channels), the input the N operand (16 output
-- columns of one row). A wave owns PW output rows x 16 columns x 16 FN channels. One step is one filter column s
-- and one KA slice of the chunk: it loads the R x FN weight fragments (pre-formatted lane-major runs, through L1),
-- the PW + (R - 1) DIL input-row fragments from the LDS halo, and runs R x FN x PW MMAs; input row p + r DIL feeds
-- output row p through filter row r, so every input fragment serves R filter rows.
-- Block: WP x WQ x WK waves, BP = WP PW rows x 16 WQ columns x BN = 16 FN WK channels. Halo stage: (BP + (R - 1) DIL)
-- x (16 WQ + (S - 1) DIL) pixels x BC channels in 16-byte granules; granule g of column x sits at slot
-- x G + (g + x) mod G (conflict-free 16-byte reads); with dword DMA and 8-byte fragments (XOR8 below) the pixel's
-- 8-byte chunks are XOR-permuted instead (conflict-free 8-byte reads). Two stages, separate LDS arrays, so a read of one does not
-- wait on DMA into the other. Line tiles (LINE 1, one-row images, 1 x S filters): a tile is BP segments of
-- 16 WQ columns of the one row, staged as one halo line.
-- Tiles: at most BPU blocks per dispatch unit walk the tiles (channel block fastest, then column tile, row tile,
-- image) in XCD-contiguous shares; a tile's last chunk prefetches the first chunk of the block's next tile.
-- PP 0: one barrier per chunk; the two waves per SIMD interleave by themselves. PP 1 (ping-pong): the WK = 2
-- channel halves are two wave groups one barrier apart; each step is "memory phase | barrier | MMAs at priority 1
-- | barrier". DMA goes out in steps 0..NQ-2, each step waits for its weights but leaves its own DMA in flight
-- (an exact vmcnt), and each wave drains it in step NQ-1, before the barrier after which anyone may read the stage.
-- With 16-byte DMA, ping-pong fills the halo by column strips: wave xg owns the xg-th strip of every halo row, so a
-- lane's offset is fixed for the chunk and a row costs one scalar offset.
-- EPI 1 (16-bit output): the epilogue transposes through LDS so 16-byte pieces of one pixel's channels are stored
-- (with PP 1 the two groups stage one barrier apart, or, with column strips and room past the step-0 rows, in
-- per-wave slots at the stage's end without barriers); EPI 0 stores each lane's 4 channels.
-- 3-D (KD > 1): a tile is one output plane's rows x columns x channels; its chunks walk the depth taps whose
-- input plane lies in the image (each staged as a 2-D halo, re-read through L2 by the neighbouring planes), each
-- tap's R filter rows as in 2-D.
-- UN > 1 (batch unfold, 2-D): an MFMA's 16 columns are QI = 16 / UN columns of each of UN consecutive images, so
-- narrow maps (24, 40, ...) fill the atom; a halo row holds the UN images' halo rows side by side, HWI pixels each.
-- SPLIT 1 (split-C, 2-D pp 0, grids that leave most units idle): every tile runs as splits copies, copy z over
-- channel chunks [z cps, (z + 1) cps), its f32 partials to ws[z]; conv_split_reduce adds them in split order.
-- Not here yet: channels-first (jitkc.require).

local C = jitkc.import("k2.common")
local buffer = jitkc.import("std.buffer")
local sched = jitkc.import("std.sched")

local M = {}

local i32 = C.i32

function M.build(P, K)
  local T, TO = K.xt, K.dtype
  local SZ = C.bytes(T)
  local KD, R, S = K.kd, K.r, K.s
  local PW, FN, WP, WQ, WK, BC = K.pw, K.fn, K.wp, K.wq, K.wk, K.bc
  local PP, EPI, UN, DIL, LINE, SPLIT = K.pp, K.epi, K.un, K.dil, K.line, K.split
  local LARGE = K.large == 1
  jitkc.require(KD == 1 or (UN == 1 and DIL == 1 and LINE == 0), "k2 rows: 3-D tiles take un 1, dil 1, no line")
  jitkc.require(K.cf == 0, "k2 rows: channels-first rows are not ported yet")
  jitkc.require(SPLIT == 0 or (KD == 1 and PP == 0 and LINE == 0), "k2 rows: split-C takes 2-D pp 0 tiles")
  jitkc.require(UN >= 1 and 16 % UN == 0 and (UN == 1 or (KD == 1 and LINE == 0)), "k2 rows: batch unfold")
  jitkc.require(PP == 0 or (PP == 1 and WK == 2 and LINE == 0), "k2 rows: ping-pong needs two channel halves")
  jitkc.require(target.has_mfma and target.wave_size == 64, "k2 rows: CDNA 16x16 MFMA only")
  local A = C.atom(K.atom, T)
  jitkc.require(A.dim == 16, "k2 rows: 16x16 atoms only")
  local WAVE, DIM, KA, KPL = 64, 16, A.ka, A.kpl
  local DMA16 = target.name == "gfx950"
  local SUB = DMA16 and 1 or 4 -- DMA instructions per 64-granule run
  local QI = DIM // UN
  local BQI = WQ * QI
  local BP, BN = WP * PW, WK * FN * DIM
  local HWI = (LINE == 1 and BP * BQI or BQI) + (S - 1) * DIL
  local NW = WP * WQ * WK
  local HH = LINE == 1 and 1 or BP + (R - 1) * DIL
  local HW = UN * HWI
  local ROWH, ROWQ = LINE == 1 and 0 or 1, LINE == 1 and BQI or 0
  local GE = 16 // SZ -- elements per granule
  local G = BC // GE -- granules per pixel per chunk
  local ROWG = HW * G
  local NG = HH * ROWG -- granules per stage
  local KK = BC // KA
  local NQ = S * KK -- steps per chunk
  local RUNROW = DIL <= PW
  local NR = RUNROW and PW + (R - 1) * DIL or R * PW
  local function at(p, r) return RUNROW and p + r * DIL or r * PW + p end
  local function rowOf(i) return RUNROW and i or (i // PW) * DIL + i % PW end
  local FB = KPL * SZ
  local FRAG = WAVE * FB
  jitkc.require(BC % GE == 0 and BC % KA == 0 and G >= 1 and (G & (G - 1)) == 0, "k2 rows: chunk")
  jitkc.require(WAVE % G == 0 and G <= 8, "k2 rows: DMA lane map")
  local XPI = WAVE // G -- columns per DMA instruction
  local XG = (HW + XPI - 1) // XPI -- instructions per halo row
  local NI = HH * XG -- instructions per stage
  -- Column strips (ping-pong, 16-byte DMA): wave xg < XG fills all HH rows of the xg-th strip. Without ping-pong
  -- the strips leave the DMA on fewer waves (1-2% slower in the original); there, and elsewhere, the NI
  -- instructions are dealt round-robin over the waves.
  local STRIP = DMA16 and UN == 1 and XG <= NW and PP == 1
  local IPW = STRIP and HH or (NI + NW - 1) // NW
  local DSTEPS = NQ > 1 and NQ - 1 or 1
  local DPS = (IPW + DSTEPS - 1) // DSTEPS
  local RAWF = FB == 16 and "vec<i32,4>" or FB == 8 and "vec<i32,2>" or "i32"
  -- XOR8 (dword DMA with 8-byte fragments: gfx908 / gfx90a / gfx942 16-bit tiles): a pixel's 2 G 8-byte chunks are
  -- XOR-permuted by key8(x) = (x / (8 / G)) mod 2 G, the pixel's 128-byte period index, so the 16 consecutive columns a
  -- b64 read pass takes (one chunk each) land on 16 distinct 8-byte bank pairs; the granule rotation leaves them on
  -- 4 (G 2: 4-way). The dword DMA places any dword, so it fetches the permuted chunk; 16-byte DMA (gfx950) keeps the
  -- granule rotation.
  local XOR8 = not DMA16 and FB == 8 and G <= 4
  local CE = 8 // SZ -- elements per 8-byte chunk
  local function key8(x) return (x / (8 // G)) & (2 * G - 1) end

  local st = {jitkc.lds(T, NG * GE, {name = "k2rows0"}), jitkc.lds(T, NG * GE, {name = "k2rows1"})}

  local tid = jitkc.thread_id(0)
  local wave = jitkc.uniform(tid / WAVE)
  local wq, wp, wk = wave % WQ, (wave / WQ) % WP, wave / (WQ * WP)
  -- Lane-derived values are recomputed from an opaque, masked lane id where they are used, so the compiler
  -- does not hoist dozens of per-step invariants into live registers.
  local function olane() return jitkc.opaque(tid) & (WAVE - 1) end

  -- Tile walk: XCD x of the nx XCDs holds blocks b = x mod nx and owns a share of the tiles proportional to its
  -- block count; its blocks take them round-robin (neighbouring tiles share an L2).
  local kBlocks = (P.k + (BN - 1)) / BN
  local imgGroups = UN == 1 and P.n or (P.n + (UN - 1)) / UN
  local tiles = (P.tiles_w * P.tiles_h):cast("i64") * (imgGroups * kBlocks):cast("i64")
  if KD > 1 then tiles = tiles * P.dout:cast("i64") end -- 3-D: a tile is also one output plane
  -- SPLIT 1 (split-C, an under-filled grid): splits copies of every tile, copy z reducing channel chunks
  -- [z cps, (z + 1) cps) into f32 partials ws[z] (conv_split_reduce adds them in split order).
  local total = SPLIT == 1 and tiles * P.splits:cast("i64") or tiles
  local gsz = jitkc.num_groups(0)
  local nx = DMA16 and i32(8) or jitkc.max(P.xcds, i32(1))
  local bid = jitkc.block_id(0)
  local xcd = jitkc.urem(bid, nx)
  local loc = jitkc.udiv(bid, nx)
  local function cum(x) return x * jitkc.udiv(gsz, nx) + jitkc.min(x, jitkc.urem(gsz, nx)) end
  local bpx = cum(xcd + 1) - cum(xcd)
  local tEnd = (total * cum(xcd + 1):cast("i64") / gsz:cast("i64")):cast("i32")
  local tFirst = (total * cum(xcd):cast("i64") / gsz:cast("i64")):cast("i32") + loc
  local nCh = (P.c + (BC - 1)) / BC
  -- 3-D (KD > 1): a tile is also one output plane od. Its chunks run over the depth taps whose input plane is in
  -- the image, [t0, t0 + nv / nCh), times the channel chunks: chunk v is tap t0 + v / nCh, channel chunk v % nCh.
  -- An output plane with no such tap runs one tap of an out-of-image plane (zero input), so it still writes zeros.
  -- A tile's chunks are [c0, nv): every chunk (c0 0), or the split copy z's range (c0 = z cps, nv its end).
  local function decode(t)
    local z, c0 = i32(0), i32(0)
    if SPLIT == 1 then
      local tilesI = tiles:cast("i32")
      z = jitkc.udiv(t, tilesI)
      t = t - z * tilesI
      c0 = z * P.cps
    end
    local kb = jitkc.urem(t, kBlocks)
    local r1 = jitkc.udiv(t, kBlocks)
    local tq = jitkc.urem(r1, P.tiles_w)
    local r2 = jitkc.udiv(r1, P.tiles_w)
    local tp = jitkc.urem(r2, P.tiles_h)
    local tc = {kb = kb, oh0 = tp * BP, ow0 = tq * (LINE == 1 and BP * BQI or BQI)}
    if KD > 1 then
      local r3 = jitkc.udiv(r2, P.tiles_h)
      tc.od = jitkc.urem(r3, P.dout)
      tc.img = jitkc.udiv(r3, P.dout)
      local lo, hi = P.pad_d - tc.od, P.di + P.pad_d - tc.od -- taps [lo, hi) are in the image
      local t0, t1 = jitkc.max(lo, i32(0)), jitkc.min(hi, i32(KD))
      local any = t1:gt(t0)
      tc.t0 = jitkc.select(any, t0, i32(0))
      tc.nv = jitkc.select(any, t1 - t0, i32(1)) * nCh
    else
      tc.img = jitkc.udiv(r2, P.tiles_h) * UN
      tc.od, tc.t0, tc.nv = i32(0), i32(0), nCh
    end
    tc.z, tc.c0 = z, c0
    if SPLIT == 1 then tc.nv = jitkc.min(c0 + P.cps, nCh) end
    return tc
  end
  -- Chunk v of tile tc: its channel chunk, depth tap and (3-D) input plane, and whether that plane is in the image.
  local function srcOf(tc, v)
    if KD == 1 then return {cc = v, tap = i32(0), plane = i32(0)} end
    local tv = v / nCh
    local plane = tc.od - P.pad_d + tc.t0 + tv
    return {cc = v - tv * nCh, tap = tc.t0 + tv, plane = plane, pok = plane:ult(P.di)}
  end
  local function inPlane(src, ok) return src.pok and jitkc.and_(ok, src.pok) or ok end

  local imgElems = (P.di * P.hi * P.wi):cast("i64") * P.c:cast("i64")
  local OOB = i32(C.OOB)
  -- The buffer of a chunk's input and the buffer row of its plane's row 0: the image (the default build; images
  -- under 2 GiB), or a window from the halo's first row rb of the plane (K2_LARGE: 64-bit window base, 32-bit
  -- offsets from it; a plane outside the input reads nothing, so it takes plane 0's window).
  -- UN > 1 (2-D): the tile's images in one buffer in either build (the planner keeps UN images under 2 GiB); the
  -- last group's missing images read as zero (imgs: the group's images).
  local imgBytes = P.hi * P.wi * P.c * SZ
  local function imgsOf(tc) return jitkc.min(P.n - tc.img, i32(UN)) end
  local function rsrcOf(tc, src)
    if UN > 1 then
      return buffer.resource(P.x:at(tc.img:cast("i64") * imgElems), imgBytes * imgsOf(tc)), i32(0)
    end
    local prow = KD > 1 and jitkc.select(src.pok, src.plane * P.hi, i32(0)) or i32(0)
    if LARGE then
      local rb = tc.oh0 - P.pad_h
      local from = tc.img:cast("i64") * imgElems + (prow + rb):cast("i64") * (P.wi * P.c):cast("i64")
      return C.window(P.x, from, SZ), i32(0) - rb
    end
    return buffer.resource(P.x:at(tc.img:cast("i64") * imgElems), P.di * P.hi * P.wi * P.c * SZ), prow
  end
  -- This wave's DMA instructions [i0, i1) (jkl) of chunk cc of tile tc into stage sti. Lane l takes column
  -- x = XPI xg + l / G and slot l % G, so its granule g = (l % G - x) mod G is the same for every instruction.
  -- Out-of-image pixels and channels past c read as zero (out-of-range offsets).
  local function dma(sti, tc, src, i0, i1)
    local cc = src.cc
    local rsrc, rb = rsrcOf(tc, src)
    local cbytes = cc * BC * SZ
    local ln = olane()
    local wv = jitkc.opaque(wave, "s")
    local stage = st[sti + 1]
    local imgs = UN > 1 and imgsOf(tc) or nil
    -- Halo column x (UN > 1): image u, its column; the lane's whole offset in the group's buffer.
    local function unfold(x, ih, rest, ok)
      local u = x / HWI
      local iw = tc.ow0 - P.pad_w + (x - u * HWI)
      local okk = jitkc.and_(jitkc.and_(jitkc.and_(ok, ih:ult(P.hi)), iw:ult(P.wi)), u:lt(imgs))
      return jitkc.select(okk, u * imgBytes + (ih * P.wi + iw) * P.c * SZ + rest, OOB)
    end
    if DMA16 then
      local lx = ln / G
      local gofs = ((ln % G - lx) & (G - 1)) * GE
      local iwl = tc.ow0 - P.pad_w + lx
      local cok = gofs:lt(P.c - cc * BC)
      for it = i0, math.min(i1, IPW) - 1 do
        local i = wv + it * NW
        jitkc.if_(i:lt(NI), function()
          local h = i / XG
          local xg = i - h * XG
          local ih = tc.oh0 - P.pad_h + h
          local off
          if UN == 1 then
            local iw = iwl + xg * XPI
            local ok = inPlane(src, jitkc.and_(jitkc.and_(ih:ult(P.hi), iw:ult(P.wi)), cok))
            off = jitkc.select(ok, (((ih + rb) * P.wi + iw) * P.c + gofs) * SZ, OOB)
          else
            off = unfold(xg * XPI + lx, ih, gofs * SZ, cok)
          end
          local function issue()
            rsrc:load_lds(jitkc.uniform(stage:at((h * ROWG + xg * WAVE) * GE)), 16, off, cbytes)
          end
          if HW % XPI == 0 then issue() else jitkc.if_((xg * XPI + lx):lt(HW), issue) end
        end)
      end
      return
    end
    -- Dword DMA: sub-instruction j of run (h, xg) fills granules 16 j .. 16 j + 15 of the run, lane l granule
    -- 16 j + l / 4 and its dword l % 4; the fetch address is the rotation's inverse plus the dword.
    -- XOR8: the slot's 8-byte chunk (granule slot, dword / 2) holds chunk pos ^ key(x) of the pixel (its own
    -- inverse; XPI is a multiple of the key's period, so the run-relative column gives the key).
    local SPAN = WAVE // SUB
    local dword = (ln % SUB) * (4 // SZ)
    local lxj, lofj, cokj = {}, {}, {}
    for j = 0, SUB - 1 do
      local q = ln / SUB + j * SPAN
      local lx = q / G
      if XOR8 then
        local c = ((q % G) * 2 + (ln % SUB) / 2) ~ key8(lx)
        lxj[j] = lx
        lofj[j] = ((UN == 1 and lx * P.c or i32(0)) + c * CE + (ln % 2) * (4 // SZ)) * SZ
        cokj[j] = (c * CE):lt(P.c - cc * BC)
      else
        local gran = (q % G - lx) & (G - 1)
        lxj[j] = lx
        -- UN > 1: the granule and dword part only; the pixel goes in per instruction.
        lofj[j] = ((UN == 1 and lx * P.c or i32(0)) + gran * GE + dword) * SZ
        cokj[j] = (gran * GE):lt(P.c - cc * BC)
      end
    end
    for it = i0, math.min(i1, IPW) - 1 do
      local i = wv + it * NW
      jitkc.if_(i:lt(NI), function()
        local h = i / XG
        local xg = i - h * XG
        local ih = tc.oh0 - P.pad_h + h
        if UN > 1 then
          for j = 0, SUB - 1 do
            local x = xg * XPI + lxj[j]
            local off = unfold(x, ih, lofj[j], cokj[j])
            local function issue()
              rsrc:load_lds(jitkc.uniform(stage:at((h * ROWG + xg * WAVE + j * SPAN) * GE)), 4, off, cbytes)
            end
            if HW % XPI == 0 then issue() else jitkc.if_(x:lt(HW), issue) end
          end
          return
        end
        local hok = inPlane(src, ih:ult(P.hi))
        local col0 = tc.ow0 - P.pad_w + xg * XPI
        -- The run's first pixel in bytes, uniform: into soffset when it is in the image (a run left of the image
        -- keeps the negative part in the lane offset; a row outside the image adds nothing).
        local base = ((ih + rb) * P.wi + col0) * P.c * SZ
        local sbase = jitkc.select(jitkc.and_(hok, base:gt(0)), base, i32(0))
        local vbase = jitkc.select(hok, base - sbase, i32(0))
        for j = 0, SUB - 1 do
          local iw = col0 + lxj[j]
          local ok = jitkc.and_(jitkc.and_(hok, iw:ult(P.wi)), cokj[j])
          local off = jitkc.select(ok, lofj[j] + vbase, OOB)
          local function issue()
            rsrc:load_lds(jitkc.uniform(stage:at((h * ROWG + xg * WAVE + j * SPAN) * GE)), 4, off, cbytes + sbase)
          end
          if HW % XPI == 0 then issue() else jitkc.if_((xg * XPI + lxj[j]):lt(HW), issue) end
        end
      end)
    end
  end

  -- Column strips (STRIP): a lane's offset within a halo row, once per chunk (its column and granule are fixed for
  -- the chunk); an out-of-image column or a channel past c reads zero through the out-of-range offset.
  local function dmaPrep(tc, src)
    local ln = olane()
    local lx = ln / G
    local gofs = ((ln % G - lx) & (G - 1)) * GE
    local iw = tc.ow0 - P.pad_w + wave * XPI + lx
    local ok = jitkc.and_(iw:ult(P.wi), gofs:lt(P.c - src.cc * BC))
    return jitkc.select(ok, (iw * P.c + gofs) * SZ, OOB)
  end
  -- Rows [i0, i1) of this wave's strip (waves past the XG strips issue none): one scalar row offset a row; a row
  -- or plane outside the image reads zero through the out-of-range offset (it adds nothing to soffset).
  local function dmaRows(sti, tc, src, voff, i0, i1)
    jitkc.if_(wave:lt(XG), function()
      local rsrc, rb = rsrcOf(tc, src)
      local rowBytes = P.wi * P.c * SZ
      local cbytes = src.cc * BC * SZ
      local stage = st[sti + 1]
      local function rows()
        for h = i0, math.min(i1, IPW) - 1 do
          local ih = tc.oh0 - P.pad_h + h
          local hok = inPlane(src, ih:ult(P.hi))
          rsrc:load_lds(jitkc.uniform(stage:at((h * ROWG + wave * WAVE) * GE)), 16, jitkc.select(hok, voff, OOB),
                        jitkc.select(hok, (ih + rb) * rowBytes, i32(0)) + cbytes)
        end
      end
      if HW % XPI == 0 then rows() else jitkc.if_((wave * XPI + olane() / G):lt(HW), rows) end
    end)
  end

  -- Weights (conv_direct_format rows): this wave's run of FN fragments for (kc, s, t r) is contiguous; the
  -- pre-pass orders a depth tap's filter rows as KD R rows (tap t, row r: t R + r).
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

  -- One chunk (src: channel chunk, depth tap) of the tile from stage cs; DMA of chunk dsrc of dmaTile into the
  -- other stage when pf.
  local function chunk(acc, cs, nb, src, dmaTile, dsrc, pf)
    local cur = st[cs + 1]
    local voff = STRIP and dmaPrep(dmaTile, dsrc) or nil
    for q = 0, NQ - 1 do
      local s, kk = q // KK, (q % KK) * KA
      -- Memory phase: weights first (in-order vmcnt), then the DMA, then the input fragments.
      local wfr = {}
      for r = 0, R - 1 do wfr[r] = loadW(r, nb, src.cc, q, src.tap) end
      if q < DSTEPS then
        jitkc.if_(pf, function()
          if STRIP then
            dmaRows(1 - cs, dmaTile, dsrc, voff, q * DPS, (q + 1) * DPS)
          else
            dma(1 - cs, dmaTile, dsrc, q * DPS, (q + 1) * DPS)
          end
        end)
      end
      local xin = {}
      do
        local l = olane()
        local lc = l % DIM
        -- UN > 1: lane column lc is column lc % QI of image lc / QI, whose halo row starts at (lc / QI) HWI.
        local x = UN == 1 and wq * DIM + lc + s * DIL or (lc / QI) * HWI + wq * QI + lc % QI + s * DIL
        local ch = A.kbase(l) + kk
        local base
        if XOR8 then
          base = x * (G * GE) + ((ch / CE) ~ key8(x)) * CE + ch % CE
        else
          local slot = x * G + ((ch / GE + x) % G)
          base = slot * GE + ch % GE
        end
        for rr = 0, NR - 1 do
          local rowOff = (wp * PW + rowOf(rr)) * ((LINE == 1 and BQI * G or ROWG) * GE)
          xin[rr] = cur:load(base + rowOff, A.frag, math.min(FB, 16))
        end
      end
      if q == NQ - 1 then
        jitkc.wait{vm = 0}
      elseif PP == 1 then
        -- The weights landed; this step's DMA (issued after them) may stay in flight. Count what every wave
        -- issues (a wave with one more waits a little longer); SUB instructions per issue slot, vmcnt <= 63.
        local i0, i1 = q * DPS, math.min((q + 1) * DPS, IPW)
        local full = STRIP and IPW or NI // NW
        local dmin = i1 <= full and i1 - i0 or (i0 < full and full - i0 or 0)
        local dm = math.min(math.max(dmin, 0) * SUB, 63)
        jitkc.if_(pf, function() jitkc.wait{vm = dm} end, function() jitkc.wait{vm = 0} end)
      end
      if PP == 1 then
        jitkc.barrier("lds_nowait")
        sched.prio(1)
      end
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
      if PP == 1 then
        sched.prio(0)
        jitkc.barrier("lds_nowait")
      end
    end
    if PP == 0 then jitkc.barrier("lds_nowait") end
    return acc
  end

  -- The output plane of tile tc: the image (2-D), or the image's plane od (3-D).
  local function outPlane(tc)
    if KD == 1 then return tc.img:cast("i64") end
    return tc.img:cast("i64") * P.dout:cast("i64") + tc.od:cast("i64")
  end
  -- Lane column c (0..15) of the wave's 16: its output column (before a line tile's row offset) and image. UN > 1:
  -- 16 / UN columns of each of UN consecutive images; an image past n (the last group) is masked.
  local function colOf(tc, c)
    if UN == 1 then return tc.ow0 + wq * DIM + c, tc.img end
    return tc.ow0 + wq * QI + c % QI, tc.img + c / QI
  end
  local function planeOf(tc, img) return KD == 1 and img:cast("i64") or outPlane(tc) end
  local function imgOk(img, ok) return UN > 1 and jitkc.and_(ok, img:lt(P.n)) or ok end

  -- The fused epilogue on the tile's accumulators (lane: channels nb + 16 j + 4 (l / 16) + i of column ow).
  local hooked = SPLIT == 0 and jitkc.hooks()["y"] ~= nil and jitkc.hooks()["y"].requested
  local function epilogue(acc, tc, nb)
    if not hooked then return acc end
    local l = olane()
    local lc = l % DIM
    local ow, img = colOf(tc, lc)
    local I64 = function(x) return x:cast("i64") end
    for p = 0, PW - 1 do
      local oh = tc.oh0 + (wp * PW + p) * ROWH
      local owp = ow + (wp * PW + p) * ROWQ
      for j = 0, FN - 1 do
        local k = aidx(p, j)
        local v = acc[k]
        for i = 0, 3 do
          local n = nb + j * DIM + (l / DIM) * 4 + i
          local ok = imgOk(img, jitkc.and_(jitkc.and_(oh:lt(P.ho), owp:lt(P.wo)), n:lt(P.k)))
          v = v:insert(i, jitkc.epilogue("y", v:extract(i), {i0 = jitkc.const("i64", 0), i1 = I64(img),
                                         i2 = I64(tc.od), i3 = I64(oh), i4 = I64(owp), i5 = I64(n)}, ok))
        end
        acc[k] = v
      end
    end
    return acc
  end
  local function pack4(v)
    if TO == "f32" then return v end
    return v:cast("vec<" .. TO .. ",4>")
  end
  -- Direct epilogue: each lane stores channels n .. n + 3 of column ow for each row p (split-C: f32 partials into
  -- ws[z], laid out as the output).
  local outElems = (P.n * P.dout * P.ho * P.wo):cast("i64") * P.k:cast("i64")
  local function store(acc, tc, nb)
    local HO, WO, KK_ = jitkc.opaque(P.ho, "s"), jitkc.opaque(P.wo, "s"), jitkc.opaque(P.k, "s")
    local out = SPLIT == 1 and P.ws:at(tc.z:cast("i64") * outElems) or P.y
    local TS = SPLIT == 1 and "f32" or TO
    local function packS(v) return SPLIT == 1 and v or pack4(v) end
    local l = olane()
    local lc = l % DIM
    local ow, img = colOf(tc, lc)
    local vec = (KK_ & 3):eq(0)
    for p = 0, PW - 1 do
      local oh = tc.oh0 + (wp * PW + p) * ROWH
      local owp = ow + (wp * PW + p) * ROWQ
      jitkc.if_(imgOk(img, jitkc.and_(oh:lt(HO), owp:lt(WO))), function()
        local yp = ((planeOf(tc, img) * HO:cast("i64") + oh:cast("i64")) * WO:cast("i64") + owp:cast("i64"))
          * KK_:cast("i64")
        for j = 0, FN - 1 do
          local n = nb + j * DIM + (l / DIM) * 4
          local v = packS(acc[aidx(p, j)])
          jitkc.if_(jitkc.and_(vec, (n + 3):lt(KK_)), function()
            out:store(yp + n:cast("i64"), v, math.min(16, 4 * C.bytes(TS)))
          end, function()
            for i = 0, 3 do
              jitkc.if_((n + i):lt(KK_), function() out:store(yp + (n + i):cast("i64"), v:extract(i)) end)
            end
          end)
        end
      end)
    end
  end
  -- Staged epilogue (EPI 1, 16-bit output): each wave transposes its tile through a private slot of the stage
  -- the last chunk consumed; granule gi of pixel x sits at gi ^ key(x), key(x) = (x / XR) mod GP, and pixels
  -- x >= 8 swap the two 8-byte halves of each granule (conflict-free writes); 16-byte pieces go to y.
  local GP = FN * DIM * C.bytes(TO) // 16
  local STAGED = EPI == 1 and C.bytes(TO) == 2 and SPLIT == 0 and GP >= 1 and (GP & (GP - 1)) == 0 and GP <= 8
    and WAVE // GP <= DIM and DIM * GP * NW <= NG
  local function storeStaged(acc, sti, tc, nb)
    local XR = GP < 8 and 8 // GP or 1
    local slotEl = wave * (DIM * GP * GE) -- element offset of this wave's slot
    local sl = st[sti + 1]
    local l = olane()
    local x, g = l % DIM, l / DIM
    local px, c8 = l / GP, l % GP
    local PPI = WAVE // GP
    local HO, WO, KK_ = jitkc.opaque(P.ho, "s"), jitkc.opaque(P.wo, "s"), jitkc.opaque(P.k, "s")
    local V4 = "vec<" .. TO .. ",4>"
    local slTO = TO == T and sl or sl:bitcast("ptr<" .. TO .. ",lds>")
    for p = 0, PW - 1 do
      local oh = tc.oh0 + (wp * PW + p) * ROWH
      for j = 0, FN - 1 do
        local o = pack4(acc[aidx(p, j)])
        local gi = (g * 4 + j * DIM) * C.bytes(TO) / 16
        local half = ((g * 4 * C.bytes(TO)) % 16) ~ ((x >> 3) * 8)
        local gran = x * GP + (gi ~ ((x / XR) & (GP - 1)))
        slTO:store(slotEl + (gran * 16 + half) / 2, o, 8)
      end
      jitkc.barrier("wave")
      for kq = 0, DIM // PPI - 1 do
        local xx = px + kq * PPI
        local gran = xx * GP + (c8 ~ ((xx / XR) & (GP - 1)))
        local v = slTO:load(slotEl + gran * 8, "vec<" .. TO .. ",8>", 16):bitcast("vec<i32,4>")
        local sw = jitkc.shuffle(v, v, {2, 3, 0, 1})
        v = jitkc.select(((xx >> 3) & 1):ne(0), sw, v)
        local owb, img = colOf(tc, xx)
        local ow = owb + (wp * PW + p) * ROWQ
        local n = nb + c8 * (16 // C.bytes(TO))
        jitkc.if_(imgOk(img, jitkc.and_(jitkc.and_(oh:lt(HO), ow:lt(WO)), n:lt(KK_))), function()
          local o64 = ((planeOf(tc, img) * HO:cast("i64") + oh:cast("i64")) * WO:cast("i64") + ow:cast("i64"))
            * KK_:cast("i64") + n:cast("i64")
          P.y:store(o64, v:bitcast("vec<" .. TO .. ",8>"), 16)
        end)
      end
      jitkc.barrier("wave")
    end
  end

  -- Ping-pong with column strips: the staged epilogue without block barriers. Each wave owns two slots at the end
  -- of the stage the last chunk consumed and stages row p + 1 while row p is read back. The next tile's DMA into
  -- that stage starts with the step-0 rows [0, DPS), which the slots lie past; the only wave that can issue them
  -- before another wave's last slot read is a lead-group wave at step 0, and every later step follows a barrier
  -- the lagging group reaches only after its epilogue.
  local NSLOT = NW * 2 * DIM * GP -- granules
  local EPINB = STRIP and PP == 1 and STAGED and NG - NSLOT >= DPS * ROWG
  local function storeStagedNb(acc, sti, tc, nb)
    local XR = GP < 8 and 8 // GP or 1
    local slotsEl = ((NG - NSLOT) + wave * (2 * DIM * GP)) * GE -- element offset of this wave's two slots
    local sl = st[sti + 1]
    local slTO = TO == T and sl or sl:bitcast("ptr<" .. TO .. ",lds>")
    local PPI = WAVE // GP
    local HO, WO, KK_ = jitkc.opaque(P.ho, "s"), jitkc.opaque(P.wo, "s"), jitkc.opaque(P.k, "s")
    local function slotOf(p) return slotsEl + (p % 2) * (DIM * GP * GE) end
    local function stageRow(p)
      local l = olane()
      local x, g = l % DIM, l / DIM
      for j = 0, FN - 1 do
        local o = pack4(acc[aidx(p, j)])
        local gi = (g * 4 + j * DIM) * C.bytes(TO) / 16
        local half = ((g * 4 * C.bytes(TO)) % 16) ~ ((x >> 3) * 8)
        local gran = x * GP + (gi ~ ((x / XR) & (GP - 1)))
        slTO:store(slotOf(p) + (gran * 16 + half) / 2, o, 8)
      end
    end
    stageRow(0)
    for p = 0, PW - 1 do
      -- Lanes read other lanes' writes of row p and overwrite the slot read two rows back: keep LDS accesses
      -- from moving across rows (the LDS keeps a wave's order).
      jitkc.barrier("wave")
      local l = olane()
      local px, c8 = l / GP, l % GP
      local v = {}
      for kq = 0, DIM // PPI - 1 do
        local xx = px + kq * PPI
        local gran = xx * GP + (c8 ~ ((xx / XR) & (GP - 1)))
        v[kq] = slTO:load(slotOf(p) + gran * 8, "vec<" .. TO .. ",8>", 16):bitcast("vec<i32,4>")
      end
      if p + 1 < PW then stageRow(p + 1) end
      local oh = tc.oh0 + wp * PW + p
      for kq = 0, DIM // PPI - 1 do
        local xx = px + kq * PPI
        local sw = jitkc.shuffle(v[kq], v[kq], {2, 3, 0, 1})
        local vv = jitkc.select(((xx >> 3) & 1):ne(0), sw, v[kq])
        local ow = tc.ow0 + wq * DIM + xx
        local n = nb + c8 * (16 // C.bytes(TO))
        jitkc.if_(jitkc.and_(jitkc.and_(oh:lt(HO), ow:lt(WO)), n:lt(KK_)), function()
          local o64 = ((outPlane(tc) * HO:cast("i64") + oh:cast("i64")) * WO:cast("i64") + ow:cast("i64"))
            * KK_:cast("i64") + n:cast("i64")
          P.y:store(o64, vv:bitcast("vec<" .. TO .. ",8>"), 16)
        end)
      end
    end
  end

  -- State through the walk: {t, v (the tile's chunk), the tile's fields, accumulators}. A 2-D tile's od, t0 and nv
  -- are constants (plane 0, every channel chunk), not carried.
  local TF = KD > 1 and {"kb", "oh0", "ow0", "img", "od", "t0", "nv"} or {"kb", "oh0", "ow0", "img"}
  if SPLIT == 1 then TF = {"kb", "oh0", "ow0", "img", "nv", "z", "c0"} end
  local function tileDefaults() return {od = i32(0), t0 = i32(0), nv = nCh, z = i32(0), c0 = i32(0)} end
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

  -- One chunk from stage sc, then (the tile's last chunk) its epilogue and the move to the block's next tile.
  local function step(s, sc)
    local last = (s.cc + 1):ge(s.tc.nv)
    local hasNext = (s.t + bpx):lt(tEnd)
    local nxt = decode(s.t + bpx)
    local dt = tileDefaults()
    for _, f in ipairs(TF) do
      dt[f] = jitkc.select(jitkc.and_(last, hasNext), nxt[f], s.tc[f])
    end
    local nb = s.tc.kb * BN + wk * (FN * DIM)
    -- pf through jitkc.uniform: a boolean LLVM cannot prove uniform becomes a lane mask whose if / else the
    -- structurizer turns into flow blocks, and its wait-count pass then sees a path past both of the step's waits
    -- (and waited on each weight load inside the ping-pong MMA section).
    local pf = jitkc.uniform(jitkc.select(jitkc.or_(jitkc.not_(last), hasNext), i32(1), i32(0))):ne(0)
    local acc = chunk(s.acc, sc, nb, srcOf(s.tc, s.cc), dt, srcOf(dt, jitkc.select(last, dt.c0, s.cc + 1)), pf)
    local keep = {s.t, s.cc + 1}
    for _, f in ipairs(TF) do keep[#keep + 1] = s.tc[f] end
    for k = 1, NACC do keep[#keep + 1] = acc[k] end
    return unpack({jitkc.if_(last, function()
      local a2 = epilogue(acc, s.tc, nb)
      -- 16-byte stores need whole granules of output channels.
      local whole = (P.k & (16 // C.bytes(TO) - 1)):eq(0)
      if EPINB then
        jitkc.if_(whole, function() storeStagedNb(a2, sc, s.tc, nb) end, function() store(a2, s.tc, nb) end)
      elseif STAGED and PP == 1 then
        -- A group's last post-MMA barrier pairs with the other group's pre-MMA barrier, which follows that
        -- group's last reads of stage sc, so each group stages its own slots there right away. Of the two
        -- barriers after it, the first pairs with the other group finishing its MMAs, the second with it
        -- finishing its epilogue (wave group 1 is one barrier behind throughout): no wave issues the next tile's
        -- DMA into stage sc before every slot is read back, and the lag is the same afterwards.
        jitkc.if_(whole, function() storeStaged(a2, sc, s.tc, nb) end, function() store(a2, s.tc, nb) end)
        jitkc.barrier("lds_nowait")
        jitkc.barrier("lds_nowait")
      elseif STAGED then
        -- The chunk just read stage sc and its end barrier passed, so that stage is free.
        jitkc.if_(whole, function()
          storeStaged(a2, sc, s.tc, nb)
          jitkc.barrier("lds_nowait")
        end, function() store(a2, s.tc, nb) end)
      else
        store(a2, s.tc, nb)
      end
      local l = {s.t + bpx, dt.c0}
      for _, f in ipairs(TF) do l[#l + 1] = dt[f] end
      for _, z in ipairs(zeros()) do l[#l + 1] = z end
      return table.unpack(l)
    end, function() return table.unpack(keep) end)})
  end

  -- The block's chunks as one stream over its tiles, two per iteration (stage 0, then stage 1).
  -- 2-D: tiles x channel chunks steps. 3-D and split-C: a tile's chunk count depends on its output plane or split
  -- copy, so a scalar pass over the block's tiles sums them first (the original's while loop, as a counted loop).
  local ntile = jitkc.select(tFirst:lt(tEnd), (tEnd - tFirst + bpx - 1) / bpx, i32(0))
  local steps
  if KD == 1 and SPLIT == 0 then
    steps = ntile * nCh
  else
    steps = jitkc.for_(i32(0), ntile, 1, {i32(0)}, function(i, acc)
      local tc = decode(tFirst + i * bpx)
      return acc + (tc.nv - tc.c0)
    end)
  end
  local tc0 = decode(tFirst)
  local src0 = srcOf(tc0, tc0.c0)
  jitkc.if_(steps:gt(0), function()
    if STRIP then
      dmaRows(0, tc0, src0, dmaPrep(tc0, src0), 0, IPW)
    else
      dma(0, tc0, src0, 0, IPW)
    end
    jitkc.wait{vm = 0}
  end)
  jitkc.barrier("lds_nowait")
  -- Ping-pong: wave group 1 starts one barrier behind group 0, and group 0 ends with the barrier that pairs
  -- with group 1's last.
  if PP == 1 then jitkc.if_(wk:eq(1), function() jitkc.barrier("lds_nowait") end) end
  local s0 = {t = tFirst, cc = tc0.c0, tc = tc0, acc = zeros()}
  jitkc.for_(i32(0), steps, 2, pack(s0), function(k, ...)
    local s = step(unpack({...}), 0)
    local l1 = pack(s)
    local res = {jitkc.if_((k + 1):lt(steps), function() return table.unpack(pack(step(unpack(l1), 1))) end,
                           function() return table.unpack(l1) end)}
    return table.unpack(res)
  end)
  if PP == 1 then jitkc.if_(wk:eq(0), function() jitkc.barrier("lds_nowait") end) end
end

return M
