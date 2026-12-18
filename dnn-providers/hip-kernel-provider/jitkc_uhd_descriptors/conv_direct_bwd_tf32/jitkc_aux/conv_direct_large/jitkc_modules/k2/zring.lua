-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k2.zring: the CONV_DIRECT z-ring tile (port of k2ConvZring, ConvDirectZring.h, hip kernel provider conv branch
-- 59049d015af; the loop structure follows kernels/conv/zring/conv3d_fwd_zring): stride-1 3-D direct convolution on
-- 16 x 16 MFMA atoms (wave64), channels-last, 16-bit, with the depth ring in the accumulators.
--
-- Work. Output planes are numbered in the linear order (tile, z), a tile being TY x 16 output positions x BN output
-- channels of one image, the channel tile fastest. One workgroup per compute unit; workgroup b takes the b-th of
-- num_groups contiguous ranges of that order (lengths within one plane of each other), as one pencil per tile it
-- touches: L consecutive output planes from zs. A pencil walks the input planes zs - pd + t, t = 0 .. L + KD - 2
-- ("steps"); input plane zs - pd + t feeds output plane zs + t - dz through depth tap dz.
-- The ring: KD accumulator slots, slot dz holding output plane zs + t - dz at step t. At the end of step t slot
-- KD - 1 is complete and stored; the slots shift by one and slot 0 restarts.
-- A stage is the tile plus its halo, (TY + R - 1) x (16 + S - 1) positions x BC channels, in LDS chunk-major
-- ([16-byte channel chunk][position], each chunk's sub-plane padded to the conflict-free period of 128-bit reads:
-- 128 bytes on gfx942, 256 on gfx950). Double buffered, one barrier per stage.
-- Waves: WM along the tile's rows, WN along the output channels. A stage is a sequence of items (dy, dx, channel
-- block, dz): a wave reads its A fragments of (dy, dx, block) once and uses them for all KD depth taps; the weight
-- fragments come from global memory in the formatted order (conv_direct_format mma, ka = 32 channels: whole
-- 128-byte lines), PF items ahead of their MMAs, carried across stages. Weights are the MMA's first operand, so a
-- result lane holds 4 consecutive output channels of one position.
-- Prologue steps (the first KD - 1 of a pencil), steady steps and epilogue steps are three loops: the edge steps
-- guard each depth tap's MMAs with a uniform branch (and mask its weight loads). Deterministic.
-- Edges (knob edges 1, set by the planner when an output plane is not whole tiles): the rem columns past the last
-- whole 16-column strip are served by narrow tiles: a fragment's 16 lanes hold rf = 16 / rem rows x rem columns
-- (lane l: row l / rem, column l % rem; lanes past rf rem idle); a narrow tile's ROWS fragments are dealt to the
-- wave rows, ROWS / WM each. In a tile's last rows, a wave whose rows lie past the output skips those MMAs.

local C = jitkc.import("k2.common")
local buffer = jitkc.import("std.buffer")
local sched = jitkc.import("std.sched")

local M = {}

local i32 = C.i32

function M.build(P, K)
  local T, TO = K.xt, K.dtype
  local ES = C.bytes(T)
  jitkc.require(ES == 2 and K.math == 0, "k2 zring: 16-bit operands")
  local KD, R, S = K.kd, K.r, K.s
  local BM, BN, BC, WM, WN = K.bm, K.bn, K.bc, K.wm, K.wn
  local EDGES, LARGE = K.edges == 1, K.large == 1
  jitkc.require(target.has_mfma and target.wave_size == 64, "k2 zring: CDNA 16x16 MFMA only")
  local A = C.atom(K.atom, T)
  jitkc.require(A.dim == 16 and A.acc_slots == 4, "k2 zring: 16 x 16 MFMA atoms")
  local TX = 16
  local TY = BM // TX
  local ROWS = TY // WM -- tile rows (M blocks) per wave
  local NBW = BN // 16 // WN -- 16-channel N blocks per wave
  local THREADS = WM * WN * 64
  local VEC = 16 // ES -- channels per 16-byte chunk
  local CB = 4 * VEC -- channels per block: four lane groups' chunks
  local JB = BC // CB -- blocks per stage
  local NSL = VEC // A.kpl -- atoms per 16-byte fragment
  local PY, PX = TY + R - 1, TX + S - 1
  local PP = PY * PX
  local PPN = 0 -- a narrow tile's stage, at most (k2zNarrowSlots)
  if EDGES then
    for w = 1, 15 do PPN = math.max(PPN, (ROWS * (16 // w) + R - 1) * (w + S - 1)) end
  end
  local PPM = math.max(PPN, PP)
  jitkc.require(not EDGES or ROWS % WM == 0, "k2 zring: narrow tiles deal their fragments to the wave rows")
  local PER = (target.name == "gfx950" and 256 or 128) // 16
  local PPA = (PPM + PER - 1) // PER * PER -- positions per chunk sub-plane
  local NQ = BC // VEC -- chunks per stage
  local SUB = PPA * VEC -- elements per chunk sub-plane
  local PLANE = NQ * SUB -- elements per stage
  local BUFS = PLANE + VEC -- a stage and the dummy slot of the copy lanes past it
  local TC = PPA * NQ -- 16-byte slots per stage
  local RC = (TC + THREADS - 1) // THREADS
  local NG = R * S * JB -- groups (dy, dx, block)
  local NI = NG * KD -- items (group, dz)
  -- Weight prefetch depth (items ahead), as the original: 8 on gfx950, 5 elsewhere; edge builds hold more state
  -- and take 4, except gfx950 bm 256 edge builds, where 4 spilled 8 VGPRs to scratch in this port (3 does not).
  local PF = EDGES and ((target.name == "gfx950" and BM >= 256) and 3 or 4) or (target.name == "gfx950" and 8 or 5)
  PF = math.min(PF, NI)
  jitkc.require(BM % TX == 0 and TY % WM == 0 and BN % (16 * WN) == 0 and BC % CB == 0 and VEC % A.kpl == 0,
                "k2 zring: tile")
  local OOB = i32(C.OOB)
  local V8 = "vec<" .. T .. ",8>"
  local RAW = "vec<i32,4>"

  local lds = jitkc.lds(T, 2 * BUFS, {name = "k2zring"})

  local tid = jitkc.thread_id(0)
  local lane = tid % 64
  local wave = jitkc.uniform(tid / 64)
  local wm, wn = wave % WM, wave / WM
  local lm, lg = lane % 16, lane / 16

  -- Work ranges over the linear order (tile, z). Edges: tiles_w whole strips x tiles_h tile rows, then tiles_d
  -- narrow tiles, per image and channel tile.
  local ntk = P.kpad / BN
  local tilesX, tilesY, dOut = P.tiles_w, P.tiles_h, P.dout
  local tilesPer = EDGES and tilesX * tilesY + P.tiles_d or tilesX * tilesY
  local total = ntk * tilesPer * P.n * dOut
  local groups, bid = jitkc.num_groups(0), jitkc.block_id(0)
  local share = jitkc.uniform(jitkc.udiv(total, groups))
  local extra = total - share * groups
  local u0 = bid * share + jitkc.min(bid, extra)
  local u1 = u0 + share + jitkc.select(bid:lt(extra), i32(1), i32(0))
  local firstTile = jitkc.uniform(jitkc.udiv(u0, dOut))
  local npen = jitkc.select(u1:gt(u0), jitkc.uniform(jitkc.udiv(u1 - 1, dOut)) - firstTile + 1, i32(0))

  local hwc = P.hi * P.wi * P.c
  -- Formatted weights wf[((tap ca + c / CB) kpad + n) CB + c % CB]: bytes per CB-channel block of every column
  -- (KB) and per tap (TAPB).
  local KB = P.kpad * (CB * ES)
  local TAPB = P.ca * KB
  local wr = buffer.resource(P.w, TAPB * (KD * R * S))
  local function bLane(j) return ((16 * (wn * NBW + j) + lm) * CB + VEC * lg) * ES end
  local aLane = lg * SUB + (wm * (ROWS * PX) + lm) * VEC

  local ZERO = A.zero()
  local function frags(raw)
    local v = raw:bitcast(V8)
    if NSL == 1 then return {v} end
    local f = {}
    for s = 0, NSL - 1 do
      local idx = {}
      for e = 0, A.kpl - 1 do idx[#idx + 1] = s * A.kpl + e end
      f[s + 1] = jitkc.shuffle(v, v, idx)
    end
    return f
  end

  -- One pencil of tile `tile` (NARROW: an edge tile's narrow form).
  local function pencil(tile, NARROW, kt, xt, yt, img, nq)
    local NFR = NARROW and ROWS // WM or ROWS -- fragments a wave holds
    local NACC = KD * NFR * NBW
    local function aidx(dz, i, j) return (dz * NFR + i) * NBW + j + 1 end
    local tb = tile * dOut
    local zs = jitkc.uniform(jitkc.max(u0, tb) - tb)
    local L = jitkc.uniform(jitkc.min(u1, tb + dOut) - tb) - zs
    local x0, y0 = xt * TX, yt * TY
    local k0 = kt * BN
    local kofs = k0 * (CB * ES)
    local rem = P.wo - tilesX * TX
    local rf = NARROW and i32(16) / rem or i32(1)
    local lr = NARROW and lm / rem or i32(0)
    local lc = NARROW and lm - lr * rem or i32(0)
    local yA = NARROW and nq * (ROWS * rf) or y0
    local pxr = NARROW and rem + (S - 1) or i32(PX)
    local ppr = NARROW and (rf * ROWS + (R - 1)) * pxr or i32(PP)
    -- live: the fragments this wave computes (those with rows in the output), wave-uniform.
    local live
    if not EDGES then
      live = i32(ROWS)
    elseif NARROW then
      local n = (P.ho - yA - wm * (ROWS // WM) * rf + rf - 1) / rf
      live = jitkc.uniform(jitkc.min(jitkc.max(n, i32(0)), i32(ROWS // WM)))
    else
      live = jitkc.min(jitkc.max(P.ho - y0 - wm * ROWS, i32(0)), i32(ROWS))
    end
    local waveLive = live:gt(0)
    local laneSlot = NARROW and lg * SUB + ((wm * (ROWS // WM) * rf + lr) * pxr + lc) * VEC or aLane

    -- Stage copy: 16-byte slot i = tid + r THREADS is octet o = i / 8 -> chunk o % NQ, positions 8 (o / NQ) .. + 7.
    local tidp = jitkc.opaque(tid)
    local cpOff, cpLds = {}, {}
    for r = 0, RC - 1 do
      local i = tidp + r * THREADS
      local o, e = i / 8, i % 8
      local qq, p = o % NQ, (o / NQ) * 8 + e
      local py = p / pxr
      local px = p - py * pxr
      local iy, ix = yA - P.pad_h + py, x0 - P.pad_w + px
      local inb = jitkc.and_(jitkc.and_(i:lt(TC), p:lt(ppr)), jitkc.and_(iy:ult(P.hi), ix:ult(P.wi)))
      cpOff[r] = jitkc.select(inb, ((iy * P.wi + ix) * P.c + VEC * qq) * ES, OOB)
      cpLds[r] = jitkc.select(i:lt(TC), qq * SUB + p * VEC, i32(PLANE))
    end
    local function loadPlane(zin, c0)
      local zok = zin:ult(P.di)
      local zc = jitkc.select(zok, zin, i32(0))
      local rsrc, so
      if LARGE then
        rsrc = C.window(P.x, (img:cast("i64") * P.di:cast("i64") + zc:cast("i64")) * hwc:cast("i64"), ES)
        so = c0 * ES
      else
        rsrc = buffer.resource(P.x:at(img:cast("i64") * P.di:cast("i64") * hwc:cast("i64")), P.di * hwc * ES)
        so = (zc * hwc + c0) * ES
      end
      local pl = {}
      for r = 0, RC - 1 do pl[r] = rsrc:load(jitkc.select(zok, cpOff[r], OOB), RAW, so) end
      return pl
    end
    local function storePlane(p, pl)
      for r = 0, RC - 1 do lds:store(p * BUFS + cpLds[r], pl[r]:bitcast(V8), 16) end
    end

    -- Output plane zo from slot KD - 1: the lane holds channels 16 (wn NBW + j) + 4 lg .. + 3 of one position. The
    -- sizes go through opaque copies (recomputed per store, not held across the steps).
    local hooked = jitkc.hooks()["y"] ~= nil and jitkc.hooks()["y"].requested
    local function storeSlot(acc, zo)
      local HO, WO, KK = jitkc.opaque(P.ho, "s"), jitkc.opaque(P.wo, "s"), jitkc.opaque(P.k, "s")
      local yr, planeRow
      if LARGE then
        local planeFirst = (img:cast("i64") * P.dout:cast("i64") + zo:cast("i64")) * (HO * WO * KK):cast("i64")
        yr = C.window(P.y, planeFirst, C.bytes(TO))
        planeRow = i32(0)
      else
        local yImage = (P.dout * P.ho * P.wo):cast("i64") * P.k:cast("i64")
        yr = buffer.resource(P.y:at(img:cast("i64") * yImage), P.dout * P.ho * P.wo * P.k * C.bytes(TO))
        planeRow = zo * HO
      end
      local function out4(v, coordsOf, okOf)
        if hooked then
          for e = 0, 3 do
            local yy, xx, kc, ok = coordsOf(e)
            v = v:insert(e, jitkc.epilogue("y", v:extract(e), {i0 = jitkc.const("i64", 0), i1 = img:cast("i64"),
              i2 = zo:cast("i64"), i3 = yy:cast("i64"), i4 = xx:cast("i64"), i5 = kc:cast("i64")}, ok))
          end
        end
        local o = TO == "f32" and v or v:cast("vec<" .. TO .. ",4>")
        return TO == "f32" and o:bitcast("vec<i32,4>") or o:bitcast("vec<i32,2>")
      end
      if NARROW then
        local laneOk = lr:lt(rf)
        for i = 0, NFR - 1 do
          local yy = yA + (wm * (ROWS // WM) + i) * rf + lr
          local posOk = jitkc.and_(laneOk, yy:lt(HO))
          local pixBase = ((planeRow + yy) * WO + x0 + lc) * KK
          for j = 0, NBW - 1 do
            local kc = k0 + 16 * (wn * NBW + j) + 4 * lg
            local w = out4(acc[aidx(KD - 1, i, j)], function(e)
              return yy, x0 + lc, kc + e, jitkc.and_(posOk, (kc + e):lt(KK))
            end)
            local off = jitkc.select(jitkc.and_(posOk, kc:lt(KK)), (pixBase + kc) * C.bytes(TO), OOB)
            yr:store(off, w, i32(0))
          end
        end
        return
      end
      local colOk = (x0 + lm):lt(WO)
      for i = 0, ROWS - 1 do
        local yy = y0 + wm * ROWS + i
        jitkc.if_(yy:lt(HO), function()
          local rowBase = ((planeRow + yy) * WO + x0) * KK
          for j = 0, NBW - 1 do
            local kc = k0 + 16 * (wn * NBW + j) + 4 * lg
            local w = out4(acc[aidx(KD - 1, i, j)], function(e)
              return yy, x0 + lm, kc + e, jitkc.and_(colOk, (kc + e):lt(KK))
            end)
            local off = jitkc.select(jitkc.and_(colOk, kc:lt(KK)), (lm * KK + kc) * C.bytes(TO), OOB)
            yr:store(off, w, rowBase * C.bytes(TO))
          end
        end)
      end
    end

    -- Items (group, dz): group g = (dy, dx, jb), jb fastest.
    local function grp(g) return g // JB // S, (g // JB) % S, g % JB end
    local function loadA(ab, g)
      local dy, dx, jb = grp(g)
      local af = {}
      for i = 0, NFR - 1 do
        local off
        if NARROW then
          off = 4 * jb * SUB + ((rf * i + dy) * pxr + dx) * VEC
        else
          off = 4 * jb * SUB + ((i + dy) * PX + dx) * VEC
        end
        af[i] = frags(lds:load(ab + off, V8, 16):bitcast(RAW))
      end
      return af
    end
    local function loadB(sb, k, ok)
      local g, dz = k // KD, k % KD
      local dy, dx, jb = grp(g)
      local tap = (dz * R + dy) * S + dx
      local so = sb + tap * TAPB + jb * KB
      local bf = {}
      for j = 0, NBW - 1 do
        local v = bLane(j)
        if ok ~= nil and ok ~= true then v = jitkc.select(ok, v, OOB) end
        bf[j] = wr:load(v, RAW, so)
      end
      return bf
    end
    -- The item's MMAs into slot dz; liveGuard: fragment i only when i < live (edge steps of edge builds).
    local function mmas(acc, dz, af, braw, liveGuard)
      local fb = {}
      for j = 0, NBW - 1 do fb[j] = frags(braw[j]) end
      for s = 1, NSL do
        for i = 0, NFR - 1 do
          local function run(cur)
            local out = {}
            for j = 0, NBW - 1 do out[j + 1] = A.mma(fb[j][s], af[i][s], cur[j + 1]) end
            return out
          end
          local cur = {}
          for j = 0, NBW - 1 do cur[j + 1] = acc[aidx(dz, i, j)] end
          local res
          if liveGuard then
            res = {jitkc.if_(live:gt(i), function() return table.unpack(run(cur)) end,
                             function() return table.unpack(cur) end)}
          else
            res = run(cur)
          end
          for j = 0, NBW - 1 do acc[aidx(dz, i, j)] = res[j + 1] end
        end
      end
      for i = 0, NFR - 1 do
        for j = 0, NBW - 1 do jitkc.asm("", "v", "void", acc[aidx(dz, i, j)], {side_effects = true}) end
      end
    end

    -- One stage on buffer p: items in order; weights PF items ahead, on into the next stage's first items (carry);
    -- the A fragments one group ahead; the next stage's input loads after the first item's weight loads.
    local function stage(acc, p, sb, sbn, valid, zinN, cN, carry, edge)
      local ab = p * BUFS + laneSlot
      local bq = {}
      for k = 0, PF - 1 do bq[k] = carry[k] end
      local aq = {[0] = loadA(ab, 0)}
      local pl
      for k = 0, NI - 1 do
        local g, dz = k // KD, k % KD
        if dz == 0 and g + 1 < NG then aq[(g + 1) % 2] = loadA(ab, g + 1) end
        local kn = k + PF
        if kn < NI then
          bq[kn] = loadB(sb, kn, edge and valid[kn % KD] or true)
        else
          bq[kn] = loadB(sbn, kn - NI, true)
        end
        if k == 0 then pl = loadPlane(zinN, cN) end
        sched.fence()
        if edge then
          local cur = {}
          for i = 0, NFR - 1 do for j = 0, NBW - 1 do cur[#cur + 1] = acc[aidx(dz, i, j)] end end
          local res = {jitkc.if_(valid[dz], function()
            local sub = {}
            local n = 0
            for i = 0, NFR - 1 do for j = 0, NBW - 1 do n = n + 1; sub[aidx(dz, i, j)] = cur[n] end end
            mmas(sub, dz, aq[g % 2], bq[k], EDGES)
            local out = {}
            for i = 0, NFR - 1 do for j = 0, NBW - 1 do out[#out + 1] = sub[aidx(dz, i, j)] end end
            return table.unpack(out)
          end, function() return table.unpack(cur) end)}
          local n = 0
          for i = 0, NFR - 1 do for j = 0, NBW - 1 do n = n + 1; acc[aidx(dz, i, j)] = res[n] end end
        else
          mmas(acc, dz, aq[g % 2], bq[k], false)
        end
        sched.fence()
        bq[k] = nil
      end
      local nc = {}
      for k = 0, PF - 1 do nc[k] = bq[NI + k] end
      return acc, pl, nc
    end

    -- Loop state: {p, accumulators, carry (PF x NBW)}.
    local function pack(p, acc, carry)
      local l = {p}
      for k = 1, NACC do l[#l + 1] = acc[k] end
      for k = 0, PF - 1 do for j = 0, NBW - 1 do l[#l + 1] = carry[k][j] end end
      return l
    end
    local function unpack_(l)
      local acc, carry = {}, {}
      for k = 1, NACC do acc[k] = l[1 + k] end
      for k = 0, PF - 1 do
        carry[k] = {}
        for j = 0, NBW - 1 do carry[k][j] = l[1 + NACC + k * NBW + j + 1] end
      end
      return l[1], acc, carry
    end

    -- Pencil prologue: stage (step 0, chunk 0) into buffer 0, its first weight items.
    local carry0 = {}
    do
      local pl = loadPlane(zs - P.pad_d, i32(0))
      for k = 0, PF - 1 do carry0[k] = loadB(kofs, k, true) end
      storePlane(i32(0), pl)
    end
    jitkc.barrier("lds")
    local acc0 = {}
    for k = 1, NACC do acc0[k] = ZERO end

    -- One step t: every stage, then (st) the finished plane's store, then the ring shift.
    local function step(t, vals, edge, st)
      local valid
      local zin = zs - P.pad_d + t
      if edge then
        valid = {}
        local zok = jitkc.and_(zin:ult(P.di), waveLive)
        for dz = 0, KD - 1 do valid[dz] = jitkc.and_(zok, jitkc.and_((t - dz):ge(0), (t - dz):lt(L))) end
      end
      local p0, a0, c0s = unpack_(vals)
      local init = {p0, kofs}
      for k = 1, NACC do init[#init + 1] = a0[k] end
      for k = 0, PF - 1 do for j = 0, NBW - 1 do init[#init + 1] = c0s[k][j] end end
      local out = {jitkc.for_(i32(0), P.c, BC, init, function(c0, ...)
        local v = {...}
        local p, sb = v[1], v[2]
        local acc, carry = {}, {}
        for k = 1, NACC do acc[k] = v[2 + k] end
        for k = 0, PF - 1 do
          carry[k] = {}
          for j = 0, NBW - 1 do carry[k][j] = v[2 + NACC + k * NBW + j + 1] end
        end
        local lastC = (c0 + BC):ge(P.c)
        local cN = jitkc.select(lastC, i32(0), c0 + BC)
        local zinN = jitkc.select(lastC, zin + 1, zin)
        local sbn = jitkc.select(lastC, kofs, sb + JB * KB)
        local acc2, pl, nc = stage(acc, p, sb, sbn, valid, zinN, cN, carry, edge)
        local np = 1 - p
        storePlane(np, pl)
        jitkc.barrier("lds")
        local l = {np, sbn}
        for k = 1, NACC do l[#l + 1] = acc2[k] end
        for k = 0, PF - 1 do for j = 0, NBW - 1 do l[#l + 1] = nc[k][j] end end
        return table.unpack(l)
      end)}
      local p1 = out[1]
      local acc, carry = {}, {}
      for k = 1, NACC do acc[k] = out[2 + k] end
      for k = 0, PF - 1 do
        carry[k] = {}
        for j = 0, NBW - 1 do carry[k][j] = out[2 + NACC + k * NBW + j + 1] end
      end
      if st then storeSlot(acc, zs + t - (KD - 1)) end
      local a2 = {}
      for i = 0, NFR - 1 do
        for j = 0, NBW - 1 do
          for s = KD - 1, 1, -1 do a2[aidx(s, i, j)] = acc[aidx(s - 1, i, j)] end
          a2[aidx(0, i, j)] = ZERO
        end
      end
      return pack(p1, a2, carry)
    end
    local function steps(vals, t0, t1, edge, st)
      return {jitkc.for_(t0, t1, 1, vals, function(t, ...) return table.unpack(step(t, {...}, edge, st)) end)}
    end

    local tS = jitkc.max(L, i32(KD - 1))
    local v = steps(pack(i32(0), acc0, carry0), i32(0), i32(KD - 1), true, false)
    if EDGES then
      -- A wave with part of the tile or none: the same stages and barriers, its live fragments' MMAs only.
      jitkc.if_(live:eq(NFR), function()
        local v2 = steps(v, i32(KD - 1), tS, false, true)
        steps(v2, tS, L + (KD - 1), true, true)
      end, function()
        steps(v, i32(KD - 1), L + (KD - 1), true, true)
      end)
    else
      v = steps(v, i32(KD - 1), tS, false, true)
      steps(v, tS, L + (KD - 1), true, true)
    end
  end

  jitkc.for_(i32(0), npen, 1, function(pi)
    local tile = firstTile + pi
    local ntk_, tx_, ty_ = jitkc.opaque(ntk, "s"), jitkc.opaque(tilesX, "s"), jitkc.opaque(tilesY, "s")
    if EDGES then
      local r1 = jitkc.udiv(tile, ntk_)
      local kt = tile - r1 * ntk_
      local tp_ = jitkc.opaque(tilesPer, "s")
      local img = jitkc.udiv(r1, tp_)
      local loc = r1 - img * tp_
      local whole = tx_ * ty_
      local narrow = loc:ge(whole)
      local nq = jitkc.select(narrow, loc - whole, i32(0))
      local yt = jitkc.select(narrow, i32(0), jitkc.udiv(loc, tx_))
      local xt = jitkc.select(narrow, tx_, loc - yt * tx_)
      jitkc.if_(narrow, function() pencil(tile, true, kt, xt, yt, img, nq) end,
                function() pencil(tile, false, kt, xt, yt, img, nq) end)
    else
      local kt = jitkc.urem(tile, ntk_)
      local r1 = jitkc.udiv(tile, ntk_)
      local xt = jitkc.urem(r1, tx_)
      local r2 = jitkc.udiv(r1, tx_)
      local yt = jitkc.urem(r2, ty_)
      local img = jitkc.udiv(r2, ty_)
      pencil(tile, false, kt, xt, yt, img, i32(0))
    end
    jitkc.barrier("lds")
  end)
end

return M
