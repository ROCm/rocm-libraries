-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.ring: conv_wrw's matrix-core row ring (loop 1), a port of the hip kernel provider's k3WrwRing and its
-- K3Tiles staging (ConvWrwCore.h). Filter width, width stride and dilation (s, sw, dw) and the ring height
-- (taps: the filter height, or ceil(R / sh) rows a height phase) are compile time; everything else is runtime.
--
--   jitkc.import("k3.ring").run(E)   -- E: the descriptor's params by name, plus E.knob
--
-- A block owns bk output channels, bc input channels, one depth tap t and every (r, s) tap of it (grid y:
-- groups x T x height phases). The reduction runs along tracks (image n, output depth oz, height class rho mod
-- dh, width chunk): step m of a track stages the x row ih = rho - ph + m dh (its window of
-- WIN = (bq - 1) sw + (s - 1) dw + 1 positions, split into sw stride phases) and the dy row oh = rho + m dh
-- (bq positions); the dy fragments of the last R rows stay in a register ring, ring row i holding dy row oh - i dh,
-- so one staged window feeds every (r, s) tap: acc[i][s] += dy(ring i) x window(tap s). A height stride sh > 1 at
-- unit height dilation runs one ring per phase p (x rows sh j + p, filter rows r0, r0 + sh, ...). A track has at
-- most ceil(ho / dh) + R - 1 steps (the host's tlen / tlong, ringTrackOf); a split that starts inside a track
-- replays up to R - 1 earlier rows with their multiplies masked. Two LDS buffers, one barrier a step.
-- Tiles: channels-first, 16-byte runs of positions, every one loaded whole from the nearest in-image offset (no
-- branch around a load); an edge step (a run leaves its row) zeros the out-of-row elements, and shifts a run clamped
-- at the image's ends, when it stores; channels-last, 16-byte channel
-- vectors at 4 / eb positions packed into 32-bit words of one channel row. CDNA channels-last rows use an odd
-- count of fragment-read-wide dword groups (k3ClPitch), channels-first an odd count of 16-byte units (k3CfPitch).
-- Fragments of tap s read window phase (s dw) mod sw at offset (s dw) / sw. 16-bit on CDNA: the taps of one phase
-- share one read of the window's dwords (aligned pairs and singles), each tap's fragment its dwords or, at an odd
-- offset, built from them by v_alignbyte; elsewhere each tap reads its own (odd offsets by v_alignbyte too).
-- Output: as k3.generic's (k3.out), filter row r0 + phases i of depth tap t for ring row i.
-- Align 1: channels-first units row-aligned (rows of whole vectors), the window shifted into place by an unaligned
-- LDS write. Align 2: channels-last dy units at any element (output channels not whole vectors).
-- wq 2 / 4: stages of that many steps (output rows within a step), each slot's units on threads rotated by
-- THREADS / wq where a slot's units leave threads idle.
-- Layout 2 (gfx950, 16-bit): tiles kept channels-last, fragments by transposing LDS reads.
-- Loop 0 (output rows, k3WrwRows; any height stride): the same tiles without the ring. A block owns `taps`
-- consecutive flattened (t, r) filter rows (grid y: groups x row groups); a step is a bq-position chunk of one
-- output row (n, oz, oh): it stages the dy chunk once and the x window of each of its filter rows
-- (ih = oh sh - ph + r dh), and multiplies the dy fragments against every window's (s) taps: acc[f][s].
-- Not ported yet: two register sets (gfx942), the 8-wave ping-pong,
-- block-based buffers.
-- Loop 7 (packed rows, K3PackTiles): loop 0 for narrow outputs: a step holds segrows output rows of one (image,
-- depth) plane, row r at positions r segs .. r segs + Q - 1 (segs = Q + (s - 1) dw / sw), the x tile per filter row
-- each step row's input row at window positions r segs sw + pw + iw, so the multiply is loop 0's; element units.

local M = {}

local I32, I64 = "i32", "i64"

local function band(a, b)
  if a == false or b == false then return false end
  if a == true then return b end
  if b == true then return a end
  return jitkc.and_(a, b)
end
local function when(c, fn)
  if c == true then fn() elseif c ~= false then jitkc.if_(c, fn) end
end

-- ConvWrwGeom.h k3ClPitch / k3CfPitch.
local function cl_pitch(n, eb, fb)
  local g = fb >= 16 and 4 or (fb >= 8 and 2 or 1)
  local d = (((n * eb + 3) // 4) + g - 1) // g * g
  if (d // g) % 2 == 0 then d = d + g end
  return d * 4 // eb
end
local function cf_pitch(ph, skew, sw, cf)
  local units = (ph + 2 + skew - 1) // skew + 1
  if sw == 1 and cf then units = units | 1 end
  return units * skew
end
-- ConvWrwGeom.h k3TrPitch: n + 8, stepped by 8 off the pitches whose rows meet on LDS banks.
local function tr_pitch(n)
  local p = n + 8
  while p % 128 == 0 or p % 128 == 8 or p % 128 == 32 or p % 128 == 96 do p = p + 8 end
  return p
end
M.cl_pitch, M.cf_pitch, M.tr_pitch = cl_pitch, cf_pitch, tr_pitch

function M.run(E)
  local kn = E.knob
  local buffer = jitkc.import("std.buffer")
  local ldsTr = jitkc.import("std.lds")

  local DT = kn.dtype
  local EB = DT == "f32" and 4 or 2
  local VEC, SKEW = 16 // EB, 16 // EB
  local CF, TR = kn.layout == 0, kn.layout == 2
  local KV = kn.layout == 1 and 4 // EB or 1
  local R, S, SW, DW = kn.taps, kn.s, kn.sw, kn.dw
  -- Loop 0: R filter rows, one x window each (NW); loop 1: R ring rows, one window.
  -- Loop 6 (small-C rows): loop 0 with the GEMM's N axis the (input channel, filter-width tap) pairs.
  local SMALLC = kn.loop == 6
  -- Loop 7 (packed rows): loop 0 with several short output rows a step (the plan's segs / segrows).
  local PACK = kn.loop == 7
  local ROWS = kn.loop == 0 or SMALLC or PACK
  local NW = ROWS and R or 1
  -- The x tile in the channels-first geometry (small-C keeps it for channels-last x too, element units).
  local CFB = CF or SMALLC
  local SCL = SMALLC and not CF
  local TILE = kn.tile
  local BK, BC = TILE // 1000000000, TILE // 1000000 % 1000
  local WK, WC, BQ = TILE // 100000 % 10, TILE // 10000 % 10, TILE % 10000
  local THREADS = jitkc.block_size(0)
  local ALIGN1, ALIGN2 = kn.align == 1, kn.align == 2
  jitkc.require((kn.align == 0 or (ALIGN2 and not CF) or (ALIGN1 and CF and SW == 1)) and (kn.wq == 0 or kn.wq == 2 or kn.wq == 4)
                and kn.pb == 0 and (not TR or (EB == 2 and kn.align == 0))
                and (not ROWS or (kn.align == 0 and kn.wq == 0)),
                "conv_wrw ring: block-based buffers are not ported; transposing reads take 16-bit data")
  local RAW = EB == 4 and "f32" or "i16"
  local RAWV = EB == 4 and "vec<f32,4>" or "vec<i16,8>"
  local VT = "vec<" .. DT .. "," .. VEC .. ">"
  local function i32(v) return jitkc.const(I32, v) end
  local function wide(v) return v:cast(I64) end
  local function asvt(v) if v:type() == VT then return v end return v:bitcast(VT) end

  -- The atom.
  local mma = jitkc.import("std.mma")
  local shape = nil
  if kn.atom == "mfma32k16" then
    shape = "32x32x16"
  elseif kn.atom == "mfma32" then
    shape = DT == "f32" and "32x32x2" or "32x32x8"
  elseif kn.atom == "mfma32k4" then
    shape = "32x32x4"  -- bf16 on gfx908 (no K-packed form)
  elseif kn.atom == "mfma16" then
    shape = DT == "f32" and "16x16x4" or "16x16x16"
  elseif kn.atom == "mfma16k32" then
    shape = "16x16x32"  -- gfx950, 16-bit
  elseif kn.atom == "mfma16k8" then
    shape = "16x16x8"   -- bf16 on gfx908
  end
  local A = mma.atom{ab = DT, acc = "f32", shape = shape}
  local WAVE, DIM, KA, KPL = A.wave, A.m, A.k, A.k_per_lane
  jitkc.require(WAVE == target.wave_size and THREADS == WK * WC * WAVE and BQ % KA == 0,
                "conv_wrw ring: the tile does not fit the " .. A.kind .. " atom")
  local WTK, WTC = BK // WK, BC // WC
  local FK, FC = WTK // DIM, WTC // DIM
  local KK = BQ // KA

  -- K3Tiles geometry (FR 1: the ring stages one x row a step).
  local FB = target.has_mfma and KPL * EB or 0
  local WIN = (BQ - 1) * SW + (S - 1) * DW + 1
  -- Align 1: units start at multiples of VEC within the row (the window shifted by up to VEC - 1 positions).
  local NBV = (WIN + (ALIGN1 and VEC - 1 or 0) + VEC - 1) // VEC
  local KVB = CFB and 1 or KV
  local PH_RAW = CFB and NBV * VEC // SW or (WIN + SW - 1) // SW
  local PH = (PH_RAW + KVB - 1) // KVB * KVB
  local CLP = FB > 0 and not CF and not SMALLC
  -- Layout 2 (gfx950): tiles kept channels-last, rows are positions of bk (dy) or bc (x) channels at k3TrPitch, the
  -- x tile PH rows a phase; fragments by ds_read_b64_tr_b16 (two a lane: 8 positions of its channel).
  local LDA = TR and tr_pitch(BK) or (CLP and cl_pitch(BQ, EB, FB) or BQ + SKEW)
  local LDB = TR and tr_pitch(BC) or (CLP and cl_pitch(PH + 2, EB, FB) or cf_pitch(PH, SKEW, SW, CFB))
  -- Align 1: a guard of VEC elements ahead of the x tile takes the first row's shifted spill.
  local A_ELEMS = TR and BQ * LDA or BK * LDA + (ALIGN1 and VEC or 0)
  local B_ELEMS = TR and SW * PH * LDB or SW * BC * LDB
  -- wq 2 / 4: a stage of PST consecutive steps, each in its own registers and LDS slot, multiplied in order behind
  -- one barrier (output rows within a step's positions).
  local PST = math.max(kn.wq, 1)
  local SLOT = A_ELEMS + NW * B_ELEMS
  local BUF = PST * SLOT
  local NJ = PH // KVB
  local SPAN = CF and NBV * VEC or SW * PH
  local A_UNITS = PACK and BK * BQ or (CF and BK * (BQ // VEC) or (BQ // KV) * (BK // VEC))
  -- One window: packed elements (position fastest); channels-first runs; small-C channels-last elements (channel
  -- fastest); channels-last vectors.
  local B_UNITS1 = PACK and BC * SPAN or (CF and BC * NBV or (SCL and SW * PH * BC or SW * NJ * (BC // VEC)))
  local B_UNITS = NW * B_UNITS1
  local AP, BP = (A_UNITS + THREADS - 1) // THREADS, (B_UNITS + THREADS - 1) // THREADS
  jitkc.require(CF and (BQ % VEC == 0 and VEC % SW == 0)
                or (BK % VEC == 0 and (SCL or BC % VEC == 0) and BQ % KV == 0),
                "conv_wrw ring: whole units")
  jitkc.require(not SMALLC or (WC == 1 and not TR and kn.align == 0), "conv_wrw small-C rows: one wave column")
  jitkc.require(not PACK or (CF and THREADS % BQ == 0 and BK % (THREADS // BQ) == 0 and kn.align == 0),
                "conv_wrw packed rows: channels-first, a dy position a thread")
  local lds = jitkc.lds(DT, 2 * BUF, {name = "k3r"})
  local ldsR = EB == 4 and lds or lds:bitcast("ptr<i16,lds>")
  local ldsW = lds:bitcast("ptr<i32,lds>")

  -- Problem values.
  local N, C, K, G = E.N, E.C, E.K, E.G
  local D, H, W, Z, P, Q = E.D, E.H, E.W, E.Z, E.P, E.Q
  local T, Rf = E.T, E.R
  local cg, kg = C / G, K / G
  local taps = T * Rf * E.S
  local tid = jitkc.thread_id(0)

  -- The block: (k tile, c tile), (group, depth tap, height phase), split. XCD-contiguous order on gfx942 /
  -- gfx950 (the original's ring walks it on every arch; one XCD elsewhere).
  local bx, by, bz = jitkc.block_id(0), jitkc.block_id(1), jitkc.block_id(2)
  if target.name == "gfx942" or target.name == "gfx950" then
    local X = 8
    local gx, gy, gz = jitkc.num_groups(0), jitkc.num_groups(1), jitkc.num_groups(2)
    local total = gx * gy * gz
    local id = bx + gx * (by + gy * bz)
    local per, rem = total / X, total % X
    local xcd, loc = id % X, id / X
    local logical = jitkc.select(xcd:lt(rem), xcd * (per + 1) + loc, rem * (per + 1) + (xcd - rem) * per + loc)
    by = logical % gy
    bx = (logical / gy) % gx
    bz = logical / (gy * gx)
  end
  local kTiles = (kg + BK - 1) / BK
  local ct = bx / kTiles
  local k0 = (bx - ct * kTiles) * BK
  local c0 = ct * BC
  local sh = E.stride_h
  local chunks = (Q + BQ - 1) / BQ
  local dZ, dChunks = E.divisor("z", Z), not PACK and E.divisor("chunks", chunks) or nil
  local g, t, p, phased, phases, r0, q0r, phaseRows, dh, L, TL, longSpan, plane, steps
  local dPlane, dL, dL1, dDh, dP, frows, fr0
  local FULL = (1 << R) - 1
  if ROWS then
    -- Loop 0: (group, row group); steps (n, oz, oh, chunk).
    frows = T * Rf
    local frGroups = (frows + R - 1) / R
    g = by / frGroups
    fr0 = (by - g * frGroups) * R
    steps = N * Z * P * chunks
    dP = E.divisor("p", P)
    if PACK then
      -- Loop 7: steps (n, oz, row group of segrows rows).
      chunks = (P + E.segrows - 1) / E.segrows
      dChunks = E.divisor("chunks", chunks)
      steps = N * Z * chunks
    end
  else
    phased = sh:gt(1)
    phases = jitkc.select(phased, sh, i32(1))
    local gt = by / phases
    p = by - gt * phases
    g = gt / T
    t = gt - g * T
    r0 = jitkc.select(phased, (p + E.pad_h) % sh, i32(0))
    q0r = jitkc.select(phased, (p + E.pad_h - r0) / sh, i32(0))
    -- Ring rows whose filter row exists (all at height stride 1).
    phaseRows = i32(0)
    for i = 0, R - 1 do
      phaseRows = phaseRows | jitkc.select((r0 + phases * i):lt(Rf), i32(1 << i), i32(0))
    end
    -- Steps: per (image, depth) plane, tlong classes of tlen steps and dh - tlong of tlen - 1, chunks tracks each.
    dh = jitkc.select(phased, i32(1), E.dil_h)
    L, TL = E.tlen, E.tlong
    longSpan = TL * chunks * L
    plane = longSpan + (dh - TL) * chunks * (L - 1)
    steps = N * Z * plane
    dPlane = E.divisor("plane", plane)
    dL, dL1 = E.divisor("l", L), E.divisor("l1", jitkc.max(L - 1, i32(1)))
    dDh = E.divisor("dh", dh)
  end
  local begin = bz * E.sps
  local fin = jitkc.min(begin + E.sps, steps)
  -- The step cursor (the original's K3Track): a step's coordinates, decoded once a block from the step index
  -- (`decode`, magic divisions) and then advanced step by step (`advance`, compares and selects: no division).
  -- Fields fastest first; LIMIT gives each field's extent (the ring's m: its track's length, by height class).
  local FIELDS, LIMIT
  if PACK then
    FIELDS = {"chunk", "od", "n"}                   -- loop 7: (n, oz, row group)
    LIMIT = {chunk = function() return chunks end, od = function() return Z end}
  elseif ROWS then
    FIELDS = {"chunk", "oh", "od", "n"}             -- loops 0 / 6: (n, oz, oh, chunk)
    LIMIT = {chunk = function() return chunks end, oh = function() return P end, od = function() return Z end}
  else
    FIELDS = {"m", "chunk", "rho", "od", "n"}       -- loop 1: tracks (n, oz, rho, chunk), steps m
    LIMIT = {m = function(c) return jitkc.select(c.rho:lt(TL), L, L - 1) end,
             chunk = function() return chunks end, rho = function() return dh end, od = function() return Z end}
  end
  local function decode(s)
    if PACK then
      local r2, chunk = dChunks:divrem(s)
      local n, od = dZ:divrem(r2)
      return {chunk = chunk, od = od, n = n}
    elseif ROWS then
      local rowIndex, chunk = dChunks:divrem(s)
      local r2, oh = dP:divrem(rowIndex)
      local n, od = dZ:divrem(r2)
      return {chunk = chunk, oh = oh, od = od, n = n}
    end
    local pz, rr = dPlane:divrem(s)
    local n, od = dZ:divrem(pz)
    local longT = rr:lt(longSpan)
    local tl, ml = dL:divrem(rr)
    local ts, ms = dL1:divrem(jitkc.max(rr - longSpan, i32(0)))
    local track = jitkc.select(longT, tl, ts)
    local m = jitkc.select(longT, ml, ms)
    local rhoT, chunk = dChunks:divrem(track)
    local rho = jitkc.select(longT, rhoT, TL + rhoT)
    return {m = m, chunk = chunk, rho = rho, od = od, n = n}
  end
  -- The next step's coordinates: the fastest field steps, each wrap carries into the next (K3Track::advance).
  local advance = jitkc.import("k3.cursor").advancer(FIELDS, LIMIT)
  -- What a step loads and multiplies.
  local xs2, xs3, xs4 = E.x_sd:trunc(I32), E.x_sh:trunc(I32), E.x_sw:trunc(I32)
  local ys2, ys3, ys4 = E.y_sz:trunc(I32), E.y_sp:trunc(I32), E.y_sq:trunc(I32)
  local xs1, ys1 = E.x_sc:trunc(I32), E.y_sk:trunc(I32)
  local yElems = (K * Z * P * Q)
  local yBytes = (wide(yElems) * EB):trunc(I32)
  local xElems = (C * D * H * W)
  local EG = {}  -- channels-first edge-step helpers (below)
  local function rows_step_of(c)
    local chunk, oh, od, n = c.chunk, c.oh, c.od, c.n
    local st = {}
    local nOk = n:lt(N)
    st.nOk = nOk
    st.yOk = nOk
    st.yRow = od * ys2 + oh * ys3
    st.xOk, st.xRow = {}, {}
    for f = 0, NW - 1 do
      local fr = fr0 + f
      local ft = fr / Rf
      local id = od * E.stride_d + ft * E.dil_d - E.pad_d
      local ih = oh * sh + (fr - ft * Rf) * E.dil_h - E.pad_h
      st.xOk[f] = jitkc.and_(jitkc.and_(jitkc.and_(nOk, fr:lt(frows)), id:ult(D)), ih:ult(H))
      st.xRow[f] = id * xs2 + ih * xs3
    end
    st.q0 = chunk * BQ
    st.iw0 = st.q0 * E.stride_w - E.pad_w
    st.iwA, st.shiftX = st.iw0, i32(0)
    st.edge = jitkc.or_(jitkc.or_((st.q0 + BQ):gt(Q), st.iw0:lt(0)), (st.iw0 + SPAN):gt(W))
    local nn = jitkc.select(nOk, n, i32(0))
    st.yr = buffer.resource(E.y:at(wide(nn) * E.y_sn), (wide(yElems) * EB):trunc(I32))
    st.xr = buffer.resource(E.x:at(wide(nn) * E.x_sn), (wide(xElems) * EB):trunc(I32))
    return st
  end
  local function pack_step_of(c)
    local chunk, od, n = c.chunk, c.od, c.n
    local st = {}
    local nOk = n:lt(N)
    st.nOk = nOk
    st.oh0 = chunk * E.segrows
    st.yRow = od * ys2
    st.fOk, st.xBase, st.ihOf = {}, {}, {}
    for f = 0, NW - 1 do
      local fr = fr0 + f
      local ft = fr / Rf
      local id = od * E.stride_d + ft * E.dil_d - E.pad_d
      st.fOk[f] = jitkc.and_(jitkc.and_(nOk, fr:lt(frows)), id:ult(D))
      st.xBase[f] = id * xs2
      st.ihOf[f] = (fr - ft * Rf) * E.dil_h - E.pad_h
    end
    local nn = jitkc.select(nOk, n, i32(0))
    st.yr = buffer.resource(E.y:at(wide(nn) * E.y_sn), (wide(yElems) * EB):trunc(I32))
    st.xr = buffer.resource(E.x:at(wide(nn) * E.x_sn), (wide(xElems) * EB):trunc(I32))
    return st
  end
  -- Step coordinates -> what the step loads and multiplies.
  local function step_of(c)
    if PACK then return pack_step_of(c) end
    if ROWS then return rows_step_of(c) end
    local n, od, rho, chunk, m = c.n, c.od, c.rho, c.chunk, c.m
    local st = {m = m}
    local nOk = n:lt(N)
    st.nOk = nOk
    st.oh = jitkc.select(phased, m, rho + m * dh)
    st.ih = jitkc.select(phased, sh * (m - q0r) + p, rho - E.pad_h + m * dh)
    local id = od * E.stride_d + t * E.dil_d - E.pad_d
    st.xOk = {[0] = jitkc.and_(jitkc.and_(nOk, id:ult(D)), st.ih:ult(H))}
    st.yOk = jitkc.and_(nOk, st.oh:lt(P))
    local u = jitkc.select(phased, P, jitkc.select(rho:lt(P), dDh:div(P - rho + dh - 1), i32(0)))
    local rows = i32(0)
    for i = 0, R - 1 do
      rows = rows | jitkc.select(jitkc.and_((m - i):ge(0), (m - i):lt(u)), i32(1 << i), i32(0))
    end
    st.rows = rows & phaseRows
    st.yRow = od * ys2 + st.oh * ys3
    st.xRow = {[0] = id * xs2 + st.ih * xs3}
    st.q0 = chunk * BQ
    st.iw0 = st.q0 * E.stride_w - E.pad_w
    -- An edge step's channels-first runs leave the dy row or the x row: they load element by element.
    -- Align 1: the units at or below iw0 on multiples of VEC; the store shifts the window into place.
    st.iwA = jitkc.select(st.iw0:ge(0), st.iw0 / VEC * VEC, i32(0) - ((i32(0) - st.iw0 + VEC - 1) / VEC) * VEC)
    st.shiftX = st.iwA - st.iw0
    st.edge = jitkc.or_(jitkc.or_((st.q0 + BQ):gt(Q), st.iw0:lt(0)), (st.iw0 + SPAN):gt(W))
    local nn = jitkc.select(nOk, n, i32(0))
    st.yr = buffer.resource(E.y:at(wide(nn) * E.y_sn), (wide(yElems) * EB):trunc(I32))
    st.xr = buffer.resource(E.x:at(wide(nn) * E.x_sn), (wide(xElems) * EB):trunc(I32))
    return st
  end

  -- Per-pass unit geometry (K3Tiles::init).
  -- Loop 7: a thread keeps one dy position jA of the step (row rA of the step's rows, column colA; past the rows,
  -- column Q: zero), its passes stepping the output channel; an x unit is one element (filter row, channel, window
  -- position, the position fastest), its step row and input column fixed per pass.
  local WV, dWV, dWVS, jA, rA, colA
  if PACK then
    WV = E.segs
    dWV, dWVS = E.divisor("wv", WV), E.divisor("wvs", WV * SW)
    jA = tid % BQ
    rA = dWV:div(jA)
    colA = jitkc.select(rA:lt(E.segrows), jA - rA * WV, Q)
  end
  -- Unit geometry of thread t (a stage slot's units on rotated threads, below).
  local function units(t)
    local aU, bU = {}, {}
    for pp = 0, AP - 1 do
      local u = t + pp * THREADS
      local e = {}
      local k
      if PACK then
        local kr = t / BQ + pp * (THREADS // BQ)
        k = k0 + kr
        e.off = (g * kg + k) * ys1 + colA
        e.lds = kr * LDA + jA
      elseif CF then
        local row, qv = u / (BQ // VEC), u % (BQ // VEC)
        k = k0 + row
        e.pos = qv * VEC
        e.off = (g * kg + k) * ys1 + e.pos
        e.lds = row * LDA + qv * VEC
      elseif TR then
        -- Channels fastest across lanes: a wave reads whole channel runs.
        local kv, qp = u % (BK // VEC), u / (BK // VEC)
        k = k0 + kv * VEC
        e.pos = qp
        e.off = e.pos * ys4 + g * kg + k
        e.lds = qp * LDA + kv * VEC
      else
        local qp, kv = u % (BQ // KV), u / (BQ // KV)
        k = k0 + kv * VEC
        e.pos = qp * KV
        e.off = e.pos * ys4 + g * kg + k
        e.lds = (kv * VEC) * LDA + qp * KV
      end
      e.ok = k:lt(kg)
      if A_UNITS % THREADS ~= 0 then e.ok = jitkc.and_(e.ok, u:lt(A_UNITS)) end
      e.live = A_UNITS % THREADS == 0 or u:lt(A_UNITS)
      aU[pp] = e
    end
    for pp = 0, BP - 1 do
      local uAll = t + pp * THREADS
      local e = {}
      local c
      -- Window e.f (loop 0's filter rows), unit u of it.
      local u = uAll
      e.f = 0
      if NW > 1 then
        e.f = uAll / B_UNITS1
        u = uAll - e.f * B_UNITS1
      end
      if PACK then
        local pos, cl = u % SPAN, u / SPAN
        c = c0 + cl
        local r = dWVS:div(pos)
        local iw = pos - r * (WV * SW) - E.pad_w
        e.r, e.iw = r, iw
        e.pk = jitkc.and_(r:lt(E.segrows), iw:ult(W))
        e.off = (g * cg + c) * xs1 + iw
        e.lds = ((pos % SW) * BC + cl) * LDB + pos / SW
      elseif CF then
        -- A channel run: 16-byte unit v of channel c0 + cl's window, into its stride phase rows (put_phases).
        local v, cl = u % NBV, u / NBV
        c = c0 + cl
        e.pos = v * VEC
        e.off = (g * cg + c) * xs1 + e.pos
        e.lds = cl * LDB + v * (VEC // SW)
      elseif SCL then
        -- Small-C channels-last x, one element: window position e.pos of channel c0 + cl, into its stride phase
        -- row.
        local cl, pos = u % BC, u / BC
        c = c0 + cl
        e.pos = pos
        e.off = g * cg + c
        e.lds = ((pos % SW) * BC + cl) * LDB + pos / SW
      elseif TR then
        local cv, rest = u % (BC // VEC), u / (BC // VEC)
        local jp, phase = rest % NJ, rest / NJ
        c = c0 + cv * VEC
        e.pos = phase + SW * jp
        e.off = e.pos * xs4 + g * cg + c
        e.lds = (phase * PH + jp) * LDB + cv * VEC
      else
        local jp, rest = u % NJ, u / NJ
        local cv, phase = rest % (BC // VEC), rest / (BC // VEC)
        c = c0 + cv * VEC
        e.pos = phase + SW * jp * KV
        e.off = e.pos * xs4 + g * cg + c
        e.lds = (phase * BC + cv * VEC) * LDB + jp * KV
      end
      if NW > 1 then e.lds = e.lds + e.f * B_ELEMS end
      e.ok = c:lt(cg)
      if B_UNITS % THREADS ~= 0 then e.ok = jitkc.and_(e.ok, uAll:lt(B_UNITS)) end
      e.live = B_UNITS % THREADS == 0 or uAll:lt(B_UNITS)
      bU[pp] = e
    end
    return aU, bU
  end
  local aU, bU = units(tid)
  -- wq 2 / 4: slot i's units on threads rotated by THREADS / PST (tidOf), so a stage's loads and stores spread
  -- over the waves where a slot's units leave threads idle; where they take every thread, rotation only permutes.
  -- A rotated slot's geometry is formed from an opaque thread id at each use (its load, its store): held across
  -- the step loop, its lane masks took SGPRs the loop then spilled. gfx942 / gfx950 only (the original's measured
  -- ring targets): on gfx90a's 100 SGPRs it costs up to 50 more SGPR lane spills.
  local ROT = PST > 1 and (A_UNITS % THREADS ~= 0 or B_UNITS % THREADS ~= 0)
              and (target.name == "gfx942" or target.name == "gfx950")
  local function slot_units(i)
    if not ROT or i == 0 then return {aU, bU} end
    local ra_, rb_ = units(jitkc.opaque((tid + i * (THREADS // PST)) % THREADS))
    return {ra_, rb_}
  end

  -- Global loads of one step (live false: zeros). A channels-first run is one 16-byte load from the nearest
  -- in-image offset (EG.clamp), on every step: straight-line loads stay in flight across the multiply. An edge step
  -- fixes the run at the LDS store (EG.fix).
  -- Align 2 (channels-last dy units at any element, output channels not whole vectors; k3LoadUa): a 16-byte
  -- unit as dwords loaded one by one (each bounds-checked alone, so a unit reaching past the image keeps its
  -- in-range channels); 16-bit units at an odd element are shifted into place by v_alignbyte, and the image's
  -- last odd element (a dword the buffer ends inside) comes from a 2-byte load.
  local function ua_load(r, boff, ok)
    local ND = EB == 2 and 5 or 4
    local base = boff & -4
    local d = {}
    for i = 0, ND - 1 do d[i] = r:load(buffer.masked(base + 4 * i, ok), "i32") end
    local w = {}
    if EB == 2 then
      local half = (yBytes & 2):ne(0)
      local tail = r:load(buffer.masked(yBytes - 2, band(ok, half)), "i16"):ucast("i32")
      for i = 0, ND - 1 do
        d[i] = jitkc.select(jitkc.and_(half, (base + 4 * i):eq(yBytes & -4)), tail, d[i])
      end
      local shift = boff & 2
      for i = 0, 3 do w[i + 1] = jitkc.intrinsic("llvm.amdgcn.alignbyte", "i32", d[i + 1], d[i], shift) end
    else
      for i = 0, 3 do w[i + 1] = d[i] end
    end
    return jitkc.vec(table.unpack(w)):bitcast(RAWV)
  end
  -- Channels-first edge steps (k3 fixOf / storeFixed): a run starting at element `off` of an image of `elems` is
  -- loaded from the nearest in-image start EG.clamp(off) (the same offset on every other step), so loaded element j
  -- is the run's element j - shift, shift = off - clamp (nonzero only at the image's first and last runs). At the
  -- store the run is shifted back into place and its elements outside the row [0, limit) zeroed by select, from the
  -- staged step's scalars and the lane's run position: nothing extra stays live across the multiply.
  function EG.clamp(off, elems)
    return jitkc.max(jitkc.min(off, elems - VEC), i32(0))
  end
  EG.Z = jitkc.const(I32, 0)
  function EG.fix(v, off, pos, limit, elems)
    local d = v:bitcast("vec<i32,4>")
    local w = {}
    for i = 0, 3 do w[i] = d:extract(i) end
    local shift = off - EG.clamp(off, elems)
    -- Stored dword i: bytes 4 i + b .. 4 i + b + 3 of the loaded run (zeros outside it), b = shift EB.
    -- A run with an element in its row has |shift| < VEC, so b is within +-(16 - EB) and q = floor(b / 4) within
    -- Q_LO .. Q_HI: -4 .. 3 for 16-bit (shift -7: b = -14, q = -4, the run's last element the image's first),
    -- -3 .. 3 for f32. Runs further out have no element in the row; the keep-mask zeros them.
    local Q_LO, Q_HI = -(((VEC - 1) * EB + 3) // 4), ((VEC - 1) * EB) // 4
    local shifted = jitkc.if_(shift:ne(0), function()
      local b = shift * EB
      local q = (b + 16) / 4 - 4
      local r = b - q * 4
      local function word(k)
        -- loaded dword k + q
        local x = EG.Z
        for qq = Q_LO, Q_HI do
          if k + qq >= 0 and k + qq <= 3 then x = jitkc.select(q:eq(qq), w[k + qq], x) end
        end
        return x
      end
      local o = {}
      for i = 0, 3 do
        o[i + 1] = jitkc.intrinsic("llvm.amdgcn.alignbyte", "i32", word(i + 1), word(i), r)
      end
      return jitkc.vec(table.unpack(o))
    end, function() return d end)
    -- Keep-mask of the elements in the row (k3MaskRun): bits first .. stop - 1, each spread over its element's
    -- bits by a one-bit signed field extract (no compares, so no lane-mask hazards).
    local first = jitkc.min(jitkc.max(i32(0) - pos, i32(0)), i32(VEC))
    local stop = jitkc.min(jitkc.max(limit - pos, i32(0)), i32(VEC))
    local bits = ((i32(1) << stop) - 1) & (((i32(1) << first) - 1) ~ -1)
    local function on(b) return jitkc.intrinsic("llvm.amdgcn.sbfe.i32", "i32", bits, i32(b), i32(1)) end
    local m = {}
    for i = 0, 3 do
      local x = shifted:extract(i)
      if EB == 4 then
        m[i + 1] = x & on(i)
      else
        m[i + 1] = x & ((on(2 * i) & 0xFFFF) | (on(2 * i + 1) << 16))
      end
    end
    return jitkc.vec(table.unpack(m)):bitcast(RAWV)
  end
  -- Window f's x-row validity and offset (f a device value when a pass spans windows).
  local function row_of(st, f)
    if type(f) == "number" then return st.xOk[f], st.xRow[f] end
    local ok, row = st.xOk[0], st.xRow[0]
    for ff = 1, NW - 1 do
      local hit = f:eq(ff)
      ok = jitkc.select(hit, st.xOk[ff], ok)
      row = jitkc.select(hit, st.xRow[ff], row)
    end
    return ok, row
  end
  local function pack_load(st, live)
    local ra, rb = {}, {}
    local ohA = st.oh0 + rA
    local rowA = band(live, jitkc.and_(jitkc.and_(st.nOk, colA:lt(Q)), ohA:lt(P)))
    for pp = 0, AP - 1 do
      local e = aU[pp]
      ra[pp] = st.yr:load(buffer.masked((e.off + st.yRow + ohA * ys3) * EB, band(rowA, e.ok)), RAW)
    end
    for pp = 0, BP - 1 do
      local e = bU[pp]
      local fOk, xBase, ihOf = st.fOk[0], st.xBase[0], st.ihOf[0]
      if type(e.f) ~= "number" then
        for ff = 1, NW - 1 do
          local hit = e.f:eq(ff)
          fOk = jitkc.select(hit, st.fOk[ff], fOk)
          xBase = jitkc.select(hit, st.xBase[ff], xBase)
          ihOf = jitkc.select(hit, st.ihOf[ff], ihOf)
        end
      end
      local oh = st.oh0 + e.r
      local ih = oh * sh + ihOf
      local ok = band(live, jitkc.and_(jitkc.and_(jitkc.and_(fOk, e.pk), oh:lt(P)), ih:ult(H)))
      rb[pp] = st.xr:load(buffer.masked((e.off + xBase + ih * xs3) * EB, band(ok, e.ok)), RAW)
    end
    return ra, rb
  end
  local function load(st, live, xlive, U)
    if PACK then return pack_load(st, live) end
    local aU, bU = U[1], U[2]
    local ra, rb = {}, {}
    local yOk = band(live, st.yOk)
    for pp = 0, AP - 1 do
      local e = aU[pp]
      local ok = band(yOk, e.ok)
      if CF and ALIGN1 then
        -- Rows of whole vectors (W and Q multiples of VEC): each unit is wholly in or out of the row.
        local off = e.off + st.yRow + st.q0
        ra[pp] = st.yr:load(buffer.masked(off * EB, band(ok, (st.q0 + e.pos):lt(Q))), RAWV)
      elseif CF then
        local off = e.off + st.yRow + st.q0
        ra[pp] = st.yr:load(buffer.masked(EG.clamp(off, yElems) * EB, ok), RAWV)
      else
        for j = 0, KV - 1 do
          local okq = band(ok, (st.q0 + e.pos + j):lt(Q))
          local off = e.off + st.yRow + (st.q0 + j) * ys4
          if ALIGN2 then
            ra[pp * KV + j] = ua_load(st.yr, off * EB, okq)
          else
            ra[pp * KV + j] = st.yr:load(buffer.masked(off * EB, okq), RAWV)
          end
        end
      end
    end
    for pp = 0, BP - 1 do
      local e = bU[pp]
      local rowOk, xRow = row_of(st, e.f)
      local ok = band(band(band(live, xlive), rowOk), e.ok)
      if CF and ALIGN1 then
        local off = e.off + xRow + st.iwA
        rb[pp] = st.xr:load(buffer.masked(off * EB, band(ok, (st.iwA + e.pos):ult(W))), RAWV)
      elseif CF then
        local off = e.off + xRow + st.iw0
        rb[pp] = st.xr:load(buffer.masked(EG.clamp(off, xElems) * EB, ok), RAWV)
      elseif SCL then
        local iw = st.iw0 + e.pos
        rb[pp] = st.xr:load(buffer.masked((e.off + xRow + iw * xs4) * EB, band(ok, iw:ult(W))), RAW)
      else
        for j = 0, KV - 1 do
          local iw = st.iw0 + e.pos + SW * j
          local okw = band(ok, iw:ult(W))
          local off = e.off + xRow + (st.iw0 + SW * j) * xs4
          rb[pp * KV + j] = st.xr:load(buffer.masked(off * EB, okw), RAWV)
        end
      end
    end
    return ra, rb
  end

  -- Channels-last: 32-bit LDS words of channel e at KV consecutive positions.
  local function words(regs, at)
    if KV == 1 then return regs[at]:bitcast("vec<i32,4>") end
    local a, b = regs[at], regs[at + 1]
    return jitkc.shuffle(a, b, {0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15}):bitcast("vec<i32,8>")
  end
  -- A channels-first window run into its SW stride phases.
  local function put_phases(dst, v)
    if SW == 1 then
      lds:store(dst, asvt(v), 16)
      return
    end
    for ph = 0, SW - 1 do
      for i = 0, VEC // SW - 1 do
        ldsR:store(dst + ph * BC * LDB + i, v:extract(ph + SW * i))
      end
    end
  end

  -- A 16-byte LDS store at an element-aligned address: one unaligned ds write (LLVM would split a store it cannot
  -- prove 16-byte aligned into element stores; the original writes it with inline asm too).
  local DSW = target.gfx_major >= 11 and "ds_store_b128" or "ds_write_b128"
  local function store_unaligned(at, v)
    local addr = lds:at(at):bitcast("i64"):trunc(I32)
    jitkc.asm(DSW .. " $0, $1", "v,v,~{memory}", "void", addr, v:bitcast("vec<i32,4>"), {side_effects = true})
  end

  -- Registers -> LDS buffer at element offset base.
  local function store(base, st, ra, rb, U)
    local aU, bU = U[1], U[2]
    local bbase = base + A_ELEMS
    if PACK then
      for pp = 0, AP - 1 do
        local e = aU[pp]
        when(e.live, function() ldsR:store(base + e.lds, ra[pp]) end)
      end
      for pp = 0, BP - 1 do
        local e = bU[pp]
        when(e.live, function() ldsR:store(bbase + e.lds, rb[pp]) end)
      end
      return
    end
    if CF then
      -- fixed: an edge step's runs (EG.fix), else as loaded. Align 1 runs are whole vectors in or out of the row.
      local function cf_store(fixed)
        for pp = 0, AP - 1 do
          local e = aU[pp]
          when(e.live, function()
            local v = ra[pp]
            if fixed then v = EG.fix(v, e.off + st.yRow + st.q0, st.q0 + e.pos, Q, yElems) end
            lds:store(base + e.lds, asvt(v), 16)
          end)
        end
        for pp = 0, BP - 1 do
          local e = bU[pp]
          if ALIGN1 then
            when(e.live, function() store_unaligned(bbase + e.lds + st.shiftX, rb[pp]) end)
          else
            when(e.live, function()
              local v = rb[pp]
              if fixed then
                local _, xRow = row_of(st, e.f)
                v = EG.fix(v, e.off + xRow + st.iw0, st.iw0 + e.pos, W, xElems)
              end
              put_phases(bbase + e.lds, v)
            end)
          end
        end
      end
      if ALIGN1 then
        cf_store(false)
      else
        jitkc.if_(st.edge, function() cf_store(true) end, function() cf_store(false) end)
      end
      return
    end
    if TR then
      for pp = 0, AP - 1 do
        local e = aU[pp]
        when(e.live, function() lds:store(base + e.lds, asvt(ra[pp]), 16) end)
      end
      for pp = 0, BP - 1 do
        local e = bU[pp]
        when(e.live, function() lds:store(bbase + e.lds, asvt(rb[pp]), 16) end)
      end
      return
    end
    for pp = 0, AP - 1 do
      local e = aU[pp]
      when(e.live, function()
        local wv = words(ra, pp * KV)
        for c = 0, VEC - 1 do ldsW:store((base + e.lds) / KV + c * (LDA // KV), wv:extract(c)) end
      end)
    end
    for pp = 0, BP - 1 do
      local e = bU[pp]
      if SCL then
        when(e.live, function() ldsR:store(bbase + e.lds, rb[pp]) end)
      else
        when(e.live, function()
          local wv = words(rb, pp * KV)
          for c = 0, VEC - 1 do ldsW:store((bbase + e.lds) / KV + c * (LDB // KV), wv:extract(c)) end
        end)
      end
    end
  end

  -- Fragments.
  local lane = tid % WAVE
  local wave = jitkc.uniform(tid / WAVE)
  local wk, wc = wave % WK, wave / WK
  local ln = A:lanes(A.kind == "mfma" and lane or tid)
  local kb = A:k0(ln)
  local ND = KPL * EB // 4
  -- Loop 7: a step's columns between packed rows (q mod segs >= Q) and past its rows are no output position;
  -- their dy is zero, but a tap there reads a real x (the row's tail, or the next row's head), and 0 x inf would
  -- make a NaN the zero-padded reference does not have. Bit kk KPL + i of the lane's words: column kb + kk KA + i
  -- is an output position; B fragments are masked by it (gapmask).
  local GM = {bits = {}}
  if PACK then
    local NB = KK * KPL
    for w = 0, (NB + 31) // 32 - 1 do GM.bits[w] = i32(0) end
    for b = 0, NB - 1 do
      local q = kb + (b // KPL) * KA + b % KPL
      local row = dWV:div(q)
      local valid = jitkc.and_((q - row * WV):lt(Q), row:lt(E.segrows))
      GM.bits[b // 32] = GM.bits[b // 32] | jitkc.select(valid, i32(1 << (b % 32)), i32(0))
    end
  end
  GM.dwt = ND == 1 and "i32" or ("vec<i32," .. ND .. ">")
  -- k-atom kk's fragment mask (ND dwords): all ones over the elements whose column is an output position.
  function GM.mask(kk, words)
    local m = {}
    for d = 0, ND - 1 do
      local e0 = kk * KPL + d * (4 // EB)
      -- Bit b as 0 / -1 (a signed one-bit field).
      local function on(b)
        return jitkc.intrinsic("llvm.amdgcn.sbfe.i32", "i32", words[b // 32], i32(b % 32), i32(1))
      end
      if EB == 4 then
        m[d + 1] = on(e0)
      else
        m[d + 1] = (on(e0) & 0xFFFF) | (on(e0 + 1) << 16)
      end
    end
    return ND == 1 and m[1] or jitkc.vec(table.unpack(m))
  end
  function GM.apply(f, m)
    return (f:bitcast(GM.dwt) & m):bitcast(f:type())
  end
  local function frag_at(at, off)
    -- KPL elements at element at + off (at aligned to the fragment; off a compile-time window shift).
    if off % KPL == 0 or EB == 4 then
      if EB == 4 and KPL > 1 and off % KPL ~= 0 then
        local e = {}
        for i = 0, KPL - 1 do e[i + 1] = lds:load(at + off + i, DT) end
        return A:operand(jitkc.vec(table.unpack(e)))
      end
      return A:operand(lds:load(at + off, A.frag_type, math.min(16, KPL * EB)))
    end
    if off % 2 == 0 then
      return A:operand(ldsW:load((at + off) / 2, ND == 1 and "i32" or ("vec<i32," .. ND .. ">"), 4)
                       :bitcast(A.frag_type))
    end
    local w = {}
    for i = 0, ND do w[i] = ldsW:load((at + off - 1) / 2 + i, "i32") end
    local v = {}
    for i = 0, ND - 1 do v[i + 1] = jitkc.intrinsic("llvm.amdgcn.alignbyte", "i32", w[i + 1], w[i], 2) end
    local packed = ND == 1 and v[1] or jitkc.vec(table.unpack(v))
    return A:operand(packed:bitcast(A.frag_type))
  end
  local aRow = (wk * WTK + ln.idx) * LDA + kb
  local bRow = (wc * WTC + ln.idx) * LDB + kb
  -- Layout 2 (k3TrLane): in a 16-lane group, source lane s reads four channels 4 (s % 4) .. at position s / 4 of the
  -- lane's K run; the read hands output lane j channel j of the group at those four positions.
  local function tr_lane(ld)
    local s16 = lane % 16
    return (kb + s16 / 4) * ld + (lane % DIM - s16) + 4 * (s16 % 4)
  end
  local aTr = TR and wk * WTK + tr_lane(LDA) or nil
  local bTr = TR and wc * WTC + tr_lane(LDB) or nil
  local function frag_tr(at, ld)
    local lo = ldsTr.read_tr16(lds, at)
    local hi = ldsTr.read_tr16(lds, at + 4 * ld)
    return A:operand(jitkc.shuffle(lo, hi, {0, 1, 2, 3, 4, 5, 6, 7}))
  end

  -- Accumulators [ring row][s][x][y] and the dy ring [ring row][kk][x].
  local acc, ring = {}, {}
  local fzero = jitkc.splat(jitkc.const(DT == "f32" and "f32" or "i16", 0), KPL)
  if DT ~= "f32" then fzero = fzero:bitcast(A.frag_type) elseif KPL == 1 then fzero = jitkc.const("f32", 0.0) end
  for i = 0, R - 1 do
    acc[i], ring[i] = {}, {}
    for s = 0, S - 1 do
      acc[i][s] = {}
      for x = 0, FK - 1 do
        acc[i][s][x] = {}
        for y = 0, FC - 1 do acc[i][s][x][y] = jitkc.var(A.acc_type, A:zero_acc()) end
      end
    end
    if i == 0 or not ROWS then
      for kk = 0, KK - 1 do
        ring[i][kk] = {}
        for x = 0, FK - 1 do ring[i][kk][x] = jitkc.var(fzero:type(), fzero) end
      end
    end
  end
  -- The taps of each window stride phase: {phase, {s, offset}...}.
  local FR = {phase_taps = {}}
  -- k3.alt (FR.alt; run() is at Lua's 200-local limit): gfx12 16-bit WMMA alternate the accumulation's sign a step
  -- (every accumulator negated on entry to a step, folded into its first WMMA as the C operand's negate modifier;
  -- the dy fragments carry the step's sign).
  FR.alt = jitkc.import("k3.alt").of(A, EB)
  for ph = 0, SW - 1 do
    local taps = {}
    for s = 0, S - 1 do
      if (s * DW) % SW == ph then taps[#taps + 1] = {s, (s * DW) // SW} end
    end
    if #taps > 0 then FR.phase_taps[#FR.phase_taps + 1] = {ph, taps} end
  end
  -- 16-bit fragments of several taps at element offsets of one window row from `at` (aligned to the fragment): the
  -- dwords they span read once (8-byte aligned pairs, then a single), each tap's fragment its ND dwords or, at an
  -- odd offset, v_alignbyte of neighbours (the original's shifted-tap read: a b64 + b32 serves a 3-tap row).
  -- CDNA only: on RDNA the window's dwords and the taps' fragments held together cost the widest WMMA ring tiles
  -- (already at their VGPR limit) more spills, and wave32 fragments there are wider (ND 4).
  FR.shared = not TR and EB == 2 and target.has_mfma
  function FR.window(at, taps)
    local out = {}
    local lo, hi = math.huge, -1
    for _, st in ipairs(taps) do
      local b = st[2] // 2
      lo = math.min(lo, b)
      hi = math.max(hi, b + ND - (st[2] % 2 == 0 and 1 or 0))
    end
    local base = at / 2
    local d = {}
    local j = lo
    while j <= hi do
      -- `at` is aligned to the fragment (ND dwords): 16-byte quads where ND >= 4, else 8-byte pairs.
      if ND >= 4 and j % 4 == 0 and j + 3 <= hi then
        local v = ldsW:load(base + j, "vec<i32,4>", 16)
        for k = 0, 3 do d[j + k] = v:extract(k) end
        j = j + 4
      elseif j % 2 == 0 and j + 1 <= hi then
        local v = ldsW:load(base + j, "vec<i32,2>", 8)
        d[j], d[j + 1] = v:extract(0), v:extract(1)
        j = j + 2
      else
        d[j] = ldsW:load(base + j, "i32", 4)
        j = j + 1
      end
    end
    for _, st in ipairs(taps) do
      local b, odd = st[2] // 2, st[2] % 2 == 1
      local v = {}
      for i = 0, ND - 1 do
        if odd then
          v[i + 1] = jitkc.intrinsic("llvm.amdgcn.alignbyte", "i32", d[b + i + 1], d[b + i], 2)
        elseif b % ND ~= 0 then
          -- Words across two of the reads: opaque, so they are moved into place rather than read again (LLVM
          -- merges a vector of consecutive loaded words into one more load).
          v[i + 1] = jitkc.opaque(d[b + i])
        else
          v[i + 1] = d[b + i]
        end
      end
      local packed = ND == 1 and v[1] or jitkc.vec(table.unpack(v))
      out[st[1]] = A:operand(packed:bitcast(A.frag_type))
    end
    return out
  end
  -- acc[i] += dy(ring row i, or 0 for loop 0) x window(bbase; loop 0: window i) for i in list. Shared reads (FR):
  -- per k-atom, column fragment and stride phase, one window read serves the phase's taps; else one tap at a time.
  -- Either way each accumulator takes its k-atoms in order.
  local function multiply_rows(bbase, list, neg)
    if neg ~= nil then
      for _, i in ipairs(list) do FR.alt.negate(acc[i]) end
    end
    -- Each k-atom's gap mask is formed where it is used, from an opaque copy of the bits (held across the
    -- loop, every k-atom's mask took registers).
    for kk = 0, KK - 1 do
      local gm = nil
      if PACK then
        local words = {}
        for w, v in pairs(GM.bits) do words[w] = jitkc.opaque(v) end
        gm = GM.mask(kk, words)
      end
      if not FR.shared then
        -- One tap at a time (each fragment read where it is used).
        for s = 0, S - 1 do
          local ph, off = (s * DW) % SW, (s * DW) // SW
          local function bfrag(wb, y)
            if TR then return frag_tr(wb + bTr + (ph * PH + kk * KA + off) * LDB + y * DIM, LDB) end
            return frag_at(wb + bRow + (ph * BC + y * DIM) * LDB + kk * KA, off)
          end
          for y = 0, FC - 1 do
            local bf = (not ROWS) and bfrag(bbase, y) or nil
            for _, i in ipairs(list) do
              local bi = ROWS and bfrag(bbase + i * B_ELEMS, y) or bf
              if gm then bi = GM.apply(bi, gm) end
              local ri = ROWS and 0 or i
              for x = 0, FK - 1 do
                local a = A:operand(ring[ri][kk][x]:get())
                acc[i][s][x][y]:set(A:mma(a, bi, acc[i][s][x][y]:get()))
              end
            end
          end
        end
      end
      for y = 0, FR.shared and FC - 1 or -1 do
        for _, pt in ipairs(FR.phase_taps) do
          local ph, taps = pt[1], pt[2]
          local function frags(wb) return FR.window(wb + bRow + (ph * BC + y * DIM) * LDB + kk * KA, taps) end
          local shared = (not ROWS) and frags(bbase) or nil
          for _, i in ipairs(list) do
            local F = ROWS and frags(bbase + i * B_ELEMS) or shared
            local ri = ROWS and 0 or i
            for _, st in ipairs(taps) do
              local s = st[1]
              local bi = F[s]
              if gm then bi = GM.apply(bi, gm) end
              for x = 0, FK - 1 do
                local a = A:operand(ring[ri][kk][x]:get())
                acc[i][s][x][y]:set(A:mma(a, bi, acc[i][s][x][y]:get()))
              end
            end
          end
        end
      end
    end
  end
  -- Small-C (loop 6): lane column n = y DIM + idx of fragment y is (channel n / S, tap n % S), read from that
  -- channel's window row at the tap's stride phase and offset (a runtime, lane-dependent element offset; 16-bit
  -- odd offsets by v_alignbyte); columns past the tile's channels read zeros. accS[f][x][y]: filter row f.
  local FN = SMALLC and (BC * S + DIM - 1) // DIM or 0
  local accS, nOff, nOk = {}, {}, {}
  if SMALLC then
    for f = 0, R - 1 do
      accS[f] = {}
      for x = 0, FK - 1 do
        accS[f][x] = {}
        for y = 0, FN - 1 do accS[f][x][y] = jitkc.var(A.acc_type, A:zero_acc()) end
      end
    end
    for y = 0, FN - 1 do
      local n = ln.idx + y * DIM
      local cl, sn = n / S, n % S
      nOk[y] = cl:lt(BC)
      local ph, off = (sn * DW) % SW, (sn * DW) / SW
      nOff[y] = jitkc.select(nOk[y], (ph * BC + cl) * LDB + off, i32(0))
    end
  end
  local function frag_rt(at)
    if EB == 4 then
      if KPL == 1 then return A:operand(lds:load(at, DT)) end
      local e = {}
      for i = 0, KPL - 1 do e[i + 1] = lds:load(at + i, DT) end
      return A:operand(jitkc.vec(table.unpack(e)))
    end
    local base = at / 2
    local w = {}
    for i = 0, ND do w[i] = ldsW:load(base + i, "i32") end
    local sh = (at & 1) * 2
    local v = {}
    for i = 0, ND - 1 do v[i + 1] = jitkc.intrinsic("llvm.amdgcn.alignbyte", "i32", w[i + 1], w[i], sh) end
    local packed = ND == 1 and v[1] or jitkc.vec(table.unpack(v))
    return A:operand(packed:bitcast(A.frag_type))
  end
  local function multiply_smallc(bbase, neg)
    if neg ~= nil then FR.alt.negate(accS) end
    for kk = 0, KK - 1 do
      for f = 0, R - 1 do
        for y = 0, FN - 1 do
          local bf = jitkc.select(nOk[y], frag_rt(bbase + f * B_ELEMS + kk * KA + kb + nOff[y]), A:operand(fzero))
          for x = 0, FK - 1 do
            local a = A:operand(ring[0][kk][x]:get())
            accS[f][x][y]:set(A:mma(a, bf, accS[f][x][y]:get()))
          end
        end
      end
    end
  end
  -- neg (k3.alt, FR.alt.on only): this step's products negated; every accumulator is negated on entry to the step,
  -- multiplied or not.
  local function compute(base, st, math_ok, neg)
    -- A new track starts with an empty ring; else the ring moves down one row (loop 0: no ring).
    if not ROWS then
      local start = st.m:eq(0)
      -- k3.alt: each step's sign is the last one's negated, so a held dy row is toggled as it moves down the ring.
      for i = R - 1, 1, -1 do
        for kk = 0, KK - 1 do
          for x = 0, FK - 1 do
            local held = ring[i - 1][kk][x]:get()
            if neg ~= nil then held = FR.alt.flip(held, true) end
            ring[i][kk][x]:set(jitkc.select(start, fzero, held))
          end
        end
      end
    end
    for kk = 0, KK - 1 do
      for x = 0, FK - 1 do
        local f
        if TR then
          f = frag_tr(base + aTr + kk * KA * LDA + x * DIM, LDA)
        else
          f = lds:load(base + aRow + x * DIM * LDA + kk * KA, A.frag_type, math.min(16, KPL * EB))
        end
        -- k3.alt: the step's dy row takes the step's sign (every loop multiplies the step's products through these
        -- fragments; flipping the window fragments instead cost VGPRs and a spill: each is per tap, and on the ring
        -- shared by every ring row).
        if neg ~= nil then f = FR.alt.flip(f, neg) end
        ring[0][kk][x]:set(f)
      end
    end
    local bbase = base + A_ELEMS
    local skip = nil
    if neg ~= nil then skip = function() FR.alt.negate(SMALLC and accS or acc) end end
    jitkc.if_(math_ok, function()
      if SMALLC then
        multiply_smallc(bbase, neg)
        return
      end
      if ROWS then
        -- Every filter row's window (a row outside the image or past the filter is zeros).
        local all = {}
        for i = 0, R - 1 do all[#all + 1] = i end
        multiply_rows(bbase, all, neg)
        return
      end
      if R == 1 then
        multiply_rows(bbase, {0}, neg)
        return
      end
      local all = {}
      for i = 0, R - 1 do all[#all + 1] = i end
      jitkc.if_(st.rows:eq(FULL), function() multiply_rows(bbase, all, neg) end, function()
        for i = 0, R - 1 do
          local keep = nil
          if neg ~= nil then keep = function() FR.alt.negate(acc[i]) end end
          jitkc.if_((st.rows & (1 << i)):ne(0), function() multiply_rows(bbase, {i}, neg) end, keep)
        end
      end)
    end, skip)
  end

  -- The steps: replay up to R - 1 rows of the first track (dy only, multiplies masked), then the split's.
  local first = begin
  if not ROWS then
    local m0 = decode(jitkc.min(begin, steps - 1)).m
    first = begin - jitkc.min(m0, i32(R - 1))
  end
  -- Stages of PST steps (one at wq 0): the registers carry stage j + 1 while stage j multiplies from LDS buffer
  -- j % 2. A step past the split (the end of a partial stage) loads zeros and multiplies nothing.
  -- c: the cursor at step s0; returns the stage's steps, registers and the cursor after the stage.
  local function stage_load(s0, c)
    local sts, regs = {}, {}
    for i = 0, PST - 1 do
      local si = s0 + i
      sts[i] = step_of(c)
      local ra, rb = load(sts[i], si:lt(fin), si:ge(begin), slot_units(i))
      regs[i] = {ra, rb}
      c = advance(c)
    end
    return sts, regs, c
  end
  local function stage_store(base, sts, regs)
    for i = 0, PST - 1 do store(base + i * SLOT, sts[i], regs[i][1], regs[i][2], slot_units(i)) end
  end
  jitkc.if_(begin:lt(fin), function()
    -- One decode a block (the split's first step); the loop carries the cursor of the stage it multiplies and
    -- advances it to the stage it loads.
    local c0 = decode(first)
    local sts0, regs0 = stage_load(first, c0)
    stage_store(i32(0), sts0, regs0)
    jitkc.barrier("lds")
    local CUR = jitkc.import("k3.cursor")
    local cursor = CUR.vars(FIELDS, c0)
    jitkc.for_(first, fin, PST, function(s)
      local par = ((s - first) / PST) & 1
      local nxt = s + PST
      local more = nxt:lt(fin)
      local cs = CUR.get(FIELDS, cursor)
      local cl = cs
      for _ = 1, PST do cl = advance(cl) end
      local stn, regn = stage_load(nxt, cl)
      for i = 0, PST - 1 do
        local si = s + i
        local cur = step_of(cs)
        cs = advance(cs)
        -- An x row outside the image (padding) multiplies as zeros: zero times a non-finite dy is NaN, as the
        -- reference's zero-padded products.
        -- k3.alt: step j (from first, from 0) leaves the accumulators at sign (-1)^(j + 1), so even steps add
        -- negated products.
        compute(par * BUF + i * SLOT, cur, jitkc.and_(jitkc.and_(si:ge(begin), si:lt(fin)), cur.nOk),
                FR.alt.on and jitkc.uniform((si - first) & 1):eq(0) or nil)
      end
      CUR.set(FIELDS, cursor, cl)
      jitkc.if_(more, function() stage_store((par ~ 1) * BUF, stn, regn) end)
      jitkc.barrier("lds")
    end)
    if FR.alt.on and PST % 2 == 1 then
      -- Every stage runs PST steps (past the split's end too): an odd count leaves every accumulator negated.
      local stages = (fin - first + (PST - 1)) / PST
      jitkc.if_(jitkc.uniform((stages * PST) & 1):ne(0), function() FR.alt.negate(SMALLC and accS or acc) end)
    end
  end)

  -- The partials: ring row i is filter row r0 + phases i of depth tap t (when it exists).
  local OUT = jitkc.import("k3.out").writer(E, g, bz)
  if SMALLC then
    -- Column n of fragment y: channel c0 + n / S, tap s = n % S of filter row fr0 + f.
    for f = 0, R - 1 do
      local frow = fr0 + f
      when(frow:lt(frows), function()
        for y = 0, FN - 1 do
          local n = A:c_col(ln) + y * DIM
          local cl, sn = n / S, n % S
          local c = c0 + cl
          jitkc.if_(jitkc.and_(cl:lt(BC), c:lt(cg)), function()
            local tb = OUT.tap(frow * S + sn)
            for x = 0, FK - 1 do
              local v = accS[f][x][y]:get()
              for e = 0, A.acc_slots - 1 do
                local k = k0 + wk * WTK + x * DIM + A:c_row(ln, e)
                jitkc.if_(k:lt(kg), function() OUT.put(tb, k, c, v:extract(e)) end)
              end
            end
          end)
        end
      end)
    end
    return
  end
  for i = 0, R - 1 do
    -- Ring row i: filter row r0 + phases i of depth tap t; loop 0: flattened filter row fr0 + i.
    local frow, exists
    if ROWS then
      frow = fr0 + i
      exists = frow:lt(frows)
    else
      local fr = r0 + phases * i
      frow = t * Rf + fr
      exists = fr:lt(Rf)
    end
    when(exists, function()
      OUT.split(function(put)
        for s = 0, S - 1 do
          local tb = OUT.tap(frow * S + s)
          for x = 0, FK - 1 do
            for y = 0, FC - 1 do
              local v = acc[i][s][x][y]:get()
              local c = c0 + wc * WTC + y * DIM + A:c_col(ln)
              for e = 0, A.acc_slots - 1 do
                local k = k0 + wk * WTK + x * DIM + A:c_row(ln, e)
                jitkc.if_(jitkc.and_(k:lt(kg), c:lt(cg)), function()
                  put(tb, k, c, v:extract(e))
                end)
              end
            end
          end
        end
      end)
    end)
  end
end

return M
