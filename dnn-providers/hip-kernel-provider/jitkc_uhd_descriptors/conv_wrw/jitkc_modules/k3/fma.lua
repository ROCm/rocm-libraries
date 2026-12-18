-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.fma: conv_wrw's FMA loops, ports of the hip kernel provider's k3WrwRingFma (loop 3) and k3WrwRowsFma
-- (loop 4) with their K3FmaTiles / K3FmaRowTiles staging (ConvWrwCore.h): exact f32 where no matrix atom takes f32
-- (RDNA, gfx1030, gfx906), and every element type on targets with no matrix core (gfx906), accumulating in f32.
--
--   jitkc.import("k3.fma").run(E)   -- E: the descriptor's params by name, plus E.knob
--
-- Each of (bk / tk) x (bc / tc) threads keeps tk output by tc input channels (4 x 4) of every tap of the block; lanes
-- of a wave share their output channels (broadcast dy reads). Tiles are [position][channel] in LDS (pitch + 4), so
-- a thread's channels are one vector read; the filter width, its stride and dilation (s, sw, dw) are baked.
--   loop 4 (output rows, any stride): a step is a bq-position chunk of one output row; the block stages the dy
--     chunk and, for each of its `taps` filter rows (flattened (t, r), a group of them a grid row), the x window
--     row q sw + s dw; any width stride is a row step.
--   loop 3 (row ring, unit strides along width and height): the dy rows of the last R steps sit in R + 1 LDS slots
--     (a ring), the x window of one input row a step serves every (r, s) tap; tracks and replayed rows as k3.ring.
-- Loads: channels-first, units of 4 channels x vec positions (vec 1: any rows; else rows of whole vectors, units
-- row-aligned: the window shifted into place at the store); channels-last, vec channels at a position.
-- Output: as k3.generic's (k3.out).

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

function M.run(E)
  local kn = E.knob
  local buffer = jitkc.import("std.buffer")
  local DT = kn.dtype
  local EB = DT == "f32" and 4 or 2
  local CF = kn.layout == 0
  local RING = kn.loop == 3
  local FR, S, SW, DW, VEC = kn.taps, kn.s, kn.sw, kn.dw, kn.vec
  local TILE = kn.tile
  local BK, BC = TILE // 1000000000, TILE // 1000000 % 1000
  local TK, TC, BQ = TILE // 100000 % 10, TILE // 10000 % 10, TILE % 10000
  local THREADS = jitkc.block_size(0)
  local CH = 4
  jitkc.require(THREADS == (BK // TK) * (BC // TC) and TK % 4 == 0 and TC % 4 == 0 and BQ % VEC == 0
                and BK % CH == 0 and BC % CH == 0 and BK % VEC == 0 and BC % VEC == 0
                and (not RING or SW == 1) and kn.pb == 0,
                "conv_wrw fma: the tile or the loop's form is not admitted")
  local function i32(v) return jitkc.const(I32, v) end
  local function wide(v) return v:cast(I64) end
  local function vt(n) return n == 1 and DT or ("vec<" .. DT .. "," .. n .. ">") end
  local function f32(v) return EB == 4 and v or v:cast("f32") end

  -- Tile geometry (K3FmaTiles / K3FmaRowTiles).
  local LDA, LDB = BK + 4, BC + 4
  -- VGPRs a lane: 256, or on gfx906 (wave64, one 256-register file a SIMD lane) 256 over the block's waves a SIMD
  -- (the descriptor's fmab).
  local VB = (target.wave_size == 64 and not target.has_mfma) and 256 // ((THREADS + 255) // 256) or 256
  -- Loop 4 keeps tk tc accumulators of each of its taps: past 11/16 of the budget a block takes SB of the S filter
  -- columns (SGROUPS of them a filter row, more grid rows; the descriptor's sg4 / sgroups).
  local SB = S
  local ACC_ALL = TK * TC * FR * S
  if not RING and ACC_ALL > VB * 11 // 16 then
    local n = (ACC_ALL + VB // 2 - 1) // (VB // 2)
    SB = (S + n - 1) // n
  end
  local SGROUPS = (S + SB - 1) // SB
  local WIN = RING and BQ + (S - 1) * DW or (BQ - 1) * SW + (SB - 1) * DW + 1
  local NBV = (WIN + VEC - 1) // VEC + ((RING or VEC > 1) and 1 or 0)
  local ROWS_B = NBV * VEC
  local A_ELEMS = BQ * LDA
  local NWIN = RING and 1 or FR                  -- x windows a step
  local B_ELEMS = NWIN * ROWS_B * LDB
  local SLOTS = FR + 1                           -- ring: dy row slots
  local A_UNITS = CF and (BK // CH) * (BQ // VEC) or BQ * (BK // VEC)
  local B_UNITS = CF and NWIN * (BC // CH) * NBV or NWIN * ROWS_B * (BC // VEC)
  local AP, BP = (A_UNITS + THREADS - 1) // THREADS, (B_UNITS + THREADS - 1) // THREADS
  -- Register budget VB: the accumulators (tk tc of each of the block's taps) and the next step's loads, if they are
  -- held across the multiply.
  local ACC = TK * TC * FR * SB
  local UNIT_REGS = (VEC * EB + 3) // 4
  local STAGED = (AP + BP) * (CF and CH or 1) * UNIT_REGS
  local EARLY = ACC + STAGED > VB * 5 // 8
  local BATCH = math.max(math.min(32, VB * 5 // 8 - ACC), 16)
  local ldsA = jitkc.lds(DT, (RING and SLOTS or 2) * A_ELEMS, {name = "k3fa"})
  local ldsB = jitkc.lds(DT, 2 * B_ELEMS, {name = "k3fb"})

  -- Problem values.
  local N, C, K, G = E.N, E.C, E.K, E.G
  local D, H, W, Z, P, Q = E.D, E.H, E.W, E.Z, E.P, E.Q
  local T, Rf = E.T, E.R
  local cg, kg = C / G, K / G
  local taps = T * Rf * E.S
  local tid = jitkc.thread_id(0)
  local tc, tk = tid % (BC // TC), tid / (BC // TC)
  local bx, by, bz = jitkc.block_id(0), jitkc.block_id(1), jitkc.block_id(2)
  local kTiles = (kg + BK - 1) / BK
  local ct = bx / kTiles
  local k0 = (bx - ct * kTiles) * BK
  local c0 = ct * BC
  local g, t, fr0
  local s0 = i32(0)
  local frows = T * Rf
  if RING then
    g = by / T
    t = by - g * T
  else
    local frGroups = (frows + FR - 1) / FR
    if SGROUPS == 1 then
      g = by / frGroups
      fr0 = (by - g * frGroups) * FR
    else
      local per = frGroups * SGROUPS
      g = by / per
      local rest = by - g * per
      local fg = rest / SGROUPS
      fr0 = fg * FR
      s0 = (rest - fg * SGROUPS) * SB
    end
  end

  local xs1, xs2, xs3, xs4 = E.x_sc:trunc(I32), E.x_sd:trunc(I32), E.x_sh:trunc(I32), E.x_sw:trunc(I32)
  local ys1, ys2, ys3, ys4 = E.y_sk:trunc(I32), E.y_sz:trunc(I32), E.y_sp:trunc(I32), E.y_sq:trunc(I32)
  local yBytes = (wide(K * Z * P * Q) * EB):trunc(I32)
  local xBytes = (wide(C * D * H * W) * EB):trunc(I32)
  local chunks = (Q + BQ - 1) / BQ

  -- Steps and their decode: loop 4 output rows (n, oz, op, chunk); loop 3 ring tracks (k3.ring's).
  local steps, track_of
  local dZ, dChunks = E.divisor("z", Z), E.divisor("chunks", chunks)
  local dh, L, TL, longSpan, plane
  if RING then
    dh = E.dil_h
    L, TL = E.tlen, E.tlong
    longSpan = TL * chunks * L
    plane = longSpan + (dh - TL) * chunks * (L - 1)
    steps = N * Z * plane
    local dPlane, dL = E.divisor("plane", plane), E.divisor("l", L)
    local dL1 = E.divisor("l1", jitkc.max(L - 1, i32(1)))
    track_of = function(s)
      local pz, rr = dPlane:divrem(s)
      local n, od = dZ:divrem(pz)
      local longT = rr:lt(longSpan)
      local tl, ml = dL:divrem(rr)
      local ts, ms = dL1:divrem(jitkc.max(rr - longSpan, i32(0)))
      local track = jitkc.select(longT, tl, ts)
      local m = jitkc.select(longT, ml, ms)
      local rhoT, chunk = dChunks:divrem(track)
      return {m = m, chunk = chunk, rho = jitkc.select(longT, rhoT, TL + rhoT), od = od, n = n}
    end
  else
    steps = N * Z * P * chunks
  end
  local dP = E.divisor("p", P)
  -- The step cursor (k3.cursor, the original's K3Track): decoded once a block, then advanced a step at a time.
  local FIELDS, LIMIT
  if RING then
    FIELDS = {"m", "chunk", "rho", "od", "n"}
    LIMIT = {m = function(c) return jitkc.select(c.rho:lt(TL), L, L - 1) end,
             chunk = function() return chunks end, rho = function() return dh end, od = function() return Z end}
  else
    FIELDS = {"chunk", "oh", "od", "n"}
    LIMIT = {chunk = function() return chunks end, oh = function() return P end, od = function() return Z end}
  end
  local CUR = jitkc.import("k3.cursor")
  local advance = CUR.advancer(FIELDS, LIMIT)
  local function decode(s)
    if RING then return track_of(s) end
    local rowIndex, chunk = dChunks:divrem(s)
    local r2, oh = dP:divrem(rowIndex)
    local n, od = dZ:divrem(r2)
    return {chunk = chunk, oh = oh, od = od, n = n}
  end
  local begin = bz * E.sps
  local fin = jitkc.min(begin + E.sps, steps)

  -- A step: its buffers, the dy row and the x rows of its filter rows (loop 4) or its input row (loop 3).
  local function step_of(c)
    local st = {}
    local n
    if RING then
      local od, rho, chunk, m
      n, od, rho, chunk, m = c.n, c.od, c.rho, c.chunk, c.m
      st.m = m
      -- The class's dy rows (oh = rho + j dh < P): ring row r holds dy row j = m - r, which exists for
      -- 0 <= j < u (a row past them, or of the previous track, has no product): bit r of st.rows.
      local u = jitkc.select(rho:lt(P), (P - rho + dh - 1) / dh, i32(0))
      st.rows = i32(0)
      for r = 0, FR - 1 do
        st.rows = st.rows | jitkc.select(jitkc.and_((m - r):ge(0), (m - r):lt(u)), i32(1 << r), i32(0))
      end
      local oh = rho + m * dh
      local ih = rho - E.pad_h + m * dh
      local id = od * E.stride_d + t * E.dil_d - E.pad_d
      st.yOk = jitkc.and_(n:lt(N), oh:lt(P))
      st.yRow = od * ys2 + oh * ys3
      st.xOk = {[0] = jitkc.and_(jitkc.and_(n:lt(N), id:ult(D)), ih:ult(H))}
      st.xRow = {[0] = id * xs2 + ih * xs3}
      st.q0 = chunk * BQ
    else
      local chunk, oh, od = c.chunk, c.oh, c.od
      n = c.n
      st.yOk = n:lt(N)
      st.yRow = od * ys2 + oh * ys3
      st.xOk, st.xRow = {}, {}
      for f = 0, FR - 1 do
        local fr = fr0 + f
        local ft = fr / Rf
        local id = od * E.stride_d + ft * E.dil_d - E.pad_d
        local ih = oh * E.stride_h + (fr - ft * Rf) * E.dil_h - E.pad_h
        st.xOk[f] = jitkc.and_(jitkc.and_(jitkc.and_(n:lt(N), fr:lt(frows)), id:ult(D)), ih:ult(H))
        st.xRow[f] = id * xs2 + ih * xs3
      end
      st.q0 = chunk * BQ
    end
    st.iw0 = st.q0 * SW - E.pad_w + s0 * DW
    if CF and VEC > 1 then
      st.iwA = jitkc.select(st.iw0:ge(0), st.iw0 / VEC * VEC, i32(0) - ((i32(0) - st.iw0 + VEC - 1) / VEC) * VEC)
    else
      st.iwA = st.iw0
    end
    st.nOk = n:lt(N)
    local nn = jitkc.select(n:lt(N), n, i32(0))
    st.yr = buffer.resource(E.y:at(wide(nn) * E.y_sn), yBytes)
    st.xr = buffer.resource(E.x:at(wide(nn) * E.x_sn), xBytes)
    return st
  end

  -- Unit geometry, formed where a step's loads or stores use it (not held across the loop).
  local function aUnit(pp, ut)
    local u = ut + pp * THREADS
    local e = {}
    if CF then
      e.ch = (u / (BQ // VEC)) * CH
      e.pos = (u % (BQ // VEC)) * VEC
      e.off = (g * kg + k0 + e.ch) * ys1 + e.pos
    else
      e.ch = (u % (BK // VEC)) * VEC
      e.pos = u / (BK // VEC)
      e.off = e.pos * ys4 + g * kg + k0 + e.ch
    end
    e.ok = (k0 + e.ch):lt(kg)
    if A_UNITS % THREADS ~= 0 then e.ok = jitkc.and_(e.ok, u:lt(A_UNITS)) end
    e.live = A_UNITS % THREADS == 0 or u:lt(A_UNITS)
    return e
  end
  local function bUnit(pp, ut)
    local u = ut + pp * THREADS
    local e = {}
    if CF then
      local v, rest = u % NBV, u / NBV
      e.ch = (rest % (BC // CH)) * CH
      e.f = NWIN == 1 and 0 or rest / (BC // CH)
      e.pos = v * VEC
      e.off = (g * cg + c0 + e.ch) * xs1 + e.pos
    else
      local cv, rest = u % (BC // VEC), u / (BC // VEC)
      e.ch = cv * VEC
      e.pos = rest % ROWS_B
      e.f = NWIN == 1 and 0 or rest / ROWS_B
      e.off = e.pos * xs4 + g * cg + c0 + e.ch
    end
    e.ok = (c0 + e.ch):lt(cg)
    if B_UNITS % THREADS ~= 0 then e.ok = jitkc.and_(e.ok, u:lt(B_UNITS)) end
    e.live = B_UNITS % THREADS == 0 or u:lt(B_UNITS)
    return e
  end
  -- Filter row f's x-row validity and offset (f a device value for passes that span several rows).
  local function row_of(st, f)
    if type(f) == "number" then return st.xOk[f], st.xRow[f] end
    local ok, row = st.xOk[0], st.xRow[0]
    for ff = 1, NWIN - 1 do
      local hit = f:eq(ff)
      ok = jitkc.select(hit, st.xOk[ff], ok)
      row = jitkc.select(hit, st.xRow[ff], row)
    end
    return ok, row
  end

  -- VEC elements at element offset off (zeros when not ok); 32-byte runs as two 16-byte loads.
  local function vload(r, off, ok)
    if VEC * EB <= 16 then return r:load(buffer.masked(off * EB, ok), vt(VEC)) end
    local half = VEC // 2
    local lo = r:load(buffer.masked(off * EB, ok), vt(half))
    local hi = r:load(buffer.masked((off + half) * EB, ok), vt(half))
    return jitkc.concat(lo, hi)
  end
  local function el(v, e) return VEC == 1 and v or v:extract(e) end
  -- Rows of bk + 4 / bc + 4 elements: 16-bit rows are 8-byte aligned only.
  local VALIGN = math.min(EB == 2 and 8 or 16, VEC * EB)

  -- One step's loads (live false: zeros; xlive false: the x window is not loaded, a replayed ring row).
  -- Units [a0, a1) of the dy tile and [b0, b1) of the windows.
  local function load(st, live, xlive, a0, a1, b0, b1, ut)
    local ra, rb = {}, {}
    for pp = a0, a1 - 1 do
      local e = aUnit(pp, ut)
      local ok = band(band(band(live, st.yOk), e.ok), (st.q0 + e.pos):lt(Q))
      if CF then
        for i = 0, CH - 1 do
          ra[pp * CH + i] = vload(st.yr, e.off + st.yRow + st.q0 + i * ys1, band(ok, (k0 + e.ch + i):lt(kg)))
        end
      else
        ra[pp] = vload(st.yr, e.off + st.yRow + st.q0 * ys4, ok)
      end
    end
    for pp = b0, b1 - 1 do
      local e = bUnit(pp, ut)
      local rowOk, row = row_of(st, e.f)
      local iw = st.iwA + e.pos
      local ok = band(band(band(band(live, xlive), rowOk), e.ok), iw:ult(W))
      if CF then
        for i = 0, CH - 1 do
          rb[pp * CH + i] = vload(st.xr, e.off + row + st.iwA + i * xs1, band(ok, (c0 + e.ch + i):lt(cg)))
        end
      else
        rb[pp] = vload(st.xr, e.off + row + st.iwA * xs4, ok)
      end
    end
    return ra, rb
  end

  -- Registers -> LDS: dy rows As[q][k], windows Bs[f][row][c] (row = position - iw0).
  local function store(aBase, bBase, st, ra, rb, a0, a1, b0, b1, ut)
    local shift = st.iwA - st.iw0
    for pp = a0, a1 - 1 do
      local e = aUnit(pp, ut)
      when(e.live, function()
        if CF then
          for x = 0, VEC - 1 do
            local wv = jitkc.vec(el(ra[pp * CH], x), el(ra[pp * CH + 1], x), el(ra[pp * CH + 2], x), el(ra[pp * CH + 3], x))
            ldsA:store(aBase + (e.pos + x) * LDA + e.ch, wv, CH * EB)
          end
        else
          ldsA:store(aBase + e.pos * LDA + e.ch, ra[pp], VALIGN)
        end
      end)
    end
    for pp = b0, b1 - 1 do
      local e = bUnit(pp, ut)
      when(e.live, function()
        local fb = bBase + e.f * (ROWS_B * LDB)
        if CF then
          for x = 0, VEC - 1 do
            local row = e.pos + x + shift
            when(jitkc.and_(row:ge(0), row:lt(ROWS_B)), function()
              local wv = jitkc.vec(el(rb[pp * CH], x), el(rb[pp * CH + 1], x), el(rb[pp * CH + 2], x), el(rb[pp * CH + 3], x))
              ldsB:store(fb + row * LDB + e.ch, wv, CH * EB)
            end)
          end
        else
          ldsB:store(fb + e.pos * LDB + e.ch, rb[pp], VALIGN)
        end
      end)
    end
  end
  -- A whole step's tiles, loaded and kept in registers (the prefetch across the multiply), then stored.
  -- Unit geometry is formed from an opaque thread id at each use, so it is recomputed per step (or per batch)
  -- rather than hoisted out of the step loop and held in registers.
  local function load_all(st, live, xlive) return load(st, live, xlive, 0, AP, 0, BP, jitkc.opaque(tid)) end
  local function store_all(aBase, bBase, st, ra, rb)
    store(aBase, bBase, st, ra, rb, 0, AP, 0, BP, jitkc.opaque(tid))
  end
  -- Early form: load and store in batches of at most BATCH registers, beside the live accumulators.
  local function copy(aBase, bBase, st, live, xlive)
    local unitRegs = (CF and CH or 1) * UNIT_REGS
    local per = math.max(1, BATCH // unitRegs)
    for u0 = 0, AP + BP - 1, per do
      local u1 = math.min(u0 + per, AP + BP)
      local a0, a1 = math.min(u0, AP), math.min(u1, AP)
      local b0, b1 = math.max(u0 - AP, 0), math.max(u1 - AP, 0)
      local ut = jitkc.opaque(tid)
      local ra, rb = load(st, live, xlive, a0, a1, b0, b1, ut)
      store(aBase, bBase, st, ra, rb, a0, a1, b0, b1, ut)
    end
  end

  -- Accumulators [tap of the block][x][y] (loop 4: f S + s; loop 3: r S + s).
  local NT = FR * SB
  local acc = {}
  for i = 0, NT - 1 do
    acc[i] = {}
    for x = 0, TK - 1 do
      acc[i][x] = {}
      for y = 0, TC - 1 do acc[i][x][y] = jitkc.var("f32", jitkc.const("f32", 0.0)) end
    end
  end
  local function vec4(ptr, at)
    local v = ptr:load(at, vt(4), 4 * EB)
    local out = {}
    for j = 0, 3 do out[j] = f32(v:extract(j)) end
    return out
  end
  -- The per-position multiply: dy values av[r][x] (r: ring rows, or one row) against the windows' taps. Ring row r
  -- holds dy row j = m - r of the track; a row of the previous track (j < 0) or past the class's dy rows (j >= u)
  -- has no product (not a zero one, which an infinite x would turn into NaN).
  local function multiply_upto(qn, aOf, bBase, st)
    jitkc.for_(0, qn, 1, function(q)
      local av = {}
      for r = 0, (RING and FR or 1) - 1 do
        av[r] = {}
        for x0 = 0, TK - 1, 4 do
          local v = vec4(ldsA, aOf(r) + q * LDA + tk * TK + x0)
          for j = 0, 3 do av[r][x0 + j] = v[j] end
        end
      end
      for f = 0, NWIN - 1 do
        for s = 0, SB - 1 do
          local bv = {}
          for y0 = 0, TC - 1, 4 do
            local v = vec4(ldsB, bBase + (f * ROWS_B + q * SW + s * DW) * LDB + tc * TC + y0)
            for j = 0, 3 do bv[y0 + j] = v[j] end
          end
          for r = 0, (RING and FR or 1) - 1 do
            local i = RING and r * S + s or f * SB + s
            when(not RING or (st.rows & (1 << r)):ne(0), function()
              for x = 0, TK - 1 do
                for y = 0, TC - 1 do acc[i][x][y]:set(jitkc.fma(av[r][x], bv[y], acc[i][x][y]:get())) end
              end
            end)
          end
        end
      end
    end)
  end
  -- Positions past the output row (dy zero) are not multiplied: zero times a non-finite x would make a product the
  -- reference does not have.
  local function multiply(st, aOf, bBase)
    multiply_upto(jitkc.min(Q - st.q0, i32(BQ)), aOf, bBase, st)
  end

  if RING then
    -- Ring: dy rows in SLOTS slots (step j into slot (j - first) % SLOTS), x windows in two buffers. The next
    -- step's dy row goes to the slot no ring row of this step reads.
    local m0 = track_of(jitkc.min(begin, steps - 1)).m
    local first = begin - jitkc.min(m0, i32(FR - 1))
    jitkc.if_(begin:lt(fin), function()
      local c0 = decode(first)
      local st0 = step_of(c0)
      local ra, rb = load_all(st0, true, first:ge(begin))
      store_all(i32(0), i32(0), st0, ra, rb)
      jitkc.barrier("lds")
      local cursor = CUR.vars(FIELDS, c0)
      jitkc.for_(first, fin, 1, {i32(0), i32(0)}, function(s, slot, xb)
        local cs = CUR.get(FIELDS, cursor)
        local cur = step_of(cs)
        local nxt = s + 1
        local more = nxt:lt(fin)
        local cn = advance(cs)
        CUR.set(FIELDS, cursor, cn)
        local stn = step_of(cn)
        local ns = jitkc.select((slot + 1):eq(SLOTS), i32(0), slot + 1)
        -- An x row outside the image (padding) multiplies as zeros: zero times a non-finite dy is NaN, as the
        -- reference's zero-padded products.
        local function mult()
          jitkc.if_(jitkc.and_(s:ge(begin), cur.nOk), function()
            multiply(cur, function(r)
              local sl = slot - r
              return jitkc.select(sl:lt(0), sl + SLOTS, sl) * A_ELEMS
            end, xb * B_ELEMS)
          end)
        end
        if EARLY then
          jitkc.if_(more, function()
            copy(ns * A_ELEMS, (xb ~ 1) * B_ELEMS, stn, true, nxt:ge(begin))
          end)
          mult()
        else
          local na, nb = load_all(stn, more, nxt:ge(begin))
          mult()
          jitkc.if_(more, function() store_all(ns * A_ELEMS, (xb ~ 1) * B_ELEMS, stn, na, nb) end)
        end
        jitkc.barrier("lds")
        return ns, xb ~ 1
      end)
    end)
  else
    jitkc.if_(begin:lt(fin), function()
      local c0 = decode(begin)
      local st0 = step_of(c0)
      local ra, rb = load_all(st0, true, true)
      store_all(i32(0), i32(0), st0, ra, rb)
      jitkc.barrier("lds")
      local cursor = CUR.vars(FIELDS, c0)
      jitkc.for_(begin, fin, 1, function(s)
        local par = (s - begin) & 1
        local cs = CUR.get(FIELDS, cursor)
        local cur = {q0 = cs.chunk * BQ}
        local nxt = s + 1
        local more = nxt:lt(fin)
        local cn = advance(cs)
        CUR.set(FIELDS, cursor, cn)
        local stn = step_of(cn)
        if EARLY then
          jitkc.if_(more, function()
            copy((par ~ 1) * A_ELEMS, (par ~ 1) * B_ELEMS, stn, true, true)
          end)
          multiply(cur, function() return par * A_ELEMS end, par * B_ELEMS)
        else
          local na, nb = load_all(stn, more, true)
          multiply(cur, function() return par * A_ELEMS end, par * B_ELEMS)
          jitkc.if_(more, function() store_all((par ~ 1) * A_ELEMS, (par ~ 1) * B_ELEMS, stn, na, nb) end)
        end
        jitkc.barrier("lds")
      end)
    end)
  end

  -- The partials: tap ((t R + r) S + s), reflected for true convolution (s: the block's column s0 + sb).
  local OUT = jitkc.import("k3.out").writer(E, g, bz)
  for i = 0, NT - 1 do
    local fi, sb = i // SB, i % SB
    local s = s0 + sb
    local frow = RING and t * Rf + fi or fr0 + fi
    when(band(RING and true or frow:lt(frows), S % SB == 0 or s:lt(S)), function()
      local tb = OUT.tap(frow * S + s)
      for x = 0, TK - 1 do
        local k = k0 + tk * TK + x
        for y = 0, TC - 1 do
          local c = c0 + tc * TC + y
          jitkc.if_(jitkc.and_(k:lt(kg), c:lt(cg)), function()
            OUT.put(tb, k, c, acc[i][x][y]:get())
          end)
        end
      end
    end)
  end
end

return M
