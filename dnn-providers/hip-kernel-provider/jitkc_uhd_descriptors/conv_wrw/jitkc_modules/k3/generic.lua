-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.generic: conv_wrw's generic-taps loop (loop 8), a port of the hip kernel provider's k3WrwGeneric
-- (ConvWrwCore.h). Filter extents, strides, dilations and padding are runtime; only the tile is compile time.
--
--   jitkc.import("k3.generic").run(E)   -- E: the descriptor's params by name, plus E.knob
--
-- Work: a block owns bk output channels (k0..) by bc input channels (c0..) of group g and `taps` consecutive
-- flattened filter taps (tap0..), and walks the reduction steps [bz sps, min((bz + 1) sps, steps)) of split bz.
-- A step is bq output positions: a chunk of one output row (flat 0: step = ((n Z + oz) P + op) chunks + chunk), or
-- bq consecutive positions of the flattened (n, oz, op, oq) order (flat 1). Per step the block stages the dy chunk
-- A[k][q] (bk x bq) and, per tap, the x positions that tap reads B[t][c][q] (bc x bq, zero outside the image),
-- double-buffered in LDS, and accumulates D[t][k][c] += A B[t]^T in f32:
--   - matrix atoms (std.mma: MFMA 32x32 on CDNA, WMMA 16x16 on gfx11 / gfx12): waves wk x wc over (k, c), each
--     (bk / wk) x (bc / wc) of fragments for every tap; tiles row-major in positions (pitch bq + 16 bytes).
--   - fma (a = tk, b = tc): (bk / tk) x (bc / tc) threads, each tk x tc channels of every tap; tiles row-major in
--     channels ([position][channel], pitch + 16 bytes), so a thread's channels are one vector read.
-- Loads: layout 0, one element a lane through any strides (a lane keeps position j = tid % bq of channel rows
-- tid / bq + i (threads / bq)); layout 1, 16-byte channel vectors at 4 / eb consecutive positions a unit, packed
-- into 32-bit LDS words of one channel (two positions of a 16-bit channel). Global loads are buffer loads whose
-- out-of-range offset (bit 31) reads zero: the resource spans one image of x / dy from a 64-bit image base (flat:
-- the whole tensor; pb 1: the step's window from its first readable element, for images past 2 GiB), offsets
-- within it 32-bit.
-- Output (k3.out): f32 partials at partial[bz][g][tap'][k][c], tap' = tap, or T R S - 1 - tap for true convolution;
-- at one split (direct 1) dw itself.
-- Every partial of the block's (g, taps, k, c) range is written (zeros where no step contributed), so the reduce
-- may read every slab. Determinism: a block adds its steps in order, the atoms in a fixed order; no atomics.

local M = {}

local I32, I64 = "i32", "i64"

-- Compile-time-or-device boolean helpers (jkl true / false fold away).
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
  local VEC, KW, SKEW = 16 // EB, 4 // EB, 16 // EB
  local CL = kn.layout ~= 0
  local TB, FLAT, XCD = kn.taps, kn.flat, kn.xcd
  local FMA = kn.atom == "fma"
  local TILE = kn.tile
  local BK, BC = TILE // 1000000000, TILE // 1000000 % 1000
  local TA, TBW, BQ = TILE // 100000 % 10, TILE // 10000 % 10, TILE % 10000
  local THREADS = jitkc.block_size(0)
  local RAW = EB == 4 and "f32" or "i16"         -- one element as loaded (16-bit as raw bits)
  local RAWV = EB == 4 and "vec<f32,4>" or "vec<i32,4>"
  local PB = kn.pb == 1
  jitkc.require(kn.win == 0 and (not PB or FLAT == 0), "conv_wrw generic: shared windows are not ported; block-based buffers are rows only")
  local function i32(v) return jitkc.const(I32, v) end
  local function wide(v) return v:cast(I64) end

  -- The multiply.
  local A, WAVE, DIM, KA, KPL
  if FMA then
    WAVE, DIM, KA, KPL = target.wave_size, 1, 1, 1
    jitkc.require(THREADS == (BK // TA) * (BC // TBW), "conv_wrw generic: fma threads")
  else
    local mma = jitkc.import("std.mma")
    local shape = nil
    if kn.atom == "mfma32k16" then
      shape = "32x32x16"
    elseif kn.atom == "mfma32" then
      shape = DT == "f32" and "32x32x2" or "32x32x8"
    elseif kn.atom == "mfma32k4" then
      shape = "32x32x4"  -- bf16 on gfx908 (no K-packed form)
    end
    A = mma.atom{ab = DT, acc = "f32", shape = shape}
    WAVE, DIM, KA, KPL = A.wave, A.m, A.k, A.k_per_lane
    jitkc.require(WAVE == target.wave_size and THREADS == TA * TBW * WAVE and BQ % KA == 0,
                  "conv_wrw generic: the tile does not fit the " .. A.kind .. " atom")
  end
  local WK, WC = TA, TBW                         -- matrix: waves over (k, c)
  local TK, TC = TA, TBW                         -- fma: channels a thread
  local WTK, WTC = BK // WK, BC // WC
  local FK, FC = WTK // DIM, WTC // DIM
  local ALT = jitkc.import("k3.alt").of(A, EB)   -- k3.alt: gfx12 16-bit WMMA alternate the accumulation's sign
  local KK = BQ // KA
  local ROWS = THREADS // BQ                     -- layout 0: channel rows a pass
  jitkc.require(THREADS % BQ == 0 and BK % ROWS == 0 and BC % ROWS == 0, "conv_wrw generic: whole rows a pass")
  local LD = BQ + SKEW                           -- matrix tiles: [channel][position]
  local LDAT, LDBT = BK + SKEW, BC + SKEW        -- fma tiles: [position][channel]
  local A_ELEMS = FMA and BQ * LDAT or BK * LD
  local B_ELEMS = FMA and TB * BQ * LDBT or TB * BC * LD
  local BUF = A_ELEMS + B_ELEMS
  local lds = jitkc.lds(DT, 2 * BUF, {name = "k3g"})
  local ldsR = EB == 4 and lds or lds:bitcast("ptr<i16,lds>")
  local ldsW = lds:bitcast("ptr<i32,lds>")

  -- Problem values.
  local N, C, K, G = E.N, E.C, E.K, E.G
  local D, H, W, Z, P, Q = E.D, E.H, E.W, E.Z, E.P, E.Q
  local T, R, S = E.T, E.R, E.S
  local cg, kg = C / G, K / G
  local taps = T * R * S
  local tid = jitkc.thread_id(0)

  -- The block: (k tile, c tile), (group, tap group), split; XCD-contiguous order on request.
  local bx, by, bz = jitkc.block_id(0), jitkc.block_id(1), jitkc.block_id(2)
  if XCD == 1 then
    -- k1XcdOrder: dispatch round-robins blocks over 8 XCDs; logical blocks run contiguously per XCD, so the
    -- channel tiles and taps of one split (the same dy / x rows) share an L2. A bijection for any grid.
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
  local tapGroups = (taps + TB - 1) / TB
  local g = by / tapGroups
  local tap0 = (by - g * tapGroups) * TB

  -- Reduction steps.
  local chunks = (Q + BQ - 1) / BQ
  local positions = FLAT == 1 and N * Z * P * Q or nil
  local steps = FLAT == 1 and (positions + BQ - 1) / BQ or N * Z * P * chunks
  local begin = bz * E.sps
  local fin = jitkc.min(begin + E.sps, steps)

  -- The block's taps: depth, height and width offsets of the input position each reads, and whether it exists.
  local tapD, tapH, tapW, tapOk = {}, {}, {}, {}
  for t = 0, TB - 1 do
    local tap = tap0 + t
    local s = tap % S
    local rt = tap / S
    local r = rt % R
    local ft = rt / R
    tapOk[t] = tap:lt(taps)
    tapD[t] = ft * E.dil_d - E.pad_d
    tapH[t] = r * E.dil_h - E.pad_h
    tapW[t] = s * E.dil_w - E.pad_w
  end
  local function tap_of(t)
    if type(t) == "number" then return tapOk[t], tapD[t], tapH[t], tapW[t] end
    local ok, dd, dh, dw = tapOk[0], tapD[0], tapH[0], tapW[0]
    for tt = 1, TB - 1 do
      local hit = t:eq(tt)
      ok = jitkc.select(hit, tapOk[tt], ok)
      dd = jitkc.select(hit, tapD[tt], dd)
      dh = jitkc.select(hit, tapH[tt], dh)
      dw = jitkc.select(hit, tapW[tt], dw)
    end
    return ok, dd, dh, dw
  end

  -- Strides within an image (or the tensor, flat) as i32: every offset a valid lane forms is inside a span below
  -- 2^31 bytes (applicability); a stride of an extent-1 axis may not fit, but only ever multiplies 0 there.
  local xs1, xs2, xs3, xs4 = E.x_sc:trunc(I32), E.x_sd:trunc(I32), E.x_sh:trunc(I32), E.x_sw:trunc(I32)
  local ys1, ys2, ys3, ys4 = E.y_sk:trunc(I32), E.y_sz:trunc(I32), E.y_sp:trunc(I32), E.y_sq:trunc(I32)
  local xs0 = FLAT == 1 and E.x_sn:trunc(I32) or nil
  local ys0 = FLAT == 1 and E.y_sn:trunc(I32) or nil
  local one = jitkc.const(I64, 1)
  local xspan = one + wide(C - 1) * E.x_sc + wide(D - 1) * E.x_sd + wide(H - 1) * E.x_sh + wide(W - 1) * E.x_sw
  local yspan = one + wide(K - 1) * E.y_sk + wide(Z - 1) * E.y_sz + wide(P - 1) * E.y_sp + wide(Q - 1) * E.y_sq
  if FLAT == 1 then
    xspan = xspan + wide(N - 1) * E.x_sn
    yspan = yspan + wide(N - 1) * E.y_sn
  end
  local xbytes = (xspan * EB):trunc(I32)
  local ybytes = (yspan * EB):trunc(I32)
  -- Block-based buffers (pb 1, images past the 32-bit buffer range): each step's buffers start at the first element
  -- the block can read in it (its first channel, the output row's first reachable x row and column; the original's
  -- CONV_K3_PB) and span the window below; offsets are formed from coordinates relative to that origin.
  local xwinBytes, ywinBytes
  if PB then
    local function lo(a, b) return jitkc.min(a, b) end
    local xwin = one + wide(lo(i32(BC), cg) - 1) * E.x_sc + wide(lo((T - 1) * E.dil_d, D - 1)) * E.x_sd
                 + wide(lo((R - 1) * E.dil_h, H - 1)) * E.x_sh
                 + wide(lo((BQ - 1) * E.stride_w + (S - 1) * E.dil_w, W - 1)) * E.x_sw
    local ywin = one + wide(lo(i32(BK), kg) - 1) * E.y_sk + wide(lo(i32(BQ - 1), Q - 1)) * E.y_sq
    xwinBytes = (xwin * EB):trunc(I32)
    ywinBytes = (ywin * EB):trunc(I32)
  end
  local XR = FLAT == 1 and buffer.resource(E.x, xbytes) or nil
  local YR = FLAT == 1 and buffer.resource(E.y, ybytes) or nil

  -- Position decoding with magic divisors (every value below 2^31).
  local dQ = FLAT == 1 and E.divisor("q", Q) or nil
  local dChunks = FLAT == 0 and E.divisor("chunks", chunks) or nil
  local dP, dZ = E.divisor("p", P), E.divisor("z", Z)
  -- Flattened position q (0 <= q < positions) as (n, oz, op, oq).
  local function pos_of(q)
    local r1, ow = dQ:divrem(q)
    local r2, oh = dP:divrem(r1)
    local n, od = dZ:divrem(r2)
    return n, od, oh, ow
  end
  -- A step's resources and its output row (flat 0).
  local function row_of(step)
    local rowIndex, chunk = dChunks:divrem(step)
    local r2, oh = dP:divrem(rowIndex)
    local n, od = dZ:divrem(r2)
    local st = {n = n, od = od, oh = oh, ow0 = chunk * BQ}
    if PB then
      st.id0 = jitkc.max(od * E.stride_d - E.pad_d, i32(0))
      st.ih0 = jitkc.max(oh * E.stride_h - E.pad_h, i32(0))
      st.iw0 = jitkc.max(st.ow0 * E.stride_w - E.pad_w, i32(0))
      local yOrg = wide(g * kg + k0) * E.y_sk + wide(od) * E.y_sz + wide(oh) * E.y_sp + wide(st.ow0) * E.y_sq
      local xOrg = wide(g * cg + c0) * E.x_sc + wide(st.id0) * E.x_sd + wide(st.ih0) * E.x_sh
                   + wide(st.iw0) * E.x_sw
      st.yr = buffer.resource(E.y:at(wide(n) * E.y_sn + yOrg), ywinBytes)
      st.xr = buffer.resource(E.x:at(wide(n) * E.x_sn + xOrg), xwinBytes)
    else
      st.yr = buffer.resource(E.y:at(wide(n) * E.y_sn), ybytes)
      st.xr = buffer.resource(E.x:at(wide(n) * E.x_sn), xbytes)
    end
    return st
  end
  -- Position (n, oz, op, oq) of step position qi (0 <= qi < bq): in range?, image term of the offsets.
  local function position(st, step, qi)
    if FLAT == 1 then
      local q = step * BQ + qi
      local inq = q:lt(positions)
      local n, od, oh, ow = pos_of(jitkc.select(inq, q, i32(0)))
      return inq, od, oh, ow, n * ys0, n * xs0
    end
    local ow = st.ow0 + qi
    return ow:lt(Q), st.od, st.oh, ow, 0, 0
  end
  -- The x element (channel c of the group, input position id, ih, iw) and the dy element (output channel k, position
  -- od, oh, ow): offsets in the step's buffer (pb 1: relative to its origin).
  local function ok_x(st, ok, od, oh, ow, dd, dh, dw)
    local id = od * E.stride_d + dd
    local ih = oh * E.stride_h + dh
    local iw = ow * E.stride_w + dw
    ok = band(ok, jitkc.and_(jitkc.and_(id:ult(D), ih:ult(H)), iw:ult(W)))
    if PB then return ok, (id - st.id0) * xs2 + (ih - st.ih0) * xs3 + (iw - st.iw0) * xs4 end
    return ok, id * xs2 + ih * xs3 + iw * xs4
  end
  local function xch(c) if PB then return (c - c0) * xs1 end return (g * cg + c) * xs1 end
  local function yel(st, k, ny, od, oh, ow)
    if PB then return (k - k0) * ys1 + (ow - st.ow0) * ys4 end
    return (g * kg + k) * ys1 + ny + od * ys2 + oh * ys3 + ow * ys4
  end

  -- Global loads of one step into registers (live false: every load reads zero).
  local KVN, CVN = BK // VEC, BC // VEC
  local QW = BQ // KW
  local A_UNITS, B_UNITS = KVN * QW, TB * CVN * QW
  local AU, BU = (A_UNITS + THREADS - 1) // THREADS, (B_UNITS + THREADS - 1) // THREADS
  local j, row0 = tid % BQ, tid / BQ
  local function load(step, live)
    local st = FLAT == 0 and row_of(step) or nil
    local yr = FLAT == 1 and YR or st.yr
    local xr = FLAT == 1 and XR or st.xr
    local ra, rb = {}, {}
    if CL then
      for p = 0, AU - 1 do
        local u = tid + p * THREADS
        local kv, qg = u % KVN, u / KVN
        local k = k0 + kv * VEC
        local base = band(live, k:lt(kg))
        if A_UNITS % THREADS ~= 0 then base = band(base, u:lt(A_UNITS)) end
        for w = 0, KW - 1 do
          local inq, od, oh, ow, ny = position(st, step, qg * KW + w)
          local off = yel(st, k, ny, od, oh, ow)
          ra[p * KW + w] = yr:load(buffer.masked(off * EB, band(base, inq)), RAWV)
        end
      end
      for p = 0, BU - 1 do
        local u = tid + p * THREADS
        local cv, rest = u % CVN, u / CVN
        local qg, t = rest % QW, rest / QW
        local tok, dd, dh, dw = tap_of(t)
        local c = c0 + cv * VEC
        local base = band(band(live, tok), c:lt(cg))
        if B_UNITS % THREADS ~= 0 then base = band(base, u:lt(B_UNITS)) end
        for w = 0, KW - 1 do
          local inq, od, oh, ow, _, nx = position(st, step, qg * KW + w)
          local ok, xo = ok_x(st, band(base, inq), od, oh, ow, dd, dh, dw)
          local off = xch(c) + nx + xo
          rb[p * KW + w] = xr:load(buffer.masked(off * EB, ok), RAWV)
        end
      end
      return ra, rb
    end
    local inq, od, oh, ow, ny, nx = position(st, step, j)
    local qok = band(live, inq)
    for p = 0, BK // ROWS - 1 do
      local k = k0 + row0 + p * ROWS
      ra[p] = yr:load(buffer.masked(yel(st, k, ny, od, oh, ow) * EB, band(qok, k:lt(kg))), RAW)
    end
    for p = 0, TB * BC // ROWS - 1 do
      local t = (p * ROWS) // BC                 -- compile time: rows of a pass stay within one tap
      local c = c0 + row0 + (p * ROWS) % BC
      local tok, dd, dh, dw = tap_of(t)
      local ok, xo = ok_x(st, band(band(qok, tok), c:lt(cg)), od, oh, ow, dd, dh, dw)
      rb[p] = xr:load(buffer.masked((xch(c) + nx + xo) * EB, ok), RAW)
    end
    return ra, rb
  end

  -- The 32-bit LDS words of channel e at two consecutive positions (16-bit), from their two 16-byte vectors.
  local function words16(v0, v1)
    local a, b = v0:bitcast("vec<i16,8>"), v1:bitcast("vec<i16,8>")
    return jitkc.shuffle(a, b, {0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15}):bitcast("vec<i32,8>")
  end
  local function asdt(v) return EB == 4 and v or v:bitcast(DT) end

  -- Registers -> LDS buffer at element offset `base`.
  local function store(base, ra, rb)
    local bbase = base + A_ELEMS
    if CL then
      local VT = "vec<" .. DT .. "," .. VEC .. ">"
      -- dy units (kv, qg) and x units (cv, qg, t): tap t's channel rows (matrix) or positions (fma) follow the
      -- previous taps'.
      local function put_units(regs, count, nunits, cvn, dst, isB)
        for p = 0, count - 1 do
          local u = tid + p * THREADS
          local function put()
            local cv, rest = u % cvn, u / cvn
            local qg = rest % QW
            local t = isB and rest / QW or nil
            if FMA then
              local pitch = isB and LDBT or LDAT
              local pos0 = isB and t * BQ + qg * KW or qg * KW
              for w = 0, KW - 1 do
                local v = regs[p * KW + w]
                if v:type() ~= VT then v = v:bitcast(VT) end
                lds:store(dst + (pos0 + w) * pitch + cv * VEC, v, 16)
              end
            elseif EB == 4 then
              local row = isB and t * BC + cv * VEC or cv * VEC
              local v = regs[p]
              for e = 0, VEC - 1 do lds:store(dst + (row + e) * LD + qg, v:extract(e)) end
            else
              local row = isB and t * BC + cv * VEC or cv * VEC
              local wv = words16(regs[p * 2], regs[p * 2 + 1])
              for e = 0, VEC - 1 do ldsW:store(dst / 2 + (row + e) * (LD // 2) + qg, wv:extract(e)) end
            end
          end
          if nunits % THREADS ~= 0 then when(u:lt(nunits), put) else put() end
        end
      end
      put_units(ra, AU, A_UNITS, KVN, base, false)
      put_units(rb, BU, B_UNITS, CVN, bbase, true)
      return
    end
    for p = 0, BK // ROWS - 1 do
      local r = row0 + p * ROWS
      local at = FMA and (j * LDAT + r) or (r * LD + j)
      ldsR:store(base + at, ra[p])
    end
    for p = 0, TB * BC // ROWS - 1 do
      local t = (p * ROWS) // BC
      local cl = row0 + (p * ROWS) % BC
      local at = FMA and ((t * BQ + j) * LDBT + cl) or ((t * BC + cl) * LD + j)
      ldsR:store(bbase + at, rb[p])
    end
  end

  -- Accumulators and the per-step multiply.
  local acc = {}
  local compute
  local lane, wk, wc, ln, ftk, ftc
  if FMA then
    ftc = tid % (BC // TC)
    ftk = tid / (BC // TC)
    for t = 0, TB - 1 do
      acc[t] = {}
      for x = 0, TK - 1 do
        acc[t][x] = {}
        for y = 0, TC - 1 do acc[t][x][y] = jitkc.var("f32", jitkc.const("f32", 0.0)) end
      end
    end
    local AV = TK == 1 and DT or ("vec<" .. DT .. "," .. TK .. ">")
    local BV = TC == 1 and DT or ("vec<" .. DT .. "," .. TC .. ">")
    local function f32of(v, n, e)
      local s = n == 1 and v or v:extract(e)
      return EB == 4 and s or s:cast("f32")
    end
    compute = function(base)
      -- Per position: the thread's tk dy values against each tap's tc x values (taps past the block's last are
      -- computed and not written).
      jitkc.for_(0, BQ, 1, function(q)
        local av = lds:load(base + q * LDAT + ftk * TK, AV, math.min(16, TK * EB))
        local a = {}
        for x = 0, TK - 1 do a[x] = f32of(av, TK, x) end
        for t = 0, TB - 1 do
          local bv = lds:load(base + A_ELEMS + (t * BQ + q) * LDBT + ftc * TC, BV, math.min(16, TC * EB))
          for y = 0, TC - 1 do
            local b = f32of(bv, TC, y)
            for x = 0, TK - 1 do acc[t][x][y]:set(jitkc.fma(a[x], b, acc[t][x][y]:get())) end
          end
        end
      end)
    end
  else
    lane = tid % WAVE
    local wave = jitkc.uniform(tid / WAVE)
    wk = wave % WK
    wc = wave / WK
    ln = A:lanes(A.kind == "mfma" and lane or tid)
    local kb = A:k0(ln)
    local FALIGN = math.min(16, KPL * EB)
    local aBase = (wk * WTK + ln.idx) * LD + kb
    local bBase = A_ELEMS + (wc * WTC + ln.idx) * LD + kb
    for t = 0, TB - 1 do
      acc[t] = {}
      for x = 0, FK - 1 do
        acc[t][x] = {}
        for y = 0, FC - 1 do acc[t][x][y] = jitkc.var(A.acc_type, A:zero_acc()) end
      end
    end
    -- gfx12 16-bit WMMA (k3.alt): every accumulator negated on entry to a step (folded into the step's first WMMA
    -- as the C operand's negate modifier), the dy fragments negated on the steps whose products need it.
    compute = function(base, neg)
      if neg ~= nil then ALT.negate(acc) end
      for kk = 0, KK - 1 do
        local af = {}
        for x = 0, FK - 1 do
          af[x] = lds:load(base + aBase + x * DIM * LD + kk * KA, A.frag_type, FALIGN)
          if neg ~= nil then af[x] = ALT.flip(af[x], neg) end
          af[x] = A:operand(af[x])
        end
        for t = 0, TB - 1 do
          for y = 0, FC - 1 do
            local bf = A:operand(lds:load(base + bBase + (t * BC + y * DIM) * LD + kk * KA, A.frag_type, FALIGN))
            for x = 0, FK - 1 do acc[t][x][y]:set(A:mma(af[x], bf, acc[t][x][y]:get())) end
          end
        end
      end
    end
  end

  -- The steps, double-buffered: step i multiplies buffer i % 2 while step i + 1's loads are in flight, then
  -- stores them into the other buffer; one barrier a step.
  jitkc.if_(begin:lt(fin), function()
    local ra, rb = load(begin, true)
    store(i32(0), ra, rb)
    jitkc.barrier("lds")
    jitkc.for_(begin, fin, 1, function(step)
      local par = (step - begin) & 1
      local nxt = step + 1
      local more = nxt:lt(fin)
      local na, nb = load(nxt, more)
      -- k3.alt: step j (from 0) leaves the accumulators at sign (-1)^(j + 1), so even steps add negated products.
      compute(par * BUF, ALT.on and jitkc.uniform(par):eq(0) or nil)
      jitkc.if_(more, function() store((par ~ 1) * BUF, na, nb) end)
      jitkc.barrier("lds")
    end)
    if ALT.on then
      -- An odd step count leaves every accumulator negated.
      jitkc.if_(jitkc.uniform((fin - begin) & 1):ne(0), function() ALT.negate(acc) end)
    end
  end)

  -- The results: every (tap, k, c) of the block (k3.out: partials, or dw at one split).
  local OUT = jitkc.import("k3.out").writer(E, g, bz)
  for t = 0, TB - 1 do
    local tap = tap0 + t
    when(tapOk[t], function()
      local tb = OUT.tap(tap)
      local function put(k, c, v)
        jitkc.if_(jitkc.and_(k:lt(kg), c:lt(cg)), function() OUT.put(tb, k, c, v) end)
      end
      if FMA then
        for x = 0, TK - 1 do
          for y = 0, TC - 1 do put(k0 + ftk * TK + x, c0 + ftc * TC + y, acc[t][x][y]:get()) end
        end
      else
        for x = 0, FK - 1 do
          for y = 0, FC - 1 do
            local v = acc[t][x][y]:get()
            local c = c0 + wc * WTC + y * DIM + A:c_col(ln)
            for e = 0, A.acc_slots - 1 do
              put(k0 + wk * WTK + x * DIM + A:c_row(ln, e), c, v:extract(e))
            end
          end
        end
      end
    end)
  end
end

return M
