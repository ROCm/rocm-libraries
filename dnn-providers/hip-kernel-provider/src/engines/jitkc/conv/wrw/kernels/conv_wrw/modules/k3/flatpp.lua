-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.flatpp: conv_wrw's flattened positions as an 8-wave ping-pong (loop 8, flat 2), a port of the hip kernel
-- provider's k3WrwFlatPP (ConvWrwCore.h): gfx942's 32x32x8 atoms, channels-last 16-bit x and dy, one filter tap a
-- block.
--
--   jitkc.import("k3.flatpp").run(E)   -- E: the descriptor's params by name, plus E.knob
--
-- A block owns bk output by bc input channels of group g and one tap; a step is bq consecutive positions of the
-- flattened (n, oz, op, oq) order. Two groups of four waves (the bc / 2 input-channel halves) share one LDS
-- stage; the second group runs a phase behind, so each group's compute phases fall on the other's memory phases:
--   [mem A]     every fragment of the step read into registers;
--   [compute A] the first half of the k-atoms; step j + 1's loads (two steps of loads in flight) packed into
--               32-bit words of two positions;
--   [mem B]     the packed words written into the stage;
--   [compute B] the second half; step j + 3's loads issued.
-- A thread keeps the same two positions of every step: they advance by the step's fixed digits in the (n, oz, op,
-- oq) radix with carries, so the loop divides nothing. Blocks run in XCD order on request. Output (k3.out): the
-- tap's partials, or dw at one split.

local M = {}

local I32 = "i32"
local function band(a, b)
  if a == false or b == false then return false end
  if a == true then return b end
  if b == true then return a end
  return jitkc.and_(a, b)
end

function M.run(E)
  local kn = E.knob
  local buffer = jitkc.import("std.buffer")
  local sched = jitkc.import("std.sched")
  local mma = jitkc.import("std.mma")
  local ring = jitkc.import("k3.ring")

  local DT = kn.dtype
  local EB, VEC, KV = 2, 8, 2                    -- 16-bit elements, 16-byte channel vectors, positions a word
  local TILE = kn.tile
  local BK, BC = TILE // 1000000000, TILE // 1000000 % 1000
  local WK, WC, BQ = TILE // 100000 % 10, TILE // 10000 % 10, TILE % 10000
  local THREADS = jitkc.block_size(0)
  jitkc.require(DT ~= "f32" and kn.atom == "mfma32" and kn.layout == 1 and kn.taps == 1,
                "conv_wrw flat ping-pong: 16-bit channels-last on the 32x32x8 atoms, one tap a block")
  local A = mma.atom{ab = DT, acc = "f32", shape = "32x32x8"}
  local WAVE, DIM, KA, KPL = A.wave, A.m, A.k, A.k_per_lane
  local WTK, WTC = BK // WK, BC // WC
  local FK, FC = WTK // DIM, WTC // DIM
  local KK = BQ // KA
  local QP = BQ // KV                            -- position words a step
  jitkc.require(WK * WC == 8 and WC % 2 == 0 and KK % 2 == 0 and THREADS == WK * WC * WAVE
                and THREADS % QP == 0 and FK * DIM * WK == BK and FC * DIM * WC == BC and FK * FC * KK <= 16,
                "conv_wrw flat ping-pong: two groups of four waves, whole tiles, a step's fragments in registers")
  local A_UNITS, B_UNITS = QP * (BK // VEC), QP * (BC // VEC)
  local AP, BP = (A_UNITS + THREADS - 1) // THREADS, (B_UNITS + THREADS - 1) // THREADS
  local LOADS = (AP + BP) * KV
  local LD = ring.cl_pitch(BQ, EB, KPL * EB)
  local lds = jitkc.lds(DT, (BK + BC) * LD, {name = "k3pp"})
  local ldsW = lds:bitcast("ptr<i32,lds>")
  local function i32(v) return jitkc.const(I32, v) end
  local function when(c, fn)
    if c == true then fn() elseif c ~= false then jitkc.if_(c, fn) end
  end

  local N, C, K, G = E.N, E.C, E.K, E.G
  local D, H, W, Z, P, Q = E.D, E.H, E.W, E.Z, E.P, E.Q
  local T, R, S = E.T, E.R, E.S
  local cg, kg = C / G, K / G
  local taps = T * R * S
  local tid = jitkc.thread_id(0)
  local lane = tid % WAVE
  local wave = jitkc.uniform(tid / WAVE)
  local wk, wc = wave % WK, wave / WK
  local grp = wc / (WC // 2)

  -- The block: (k tile, c tile), (group, tap), split; XCD-contiguous order on request (k1XcdOrder, as k3.generic).
  local bx, by, bz = jitkc.block_id(0), jitkc.block_id(1), jitkc.block_id(2)
  if kn.xcd == 1 then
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
  local g = by / taps
  local tap = by - g * taps
  local ts = tap % S
  local tr = (tap / S) % R
  local tt = tap / (S * R)
  local tD, tH, tW = tt * E.dil_d - E.pad_d, tr * E.dil_h - E.pad_h, ts * E.dil_w - E.pad_w

  local positions = N * Z * P * Q
  local steps = (positions + BQ - 1) / BQ
  local begin = bz * E.sps
  local fin = jitkc.min(begin + E.sps, steps)

  -- Whole tensors as the buffers (applicability: each within 2^31 bytes); element offsets as i32.
  local xs0, xs1, xs2, xs3, xs4 = E.x_sn:trunc(I32), E.x_sc:trunc(I32), E.x_sd:trunc(I32), E.x_sh:trunc(I32),
                                  E.x_sw:trunc(I32)
  local ys0, ys1, ys2, ys3, ys4 = E.y_sn:trunc(I32), E.y_sk:trunc(I32), E.y_sz:trunc(I32), E.y_sp:trunc(I32),
                                  E.y_sq:trunc(I32)
  local function wide(v) return v:cast("i64") end
  local one = jitkc.const("i64", 1)
  local xspan = one + wide(N - 1) * E.x_sn + wide(C - 1) * E.x_sc + wide(D - 1) * E.x_sd + wide(H - 1) * E.x_sh
                + wide(W - 1) * E.x_sw
  local yspan = one + wide(N - 1) * E.y_sn + wide(K - 1) * E.y_sk + wide(Z - 1) * E.y_sz + wide(P - 1) * E.y_sp
                + wide(Q - 1) * E.y_sq
  local XR = buffer.resource(E.x, (xspan * EB):trunc(I32))
  local YR = buffer.resource(E.y, (yspan * EB):trunc(I32))

  -- The thread's units: position word qp of every step (THREADS % QP == 0: the same for each), channel vectors.
  local qp = tid % QP
  local aU, bU = {}, {}
  for p = 0, AP - 1 do
    local u = tid + p * THREADS
    local kv = u / QP
    local k = k0 + kv * VEC
    local live = A_UNITS % THREADS == 0 or u:lt(A_UNITS)
    aU[p] = {ch = (g * kg + k) * ys1, lds = kv * VEC * LD + qp * KV, ok = band(live, k:lt(kg)), live = live}
  end
  for p = 0, BP - 1 do
    local u = tid + p * THREADS
    local cv = u / QP
    local c = c0 + cv * VEC
    local live = B_UNITS % THREADS == 0 or u:lt(B_UNITS)
    bU[p] = {ch = (g * cg + c) * xs1, lds = BK * LD + cv * VEC * LD + qp * KV, ok = band(live, c:lt(cg)),
             live = live}
  end

  -- The thread's positions in the newest issued step: flattened index, output depth, row and column, and their dy
  -- and x element offsets (x at the block's tap). A step adds bq's digits in the (n, oz, op, oq) radix; each carry
  -- adds its correction.
  local dW, dH = i32(BQ) % Q, (i32(BQ) / Q) % P
  local dD, dN = (i32(BQ) / (Q * P)) % Z, i32(BQ) / (Q * P * Z)
  local xsD, xsH, xsW = E.stride_d * xs2, E.stride_h * xs3, E.stride_w * xs4
  local yStep = dN * ys0 + dD * ys2 + dH * ys3 + dW * ys4
  local yCW, yCH, yCD = ys3 - Q * ys4, ys2 - P * ys3, ys0 - Z * ys2
  local xStep = dN * xs0 + dD * xsD + dH * xsH + dW * xsW
  local xCW, xCH, xCD = xsH - Q * xsW, xsD - P * xsH, xs0 - Z * xsD
  local xTap = tD * xs2 + tH * xs3 + tW * xs4
  -- Output positions whose input at this tap lies inside x: [lo, hi) a dimension.
  local function range_of(t, stride, extent, out)
    local lo = jitkc.select(t:lt(0), (i32(0) - t + stride - 1) / stride, i32(0))
    local room = extent - 1 - t
    local hi = jitkc.min(jitkc.select(room:lt(0), i32(0), room / stride + 1), out)
    return jitkc.min(lo, hi), hi
  end
  local dLo, dHi = range_of(tD, E.stride_d, D, Z)
  local hLo, hHi = range_of(tH, E.stride_h, H, P)
  local wLo, wHi = range_of(tW, E.stride_w, W, Q)
  local dQ, dP, dZ = E.divisor("q", Q), E.divisor("p", P), E.divisor("z", Z)
  local pos = {}
  for j = 0, KV - 1 do
    local q = begin * BQ + qp * KV + j
    local r1, w = dQ:divrem(q)
    local r2, h = dP:divrem(r1)
    local n, d = dZ:divrem(r2)
    pos[j] = {q = jitkc.var(I32, q), d = jitkc.var(I32, d), h = jitkc.var(I32, h), w = jitkc.var(I32, w),
              yb = jitkc.var(I32, n * ys0 + d * ys2 + h * ys3 + w * ys4),
              xb = jitkc.var(I32, n * xs0 + d * xsD + h * xsH + w * xsW + xTap)}
  end
  local issued = jitkc.var(I32, begin)        -- the newest issued step
  local function advance()
    for j = 0, KV - 1 do
      local s = pos[j]
      local w = s.w:get() + dW
      local cW = w:lt(Q)
      s.w:set(jitkc.select(cW, w, w - Q))
      local h = s.h:get() + dH + jitkc.select(cW, i32(0), i32(1))
      local cH = h:lt(P)
      s.h:set(jitkc.select(cH, h, h - P))
      local d = s.d:get() + dD + jitkc.select(cH, i32(0), i32(1))
      local cD = d:lt(Z)
      s.d:set(jitkc.select(cD, d, d - Z))
      s.yb:set(s.yb:get() + yStep + jitkc.select(cW, i32(0), yCW) + jitkc.select(cH, i32(0), yCH)
               + jitkc.select(cD, i32(0), yCD))
      s.xb:set(s.xb:get() + xStep + jitkc.select(cW, i32(0), xCW) + jitkc.select(cH, i32(0), xCH)
               + jitkc.select(cD, i32(0), xCD))
      s.q:set(s.q:get() + BQ)
    end
    issued:set(issued:get() + 1)
  end

  -- The newest issued step's loads (past the split's steps: zeros), as raw 16-byte vectors.
  local RAWV = "vec<i32,4>"
  local function issue()
    local live = issued:get():lt(fin)
    local ra, rb = {}, {}
    for j = 0, KV - 1 do
      local s = pos[j]
      local inq = jitkc.and_(live, s.q:get():lt(positions))
      local d, h, w = s.d:get(), s.h:get(), s.w:get()
      local xin = jitkc.and_(inq, jitkc.and_(jitkc.and_((d - dLo):ult(dHi - dLo), (h - hLo):ult(hHi - hLo)),
                                             (w - wLo):ult(wHi - wLo)))
      local yb, xb = s.yb:get(), s.xb:get()
      for p = 0, AP - 1 do
        local e = aU[p]
        ra[p * KV + j] = YR:load(buffer.masked((yb + e.ch) * EB, band(inq, e.ok)), RAWV)
      end
      for p = 0, BP - 1 do
        local e = bU[p]
        rb[p * KV + j] = XR:load(buffer.masked((xb + e.ch) * EB, band(xin, e.ok)), RAWV)
      end
    end
    return ra, rb
  end
  -- Two positions' channel vectors as the 32-bit LDS words of each channel (position 0 low, 1 high).
  local function words(v0, v1)
    local a, b = v0:bitcast("vec<i16,8>"), v1:bitcast("vec<i16,8>")
    return jitkc.shuffle(a, b, {0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15}):bitcast("vec<i32,8>")
  end
  local function write(units, wv)
    for p, e in pairs(units) do
      when(e.live, function()
        for c = 0, VEC - 1 do ldsW:store(e.lds / 2 + c * (LD // 2), wv[p]:extract(c)) end
      end)
    end
  end
  local function pack(ra, rb)
    local wa, wb = {}, {}
    for p = 0, AP - 1 do wa[p] = words(ra[p * KV], ra[p * KV + 1]) end
    for p = 0, BP - 1 do wb[p] = words(rb[p * KV], rb[p * KV + 1]) end
    return wa, wb
  end
  -- A phase boundary: nothing scheduled across it, every wave at it.
  local function phase()
    sched.fence(0)
    jitkc.barrier("lds")
    sched.fence(0)
  end

  -- Register sets of loaded steps, as vars across the loop.
  local function regset(ra, rb)
    local set = {a = {}, b = {}}
    for i, v in pairs(ra) do set.a[i] = jitkc.var(RAWV, v) end
    for i, v in pairs(rb) do set.b[i] = jitkc.var(RAWV, v) end
    return set
  end
  local function fill(set, ra, rb)
    for i, v in pairs(ra) do set.a[i]:set(v) end
    for i, v in pairs(rb) do set.b[i]:set(v) end
  end
  local function take(set)
    local ra, rb = {}, {}
    for i, v in pairs(set.a) do ra[i] = v:get() end
    for i, v in pairs(set.b) do rb[i] = v:get() end
    return ra, rb
  end

  -- Prologue: steps begin and begin + 1 in flight, begin written, begin + 2 issued; group 1 a phase behind.
  local ra0, rb0 = issue()
  advance()
  local ra1, rb1 = issue()
  sched.wait_vm(LOADS)
  local wa0, wb0 = pack(ra0, rb0)
  write(aU, wa0)
  write(bU, wb0)
  advance()
  local ra2, rb2 = issue()
  local sets = {[1] = regset(ra1, rb1), [0] = regset(ra2, rb2)}
  sched.wait_lgkm(0)
  phase()
  jitkc.if_(grp:eq(1), phase)

  -- Accumulators and fragments.
  local acc = {}
  for x = 0, FK - 1 do
    acc[x] = {}
    for y = 0, FC - 1 do acc[x][y] = jitkc.var(A.acc_type, A:zero_acc()) end
  end
  local ln = A:lanes(lane)
  local kb = A:k0(ln)
  local FALIGN = math.min(16, KPL * EB)
  local aBase = (wk * WTK + ln.idx) * LD + kb
  local bBase = BK * LD + (wc * WTC + ln.idx) * LD + kb
  local af, bf = {}, {}
  local function read()
    for kk = 0, KK - 1 do
      af[kk], bf[kk] = {}, {}
      for x = 0, FK - 1 do
        af[kk][x] = A:operand(lds:load(aBase + x * DIM * LD + kk * KA, A.frag_type, FALIGN))
      end
      for y = 0, FC - 1 do
        bf[kk][y] = A:operand(lds:load(bBase + y * DIM * LD + kk * KA, A.frag_type, FALIGN))
      end
    end
  end
  local function multiply(k1, k2)
    sched.prio(1)
    for kk = k1, k2 - 1 do
      for y = 0, FC - 1 do
        for x = 0, FK - 1 do acc[x][y]:set(A:mma(af[kk][x], bf[kk][y], acc[x][y]:get())) end
      end
    end
    sched.prio(0)
  end
  -- Step j: register set J (= (j - begin + 1) % 2) holds step j + 1, packed and written here, and takes step j + 3.
  local function step(J)
    -- [mem A]
    read()
    sched.wait_lgkm(0)
    phase()
    -- [compute A]
    multiply(0, KK // 2)
    sched.wait_vm(LOADS)
    local wa, wb = pack(take(sets[J]))
    sched.wait_lgkm(0)
    phase()
    -- [mem B]
    write(aU, wa)
    write(bU, wb)
    sched.wait_lgkm(0)
    phase()
    -- [compute B]
    multiply(KK // 2, KK)
    advance()
    fill(sets[J], issue())
    phase()
  end
  -- Two steps a pass so the register sets are compile time; a pass's second step only while steps remain.
  local count = jitkc.max(fin - begin, i32(0))
  jitkc.for_(i32(0), (count + 1) / 2, 1, function(pass)
    step(1)
    jitkc.if_((pass * 2 + 1):lt(count), function() step(0) end)
  end)
  jitkc.if_(grp:eq(0), phase)
  sched.wait_vm(0)

  -- The tap's results (k3.out: partials, or dw at one split).
  local OUT = jitkc.import("k3.out").writer(E, g, bz)
  local tb = OUT.tap(tap)
  for x = 0, FK - 1 do
    for y = 0, FC - 1 do
      local v = acc[x][y]:get()
      local c = c0 + wc * WTC + y * DIM + A:c_col(ln)
      for e = 0, A.acc_slots - 1 do
        local k = k0 + wk * WTK + x * DIM + A:c_row(ln, e)
        jitkc.if_(jitkc.and_(k:lt(kg), c:lt(cg)), function() OUT.put(tb, k, c, v:extract(e)) end)
      end
    end
  end
end

return M
