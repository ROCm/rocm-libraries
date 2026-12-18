-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k5.wrw: Winograd backward weights F(3,r), r = 2, 4, 6, 3x3 stride 1 (port of the hip kernel provider's
-- ConvWinogradWrw.h: k5wTransform, k5wGemm, k5wOutput).
--
--   jitkc.import("k5.wrw").run(E)   -- E: the descriptor's params by name, plus E.knob
--
-- dw[k][c][u][v] = sum over (n, h, w) of dy[n][k][h][w] * x[n][c][h + u - ph][w + v - pw]. By the transposition
-- duality of F(r,3) and F(3,r) the matrices are F(r,3)'s:
--   x patch -> B^T d B (stage x), dy tile -> A g A^T (stage dy), dW = G^T M G (stage out), M summed over tiles.
-- Stages (P = (r+2)^2 positions, T = tiles of the batch slice, padded with zero tiles to ldt, a multiple of 64;
-- Op = the GEMM operand type, rounded once after the f32 transform):
--   x     x  -> V[g][p][cg][ldt] (Op)
--   dy    dy -> U[g][p][kg][ldt] (Op)
--   main  part[s][g][p][kg][cg] (f32) = sum over split s's tiles of U V^T; slices after the first add onto
--         the partials (accumulate 1; launch order: deterministic)
--   out   dw = G^T (sum over splits in order) G, reflected for true convolution, taps whose x window is all
--         padding exactly 0; written through dw's strides.
-- The transforms read x and dy through their strides (the original transposes packed channels-last operands in
-- and copies any other layout first). GEMM: a block is BM out channels x BN in channels of one (group, position,
-- split); per step BK tiles of both operands go through 16-byte buffer loads (rows past the block's read 0) into
-- LDS rows [row][BK + one 16-byte unit], then either FMA thread tiles (TM x TN; f32, or v_dot2_f32_f16 on f16
-- operand pairs) or std.mma matrix atoms (16x16; each wave TM x TN atoms). No atomics.

-- v_dot2_f32_f16 of two packed f16 pairs into c, or, where the target has none (gfx1250; std.target has_fdot2), two
-- fp32 FMAs in element order (the original's dot2 fallback, ConvPackedMath.h).
local HAS_DOT2 = jitkc.import("std.target").facts().has_fdot2
local function dot2(a, b, c)
  local x, y = a:bitcast("vec<f16,2>"), b:bitcast("vec<f16,2>")
  if HAS_DOT2 then return jitkc.intrinsic("llvm.amdgcn.fdot2", "f32", x, y, c, false) end
  c = jitkc.fma(x:extract(0):cast("f32"), y:extract(0):cast("f32"), c)
  return jitkc.fma(x:extract(1):cast("f32"), y:extract(1):cast("f32"), c)
end

local M = {}

local I32, I64, F32 = "i32", "i64", "f32"

-- F(r,3)'s data transform (B^T d) per r; r 4 on points 0, 1, -1, 1/2, -2 (the original's accuracy choice),
-- r 6 on Lavin's 0, +-1, +-2, +-1/2.
local function bt(r, d)
  if r == 2 then
    local d0, d1, d2, d3 = d[0], d[1], d[2], d[3]
    return {[0] = d0 - d2, d1 + d2, d2 - d1, d1 - d3}
  end
  if r == 4 then
    local d0, d1, d2, d3, d4, d5 = d[0], d[1], d[2], d[3], d[4], d[5]
    return {[0] = d0 - d1 * 1.5 - d2 * 2.0 + d3 * 1.5 + d4,
            d2 * 0.5 - d1 + d3 * 2.5 + d4,
            d1 - d2 * 2.5 + d3 * 0.5 + d4,
            (d3 - d1) * 2.0 - d2 + d4,
            (d1 - d3) * 0.5 - d2 + d4,
            d1 - d2 * 1.5 - d3 * 2.0 + d4 * 1.5 + d5}
  end
  local d0, d1, d2, d3, d4, d5, d6, d7 = d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
  local a = d2 - d4 * 4.25 + d6
  local b = d1 - d3 * 4.25 + d5
  local c = d2 * 0.25 - d4 * 1.25 + d6
  local e = d1 * 0.5 - d3 * 2.5 + d5 * 2.0
  local f = d2 * 4.0 - d4 * 5.0 + d6
  local h = d1 * 2.0 - d3 * 2.5 + d5 * 0.5
  return {[0] = d0 - d6 + (d4 - d2) * 5.25, a + b, a - b, c + e, c - e, f + h, f - h, d7 - d1 + (d3 - d5) * 5.25}
end

-- dy tile transform A g of one r-vector.
local function dya(r, g)
  if r == 2 then
    local g0, g1 = g[0], g[1]
    return {[0] = g0, g0 + g1, g0 - g1, -g1}
  end
  if r == 4 then
    local g0, g1, g2, g3 = g[0], g[1], g[2], g[3]
    local e, od = g0 + g2, g1 + g3
    return {[0] = g0, e + od, e - od, g0 + g1 * 0.5 + g2 * 0.25 + g3 * 0.125, g0 - g1 * 2.0 + g2 * 4.0 - g3 * 8.0, g3}
  end
  local g0, g1, g2, g3, g4, g5 = g[0], g[1], g[2], g[3], g[4], g[5]
  local e1, o1 = g0 + g2 + g4, g1 + g3 + g5
  local e2, o2 = g0 + g2 * 4.0 + g4 * 16.0, g1 * 2.0 + g3 * 8.0 + g5 * 32.0
  local e3, o3 = g0 + g2 * 0.25 + g4 * 0.0625, g1 * 0.5 + g3 * 0.125 + g5 * 0.03125
  return {[0] = g0, e1 + o1, e1 - o1, e2 + o2, e2 - o2, e3 + o3, e3 - o3, g5}
end

-- dW from the Winograd domain: G^T m of one alpha-vector.
local function gt(r, m)
  if r == 2 then
    local m0, m1, m2, m3 = m[0], m[1], m[2], m[3]
    local s = (m1 + m2) * 0.5
    return {[0] = m0 + s, (m1 - m2) * 0.5, s + m3}
  end
  if r == 4 then
    local m0, m1, m2, m3, m4, m5 = m[0], m[1], m[2], m[3], m[4], m[5]
    local s12, d12 = m1 + m2, m1 - m2
    return {[0] = m0 + d12 * (1.0 / 3.0) - m3 * (16.0 / 15.0) + m4 * (1.0 / 15.0),
            s12 * (1.0 / 3.0) - m3 * (8.0 / 15.0) - m4 * (2.0 / 15.0),
            d12 * (1.0 / 3.0) - m3 * (4.0 / 15.0) + m4 * (4.0 / 15.0) + m5}
  end
  local m0, m1, m2, m3, m4, m5, m6, m7 = m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]
  local s12, d12, s34, d34, s56, d56 = m1 + m2, m1 - m2, m3 + m4, m3 - m4, m5 + m6, m5 - m6
  return {[0] = m0 - s12 * (2.0 / 9.0) + s34 * (1.0 / 90.0) + s56 * (32.0 / 45.0),
          -(d12 * (2.0 / 9.0)) + d34 * (1.0 / 45.0) + d56 * (16.0 / 45.0),
          -(s12 * (2.0 / 9.0)) + s34 * (2.0 / 45.0) + s56 * (8.0 / 45.0) + m7}
end

local function column(list, start, n, step)
  local c = {}
  for i = 0, n - 1 do c[i] = list[start + i * step] end
  return c
end

local function to_f32(v, dt)
  return dt == "f32" and v or v:cast(F32)
end

local function transform_stage(E, isx)
  local knob = E.knob
  local r, DT, OP = knob.r, knob.dtype, knob.optype
  local A = r + 2
  local P = A * A
  local NN = isx and A or r
  local TB, CB = 64, 4
  jitkc.require(jitkc.block_size(0) == 256, "conv_winograd_wrw transforms: 256 lanes")
  local chans = isx and E.C or E.K
  local cg = chans / E.G
  local g = jitkc.block_id(2)
  local tid = jitkc.thread_id(0)
  local t = jitkc.block_id(0) * TB + tid % TB
  local c = jitkc.block_id(1) * CB + tid / TB
  local valid = jitkc.and_(c:lt(cg), t:lt(E.tiles))
  local ts = jitkc.select(valid, t, jitkc.const(I32, 0))
  local tc = ts % E.tw
  local rest = ts / E.tw
  local tr = rest % E.th
  local img = rest / E.th
  local hs, ws = isx and E.H or E.P, isx and E.W or E.Q
  local sn, sc, sh, sw
  if isx then sn, sc, sh, sw = E.x_sn, E.x_sc, E.x_sh, E.x_sw else sn, sc, sh, sw = E.y_sn, E.y_sc, E.y_sp, E.y_sq end
  local src = isx and E.x or E.dy
  local cc = g * cg + jitkc.select(valid, c, jitkc.const(I32, 0))
  local base = img:cast(I64) * sn + cc:cast(I64) * sc
  local h0 = tr * r - (isx and E.pad_h or 0)
  local w0 = tc * r - (isx and E.pad_w or 0)
  local zero = jitkc.const(F32, 0.0)
  local e = {}
  for i = 0, NN - 1 do
    for j = 0, NN - 1 do
      local h, w = h0 + i, w0 + j
      local ok = jitkc.and_(valid, jitkc.and_(jitkc.and_(h:ge(0), h:lt(hs)), jitkc.and_(w:ge(0), w:lt(ws))))
      local off = base + h:cast(I64) * sh + w:cast(I64) * sw
      local v = to_f32(src[jitkc.select(ok, off, jitkc.const(I64, 0))], DT)
      e[i * NN + j] = jitkc.select(ok, v, zero)
    end
  end
  local d = {}
  if isx then
    local tmp = {}
    for j = 0, A - 1 do
      local o = bt(r, column(e, j, A, A))
      for i = 0, A - 1 do tmp[i * A + j] = o[i] end
    end
    for i = 0, A - 1 do
      local o = bt(r, column(tmp, i * A, A, 1))
      for j = 0, A - 1 do d[i * A + j] = o[j] end
    end
  else
    local tmp = {}
    for j = 0, r - 1 do
      local o = dya(r, column(e, j, r, r))
      for i = 0, A - 1 do tmp[i * r + j] = o[i] end
    end
    for i = 0, A - 1 do
      local o = dya(r, column(tmp, i * r, r, 1))
      for j = 0, A - 1 do d[i * A + j] = o[j] end
    end
  end
  local dstp = isx and E.v or E.u
  local ps = cg:cast(I64) * E.ldt:cast(I64)
  jitkc.if_(jitkc.and_(c:lt(cg), t:lt(E.ldt)), function()
    local row = g:cast(I64) * P * ps + c:cast(I64) * E.ldt:cast(I64) + t:cast(I64)
    for p = 0, P - 1 do
      -- Tiles past the slice's (t >= tiles) are zero rows of the padded operand.
      dstp[row + ps * p] = OP == "f32" and d[p] or d[p]:cast(OP)
    end
  end)
end

local function gemm_stage(E)
  local knob = E.knob
  local r, OP = knob.r, knob.optype
  local P = (r + 2) * (r + 2)
  local BM, BN, BK, TM, TN = knob.gemm_bm, knob.gemm_bn, knob.gemm_bk, knob.tm, knob.tn
  local atom = knob.atom
  local OB = OP == "f32" and 4 or 2
  local EV = 16 // OB -- elements per 16-byte unit
  jitkc.require(BK % EV == 0 and 64 % BK == 0, "conv_winograd_wrw gemm: BK")
  -- Rows BK + one 16-byte unit apart, or 8 bytes on the CDNA mfma16 atom (fragments of 4 / 8 bytes a lane): rows an
  -- odd multiple of 8 bytes apart put a read pass's 16 rows on distinct banks, where an odd multiple of 16 bytes maps
  -- two rows to each bank (2-way). The 16-byte stores then keep 8-byte alignment (ds_write2_b64, priced as the
  -- aligned b128 on CDNA).
  local PADB = atom == "mfma16" and 8 or 16
  local LDK = BK + PADB // OB
  local VPR = BK // EV
  local THREADS = jitkc.block_size(0)
  local LA = (BM * VPR + THREADS - 1) // THREADS
  local LB = (BN * VPR + THREADS - 1) // THREADS
  local As = jitkc.lds(OP, BM * LDK, {name = "wa"})
  local Bs = jitkc.lds(OP, BN * LDK, {name = "wb"})
  local kg, cg = E.K / E.G, E.C / E.G
  local nbc = (cg + (BN - 1)) / BN
  local nbk = (kg + (BM - 1)) / BM
  local gps = E.G * P
  local bid = jitkc.block_id(0)
  local bc = bid % nbc
  local rest = bid / nbc
  local bk = rest % nbk
  rest = rest / nbk
  local gp = rest % gps
  local split = rest / gps
  local m0, n0 = bk * BM, bc * BN
  local tBegin = split * E.split_tiles
  local tEnd = jitkc.min(tBegin + E.split_tiles, E.ldt)
  local ldt64 = E.ldt:cast(I64)
  local Ub = E.u:at((gp:cast(I64) * kg:cast(I64) + m0:cast(I64)) * ldt64)
  local Vb = E.v:at((gp:cast(I64) * cg:cast(I64) + n0:cast(I64)) * ldt64)
  local rowsA = jitkc.min(kg - m0, jitkc.const(I32, BM))
  local rowsB = jitkc.min(cg - n0, jitkc.const(I32, BN))
  local ra = jitkc.buffer(Ub, rowsA * E.ldt * OB)
  local rb = jitkc.buffer(Vb, rowsB * E.ldt * OB)
  local tid = jitkc.thread_id(0)
  local OOB = jitkc.const(I32, 0x7fffffff)
  local U4 = "vec<i32,4>"

  local function load(t0)
    local ga, gb = {}, {}
    for q = 0, LA - 1 do
      local e = tid + q * THREADS
      local row, col = e / VPR, (e % VPR) * EV
      local ok = row:lt(rowsA)
      if (BM * VPR) % THREADS ~= 0 then ok = jitkc.and_(ok, e:lt(BM * VPR)) end
      ga[q] = ra:load(jitkc.select(ok, (row * E.ldt + t0 + col) * OB, OOB), U4)
    end
    for q = 0, LB - 1 do
      local e = tid + q * THREADS
      local row, col = e / VPR, (e % VPR) * EV
      local ok = row:lt(rowsB)
      if (BN * VPR) % THREADS ~= 0 then ok = jitkc.and_(ok, e:lt(BN * VPR)) end
      gb[q] = rb:load(jitkc.select(ok, (row * E.ldt + t0 + col) * OB, OOB), U4)
    end
    return ga, gb
  end
  local function when(cond, fn)
    if cond == nil then fn() else jitkc.if_(cond, fn) end
  end
  local VT = "vec<" .. OP .. "," .. EV .. ">"
  local function stash(ga, gb)
    for q = 0, LA - 1 do
      local e = tid + q * THREADS
      when((BM * VPR) % THREADS ~= 0 and e:lt(BM * VPR) or nil, function()
        As:store((e / VPR) * LDK + (e % VPR) * EV, ga[q]:bitcast(VT), PADB)
      end)
    end
    for q = 0, LB - 1 do
      local e = tid + q * THREADS
      when((BN * VPR) % THREADS ~= 0 and e:lt(BN * VPR) or nil, function()
        Bs:store((e / VPR) * LDK + (e % VPR) * EV, gb[q]:bitcast(VT), PADB)
      end)
    end
  end

  local out = E.part:at(((split:cast(I64) * gps:cast(I64) + gp:cast(I64)) * kg:cast(I64)) * cg:cast(I64))
  local acc_on = E.accumulate:ne(0)
  local function put(row, col, v)
    jitkc.if_(jitkc.and_(row:lt(kg), col:lt(cg)), function()
      local o = row * cg + col
      local old = jitkc.if_(acc_on, function() return out[o] end, function() return jitkc.const(F32, 0.0) end)
      out[o] = old + v
    end)
  end

  -- Two-level accumulation for fp32 graphs' F(3,4): each step's BK tiles sum into fresh accumulators that are then
  -- added to the running ones, so a dW element's fp32 chain is BK / KA + steps long instead of the split's tiles.
  -- The chain over the tiles is that form's largest error term: on a 448-tile split an fp32 emulation of the passes
  -- puts the worst element at 3.6e-4 with the single chain, 1.2e-4 with the two levels and 6.5e-5 with exact
  -- accumulation (19x19 layer, N 16). F(3,2) fp32 and the 16-bit graphs keep the single chain (within their bands).
  local TWO_LEVEL = knob.dtype == "f32" and r == 4
  -- The K loop over the split's tiles: registers of the next step loaded during the current one.
  local function kloop(acc0, step_fn)
    local init = {}
    for q = 1, #acc0 do init[q] = acc0[q] end
    local nacc = #acc0
    local ga0, gb0 = load(tBegin)
    for q = 0, LA - 1 do init[#init + 1] = ga0[q] end
    for q = 0, LB - 1 do init[#init + 1] = gb0[q] end
    local fin = {jitkc.for_(tBegin, tEnd, BK, init, function(t0, ...)
      local cur = {...}
      local acc = {}
      for q = 1, nacc do acc[q] = cur[q] end
      local ga, gb = {}, {}
      for q = 0, LA - 1 do ga[q] = cur[nacc + 1 + q] end
      for q = 0, LB - 1 do gb[q] = cur[nacc + LA + 1 + q] end
      jitkc.barrier("lds")
      stash(ga, gb)
      jitkc.barrier("lds")
      -- The next step (past the split's end the rows read are past the operand: out of range or zero tiles).
      local na, nb = load(jitkc.min(t0 + BK, E.ldt - BK))
      if TWO_LEVEL then
        local fresh = {}
        for q = 1, nacc do fresh[q] = acc0[q] end
        local part = step_fn(fresh)
        for q = 1, nacc do acc[q] = acc[q] + part[q] end
      else
        acc = step_fn(acc)
      end
      local nxt = {}
      for q = 1, nacc do nxt[q] = acc[q] end
      for q = 0, LA - 1 do nxt[#nxt + 1] = na[q] end
      for q = 0, LB - 1 do nxt[#nxt + 1] = nb[q] end
      return table.unpack(nxt)
    end)}
    local res = {}
    for q = 1, nacc do res[q] = fin[q] end
    return res
  end

  local zero = jitkc.const(F32, 0.0)
  if atom == "fma" then
    local NX, NY = BN // TN, BM // TM
    jitkc.require(NX * NY == THREADS, "conv_winograd_wrw fma: thread tile")
    local DOT2 = OP == "f16"
    local tx, ty = tid % NX, tid / NX
    local acc0 = {}
    for q = 1, TM * TN do acc0[q] = zero end
    local fin = kloop(acc0, function(acc)
      for kk = 0, BK - 1, EV do
        local av, bv = {}, {}
        for i = 0, TM - 1 do
          av[i] = As:load((ty + i * NY) * LDK + kk, VT, 16):bitcast("vec<i32,4>")
        end
        for j = 0, TN - 1 do
          bv[j] = Bs:load((tx + j * NX) * LDK + kk, VT, 16):bitcast("vec<i32,4>")
        end
        for q = 0, 3 do
          for i = 0, TM - 1 do
            for j = 0, TN - 1 do
              local a, b = av[i]:extract(q), bv[j]:extract(q)
              local x = acc[i * TN + j + 1]
              if DOT2 then
                acc[i * TN + j + 1] = dot2(a, b, x)
              else
                acc[i * TN + j + 1] = jitkc.fma(a:bitcast(F32), b:bitcast(F32), x)
              end
            end
          end
        end
      end
      return acc
    end)
    for i = 0, TM - 1 do
      local row = m0 + ty + i * NY
      for j = 0, TN - 1 do
        put(row, n0 + tx + j * NX, fin[i * TN + j + 1])
      end
    end
    return
  end

  -- Matrix atoms: 16 x 16 x KA; each wave TM x TN atoms over (rows, columns).
  local mma = jitkc.import("std.mma")
  local AT
  if atom == "mfma16" then
    AT = mma.atom{ab = OP, acc = F32, family = "mfma", shape = OP == "f32" and "16x16x4" or "16x16x16"}
  elseif atom == "mfma16k32" then
    AT = mma.atom{ab = OP, acc = F32, family = "mfma", shape = "16x16x32"}
  else
    AT = mma.atom{ab = OP, acc = F32}
  end
  local D = 16
  local KA = AT.k
  jitkc.require(AT.m == D and AT.n == D and BK % KA == 0, "conv_winograd_wrw: a 16 x 16 atom dividing BK")
  local WAVE = AT.wave
  local WN, WM = BN // (D * TN), BM // (D * TM)
  jitkc.require(WN * WM * WAVE == THREADS, "conv_winograd_wrw atom tiling")
  local lane = tid % WAVE
  local wave = jitkc.uniform(tid / WAVE)
  local wm, wn = wave / WN, wave % WN
  local ln = AT:lanes(lane)
  -- Each lane's fragment is one contiguous run of K from AT:k0 on both operands (std.mma): the hardware map on every
  -- family but gfx1250 16-bit, where it is a K permutation A and B share; a_coord / b_coord K would be the hardware
  -- map's there. Rows and columns from the hardware map.
  local arow, ak = select(1, AT:a_coord(ln, 0)), AT:k0(ln)
  local bk0, bcol = AT:k0(ln), select(2, AT:b_coord(ln, 0))
  local KPL = AT.k_per_lane
  local FT = "vec<" .. OP .. "," .. KPL .. ">"
  local FA = math.min(KPL * OB, 16)
  local acc0 = {}
  for q = 1, TM * TN do acc0[q] = AT:zero_acc() end
  local fin = kloop(acc0, function(acc)
    for kk = 0, BK - 1, KA do
      local fa, fb = {}, {}
      for i = 0, TM - 1 do
        local v = KPL == 1 and As[((wm * TM + i) * D + arow) * LDK + kk + ak]
                  or As:load(((wm * TM + i) * D + arow) * LDK + kk + ak, FT, FA)
        fa[i] = AT:operand(v)
      end
      for j = 0, TN - 1 do
        local v = KPL == 1 and Bs[((wn * TN + j) * D + bcol) * LDK + kk + bk0]
                  or Bs:load(((wn * TN + j) * D + bcol) * LDK + kk + bk0, FT, FA)
        fb[j] = AT:operand(v)
      end
      for i = 0, TM - 1 do
        for j = 0, TN - 1 do
          acc[i * TN + j + 1] = AT:mma(fa[i], fb[j], acc[i * TN + j + 1])
        end
      end
    end
    return acc
  end)
  for i = 0, TM - 1 do
    for j = 0, TN - 1 do
      local a = fin[i * TN + j + 1]
      for s = 0, AT.acc_slots - 1 do
        local row, col = AT:c_coord(ln, s)
        local v = AT.acc_slots == 1 and a or a:extract(s)
        put(m0 + (wm * TM + i) * D + row, n0 + (wn * TN + j) * D + col, v)
      end
    end
  end
end

-- Whether filter row (or column) tap u reads any real x.
local function tap_live(u, pad, ein, eout)
  return jitkc.and_((pad * -1 + u + eout - 1):ge(0), (u - pad):lt(ein))
end

local function out_stage(E)
  local knob = E.knob
  local r, DT = knob.r, knob.dtype
  local A = r + 2
  local P = A * A
  local kg, cg = E.K / E.G, E.C / E.G
  local total = kg * cg * E.G
  local B = jitkc.block_size(0)
  local i = jitkc.block_id(0) * B + jitkc.thread_id(0)
  jitkc.if_(i:lt(total), function()
    local c = i % cg
    local gk = i / cg
    local g, k = gk / kg, gk % kg
    local ps = kg:cast(I64) * cg:cast(I64)
    local sstride = E.G:cast(I64) * P * ps
    local base = g:cast(I64) * P * ps + k:cast(I64) * cg:cast(I64) + c:cast(I64)
    local m = {}
    for p = 0, P - 1 do
      local at = base + ps * p
      m[p] = jitkc.for_(1, E.splits, 1, {E.part[at]}, function(sp, s)
        return s + E.part[at + sp:cast(I64) * sstride]
      end)
    end
    local tmp = {}
    for j = 0, A - 1 do
      local o = gt(r, column(m, j, A, A))
      for u = 0, 2 do tmp[u * A + j] = o[u] end
    end
    local o = {}
    for u = 0, 2 do
      local q = gt(r, column(tmp, u * A, A, 1))
      for v = 0, 2 do o[u * 3 + v] = q[v] end
    end
    local flipped = E.flip:ne(0)
    local dbase = gk:cast(I64) * E.w_sk + c:cast(I64) * E.w_sc
    local zero = jitkc.const(F32, 0.0)
    local function at(u, v)
      local gu = jitkc.select(flipped, 2 - u, u):cast(I64)
      local gv = jitkc.select(flipped, 2 - v, v):cast(I64)
      return dbase + gu * E.w_sh + gv * E.w_sw
    end
    local probe = zero
    for u = 0, 2 do
      for v = 0, 2 do
        probe = jitkc.fma(o[u * 3 + v], zero, probe)
        local live = jitkc.and_(tap_live(u, E.pad_h, E.H, E.P), tap_live(v, E.pad_w, E.W, E.Q))
        local val = jitkc.select(live, o[u * 3 + v], zero)
        E.dw[at(jitkc.const(I32, u), jitkc.const(I32, v))] = DT == "f32" and val or val:cast(DT)
      end
    end
    -- PyTorch's NaN / Inf: an infinity or NaN meets the transforms' structural zeros and opposite signs, so a
    -- non-finite dW element is rewritten with the direct sum (rarely taken: probe + o x 0 is NaN once any of the
    -- nine is non-finite). The sum runs over the whole batch (this launch's ni is the graph's N, x and dy at image 0)
    -- and multiplies the padding's zeros, as PyTorch's weight gradient of the padded input does (0 x inf = NaN);
    -- a tap whose window is all padding is the same sum.
    jitkc.if_(jitkc.fcmp("uno", probe, probe), function()
      jitkc.for_(0, 9, 1, function(q)
        local v = o[0]
        for i = 1, 8 do v = jitkc.select(q:eq(i), o[i], v) end
        jitkc.if_(jitkc.fcmp("ueq", jitkc.abs(v), jitkc.const(F32, math.huge)), function()
          local u, w = q / 3, q % 3
          local cc = g * cg + c
          local s = jitkc.for_(0, E.ni, 1, {zero}, function(n, s0)
            return jitkc.for_(0, E.P, 1, {s0}, function(h, s1)
              local hx = h + u - E.pad_h
              local rowOk = jitkc.and_(hx:ge(0), hx:lt(E.H))
              local yrow = n:cast(I64) * E.y_sn + gk:cast(I64) * E.y_sc + h:cast(I64) * E.y_sp
              local xrow = n:cast(I64) * E.x_sn + cc:cast(I64) * E.x_sc + hx:cast(I64) * E.x_sh
              return jitkc.for_(0, E.Q, 1, {s1}, function(j, s2)
                local wx = j + w - E.pad_w
                local ok = jitkc.and_(rowOk, jitkc.and_(wx:ge(0), wx:lt(E.W)))
                local a = to_f32(E.dy[yrow + j:cast(I64) * E.y_sq], DT)
                local b = to_f32(E.x[jitkc.select(ok, xrow + wx:cast(I64) * E.x_sw, jitkc.const(I64, 0))], DT)
                return jitkc.fma(a, jitkc.select(ok, b, zero), s2)
              end)
            end)
          end)
          E.dw[at(u, w)] = DT == "f32" and s or s:cast(DT)
        end)
      end)
    end)
  end)
end

function M.run(E)
  local stage = E.knob.stage
  if stage == "x" then
    transform_stage(E, true)
  elseif stage == "dy" then
    transform_stage(E, false)
  elseif stage == "main" then
    gemm_stage(E)
  elseif stage == "out" then
    out_stage(E)
  else
    jitkc.require(false, "conv_winograd_wrw: no stage " .. tostring(stage))
  end
end

return M
