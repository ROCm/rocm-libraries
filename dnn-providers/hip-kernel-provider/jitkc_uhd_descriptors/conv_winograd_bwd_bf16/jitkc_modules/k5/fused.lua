-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k5.fused: the fused VALU Winograd F(2,3) / F(3,2) (port of the hip kernel provider's ConvWinogradFused.h:
-- k5FusedFilterTransform, k5FusedConv2 with DMA off, the original's build: K5_PIPE 0, K5_HADAMARD_UNROLL 1,
-- K5_LDS_SWIZZLE 0).
--
--   jitkc.import("k5.fused").run(E)   -- E: the descriptor's params by name, plus E.knob, E.epilogue
--
-- stage filter: U as dwords [G][P][ceil(cgi / VW)][cgo]: one f32 (f32 / bf16 paths; bf16 values pre-rounded) or
--   a half2 of two consecutive in-channels (f16 path, odd C zero-padded); one thread per (g, iv, o), o fastest.
-- stage main: one persistent kernel loops over items (group, BK out channels, BT tiles). Per item, over the input
--   channels in chunks of CCV dword-channels (f16: pairs):
--   - the next chunk's input patches and U are loaded (registers) while the current chunk's Hadamard runs, then
--     B^T d B (f32, rounded once to the operand type) goes to the other half of a double-buffered LDS: one barrier
--     a chunk. pf 1 loads two chunks ahead (two register sets).
--   - Hadamard: per bin a BK x BT register-blocked GEMM over the chunk (TM x TN micro-tile a lane), f32 FMA or
--     v_dot2_f32_f16 on channel pairs; the channel loop stays rolled (the original's unroll 1).
--   - QUAD (the 4x4 patch tasks are a quarter of the lanes): lane j of a quad loads and column-transforms column j,
--     the row pass reads the quad's other columns through DPP quad_perm.
--   - epilogue: accumulators through LDS (4 passes of BK / 4 out channels, halved again for 8 x 16 micro-tiles),
--     A^T M A straight to dst.
-- Differences from the original: the input is read through its strides (32-bit byte offsets within the launch's
-- input span, below 2^30 - 2^20 bytes, the original's out-of-range sentinel 2^30 kept), so no layout is staged; the
-- output is written through its strides (k5.multipass store_out).

local W = jitkc.import("k5.wino")
local MP = jitkc.import("k5.multipass")
local buffer = jitkc.import("std.buffer")
local shuffle = jitkc.import("std.shuffle")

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
local OOB = 0x40000000

-- The configuration the descriptor's lets restate (K5F2Cfg).
function M.cfg(knob)
  local c = {}
  c.M = knob.m
  c.DOT2 = knob.dtype == "f16"
  c.VW = c.DOT2 and 2 or 1
  c.A, c.P = 4, 16
  c.BK, c.BT, c.CCV, c.TM, c.TN = knob.bk, knob.bt, knob.ccv, knob.tm, knob.tn
  c.TYN, c.TXN = c.BK // c.TM, c.BT // c.TN
  c.LB = c.TYN * c.TXN
  c.BPW = 64 // c.LB
  c.THREADS = (c.P // c.BPW) * 64
  c.NTASK = c.CCV * c.VW * c.BT
  c.NPS = (c.NTASK + c.THREADS - 1) // c.THREADS
  c.UREG = c.THREADS % (c.BK * c.CCV) == 0 and (c.P * c.CCV * c.BK) % c.THREADS == 0
  c.NU = (c.P * c.CCV * c.BK + c.THREADS - 1) // c.THREADS
  c.BUF = c.P * c.CCV * (c.BK + c.BT)
  c.RPP = (c.TM // 4) * c.TYN
  c.LDM = c.BT + 1
  c.QS = (c.P * c.RPP * c.LDM * 4 > 65536 and (c.TM // 4) % 2 == 0) and 2 or 1
  c.RPPL = c.RPP // c.QS
  c.LDS = math.max(2 * c.BUF, c.P * c.RPPL * c.LDM)
  c.QUAD = c.NTASK * 4 == c.THREADS
  c.UQ = c.UREG and c.THREADS // (c.BK * c.CCV) or 1
  c.PFD = knob.pf + 1
  return c
end

local function round_t(v, dt)
  if dt == "bf16" then return v:cast("bf16"):cast(F32) end
  if dt == "f16" then return v:cast("f16"):cast(F32) end
  return v
end

local function filter_stage(E)
  local knob = E.knob
  local m, dir, DT = knob.m, knob.direction, knob.dtype
  local DOT2 = DT == "f16"
  local VW = DOT2 and 2 or 1
  local P = 16
  local cgi, cgo = E.ci / E.G, E.co / E.G
  local cgiV = (cgi + (VW - 1)) / VW
  local total = E.G * cgiV * cgo
  local B = jitkc.block_size(0)
  local idx = jitkc.block_id(0) * B + jitkc.thread_id(0)
  local U = E.u:bitcast("ptr<i32,global>")
  jitkc.if_(idx:lt(total), function()
    local o = idx % cgo
    local iv = (idx / cgo) % cgiV
    local g = idx / (cgo * cgiV)
    local u = {}
    for vv = 0, VW - 1 do
      local i = iv * VW + vv
      u[vv] = W.filter_tile(m, W.gather_filter(E, m, dir, g, o, jitkc.min(i, cgi - 1), i:lt(cgi)))
    end
    local ps = cgiV:cast(I64) * cgo:cast(I64)
    local base = g:cast(I64) * P * ps + iv:cast(I64) * cgo:cast(I64) + o:cast(I64)
    for p = 0, P - 1 do
      local word
      if DOT2 then
        word = jitkc.vec(u[0][p]:cast("f16"), u[VW - 1][p]:cast("f16")):bitcast(I32)
      else
        word = round_t(u[0][p], DT):bitcast(I32)
      end
      U[base + ps * p] = word
    end
  end)
end

local function main_stage(E)
  local knob = E.knob
  local DT = knob.dtype
  local C = M.cfg(knob)
  local m, dir = C.M, knob.direction
  local mode = W.mode(m, dir)
  local A, P, VW = C.A, C.P, C.VW
  local BK, BT, CCV, TM, TN = C.BK, C.BT, C.CCV, C.TM, C.TN
  local TYN, TXN, LB = C.TYN, C.TXN, C.LB
  local THREADS, NPS, NU, BUF, LDM = C.THREADS, C.NPS, C.NU, C.BUF, C.LDM
  local QUAD, UQ = C.QUAD, C.UQ
  jitkc.require(jitkc.block_size(0) == THREADS, "conv_winograd fused: workgroup size")
  jitkc.require(LB * C.BPW == 64 and P % C.BPW == 0, "conv_winograd fused: wave layout")
  jitkc.require(TM % 4 == 0 and TN % 4 == 0, "conv_winograd fused: 4-runs")
  jitkc.require(C.UREG or not QUAD, "conv_winograd fused: irregular U slots take plain staging")
  if TM * TN > 64 and C.PFD == 2 then
    jitkc.fn_attr("amdgpu-waves-per-eu", "8")
  end
  local EB = DT == "f32" and 4 or 2
  local lds = jitkc.lds(I32, C.LDS, {name = "fused"})
  local ldsh = lds:bitcast("ptr<f16,lds>")
  local ldsf = lds:bitcast("ptr<f32,lds>")

  local cgi, cgo = E.ci / E.G, E.co / E.G
  local cgiV = (cgi + (VW - 1)) / VW
  local nKB = (cgo + (BK - 1)) / BK
  local nTB = (E.tiles + (BT - 1)) / BT
  local items = E.G * nKB * nTB
  local nCh = (cgiV + (CCV - 1)) / CCV
  local phased = mode == 1
  local inH, inW = phased and E.xh or E.hi, phased and E.xw or E.wi
  local inC = phased and (E.ci >> 2) or E.ci
  -- 32-bit element strides of the input (the plan keeps the launch's input span below 2^30 bytes).
  local sn, sc, sh, sw = E.s_n:trunc(I32), E.s_c:trunc(I32), E.s_h:trunc(I32), E.s_w:trunc(I32)
  local span = (E.ni - 1) * sn + (inC - 1) * sc + (inH - 1) * sh + (inW - 1) * sw + 1
  local rIn = buffer.resource(E.src, span * EB)
  local rU = buffer.resource(E.u, E.G * P * cgiV * cgo * 4)
  local tid = jitkc.thread_id(0)
  local bin = tid / LB
  local sub = tid % LB
  local ty, tx = sub / TXN, sub % TXN
  local uKk = tid % BK
  local uCv = (tid / BK) % CCV
  local uP = tid / (BK * CCV)
  local zero = jitkc.const(F32, 0.0)
  local OOBv = jitkc.const(I32, OOB)

  local function elem(off)
    if DT == "f32" then return rIn:load(off, F32) end
    return rIn:load(off, "i16"):bitcast(DT):cast(F32)
  end

  -- PyTorch's NaN / Inf: each item's stores fold into a probe and the wave's flag; the fix-up runs after the loop.
  MP.sticky_begin(E)
  E.exact32 = true                                -- the direct sum's offsets fit 32 bits (the plan)
  jitkc.for_(jitkc.block_id(0), items, jitkc.num_groups(0), function(item)
    local kb = item % nKB
    local r0 = item / nKB
    local tb = r0 % nTB
    local g = r0 / nTB
    local k0, t0 = kb * BK, tb * BT

    -- Patch tasks: e -> (channel cl in the chunk, tile tl), tile fastest.
    local sRow, sCol, sCl = {}, {}, {}
    for s = 0, NPS - 1 do
      local e = QUAD and (tid / 4) or (tid + s * THREADS)
      local cl, tl = e / BT, e % BT
      local t = t0 + tl
      sCl[s] = cl
      local live = t:lt(E.tiles)
      if not QUAD and (C.NTASK % THREADS ~= 0) then live = jitkc.and_(live, e:lt(C.NTASK)) end
      local twc = t % E.tw
      local rr = t / E.tw
      local thc, img = rr % E.th, rr / E.th
      local step = phased and 2 or 1
      local ih0, iw0, chan
      if phased then
        local phase = cl & 3
        ih0 = thc * (2 * m) + (phase >> 1) - E.xph
        iw0 = twc * (2 * m) + (phase & 1) - E.xpw
        chan = g * (cgi >> 2) + (cl >> 2)
      else
        ih0 = thc * m - E.ph
        iw0 = twc * m - E.pw
        chan = g * cgi + cl
      end
      local base = (img * sn + chan * sc + ih0 * sh + iw0 * sw) * EB
      sRow[s], sCol[s] = {}, {}
      for i = 0, A - 1 do
        local h, w = ih0 + step * i, iw0 + step * i
        sRow[s][i] = jitkc.select(jitkc.and_(live, jitkc.and_(h:ge(0), h:lt(inH))), base + sh * (step * i * EB), OOBv)
        sCol[s][i] = jitkc.select(jitkc.and_(w:ge(0), w:lt(inW)), sw * (step * i * EB), OOBv)
      end
    end
    local uKok = (k0 + uKk):lt(cgo)

    -- One chunk's staged input and U in registers: a flat list (raw patch values, then U dwords).
    local function load(ch)
      local vals = {}
      local c0 = ch * (CCV * VW)
      local function coff(s)
        local ok = (c0 + sCl[s]):lt(cgi)
        return jitkc.select(ok, (phased and (c0 >> 2) or c0) * sc * EB, OOBv)
      end
      if QUAD then
        local col = sCol[0][0]
        -- lane j of the quad loads column j.
        local j = tid & 3
        col = jitkc.select(j:eq(0), sCol[0][0], jitkc.select(j:eq(1), sCol[0][1], jitkc.select(j:eq(2), sCol[0][2], sCol[0][3])))
        col = col + coff(0)
        for i = 0, 3 do vals[#vals + 1] = elem(sRow[0][i] + col) end
      else
        for s = 0, NPS - 1 do
          local co = coff(s)
          for i = 0, A - 1 do
            -- Opaque per chunk: keeps the A x A row + column sums from being hoisted out of the chunk loop.
            local row = jitkc.opaque(sRow[s][i] + co)
            for jj = 0, A - 1 do vals[#vals + 1] = elem(row + sCol[s][jj]) end
          end
        end
      end
      if C.UREG then
        local cvg = ch * CCV + uCv
        local uoff = jitkc.select(jitkc.and_(uKok, cvg:lt(cgiV)), (((g * P + uP) * cgiV + cvg) * cgo + k0 + uKk) * 4, OOBv)
        for q = 0, NU - 1 do
          vals[#vals + 1] = rU:load(uoff, I32, (cgiV * cgo) * (q * UQ * 4))
        end
      else
        for q = 0, NU - 1 do
          local sl = tid + q * THREADS
          local sp, scv, skk = sl / (CCV * BK), (sl / BK) % CCV, sl % BK
          local cvg = ch * CCV + scv
          local ok = jitkc.and_(jitkc.and_(sl:lt(P * CCV * BK), (k0 + skk):lt(cgo)), cvg:lt(cgiV))
          vals[#vals + 1] = rU:load(jitkc.select(ok, (((g * P + sp) * cgiV + cvg) * cgo + k0 + skk) * 4, OOBv), I32)
        end
      end
      return vals
    end
    local NV = (QUAD and 4 or NPS * A * A) + NU

    local function store_v(w, cl, o)
      if C.DOT2 then
        ldsh[w * 2 + cl % 2] = o:cast("f16")
      else
        lds[w] = round_t(o, DT):bitcast(I32)
      end
    end

    local function stage(buf, vals)
      local Us = buf * BUF
      local Vs = Us + P * CCV * BK
      local nraw = QUAD and 4 or NPS * A * A
      if C.UREG then
        for q = 0, NU - 1 do
          lds[Us + ((uP + q * UQ) * CCV + uCv) * BK + uKk] = vals[nraw + q + 1]
        end
      else
        for q = 0, NU - 1 do
          local sl = tid + q * THREADS
          local sp, scv, skk = sl / (CCV * BK), (sl / BK) % CCV, sl % BK
          jitkc.if_(sl:lt(P * CCV * BK), function()
            lds[Us + (sp * CCV + scv) * BK + skk] = vals[nraw + q + 1]
          end)
        end
      end
      if QUAD then
        local j = tid & 3
        local e = tid / 4
        local cl, tl = e / BT, e % BT
        local d = {[0] = vals[1], vals[2], vals[3], vals[4]}
        local t = W.bt(2, d) -- column j: B^T over the rows
        -- Row pass, lane j: V[i][j] = t[i][p(j)] + sgn(j) t[i][q(j)], (p, q, sgn) = (0,2,-) (1,2,+) (2,1,-) (1,3,-).
        local sgn = jitkc.select(j:eq(1), jitkc.const(F32, 1.0), jitkc.const(F32, -1.0))
        for i = 0, 3 do
          local pv = shuffle.dpp(t[i], shuffle.DPP.quad_perm(0, 1, 2, 1))
          local qv = shuffle.dpp(t[i], shuffle.DPP.quad_perm(2, 2, 1, 3))
          local o = jitkc.fma(sgn, qv, pv)
          store_v(Vs + ((j + i * 4) * CCV + cl / VW) * BT + tl, cl, o)
        end
        return
      end
      for s = 0, NPS - 1 do
        local e = tid + s * THREADS
        local function body()
          local cl, tl = e / BT, e % BT
          local d = {}
          for q = 0, A * A - 1 do d[q] = vals[s * A * A + q + 1] end
          local v = W.input_tile(m, d)
          for p = 0, P - 1 do
            store_v(Vs + (p * CCV + cl / VW) * BT + tl, cl, v[p])
          end
        end
        if C.NTASK % THREADS == 0 then body() else jitkc.if_(e:lt(C.NTASK), body) end
      end
    end

    local function hadamard(ch, acc0)
      local Ub = (ch & 1) * BUF
      local Vb = Ub + P * CCV * BK
      -- rolled, as the original; an opaque count rather than {unroll = 1}, which was no better (NOTES 2026-12-05)
      local cvN = jitkc.opaque(jitkc.const(I32, CCV), "s")
      return {jitkc.for_(0, cvN, 1, acc0, function(cv, ...)
        local acc = {...}
        local ua = Ub + (bin * CCV + cv) * BK
        local vb = Vb + (bin * CCV + cv) * BT
        local av, bv = {}, {}
        for q = 0, TM // 4 - 1 do
          local x = lds:load(ua + (q * TYN + ty) * 4, "vec<i32,4>", 16)
          for e = 0, 3 do av[q * 4 + e] = x:extract(e) end
        end
        for q = 0, TN // 4 - 1 do
          local x = lds:load(vb + (q * TXN + tx) * 4, "vec<i32,4>", 16)
          for e = 0, 3 do bv[q * 4 + e] = x:extract(e) end
        end
        for i = 0, TM - 1 do
          for j = 0, TN - 1 do
            local k = i * TN + j + 1
            if C.DOT2 then
              acc[k] = dot2(av[i], bv[j], acc[k])
            else
              acc[k] = jitkc.fma(av[i]:bitcast(F32), bv[j]:bitcast(F32), acc[k])
            end
          end
        end
        return table.unpack(acc)
      end)}
    end

    local acc0 = {}
    for q = 1, TM * TN do acc0[q] = zero end
    local first = load(jitkc.const(I32, 0))
    local acc
    if C.PFD == 1 then
      stage(jitkc.const(I32, 0), first)
      jitkc.barrier("lds")
      acc = {jitkc.for_(0, nCh, 1, acc0, function(ch, ...)
        local a = {...}
        local more = (ch + 1):lt(nCh)
        local nxt = {jitkc.if_(more, function() return table.unpack(load(ch + 1)) end, function()
          local z = {}
          for q = 1, NV do z[q] = jitkc.const(q <= NV - NU and F32 or I32, 0) end
          return table.unpack(z)
        end)}
        a = hadamard(ch, a)
        jitkc.if_(more, function() stage((ch + 1) & 1, nxt) end)
        jitkc.barrier("lds")
        return table.unpack(a)
      end)}
    else
      -- Prefetch depth 2: chunk ch + 2 loads while chunk ch's Hadamard runs and chunk ch + 1 stages.
      stage(jitkc.const(I32, 0), first)
      local second = {jitkc.if_(jitkc.const(I32, 1):lt(nCh), function() return table.unpack(load(jitkc.const(I32, 1))) end,
        function()
          local z = {}
          for q = 1, NV do z[q] = jitkc.const(q <= NV - NU and F32 or I32, 0) end
          return table.unpack(z)
        end)}
      jitkc.barrier("lds")
      local init = {}
      for q = 1, #acc0 do init[q] = acc0[q] end
      for q = 1, NV do init[#init + 1] = second[q] end
      local fin = {jitkc.for_(0, nCh, 1, init, function(ch, ...)
        local cur = {...}
        local a, pend = {}, {}
        for q = 1, TM * TN do a[q] = cur[q] end
        for q = 1, NV do pend[q] = cur[TM * TN + q] end
        local nxt = {jitkc.if_((ch + 2):lt(nCh), function() return table.unpack(load(ch + 2)) end, function()
          local z = {}
          for q = 1, NV do z[q] = jitkc.const(q <= NV - NU and F32 or I32, 0) end
          return table.unpack(z)
        end)}
        a = hadamard(ch, a)
        jitkc.if_((ch + 1):lt(nCh), function() stage((ch + 1) & 1, pend) end)
        jitkc.barrier("lds")
        local out = {}
        for q = 1, TM * TN do out[q] = a[q] end
        for q = 1, NV do out[#out + 1] = nxt[q] end
        return table.unpack(out)
      end)}
      acc = {}
      for q = 1, TM * TN do acc[q] = fin[q] end
    end

    -- Epilogue: passes (qp, e) stage out channels k0 + rr 4 + e for every bin, rr over the QS-th part qp of the
    -- micro-tile's row quads.
    local QS, RPPL = C.QS, C.RPPL
    local QN = TM // 4 // QS
    local MM = W.tile(m).M
    MP.sticky_stores(E, function()
      for pe = 0, 4 * QS - 1 do
        local e, qp = pe % 4, pe // 4
        if pe > 0 then jitkc.barrier("lds") end
        for q = 0, TM // 4 - 1 do
          if QS == 1 or q // QN == qp then
            local rr = (q % QN) * TYN + ty
            for j = 0, TN - 1 do
              ldsf[(bin * RPPL + rr) * LDM + ((j // 4) * TXN + tx) * 4 + j % 4] = acc[(q * 4 + e) * TN + j + 1]
            end
          end
        end
        jitkc.barrier("lds")
        local per = (RPPL * BT + THREADS - 1) // THREADS
        for it = 0, per - 1 do
          local pi = tid + it * THREADS
          local rr, tl = pi / BT, pi % BT
          local k = k0 + (rr + qp * QN * TYN) * 4 + e
          local t = t0 + tl
          local ok = jitkc.and_(k:lt(cgo), t:lt(E.tiles))
          if (RPPL * BT) % THREADS ~= 0 then ok = jitkc.and_(ok, pi:lt(RPPL * BT)) end
          jitkc.if_(ok, function()
            local mm = {}
            for p = 0, P - 1 do mm[p] = ldsf[(p * RPPL + rr) * LDM + tl] end
            local y = W.output_tile(m, mm)
            local twc = t % E.tw
            local r1 = t / E.tw
            local thc, img = r1 % E.th, r1 / E.th
            for i = 0, MM - 1 do
              for j = 0, MM - 1 do
                local oh, ow = thc * MM + i, twc * MM + j
                jitkc.if_(jitkc.and_(oh:lt(E.ho), ow:lt(E.wo)), function()
                  MP.store_out(E, mode, img, g * cgo + k, oh, ow, y[i * MM + j])
                end)
              end
            end
          end)
        end
      end
    end)
    jitkc.barrier("lds")
  end)
  -- The fix-up re-walks the lane's outputs: the loop's item order and epilogue mapping, rolled, no LDS.
  local QS, RPPL = C.QS, C.RPPL
  local QN = TM // 4 // QS
  local MM = W.tile(m).M
  local per = (RPPL * BT + THREADS - 1) // THREADS
  MP.sticky_end(E, mode, function(visit)
    local t2 = MP.thread_after(E)
    jitkc.for_(jitkc.block_id(0), items, jitkc.num_groups(0), function(item)
      local kb = item % nKB
      local r0 = item / nKB
      local tb = r0 % nTB
      local g = r0 / nTB
      local k0, t0 = kb * BK, tb * BT
      jitkc.for_(0, 4 * QS, 1, function(pe)
        local e, qp = pe % 4, pe / 4
        jitkc.for_(0, per, 1, function(it)
          local pi = t2 + it * THREADS
          local rr, tl = pi / BT, pi % BT
          local k = k0 + (rr + qp * (QN * TYN)) * 4 + e
          local t = t0 + tl
          local ok = jitkc.and_(k:lt(cgo), t:lt(E.tiles))
          if (RPPL * BT) % THREADS ~= 0 then ok = jitkc.and_(ok, pi:lt(RPPL * BT)) end
          jitkc.if_(ok, function()
            local twc = t % E.tw
            local r1 = t / E.tw
            local thc, img = r1 % E.th, r1 / E.th
            jitkc.for_(0, MM * MM, 1, function(q)
              visit(img, g * cgo + k, thc * MM + q / MM, twc * MM + q % MM)
            end)
          end)
        end)
      end)
    end)
  end)
end

function M.run(E)
  local stage = E.knob.stage
  if stage == "filter" then
    filter_stage(E)
  elseif stage == "main" then
    main_stage(E)
  else
    jitkc.require(false, "conv_winograd fused: no stage " .. tostring(stage))
  end
end

return M
