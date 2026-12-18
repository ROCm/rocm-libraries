-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k5.wmma: the fused WMMA Winograd F(2,3), gfx11 / gfx12 f16 / bf16 and gfx1250 f16 / bf16 / f32 (port of the hip
-- kernel provider's ConvWinogradWmma.h: k5WmmaFilterTransform, k5WmmaConv, its native gfx1250 K32 / K4 forms included).
--
--   jitkc.import("k5.wmma").run(E)
--
-- stage filter: U[G][16][cgo][cgiPad] (T), cgiPad = ceil(cgi / CC) CC (CC the chunk below), zero-padded channels;
--   one thread per (g, o, i), i fastest.
-- stage main: persistent; item = (group, BK out channels, 32 tiles). WAVES waves a workgroup, each owning 16 / WAVES
--   of the 16 bins; per bin a BK x 32 block of accumulators ((BK / 16) x 2 WMMA tiles). Per 16-channel chunk:
--   U [bin][k][16] staged into LDS (16-byte pieces, loaded one chunk ahead; gfx1250: no U in LDS, each wave loads its
--   A fragments straight from the filter pass's buffer, as the original), V [bin][t 32][CC] double-buffered: a
--   quad of lanes per 4x4 patch and channel pair, the column pass per lane and the row pass through DPP, rounded
--   once to T. M[bin] += U[bin] V[bin]. Epilogue: 32 out channels a pass through LDS, A^T M A to dst.
-- The input is read element by element through its strides (the original's 32-bit packed-NCHW offsets).

local W = jitkc.import("k5.wino")
local MP = jitkc.import("k5.multipass")
local buffer = jitkc.import("std.buffer")
local shuffle = jitkc.import("std.shuffle")
local mma = jitkc.import("std.mma")
local sched = jitkc.import("std.sched")

local M = {}

local I32, I64, F32 = "i32", "i64", "f32"
local OOB = 0x40000000

-- The channel chunk: the atom's K on gfx1250 (32 for 16-bit, the exact-fp32 atom's 4 for f32; the original's
-- native K5Wmma), 16 on gfx11 / gfx12. U rows (and the host's U size) pad the input channels to a multiple of it.
local function chunk(DT)
  if target.wmma_layout == "gfx1250" then return DT == "f32" and 4 or 32 end
  return 16
end
M.chunk = chunk

local function filter_stage(E)
  local knob = E.knob
  local m, dir, DT = knob.m, knob.direction, knob.dtype
  local CC, P = chunk(DT), 16
  local cgi, cgo = E.ci / E.G, E.co / E.G
  local cgiPad = (cgi + (CC - 1)) / CC * CC
  local total = E.G * cgo * cgiPad
  local B = jitkc.block_size(0)
  local idx = jitkc.block_id(0) * B + jitkc.thread_id(0)
  jitkc.if_(idx:lt(total), function()
    local i = idx % cgiPad
    local o = (idx / cgiPad) % cgo
    local g = idx / (cgiPad * cgo)
    local u = W.filter_tile(m, W.gather_filter(E, m, dir, g, o, jitkc.min(i, cgi - 1), i:lt(cgi)))
    local ps = cgo:cast(I64) * cgiPad:cast(I64)
    local base = g:cast(I64) * P * ps + o:cast(I64) * cgiPad:cast(I64) + i:cast(I64)
    for p = 0, P - 1 do
      E.u[base + ps * p] = u[p]:cast(DT)
    end
  end)
end

local function main_stage(E)
  local knob = E.knob
  local DT = knob.dtype
  local A = mma.atom{ab = DT, acc = F32}
  local P, BT, CC = 16, 32, chunk(DT)
  -- gfx1250 (the original's NATIVE): A fragments straight from U in global memory, no U in LDS: two K32 V buffers
  -- and the epilogue's M already take 64 KiB, the original's budget for this kernel.
  local NATIVE = target.wmma_layout == "gfx1250"
  local EB = DT == "f32" and 4 or 2
  local PPR = CC * EB // 16             -- 16-byte U pieces a row (gfx12 2, gfx1250 16-bit 4, f32 1)
  local BK, WAVES = knob.bk, knob.waves
  local THREADS = 32 * WAVES
  local BPW = P // WAVES
  local MT, NT = BK // 16, BT // 16
  jitkc.require(A.wave == 32 and A.m == 16 and A.n == 16 and A.k == CC, "conv_winograd wmma: a wave32 WMMA atom of K " .. CC)
  jitkc.require(jitkc.block_size(0) == THREADS, "conv_winograd wmma: workgroup size")
  local UB, VB = NATIVE and 0 or P * BK * CC, P * BT * CC -- elements
  local LDSD = math.max((UB + 2 * VB) * EB // 4, P * 32 * BT)
  local NUQ = UB * EB // 16 // THREADS
  local EPASS = BK // 32
  local lds = jitkc.lds(I32, LDSD, {name = "wmma"})
  local ldsh = lds:bitcast("ptr<" .. DT .. ",lds>")
  local ldsf = lds:bitcast("ptr<f32,lds>")
  local Vbase = UB -- elements

  local cgi, cgo = E.ci / E.G, E.co / E.G
  local cgiPad = (cgi + (CC - 1)) / CC * CC
  local nKB = (cgo + (BK - 1)) / BK
  local nTB = (E.tiles + (BT - 1)) / BT
  local items = E.G * nKB * nTB
  local nCh = cgiPad / CC
  local sn, sc, sh, sw = E.s_n:trunc(I32), E.s_c:trunc(I32), E.s_h:trunc(I32), E.s_w:trunc(I32)
  local span = (E.ni - 1) * sn + (E.ci - 1) * sc + (E.hi - 1) * sh + (E.wi - 1) * sw + 1
  local rIn = buffer.resource(E.src, span * EB)
  local rU = buffer.resource(E.u, E.G * P * cgo * cgiPad * EB)
  local tid = jitkc.thread_id(0)
  local lane = tid % 32
  local wave = jitkc.uniform(tid / 32)
  local ln = A:lanes(lane)
  -- Fragments are one contiguous run a lane (row / column ln.idx from K A:k0): the hardware map on gfx11 / gfx12,
  -- a K permutation A and B share on gfx1250 16-bit (std.wmma header). Not a_coord(ln, 0): on gfx1250 that is the
  -- hardware map's first K, not the run's.
  local arow, ak = ln.idx, A:k0(ln)
  local bk0, bcol = A:k0(ln), ln.idx
  local KPL = A.k_per_lane
  local FT = "vec<" .. DT .. "," .. KPL .. ">"
  local OOBv = jitkc.const(I32, OOB)
  local zero = jitkc.const(F32, 0.0)

  local function elem(off)
    if EB == 4 then return rIn:load(off, F32) end
    return rIn:load(off, "i16"):bitcast(DT):cast(F32)
  end

  jitkc.for_(jitkc.block_id(0), items, jitkc.num_groups(0), function(item)
    local kb = item % nKB
    local r0 = item / nKB
    local tb = r0 % nTB
    local g = r0 / nTB
    local k0, t0 = kb * BK, tb * BT

    -- U slot q: 16-byte piece e = tid + q THREADS -> row e / PPR (bin = row / BK, k = row % BK), piece e % PPR.
    local UPQ = (THREADS // PPR) // BK
    jitkc.require(NATIVE or (UPQ >= 1 and (THREADS // PPR) % BK == 0), "conv_winograd wmma: U slot layout")
    local uK, uHf, uP0 = (tid / PPR) % BK, tid % PPR, (tid / PPR) / BK
    local uOk = (k0 + uK):lt(cgo)
    local function loadU(ch)
      local off = jitkc.select(uOk, ((((g * P + uP0) * cgo + k0 + uK) * cgiPad + ch * CC) * EB) + uHf * 16, OOBv)
      local r = {}
      for q = 0, NUQ - 1 do
        r[q] = rU:load(off, "vec<i32,4>", (cgo * cgiPad) * (q * UPQ * EB))
      end
      return r
    end
    local function storeU(r)
      for q = 0, NUQ - 1 do
        local e = tid + q * THREADS
        lds:store((e / PPR) * (CC * EB // 4) + (e % PPR) * 4, r[q], 16)
      end
    end

    -- Input transform: a quad of lanes per 4x4 patch and channel pair; the lane's tile is fixed, rounds walk the
    -- channel pairs.
    local QPR = THREADS // 4 // BT
    local j = lane & 3
    local tl = (tid / 4) % BT
    local cp0 = (tid / 4) / BT
    local t = t0 + tl
    local tOk = t:lt(E.tiles)
    local tt = jitkc.select(tOk, t, jitkc.const(I32, 0))
    local twc = tt % E.tw
    local rr = tt / E.tw
    local thc, img = rr % E.th, rr / E.th
    local ih0, iw = thc * 2 - E.ph, twc * 2 - E.pw + j
    local colOk = jitkc.and_(tOk, jitkc.and_(iw:ge(0), iw:lt(E.wi)))
    local vBase = img * sn + g * cgi * sc + ih0 * sh + iw * sw
    local rowOk = {}
    for i = 0, 3 do rowOk[i] = jitkc.and_((ih0 + i):ge(0), (ih0 + i):lt(E.hi)) end
    local sgn = jitkc.select(j:eq(1), jitkc.const(F32, 1.0), jitkc.const(F32, -1.0))
    local function stageV(ch, buf)
      local Vw = (Vbase + buf * VB) * EB // 4 -- dwords
      -- rolled, as the original's unroll 1; an opaque count rather than {unroll = 1}: with the count known the
      -- kernel took about 100 more instructions (NOTES 2026-12-05)
      jitkc.require(QPR >= 1 and (CC // 2) % QPR == 0, "conv_winograd wmma: channel pairs a round")
      local rounds = jitkc.opaque(jitkc.const(I32, CC // 2 // QPR), "s")
      jitkc.for_(0, rounds, 1, function(r)
        local cp = r * QPR + cp0
        local o = {}
        for v = 0, 1 do
          local c = ch * CC + cp * 2 + v
          local ok = jitkc.and_(colOk, c:lt(cgi))
          local d = {}
          for i = 0, 3 do
            local rok = jitkc.and_(ok, rowOk[i])
            d[i] = jitkc.select(rok, elem(jitkc.select(rok, (vBase + c * sc + sh * i) * EB, OOBv)), zero)
          end
          local tc = W.bt(2, d)
          o[v] = {}
          for i = 0, 3 do
            local pv = shuffle.dpp(tc[i], shuffle.DPP.quad_perm(0, 1, 2, 1))
            local qv = shuffle.dpp(tc[i], shuffle.DPP.quad_perm(2, 2, 1, 3))
            o[v][i] = jitkc.fma(sgn, qv, pv)
          end
        end
        for i = 0, 3 do
          if EB == 4 then  -- f32: the channel pair as two dwords
            local at = Vw + ((j + i * 4) * BT + tl) * CC + cp * 2
            lds[at] = o[0][i]:bitcast(I32)
            lds[at + 1] = o[1][i]:bitcast(I32)
          else
            local w = jitkc.vec(o[0][i]:cast(DT), o[1][i]:cast(DT)):bitcast(I32)
            lds[Vw + (((j + i * 4) * BT + tl) * CC) / 2 + cp] = w
          end
        end
      end)
    end

    local zeroAcc = A:zero_acc()
    local acc0 = {}
    for q = 1, BPW * MT * NT do acc0[q] = zeroAcc end
    if not NATIVE then storeU(loadU(jitkc.const(I32, 0))) end
    stageV(jitkc.const(I32, 0), jitkc.const(I32, 0))
    jitkc.barrier("lds")
    local fin = {jitkc.for_(0, nCh, 1, acc0, function(ch, ...)
      local acc = {...}
      local more = (ch + 1):lt(nCh)
      local nu = not NATIVE and loadU(jitkc.min(ch + 1, nCh - 1)) or nil
      local Vs = Vbase + (ch & 1) * VB
      for b = 0, BPW - 1 do
        local bin = wave * BPW + b
        local af, bf = {}, {}
        for mm = 0, MT - 1 do
          if NATIVE then
            -- The lane's run of U row k (out channel), chunk ch, from K A:k0 (the original's W::loadA; rows past
            -- cgo read zero).
            local k = k0 + mm * 16 + arow
            local vo = jitkc.select(k:lt(cgo), (((g * P + bin) * cgo + k) * cgiPad + ch * CC + ak) * EB, OOBv)
            local v
            if KPL * EB > 16 then
              v = jitkc.concat(rU:load(vo, "vec<i32,4>"), rU:load(vo + 16, "vec<i32,4>"))
            else
              v = rU:load(vo, "vec<i32," .. (KPL * EB // 4) .. ">")
            end
            af[mm] = A:operand(v:bitcast(FT))
          else
            af[mm] = A:operand(ldsh:load((bin * BK + mm * 16 + arow) * CC + ak, FT, math.min(16, KPL * EB)))
          end
        end
        for n = 0, NT - 1 do
          bf[n] = A:operand(ldsh:load(Vs + (bin * BT + n * 16 + bcol) * CC + bk0, FT, math.min(16, KPL * EB)))
        end
        for mm = 0, MT - 1 do
          for n = 0, NT - 1 do
            local k = (b * MT + mm) * NT + n + 1
            acc[k] = A:mma(af[mm], bf[n], acc[k])
          end
        end
        sched.fence() -- one bin's fragments live at a time (the original's compiler barrier)
      end
      jitkc.if_(more, function() stageV(ch + 1, (ch + 1) & 1) end)
      jitkc.barrier("lds") -- all WMMAs on U done; V(ch + 1) complete
      if not NATIVE then jitkc.if_(more, function()
        storeU(nu)
        jitkc.barrier("lds")
      end) end
      return table.unpack(acc)
    end)}

    -- Epilogue: per pass, 32 out channels: M[bin][k 32][t 32] f32 in LDS, then A^T M A. Its lane offsets derive from
    -- an opaque copy of the thread id: hoisted out of the item loop they would stay live across the channel loop.
    local etid = jitkc.opaque(tid)
    local eln = A:lanes(etid % 32)
    for e = 0, EPASS - 1 do
      if e > 0 then jitkc.barrier("lds") end
      for b = 0, BPW - 1 do
        for mm = 0, 1 do
          for n = 0, NT - 1 do
            local a = fin[(b * MT + e * 2 + mm) * NT + n + 1]
            for s = 0, A.acc_slots - 1 do
              local rw, cl = A:c_coord(eln, s)
              ldsf[((wave * BPW + b) * 32 + mm * 16 + rw) * BT + n * 16 + cl] = a:extract(s)
            end
          end
        end
      end
      jitkc.barrier("lds")
      for it = 0, (32 * BT) // THREADS - 1 do
        local pi = etid + it * THREADS
        local kk, ttl = pi / BT, pi % BT
        local k, t2 = k0 + e * 32 + kk, t0 + ttl
        jitkc.if_(jitkc.and_(k:lt(cgo), t2:lt(E.tiles)), function()
          local mmv = {}
          for p = 0, P - 1 do mmv[p] = ldsf[(p * 32 + kk) * BT + ttl] end
          local y = W.output_tile(2, mmv)
          local tw2 = t2 % E.tw
          local r1 = t2 / E.tw
          local th2, img2 = r1 % E.th, r1 / E.th
          local outs = {}
          local function at(kx)
            local oh, ow = th2 * 2 + kx.i, tw2 * 2 + kx.j
            return {img = img2, kk = g * cgo + k, oh = oh, ow = ow, ok = jitkc.and_(oh:lt(E.ho), ow:lt(E.wo))}
          end
          for i = 0, 1 do
            for jj = 0, 1 do outs[#outs + 1] = {v = y[i * 2 + jj], key = {i = i, j = jj}, at = at} end
          end
          MP.guard(E, 0, outs, function()
            for i = 0, 1 do
              for jj = 0, 1 do
                local oh, ow = th2 * 2 + i, tw2 * 2 + jj
                jitkc.if_(jitkc.and_(oh:lt(E.ho), ow:lt(E.wo)), function()
                  MP.store_out(E, 0, img2, g * cgo + k, oh, ow, y[i * 2 + jj])
                end)
              end
            end
          end)
        end)
      end
    end
    jitkc.barrier("lds")
  end)
end

-- The filter pass, shared with k5.wreg (the same U layout).
M.filter = filter_stage

function M.run(E)
  local stage = E.knob.stage
  if stage == "filter" then
    filter_stage(E)
  elseif stage == "main" then
    main_stage(E)
  else
    jitkc.require(false, "conv_winograd wmma: no stage " .. tostring(stage))
  end
end

return M
