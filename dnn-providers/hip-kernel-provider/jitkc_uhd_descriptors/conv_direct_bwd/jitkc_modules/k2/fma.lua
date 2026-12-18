-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k2.fma: the CONV_DIRECT FMA micro-tile kernel (port of k2ConvFma, ConvDirectCore.h, hip kernel provider
-- conv branch 59049d015af): the floor on every architecture and the exact-fp32 path on RDNA.
--
-- Each thread owns TM consecutive output pixels of one row and TN consecutive output channels; per
-- (channel, filter row) it reads the TM + S - 1 halo values once and slides them across the S taps. The
-- halo is f32, channel-major in LDS (LDH = HALO + 1 per channel), double-buffered by the shared driver
-- (k2.common.drive: ring sets for 3-D, or re-staged depth taps). Weights come from global in
-- [tap][c][kpad] order (conv_direct_format with ka = 1): buffer loads with the step in the scalar offset on
-- gfx90a, gfx950 and RDNA, flat loads elsewhere. pipe 1 (one depth tap at a time) double-buffers the
-- weights one (channel, filter row) step ahead in registers.

local C = jitkc.import("k2.common")
local buffer = jitkc.import("std.buffer")

local M = {}

local i32 = C.i32

function M.build(P, K)
  -- The FMAs stay scalar: SLP pairs independent ones into v_pk_fma_f32 (gfx90a, gfx942, gfx950), and the pairs'
  -- operand moves raised the 7x7 16-bit tile's VGPR spills from 375 to 522 (gfx90a, gfx950; GAPS DW1-6).
  jitkc.autovectorize(false)
  local T, TO = K.xt, K.dtype
  local SZ = C.bytes(T)
  local KD, R, S = K.kd, K.r, K.s
  local RS = R * S
  local BC, TM, TN, NT, THREADS, VEC = K.bc, K.tm, K.tn, K.nt, K.threads, K.vec
  local RING, PIPE = K.ring, K.pipe
  local LARGE = K.large == 1
  local BN = NT * TN
  local HALO = C.halo_max((THREADS // NT) * TM, R, S)
  local LDH = HALO + 1
  local STAGE = BC * LDH
  local SV = math.min(TN, 16 // SZ)
  local SETS = RING == 1 and KD or 1
  jitkc.require(TN % SV == 0, "k2 fma: TN")
  local RAWW = SV * SZ == 16 and "vec<i32,4>" or SV * SZ == 8 and "vec<i32,2>" or SV * SZ == 4 and "i32" or "i16"
  local VW = SV == 1 and T or ("vec<" .. T .. "," .. SV .. ">")
  local lds = jitkc.lds("f32", 2 * STAGE, {name = "k2fma"})

  local gy = P.kpad / BN
  local b = C.block(P, R, S, gy)
  local n0 = b.col * BN
  local tid = jitkc.thread_id(0)
  local tn = tid % NT
  local tq = tid / NT
  local runs = P.tw / TM
  local ohl = tq / runs
  local owl = (tq - ohl * runs) * TM
  local rowOk = ohl:lt(P.th)
  local aBase = jitkc.select(rowOk, ohl * b.hw + owl, i32(0))

  local ld = C.loader(P, b, tid, {T = T, BC = BC, VEC = VEC, THREADS = THREADS, HALO = HALO, KD = KD,
                                  large = LARGE, run = false})
  local nCh = (P.c + (BC - 1)) / BC
  local tapStride = P.ca * P.kpad
  -- the original's K2_FMA_WBUF: K2_MMA_WBUF's targets and gfx90a (not gfx1250)
  local WBUF = target.name == "gfx950" or target.name == "gfx90a" or target.wmma_layout == "gfx11"
    or target.wmma_layout == "gfx12"
  local wRsrc, wLane, wfp
  if WBUF then
    wRsrc = buffer.resource(P.w, (KD * RS) * tapStride * SZ)
    wLane = (n0 + tn * TN) * SZ
  else
    wfp = n0 + tn * TN
  end
  -- The TN weights of the thread's columns at formatted element `e` (a (tap, channel) row), as f32.
  local function wvals(e)
    local bv = {}
    for q = 0, TN // SV - 1 do
      local raw
      if WBUF then
        raw = wRsrc:load(q == 0 and wLane or (wLane + q * SV * SZ), RAWW, e * SZ):bitcast(VW)
      else
        raw = P.w:at(e):at(wfp):load(q * SV, VW, math.min(16, SV * SZ))
      end
      for v = 0, SV - 1 do
        local x = SV == 1 and raw or raw:extract(v)
        if T ~= "f32" then x = x:cast("f32") end
        bv[q * SV + v] = x
      end
    end
    return bv
  end
  local function wraw(e)
    local r = {}
    for q = 0, TN // SV - 1 do
      if WBUF then
        r[q] = wRsrc:load(q == 0 and wLane or (wLane + q * SV * SZ), RAWW, e * SZ):bitcast(VW)
      else
        r[q] = P.w:at(e):at(wfp):load(q * SV, VW, math.min(16, SV * SZ))
      end
    end
    return r
  end
  local function tof32(r)
    local bv = {}
    for q = 0, TN // SV - 1 do
      for v = 0, SV - 1 do
        local x = SV == 1 and r[q] or r[q]:extract(v)
        if T ~= "f32" then x = x:cast("f32") end
        bv[q * SV + v] = x
      end
    end
    return bv
  end

  local NACC = SETS * TM * TN
  local function aidx(t, i, j) return (t * TM + i) * TN + j + 1 end
  local ZF = jitkc.const("f32", 0.0)

  -- CDNA2+ wave64 (v_pk_fma_f32): column pairs (j, j + 1) as one packed FMA on the broadcast halo value, the
  -- original's SLP-paired v_pk_fma_f32 (two FMAs an issue). Scalar FMAs on 16-bit data become v_fma_mix_f32, one
  -- FMA an issue: twice the VALU slots of the original's main loop. Same products, same order: bitwise unchanged.
  local PK = target.is_cdna and target.wave_size == 64 and target.name ~= "gfx908"
  local function fmaInto(acc, set, av, s, bv)
    for i = 0, TM - 1 do
      local j = 0
      if PK then
        local a2 = jitkc.splat(av[i + s], 2)
        while j + 1 < TN do
          local k = aidx(set, i, j)
          local r = jitkc.fma(a2, jitkc.vec(bv[j], bv[j + 1]), jitkc.vec(acc[k], acc[k + 1]))
          acc[k], acc[k + 1] = r:extract(0), r:extract(1)
          j = j + 2
        end
      end
      while j < TN do
        local k = aidx(set, i, j)
        acc[k] = jitkc.fma(av[i + s], bv[j], acc[k])
        j = j + 1
      end
    end
  end
  -- The halo row of channel c, filter row r: TM + S - 1 values.
  local function arow(stageBase, c, r)
    local av = {}
    for q = 0, TM + S - 2 do
      local off = stageBase + aBase + c * LDH + r * b.hw
      if q ~= 0 then off = off + q end
      av[q] = lds:load(off, "f32")
    end
    return av
  end
  -- Guarded taps: one uniform branch over the set's accumulators.
  local function guarded(acc, set, valid, fn)
    if valid == nil then fn(acc); return end
    local cur = {}
    for i = 0, TM - 1 do for j = 0, TN - 1 do cur[#cur + 1] = acc[aidx(set, i, j)] end end
    local res = {jitkc.if_(valid, function()
      local a2 = {}
      local n = 0
      for i = 0, TM - 1 do for j = 0, TN - 1 do n = n + 1; a2[aidx(set, i, j)] = cur[n] end end
      fn(a2)
      local out = {}
      for i = 0, TM - 1 do for j = 0, TN - 1 do out[#out + 1] = a2[aidx(set, i, j)] end end
      return table.unpack(out)
    end, function() return table.unpack(cur) end)}
    local n = 0
    for i = 0, TM - 1 do for j = 0, TN - 1 do n = n + 1; acc[aidx(set, i, j)] = res[n] end end
  end

  -- chunk: per channel (two a loop iteration, as the original's unroll 2) and filter row, the halo values
  -- once, then every in-plane tap of every live depth entry.
  local function chunk(x, stageBase, cc, dts, act, setOf)
    -- One channel an iteration on CDNA2+ (gfx90a and later), except 3x3: with the original's two (unroll 2) the
    -- schedule holds both channels' R S weight loads at once; the 7x7 16-bit tiles took all 512 VGPRs and 256 AGPRs
    -- and still spilled, and the 1x7 tiles ran at occupancy 2 (gfx942 1x7 layers 0.81-0.95x of the original with
    -- two channels, 0.94-1.06x with one). 3x3 keeps two: there one channel matched the original's registers but ran
    -- 3-7% slower on gfx942. gfx908 (no packed f32 FMA) and wave32 keep two everywhere (gfx1250 too, though its
    -- target row says CDNA: the rule was measured on wave64 CDNA only).
    local ONE = target.is_cdna and target.wave_size == 64 and target.name ~= "gfx908" and not (R == 3 and S == 3)
    local CPI = (BC % 2 == 0 and not ONE) and 2 or 1
    -- The iteration's weight loads ahead of its FMAs (PK targets; 16-bit weights on RDNA), behind a scheduling
    -- fence, where their raw registers fit the original's own footprint on the 3x3 two-channel 16-bit tile (18
    -- vectors, 72 VGPRs): its schedule has them all in flight at the iteration's top. LLVM otherwise issues each
    -- tap's load just before that tap's FMAs and waits on it (one load in flight): on a grid that leaves most CUs
    -- idle (a few blocks over a deep reduction) every tap pays a load latency (0.27x of the original on one such
    -- layer on gfx950, 0.28x on gfx1201). On RDNA the original batches 11-18 16-bit weight loads a wait but waits
    -- on each fp32 load, so fp32 keeps LLVM's order there (ahead, the fp32 3x3 tiles took 121 VGPRs against the
    -- original's 84: 12 waves against 16). gfx1250 (no original measured) keeps LLVM's order.
    local NWS = TN // SV
    local RDNA16 = (target.wmma_layout == "gfx11" or target.wmma_layout == "gfx12") and SZ == 2
    local PRE = (PK or RDNA16) and CPI * RS * #dts * NWS * math.max(1, SV * SZ // 4) <= 72
    -- RDNA staggers them as its original does: the first channel's loads at the top, each later channel's filter
    -- row issued once the previous channel's same row is multiplied. That keeps one channel's raw weights live
    -- (gfx1201 f16 3x3 128x64 t4x8: 111 VGPRs, the original's 110; all 18 at the top take 134 and two waves).
    local STAG = PRE and not PK
    local flat = {}
    for k = 1, NACC do flat[k] = x.acc[k] end
    local res = {jitkc.for_(i32(0), i32(BC), CPI, flat, function(c0, ...)
      local acc = {...}
      -- An opaque copy of the tap stride per iteration: the (r, s) offsets are formed here instead of held
      -- as one loop invariant per tap (LLVM hoists them into live registers otherwise).
      local ts = jitkc.opaque(tapStride, "s")
      local function tapAt(c, r, s, t)
        local tap = dts[t]
        local e = (cc * BC + c) * P.kpad + (r * S + s) * ts
        if type(tap) ~= "number" or tap ~= 0 then e = e + tap * RS * ts end
        return e
      end
      local pre = {}
      local function loadRow(ci, r)
        for s = 0, S - 1 do
          for t = 1, #dts do pre[((ci * R + r) * S + s) * #dts + t] = wraw(tapAt(c0 + ci, r, s, t)) end
        end
      end
      if PRE then
        for ci = 0, STAG and 0 or CPI - 1 do
          for r = 0, R - 1 do loadRow(ci, r) end
        end
        jitkc.intrinsic("llvm.amdgcn.sched.barrier", "void", 0)
      end
      for ci = 0, CPI - 1 do
        local c = c0 + ci
        for r = 0, R - 1 do
          local av = arow(stageBase, c, r)
          for s = 0, S - 1 do
            for t = 1, #dts do
              local w = pre[((ci * R + r) * S + s) * #dts + t]
              guarded(acc, setOf(t), act[t], function(a2)
                fmaInto(a2, setOf(t), av, s, w and tof32(w) or wvals(tapAt(c, r, s, t)))
              end)
            end
          end
          if STAG and ci + 1 < CPI then
            jitkc.intrinsic("llvm.amdgcn.sched.barrier", "void", 0)
            loadRow(ci + 1, r)
            jitkc.intrinsic("llvm.amdgcn.sched.barrier", "void", 0)
          end
        end
      end
      return table.unpack(acc)
    end)}
    for k = 1, NACC do x.acc[k] = res[k] end
  end
  -- chunk1 (pipe 1, one depth tap into set 0): steps (channel, filter row); the next step's S weight
  -- vectors are loaded while the current one is multiplied (two buffers, static parity: an odd R takes two
  -- channels per iteration); the next chunk's halo loads go out after the first step's weights.
  local function chunk1(x, stageBase, cc, pf, tap)
    local CPI = R % 2 == 1 and 2 or 1
    jitkc.require(BC % CPI == 0, "k2 fma: BC")
    local wt = cc * BC * P.kpad
    if type(tap) ~= "number" or tap ~= 0 then wt = wt + tap * RS * tapStride end
    local function loadW(c, r)
      local ts = jitkc.opaque(tapStride, "s")
      local wc = wt + c * P.kpad + (r * S) * ts
      local w = {}
      for s = 0, S - 1 do w[s] = wraw(s == 0 and wc or (wc + s * ts)) end
      return w
    end
    local w0 = loadW(i32(0), 0)
    local regs = pf()
    local flat = {}
    for k = 1, NACC do flat[#flat + 1] = x.acc[k] end
    for s = 0, S - 1 do for q = 0, TN // SV - 1 do flat[#flat + 1] = w0[s][q] end end
    local res = {jitkc.for_(i32(0), i32(BC), CPI, flat, function(c0, ...)
      local l = {...}
      local acc = {}
      for k = 1, NACC do acc[k] = l[k] end
      local wr = {}
      local cur = {}
      local n = NACC
      for s = 0, S - 1 do cur[s] = {}; for q = 0, TN // SV - 1 do n = n + 1; cur[s][q] = l[n] end end
      wr[0] = cur
      for kk = 0, CPI * R - 1 do
        local c = c0 + kk // R
        local r = kk % R
        local kn = kk + 1
        local cn = c0 + kn // R
        local rn = kn % R
        if kn < CPI * R then
          wr[kn % 2] = loadW(cn, rn)
        else
          -- The next iteration's first step (channel c0 + CPI, row 0), only while it is in the chunk (a
          -- uniform branch, as the original's cn < BC).
          local NWS = TN // SV
          local zero = SV == 1 and jitkc.const(T, 0.0) or jitkc.splat(jitkc.const(T, 0.0), SV)
          local got = {jitkc.if_(cn:lt(BC), function()
            local w = loadW(cn, 0)
            local l = {}
            for s = 0, S - 1 do for q = 0, NWS - 1 do l[#l + 1] = w[s][q] end end
            return table.unpack(l)
          end, function()
            local l = {}
            for _ = 1, S * NWS do l[#l + 1] = zero end
            return table.unpack(l)
          end)}
          local w, n2 = {}, 0
          for s = 0, S - 1 do w[s] = {}; for q = 0, NWS - 1 do n2 = n2 + 1; w[s][q] = got[n2] end end
          wr[kn % 2] = w
        end
        local av = arow(stageBase, c, r)
        for s = 0, S - 1 do fmaInto(acc, 0, av, s, tof32(wr[kk % 2][s])) end
      end
      local out = {}
      for k = 1, NACC do out[k] = acc[k] end
      local nxt = wr[(CPI * R) % 2]
      for s = 0, S - 1 do for q = 0, TN // SV - 1 do out[#out + 1] = nxt[s][q] end end
      return table.unpack(out)
    end)}
    for k = 1, NACC do x.acc[k] = res[k] end
    return regs
  end

  -- ---- epilogue: the fused chain on the accumulators, then TO stores ------------------------------
  local hooked = jitkc.hooks()["y"] ~= nil and jitkc.hooks()["y"].requested
  local function store(x, set, od, _)
    local nb = n0 + tn * TN
    for i = 0, TM - 1 do
      local oh = b.oh0 + ohl
      local ow = b.ow0 + owl + i
      if hooked then
        for j = 0, TN - 1 do
          local ok = jitkc.and_(jitkc.and_(rowOk, (nb + j):lt(P.k)), jitkc.and_(oh:lt(P.ho), ow:lt(P.wo)))
          local I64 = function(v) return v:cast("i64") end
          local k = aidx(set, i, j)
          x.acc[k] = jitkc.epilogue("y", x.acc[k], {i0 = jitkc.const("i64", 0), i1 = I64(b.img), i2 = I64(od),
                                                   i3 = I64(oh), i4 = I64(ow), i5 = I64(nb + j)}, ok)
        end
      end
      local ok = jitkc.and_(jitkc.and_(rowOk, oh:lt(P.ho)), jitkc.and_(ow:lt(P.wo), nb:lt(P.k)))
      local vals = {}
      for j = 0, TN - 1 do vals[j] = x.acc[aidx(set, i, j)] end
      jitkc.if_(ok, function()
        local o = (((b.img:cast("i64") * P.dout:cast("i64") + od:cast("i64")) * P.ho:cast("i64") + oh:cast("i64"))
                   * P.wo:cast("i64") + ow:cast("i64")) * P.k:cast("i64") + nb:cast("i64")
        local whole = jitkc.and_((nb + TN):le(P.k), (P.k % SV):eq(0))
        jitkc.if_(whole, function()
          for q = 0, TN // SV - 1 do
            local e = {}
            for v = 0, SV - 1 do
              local y = vals[q * SV + v]
              if TO ~= "f32" then y = y:cast(TO) end
              e[v + 1] = y
            end
            local vec = SV == 1 and e[1] or jitkc.vec(table.unpack(e))
            P.y:store(o + q * SV, vec, math.min(16, SV * C.bytes(TO)))
          end
        end, function()
          for j = 0, TN - 1 do
            jitkc.if_((nb + j):lt(P.k), function()
              local y = vals[j]
              if TO ~= "f32" then y = y:cast(TO) end
              P.y:store(o + j, y)
            end)
          end
        end)
      end)
      for j = 0, TN - 1 do x.acc[aidx(set, i, j)] = ZF end
    end
  end

  local X = {}
  function X.init()
    local x = {acc = {}}
    for k = 1, NACC do x.acc[k] = ZF end
    return x
  end
  function X.pack(x)
    local l = {}
    for k = 1, NACC do l[k] = x.acc[k] end
    return l
  end
  function X.unpack(l)
    local x = {acc = {}}
    for k = 1, NACC do x.acc[k] = l[k] end
    return x
  end
  function X.chunk(x, stageBase, cc, pf, dts, act, setOf, _)
    if PIPE == 1 and #dts == 1 then return chunk1(x, stageBase, cc, pf, dts[1]) end
    local regs = pf()
    chunk(x, stageBase, cc, dts, act, setOf)
    return regs
  end
  function X.commit(stageIdx, regs) ld.store_channels(lds, stageIdx * STAGE, LDH, regs) end
  function X.store(x, set, od, stage) store(x, set, od, stage) end
  C.drive{P = P, b = b, ld = ld, KD = KD, RING = RING, RUN = 0, nCh = nCh, cb = i32(0), BC = BC, SLOT = STAGE,
          NBT = 1, X = X}
end

return M
