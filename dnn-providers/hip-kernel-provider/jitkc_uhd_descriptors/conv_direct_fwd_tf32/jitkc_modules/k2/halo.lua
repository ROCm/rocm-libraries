-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k2.halo: the CONV_DIRECT halo-tile matrix-core kernel (port of k2ConvMma, ConvDirectCore.h, hip kernel
-- provider conv branch 59049d015af).
--
-- A block owns an output tile: th x tw pixels of each of ds output planes (one image) x BN output channels
-- (run tiles: BM consecutive pixels of a 16-column strip's raster of rows over the planes). WM x WN waves of
-- the atom; a wave owns WTM = BM / WM pixels x WTN = BN / WN channels as FM x FN fragments. For every
-- channel chunk of BC channels the block stages the input halo (th + R - 1) x (tw + S - 1) x BC of one
-- input plane in LDS (pixel-major, LDC per pixel; double-buffered, one barrier per chunk); each in-plane
-- tap (r, s) is a GEMM step whose A rows are the halo shifted by (r, s) and whose B columns are the tap's
-- weights, NQ = (BC / KA) R S steps a chunk.
--
-- 3-D, two modes: ring 1 streams the input planes once through KD rotating accumulator sets (output plane l
-- gets input plane l + t with depth tap t, set l % KD; the plane loop is unrolled by KD so every set index
-- is static); ring 0 keeps one set and re-stages each output plane's KD input planes (L2 hits).
--
-- Weights (bl 0) straight from global in fragment order (conv_direct_format: wf[tap][c / KA][n][c % KA],
-- zero-padded): buffer loads with the step in the scalar offset on gfx950 and RDNA, flat loads elsewhere,
-- prefetched PD steps ahead; the next chunk's halo loads go out after the first step's weights (in-order
-- vmcnt). bl 1 stages each in-plane tap's BN x BC weight tile in LDS (double-buffered, one barrier per tap;
-- format ka = BC). xpf 1 keeps the weight ring across chunks (a chunk starts with its weights in flight)
-- and skips ring sets by scalar branches with the A fragments one step ahead; 16-bit halo rows are padded
-- by 8 bytes. split 1 reduces the block's chunk range [z cps, (z + 1) cps) and writes f32 partials to
-- ws[z]; conv_split_reduce adds them in split order.
--
-- Epilogue: per DIM-row slab, accumulators (the fused chain applied at hook "y") to the wave's LDS strip in
-- the halo stage not holding the next chunk, then 16-byte rows to global. One rounding.

local C = jitkc.import("k2.common")
local buffer = jitkc.import("std.buffer")
local sched = jitkc.import("std.sched")

local M = {}

local i32 = C.i32

local function copy(st)
  local o = {}
  for k, v in pairs(st) do
    if type(v) == "table" then
      local t = {}
      for kk, vv in pairs(v) do t[kk] = vv end
      o[k] = t
    else
      o[k] = v
    end
  end
  return o
end

function M.build(P, K)
  local T, TO = K.xt, K.dtype
  local SZ = C.bytes(T)
  local KD, R, S = K.kd, K.r, K.s
  local RS = R * S
  local BM, BN, BC, WM, WN, VEC = K.bm, K.bn, K.bc, K.wm, K.wn, K.vec
  local RING, BL, SPLIT, XPF, RUN, CF = K.ring, K.bl, K.split, K.xpf, K.run, K.cf
  local LARGE = K.large == 1
  -- CF 1: packed channels-first activations in place (k2.common.loader_cf in, channel-major stores out).
  jitkc.require(CF == 0 or (CF == 1 and SPLIT == 0 and RUN == 0 and BL == 0 and C.bytes(T) == 2),
                "k2: channels-first halo tiles are 16-bit, no split, run or bl")
  jitkc.require(RUN == 0 or (RING == 0 and BL == 0), "k2: run tiles are non-ring, register-path weights")
  local A = C.atom(K.atom, T)
  local WAVE, DIM, KA = A.wave, A.dim, A.ka
  jitkc.require(target.wave_size == WAVE, "k2: atom wave size is not the target's")
  local THREADS = WM * WN * WAVE
  local WTM, WTN = BM // WM, BN // WN
  local FM, FN = WTM // DIM, WTN // DIM
  local TS = SPLIT == 1 and "f32" or TO
  -- gfx12 three-bf16 single-set tiles alternate the accumulation's sign a chunk (DESIGN.md, "gfx12 bf16 WMMA
  -- accumulation"): gfx12's bf16 WMMA rounds C + sum(products) toward -inf, which drifts long three-bf16 chains.
  local ALT = K.math == 1 and target.wmma_layout == "gfx12" and (RING == 0 or KD == 1) and BL == 0 and SPLIT == 0
  local TSB = C.bytes(TS)
  local VO = 16 // TSB
  jitkc.require(WTM % DIM == 0 and WTN % DIM == 0 and BC % KA == 0 and WTN % VO == 0, "k2: tile shape")
  local LDC = BC + ((XPF ~= 0 and SZ == 2 and VEC * SZ == 16) and 4 or 16 // SZ)
  -- CF 1: wide, short tiles (at least 32 columns where the output is): the halo bound is 3/2 of the usual one.
  local HALO = RUN ~= 0 and RUN or (CF ~= 0 and C.halo_max(BM, R, S) * 3 // 2 or C.halo_max(BM, R, S))
  local STAGE = HALO * LDC
  local OLD = WTN + VO
  -- CF 1: the strip is column-major (a channel's DIM pixels contiguous), OLDC per column.
  local OLDC = DIM + VO
  local STRIP = CF ~= 0 and WTN * OLDC or DIM * OLD
  local SETS = RING == 1 and KD or 1
  local STRIPS = (WM * WN * STRIP * TSB + SZ - 1) // SZ
  local SLOT = math.max(STAGE, STRIPS)
  SLOT = (SLOT * SZ + 15) // 16 * 16 // SZ
  local NBT = RING == 1 and KD or 1
  local BLD = BC + 16 // SZ
  local BTILE = BN * BLD
  local BSTAGE = BL == 1 and NBT * BTILE or 0
  local lds = jitkc.lds(T, 2 * SLOT + 2 * BSTAGE, {name = "k2halo"})
  local ldsTS = TS == T and lds or lds:bitcast("ptr<" .. TS .. ",lds>")
  local SLOT_TS = SLOT * SZ // TSB
  local BLS = 2 * SLOT

  -- The block, its lanes and waves.
  local gy = P.kpad / BN
  local b = RUN ~= 0 and C.block_run(P, R, S, BM, gy) or C.block(P, R, S, gy)
  local n0 = b.col * BN
  local tid = jitkc.thread_id(0)
  local lane = tid % WAVE
  local wave = jitkc.uniform(tid / WAVE)
  local wmi, wni = wave % WM, wave / WM
  local kb = A.kbase(lane)
  local tilePix = RUN ~= 0 and i32(BM) or P.th * P.tw
  local ld
  if CF ~= 0 then
    ld = C.loader_cf(P, b, tid, {T = T, BC = BC, THREADS = THREADS, BM = BM, R = R, S = S, large = LARGE})
  else
    ld = C.loader(P, b, tid, {T = T, BC = BC, VEC = VEC, THREADS = THREADS, HALO = HALO, KD = KD,
                              large = LARGE, run = RUN ~= 0})
  end
  local nChAll = (P.c + (BC - 1)) / BC
  local cb = SPLIT == 1 and jitkc.block_id(2) * P.cps or i32(0)
  local nChL = SPLIT == 1 and jitkc.min(nChAll - cb, P.cps) or nChAll

  -- Each lane's fragment rows: halo pixel of tap (0, 0), times LDC, plus its k base.
  local aOff = {}
  for i = 0, FM - 1 do
    local m = wmi * WTM + (i * DIM) + lane % DIM
    if RUN ~= 0 then
      local q = b.c0 + m
      local row = q / b.ws
      aOff[i] = (row * b.hw + q - row * b.ws) * LDC + kb
    else
      local ohl = m / P.tw
      local owl = m - ohl * P.tw
      aOff[i] = jitkc.select(m:lt(tilePix), ohl * b.hw + owl, i32(0)) * LDC + kb
    end
  end
  local rowStep = b.hw * LDC
  local AAL = math.min(A.frag_bytes, C.align_of(LDC * SZ), 16)
  local function loadA(stageBase, i, r, s, kk)
    local off = stageBase + aOff[i] + r * rowStep
    local imm = s * LDC + kk
    if imm ~= 0 then off = off + imm end
    return lds:load(off, A.frag, AAL)
  end

  -- Weights. bl 0: fragment order with ka = KA, tapStride elements per tap.
  local tapStride = P.ca * P.kpad * KA
  -- the original's K2_MMA_WBUF: gfx950 and gfx11 / gfx12 WMMA (not gfx1250, whose native kernels keep flat loads)
  local WBUF = target.name == "gfx950" or target.wmma_layout == "gfx11" or target.wmma_layout == "gfx12"
  local bCol, bByte, wRsrc = {}, {}, nil
  for j = 0, FN - 1 do
    bCol[j] = (n0 + wni * WTN + j * DIM + lane % DIM) * KA + kb
    bByte[j] = bCol[j] * SZ
  end
  local FB = A.frag_bytes
  local RAW = FB == 16 and "vec<i32,4>" or FB == 8 and "vec<i32,2>" or FB == 4 and "i32" or FB == 2 and "i16"
    or "vec<i32,4>"
  if WBUF and BL == 0 then
    wRsrc = buffer.resource(P.w, (KD * RS) * tapStride * SZ)
  end
  local function fragLoadW(j, elemOff)
    if wRsrc then
      local so = elemOff * SZ
      if FB <= 16 then
        return wRsrc:load(bByte[j], RAW, so):bitcast(A.frag)
      end
      local parts = {}
      for p = 0, FB // 16 - 1 do
        parts[p + 1] = wRsrc:load(bByte[j] + 16 * p, "vec<i32,4>", so)
      end
      local v = parts[1]
      for p = 2, #parts do v = jitkc.concat(v, parts[p]) end
      return v:bitcast(A.frag)
    end
    -- Flat: the step's wave-uniform pointer, then the lane's column of fragment 0, then fragment j's constant
    -- j DIM KA elements as its own index. Kept apart, each index is sign-extended on its own and the constant
    -- folds into the load's byte offset; one i32 sum (elemOff + bCol[j]) costs an add, a sign extension and a
    -- 64-bit address add per load.
    return P.w:at(elemOff):at(bCol[0]):load(j * DIM * KA, A.frag, math.min(FB, 16))
  end
  -- The fragments of step q (k-step, in-plane tap) of chunk ccx for each depth entry of dts.
  -- The tap stride of the current chunk: an opaque (SGPR) copy taken once per chunk, so the step offsets
  -- rs * tapStride are formed per chunk instead of one loop invariant per (tap, column) held across the
  -- kernel (LLVM hoists them, with the lane's column, into live registers otherwise).
  local curTS = tapStride
  local function loadB(ccx, dts, q)
    local kk, rs = q // RS, q % RS
    local wq = ((cb + ccx) * (BC // KA) + kk) * P.kpad * KA
    if rs ~= 0 then wq = wq + rs * curTS end
    local bf = {}
    for t = 1, #dts do
      local tap = dts[t].tap
      local off = wq
      if type(tap) ~= "number" or tap ~= 0 then off = off + tap * RS * curTS end
      -- Flat path, a device depth tap (ring 0): the step's offset as an opaque SGPR value. LLVM otherwise forms
      -- one 64-bit pointer per (tap, prefetched step) ahead of time, and the 3x3x3 fp32 tiles spill SGPRs.
      if not wRsrc and type(tap) ~= "number" then off = jitkc.opaque(off, "s", false) end
      bf[t] = {}
      for j = 0, FN - 1 do bf[t][j] = fragLoadW(j, off) end
    end
    return bf
  end

  -- Accumulators: acc[set][i][j] flattened.
  local NACC = SETS * FM * FN
  local function aidx(t, i, j) return (t * FM + i) * FN + j + 1 end
  local ZERO = A.zero()

  -- One step's MMAs of depth entry t into its set; a device `valid` runs them under a uniform branch.
  local function mmaInto(st, set, valid, af, bf)
    local function run(acc)
      for i = 0, FM - 1 do
        for j = 0, FN - 1 do
          local k = aidx(set, i, j)
          acc[k] = A.mma(af[i], bf[j], acc[k])
        end
      end
    end
    if valid == nil then
      run(st.acc)
      return
    end
    local cur = {}
    for i = 0, FM - 1 do for j = 0, FN - 1 do cur[#cur + 1] = st.acc[aidx(set, i, j)] end end
    local res = {jitkc.if_(valid, function()
      local acc = {}
      local n = 0
      for i = 0, FM - 1 do for j = 0, FN - 1 do n = n + 1; acc[aidx(set, i, j)] = cur[n] end end
      run(acc)
      local out = {}
      for i = 0, FM - 1 do for j = 0, FN - 1 do out[#out + 1] = acc[aidx(set, i, j)] end end
      return table.unpack(out)
    end, function() return table.unpack(cur) end)}
    local n = 0
    for i = 0, FM - 1 do for j = 0, FN - 1 do n = n + 1; st.acc[aidx(set, i, j)] = res[n] end end
  end

  -- ---- chunk forms ------------------------------------------------------------------------------
  local NQ = (BC // KA) * RS
  local FV = (FB + 3) // 4

  -- bl 0, xpf 0: weights PD steps ahead within the chunk.
  -- Each step is its own scheduling region (sched.fence at its top): its weight loads for step q + PD, its A
  -- reads, its MMAs. Left to itself, LLVM's machine scheduler moved the loads across steps: on the 2-D 128x128
  -- mfma32x16 tile its memory-op clustering pulled the next k-step's A reads up beside the current ones (206
  -- VGPRs, occupancy 2; the original 168, 3), and on the fp32 3x3x3 tile its high-pressure reschedule stage
  -- sank each weight load to its MMAs (one step in flight, a vmcnt(0) or (1) wait on every step; the original
  -- keeps 6-7 steps in flight). With the fence the weights stay PD steps ahead as written, and the A reads
  -- of a step go out at the step, as in the original's schedule.
  -- Dword A fragments (fp32 atoms): a tap's k-step pair (kk even, kk + 1; steps RS apart) is read at the
  -- first of the two, so the pair merges into one ds_read2_b32 (a fence between them would keep them apart),
  -- as in the original. Wider fragments pair across a step's fragment rows instead, within the step.
  local PAIR = FB == 4 and BC // KA >= 2
  -- PD from the original's ~16-VGPR budget, but at least two steps on the wave64 MFMA atoms (CDNA). The fence
  -- holds the loads exactly PD steps ahead; the original, unfenced, has its PD 1 loads hoisted by LLVM to the end
  -- of the step before, so they run two steps ahead. With PD 1 the port waited vmcnt(0) on every
  -- step of the gfx950 3x3x3 128x128 mfma16x32 tile (16 B fragments, FN 4: 0.71x the original, same config);
  -- PD 2 gives the original's vmcnt(7..4) countdown at its 162 VGPRs. RDNA keeps the budget's PD (no evidence).
  local PDMIN = A.wave == 64 and 2 or 1
  local function chunk(st, stageBase, ccx, pf, dts, setOf)
    curTS = jitkc.opaque(tapStride, "s")
    local NB = #dts
    local PD = math.max(PDMIN, math.min(4, 16 // (NB * FN * FV)))
    local Bq = {}
    local regs
    for q = 0, math.min(PD, NQ) - 1 do
      Bq[q] = loadB(ccx, dts, q)
      if q == 0 then regs = pf() end
    end
    local Aq = {}
    local function needA(q)
      if Aq[q] then return end
      local kk, rs = q // RS, q % RS
      local r, s = rs // S, rs % S
      local pair = PAIR and kk % 2 == 0 and q + RS < NQ
      Aq[q] = {}
      if pair then Aq[q + RS] = {} end
      for i = 0, FM - 1 do
        Aq[q][i] = loadA(stageBase, i, r, s, kk * KA)
        if pair then Aq[q + RS][i] = loadA(stageBase, i, r, s, (kk + 1) * KA) end
      end
    end
    for q = 0, NQ - 1 do
      sched.fence()
      if q + PD < NQ then Bq[q + PD] = loadB(ccx, dts, q + PD) end
      needA(q)
      for t = 1, NB do mmaInto(st, setOf(t), dts[t].valid, Aq[q], Bq[q][t]) end
      Bq[q], Aq[q] = nil, nil
    end
    return regs
  end

  -- xpf 1: the weight ring persists across chunks: a chunk's last PD steps load the next chunk's first PD
  -- steps (PD + 1 divides NQ, so slots line up). st.pre: the ring holds this chunk's first steps.
  local NBX = RING == 1 and KD or 1
  local PDX = 0
  if XPF == 1 then
    local PDB = math.max(1, math.min(8, 32 // (NBX * FN * FV)))
    for d = PDB, 1, -1 do
      if NQ % (d + 1) == 0 then PDX = d; break end
    end
    jitkc.require(PDX >= 1, "k2: cross-chunk prefetch needs a ring size dividing the chunk's steps")
  end
  local NXR = PDX * NBX * FN
  local function flatB(Bq, from)
    local l = {}
    for q = from, from + PDX - 1 do
      for t = 1, NBX do for j = 0, FN - 1 do l[#l + 1] = Bq[q][t][j] end end
    end
    return l
  end
  local function nestB(l)
    local Bq, n = {}, 0
    for q = 0, PDX - 1 do
      Bq[q] = {}
      for t = 1, NBX do
        Bq[q][t] = {}
        for j = 0, FN - 1 do n = n + 1; Bq[q][t][j] = l[n] end
      end
    end
    return Bq
  end
  local function chunkX(st, stageBase, ccx, pf, dts, setOf, nx)
    curTS = jitkc.opaque(tapStride, "s")
    local NB = #dts
    local tn, cn, more = nx()
    local dtn = {}
    for t = 1, NB do dtn[t] = {tap = RING == 1 and (t - 1) or tn} end
    local function loadBq(q)
      if q < NQ then return loadB(ccx, dts, q) end
      return loadB(cn, dtn, q - NQ)
    end
    local carried = st.xr
    local fresh = {jitkc.if_(st.pre:eq(0), function()
      local Bf = {}
      for q = 0, PDX - 1 do Bf[q] = loadBq(q) end
      return table.unpack(flatB(Bf, 0))
    end, function() return table.unpack(carried) end)}
    local Bq = nestB(fresh)
    local regs = pf()
    st.pre = jitkc.select(more, i32(1), i32(0))
    if NB > 1 then
      local afb = {}
      local function loadAq(q)
        local kk, rs = q // RS, q % RS
        local r, s = rs // S, rs % S
        local af = {}
        for i = 0, FM - 1 do af[i] = loadA(stageBase, i, r, s, kk * KA) end
        return af
      end
      afb[0] = loadAq(0)
      for q = 0, NQ - 1 do
        Bq[q + PDX] = loadBq(q + PDX)
        if q + 1 < NQ then afb[q + 1] = loadAq(q + 1) end
        for t = 1, NB do mmaInto(st, setOf(t), dts[t].valid, afb[q], Bq[q][t]) end
        afb[q], Bq[q] = nil, nil
      end
    else
      for q = 0, NQ - 1 do
        Bq[q + PDX] = loadBq(q + PDX)
        local kk, rs = q // RS, q % RS
        local r, s = rs // S, rs % S
        local af = {}
        for i = 0, FM - 1 do af[i] = loadA(stageBase, i, r, s, kk * KA) end
        mmaInto(st, setOf(1), dts[1].valid, af, Bq[q][1])
        Bq[q] = nil
      end
    end
    st.xr = flatB(Bq, NQ)
    return regs
  end

  -- bl 1: per in-plane tap the block stages the tap's BN x BC weight tile (one per depth entry) in LDS,
  -- double-buffered across taps, one barrier per tap. Weights formatted with ka = BC.
  local VB = 16 // SZ
  local LOADS = BL == 1 and (BN * BC) // (VB * THREADS) or 1
  jitkc.require(BL == 0 or (BN * BC) % (VB * THREADS) == 0, "k2: weight tile loads")
  local VBT = "vec<" .. T .. "," .. VB .. ">"
  local function loadBT(dts, rs, c)
    local rb = {}
    for t = 1, #dts do
      local tap = dts[t]
      local src = (((tap * RS + rs) * P.ca + cb + c) * P.kpad + n0) * BC
      for l = 0, LOADS - 1 do
        rb[#rb + 1] = P.w:load(src + (l * THREADS + tid) * VB, VBT, 16)
      end
    end
    return rb
  end
  local function zeroBT(n)
    local z = jitkc.splat(jitkc.const(T, 0.0), VB)
    local rb = {}
    for k = 1, n * LOADS do rb[k] = z end
    return rb
  end
  local function commitBT(bst, rb, n)
    local k = 0
    for t = 0, n - 1 do
      for l = 0, LOADS - 1 do
        k = k + 1
        local idx = (l * THREADS + tid) * VB
        lds:store(BLS + bst * BSTAGE + t * BTILE + (idx / BC) * BLD + idx % BC, rb[k], 16)
      end
    end
  end
  local bRow = {}
  for j = 0, FN - 1 do bRow[j] = (wni * WTN + j * DIM + lane % DIM) * BLD + kb end
  local BAL = math.min(FB, 16)
  -- dts: depth taps (jkl or device) of the NBT tiles; act[t]: device validity or nil.
  local function chunkL(st, stageBase, cc, pf, nx, dts, act, setOf)
    local regs
    for rs = 0, RS - 1 do
      if rs > 0 then jitkc.barrier("lds") end
      local rb, next
      if rs + 1 < RS then
        rb = loadBT(dts, rs + 1, cc)
      else
        local tn, cn, nmore = nx()
        local dn = {}
        for t = 1, NBT do dn[t] = RING == 1 and (t - 1) or tn end
        rb = {jitkc.if_(nmore, function() return table.unpack(loadBT(dn, 0, cn)) end,
                        function() return table.unpack(zeroBT(NBT)) end)}
        next = nmore
      end
      if rs == 0 then regs = pf() end
      local r, s = rs // S, rs % S
      local bt = BLS + st.bstage * BSTAGE
      for kk = 0, BC - 1, KA do
        local af = {}
        for i = 0, FM - 1 do af[i] = loadA(stageBase, i, r, s, kk) end
        for t = 1, NBT do
          local bf = {}
          for j = 0, FN - 1 do bf[j] = lds:load(bt + (t - 1) * BTILE + bRow[j] + kk, A.frag, BAL) end
          mmaInto(st, setOf(t), act[t], af, bf)
        end
      end
      local nb = 1 - st.bstage
      if next == nil then
        commitBT(nb, rb, NBT)
      else
        jitkc.if_(next, function() commitBT(nb, rb, NBT) end)
      end
      st.bstage = nb
    end
    return regs
  end

  -- ---- epilogue ---------------------------------------------------------------------------------
  local outElems = (P.n * P.dout * P.ho * P.wo):cast("i64") * P.k:cast("i64")
  local out = SPLIT == 1 and P.ws:at(jitkc.block_id(2):cast("i64") * outElems) or P.y
  local RV = WTN // VO
  local TOT = DIM * RV
  local IT = (TOT + WAVE - 1) // WAVE
  local VTS = "vec<" .. TS .. "," .. VO .. ">"
  local hooked = SPLIT == 0 and jitkc.hooks()["y"] ~= nil and jitkc.hooks()["y"].requested
  -- Pixel m of the tile (device) -> plane, row, column, and whether it is an output pixel.
  -- The sizes the epilogue's bounds tests read, as opaque (SGPR) copies taken at each store: the tests do not
  -- depend on the output plane, and LLVM otherwise hoists every (fragment, pass) lane mask out of the plane
  -- loop into SGPR pairs held for the whole kernel (spilled to VGPR lanes on the 3-D tap-order tiles).
  local Z
  local function sizes()
    local o = function(v) return jitkc.opaque(v, "s") end
    Z = {tw = o(P.tw), th = o(P.th), ho = o(P.ho), wo = o(P.wo), k = o(P.k), dout = o(P.dout),
         tilePix = RUN ~= 0 and i32(BM) or o(tilePix)}
  end
  local function pixelOf(m, od)
    if RUN ~= 0 then
      local q = b.c0 + m
      local row = q / b.ws
      local vr = b.r0 + row
      local odp = vr / Z.th
      return odp, vr - odp * Z.th, b.sx + q - row * b.ws, odp:lt(Z.dout)
    end
    local ohl = m / Z.tw
    local owl = m - ohl * Z.tw
    return od, b.oh0 + ohl, b.ow0 + owl, nil
  end
  -- CF 1, channel-major: runs of VO pixels of one channel (consecutive output columns of one row) as one 16-byte
  -- store where they are whole and aligned, else elements.
  local CRUNS = DIM // VO
  local CTOT = WTN * CRUNS
  local CIT = (CTOT + WAVE - 1) // WAVE
  local function cfOut(base, i, od)
    -- The lane goes through an opaque copy per slab: its addressing is the same in every slab, and shared
    -- across them it stays live beside the slabs' accumulators still to store (tens of VGPRs at the peak).
    local ln = jitkc.opaque(lane)
    for it = 0, CIT - 1 do
      local v = ln + it * WAVE
      local col = v / CRUNS
      local rr = (v - col * CRUNS) * VO
      local m = wmi * WTM + i * DIM + rr
      local nn = n0 + wni * WTN + col
      local ok = jitkc.and_(m:lt(Z.tilePix), nn:lt(Z.k))
      if CTOT % WAVE ~= 0 then ok = jitkc.and_(ok, v:lt(CTOT)) end
      jitkc.if_(ok, function()
        local src = base + col * OLDC + rr
        local ohl = m / Z.tw
        local owl = m - ohl * Z.tw
        local oh, ow = b.oh0 + ohl, b.ow0 + owl
        local chan = (b.img:cast("i64") * P.k:cast("i64") + nn:cast("i64")) * P.dout:cast("i64") + od:cast("i64")
        local o = (chan * P.ho:cast("i64") + oh:cast("i64")) * P.wo:cast("i64") + ow:cast("i64")
        local whole = jitkc.and_(jitkc.and_((owl + VO):le(Z.tw), (ow + VO):le(Z.wo)),
                                 jitkc.and_(jitkc.and_((m + VO):le(Z.tilePix), oh:lt(Z.ho)),
                                            (o:cast("i32") & (VO - 1)):eq(0)))
        jitkc.if_(whole, function()
          out:store(o, ldsTS:load(src, VTS, 16), 16)
        end, function()
          for e = 0, VO - 1 do
            local me = m + e
            local ohe = me / Z.tw
            local owe = me - ohe * Z.tw
            local oh2, ow2 = b.oh0 + ohe, b.ow0 + owe
            jitkc.if_(jitkc.and_(me:lt(Z.tilePix), jitkc.and_(oh2:lt(Z.ho), ow2:lt(Z.wo))), function()
              local o2 = (chan * P.ho:cast("i64") + oh2:cast("i64")) * P.wo:cast("i64") + ow2:cast("i64")
              out:store(o2, ldsTS:load(src + e, TS))
            end)
          end
        end)
      end)
    end
  end
  local function store(st, set, od, stage)
    jitkc.barrier("lds")
    sizes()
    local base = (1 - stage) * SLOT_TS + wave * STRIP
    for i = 0, FM - 1 do
      for j = 0, FN - 1 do
        local accv = st.acc[aidx(set, i, j)]
        local nn = n0 + wni * WTN + j * DIM + lane % DIM
        for e = 0, A.acc_slots - 1 do
          local v = accv:extract(e)
          local rowe = A.drow(lane, e)
          if hooked then
            local m = wmi * WTM + i * DIM + rowe
            local odp, oh, ow, live = pixelOf(m, od)
            local ok = jitkc.and_(jitkc.and_(m:lt(Z.tilePix), nn:lt(Z.k)), jitkc.and_(oh:lt(Z.ho), ow:lt(Z.wo)))
            if live then ok = jitkc.and_(ok, live) end
            local I64 = function(x) return x:cast("i64") end
            v = jitkc.epilogue("y", v, {i0 = jitkc.const("i64", 0), i1 = I64(b.img), i2 = I64(odp), i3 = I64(oh),
                                        i4 = I64(ow), i5 = I64(nn)}, ok)
          end
          if TS ~= "f32" then v = v:cast(TS) end
          if CF ~= 0 then
            ldsTS:store(base + (j * DIM + lane % DIM) * OLDC + rowe, v)
          else
            ldsTS:store(base + rowe * OLD + (j * DIM) + lane % DIM, v)
          end
        end
      end
      jitkc.barrier("wave")
      if CF ~= 0 then cfOut(base, i, od) end
      for it = 0, (CF ~= 0 and 0 or IT) - 1 do
        local v = lane + it * WAVE
        local rr = v / RV
        local colv = (v - rr * RV) * VO
        local m = wmi * WTM + i * DIM + rr
        local nn = n0 + wni * WTN + colv
        local odp, oh, ow, live = pixelOf(m, od)
        local ok = jitkc.and_(jitkc.and_(m:lt(Z.tilePix), nn:lt(Z.k)), jitkc.and_(oh:lt(Z.ho), ow:lt(Z.wo)))
        if live then ok = jitkc.and_(ok, live) end
        if TOT % WAVE ~= 0 then ok = jitkc.and_(ok, v:lt(TOT)) end
        jitkc.if_(ok, function()
          local o = (((b.img:cast("i64") * P.dout:cast("i64") + odp:cast("i64")) * P.ho:cast("i64")
                      + oh:cast("i64")) * P.wo:cast("i64") + ow:cast("i64")) * P.k:cast("i64") + nn:cast("i64")
          local src = base + rr * OLD + colv
          local whole = jitkc.and_((nn + VO):le(Z.k), (Z.k % VO):eq(0))
          jitkc.if_(whole, function()
            out:store(o, ldsTS:load(src, VTS, 16), 16)
          end, function()
            for e = 0, VO - 1 do
              jitkc.if_((nn + e):lt(Z.k), function()
                out:store(o + e, ldsTS:load(src + e, TS))
              end)
            end
          end)
        end)
      end
      jitkc.barrier("wave")
      for j = 0, FN - 1 do st.acc[aidx(set, i, j)] = ZERO end
    end
  end

  -- ---- state and drive (k2.common.drive) -------------------------------------------------------
  -- Kernel state carried by the driver: {bstage (bl 1), pre (xpf 1), accumulators, weight ring (xpf 1)}.
  local X = {}
  function X.init()
    local x = {acc = {}, xr = {}}
    for k = 1, NACC do x.acc[k] = ZERO end
    if BL == 1 then x.bstage = i32(0) end
    if XPF == 1 then
      x.pre = i32(0)
      local z = A.kpl == 1 and jitkc.const(T, 0.0) or jitkc.splat(jitkc.const(T, 0.0), A.kpl)
      for k = 1, NXR do x.xr[k] = z end
    end
    return x
  end
  function X.pack(x)
    local l = {}
    if BL == 1 then l[#l + 1] = x.bstage end
    if XPF == 1 then l[#l + 1] = x.pre end
    for k = 1, NACC do l[#l + 1] = x.acc[k] end
    if XPF == 1 then for k = 1, NXR do l[#l + 1] = x.xr[k] end end
    return l
  end
  function X.unpack(l)
    local x = {acc = {}, xr = {}}
    local n = 0
    if BL == 1 then n = n + 1; x.bstage = l[n] end
    if XPF == 1 then n = n + 1; x.pre = l[n] end
    for k = 1, NACC do n = n + 1; x.acc[k] = l[n] end
    if XPF == 1 then for k = 1, NXR do n = n + 1; x.xr[k] = l[n] end end
    return x
  end
  -- One chunk on the stage at stageBase: the weights and MMAs, the next step's halo loads (pf) inside.
  local function chunkAny(x, stageBase, cc, pf, dts, act, setOf, nx)
    if BL == 1 then return chunkL(x, stageBase, cc, pf, nx, dts, act, setOf) end
    local d = {}
    for t = 1, #dts do d[t] = {tap = dts[t], valid = act[t]} end
    if XPF == 1 then return chunkX(x, stageBase, cc, pf, d, setOf, nx) end
    return chunk(x, stageBase, cc, pf, d, setOf)
  end
  -- ALT: the accumulator is negated on entry to every chunk (LLVM folds it into the chunk's first WMMA as the C
  -- operand's negate modifier), and the format pass negates the weights of every even chunk, so each chunk adds its
  -- products with the accumulator's current sign and the rounding toward -inf falls on +x and -x in turn. With an odd
  -- chunk count, one more negation after a tap's last chunk (a uniform branch) keeps chunk parity and sign in step
  -- across taps; every tap then ends with the accumulator's true sign.
  function X.chunk(x, stageBase, cc, pf, dts, act, setOf, nx)
    if not ALT then return chunkAny(x, stageBase, cc, pf, dts, act, setOf, nx) end
    for k = 1, NACC do x.acc[k] = -x.acc[k] end
    local regs = chunkAny(x, stageBase, cc, pf, dts, act, setOf, nx)
    local fix = jitkc.uniform(jitkc.select(jitkc.and_((nChAll & 1):ne(0), cc:eq(nChAll - 1)), i32(1), i32(0))):ne(0)
    local cur = {}
    for k = 1, NACC do cur[k] = x.acc[k] end
    local res = {jitkc.if_(fix, function()
      local o = {}
      for k = 1, NACC do o[k] = -cur[k] end
      return table.unpack(o)
    end, function() return table.unpack(cur) end)}
    for k = 1, NACC do x.acc[k] = res[k] end
    return regs
  end
  function X.commit(stageIdx, regs) ld.store_pixels(lds, stageIdx * SLOT, LDC, regs) end
  function X.store(x, set, od, stage) store(x, set, od, stage) end
  if BL == 1 then
    function X.prologue(dts) commitBT(0, loadBT(dts, 0, i32(0)), #dts) end
  end
  C.drive{P = P, b = b, ld = ld, KD = KD, RING = RING, RUN = RUN, nCh = nChL, cb = cb, BC = BC, SLOT = SLOT,
          NBT = NBT, X = X}
end

return M
