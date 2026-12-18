-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- conv_narrow_main: the narrow-output convolution, forward (conv_narrow_fwd) and backward data
-- (conv_narrow_bwd). Port of the hip kernel provider's ConvNarrow (descriptors/conv/narrow/kernels/
-- ConvNarrow.cpp); the comments name the original's functions.
--
--   local main = jitkc.import("conv_narrow_main")
--   main.build{knob = knob, inp = x, out = y, wp = wp, ...}   -- the kernel's roles, see build()
--
-- A wide operand `in` (n, ci, di, hi, wi) is reduced over its ci channels into the ko <= KO narrow
-- channels of `out` (n, ko, dout, ho, wo). Forward: in = x, out = y; backward data: in = dy, out = dx.
-- Per in pixel p the products of every narrow channel j and tap (t, r, s) are
--     P[p][j, t, r, s] = sum_c in[p][c] w'[c][j, t, r, s]
-- one row of NCP >= KO x taps columns, made by a 16x16 matrix-core atom (lanes load their pixels'
-- channel runs straight from global memory, PD steps ahead) or by the vector ALU (a lane a pixel,
-- the prepared filter read as wave-uniform values). Each output element gathers its taps' products:
--     forward:        y[o][j] = sum_{t,r,s} P[o * stride - pad + (t, r, s) * dilation][j, t, r, s]
--     backward data: dx[i][j] = sum_{t,r,s} P[(i + pad - (t, r, s) * dilation) / stride][j, t, r, s]
-- (backward: only where the division is exact and the dy pixel exists). One thread sums every output
-- element in a fixed order and rounds once: deterministic. Products of pixels outside `in` are never
-- gathered (a tap that reaches none reads a run of zeros ahead of the products).
--
-- A block owns a segment of dseg output planes, a band of rs output rows and a strip of tw output
-- columns of one image (blocks numbered segment fastest, then strip, band, image). It streams the in
-- rows its band reads, RB rows of WR pixels a step:
--   ds 1 (unit depth stride and dilation): every in plane the segment reads, once, with the products
--     of every depth tap, added into a ring of FD output planes; a plane is stored once no later in
--     plane reaches it;
--   ds 0 (dseg 1): per depth tap, the in plane of the block's output plane.
-- The steps are numbered 0 .. total-1 (valid plane ordinal, then row step); the original walks the
-- same steps with a seek loop (Walk::seek), which jkl's loops replace by the ordinal.
--
-- Knobs (descriptor): dtype, bwd, atom, av, ko, filt "<fd>x<fr>x<fs>s<sw>", cm, tile
-- "w<wr>r<rb>n<nw>o<op>p<pd>d<ds>". Derived here as in the original: NCP (product columns), BR (B
-- fragments in registers when one column group fits 64 VGPRs), WAVE (the target's / the atom's).

local M = {}

local buffer = jitkc.import("std.buffer")

-- "<a>x<b>x<c>s<d>" / "w<a>r<b>n<c>o<d>p<e>d<f>": the integers of a knob name, in order.
local function ints_of(name)
  local out, cur = {}, nil
  for i = 1, #name do
    local ch = name:byte(i)
    if ch >= 48 and ch <= 57 then
      cur = (cur or 0) * 10 + (ch - 48)
    elseif cur then
      out[#out + 1] = cur
      cur = nil
    end
  end
  if cur then out[#out + 1] = cur end
  return out
end

-- Matrix atoms: knob name -> backend, element type, shape.
local ATOMS = {
  mfma16_f16 = {"mfma", "f16", "16x16x16"},
  mfma16_bf16 = {"mfma", "bf16", "16x16x16"},
  mfma16_f32 = {"mfma", "f32", "16x16x4"},
  mfma16x32_f16 = {"mfma", "f16", "16x16x32"},
  mfma16x32_bf16 = {"mfma", "bf16", "16x16x32"},
  wmma11_f16 = {"wmma", "f16"},
  wmma11_bf16 = {"wmma", "bf16"},
  wmma12_f16 = {"wmma", "f16"},
  wmma12_bf16 = {"wmma", "bf16"},
  -- gfx1250: 16x16x32 (16-bit, a lane a run of 16 channels from A:k0) and exact-fp32 16x16x4 (runs of 2,
  -- two k-steps a 16-byte run). A and B both load runs from A:k0, so the 16-bit K permutation (std.wmma
  -- run_is_hw false) is the same on both operands and the products are unchanged.
  wmma125_f16 = {"wmma", "f16"},
  wmma125_bf16 = {"wmma", "bf16"},
  wmma125_f32 = {"wmma", "f32"},
}

local function cdiv(a, b) return (a + b - 1) // b end

-- floor(a / b) and ceil(a / b) of a device i32 a, b > 0 (signed a).
local function floor_div(a, b)
  return jitkc.select(a:ge(0), a / b, -((-a + b - 1) / b))
end
local function ceil_div_dev(a, b)
  return -floor_div(-a, b)
end

-- P: the kernel's values in its roles (see the kernel files), plus `knob`.
function M.build(P)
  local knob = P.knob
  local DT = knob.dtype
  local ES = DT == "f32" and 4 or 2
  local BWD = knob.bwd
  local VALU = knob.atom == "valu"
  local AV = knob.av == 1
  local KO = knob.ko
  local FD, FR, FS, SW = table.unpack(ints_of(knob.filt))
  local WR, RB, NW, OP, PD, DSK = table.unpack(ints_of(knob.tile))
  local DS = DSK == 1
  local CM = knob.cm
  local TAPS2 = FR * FS               -- products of one narrow channel and depth tap (CS = FS: sf 0)
  local GT = DS and FD or 1           -- depth taps a column group holds
  local NCOL = GT * KO * TAPS2
  local RING = DS and FD or 1         -- output planes summed at once
  local M_ = RB * WR                  -- product rows a step
  local NT = jitkc.block_size(0)

  -- ---- the atom (matrix cores) or the vector-ALU split
  local A, WAVE, CG, CPT, NCP, DIM, KA, KPL, MPW, NTL, U, KSC, KS, WPITCH, BR, GROUPS, NB, FRAGB
  if VALU then
    WAVE = target.wave_size
    jitkc.require(NT == NW * WAVE, "conv_narrow: the workgroup is nw waves")
    jitkc.require(M_ % WAVE == 0 and NT % M_ == 0, "conv_narrow: lanes own whole pixels, waves whole column groups")
    CG = NT // M_
    CPT = cdiv(NCOL, CG)
    NCP = CG * CPT
  else
    local spec = ATOMS[knob.atom]
    if spec[1] == "mfma" then
      A = jitkc.import("std.mfma").atom{ab = spec[2], shape = spec[3]}
    else
      A = jitkc.import("std.wmma").atom(spec[2])
    end
    WAVE = A.wave
    jitkc.require(target.wave_size == WAVE and NT == NW * WAVE, "conv_narrow: the atom's wave size")
    DIM = 16
    KA, KPL = A.k, A.k_per_lane
    jitkc.require(M_ % (DIM * NW) == 0, "conv_narrow: whole row tiles a wave")
    MPW = M_ // DIM // NW
    NTL = cdiv(NCOL, DIM)
    NCP = NTL * DIM
    jitkc.require(CM % KA == 0, "conv_narrow: the filter holds whole k-steps")
    -- A lane's runs of U consecutive k-steps are adjacent in memory (one 16-byte load of a
    -- channels-packed pixel feeds U k-steps): k-step s at lane run kb reads channels kOf(s) .. + KPL.
    U = KPL * ES < 16 and 16 // (KPL * ES) or 1
    jitkc.require(CM % (KA * U) == 0, "conv_narrow: the filter holds whole runs of U k-steps")
    KSC = CM // KA
    KS = KSC
    WPITCH = CM + 16 // ES
    GROUPS = DS and 1 or FD
    FRAGB = math.max(1, KPL * ES // 4)
    BR = GROUPS == 1 and NTL * KS * FRAGB <= 64
    NB = PD + 1
    jitkc.require(PD >= 1 and PD <= 3, "conv_narrow: one to three steps ahead")
  end
  -- VALU with vector loads (av 1): a channel iteration's 16-byte load feeds VE filter rows, VE x CPT wave-uniform
  -- values. Unrolled over the VE rows, LLVM issues the rows' scalar loads together; on gfx1250 that set (up to 2352
  -- values) outgrew the SGPRs and was shuttled through VGPR lanes and scratch (552-1024 VGPRs, SGPR spills to
  -- memory on 7x7 stems). gfx1250 runs the VE rows as a rolled loop, one row live at a time, as the av 0 path does
  -- (NOTES 2026-12-08). Other targets keep the unrolled rows they were measured with.
  local ROLL_ROWS = VALU and AV and target.wmma_layout == "gfx1250"
  local PITCH = NCP + 1                 -- odd: the gather's column reads spread over the banks
  local ZR = KO * TAPS2                 -- zeros ahead of the products, read by taps that reach none
  local SP_SIZE = ZR + 2 * M_ * PITCH   -- two product buffers: one barrier a step

  local tid = jitkc.thread_id(0)
  local sP = jitkc.lds("f32", SP_SIZE, {name = "products"})
  local sW
  if not VALU and not BR then
    sW = jitkc.lds(DT, GROUPS * NCP * WPITCH, {name = "filter"})
  end

  -- ---- the block (main kernel prologue)
  local ci, ko = P.ci, P.ko
  local di, hi, wi = P.di, P.hi, P.wi
  local dout, ho, wo = P.dout, P.ho, P.wo
  local pd_, ph, pw = P.pd, P.ph, P.pw
  local sd, sh = P.sd, P.sh
  local dd, dh, dw = P.dd, P.dh, P.dw
  local is, os = P.is, P.os
  local blk = jitkc.block_id(0)
  local seg = blk % P.segs
  blk = blk / P.segs
  local strip = blk % P.strips
  blk = blk / P.strips
  local band = blk % P.bands
  local img = blk / P.bands
  local od0 = seg * P.dseg
  local odN = jitkc.min(od0 + P.dseg, dout)
  local ow0 = strip * P.tw
  local oh0 = band * P.rs
  local rowsOut = jitkc.min(P.rs, ho - oh0)
  local colsOut = jitkc.min(P.tw, wo - ow0)
  local iw0, qlo, qhi
  if BWD then
    iw0 = ceil_div_dev(ow0 + pw - (FS - 1) * dw, SW)
    qlo = ceil_div_dev(oh0 + ph - (FR - 1) * dh, sh)
    qhi = floor_div(oh0 + rowsOut - 1 + ph, sh)
  else
    iw0 = ow0 * SW - pw
    qlo = oh0 * sh - ph
    qhi = (oh0 + rowsOut - 1) * sh - ph + (FR - 1) * dh
  end
  qlo = jitkc.max(qlo, 0)
  qhi = jitkc.min(qhi, hi - 1)
  local steps = jitkc.select(qhi:ge(qlo), (qhi - qlo) / RB + 1, jitkc.const("i32", 0))

  -- The output pixels this thread owns, and per filter column the product column each reads (-1:
  -- none).
  local orow, ocol, oval, ucol = {}, {}, {}, {}
  for o = 0, OP - 1 do
    local idx = tid + o * NT
    local r = idx / P.tw
    local c = idx - r * P.tw
    if BWD and SW > 1 then
      -- Columns phase-major (tw is whole strides): a wave's lanes share a stride phase, so they
      -- agree on which filter columns reach dy, and read consecutive product columns.
      local per = P.tw / SW
      c = (c % per) * SW + c / per
    end
    orow[o] = r
    ocol[o] = c
    oval[o] = jitkc.and_(r:lt(rowsOut), c:lt(colsOut))
    local ow = ow0 + c
    ucol[o] = {}
    for s = 0, FS - 1 do
      local u
      if BWD then
        local t = ow + pw - s * dw
        local iw = t / SW
        local ok = jitkc.and_(jitkc.and_(t:ge(0), (t - iw * SW):eq(0)), iw:lt(wi))
        u = jitkc.select(ok, iw - iw0, jitkc.const("i32", -1))
      else
        local iw = ow * SW - pw + s * dw
        local ok = jitkc.and_(iw:ge(0), iw:lt(wi))
        u = jitkc.select(ok, iw - iw0, jitkc.const("i32", -1))
      end
      ucol[o][s] = u
    end
  end

  -- The in image as a buffer resource (64-bit image base, 32-bit offsets within it).
  local inImage = P.inp:at(img:cast("i64") * is[1])
  local rsrc = buffer.resource(inImage, P.in_bytes)
  local outImage = P.out:at(img:cast("i64") * os[1])
  local is1, is2, is3, is4 = is[2], is[3], is[4], is[5]
  local os1, os2, os3, os4 = os[2], os[3], os[4], os[5]

  -- ---- the plane walk (Walk): A, the first plane, plane count, and the valid planes' ordinals
  local Aw = BWD and (pd_ - FD + 1) or (-pd_)
  local zfirst = DS and (od0 + Aw) or jitkc.const("i32", 0)
  local planes = DS and ((odN - od0) + FD - 1) or jitkc.const("i32", FD)
  local hasSteps = steps:gt(0)
  local nvalid, planeOf, zOf
  if DS then
    -- in plane zfirst + pz: valid pz form [pzlo, pzhi).
    local pzlo = jitkc.max(-zfirst, 0)
    local pzhi = jitkc.min(planes, di - zfirst)
    nvalid = jitkc.select(jitkc.and_(hasSteps, pzhi:gt(pzlo)), pzhi - pzlo, jitkc.const("i32", 0))
    planeOf = function(ord) return pzlo + ord end
    zOf = function(pz) return zfirst + pz end
  else
    -- one plane a depth tap (FD of them): the valid ones, in order.
    local zs, valid = {}, {}
    for pz = 0, FD - 1 do
      local z, ok
      if BWD then
        local num = od0 + pd_ - pz * dd
        local zq = num / sd
        ok = jitkc.and_(num:ge(0), (zq * sd):eq(num))
        z = jitkc.select(ok, zq, jitkc.const("i32", -1))
      else
        z = od0 * sd - pd_ + pz * dd
        ok = jitkc.const("i1", 1)
      end
      ok = jitkc.and_(jitkc.and_(ok, z:ge(0)), jitkc.and_(z:lt(di), hasSteps))
      zs[pz], valid[pz] = z, ok
    end
    local count = jitkc.const("i32", 0)
    local before = {}
    for pz = 0, FD - 1 do
      before[pz] = count
      count = count + valid[pz]:ucast("i32")
    end
    nvalid = count
    planeOf = function(ord)
      local p = jitkc.const("i32", 0)
      for pz = 1, FD - 1 do
        p = jitkc.select(jitkc.and_(valid[pz], before[pz]:eq(ord)), jitkc.const("i32", pz), p)
      end
      return p
    end
    zOf = function(pz)
      local z = zs[0]
      for k = 1, FD - 1 do z = jitkc.select(pz:eq(k), zs[k], z) end
      return z
    end
  end
  local total = nvalid * steps
  -- A step as (valid plane ordinal, first in row), uniform scalars carried through the loop: the step
  -- after it is the next RB rows, or the next plane's first rows past qhi (the original's Walk::next).
  -- Dividing the step number by `steps` every turn cost a runtime-divisor division (s_mul_hi_u32
  -- sequence) per turn and per issue on the step loop's scalar path.
  local function nextStep(ord, q)
    local nq = q + RB
    local wrap = nq:gt(qhi)
    return jitkc.select(wrap, ord + 1, ord), jitkc.select(wrap, qlo, nq)
  end

  -- The element offset (within the image) of in pixel (z, q, iw), or -1 outside in.
  local function pixelOffset(z, q, iw, rowOk)
    local ok = jitkc.and_(rowOk, jitkc.and_(iw:ge(0), iw:lt(wi)))
    return jitkc.select(ok, z * is2 + q * is3 + iw * is4, jitkc.const("i32", -1))
  end

  local OOB = jitkc.const("i32", buffer.OOB)
  local function loadElem(off)
    local v = rsrc:load_elem(off, DT)
    return v
  end
  -- NB bytes (a multiple of 4, at most 32) at a byte offset as raw i32 words (jkl list, 0-based).
  local function loadWords(off, nbytes)
    local words = {}
    if nbytes >= 16 then
      for h = 0, nbytes // 16 - 1 do
        local v = rsrc:load(h == 0 and off or off + 16 * h, "vec<i32,4>")
        for i = 0, 3 do words[4 * h + i] = v:extract(i) end
      end
    elseif nbytes == 8 then
      local v = rsrc:load(off, "vec<i32,2>")
      words[0], words[1] = v:extract(0), v:extract(1)
    else
      words[0] = rsrc:load(off, "i32")
    end
    return words
  end
  -- 16 bytes of LDS at a 16-byte aligned element pointer as raw i32 words (jkl list, 0-based).
  local function loadWordsLds(ptr)
    local v = ptr:bitcast("ptr<i32,lds>"):load(0, "vec<i32,4>", 16)
    local words = {}
    for i = 0, 3 do words[i] = v:extract(i) end
    return words
  end
  local function wordsToFrag(words, first, count)
    local list = {}
    for i = 0, count - 1 do list[i + 1] = words[first + i] end
    local v = count == 1 and list[1] or jitkc.vec(table.unpack(list))
    return v:bitcast(A.frag_type)
  end

  -- ---- per-thread state of the matrix atoms
  local ln, lane, wave, col, kb
  if not VALU then
    lane = tid % WAVE
    wave = jitkc.uniform(tid / WAVE)
    ln = A:lanes(lane)
    col = lane % DIM
    kb = A:k0(ln)
  end
  local vm, vgroup
  if VALU then
    vm = tid % M_
    vgroup = jitkc.uniform(tid / M_)
  end

  -- The first channel of k-step k at the lane's run (see U), within its filter column.
  local function kOf(k, kbv)
    local kc = k % KSC
    local base = (kc // U) * (KA * U) + (kc % U) * KPL
    kbv = kbv or kb
    if type(kbv) == "number" then return jitkc.const("i32", base + kbv * U) end
    return kbv * U + base
  end

  -- loadA: the A fragment of the lane's pixel (offset pix, -1 outside): KPL channels from c0, zero
  -- past ci.
  local cs = is1
  local function loadA(pix, c0, csv)
    csv = csv or cs
    if AV and KPL * ES >= 4 then
      local ok = jitkc.and_(pix:ge(0), c0:lt(ci))
      local off = jitkc.select(ok, (pix + c0) * ES, OOB)
      return A:operand(wordsToFrag(loadWords(off, KPL * ES), 0, KPL * ES // 4))
    end
    local elems = {}
    for e = 0, KPL - 1 do
      local c = c0 + e
      local ok = jitkc.and_(pix:ge(0), c:lt(ci))
      elems[e + 1] = loadElem(jitkc.select(ok, (pix + c * csv) * ES, OOB))
    end
    local v = KPL == 1 and elems[1] or jitkc.vec(table.unpack(elems))
    return A:operand(v)
  end

  -- loadStep: the A fragments of step (plane index p, rows q0..) as a list [mt][k]; zeros for every
  -- k-step past the channels, and for every step when `any` is false. Unconditional loads.
  local function loadStep(p, q0, any)
    local z = jitkc.select(any, zOf(p), jitkc.const("i32", 0))
    -- The lane's channel base and the channel stride, re-read each step (an opaque copy): the
    -- per-element channel offsets and bounds then stay inside the step instead of being hoisted out
    -- of the step loop as KS x KPL live registers (the channels-first path).
    local kbS, csS = kb, cs
    if not (AV and KPL * ES >= 4) then
      if type(kb) ~= "number" then kbS = jitkc.opaque(kb) end
      csS = jitkc.opaque(cs, "s")
    end
    local frags = {}
    for mt = 0, MPW - 1 do
      frags[mt] = {}
      local mm = (wave * MPW + mt) * DIM + col
      local jr = mm / WR
      local u = mm - jr * WR
      local q = q0 + jr
      local pix = pixelOffset(z, q, iw0 + u, jitkc.and_(any, q:le(qhi)))
      for k = 0, KS - 1 do
        if AV and U > 1 then
          if k % U == 0 then
            local c0 = kOf(k, kbS)
            local ok = jitkc.and_(pix:ge(0), c0:lt(ci))
            local words = loadWords(jitkc.select(ok, (pix + c0) * ES, OOB), 16)
            for v = 0, U - 1 do
              if k + v < KS then
                frags[mt][k + v] = A:operand(wordsToFrag(words, v * (4 // U), 4 // U))
              end
            end
          end
        else
          frags[mt][k] = loadA(pix, kOf(k, kbS), csS)
        end
      end
    end
    return frags
  end

  -- ---- the prepared filter (stageFilter): into registers (BR, one group) or LDS, once
  local breg
  local wpT = (not VALU) and P.wp:bitcast("ptr<" .. DT .. ",global>") or nil
  local wpC = VALU and P.wp:bitcast("i64"):bitcast("ptr<f32,constant>") or nil -- same address, scalar loads
  local cpad = P.cpad
  if not VALU then
    if BR then
      breg = {}
      for nt = 0, NTL - 1 do
        breg[nt] = {}
        for k = 0, KS - 1 do
          local c0 = kOf(k)
          local run = ((nt * DIM + col) * cpad) + c0
          local frag = jitkc.if_(c0:lt(cpad), function()
            return A:operand(A:load(wpT, run, math.min(16, KPL * ES)))
          end, function()
            return A:operand(KPL == 1 and jitkc.const(DT, 0) or jitkc.splat(jitkc.const(DT, 0), KPL))
          end)
          breg[nt][k] = frag
        end
      end
    else
      -- Every k-step of CM runs a filter column (zero past cpad), so the multiplies need no runtime
      -- bound.
      local VE = 16 // ES
      local RUNS = CM // VE
      local runs = cpad / VE
      local count = GROUPS * NCP * RUNS
      local sW16 = sW:bitcast("ptr<i32,lds>")
      local wp16 = wpT:bitcast("ptr<i32,global>")
      jitkc.for_(tid, count, NT, function(i)
        local n = i / RUNS               -- group x NCP + column
        local v = i - n * RUNS
        local val = jitkc.if_(v:lt(runs), function()
          return wp16:load((n * cpad + v * VE) * ES // 4, "vec<i32,4>", 16)
        end, function()
          return jitkc.splat(jitkc.const("i32", 0), 4)
        end)
        sW16:store((n * WPITCH + v * VE) * ES // 4, val, 16)
      end)
    end
  end

  -- ---- LDS zero run and the accumulators
  for i0 = 0, ZR - 1, NT do
    jitkc.if_((tid + i0):lt(ZR), function() sP[tid + i0] = jitkc.const("f32", 0.0) end)
  end
  jitkc.barrier("lds") -- the staged filter (stageFilter's barrier) and the zero run

  local zero = jitkc.const("f32", 0.0)
  local st = {acc = {}}
  for r = 0, RING - 1 do
    st.acc[r] = {}
    for o = 0, OP - 1 do
      st.acc[r][o] = {}
      for j = 0, KO - 1 do st.acc[r][o][j] = zero end
    end
  end
  st.done = jitkc.const("i32", 0)
  st.ord, st.q = jitkc.const("i32", 0), qlo   -- the next step to run

  local function packAcc(s, list)
    for r = 0, RING - 1 do for o = 0, OP - 1 do for j = 0, KO - 1 do list[#list + 1] = s.acc[r][o][j] end end end
  end
  local function unpackAcc(list, pos, s)
    s.acc = {}
    for r = 0, RING - 1 do
      s.acc[r] = {}
      for o = 0, OP - 1 do
        s.acc[r][o] = {}
        for j = 0, KO - 1 do s.acc[r][o][j] = list[pos]; pos = pos + 1 end
      end
    end
    return pos
  end
  -- The whole loop state as a flat list (iter_args): done, the walk (the next step to run; matrix
  -- atoms: and the next to load), acc, then the A buffers.
  local function pack(s)
    local list = {s.done, s.ord, s.q}
    if s.abuf then list[#list + 1] = s.iord; list[#list + 1] = s.iq end
    packAcc(s, list)
    if s.abuf then
      for b = 0, NB - 1 do for mt = 0, MPW - 1 do for k = 0, KS - 1 do list[#list + 1] = s.abuf[b][mt][k] end end end
    end
    return list
  end
  local function unpack(list, withBuf)
    local s = {done = list[1], ord = list[2], q = list[3]}
    local pos = 4
    if withBuf then s.iord, s.iq = list[4], list[5]; pos = 6 end
    pos = unpackAcc(list, pos, s)
    if withBuf then
      s.abuf = {}
      for b = 0, NB - 1 do
        s.abuf[b] = {}
        for mt = 0, MPW - 1 do
          s.abuf[b][mt] = {}
          for k = 0, KS - 1 do s.abuf[b][mt][k] = list[pos]; pos = pos + 1 end
        end
      end
    end
    return s
  end

  -- The forward epilogue hook "y" on an f32 sum before its rounding, at the output element
  -- (n, k, z, p, q) in i64 (the shared conv epilogue hook: a per-element operand's offsets may pass
  -- 2^31). It runs inside the store's guard, so it needs no valid predicate. Without a fusion request
  -- it emits nothing; backward data has no hook.
  local function hook(v, od, o, j)
    if BWD then return v end
    local L = function(c) return c:cast("i64") end
    return (jitkc.epilogue("y", v, {n = L(img), k = jitkc.const("i64", j), z = L(od), p = L(oh0 + orow[o]),
                                    q = L(ow0 + ocol[o])}))
  end

  -- storePlane: sums as output plane od, if the block owns it.
  local function storePlane(od, sums)
    jitkc.if_(jitkc.and_(od:ge(od0), od:lt(odN)), function()
      for o = 0, OP - 1 do
        local base = od * os2 + (oh0 + orow[o]) * os3 + (ow0 + ocol[o]) * os4
        for j = 0, KO - 1 do
          jitkc.if_(jitkc.and_(oval[o], ko:gt(j)), function()
            local v = hook(sums[o][j], od, o, j)
            outImage[base + j * os1] = DT == "f32" and v or v:cast(DT)
          end)
        end
      end
    end)
  end

  -- completeThrough: stores the output planes complete before plane index p, rotating the ring.
  local function completeThrough(s, p)
    if not DS then return s end
    local list = {s.done}
    packAcc(s, list)
    local res = {jitkc.for_(s.done, p, 1, {table.unpack(list, 2)}, function(d, ...)
      local cur = {acc = {}}
      unpackAcc({...}, 1, cur)
      storePlane(zfirst + d - Aw - FD + 1, cur.acc[0])
      local nxt = {acc = {}}
      for r = 0, RING - 2 do nxt.acc[r] = cur.acc[r + 1] end
      nxt.acc[RING - 1] = {}
      for o = 0, OP - 1 do
        nxt.acc[RING - 1][o] = {}
        for j = 0, KO - 1 do nxt.acc[RING - 1][o][j] = zero end
      end
      local out = {}
      packAcc(nxt, out)
      return table.unpack(out)
    end)}
    local ns = {done = jitkc.max(s.done, p), abuf = s.abuf, ord = s.ord, q = s.q, iord = s.iord, iq = s.iq}
    unpackAcc(res, 1, ns)
    return ns
  end

  -- gatherTap: adds a step's products (rows q0.. of a plane) of depth tap TAP's columns into ring
  -- slot SLOT. Branch-free per lane: a tap that reaches no product reads the zero run.
  local dhDiv = jitkc.import("std.index").divisor(dh)
  local function gatherTap(s, TAP, SLOT, pbase, q0)
    local function row(jr)
      local q = q0 + jr
      local qok = q:le(qhi)
      for o = 0, OP - 1 do
        local oh = oh0 + orow[o]
        local tr
        if BWD then tr = oh + ph - q * sh else tr = q - oh * sh + ph end
        local rowOk = jitkc.and_(jitkc.and_(oval[o], tr:ge(0)), qok)
        -- the tap row: tr / dh where exact (the original branches on dh != 1)
        local rr = dhDiv:div(jitkc.max(tr, 0))
        rowOk = jitkc.and_(rowOk, jitkc.and_((rr * dh):eq(tr), rr:lt(FR)))
        local base = jr * WR * PITCH + (TAP * KO * FR) * FS + rr * FS
        for sc = 0, FS - 1 do
          local u = ucol[o][sc]
          local p = jitkc.select(jitkc.and_(rowOk, u:ge(0)), pbase + base + u * PITCH + sc, jitkc.const("i32", 0))
          for j = 0, KO - 1 do
            s.acc[SLOT][o][j] = s.acc[SLOT][o][j] + sP[p + j * TAPS2]
          end
        end
      end
    end
    -- rows past the band's last (q > qhi, wave-uniform) are skipped, as the original's break: on a small
    -- output most steps have one row, and reading the zero run for the others doubled the gather's LDS
    -- reads (counter profile: LDS instructions 1.71x on a 1x1 output head)
    row(0)
    for jr = 1, RB - 1 do
      local before = {}
      for o = 0, OP - 1 do for j = 0, KO - 1 do before[#before + 1] = s.acc[SLOT][o][j] end end
      local res = {jitkc.if_((q0 + jr):le(qhi), function()
        row(jr)
        local out = {}
        for o = 0, OP - 1 do for j = 0, KO - 1 do out[#out + 1] = s.acc[SLOT][o][j] end end
        return table.unpack(out)
      end, function() return table.unpack(before) end)}
      local i = 1
      for o = 0, OP - 1 do for j = 0, KO - 1 do s.acc[SLOT][o][j] = res[i]; i = i + 1 end end
    end
  end

  -- One step: the products of rows q0.. of plane index p (matrix cores: held in buffer B, the step
  -- PD ahead loaded first) into LDS buffer `parity`, then the gather.
  local function step(s, B, t, p, q0)
    local pbase
    if VALU then
      local z = zOf(p)
      local jr = vm / WR
      local pix = pixelOffset(z, q0 + jr, iw0 + (vm - jr * WR), (q0 + jr):le(qhi))
      local wf = (DS and jitkc.const("i32", 0) or p) * cpad * NCP + vgroup * CPT
      local pv = {}
      for x = 0, CPT - 1 do pv[x + 1] = zero end
      -- channel c's CPT filter values: wave-uniform, read through the constant address space in
      -- 4-dword pieces (scalar s_load_dwordx4, merged further by the backend), not one s_load_dword
      -- a value
      -- rp: the address of the iteration's first channel row; row e of it at the constant offset e * NCP
      -- (one address computation an iteration)
      local function wrow(rp, e)
        local row = {}
        local x = 0
        while x < CPT do
          local n = CPT - x >= 4 and 4 or (CPT - x >= 2 and 2 or 1)
          if n == 1 then
            row[x] = rp:load(e * NCP + x, "f32", {md = "invariant_load", align = 4})
          else
            local v = rp:load(e * NCP + x, "vec<f32," .. n .. ">", {md = "invariant_load", align = 4})
            for k = 0, n - 1 do row[x + k] = v:extract(k) end
          end
          x = x + n
        end
        return row
      end
      local function widen(v) return DT == "f32" and v or v:cast("f32") end
      -- the group's first row, an opaque value: LLVM would otherwise re-read wp from the kernel
      -- arguments every iteration (a rematerialised load and a wait ahead of the filter loads)
      local w0 = jitkc.uniform(jitkc.opaque(wpC:at(wf):bitcast("i64"))):bitcast("ptr<f32,constant>")
      if AV and ROLL_ROWS then
        local VE = 16 // ES
        pv = {jitkc.for_(0, ci, VE, pv, function(c0, ...)
          local acc = {...}
          local words = loadWords(jitkc.select(pix:ge(0), (pix + c0) * ES, OOB), 16)
          -- one filter row (CPT uniform values) an iteration of a rolled loop over the load's VE channels;
          -- the channel picked from the loaded words by the uniform loop counter
          local EW = ES == 4 and 1 or 2 -- channels a word
          return jitkc.for_(0, VE, 1, acc, function(e, ...)
            local a2 = {...}
            local w = words[0]
            for i = 1, 3 do w = jitkc.select(jitkc.udiv(e, jitkc.const("i32", EW)):eq(i), words[i], w) end
            local xr
            if ES == 4 then
              xr = w:bitcast("f32")
            else
              xr = jitkc.ushr(w, (e & 1) * 16):trunc("i16"):bitcast(DT)
            end
            local xv = widen(xr)
            local row = wrow(w0:at((c0 + e) * NCP), 0)
            for x = 0, CPT - 1 do a2[x + 1] = jitkc.fma(xv, row[x], a2[x + 1]) end
            return table.unpack(a2)
          end, {unroll = 1})
        end)}
      elseif AV then
        -- The 16-byte load of the next channel group is issued ahead of this group's FMAs and carried in the
        -- loop's values, so its latency overlaps the FMAs and the filter rows' scalar loads instead of opening
        -- every iteration with a wait on it (as the original does). After the last group the load reads out
        -- of range (hardware zero, no memory traffic). One copy of the body moves the carried words at its
        -- end, a wait on the load in flight; f32 with rows of at most 18 values unrolls by 2 so the copies
        -- alternate the carried registers. Unrolled, larger rows and the 16-bit forms (8 rows an iteration)
        -- spilled SGPRs to VGPR lanes inside the loop (and to scratch on gfx1201).
        local VE = 16 // ES
        local function xwords(c0, ok)
          return loadWords(jitkc.select(jitkc.and_(ok, pix:ge(0)), (pix + c0) * ES, OOB), 16)
        end
        local first = xwords(jitkc.const("i32", 0), jitkc.const("i1", 1))
        local init = {table.unpack(pv)}
        for i = 0, 3 do init[CPT + 1 + i] = first[i] end
        local res = {jitkc.for_(0, ci, VE, init, function(c0, ...)
          local carried = {...}
          local acc = {table.unpack(carried, 1, CPT)}
          local nxt = xwords(c0 + VE, (c0 + VE):lt(ci))
          local raw = jitkc.vec(carried[CPT + 1], carried[CPT + 2], carried[CPT + 3], carried[CPT + 4])
            :bitcast("vec<" .. DT .. "," .. VE .. ">")
          local rp = w0:at(c0 * NCP)
          for e = 0, VE - 1 do
            local xv = widen(raw:extract(e))
            local row = wrow(rp, e)
            for x = 0, CPT - 1 do acc[x + 1] = jitkc.fma(xv, row[x], acc[x + 1]) end
          end
          for i = 0, 3 do acc[CPT + 1 + i] = nxt[i] end
          return table.unpack(acc)
        end, (ES == 4 and VE * CPT <= 72) and {unroll = 2} or nil)}
        pv = {table.unpack(res, 1, CPT)}
      else
        pv = {jitkc.for_(0, ci, 1, pv, function(c, ...)
          local acc = {...}
          local xv = widen(loadElem(jitkc.select(pix:ge(0), (pix + c * cs) * ES, OOB)))
          local row = wrow(w0:at(c * NCP), 0)
          for x = 0, CPT - 1 do acc[x + 1] = jitkc.fma(xv, row[x], acc[x + 1]) end
          return table.unpack(acc)
        end)}
      end
      pbase = ZR + (t & 1) * (M_ * PITCH)
      for x = 0, CPT - 1 do sP[pbase + vm * PITCH + vgroup * CPT + x] = pv[x + 1] end
    else
      -- issue: the step PD ahead into buffer (B + PD) mod NB
      local any = (t + PD):lt(total)
      s.abuf[(B + PD) % NB] = loadStep(planeOf(s.iord), s.iq, any)
      s.iord, s.iq = nextStep(s.iord, s.iq)
      local d = {}
      for mt = 0, MPW - 1 do
        d[mt] = {}
        for nt = 0, NTL - 1 do d[mt][nt] = A:zero_acc() end
      end
      -- CDNA: the lane's B base re-read each step (an opaque copy). With one column group the B
      -- fragment addresses are loop-invariant, and LLVM would hoist every LDS read of them out of the
      -- step loop and hold NTL x KS fragments in registers (the case CN_BR leaves in LDS because they
      -- do not fit): gfx950 8-wave 64x2 tiles spilled. On gfx11 the opaque base spills more (the reads
      -- then cluster ahead of the WMMAs), so wave32 keeps the plain address.
      -- The B reads: the column group's base (uniform), then the lane's, then compile-time offsets
      -- per column tile and k-step (constants out of the i32 sums, so they fold into the reads'
      -- offsets). A lane's U k-steps of a run are adjacent and the run starts 16-byte aligned (WPITCH
      -- and the run starts are whole 16-byte units), so one 16-byte read feeds U k-steps: one
      -- ds_read_b128 where reading a k-step at a time paired them at best (ds_read2_b32, twice the LDS
      -- instructions of the original on f32).
      local bp
      if not BR then
        local bbase = col * WPITCH + (type(kb) == "number" and 0 or kb * U)
        if target.wave_size == 64 then bbase = jitkc.opaque(bbase) end
        bp = DS and sW or sW:at(p * (NCP * WPITCH))
        bp = bp:at(bbase)
      end
      local bcur = {}
      for k = 0, KS - 1 do
        local kc = k % KSC
        local koff = (kc // U) * (KA * U) + (kc % U) * KPL   -- kOf(k, 0)
        for nt = 0, NTL - 1 do
          local bf
          if BR then
            bf = breg[nt][k]
          else
            bcur[nt] = bcur[nt] or {}
            if U > 1 and kc % U == 0 then
              local words = loadWordsLds(bp:at(nt * DIM * WPITCH + koff))
              for v = 0, U - 1 do bcur[nt][k + v] = A:operand(wordsToFrag(words, v * (4 // U), 4 // U)) end
            elseif U == 1 then
              bcur[nt][k] = A:operand(A:load(bp, nt * DIM * WPITCH + koff, math.min(16, KPL * ES)))
            end
            bf = bcur[nt][k]
          end
          for mt = 0, MPW - 1 do d[mt][nt] = A:mma(s.abuf[B][mt][k], bf, d[mt][nt]) end
        end
      end
      pbase = ZR + (t & 1) * (M_ * PITCH)
      -- One address per lane, the slots at compile-time offsets: slot i's row is the lane's row
      -- c_row(ln, 0) plus the constant c_row(lane 0, i). With the constants inside the i32 index sum
      -- (jkl integers carry no nsw) LLVM rebuilt every address and stored one ds_write_b32 a product;
      -- from one base it pairs neighbouring slots into ds_write2_b32, as the original's C does.
      local ln0 = A:lanes_static(0)
      local pp = sP:at(pbase):at(((wave * MPW) * DIM + A:c_row(ln, 0)) * PITCH + col)
      for mt = 0, MPW - 1 do
        for nt = 0, NTL - 1 do
          for i = 0, A.acc_slots - 1 do
            pp[(mt * DIM + A:c_row(ln0, i)) * PITCH + nt * DIM] = d[mt][nt]:extract(i)
          end
        end
      end
    end
    jitkc.barrier("lds")
    if DS then
      for tap = 0, FD - 1 do gatherTap(s, tap, BWD and tap or FD - 1 - tap, pbase, q0) end
    else
      gatherTap(s, 0, 0, pbase, q0)
    end
    return s
  end

  -- A copy of the state's tables (the values are shared): a turn builds its own, so the state a
  -- guarded turn starts from stays intact for the other branch.
  local function copyState(s)
    local n = {done = s.done, ord = s.ord, q = s.q, iord = s.iord, iq = s.iq, acc = {}}
    for r = 0, RING - 1 do
      n.acc[r] = {}
      for o = 0, OP - 1 do
        n.acc[r][o] = {}
        for j = 0, KO - 1 do n.acc[r][o][j] = s.acc[r][o][j] end
      end
    end
    if s.abuf then
      n.abuf = {}
      for b = 0, NB - 1 do n.abuf[b] = s.abuf[b] end
    end
    return n
  end

  -- turn: step t on buffer B (the ring first).
  local function turn(s, B, t)
    local p, q0 = planeOf(s.ord), s.q
    s = completeThrough(copyState(s), p)
    s.ord, s.q = nextStep(s.ord, s.q)
    return step(s, B, t, p, q0)
  end

  -- ---- the steps in order
  local withBuf = not VALU
  local function zeroFrag()
    return A:operand(KPL == 1 and jitkc.const(DT, 0) or jitkc.splat(jitkc.const(DT, 0), KPL))
  end
  if withBuf then
    -- prime: the first PD steps into buffers 0 .. PD - 1
    st.abuf = {}
    st.iord, st.iq = st.ord, st.q
    for b = 0, NB - 1 do
      if b < PD then
        st.abuf[b] = loadStep(planeOf(st.iord), st.iq, jitkc.const("i32", b):lt(total))
        st.iord, st.iq = nextStep(st.iord, st.iq)
      else
        st.abuf[b] = {}
        for mt = 0, MPW - 1 do
          st.abuf[b][mt] = {}
          for k = 0, KS - 1 do
            st.abuf[b][mt][k] = zeroFrag()
          end
        end
      end
    end
  end
  -- Matrix atoms: NB turns a round (the A buffers are named at compile time), each after the first
  -- behind a uniform branch on the step count, as the original's turn(): the last round runs the
  -- total mod NB tail. The branches also keep a turn's code in its own basic blocks, so the
  -- scheduler cannot interleave the next turn's address and gather work with this turn's (one
  -- straight-line round: 96-119 VGPRs and SGPR spills on the 1x7 layer on gfx942; 70 with the branches).
  local NBUF = VALU and 1 or NB
  local rounds = (total + NBUF - 1) / NBUF
  local res = {jitkc.for_(0, rounds, 1, pack(st), function(r, ...)
    local s = unpack({...}, withBuf)
    for b = 0, NBUF - 1 do
      local t, cur = r * NBUF + b, s
      if b == 0 then
        s = turn(cur, b, t)
      else
        s = unpack({jitkc.if_(t:lt(total), function()
          return table.unpack(pack(turn(cur, b, t)))
        end, function()
          -- past the last step: nothing reads the A buffers again, so the one this turn would have
          -- reloaded leaves as zeros rather than keeping its consumed fragments live across the turn
          -- (a 128-VGPR buffer pair on the wave32 16-bit tiles spilled otherwise)
          local n = copyState(cur)
          local nb = {}
          for mt = 0, MPW - 1 do
            nb[mt] = {}
            for k = 0, KS - 1 do nb[mt][k] = zeroFrag() end
          end
          n.abuf[(b + PD) % NB] = nb
          return table.unpack(pack(n))
        end)}, withBuf)
      end
    end
    return table.unpack(pack(s))
  end)}
  st = unpack(res, withBuf)

  -- ---- the remaining stores
  if DS then
    st = completeThrough(st, planes)
  else
    storePlane(od0, st.acc[0])
  end
end

return M
