-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k2.common: the pieces every CONV_DIRECT halo-tile kernel kind shares (port of the hip kernel provider's
-- ConvDirectCore.h, conv branch 59049d015af): the matrix atoms with the HIP lane maps, the 64-bit window
-- buffer of the large build, the block decode (XCD-local tile runs), the halo loader (masked 16-byte buffer
-- loads into registers, then LDS), and the main-loop driver over (input plane, channel chunk) steps.
--
--   local C = jitkc.import("k2.common")
--   local A = C.atom(knob.atom, op_type)          -- {wave, dim, ka, kpl, frag, acc_type, mma, kbase, drow}
--   local b = C.block(P, K, R, S)                 -- the block's tile (img, oh0, ow0, od0, dsEff, hw, hp, col)
--   local ld = C.loader(P, K, b, tid, opts)       -- ld:load(plane, c0) -> regs; ld:store_pixels(lds, base, ldc, regs)
--   C.drive(...)                                  -- k2Drive: ring (depth sets) or tap (re-staged) order
--
-- Every value a kernel param supplies comes in through the table P (modules do not see params), every
-- knob through K. Sizes are i32 params; 64-bit products are formed here for image and plane bases.
-- The device control flow follows the original: uniform branches where it branches on a uniform value,
-- masked offsets (not branches) where its loads select by lane.

local buffer = jitkc.import("std.buffer")
local types = jitkc.import("std.types")

local M = {}

M.OOB = buffer.OOB

function M.bytes(t)
  return t == "f32" and 4 or 2
end

local function i32(v)
  return jitkc.const("i32", v)
end
M.i32 = i32

-- Largest halo (pixels) of a block of bm output pixels the planner may choose: k2HaloMax.
function M.halo_max(bm, r, s)
  local best = 0
  for tw = 8, 16 do
    local th = bm // tw
    if th < 1 then th = 1 end
    local h = (th + r - 1) * (tw + s - 1)
    if h > best then best = h end
  end
  return best
end

-- Run tiles: k2RunHalo.
function M.run_halo(bm, r, s, ws)
  local rows = (bm % ws == 0) and (bm // ws) or ((ws - 1 + bm + ws - 1) // ws)
  return (rows + r - 1) * (ws + s - 1)
end

-- ---- atoms ----------------------------------------------------------------------------------------
-- The HIP K1Atom* forms (ConvIgemmCore.h): one step multiplies a DIM x KA slice of A by a KA x DIM slice of
-- B; a lane holds KPL consecutive k of row (or column) lane % DIM from kbase(lane); its accumulator slot e
-- is D[drow(lane, e)][lane % DIM].
--   mfma16     16x16x16 f16 / bf16(1k), 16x16x4 f32                   KA 16 / 4, KPL 4 / 1
--   mfma32     32x32x8 f16 / bf16(1k), 32x32x2 f32                    KA 8 / 2, KPL 4 / 1
--   mfma16x32  16x16x32 f16 / bf16 (gfx950)                           KA 32, KPL 8
--   mfma32x16  32x32x16 f16 / bf16 (gfx950)                           KA 16, KPL 8
--   mfma16_908 16x16x8 bf16 (CDNA1 form: gfx908, which has no .1k)    KA 8, KPL 2
--   mfma32_908 32x32x4 bf16 (CDNA1 form)                              KA 4, KPL 2
--   wmma       gfx11 16x16x16 (A/B replicated in both half-waves)    KA 16, KPL 16
--              gfx12 16x16x16 (K split over the half-waves)           KA 16, KPL 8
--   wmma125    gfx1250 16x16x32 f16 / bf16 (a contiguous run of 16    KA 32 / 4, KPL 16 / 2
--              a half-wave, the original's K1Wmma125), exact-fp32 16x16x4
function M.atom(name, op)
  local a = {name = name, op = op}
  if name == "wmma" or name == "wmma125" then
    local W = jitkc.import("std.wmma").atom(op)
    jitkc.require((name == "wmma125") == (W.family == "gfx1250"), "k2: atom " .. name .. " on " .. target.name)
    a.std, a.wave, a.dim, a.ka = W, 32, 16, W.k
    a.gfx11 = W.family == "gfx11"
    a.kpl = W.k_per_lane
    a.acc_slots = 8
  else
    local shape
    if op == "f32" then
      jitkc.require(name == "mfma16" or name == "mfma32", "k2: no f32 form of atom " .. name)
      shape = name == "mfma16" and "16x16x4" or "32x32x2"
    else
      shape = ({mfma16 = "16x16x16", mfma32 = "32x32x8", mfma16x32 = "16x16x32", mfma32x16 = "32x32x16",
                mfma16_908 = "16x16x8", mfma32_908 = "32x32x4"})[name]
      jitkc.require((name ~= "mfma16_908" and name ~= "mfma32_908") or op == "bf16", "k2: the CDNA1 atoms are bf16")
    end
    jitkc.require(shape ~= nil, "k2: unknown atom " .. tostring(name))
    local MA = jitkc.import("std.mfma").atom{ab = op, shape = shape, mods = "const"}
    a.std, a.wave, a.dim, a.ka, a.kpl = MA, 64, MA.m, MA.k, MA.k_per_lane
    a.acc_slots = MA.acc_slots
  end
  a.frag = a.kpl == 1 and op or ("vec<" .. op .. "," .. a.kpl .. ">")
  a.frag_bytes = a.kpl * M.bytes(op)
  a.acc_type = "vec<f32," .. a.acc_slots .. ">"
  function a.zero() return jitkc.splat(jitkc.const("f32", 0.0), a.acc_slots) end
  function a.mma(x, y, c) return a.std:mma(a.std:operand(x), a.std:operand(y), c) end
  -- First reduction element of this lane's fragment run.
  function a.kbase(lane)
    if a.name == "wmma" or a.name == "wmma125" then
      if a.gfx11 then return 0 end
      return (lane >> 4) * a.kpl
    end
    if a.dim == 16 then return (lane >> 4) * a.kpl end
    return (lane >> 5) * a.kpl
  end
  -- Output row of accumulator slot e (jkl) of this lane.
  function a.drow(lane, e)
    if a.name == "wmma" or a.name == "wmma125" then
      if a.gfx11 then return (lane >> 4) + 2 * e end
      return (lane >> 4) * 8 + e
    end
    if a.dim == 16 then return (lane >> 4) * 4 + e end
    return (lane >> 5) * 4 + ((e >> 2) * 8 + (e & 3))
  end
  return a
end

-- Largest power of two (at most 16) dividing n bytes.
function M.align_of(n)
  local al = 16
  while al > 1 and n % al ~= 0 do al = al // 2 end
  return al
end

-- ---- windows --------------------------------------------------------------------------------------
-- k2Window: a buffer from element `from` (i64, wave-uniform; may lie before the tensor, in the padding)
-- of `base`, the full 31-bit range: the loads' 32-bit offsets address the window, every lane outside the
-- tensor masked to OOB by its own test. The base is integer arithmetic, so a window that starts before
-- the tensor forms no out-of-bounds pointer. `from` is wave-uniform by construction (block ids, params, the
-- device tap) but LLVM cannot always prove it through the drive's loop-carried cursor (a prefetched run-tile
-- tap): built from a VGPR base, every load through the window ran in a readfirstlane waterfall loop.
-- jitkc.uniform states the promise, so the resource stays in SGPRs.
function M.window(base, from, eb)
  local addr = base:bitcast("i64") + from * eb
  local p = jitkc.uniform(addr:bitcast(base:type()))
  return buffer.resource(p, i32(0x7fffffff))
end

-- ---- block decode ---------------------------------------------------------------------------------
-- K2Block::init. bx = workgroup x (the tile), col = workgroup y (the output-channel block). With xcds > 1
-- and one split, the block index is remapped so each XCD runs runs of xcd_run consecutive tiles (column
-- blocks fastest): neighbouring halos meet in one L2.
function M.block(P, R, S, gy)
  local b = {}
  local bx = jitkc.block_id(0)
  local col = jitkc.block_id(1)
  local gx = P.tiles_w * P.tiles_h * P.tiles_d * P.n
  local total = gx * gy
  local id = bx + gx * col
  local X = jitkc.umax(P.xcds, i32(1))
  local G = jitkc.umax(P.xcd_run, i32(1))
  local round = X * G
  local whole = jitkc.udiv(total, round) * round
  local xcd = jitkc.urem(id, X)
  local loc = jitkc.udiv(id, X)
  local logical = (jitkc.udiv(loc, G) * X + xcd) * G + jitkc.urem(loc, G)
  local remap = jitkc.and_(jitkc.and_(P.xcds:gt(1), P.splits:eq(1)), id:ult(whole))
  logical = jitkc.select(remap, logical, id)
  local rcol = jitkc.urem(logical, gy)
  local rbx = jitkc.udiv(logical, gy)
  local on = jitkc.and_(P.xcds:gt(1), P.splits:eq(1))
  col = jitkc.select(on, rcol, col)
  bx = jitkc.select(on, rbx, bx)
  local tWi = jitkc.urem(bx, P.tiles_w)
  bx = jitkc.udiv(bx, P.tiles_w)
  local tHi = jitkc.urem(bx, P.tiles_h)
  bx = jitkc.udiv(bx, P.tiles_h)
  local tDi = jitkc.urem(bx, P.tiles_d)
  b.img = jitkc.udiv(bx, P.tiles_d)
  b.col = col
  b.oh0 = tHi * P.th
  b.ow0 = tWi * P.tw
  b.od0 = tDi * P.ds
  b.dsEff = jitkc.min(P.dout - b.od0, P.ds)
  b.hw = P.tw + (S - 1)
  b.hp = (P.th + (R - 1)) * b.hw
  b.tWi = tWi
  return b
end

-- K2Block::initRun (run tiles): the output is cut into strips of tw columns (the last one the wo % tw
-- columns left over); a strip's pixels are a raster of its rows over the planes (th virtual rows a plane).
-- A block owns BM consecutive pixels of one strip's raster (ds tiles a full strip, tiles_w tiles an
-- image), from column c0 of virtual row r0. dF / dL: the first and last output planes the tile touches.
function M.block_run(P, R, S, BM, gy)
  local b = M.block(P, R, S, gy)
  local t = b.tWi
  local full = P.wo / P.tw
  local inFull = t:lt(full * P.ds)
  local strip = t / P.ds
  local tile = jitkc.select(inFull, t - strip * P.ds, t - full * P.ds)
  b.sx = jitkc.select(inFull, strip * P.tw, full * P.tw)
  b.ws = jitkc.select(inFull, P.tw, P.wo - full * P.tw)
  b.u0 = tile * BM
  b.r0 = b.u0 / b.ws
  b.c0 = b.u0 - b.r0 * b.ws
  local rows = (b.c0 + BM + b.ws - 1) / b.ws
  b.dF = b.r0 / P.th
  local last = (b.r0 + rows - 1) / P.th
  b.dL = jitkc.min(last, P.dout - 1)
  b.oh0, b.ow0, b.od0 = i32(0), i32(0), i32(0)
  b.dsEff = i32(1)
  b.hw = b.ws + (S - 1)
  b.hp = (rows + (R - 1)) * b.hw
  return b
end

-- ---- halo loader ----------------------------------------------------------------------------------
-- K2HaloLoad: VEC channels of PASSES halo pixels per thread, zero outside the input (offsets selected by
-- masks, not lane branches). Pixel-major LDS: buf[pix * LDC + c]. Raw = VEC * sizeof(T) bytes.
-- opts: T, BC, VEC, THREADS, HALO, KD, large (K2_LARGE windows), run (run-tile init).
function M.loader(P, b, tid, o)
  local L = {}
  local SZ = M.bytes(o.T)
  L.T, L.SZ, L.VEC = o.T, SZ, o.VEC
  L.RB = o.VEC * SZ
  L.raw = L.RB == 16 and "vec<i32,4>" or L.RB == 8 and "vec<i32,2>" or L.RB == 4 and "i32" or "i16"
  local PT = o.BC // o.VEC
  local PPP = o.THREADS // PT
  L.PASSES = (o.HALO + PPP - 1) // PPP
  L.PPP = PPP
  jitkc.require(o.BC % o.VEC == 0 and o.THREADS % PT == 0, "k2: halo load shape")
  L.kv = (tid % PT) * o.VEC
  L.prow = tid / PT
  L.hp = b.hp
  L.cIn = P.c
  L.large = o.large
  L.KD = o.KD
  L.hOff, L.taps = {}, {}
  local hp = b.hp
  if o.large then
    -- Windows from the halo's first row of the plane (it may lie in the padding): offsets stay 32-bit.
    local step = (P.hi * P.wi):cast("i64") * P.c:cast("i64")
    L.step = step
    L.img = b.img:cast("i64") * (P.di:cast("i64") * step)
    if o.run then
      L.from0 = (b.dF - P.pad_d):cast("i64") * step
    else
      L.from0 = (b.oh0 - P.pad_h):cast("i64") * (P.wi * P.c):cast("i64")
      if o.KD == 1 then L.rsrc0 = M.window(P.x, L.img + L.from0, SZ) end
    end
  else
    L.planeElems = P.hi * P.wi * P.c
    local base = (b.img:cast("i64") * P.di:cast("i64")) * L.planeElems:cast("i64")
    local xb = P.x:at(base)
    L.rsrc = buffer.resource(xb, P.di * L.planeElems * SZ)
  end
  for p = 0, L.PASSES - 1 do
    local pix = L.prow + p * PPP
    local hh = pix / b.hw
    if o.run then
      local vr = b.r0 + hh
      local d = vr / P.th
      local ih = vr - d * P.th - P.pad_h
      local iw = b.sx + pix - hh * b.hw - P.pad_w
      local inr = jitkc.and_(pix:lt(hp), jitkc.and_(ih:ult(P.hi), iw:ult(P.wi)))
      local bits = i32(0)
      for t = 0, o.KD - 1 do
        local ok = jitkc.and_(inr, (d + t - P.pad_d):ult(P.di))
        bits = bits | (jitkc.select(ok, i32(1), i32(0)) << t)
      end
      L.taps[p] = bits
      local planeOff = o.large and (d - b.dF) or (d - P.pad_d)
      L.hOff[p] = jitkc.select(inr, (planeOff * P.hi + ih) * P.wi * P.c + iw * P.c, i32(0))
    else
      local ww = pix - hh * b.hw
      local ih = b.oh0 - P.pad_h + hh
      local iw = b.ow0 - P.pad_w + ww
      local inr = jitkc.and_(pix:lt(hp), jitkc.and_(ih:ult(P.hi), iw:ult(P.wi)))
      local rowv = o.large and hh or ih
      L.hOff[p] = jitkc.select(inr, (rowv * P.wi + iw) * P.c, i32(-1))
    end
  end
  local OOB = i32(M.OOB)
  -- Input plane id (in range), channel chunk start c0: PASSES raw loads (a 1-based list).
  function L.load(id, c0)
    local c = c0 + L.kv
    local live = c:lt(L.cIn)
    local r = {}
    local rsrc, base
    if L.large then
      if L.KD == 1 then
        rsrc = L.rsrc0
      else
        rsrc = M.window(P.x, L.img + L.from0 + id:cast("i64") * L.step, SZ)
      end
      base = c
    else
      rsrc = L.rsrc
      base = id * L.planeElems + c
    end
    for p = 0, L.PASSES - 1 do
      local m = jitkc.and_(live, L.hOff[p]:ge(0))
      local off = (base + L.hOff[p]) * SZ
      r[p + 1] = rsrc:load(jitkc.select(m, off, OOB), L.raw)
    end
    -- Keeps the loads where they are issued (otherwise sunk to their LDS stores).
    jitkc.asm("", "~{memory}", "void", {side_effects = true})
    return r
  end
  -- Run tiles: depth tap t (device i32), channel chunk c0.
  function L.load_run(t, c0)
    local c = c0 + L.kv
    local live = c:lt(L.cIn)
    local r = {}
    local rsrc, base
    if L.large then
      rsrc = M.window(P.x, L.img + L.from0 + t:cast("i64") * L.step, SZ)
      base = c
    else
      rsrc = L.rsrc
      base = t * L.planeElems + c
    end
    for p = 0, L.PASSES - 1 do
      local m = jitkc.and_(live, ((L.taps[p] >> t) & 1):ne(0))
      local off = (base + L.hOff[p]) * SZ
      r[p + 1] = rsrc:load(jitkc.select(m, off, OOB), L.raw)
    end
    jitkc.asm("", "~{memory}", "void", {side_effects = true})
    return r
  end
  -- Zero registers (the "no load" side of a uniform branch).
  function L.zero()
    local r = {}
    local z = L.raw == "i32" and i32(0) or L.raw == "i16" and jitkc.const("i16", 0)
      or jitkc.splat(i32(0), L.RB // 4)
    for p = 1, L.PASSES do r[p] = z end
    return r
  end
  -- Pixel-major store into `lds` (ptr<T,lds>) at element `base` (+ pix * LDC + kv).
  function L.store_pixels(lds, base, LDC, r)
    local VT = L.VEC == 1 and L.T or ("vec<" .. L.T .. "," .. L.VEC .. ">")
    for p = 0, L.PASSES - 1 do
      local pix = L.prow + p * PPP
      jitkc.if_(pix:lt(L.hp), function()
        local at = base + pix * LDC + L.kv
        if (LDC * SZ) % 16 == 0 or L.RB < 16 then
          lds:store(at, r[p + 1]:bitcast(VT), M.align_of(L.RB))
        else
          -- 8-byte row pitch: two 8-byte stores (a row starts 8-byte aligned only).
          local H = "vec<" .. L.T .. "," .. (8 // SZ) .. ">"
          local lo = jitkc.vec(r[p + 1]:extract(0), r[p + 1]:extract(1)):bitcast(H)
          local hi = jitkc.vec(r[p + 1]:extract(2), r[p + 1]:extract(3)):bitcast(H)
          lds:store(at, lo, 8)
          lds:store(at + 8 // SZ, hi, 8)
        end
      end)
    end
  end
  -- Channel-major fp32 store (FMA kernel): buf[c * LDH + pix].
  function L.store_channels(lds, base, LDH, r)
    for p = 0, L.PASSES - 1 do
      local pix = L.prow + p * PPP
      jitkc.if_(pix:lt(L.hp), function()
        local v = L.VEC == 1 and r[p + 1]:bitcast(L.T) or r[p + 1]:bitcast("vec<" .. L.T .. "," .. L.VEC .. ">")
        for e = 0, L.VEC - 1 do
          local x = L.VEC == 1 and v or v:extract(e)
          if L.T ~= "f32" then x = x:cast("f32") end
          lds:store(base + (L.kv + e) * LDH + pix, x)
        end
      end)
    end
  end
  return L
end

-- ---- channels-first halo loader ---------------------------------------------------------------------
-- K2HaloLoadCf (CF 1, 16-bit, packed N C D H W input): a task is RW = 2 consecutive columns of 8 channel rows of
-- one halo row, one dword per channel row, from the RW-aligned column at or left of the halo's first column (the
-- planner keeps image widths even, so a run lies wholly inside or outside its row). The store transposes the
-- 8 x 2 block in registers and writes 2 pixel granules of 8 channels into the pixel-major stage of M.loader
-- (columns outside the halo are dropped). Same interface as M.loader: load(plane, c0), zero(), store_pixels.
-- Tasks: k2CfTasks, the most a BM-pixel tile with halo tiles at least 8 columns wide needs.
-- opts: T, BC, THREADS, BM, R, S, large.
function M.loader_cf(P, b, tid, o)
  local L = {}
  local SZ = M.bytes(o.T)
  jitkc.require(SZ == 2 and o.BC % 8 == 0, "k2: channels-first halo tiles are 16-bit, whole 8-channel groups")
  local RW = 2
  local CG = o.BC // 8
  local TASKS = 0
  for tw = 8, o.BM do
    local th = math.max(1, o.BM // tw)
    TASKS = math.max(TASKS, (th + o.R - 1) * ((RW - 1 + tw + o.S - 1 + RW - 1) // RW) * CG)
  end
  local PASSES = (TASKS + o.THREADS - 1) // o.THREADS
  L.large = o.large
  local planeElems = P.hi * P.wi
  local chanElems = P.di * planeElems
  local iw0 = b.ow0 - P.pad_w
  local xoff = iw0 & 1
  local runs = (xoff + b.hw + RW - 1) / RW
  local hh = b.hp / b.hw
  local imgBase = b.img:cast("i64") * (P.c:cast("i64") * chanElems:cast("i64"))
  local rowFrom = (b.oh0 - P.pad_h) * P.wi
  if not o.large then
    L.rsrc = buffer.resource(P.x:at(imgBase), P.c * chanElems * SZ)
  end
  local cg8, x0, lpix, sOff = {}, {}, {}, {}
  for p = 0, PASSES - 1 do
    local t = tid + p * o.THREADS
    local xr = t % runs
    local rest = t / runs
    local cg = rest % CG
    local h = rest / CG
    local ih = b.oh0 - P.pad_h + h
    local iw = iw0 - xoff + RW * xr
    local live = h:lt(hh)
    cg8[p] = jitkc.select(live, cg * 8, i32(-1))
    x0[p] = RW * xr - xoff
    lpix[p] = h * b.hw + x0[p]
    local inb = jitkc.and_(live, jitkc.and_(ih:ult(P.hi), iw:ult(P.wi)))
    sOff[p] = jitkc.select(inb, (o.large and h or ih) * P.wi + iw, i32(-1))
  end
  local OOB = i32(M.OOB)
  -- Input plane id, channel chunk start c0: PASSES x 8 dwords (a 1-based list).
  function L.load(id, c0)
    local rsrc
    if o.large then
      -- The window of channel c0's plane id from the halo's first row: a chunk's channel rows stay 32-bit.
      rsrc = M.window(P.x, imgBase + c0:cast("i64") * chanElems:cast("i64")
                           + id:cast("i64") * planeElems:cast("i64") + rowFrom:cast("i64"), SZ)
    else
      rsrc = L.rsrc
    end
    local zero = jitkc.opaque(i32(0), "s")
    local r = {}
    for p = 0, PASSES - 1 do
      local c = c0 + cg8[p]
      local task = jitkc.and_(cg8[p]:ge(0), sOff[p]:ge(0))
      local base
      if o.large then
        base = (cg8[p] * chanElems + sOff[p] + zero) * SZ
      else
        base = (c * chanElems + id * planeElems + sOff[p]) * SZ
      end
      for i = 0, 7 do
        local ok = jitkc.and_(task, (c + i):lt(P.c))
        r[#r + 1] = rsrc:load(jitkc.select(ok, base + i * chanElems * SZ, OOB), "i32")
      end
    end
    jitkc.asm("", "~{memory}", "void", {side_effects = true})
    return r
  end
  function L.zero()
    local r = {}
    for k = 1, PASSES * 8 do r[k] = i32(0) end
    return r
  end
  -- Pixel-major: lds[base + pix * LDC + c].
  function L.store_pixels(lds, base, LDC, r)
    local l32 = lds:bitcast("ptr<i32,lds>")
    for p = 0, PASSES - 1 do
      jitkc.if_(cg8[p]:ge(0), function()
        for j = 0, RW - 1 do
          local x = x0[p] + j
          jitkc.if_(x:ult(b.hw), function()
            local g = jitkc.splat(i32(0), 4)
            for e = 0, 3 do
              local lo, hi = r[p * 8 + 2 * e + 1], r[p * 8 + 2 * e + 2]
              local v
              if j == 0 then
                v = (lo & 0xFFFF) | (hi << 16)
              else
                v = jitkc.ushr(lo, i32(16)) | (hi & i32(-65536))
              end
              g = g:insert(e, v)
            end
            l32:store((base + (lpix[p] + j) * LDC + cg8[p]) / 2, g, 16)
          end)
        end
      end)
    end
  end
  return L
end

-- ---- state lists ----------------------------------------------------------------------------------
-- Device state carried through loops and branches is a flat list; these helpers build and split it.
function M.flat(...)
  local out = {}
  for _, part in ipairs({...}) do
    for i = 1, #part do out[#out + 1] = part[i] end
  end
  return out
end
function M.slice(list, from, n)
  local out = {}
  for i = 1, n do out[i] = list[from + i - 1] end
  return out
end

-- ---- main-loop driver -------------------------------------------------------------------------------
-- k2Drive. Double-buffered halo: each step waits on one barrier, multiplies the current stage (the next
-- step's halo loads go out inside the chunk, pf), then stores the registers to the other stage.
--   ring 1: the block's input planes od0 - pd + j stream once through KD rotating accumulator sets (output
--     plane l gets input plane l + t with depth tap t, in set l % KD); the plane loop is unrolled by KD, so
--     every set index is a compile-time constant. Set (u + 1) % KD finishes after plane jj and is stored.
--   ring 0: one set; output plane l stages its KD input planes in turn (tap order), skipping taps outside
--     the input. Run tiles take this order with one "plane" (dL) and the depth taps that reach the input.
-- The cursor always points at the next step (closed forms of the original's skip loops: the valid planes,
-- and the valid (plane, tap) pairs, are contiguous ranges).
-- o: P, b, ld, KD, RING, RUN, nCh, cb, BC, SLOT, NBT, X (kernel state and callbacks: init, pack, unpack,
-- chunk, commit, store, [prologue]).
function M.drive(o)
  local P, b, ld, X = o.P, o.b, o.ld, o.X
  local KD, nCh, cb, BC = o.KD, o.nCh, o.cb, o.BC
  local NCUR = o.RING == 1 and 2 or 3
  local function pack(st)
    local l = {st.stage}
    for k = 1, NCUR do l[#l + 1] = st.cur[k] end
    for _, v in ipairs(X.pack(st.x)) do l[#l + 1] = v end
    return l
  end
  local function unpack(l)
    local st = {stage = l[1], cur = {}}
    for k = 1, NCUR do st.cur[k] = l[1 + k] end
    st.x = X.unpack(M.slice(l, 2 + NCUR, #l - 1 - NCUR))
    return st
  end
  local function copyx(x)
    local c = {}
    for k, v in pairs(x) do
      if type(v) == "table" then
        local t = {}
        for kk, vv in pairs(v) do t[kk] = vv end
        c[k] = t
      else
        c[k] = v
      end
    end
    return c
  end
  local function copy(st)
    local c = {stage = st.stage, cur = {}, x = copyx(st.x)}
    for k = 1, NCUR do c.cur[k] = st.cur[k] end
    return c
  end
  -- A uniform branch over the whole state: body(copy) gives the new state; the else side keeps it.
  local function branch(cond, body, st)
    local keep = pack(st)
    return unpack({jitkc.if_(cond, function() return table.unpack(pack(body(copy(st)))) end,
                             function() return table.unpack(keep) end)})
  end
  local function step(st, cc, more, loadNext, adv, dts, act, setOf, nx)
    jitkc.barrier("lds")
    local stageBase = st.stage * o.SLOT
    local function pf()
      return {jitkc.if_(more, function() return table.unpack(loadNext()) end,
                        function() return table.unpack(ld.zero()) end)}
    end
    local regs = X.chunk(st.x, stageBase, cc, pf, dts, act, setOf, nx)
    local nstage = 1 - st.stage
    jitkc.if_(more, function() X.commit(nstage, regs) end)
    st.cur = adv(st.cur, more)
    st.stage = nstage
    return st
  end

  if o.RING == 1 then
    local first = b.od0 - P.pad_d
    local planes = b.dsEff + (KD - 1)
    local jlo = jitkc.max(i32(0), i32(0) - first)
    local jhi = jitkc.min(planes, P.di - first)
    local function advance(cur, more)
      local cj, ccur = cur[1], cur[2]
      local ccn = ccur + 1
      local wrap = ccn:eq(nCh)
      local jn = jitkc.select((cj + 1):ge(jhi), planes, cj + 1)
      local ncj = jitkc.select(wrap, jn, cj)
      local ncc = jitkc.select(wrap, i32(0), ccn)
      return {jitkc.select(more, ncj, cj), jitkc.select(more, ncc, ccur)}
    end
    local cj0 = jitkc.select(jlo:lt(jhi), jlo, planes)
    local has = cj0:lt(planes)
    jitkc.if_(has, function() X.commit(0, ld.load(first + cj0, cb * BC)) end)
    local st = {stage = i32(0), cur = advance({cj0, i32(0)}, has), x = X.init()}
    local dts = {}
    for t = 1, KD do dts[t] = t - 1 end
    if X.prologue then X.prologue(dts) end
    jitkc.for_(i32(0), planes, KD, pack(st), function(j0, ...)
      local s0 = unpack({...})
      for u = 0, KD - 1 do
        local jj = j0 + u
        local function planeBody(sp)
          local function chunks(sc)
            return unpack({jitkc.for_(i32(0), nCh, 1, pack(sc), function(cc, ...)
              local s1 = unpack({...})
              local cj, ccur = s1.cur[1], s1.cur[2]
              local more = cj:lt(planes)
              local act = {}
              if KD > 1 then
                for t = 1, KD do act[t] = jitkc.and_((jj - (t - 1)):ge(0), (jj - (t - 1)):lt(b.dsEff)) end
              end
              local function setOf(t) return (u - (t - 1) + KD) % KD end
              local function nx() return i32(0), ccur, more end
              local s2 = step(s1, cc, more, function() return ld.load(first + cj, (cb + ccur) * BC) end,
                              advance, dts, act, setOf, nx)
              return table.unpack(pack(s2))
            end)})
          end
          sp = branch((first + jj):ult(P.di), chunks, sp)
          if KD > 1 then
            sp = branch(jj:ge(KD - 1), function(sq)
              X.store(sq.x, (u + 1) % KD, b.od0 + jj - (KD - 1), sq.stage)
              return sq
            end, sp)
          else
            X.store(sp.x, 0, b.od0 + jj, sp.stage)
          end
          return sp
        end
        if KD > 1 then
          s0 = branch(jj:lt(planes), planeBody, s0)
        else
          s0 = planeBody(s0)
        end
      end
      return table.unpack(pack(s0))
    end)
    return
  end

  local ds = b.dsEff
  local firstT = o.RUN ~= 0 and (b.dL - P.pad_d) or (b.od0 - P.pad_d)
  local diT = o.RUN ~= 0 and (P.di + b.dL - b.dF) or P.di
  local function clampK(v) return jitkc.min(jitkc.max(v, i32(0)), i32(KD)) end
  local function tlo(l) return clampK(i32(0) - firstT - l) end
  local function thi(l) return clampK(diT - firstT - l) end
  local llo = jitkc.max(i32(0), i32(1 - KD) - firstT)
  local lhi = jitkc.min(ds, diT - firstT)
  local function advance(cur, more)
    local l, t, cc = cur[1], cur[2], cur[3]
    local ccn = cc + 1
    local wrap = ccn:eq(nCh)
    local tn = t + 1
    local nextl = tn:ge(thi(l))
    local l2 = l + 1
    l2 = jitkc.select(l2:ge(lhi), ds, l2)
    local t2 = jitkc.select(l2:lt(ds), tlo(l2), i32(0))
    local nl = jitkc.select(wrap, jitkc.select(nextl, l2, l), l)
    local nt = jitkc.select(wrap, jitkc.select(nextl, t2, tn), t)
    local ncc = jitkc.select(wrap, i32(0), ccn)
    return {jitkc.select(more, nl, l), jitkc.select(more, nt, t), jitkc.select(more, ncc, cc)}
  end
  local function loadAt(l, t, cc)
    if o.RUN ~= 0 then return ld.load_run(t, (cb + cc) * BC) end
    return ld.load(firstT + l + t, (cb + cc) * BC)
  end
  local l0 = jitkc.select(llo:lt(lhi), llo, ds)
  local has = l0:lt(ds)
  local t0 = jitkc.select(has, tlo(l0), i32(0))
  jitkc.if_(has, function() X.commit(0, loadAt(l0, t0, i32(0))) end)
  local st = {stage = i32(0), cur = advance({l0, t0, i32(0)}, has), x = X.init()}
  if X.prologue then X.prologue({t0}) end
  -- One depth tap t of output plane l: its chunks, when its input plane lies in the input. The tap is a
  -- device loop (as the original's runtime tap loop), so its weight offsets are formed once per tap rather
  -- than held as one loop invariant per (tap, step).
  local function tapBody(sp, l, t)
    local function chunks(sc)
      return unpack({jitkc.for_(i32(0), nCh, 1, pack(sc), function(cc, ...)
        local s1 = unpack({...})
        local cl, ct, ccur = s1.cur[1], s1.cur[2], s1.cur[3]
        local more = cl:lt(ds)
        local function nx() return jitkc.select(more, ct, i32(0)), ccur, more end
        local s2 = step(s1, cc, more, function() return loadAt(cl, ct, ccur) end, advance, {t}, {},
                        function() return 0 end, nx)
        return table.unpack(pack(s2))
      end)})
    end
    return branch((firstT + l + t):ult(diT), chunks, sp)
  end
  jitkc.for_(i32(0), ds, 1, pack(st), function(l, ...)
    local s0 = unpack({...})
    if KD == 1 then
      s0 = tapBody(s0, l, 0)
    else
      s0 = unpack({jitkc.for_(i32(0), i32(KD), 1, pack(s0), function(t, ...)
        return table.unpack(pack(tapBody(unpack({...}), l, t)))
      end)})
    end
    X.store(s0.x, 0, b.od0 + l, s0.stage)
    return table.unpack(pack(s0))
  end)
end

return M
