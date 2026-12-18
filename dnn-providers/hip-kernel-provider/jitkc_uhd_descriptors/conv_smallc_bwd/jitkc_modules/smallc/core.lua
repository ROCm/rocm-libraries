-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- smallc.core: the small-input-channel convolution (port of the hip kernel provider's K8,
-- ConvSmallcCore.h smallcConv / smallcConvFma), shared by conv_smallc_fwd (stems) and
-- conv_smallc_bwd (unit-stride backward data with few dy channels, run as the forward
-- convolution over dy with the filter transposed and reflected by conv_smallc_format).
--
--   local core = jitkc.import("smallc.core")
--   core.conv{dtype, atom, cmax, kd, r, sd, sh (the H/W stride), fm, fn, wm, wq, wn, ep,
--             x, wf, y (pointers: kernel input, formatted weights, output),
--             n, cin, cout, di, hi, wi, dout, ho, wo, pd, ph, pw (i32),
--             xs = {sn (i64), sc, sd, sh, sw (i32)}, ys = {sn (i64), sc, sd, sh, sw (i32)},
--             hook = epilogue hook name or nil, dir = "bwd" for backward data (non-finite rule)}
--
-- GEMM view: D[pixel][n] = sum_k A[pixel][k] B[k][n] over the flattened reduction k = rho SP + s,
-- rho = (c, t, r) a filter row (c < CMAX) and s < SP a column tap (SP = S rounded up to a power of
-- two; the extra taps have zero weights). The block stages its input window [c][t][row][col]
-- (zero outside the image and for c >= cin) and its BN x KP formatted weight rows in LDS once;
-- the whole reduction is a few unrolled MMA steps, no channel loop. A's element (pixel, k) sits at
-- the pixel's window base plus rowOff(rho) + s, so a lane's run of k is a run of adjacent window
-- columns. Square filters (S = R), dilation 1.
--
-- Block (MMA): WM x WQ x WN waves; output tile TH = WM FM rows x TW = 16 WQ columns of one output
-- plane x BN = 16 FN WN output channels; wave (wm, wq, wn) owns FM rows x 16 columns x 16 FN
-- channels. Epilogue ep 0: per wave, each output row through a private LDS slot [n][16 px] and
-- out in the output's layout (columns fastest when ys.sw == 1, else channels fastest). ep 1: the
-- MMA computes the transposed tile D[channel][pixel], so a lane holds adjacent output channels of
-- one pixel, stored straight from registers (16-byte runs for channels-fastest outputs).
-- Block (FMA, f32): 256 threads; NG = BN / FN channel groups x runs of FM adjacent columns of a
-- TH = WM row x TW = 16 WQ column tile, BN = 16 WN; weights staged [kp][n] in f32.
--
-- Addressing: a 64-bit image base, 32-bit buffer offsets inside the image (the caller declines an
-- image of 2^31 bytes or more); output offsets as 64-bit products of 32-bit indices and strides.
-- Accumulation in f32, the reduction in a fixed order inside one block, one rounding at the store.

local M = {}

local buffer = jitkc.import("std.buffer")
local sched = jitkc.import("std.sched")

M.OOB = -2147483648

local function pow2(v)
  local p = 1
  while p < v do p = p * 2 end
  return p
end
M.pow2 = pow2

local function ebytes(dt) return dt == "f32" and 4 or 2 end

-- The matrix atom of a knob vector (nil for "fma").
local function atom_of(kind, dt)
  if kind == "fma" then return nil end
  if kind == "wmma" or kind == "wmma125" then return jitkc.import("std.wmma").atom(dt) end
  local mfma = jitkc.import("std.mfma")
  if kind == "mfma_x32" then return mfma.atom{ab = dt, shape = "16x16x32"} end
  -- gfx908 has no bf16 16x16x16 (.1k) form: its bf16 atom is 16x16x8.
  if dt == "bf16" and target.name == "gfx908" then return mfma.atom{ab = dt, shape = "16x16x8"} end
  return mfma.atom{ab = dt, shape = dt == "f32" and "16x16x4" or "16x16x16"}
end

-- The atom's reduction step (k per MMA), 1 for FMA: the format's row rounding.
function M.ka(kind, dt)
  if kind == "fma" then return 1 end
  if kind == "mfma_x32" then return 32 end
  if kind == "wmma" then return 16 end
  if kind == "wmma125" then return dt == "f32" and 4 or 32 end   -- gfx1250: 16x16x32, exact-fp32 16x16x4
  if dt == "bf16" and target.name == "gfx908" then return 8 end
  return dt == "f32" and 4 or 16
end

local function widen(v, dt) return dt == "f32" and v or v:cast("f32") end
local function narrow(v, dt) return dt == "f32" and v or v:cast(dt) end
local function i64(v) return v:cast("i64") end

-- Stages the input window win[c][t][row][col] (WIN elements) of the block: element
-- (c, t, row, col) <- x(img, c, id0 + t, ih0 + row, iw0 + col), zero outside the image and for
-- c >= cin. One element per thread and pass; (col, line) advance by (CSTEP, LSTEP) per pass.
local function stage_window(p, g, win, xr, id0, ih0, iw0, tid)
  local DT, EB = p.dtype, ebytes(p.dtype)
  local LSTEP, CSTEP = g.THREADS // g.WCOLS, g.THREADS % g.WCOLS
  local s1, s2, s3, s4 = p.xs.sc, p.xs.sd, p.xs.sh, p.xs.sw
  local col0, line0 = tid % g.WCOLS, tid / g.WCOLS
  jitkc.for_(tid, g.WIN, g.THREADS, {col0, line0}, function(e, col, line)
    local row = line % g.WROWS
    local ct = line / g.WROWS
    local t = ct % p.kd
    local c = ct / p.kd
    local id, ih, iw = id0 + t, ih0 + row, iw0 + col
    local ok = jitkc.and_(c:lt(p.cin), jitkc.and_(id:ult(p.di), jitkc.and_(ih:ult(p.hi), iw:ult(p.wi))))
    local off = buffer.masked((c * s1 + id * s2 + ih * s3 + iw * s4) * EB, ok)
    win[e] = xr:load(off, DT)
    local nc = col + CSTEP
    local wrap = nc:ge(g.WCOLS)
    return jitkc.select(wrap, nc - g.WCOLS, nc), line + LSTEP + jitkc.select(wrap, 1, 0)
  end)
end

-- Shared geometry of both kernels.
local function geometry(p, th, tw, kp)
  local g = {}
  g.R, g.S = p.r, p.r
  g.SP = pow2(g.S)
  g.ROWS = p.cmax * p.kd * g.R
  g.TH, g.TW = th, tw
  g.WROWS = (th - 1) * p.sh + (g.R - 1) + 1
  g.WCOLS = ((tw - 1) * p.sh + (g.SP - 1) + 1 + 1) // 2 * 2
  g.TS = g.WROWS * g.WCOLS
  g.CS = p.kd * g.TS
  g.WIN = p.cmax * g.CS
  g.KP = kp
  return g
end

-- The block's output tile origin, from the workgroup id: x walks (column tiles, row tiles, output
-- planes, images), y the output-channel blocks of BN.
local function block_origin(p, g, BN)
  local tilesW = (p.wo + (g.TW - 1)) / g.TW
  local tilesH = (p.ho + (g.TH - 1)) / g.TH
  local bx = jitkc.block_id(0)
  local tq = bx % tilesW
  bx = bx / tilesW
  local tp = bx % tilesH
  bx = bx / tilesH
  local od = jitkc.uniform(bx % p.dout)
  local img = jitkc.uniform(bx / p.dout)
  return img, od, tp * g.TH, tq * g.TW, jitkc.block_id(1) * BN
end

-- The window's buffer over one input image and its origin.
local function input_window(p, g, img, od, oh0, ow0)
  local EB = ebytes(p.dtype)
  local base = p.x:at(i64(img) * p.xs.sn)
  local span = (p.cin - 1) * p.xs.sc + (p.di - 1) * p.xs.sd + (p.hi - 1) * p.xs.sh + (p.wi - 1) * p.xs.sw + 1
  local xr = buffer.resource(base, span * EB)
  return xr, od * p.sd - p.pd, oh0 * p.sh - p.ph, ow0 * p.sh - p.pw
end

-- One output element through the hook (when any) and the rounding.
local function out_value(p, v, coords, valid)
  if p.hook then v = jitkc.epilogue(p.hook, v, coords, valid) end
  return narrow(v, p.dtype)
end

-- The output image plane's base pointer and a 64-bit element offset of (k, oh, ow) in it.
local function out_plane(p, img, od)
  return p.y:at(i64(img) * p.ys.sn + i64(od) * i64(p.ys.sd))
end
local function out_off(p, k, oh, ow)
  return i64(k) * i64(p.ys.sc) + i64(oh) * i64(p.ys.sh) + i64(ow) * i64(p.ys.sw)
end

-- ---------------------------------------------------------------------------------------------
-- Non-finite values follow PyTorch (CPU f64): forward multiplies every real tap with the
-- zero-padded input (0 x inf = NaN over the padding); backward data (p.dir == "bwd", the forward
-- convolution over dy) sums only the products of existing dy with real taps. The kernels also
-- multiply the window's zeros (outside the image, c >= cin) and the zero taps of the format's
-- rounding (columns past S, rows past the filter) with real values. Those extra products can only
-- turn an output non-finite, and a non-finite input or tap in a real product makes its output
-- non-finite too, so the f32 accumulators are the check: when any of a wave's (MMA) or a thread's (FMA)
-- is inf or NaN, that wave or thread computes its own outputs exactly from the staged window and weights
-- instead (one f32 fma a real product, in (c, t, r, s) order). A finite wave pays the exponent test and a
-- ballot (MMA) or a branch (FMA): no barrier, no LDS.

-- Nonzero (an i32 a lane) when any of the f32 scalars or vectors in `vals` is inf or NaN: the
-- exponent field plus one exponent ulp carries into the sign bit exactly when it is all ones. That carry
-- is a signed overflow by design, so the adds wrap (jitkc.ir_flags("wrap")): under the default nsw LLVM may
-- treat the sum as non-negative and fold the sign test to 0.
local function nf_of(vals, nv)
  return jitkc.ir_flags("wrap", function()
    local e = nil
    for _, v in ipairs(vals) do
      if nv == 1 then
        local t = (v:bitcast("i32") & 0x7f800000) + 0x00800000
        e = e and (e | t) or t
      else
        local tv = (v:bitcast("vec<i32," .. nv .. ">") & 0x7f800000) + 0x00800000
        for l = 0, nv - 1 do
          local t = tv:extract(l)
          e = e and (e | t) or t
        end
      end
    end
    return e & -2147483648
  end)
end

-- Outputs computed exactly: rows x cols x chans of the tile, from tile offsets (row0, col0, ch0), the
-- (row, col, chan) triples first, first + step, ... (a thread's, a wave's lanes' or the block's share).
-- wl(n, k) reads formatted weight k (= rho SP + s) of the block's channel n from LDS (f32).
local function exact_outputs(p, g, win, wl, y, img, od, oh0, ow0, nb, id0, ih0, iw0, first, step,
                             rows, cols, chans, row0, col0, ch0)
  local SP = pow2(p.r)
  local i32 = function(v) return jitkc.const("i32", v) end
  jitkc.for_(first, i32(rows * cols * chans), step, function(idx)
    local n = ch0 + idx % chans
    local rest = idx / chans
    local col = col0 + rest % cols
    local row = row0 + rest / cols
    local kk, oh, ow = nb + n, oh0 + row, ow0 + col
    jitkc.if_(jitkc.and_(kk:lt(p.cout), jitkc.and_(oh:lt(p.ho), ow:lt(p.wo))), function()
      -- Device loops kept rolled (unroll = 1): a rare exact path, a few registers and little code.
      local v = jitkc.for_(0, g.ROWS, 1, {jitkc.const("f32", 0.0)}, function(rho, a0)
        local r = rho % p.r
        local ct = rho / p.r
        local t = ct % p.kd
        local c = ct / p.kd
        local wr = row * p.sh + r
        local ok = c:lt(p.cin)
        if p.dir == "bwd" then
          ok = jitkc.and_(ok, jitkc.and_((id0 + t):ult(p.di), (ih0 + wr):ult(p.hi)))
        end
        local base = c * g.CS + t * g.TS + wr * g.WCOLS + col * p.sh
        return jitkc.for_(0, p.r, 1, {a0}, function(s, acc)
          local okc = ok
          if p.dir == "bwd" then okc = jitkc.and_(ok, (iw0 + col * p.sh + s):ult(p.wi)) end
          local xv = widen(win[base + s], p.dtype)
          local wv = wl(n, rho * SP + s)
          return jitkc.select(okc, jitkc.fma(xv, wv, acc), acc)
        end, {unroll = 1})
      end, {unroll = 1})
      y[out_off(p, kk, oh, ow)] = out_value(p, v, {n = img, k = kk, z = od, p = oh, q = ow}, nil)
    end)
  end)
end

-- ---------------------------------------------------------------------------------------------
-- MMA kernel.
local function conv_mma(p)
  local DT, EB = p.dtype, ebytes(p.dtype)
  local A = atom_of(p.atom, DT)
  local WAVE, KA, KPL, DIM, ACC = A.wave, A.k, A.k_per_lane, 16, A.acc_slots
  local W11 = A.kind == "wmma_gfx11"
  local FM, FN, WM, WQ, WN, EP = p.fm, p.fn, p.wm, p.wq, p.wn, p.ep
  local WAVES = WM * WQ * WN
  local THREADS = WAVES * WAVE
  local TH, TW, BN = WM * FM, WQ * DIM, WN * FN * DIM
  local SP = pow2(p.r)
  local ROWS = p.cmax * p.kd * p.r
  local NS = (ROWS * SP + KA - 1) // KA
  local KP = NS * KA
  local g = geometry(p, TH, TW, KP)
  g.THREADS = THREADS
  local V = 16 // EB
  assert(KP % V == 0, "smallc: weight rows move by 16 bytes")
  local KPS = KP + V                      -- padded weight row in LDS
  local SLOT = DIM * FN * DIM             -- per-wave epilogue slot
  jitkc.require(KPL >= SP and KPL % SP == 0 or KPL < SP and SP % KPL == 0, "smallc: lane runs align with filter rows")
  -- Register epilogue: fragment rows read the weight rows permuted so that a lane's stored run is 8
  -- adjacent channels (16-bit MFMA pairs fragments; gfx11 WMMA un-weaves its interleaved rows).
  local PAIRS = EP ~= 0 and not W11 and ACC == 4 and EB == 2 and FN % 2 == 0
  local UNWEAVE = EP ~= 0 and W11

  local win = jitkc.lds(DT, (g.WIN * EB + 15) // 16 * 16 // EB, {name = "win"})
  local wl = jitkc.lds(DT, BN * KPS, {name = "wl"})
  local slots = EP == 0 and jitkc.lds(DT, WAVES * SLOT, {name = "slot"}) or nil

  local tid = jitkc.thread_id(0)
  local lane = tid % WAVE
  local wave = tid / WAVE
  local wm, wq, wn = wave % WM, (wave / WM) % WQ, wave / (WM * WQ)
  local ln = A:lanes(lane)
  local l16 = lane % DIM
  -- This lane's K group (MFMA: lane / 16; gfx12, gfx1250: the half, a contiguous run of KPL as the original's
  -- K1Wmma125; gfx11: every lane holds all of K).
  local SPLIT = A.kind == "wmma_gfx12" or A.kind == "wmma_gfx1250"
  local G = WAVE // DIM
  if A.kind == "wmma_gfx11" then G = 1 elseif SPLIT then G = 2 end
  local grp = A.kind == "mfma" and ln.grp or (SPLIT and ln.half or nil)
  local is_grp = {}
  for q = 1, G - 1 do is_grp[q] = grp:eq(q) end
  -- A device value holding f(group) of this lane, f a jkl function of the group (constants).
  local function per_group(f)
    local v = f(0)
    if G == 1 then return v end
    local d = jitkc.const("i32", v)
    for q = 1, G - 1 do
      local fq = f(q)
      if fq ~= v then d = jitkc.select(is_grp[q], jitkc.const("i32", fq), d) end
    end
    return d
  end

  local img, od, oh0, ow0, nb = block_origin(p, g, BN)
  local xr, id0, ih0, iw0 = input_window(p, g, img, od, oh0, ow0)
  stage_window(p, g, win, xr, id0, ih0, iw0, tid)
  -- Weights: BN formatted rows of KP, 16 bytes a move.
  local VT = "vec<" .. DT .. "," .. V .. ">"
  local wsrc = p.wf:at(i64(nb) * KP)
  jitkc.for_(tid, BN * (KP // V), THREADS, function(e)
    local n = e / (KP // V)
    local kv = (e % (KP // V)) * V
    wl:store(n * KPS + kv, wsrc:load(n * KP + kv, VT, 16), 16)
  end)
  jitkc.barrier("lds")

  local zero = A:zero_acc()
  local acc = {}
  for i = 0, FM - 1 do
    acc[i] = {}
    for j = 0, FN - 1 do acc[i][j] = zero end
  end

  -- Weight row of fragment j's B row m (a lane's l16).
  local function bRow(j, m)
    if PAIRS then return (j // 2) * 32 + 8 * (m >> 2) + 4 * (j & 1) + (m & 3) end
    if UNWEAVE then return j * 16 + 8 * (m & 1) + (m >> 1) end
    return j * 16 + m
  end
  local brow = {}
  for j = 0, FN - 1 do brow[j] = (wn * (FN * DIM) + bRow(j, l16)) * KPS end
  local kb = A:k0(ln)
  local BAL = math.min(16, KPL * EB)

  -- Window offset of filter row rho (padding rows: zero weights, any in-window element).
  local function rowOff(rho)
    if rho >= ROWS then return 0 end
    local r = rho % p.r
    local ct = rho // p.r
    local t = ct % p.kd
    local c = ct // p.kd
    return c * g.CS + t * g.TS + r * g.WCOLS
  end
  -- A runs: whole rows (KPL >= SP: KPL / SP runs of SP taps) or part of one row (KPL < SP).
  local RUNS = KPL >= SP and KPL // SP or 1
  local RUNLEN = KPL >= SP and SP or KPL
  local AAL = (EB == 4 or p.sh % 2 == 0) and 4 or EB
  local RT = "vec<" .. DT .. "," .. RUNLEN .. ">"
  local pbase = (wm * (FM * p.sh)) * g.WCOLS + (wq * DIM + l16) * p.sh

  for st = 0, NS - 1 do
    -- A fresh (opaque) pixel base per step: the window offsets are constants, so the compiler would
    -- otherwise merge the steps' identical fragment loads and keep them live across the unrolled
    -- reduction.
    local pb = jitkc.opaque(pbase)
    sched.fence(0)
    local bf = {}
    for j = 0, FN - 1 do bf[j] = A:operand(wl:load(brow[j] + st * KA + kb, A.frag_type, BAL)) end
    local offs = {}
    for jr = 0, RUNS - 1 do
      offs[jr] = per_group(function(q)
        local k0 = st * KA + q * KPL
        if KPL >= SP then return rowOff(k0 // SP + jr) end
        return rowOff(k0 // SP) + (k0 % SP)
      end)
    end
    for i = 0, FM - 1 do
      local runs = {}
      for jr = 0, RUNS - 1 do
        local o = pb + (i * p.sh * g.WCOLS) + offs[jr]
        runs[jr + 1] = RUNLEN == 1 and win[o] or win:load(o, RT, math.min(AAL, RUNLEN * EB))
      end
      if RUNLEN == 1 and #runs > 1 then runs = {jitkc.vec(table.unpack(runs))} end
      while #runs > 1 do                   -- whole runs side by side, pairwise
        local joined = {}
        for q = 1, #runs, 2 do joined[#joined + 1] = jitkc.concat(runs[q], runs[q + 1]) end
        runs = joined
      end
      local af = A:operand(runs[1])
      for j = 0, FN - 1 do
        if EP == 0 then acc[i][j] = A:mma(af, bf[j], acc[i][j])
        else acc[i][j] = A:mma(bf[j], af, acc[i][j]) end
      end
      sched.fence(0)                       -- one A fragment live at a time
    end
  end

  local y = out_plane(p, img, od)
  local zero_k = nb + wn * (FN * DIM)       -- this wave's first output channel
  local function slot_epilogue()
    -- Epilogue through the wave's LDS slot [n][16 columns]: each output row of the wave's fragments
    -- is written rounded, then stored in the output's layout (columns fastest when ys.sw == 1,
    -- channels fastest otherwise).
    local slot = wave * SLOT
    local colFast = p.ys.sw:eq(1)
    for i = 0, FM - 1 do
      local oh = oh0 + wm * FM + i
      for j = 0, FN - 1 do
        local kk = zero_k + j * DIM + l16
        for e = 0, ACC - 1 do
          local px = A:c_row(ln, e)
          local ow = ow0 + wq * DIM + px
          local valid = p.hook and jitkc.and_(kk:lt(p.cout), jitkc.and_(oh:lt(p.ho), ow:lt(p.wo))) or nil
          slots[slot + (j * DIM + l16) * DIM + px] =
            out_value(p, acc[i][j]:extract(e), {n = img, k = kk, z = od, p = oh, q = ow}, valid)
        end
      end
      jitkc.barrier("wave")
      for it = 0, SLOT // WAVE - 1 do
        local e = lane + it * WAVE
        local n = jitkc.select(colFast, e / DIM, e % (FN * DIM))
        local px = jitkc.select(colFast, e % DIM, e / (FN * DIM))
        local ow = ow0 + wq * DIM + px
        local kk = zero_k + n
        jitkc.if_(jitkc.and_(oh:lt(p.ho), jitkc.and_(ow:lt(p.wo), kk:lt(p.cout))), function()
          y[out_off(p, kk, oh, ow)] = slots[slot + n * DIM + px]
        end)
      end
      jitkc.barrier("wave")
    end
  end
  local accs = {}
  for i = 0, FM - 1 do
    for j = 0, FN - 1 do accs[#accs + 1] = acc[i][j] end
  end
  local wt = "i" .. target.wave_size
  local any = jitkc.intrinsic("llvm.amdgcn.ballot." .. wt, wt, nf_of(accs, ACC):ne(0))
  jitkc.if_(any:ne(0), function()
    exact_outputs(p, g, win, function(n, k) return widen(wl[n * KPS + k], DT) end, y, img, od, oh0, ow0, nb,
                  id0, ih0, iw0, lane, WAVE, FM, DIM, FN * DIM, wm * FM, wq * DIM, wn * (FN * DIM))
  end, function()
  if EP ~= 0 then
    -- Straight from registers: lane holds channels zero_k + bRow(j, c_row(e)) of pixel
    -- ow0 + wq 16 + l16. Where a store group's channels are adjacent (VW of them over GS
    -- fragments), the output is channels-fastest and the address aligned: one vector store.
    local GS = PAIRS and 2 or 1
    local VW = (PAIRS or UNWEAVE) and 8 or ACC
    local RUN = not W11 or UNWEAVE
    local VO = "vec<" .. DT .. "," .. VW .. ">"
    local vec = nil
    if RUN then
      local addr = y:bitcast("i64")
      vec = jitkc.and_(p.ys.sc:eq(1), jitkc.and_((p.ys.sh % VW):eq(0),
            jitkc.and_((p.ys.sw % VW):eq(0), (addr % (VW * EB)):eq(0))))
    end
    local ow = ow0 + wq * DIM + l16
    for i = 0, FM - 1 do
      local oh = oh0 + wm * FM + i
      jitkc.if_(jitkc.and_(oh:lt(p.ho), ow:lt(p.wo)), function()
        local yp = y:at(i64(oh) * i64(p.ys.sh) + i64(ow) * i64(p.ys.sw))
        for gs = 0, FN // GS - 1 do
          local k0 = zero_k + bRow(gs * GS, A:c_row(ln, 0))
          local function scalar_stores()
            for t = 0, GS * ACC - 1 do
              local j = gs * GS + t // ACC
              local kk = zero_k + bRow(j, A:c_row(ln, t % ACC))
              local ok = kk:lt(p.cout)
              jitkc.if_(ok, function()
                yp[i64(kk) * i64(p.ys.sc)] = out_value(p, acc[i][j]:extract(t % ACC),
                  {n = img, k = kk, z = od, p = oh, q = ow}, ok)
              end)
            end
          end
          if vec then
            jitkc.if_(jitkc.and_(vec, (k0 + VW):le(p.cout)), function()
              local vals = {}
              for t = 0, VW - 1 do
                local j = gs * GS + t // ACC
                vals[t + 1] = out_value(p, acc[i][j]:extract(t % ACC),
                  {n = img, k = k0 + t, z = od, p = oh, q = ow}, nil)
              end
              yp:store(i64(k0), jitkc.vec(table.unpack(vals)), VW * EB)
            end, scalar_stores)
          else
            scalar_stores()
          end
        end
      end)
    end
    return
  end
  slot_epilogue()
  end)
end

-- ---------------------------------------------------------------------------------------------
-- FMA kernel (f32): 256 threads; thread (channel group g, pixel run) owns FN channels x FM
-- adjacent columns of one tile row.
local function conv_fma(p)
  local DT, EB = p.dtype, ebytes(p.dtype)
  jitkc.require(DT == "f32", "smallc: the FMA kernel is f32")
  local THREADS = 256
  local FM, FN, WM, WQ, WN = p.fm, p.fn, p.wm, p.wq, p.wn
  local SP = pow2(p.r)
  local ROWS = p.cmax * p.kd * p.r
  local KP = ROWS * SP
  local TH, TW, BN = WM, WQ * 16, WN * 16
  local NG = BN // FN
  local RUNS = THREADS // NG
  jitkc.require(BN % FN == 0 and THREADS % NG == 0 and RUNS * FM == TH * TW and TW % FM == 0,
                "smallc: the FMA threads cover the tile exactly")
  local g = geometry(p, TH, TW, KP)
  g.THREADS = THREADS
  local BNS = BN + 4                      -- padded weight row ([kp][n]), f32
  local win = jitkc.lds(DT, (g.WIN * EB + 15) // 16 * 16 // EB, {name = "win"})
  local wl = jitkc.lds("f32", KP * BNS, {name = "wl"})

  local tid = jitkc.thread_id(0)
  local img, od, oh0, ow0, nb = block_origin(p, g, BN)
  local xr, id0, ih0, iw0 = input_window(p, g, img, od, oh0, ow0)
  stage_window(p, g, win, xr, id0, ih0, iw0, tid)
  -- The pre-pass wrote this block's rows by k ([kp][BN]): copy them as they lie.
  local wsrc = p.wf:at(i64(nb) * KP)
  jitkc.for_(tid, BN * KP // 4, THREADS, function(e)
    local kp = e / (BN // 4)
    local n = (e % (BN // 4)) * 4
    wl:store(kp * BNS + n, wsrc:load(e * 4, "vec<f32,4>", 16), 16)
  end)
  jitkc.barrier("lds")

  -- Channel group per run of RUNS threads, so a wave's weight reads are one address (broadcast).
  local grp = tid / RUNS
  local run = tid % RUNS
  local prow = run / (TW // FM)
  local pcol = (run % (TW // FM)) * FM
  local xb = prow * (p.sh * g.WCOLS) + pcol * p.sh
  local wb = grp * FN
  local XS = (FM - 1) * p.sh + (p.r - 1) + 1
  local init = {}
  for q = 1, FM * FN do init[q] = jitkc.const("f32", 0.0) end
  -- The reduction over filter rows rho = (c, t, r), each row's S taps unrolled.
  local fin = {jitkc.for_(0, ROWS, 1, init, function(rho, ...)
    local a = {...}
    local r = rho % p.r
    local ct = rho / p.r
    local t = ct % p.kd
    local c = ct / p.kd
    local xrow = xb + c * g.CS + t * g.TS + r * g.WCOLS
    local xv = {}
    -- The window row in 8-byte pairs when xrow is even: WCOLS and the planes are, and the run's
    -- first column pcol sh is when FM sh is.
    local PAIR = (FM * p.sh) % 2 == 0
    for q = 0, XS - 1, PAIR and 2 or 1 do
      if PAIR and q + 1 < XS then
        local v2 = win:load(xrow + q, "vec<f32,2>", 8)
        xv[q], xv[q + 1] = v2:extract(0), v2:extract(1)
      else
        xv[q] = win[xrow + q]
      end
    end
    for s = 0, p.r - 1 do
      local wrow = (rho * SP + s) * BNS + wb
      local wv = {}
      for j = 0, FN - 1, 4 do
        local n = math.min(4, FN - j)
        local v = n == 1 and wl[wrow + j] or wl:load(wrow + j, "vec<f32," .. n .. ">", 4 * n)
        for u = 0, n - 1 do wv[j + u] = n == 1 and v or v:extract(u) end
      end
      for m = 0, FM - 1 do
        for j = 0, FN - 1 do
          local q = m * FN + j + 1
          a[q] = jitkc.fma(xv[m * p.sh + s], wv[j], a[q])
        end
      end
    end
    return table.unpack(a)
  end)}

  local y = out_plane(p, img, od)
  local oh = oh0 + prow
  local k0 = nb + wb
  local ow0t = ow0 + pcol
  local function val(m, j, k, ow)
    return out_value(p, fin[m * FN + j + 1], {n = img, k = k, z = od, p = oh, q = ow}, nil)
  end
  jitkc.if_(nf_of(fin, 1):ne(0), function()
    exact_outputs(p, g, win, function(n, k) return wl[k * BNS + n] end, y, img, od, oh0, ow0, nb,
                  id0, ih0, iw0, jitkc.const("i32", 0), 1, 1, FM, FN, prow, pcol, wb)
  end, function()
  jitkc.if_(oh:lt(p.ho), function()
    local yr = y:at(i64(oh) * i64(p.ys.sh))
    -- Vector stores where the layout makes a thread's outputs adjacent: its FN channels of one
    -- pixel (channels fastest) or its FM pixels of one channel (columns fastest).
    local chanFast = jitkc.and_(p.ys.sc:eq(1), jitkc.and_((k0 + FN):le(p.cout),
                     jitkc.and_((p.cout % FN):eq(0), (p.ys.sw % FN):eq(0))))
    local colFast = jitkc.and_(p.ys.sw:eq(1), jitkc.and_((ow0t + FM):le(p.wo),
                    jitkc.and_((p.ys.sh % FM):eq(0), jitkc.and_((p.ys.sc % FM):eq(0), (ow0t % FM):eq(0)))))
    jitkc.if_(chanFast, function()
      for m = 0, FM - 1 do
        local ow = ow0t + m
        jitkc.if_(ow:lt(p.wo), function()
          local vals = {}
          for j = 0, FN - 1 do vals[j + 1] = val(m, j, k0 + j, ow) end
          yr:store(i64(ow) * i64(p.ys.sw) + i64(k0), jitkc.vec(table.unpack(vals)), 4)
        end)
      end
    end, function()
      jitkc.if_(colFast, function()
        for j = 0, FN - 1 do
          local kk = k0 + j
          jitkc.if_(kk:lt(p.cout), function()
            local vals = {}
            for m = 0, FM - 1 do vals[m + 1] = val(m, j, kk, ow0t + m) end
            yr:store(i64(kk) * i64(p.ys.sc) + i64(ow0t), jitkc.vec(table.unpack(vals)), 4)
          end)
        end
      end, function()
        for j = 0, FN - 1 do
          local kk = k0 + j
          for m = 0, FM - 1 do
            local ow = ow0t + m
            jitkc.if_(jitkc.and_(kk:lt(p.cout), ow:lt(p.wo)), function()
              yr[i64(kk) * i64(p.ys.sc) + i64(ow) * i64(p.ys.sw)] = val(m, j, kk, ow)
            end)
          end
        end
      end)
    end)
  end)
  end)
end

function M.conv(p)
  if p.atom == "fma" then return conv_fma(p) end
  return conv_mma(p)
end

return M
