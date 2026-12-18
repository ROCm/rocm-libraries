-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k5.coop: the cooperative matrix-core Winograd F(2,3) (port of the hip kernel provider's ConvWinogradWmmaCoop.h:
-- k5CoopFilterTransform, k5CoopConvA in its transform-row and 16-bin layouts), f16 / bf16, f32 accumulate, on a
-- std.mma 16 x 16 x CC atom: CDNA MFMA 16x16x16 (wave64), RDNA WMMA (gfx11 / gfx12, wave32), CC = 16; gfx1250's
-- native WMMA 16x16x32 (wave32), CC = 32 (the original's native K32 form: transform-row layout, F(2,3)).
--
--   jitkc.import("k5.coop").run(E)   -- E: the descriptor's params by name, plus E.knob, E.epilogue
--
-- stage filter: U fragment-major, so a wave's A fragment is one contiguous run: unit (g, bin, kb = k / 16,
--   ch = c / CC) holds 16 x CC elements in A lane order, (row r = k % 16, channel j = c % CC) at
--   ((j / KPL) 16 + r) KPL + j % KPL; units [g][bin][ceil(cgo / 16)][cgiPad / CC]. The lane's KPL channels are its
--   run (std.mma A:k0): the hardware map on gfx11 / gfx12, a K permutation A and B share on gfx1250.
-- stage main: block = 4 KW waves; wave w owns transform row w % 4 (bins 4 row .. 4 row + 3) and out channels
--   k0 + (w / 4) 16 MT .. + 16 MT; BT = 16 NT tiles. Item = (group, BK = 16 MT KW out channels, BT tiles).
--   - A fragments (U) straight from the pre-pass buffer, one chunk ahead, bin by bin into the registers just used.
--   - Input: a lane owns (tile, channel pair) jobs: 4 rows x 2 channels as 12-byte loads, realigned (funnel shift),
--     column pass, channel pairing, row pass (packed f16 math with f16math, else f32), 16 dword LDS stores
--     V[bin][tile][channel pair] (swizzled). Double-buffered (sb 1: one buffer and one more barrier a chunk).
--   - Epilogue: per 16-channel slab the wave folds its row's 4 bins to 2 values (Z = M A) into LDS, then A^T over
--     the 4 rows gives the 2 x 2 outputs, written through dst's strides: the lane's tile offset, channel and
--     in-range / live masks once per item, each store its base plus a scalar offset, rows as dword pairs where
--     dst allows (k5.multipass out_tile / out_write / out_pair). The F(3,2) backward-data scatter (mode 2) takes
--     one real channel's two column phases a thread, 6 contiguous dx columns a row (scatter2_rows).
-- bins 16, the 16-bin layout (RDNA, F(2,3)): a wave owns all 16 bins of 16 MT out channels by 16 NT tiles, KW K waves
--   by TW = waves / KW tile waves (BT = 16 NT TW), so a tile's 16 Winograd-domain values per out channel sit in one
--   lane and the output transform runs in registers (no Z through LDS, no epilogue barrier). gfx11's 16-element U
--   fragments roll through 4 slots, each reloaded 4 bins ahead.
-- The input is read with W-contiguous rows (s_w 1: the 12-byte row loads) through its other strides; the engine
-- stages any other layout. F(2,3) and F(3,2) (stride 2 by phases: x gathered as virtual channels forward, dx
-- scattered backward data); pf 1 loads the next item's jobs, chunk 0 and U behind the epilogue.

local W = jitkc.import("k5.wino")
local MP = jitkc.import("k5.multipass")
local buffer = jitkc.import("std.buffer")
local shuffle = jitkc.import("std.shuffle")
local mma = jitkc.import("std.mma")

local M = {}

local I32, I64, F32 = "i32", "i64", "f32"
local OOB = 0x7fffffff

local function atom_of(knob)
  local DT = knob.dtype
  if knob.catom == "mfma" then
    return mma.atom{ab = DT, acc = F32, family = "mfma", shape = "16x16x16"}
  end
  return mma.atom{ab = DT, acc = F32}
end

-- The configuration (K5CoopCfg): the transform-row layout, or the 16-bin layout (bins 16).
function M.cfg(knob, A)
  local c = {}
  c.MT, c.NT, c.KW = knob.mt, knob.nt, knob.kw
  c.M = knob.m
  c.SB = knob.sb
  c.CC = A.k -- the chunk: 16, or gfx1250's native 32
  c.WAVE = A.wave
  c.KPL = A.k_per_lane
  c.B16 = knob.bins == 16
  c.TW = c.B16 and knob.waves // c.KW or 1
  c.NB = c.B16 and 16 or 4 -- bins a wave
  c.NBU = (c.B16 and c.KPL == 16) and 4 or c.NB -- U fragment slots in flight
  c.BK = 16 * c.MT * c.KW
  c.BT = 16 * c.NT * c.TW
  c.WAVES = c.B16 and c.KW * c.TW or 4 * c.KW
  c.THREADS = c.WAVE * c.WAVES
  c.VB = 16 * c.BT * c.CC -- halves a V buffer
  c.NVB = c.SB ~= 0 and 1 or 2
  c.JW = c.BT * (c.CC // 2) // c.WAVE
  c.JT = c.JW > c.WAVES and c.JW // c.WAVES or 1
  c.KWP = c.KW < 2 and c.KW or (c.M == 2 and 2 or 1)
  local zsWide = c.WAVE == 64 and 4 * c.M * 16 * c.KWP * (c.BT + 4) * 4 <= c.NVB * c.VB * 2
  c.ZS = zsWide and c.BT + 4 or c.BT
  c.ZB = 4 * c.M * 16 * c.KWP * c.ZS
  c.LDSB = c.B16 and c.NVB * c.VB * 2 or math.max(c.NVB * c.VB * 2, c.ZB * 4)
  return c
end

-- Waves per SIMD the kernel is built for (the original's K5CoopCfg::WPE, which the host's persistent grid counts on):
-- CDNA k5CoopCdnaWpe (gfx908: 2, its accumulators sit in their own file); RDNA 8 for single-tile configs, else 4; the
-- 16-bin layout 6 on the 1536-register gfx11 parts (the host's grid counts on it), else 4.
function M.cdna_wpe(mt, nt, kw, packed, phases)
  local jt = 2 * nt > 4 * kw and (2 * nt) // (4 * kw) or 1
  local regs = 16 * mt * nt + ((packed or phases) and 104 or 120) + 56 * (jt - 1)
  local wpe = math.max(1, math.min(8, 512 // regs))
  return math.max(wpe, kw)
end

function M.wpe(knob, C)
  if C.WAVE == 64 then
    if target.name == "gfx908" then return 2 end
    return M.cdna_wpe(C.MT, C.NT, C.KW, knob.dtype == "f16", C.M == 3 and knob.direction == "fwd")
  end
  if C.B16 then
    local big = target.name == "gfx1100" or target.name == "gfx1101" or target.name == "gfx1151"
    return big and 6 or 4
  end
  if C.CC == 32 then return 4 end -- gfx1250's native K32 (the original's WPE)
  return C.MT * C.NT <= 2 and 8 or 4
end

local function filter_stage(E)
  local knob = E.knob
  local m, dir, DT = knob.m, knob.direction, knob.dtype
  local A = atom_of(knob)
  local KPL, CC, P = A.k_per_lane, A.k, 16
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
    local kbs = (cgo + 15) / 16
    local chs = cgiPad / CC
    local j = i % CC
    local inUnit = ((j / KPL) * 16 + o % 16) * KPL + j % KPL
    for p = 0, P - 1 do
      local unit = ((g:cast(I64) * P + p) * kbs:cast(I64) + (o / 16):cast(I64)) * chs:cast(I64) + (i / CC):cast(I64)
      E.u[unit * (16 * CC) + inUnit:cast(I64)] = u[p]:cast(DT)
    end
  end)
end

local function perm(a, b, sel)
  return jitkc.intrinsic("llvm.amdgcn.perm", I32, a, b, sel)
end

-- alignbit(hi, lo, s): the 32 bits of (hi:lo) >> s (s 0 or 16).
local function alignbit(hi, lo, s)
  return jitkc.intrinsic("llvm.fshr.i32", I32, hi, lo, s)
end

local function half_f32(word, hi, DT)
  local h = hi and jitkc.ushr(word, 16) or (word & 0xffff)
  return h:trunc("i16"):bitcast(DT):cast(F32)
end

local function pack2(lo, hi, DT)
  return jitkc.vec(lo:cast(DT), hi:cast(DT)):bitcast(I32)
end

-- Stride-2 backward data (mode 2): the F(3,2) tile (th, tw) of image img covers dx rows 6 th - xph + 0 .. 5 and
-- columns 6 tw - xpw + 0 .. 5 of each real channel; virtual channel 4 c + 2 pr + pc holds row parity pr and column
-- parity pc. Per tile (once per item): the image's dst offset and three 6-bit masks, rows and columns with a dy
-- element under the filter (W.live_bwd2, separable) and columns inside dx (the original's eRowLive / eColLive /
-- eColIn). Per (real channel, pr): scatter2_rows writes the 3 rows x 6 contiguous columns of both column phases, one
-- 64-bit row pointer a row (the original's k5CoopConvA mode 2 epilogue; store_out's per-element 64-bit offset and
-- window test ran these layers at 0.77-0.88 of the original, gfx950).
local function scatter2_tile(E, img, th, tw)
  local zero = jitkc.const(I32, 0)
  local h0, w0 = th * 6 - E.xph, tw * 6 - E.xpw
  local function cover(x, pad, n)
    local x0, x1 = (x + pad - 1) >> 1, (x + pad) >> 1
    return jitkc.max(x0, 0):le(jitkc.min(x1, n - 1))
  end
  local rowLive, colLive, colIn = zero, zero, zero
  for j = 0, 5 do
    local bit = jitkc.const(I32, 1 << j)
    local w = w0 + j
    rowLive = rowLive | jitkc.select(cover(h0 + j, E.xph, E.hi), bit, zero)
    colLive = colLive | jitkc.select(cover(w, E.xpw, E.wi), bit, zero)
    colIn = colIn | jitkc.select(jitkc.and_(w:ge(0), w:lt(E.xw)), bit, zero)
  end
  return {base = img:cast(I64) * E.d_n, h0 = h0, w0 = w0, rowLive = rowLive, colLive = colLive, colIn = colIn}
end

-- yrow(pc, r): row r of column phase pc (virtual channel kk + pc, kk a multiple of 4 plus 2 pr) as y[s], formed a
-- row at a time (the caller reads its Z values per row, so a row's 6 values are live, not the tile's 18); values
-- whose dx element has no dy under the filter are exactly 0. PyTorch's NaN / Inf: every stored row's values fold
-- into the item's sticky probe (the kernel's fix-up after its loop rewrites the non-finite ones).
local function scatter2_rows(E, T, kk, pr, yrow)
  local DT = E.knob.dtype
  local zero = jitkc.const(F32, 0.0)
  local plane = T.base + (kk >> 2):cast(I64) * E.d_c
  local function has(bits, j) return (bits & (1 << j)):ne(0) end
  -- The masks behind opaque copies: their per-column tests are formed at the stores, not hoisted out of the item's
  -- passes as 64-bit lane masks (the kernel sits at the SGPR limit, so those spill and reload at every store).
  T = {base = T.base, h0 = T.h0, w0 = T.w0, rowLive = T.rowLive, colLive = jitkc.opaque(T.colLive),
       colIn = jitkc.opaque(T.colIn)}
  for r = 0, 2 do
    local h = T.h0 + 2 * r + pr
    jitkc.if_(jitkc.and_(h:ge(0), h:lt(E.xh)), function()
      local hLive = ((T.rowLive >> (pr + 2 * r)) & 1):ne(0)
      local rowOff = plane + h:cast(I64) * E.d_h + T.w0:cast(I64) * E.d_w
      local ya, yb = yrow(0, r), yrow(1, r)
      if E.sticky then
        local probe = E.sticky:get()
        for s2 = 0, 2 do probe = jitkc.fma(yb[s2], zero, jitkc.fma(ya[s2], zero, probe)) end
        E.sticky:set(probe)
      end
      local v = {}
      for j = 0, 5 do
        local y = (j % 2 == 0 and ya or yb)[j // 2]
        local live = jitkc.and_(hLive, has(T.colLive, j))
        v[j] = DT == "f32" and jitkc.select(live, y, zero) or jitkc.select(live, y, zero):cast(DT)
      end
      -- The row's pointer once (a lane value): each store is it plus a uniform multiple of d_w. (Paired dword
      -- stores where dst allows, the original's form, took the 1024-thread m1 n4 k4 configs from 6 to 20-36 VGPR
      -- spills on gfx950: the alternative paths' live values.)
      local rp = E.dst:at(rowOff)
      for j = 0, 5 do
        jitkc.if_(has(T.colIn, j), function() rp[j == 0 and 0 or E.d_w * j] = v[j] end)
      end
    end)
  end
end

local function main_stage(E)
  local knob = E.knob
  local DT = knob.dtype
  local A = atom_of(knob)
  local C = M.cfg(knob, A)
  local m = C.M
  local MODE = W.mode(m, knob.direction)
  local MT, NT, KW, CC, WAVE, KPL = C.MT, C.NT, C.KW, C.CC, C.WAVE, C.KPL
  local BK, BT, THREADS, VB, JT, JW, NVB = C.BK, C.BT, C.THREADS, C.VB, C.JT, C.JW, C.NVB
  local PACKED = knob.f16math == 1 and DT == "f16"
  jitkc.require(jitkc.block_size(0) == THREADS, "conv_winograd coop: workgroup size")
  jitkc.require(C.B16 or THREADS % BT == 0, "conv_winograd coop: an epilogue tile a thread")
  jitkc.require(not C.B16 or (m == 2 and A.wave == 32), "conv_winograd coop: the 16-bin layout is RDNA F(2,3)")
  jitkc.require(JW % C.WAVES == 0 or C.WAVES % JW == 0, "conv_winograd coop: job split")
  jitkc.require(A.m == 16 and A.n == 16 and A.k == CC and (CC == 16 or CC == 32), "conv_winograd coop: a 16 x 16 x CC atom")
  jitkc.require(CC == 16 or (not C.B16 and m == 2), "conv_winograd coop: the native K32 form is the transform-row F(2,3)")
  jitkc.fn_attr("amdgpu-waves-per-eu", tostring(M.wpe(knob, C)))
  local lds = jitkc.lds(I32, C.LDSB // 4, {name = "coop"})
  local Zs = lds:bitcast("ptr<f32,lds>")

  local cgi, cgo = E.ci / E.G, E.co / E.G
  local cgiPad = (cgi + (CC - 1)) / CC * CC
  local nKB = (cgo + (BK - 1)) / BK
  local nTB = (E.tiles + (BT - 1)) / BT
  local items = E.G * nKB * nTB
  local nCh = cgiPad / CC
  local sn, sc, sh = E.s_n:trunc(I32), E.s_c:trunc(I32), E.s_h:trunc(I32)
  local inC = MODE == 1 and (E.ci >> 2) or E.ci
  local inH, inW = MODE == 1 and E.xh or E.hi, MODE == 1 and E.xw or E.wi
  local span = (E.ni - 1) * sn + (inC - 1) * sc + (inH - 1) * sh + inW
  local inRecords = (span * 2 + 3) / 4 * 4
  local rIn = buffer.resource(E.src, inRecords)
  local kbs = (cgo + 15) / 16
  local rU = buffer.resource(E.u, E.G * 16 * kbs * 16 * cgiPad * 2)
  local tid = jitkc.thread_id(0)
  local lane = tid % WAVE
  local wave = jitkc.uniform(tid / WAVE)
  -- Transform-row layout: row and K wave group. 16-bin layout: K wave and tile wave (row 0).
  local row, kw, twv = wave % 4, wave / 4, 0
  if C.B16 then row, kw, twv = 0, wave % KW, wave / KW end
  local col = lane & 15
  local ln = A:lanes(lane)
  -- The lane's first K (channel) of a B fragment: its run start (std.mma A:k0), not b_coord(ln, 0), which on gfx1250
  -- 16-bit is the hardware map's first K; the U units hold the same run order.
  local kBase = A:k0(ln)
  local GFX11 = KPL == CC -- gfx11: a lane holds all 16 channels (two 4-dword halves)
  local function vswz(tile)
    if CC == 32 then return 0 end -- native K16 halves are contiguous, unswizzled (the original's)
    if GFX11 then return (((tile >> 3) ~ (tile >> 2)) & 1) << 2 end
    return ((tile >> 3) & 1) << 2
  end
  local UNIT = 16 * CC * 2
  local uLane = (GFX11 and (lane % 16) or lane) * (KPL * 2)
  -- Mode 1 reads x itself: 4 virtual channels (phases) a plane of x.
  local chunkBytes = sc * ((MODE == 1 and CC // 4 or CC) * 2)
  local OOBv = jitkc.const(I32, OOB)
  local FT = "vec<" .. DT .. "," .. KPL .. ">"
  local NB, NBU = C.NB, C.NBU

  -- Item order: 0 K blocks fastest, 1 tile blocks fastest (a large U stays in cache across them).
  local function decode(item)
    local o1 = E.order:ne(0)
    local kb = jitkc.select(o1, (item / nTB) % nKB, item % nKB)
    local tb = jitkc.select(o1, item % nTB, (item / nKB) % nTB)
    local g = jitkc.select(o1, (item / nTB) / nKB, (item / nKB) / nTB)
    return kb * BK, tb * BT, g
  end

  -- Transform jobs: lane -> (tile, channel pair), for the item at tile block t0 of group g.
  local function setupJobs(t0, g)
    local jobs = {}
    local anyNeg = jitkc.const("i1", 0)
    for q = 0, JT - 1 do
      local jw = JT > 1 and (wave + q * C.WAVES) or wave
      local J = {}
      J.on = jw:lt(JW)
      J.tl = (jw % (BT // 16)) * 16 + col
      J.cp = (jw / (BT // 16)) * (WAVE // 16) + (lane >> 4)
      local t = t0 + J.tl
      local tOk = jitkc.and_(J.on, t:lt(E.tiles))
      local tt = jitkc.select(tOk, t, jitkc.const(I32, 0))
      local twc = tt % E.tw
      local rr = tt / E.tw
      local thc, img = rr % E.th, rr / E.th
      J.voff, J.odd = {[0] = {}, {}}, {[0] = {}, {}}
      J.selc = {}
      if MODE == 1 then
        -- Virtual channels 2 cp, 2 cp + 1 = real channel cp / 2, row parity cp % 2, column phases 0 and 1: row r
        -- of the tile is x row 2 (th M + r) + parity, columns 2 (tw M) - xpw + 0 .. 7 (phase = column parity);
        -- v indexes the two 12-byte halves of the row's 8-element run.
        local c, rp = J.cp >> 1, J.cp & 1
        local cOk = jitkc.and_(tOk, (J.cp * 2):lt(cgi))
        local iw0 = twc * (2 * m) - E.xpw
        local ihr0 = thc * (2 * m) + rp - E.xph
        local e0 = img * sn + ((cgi >> 2) * g + c) * sc + ihr0 * sh + iw0
        for r = 0, 3 do
          local ih = ihr0 + 2 * r
          local ok = jitkc.and_(cOk, jitkc.and_(ih:ge(0), ih:lt(E.xh)))
          local e = e0 + sh * (2 * r)
          anyNeg = jitkc.or_(anyNeg, jitkc.and_(ok, e:lt(0)))
          J.voff[0][r] = jitkc.select(ok, (e & -2) * 2, OOBv)
          J.voff[1][r] = jitkc.select(ok, (e & -2) * 2 + 12, OOBv)
          J.odd[0][r] = jitkc.and_(ok, (e & 1):ne(0))
          J.odd[1][r] = J.odd[0][r]
        end
        for j = 0, 3 do
          local iw = iw0 + 2 * j
          local odd = (j & 1) == 1 and 0x0202 or 0
          local lo = jitkc.select(jitkc.and_(iw:ge(0), iw:lt(E.xw)), jitkc.const(I32, 0x0100 + odd),
                                  jitkc.const(I32, 0x0c0c))
          local hi = jitkc.select(jitkc.and_((iw + 1):ge(0), (iw + 1):lt(E.xw)), jitkc.const(I32, 0x0504 + odd),
                                  jitkc.const(I32, 0x0c0c))
          J.selc[j] = jitkc.select(tOk, lo | (hi << 16), jitkc.const(I32, 0x0c0c0c0c))
        end
      else
        local ih0, iw0 = thc * m - E.ph, twc * m - E.pw
        local e0 = img * sn + (g * cgi + J.cp * 2) * sc + ih0 * sh + iw0
        for v = 0, 1 do
          local cOk = jitkc.and_(tOk, (J.cp * 2 + v):lt(cgi))
          for r = 0, 3 do
            local ih = ih0 + r
            local ok = jitkc.and_(cOk, jitkc.and_(ih:ge(0), ih:lt(E.hi)))
            local e = e0 + sc * v + sh * r
            anyNeg = jitkc.or_(anyNeg, jitkc.and_(ok, e:lt(0)))
            J.voff[v][r] = jitkc.select(ok, (e & -2) * 2, OOBv)
            J.odd[v][r] = jitkc.and_(ok, (e & 1):ne(0))
          end
        end
        for j = 0, 3 do
          local iw = iw0 + j
          local okc = jitkc.and_(tOk, jitkc.and_(iw:ge(0), iw:lt(E.wi)))
          J.selc[j] = jitkc.select(okc, jitkc.const(I32, (j & 1) == 1 and 0x07060302 or 0x05040100),
                                   jitkc.const(I32, 0x0c0c0c0c))
        end
      end
      jobs[q] = J
    end
    -- Wave-uniform: some lane's chunk-0 row starts before the tensor (left padding at its start).
    local negWave = shuffle.ballot(anyNeg):ne(0)
    return jobs, negWave
  end

    -- raw[q][r][v]: vec<i32,3>, 12 bytes from the aligned row start.
    local function loadIn(ctx, ch, checked)
      local jobs = ctx.jobs
      local raw = {}
      local so = ch * chunkBytes
      for q = 0, JT - 1 do
        local J = jobs[q]
        for v = 0, 1 do
          local cok = (ch * CC + J.cp * 2 + (MODE == 1 and 0 or v)):lt(cgi)
          for r = 0, 3 do
            local vo
            if checked then
              local live = jitkc.and_(cok, J.voff[v][r]:ne(OOBv))
              vo = jitkc.opaque(jitkc.select(live, J.voff[v][r] + so, OOBv))
              if CC == 32 then
                -- gfx1250 checks a buffer load's whole vector against num_records (the original, hardware-run): a
                -- 12-byte row load straddling the end of the input loses its in-range dwords too. Such a load
                -- reads its dwords one by one; every other one stays a single 12-byte load.
                local rem = inRecords - vo
                local straddle = jitkc.and_(vo:ult(inRecords), rem:ult(12))
                raw[#raw + 1] = jitkc.if_(straddle, function()
                  local w = {}
                  for d = 0, 2 do
                    w[d] = rIn:load(jitkc.select(rem:uge(4 * (d + 1)), vo + 4 * d, OOBv), I32)
                  end
                  return jitkc.vec(w[0], w[1], w[2])
                end, function() return rIn:load(vo, "vec<i32,3>") end)
              else
                raw[#raw + 1] = rIn:load(vo, "vec<i32,3>")
              end
            else
              raw[#raw + 1] = rIn:load(J.voff[v][r], "vec<i32,3>", so)
            end
          end
        end
      end
      return raw
    end
    -- Chunk 0 for waves with a lane before the tensor start: per-element loads, aligned (shift 0).
    local function loadInSlow(ctx)
      local jobs, t0, g = ctx.jobs, ctx.t0, ctx.g
      local raw = {}
      for q = 0, JT - 1 do
        local J = jobs[q]
        local t = t0 + J.tl
        local tOk = jitkc.and_(J.on, t:lt(E.tiles))
        local tt = jitkc.select(tOk, t, jitkc.const(I32, 0))
        local twc = tt % E.tw
        local rr = tt / E.tw
        local thc, img = rr % E.th, rr / E.th
        if MODE == 1 then
          -- The row's 8-element run, element by element, in the aligned load format.
          local c, rp = J.cp >> 1, J.cp & 1
          local iw0 = twc * (2 * m) - E.xpw
          local halves = {[0] = {}, {}}
          for r = 0, 3 do
            local ih = thc * (2 * m) + 2 * r + rp - E.xph
            local rok = jitkc.and_(tOk, jitkc.and_(jitkc.and_(ih:ge(0), ih:lt(E.xh)), (J.cp * 2):lt(cgi)))
            local hv = {}
            for j = 0, 7 do
              local iw = iw0 + j
              local ok = jitkc.and_(rok, jitkc.and_(iw:ge(0), iw:lt(E.xw)))
              local e = img * sn + ((cgi >> 2) * g + c) * sc + ih * sh + iw
              hv[j] = rIn:load(jitkc.select(ok, e * 2, OOBv), "i16"):ucast(I32)
            end
            halves[0][r] = jitkc.vec(hv[0] | (hv[1] << 16), hv[2] | (hv[3] << 16), hv[4] | (hv[5] << 16))
            halves[1][r] = jitkc.vec(hv[6] | (hv[7] << 16), jitkc.const(I32, 0), jitkc.const(I32, 0))
          end
          for v = 0, 1 do
            for r = 0, 3 do raw[#raw + 1] = halves[v][r] end
          end
        end
        local ih0, iw0 = thc * m - E.ph, twc * m - E.pw
        for v = 0, (MODE == 1 and -1 or 1) do
          local c = J.cp * 2 + v
          for r = 0, 3 do
            local ih = ih0 + r
            local rok = jitkc.and_(tOk, jitkc.and_(jitkc.and_(ih:ge(0), ih:lt(E.hi)), c:lt(cgi)))
            local hv = {}
            for j = 0, 3 do
              local iw = iw0 + j
              local ok = jitkc.and_(rok, jitkc.and_(iw:ge(0), iw:lt(E.wi)))
              local e = img * sn + (g * cgi + c) * sc + ih * sh + iw
              hv[j] = rIn:load(jitkc.select(ok, e * 2, OOBv), "i16"):ucast(I32)
            end
            raw[#raw + 1] = jitkc.vec(hv[0] | (hv[1] << 16), hv[2] | (hv[3] << 16), jitkc.const(I32, 0))
          end
        end
      end
      return raw
    end

    -- Transform raw into V buffer buf (dword base).
    local function transform(ctx, buf, raw, aligned)
      local jobs = ctx.jobs
      local Vw = buf * (VB // 2)
      for q = 0, JT - 1 do
        local J = jobs[q]
        local function body()
          local x = {}
          for r = 0, 3 do
            x[r] = {}
            if MODE == 1 then
              -- Realign the row's run, then de-interleave the column phases.
              local odd = J.odd[0][r]
              if aligned ~= nil then odd = jitkc.and_(odd, jitkc.not_(aligned)) end
              local s = jitkc.select(odd, jitkc.const(I32, 16), jitkc.const(I32, 0))
              local d, e = raw[q * 8 + r + 1], raw[q * 8 + 4 + r + 1]
              local a0 = alignbit(d:extract(1), d:extract(0), s)
              local a1 = alignbit(d:extract(2), d:extract(1), s)
              local a2 = alignbit(e:extract(0), d:extract(2), s)
              local a3 = alignbit(e:extract(1), e:extract(0), s)
              x[r][0] = {[0] = perm(a1, a0, jitkc.const(I32, 0x05040100)), perm(a3, a2, jitkc.const(I32, 0x05040100))}
              x[r][1] = {[0] = perm(a1, a0, jitkc.const(I32, 0x07060302)), perm(a3, a2, jitkc.const(I32, 0x07060302))}
            else
              for v = 0, 1 do
                local d = raw[q * 8 + v * 4 + r + 1]
                -- aligned (device i1, or nil): the slow path's words carry no shift.
                local odd = J.odd[v][r]
                if aligned ~= nil then odd = jitkc.and_(odd, jitkc.not_(aligned)) end
                local s = jitkc.select(odd, jitkc.const(I32, 16), jitkc.const(I32, 0))
                x[r][v] = {[0] = alignbit(d:extract(1), d:extract(0), s), alignbit(d:extract(2), d:extract(1), s)}
              end
            end
          end
          local vout = {}
          if PACKED then
            local H2 = "vec<f16,2>"
            local function h2(w) return w:bitcast(H2) end
            for i = 0, 3 do
              local ra = i == 0 and 0 or (i == 2 and 2 or 1)
              local rb = i == 0 and 2 or (i == 1 and 2 or (i == 2 and 1 or 3))
              local plus = i == 1
              local tcol = {}
              for v = 0, 1 do
                tcol[v] = {}
                for hh = 0, 1 do
                  local av, bv = h2(x[ra][v][hh]), h2(x[rb][v][hh])
                  tcol[v][hh] = (plus and (av + bv) or (av - bv)):bitcast(I32)
                end
              end
              local p = {}
              for j = 0, 3 do
                p[j] = h2(perm(tcol[1][j >> 1], tcol[0][j >> 1], J.selc[j]))
              end
              vout[4 * i + 0] = (p[0] - p[2]):bitcast(I32)
              vout[4 * i + 1] = (p[1] + p[2]):bitcast(I32)
              vout[4 * i + 2] = (p[2] - p[1]):bitcast(I32)
              vout[4 * i + 3] = (p[1] - p[3]):bitcast(I32)
            end
          else
            local zero = jitkc.const(F32, 0.0)
            local o = {}
            for v = 0, 1 do
              local f = {}
              for r = 0, 3 do
                f[r] = {}
                for j = 0, 3 do
                  local cok = (jitkc.ushr(J.selc[j], 16 * v) & 0xffff):ne(0x0c0c)
                  f[r][j] = jitkc.select(cok, half_f32(x[r][v][j >> 1], (j & 1) == 1, DT), zero)
                end
              end
              local tc = {}
              for j = 0, 3 do
                tc[j] = {[0] = f[0][j] - f[2][j], f[1][j] + f[2][j], f[2][j] - f[1][j], f[1][j] - f[3][j]}
              end
              o[v] = {}
              for i = 0, 3 do
                o[v][4 * i + 0] = tc[0][i] - tc[2][i]
                o[v][4 * i + 1] = tc[1][i] + tc[2][i]
                o[v][4 * i + 2] = tc[2][i] - tc[1][i]
                o[v][4 * i + 3] = tc[1][i] - tc[3][i]
              end
            end
            for b = 0, 15 do vout[b] = pack2(o[0][b], o[1][b], DT) end
          end
          for b = 0, 15 do
            lds[Vw + (b * BT + J.tl) * (CC // 2) + (J.cp ~ vswz(J.tl))] = vout[b]
          end
        end
        if JT == 1 and JW < C.WAVES then jitkc.if_(J.on, body) else body() end
      end
    end

    -- A fragments: bins 4 row + b, out channels kRow0 + m 16 + (lane row).
    local binBytes = kbs * nCh * UNIT
    local function uWaveOf(k0, g)
      local kRow0 = k0 + kw * (16 * MT)
      return jitkc.uniform((((g * 16 + row * 4) * kbs + kRow0 / 16) * nCh) * UNIT)
    end
    local function loadU(ctx, ch, b)
      local fr = {}
      for mm = 0, MT - 1 do
        -- uWave is wave-uniform (row is); readfirstlane says so, so no U load becomes a waterfall loop.
        local so = jitkc.uniform(ctx.uWave) + binBytes * b + (ch + nCh * mm) * UNIT
        local v
        if KPL // 2 > 4 then
          -- gfx11's 16-element fragment: two 16-byte loads (buffer loads stop at 128 bits).
          v = jitkc.concat(rU:load(uLane, "vec<i32,4>", so), rU:load(uLane + 16, "vec<i32,4>", so))
        else
          v = rU:load(uLane, "vec<i32," .. (KPL // 2) .. ">", so)
        end
        fr[mm] = A:operand(v:bitcast(FT))
      end
      return fr
    end
    local function loadB(Vs, bin, n)
      local base = Vs + (bin * BT + twv * (16 * NT) + n * 16 + col) * (CC // 2)
      if GFX11 then
        local sw = vswz(col)
        local lo = lds:load(base + sw, "vec<i32,4>", 16)
        local hi = lds:load(base + (sw ~ 4), "vec<i32,4>", 16)
        return A:operand(jitkc.concat(lo, hi):bitcast(FT))
      end
      local nd = KPL // 2
      local v = lds:load(base + ((kBase // 2) ~ vswz(col)), "vec<i32," .. nd .. ">", nd * 4)
      return A:operand(v:bitcast(FT))
    end

    local zero32 = jitkc.const(I32, 0)
    local function context(item)
      local k0, t0, g = decode(item)
      local jobs, negWave = setupJobs(t0, g)
      return {jobs = jobs, negWave = negWave, k0 = k0, t0 = t0, g = g, uWave = uWaveOf(k0, g)}
    end
    -- An item's chunk 0 (slow path for negative offsets) and the U of chunk 0.
    local function chunk0(ctx)
      local raw0 = {jitkc.if_(ctx.negWave, function() return table.unpack(loadInSlow(ctx)) end,
                              function() return table.unpack(loadIn(ctx, zero32, true)) end)}
      local ufr = {}
      for b = 0, NBU - 1 do ufr[b] = loadU(ctx, zero32, b) end
      return raw0, ufr
    end
    -- The state pf 1 carries from one item to the next: the next item's jobs, its chunk 0 and its U.
    local JF = {"tl", "cp", "on"}
    local function flatten(ctx, raw0, ufr)
      local l = {}
      for q = 0, JT - 1 do
        local J = ctx.jobs[q]
        for _, f in ipairs(JF) do l[#l + 1] = J[f] end
        for v = 0, 1 do for r = 0, 3 do l[#l + 1] = J.voff[v][r]; l[#l + 1] = J.odd[v][r] end end
        for j = 0, 3 do l[#l + 1] = J.selc[j] end
      end
      l[#l + 1] = ctx.negWave
      l[#l + 1] = ctx.uWave
      for q = 1, #raw0 do l[#l + 1] = raw0[q] end
      for b = 0, NBU - 1 do for mm = 0, MT - 1 do l[#l + 1] = ufr[b][mm] end end
      return l
    end
    local function unflatten(l, item)
      local at = 0
      local function nx() at = at + 1; return l[at] end
      local jobs = {}
      for q = 0, JT - 1 do
        local J = {voff = {[0] = {}, {}}, odd = {[0] = {}, {}}, selc = {}}
        for _, f in ipairs(JF) do J[f] = nx() end
        for v = 0, 1 do for r = 0, 3 do J.voff[v][r] = nx(); J.odd[v][r] = nx() end end
        for j = 0, 3 do J.selc[j] = nx() end
        jobs[q] = J
      end
      local negWave, uWave = nx(), nx()
      local raw0 = {}
      for q = 1, JT * 8 do raw0[q] = nx() end
      local ufr = {}
      for b = 0, NBU - 1 do ufr[b] = {}; for mm = 0, MT - 1 do ufr[b][mm] = nx() end end
      local k0, t0, g = decode(item)
      return {jobs = jobs, negWave = negWave, k0 = k0, t0 = t0, g = g, uWave = uWave}, raw0, ufr
    end

  local function item_body(item, ctx, raw0, ufr)
    local k0, t0, g, negWave = ctx.k0, ctx.t0, ctx.g, ctx.negWave
    transform(ctx, zero32, raw0, negWave) -- the slow path's words are aligned
    jitkc.barrier("lds")

    -- One chunk step: chunk ch's MMAs out of V buffer ch & 1, with the loads of what follows issued first (nextRaw:
    -- the next input words; nextU(bin): the U fragment of the next chunk's bin, into the slot just used), then the
    -- next chunk's transform (more: true, or a device i1). pf 1 runs the last chunk as a step of its own after the
    -- loop, whose loads are the next item's jobs, chunk 0 and U (hidden behind its MMAs and the epilogue, as in the
    -- original). pf 0 keeps the original's single loop, the last chunk reloading itself and its transform under a
    -- branch, except the stride-2 forward phase gather (mode 1): there the backend sank one input row load into the
    -- transform's block, behind the next chunk's U loads, so every chunk's transform waited for those too
    -- (vmcnt(0)); mode 1 pf 0 runs its last chunk as a step of its own (no loads), and every loop trip transforms
    -- unconditionally. Modes 0 and 2 keep their loads ahead of the U loads (vmcnt(8) at the transform) and the
    -- extra step costs them registers (gfx950 m2n2k1: +2 VGPRs, +4 to +9 SGPR lane spills).
    local function step(ch, acc, uf, nextRaw, nextU, more)
      local raw = nextRaw and nextRaw() or nil
      local Vs = C.SB ~= 0 and zero32 or (ch & 1) * (VB // 2)
      for b = 0, NB - 1 do
        local bin = row * 4 + b
        local bfr = {}
        for n = 0, NT - 1 do bfr[n] = loadB(Vs, bin, n) end
        local slot = b % NBU
        for mm = 0, MT - 1 do
          for n = 0, NT - 1 do
            local k = (b * MT + mm) * NT + n + 1
            acc[k] = A:mma(uf[slot][mm], bfr[n], acc[k])
          end
        end
        -- The slot's next bin: NBU on, in this chunk or (past its last bin) the next chunk's.
        if b + NBU < NB then
          uf[slot] = loadU(ctx, ch, b + NBU)
        elseif nextU then
          uf[slot] = nextU(b + NBU - NB)
        end
      end
      local function tf()
        if C.SB ~= 0 then jitkc.barrier("lds") end
        transform(ctx, C.SB ~= 0 and zero32 or (1 - (ch & 1)), raw, nil)
      end
      if more == true then tf() elseif more then jitkc.if_(more, tf) end
      jitkc.barrier("lds")
      return raw
    end

    local init = {}
    for b = 0, NB - 1 do for mm = 0, MT - 1 do for n = 0, NT - 1 do init[#init + 1] = A:zero_acc() end end end
    local nacc = #init
    for b = 0, NBU - 1 do for mm = 0, MT - 1 do init[#init + 1] = ufr[b][mm] end end
    local function split(cur)
      local acc, uf, at = {}, {}, nacc
      for q = 1, nacc do acc[q] = cur[q] end
      for b = 0, NBU - 1 do
        uf[b] = {}
        for mm = 0, MT - 1 do at = at + 1; uf[b][mm] = cur[at] end
      end
      return acc, uf
    end
    local PEEL = knob.pf == 1
    -- Packed fp16 transforms only: the fp32 transform of bf16 / unpacked configs takes the extra step's registers
    -- badly (gfx942 bf16 m1n2k1 122 -> 165 VGPRs, m2n2k1 163 -> 207), as the original found for its peeled chunk;
    -- and where idle transform waves keep the transform under their own branch (JW < WAVES) the load still sinks
    -- into it, so the step only costs registers (gfx950 m1n4k4: +1 VGPR spill).
    -- One A row (MT 1: 4 U loads a chunk) measured slower with the step (gfx950 A/B 68863154, m1n2k1 on a
    -- 128-chunk 8x8 layer 0.90, others 0.97-0.99); MT 2 gained 1.23 matched.
    local LAST = PEEL or (MODE == 1 and PACKED and MT >= 2 and not (JT == 1 and JW < C.WAVES))
    -- LAST: chunks 0 .. nCh - 2 (each loads chunk ch + 1 and transforms it), then the last chunk below.
    -- Else every chunk, the next one clamped to the last.
    local cur = {jitkc.for_(0, LAST and nCh - 1 or nCh, 1, init, function(ch, ...)
      local acc, uf = split({...})
      local nx = LAST and ch + 1 or jitkc.min(ch + 1, nCh - 1)
      -- Fast path: a chunk wholly inside the group's channels, no lane offset before the tensor start: the
      -- chunk offset goes to the scalar offset (no VALU a load).
      local fast = jitkc.and_((nx * CC + CC):le(cgi), jitkc.not_(negWave))
      -- The phase gather takes the checked path; so does gfx1250's native K32 form (its row loads may straddle the
      -- end of the input, which only the checked path splits).
      if MODE == 1 or CC == 32 then fast = jitkc.const("i1", 0) end
      step(ch, acc, uf, function()
        return {jitkc.if_(fast, function() return table.unpack(loadIn(ctx, nx, false)) end,
                          function() return table.unpack(loadIn(ctx, nx, true)) end)}
      end, function(bb) return loadU(ctx, nx, bb) end, LAST or (ch + 1):lt(nCh))
      local out = {}
      for q = 1, nacc do out[q] = acc[q] end
      for b = 0, NBU - 1 do for mm = 0, MT - 1 do out[#out + 1] = uf[b][mm] end end
      return table.unpack(out)
    end)}
    local fin, ufl = split(cur)
    -- pf 1, the last chunk: its loads are the next item's jobs, chunk 0 and U (the last item of a block reloads
    -- itself: harmless).
    local nextState
    if PEEL then
      local nctx = context(jitkc.min(item + jitkc.num_groups(0), items - 1))
      local nraw = step(nCh - 1, fin, ufl, function()
        return {jitkc.if_(nctx.negWave, function() return table.unpack(loadInSlow(nctx)) end,
                          function() return table.unpack(loadIn(nctx, zero32, true)) end)}
      end, function(bb) return loadU(nctx, zero32, bb) end, false)
      nextState = flatten(nctx, nraw, ufl)
    elseif LAST then
      step(nCh - 1, fin, ufl, nil, nil, false)
    end

    if C.B16 then
      -- Output transform in registers: lane (col, C row) holds the 16 bins 4 i + j of its tile and out channel;
      -- Z = M A over j, then A^T over the rows i. The tile's output offset and masks once per tile, the lane's
      -- first channel's offset once; each (mm, slot) channel adds a compile-time step (c_coord: lane row plus slot).
      local pair = MP.out_pair(E)
      local rw0 = A:c_coord(ln, 0)
      for n = 0, NT - 1 do
        local t = t0 + twv * (16 * NT) + n * 16 + col
        jitkc.if_(t:lt(E.tiles), function()
          local twc = t % E.tw
          local r1 = t / E.tw
          local thc, img = r1 % E.th, r1 / E.th
          local T = MP.out_tile(E, MODE, 2, img, thc * 2, twc * 2)
          local kl0 = k0 + kw * (16 * MT) + rw0
          local ptr = E.dst:at(T.base + (g * cgo + kl0):cast(I64) * E.d_c)
          for mm = 0, MT - 1 do
            for e = 0, A.acc_slots - 1 do
              local step = mm * 16 + (A:c_coord(ln, e) - rw0)
              local k = kl0 + step
              jitkc.if_(k:lt(cgo), function()
                local z = {}
                for i = 0, 3 do
                  local mv = {}
                  for j = 0, 3 do mv[j] = fin[((4 * i + j) * MT + mm) * NT + n + 1]:extract(e) end
                  z[i] = W.at(2, mv)
                end
                local yt = {[0] = {}, {}}
                for s2 = 0, 1 do
                  local y = W.at(2, {[0] = z[0][s2], z[1][s2], z[2][s2], z[3][s2]})
                  for r = 0, 1 do yt[r][s2] = y[r] end
                end
                MP.out_write(E, T, ptr, step:cast(I64) * E.d_c, g * cgo + k, yt, pair)
              end)
            end
          end
        end)
      end
      return nextState
    end

    -- Epilogue, one 16-channel slab (mm) at a time: Z[i][s][kw 16 + kk][t] in LDS.
    -- Its lane offsets derive from an opaque copy of the thread id: hoisted out of the item loop they would stay live
    -- across the channel loop.
    local KWP, ZS = C.KWP, C.ZS
    local etid = jitkc.opaque(tid)
    local eln = A:lanes(etid % WAVE)
    local EJ = (16 * KWP * BT + THREADS - 1) // THREADS
    local eTt = etid % BT
    local eT2 = t0 + eTt
    local eTile = eT2:lt(E.tiles)
    local et = jitkc.select(eTile, eT2, jitkc.const(I32, 0))
    local etw = et % E.tw
    local er = et / E.tw
    local eth, eimg = er % E.th, er / E.th
    local NZ = m == 3 and 3 or 2
    -- Modes 0 and 1 (written in place): the tile's output offset and masks once per item (k5.multipass out_tile).
    -- A pass's channel kk = pi / BT, pi = etid + j THREADS, is kk0 = etid / BT plus j ES; where ES divides 16 the
    -- channel is k0 + kk0 plus a compile-time step, so the lane's dst pointer is formed once per item and each store
    -- adds a scalar offset (the original's ESTEP form).
    local ES = THREADS // BT
    local ESTEP = ES <= 16 and 16 % ES == 0
    local ekk0 = etid / BT
    local eT, eOut, ePair, eM2
    if MODE ~= 2 then
      eT = MP.out_tile(E, MODE, NZ, eimg, eth * NZ, etw * NZ)
      local chan = ESTEP and (g * cgo + k0 + ekk0):cast(I64) * E.d_c or jitkc.const(I64, 0)
      eOut = E.dst:at(eT.base + chan)
      if NZ == 2 then ePair = MP.out_pair(E) end
    else
      eM2 = scatter2_tile(E, eimg, eth, etw)
    end
    MP.sticky_stores(E, function()
      for mm = 0, MT - 1 do
        for pg = 0, KW // KWP - 1 do
          jitkc.if_((kw / KWP):eq(pg), function()
            for n = 0, NT - 1 do
              local a = {}
              for b = 0, 3 do a[b] = fin[(b * MT + mm) * NT + n + 1] end
              for e = 0, A.acc_slots - 1 do
                local rw, cl = A:c_coord(eln, e)
                local m0, m1, m2, m3 = a[0]:extract(e), a[1]:extract(e), a[2]:extract(e), a[3]:extract(e)
                local kk = (kw % KWP) * 16 + rw
                local tt = cl + n * 16
                local z = W.at(m, {[0] = m0, m1, m2, m3}) -- Z = M A over the row's 4 bins
                for s2 = 0, NZ - 1 do
                  Zs[((row * NZ + s2) * 16 * KWP + kk) * ZS + tt] = z[s2]
                end
              end
            end
          end)
          jitkc.barrier("lds")
          -- A^T over the 4 rows of virtual channel kk's Z: the tile's 3 x 3 (or 2 x 2) outputs, y[s][r].
          local function tile_out(kk)
            local y = {}
            for s2 = 0, NZ - 1 do
              local zc = {}
              for i = 0, 3 do zc[i] = Zs[((i * NZ + s2) * 16 * KWP + kk) * ZS + eTt] end
              y[s2] = W.at(m, zc)
            end
            return y
          end
          if MODE == 2 then
            -- A thread takes one real channel's two column phases of one row parity pr (the original's mapping):
            -- virtual channels kk0 + 2 pr and kk0 + 2 pr + 1 give dx rows 6 th - xph + 2 r + pr, the tile's 6
            -- contiguous columns 6 tw - xpw + j (scatter2_rows).
            local EJ2 = (8 * KWP * BT + THREADS - 1) // THREADS
            for j = 0, EJ2 - 1 do
              local pi = etid + j * THREADS
              local q = pi / BT
              local pr = q & 1
              local kk0 = (q >> 1) * 4
              local k = k0 + (pg * KWP + kk0 / 16) * (16 * MT) + mm * 16 + kk0 % 16
              local ok = jitkc.and_(eTile, k:lt(cgo))
              if (8 * KWP * BT) % THREADS ~= 0 then ok = jitkc.and_(ok, pi:lt(8 * KWP * BT)) end
              jitkc.if_(ok, function()
                scatter2_rows(E, eM2, g * cgo + k, pr, function(pc, r)
                  -- Row r's Z reads behind an opaque tile index: not merged with the other rows' reads.
                  local tt = jitkc.opaque(eTt)
                  local y = {}
                  for s2 = 0, 2 do
                    local zc = {}
                    for i = 0, 3 do zc[i] = Zs[((i * 3 + s2) * 16 * KWP + kk0 + 2 * pr + pc) * ZS + tt] end
                    y[s2] = W.at(m, zc)[r]
                  end
                  return y
                end)
              end)
            end
          end
          for j = 0, MODE == 2 and -1 or EJ - 1 do
            local pi = etid + j * THREADS
            local kk, k, kc
            if ESTEP then
              -- The channel's step from k0 + kk0, a compile-time constant.
              kc = (pg * KWP + (j * ES) // 16) * (16 * MT) + mm * 16 + (j * ES) % 16
              kk = ekk0 + j * ES
              k = k0 + ekk0 + kc
            else
              kk = pi / BT
              k = k0 + (kk / 16 + pg * KWP) * (16 * MT) + mm * 16 + kk % 16
            end
            local ok = jitkc.and_(eTile, k:lt(cgo))
            if (16 * KWP * BT) % THREADS ~= 0 then ok = jitkc.and_(ok, pi:lt(16 * KWP * BT)) end
            jitkc.if_(ok, function()
              local y = tile_out(kk)
              local yt = {}
              for r = 0, NZ - 1 do
                yt[r] = {}
                for s2 = 0, NZ - 1 do yt[r][s2] = y[s2][r] end
              end
              local coff = ESTEP and jitkc.const(I64, kc) * E.d_c or (g * cgo + k):cast(I64) * E.d_c
              MP.out_write(E, eT, eOut, coff, g * cgo + k, yt, ePair)
            end)
          end
          jitkc.barrier("lds")
        end
      end
    end)
    return nextState
  end

  -- PyTorch's NaN / Inf (slab epilogue): each item's stores fold into a probe and the wave's flag; the fix-up re-walks
  -- the lane's outputs after the loop (in the loop, out_write's per-tile pass cost backward stride 1 2 %, gfx950
  -- 68837090).
  -- The 16-bin layout (RDNA) keeps out_write's per-tile pass.
  if not C.B16 then MP.sticky_begin(E) end
  if knob.pf == 1 then
    local first = context(jitkc.min(jitkc.block_id(0), items - 1))
    local r0, u0 = chunk0(first)
    jitkc.for_(jitkc.block_id(0), items, jitkc.num_groups(0), flatten(first, r0, u0), function(item, ...)
      local ctx, raw0, ufr = unflatten({...}, item)
      return table.unpack(item_body(item, ctx, raw0, ufr))
    end)
  else
    jitkc.for_(jitkc.block_id(0), items, jitkc.num_groups(0), function(item)
      local ctx = context(item)
      local raw0, ufr = chunk0(ctx)
      item_body(item, ctx, raw0, ufr)
    end)
  end
  if C.B16 then return end
  -- The fix-up: the slab epilogue's mapping (item order, passes mm / pg, rounds j, the tile's NZ x NZ outputs).
  local KWP = C.KWP
  local EJ = (16 * KWP * BT + THREADS - 1) // THREADS
  local ES = THREADS // BT
  local ESTEP = ES <= 16 and 16 % ES == 0
  local NZ = m == 3 and 3 or 2
  MP.sticky_end(E, MODE, function(visit)
    local et_ = MP.thread_after(E)
    local eTt = et_ % BT
    local ekk0 = et_ / BT
    jitkc.for_(jitkc.block_id(0), items, jitkc.num_groups(0), function(item)
      local k0, t0, g = decode(item)
      local eT2 = t0 + eTt
      local eTile = eT2:lt(E.tiles)
      local et = jitkc.select(eTile, eT2, jitkc.const(I32, 0))
      local etw = et % E.tw
      local er = et / E.tw
      local eth, eimg = er % E.th, er / E.th
      for mm = 0, MT - 1 do
        for pg = 0, KW // KWP - 1 do
          if MODE == 2 then
            -- The scatter's mapping: one real channel's two column phases of row parity pr, 3 x 3 each.
            local EJ2 = (8 * KWP * BT + THREADS - 1) // THREADS
            jitkc.for_(0, EJ2, 1, function(j)
              local pi = et_ + j * THREADS
              local q = pi / BT
              local pr = q & 1
              local kk0 = (q >> 1) * 4
              local k = k0 + (pg * KWP + kk0 / 16) * (16 * MT) + mm * 16 + kk0 % 16
              local ok = jitkc.and_(eTile, k:lt(cgo))
              if (8 * KWP * BT) % THREADS ~= 0 then ok = jitkc.and_(ok, pi:lt(8 * KWP * BT)) end
              jitkc.if_(ok, function()
                jitkc.for_(0, 2 * NZ * NZ, 1, function(qq)
                  local pc, o = qq / (NZ * NZ), qq % (NZ * NZ)
                  visit(eimg, g * cgo + k + 2 * pr + pc, eth * NZ + o / NZ, etw * NZ + o % NZ)
                end)
              end)
            end)
          else
            jitkc.for_(0, EJ, 1, function(j)
              local pi = et_ + j * THREADS
              local k
              if ESTEP then
                local jes = j * ES
                k = k0 + ekk0 + (pg * KWP + jes / 16) * (16 * MT) + mm * 16 + jes % 16
              else
                local kk = pi / BT
                k = k0 + (kk / 16 + pg * KWP) * (16 * MT) + mm * 16 + kk % 16
              end
              local ok = jitkc.and_(eTile, k:lt(cgo))
              if (16 * KWP * BT) % THREADS ~= 0 then ok = jitkc.and_(ok, pi:lt(16 * KWP * BT)) end
              jitkc.if_(ok, function()
                jitkc.for_(0, NZ * NZ, 1, function(q)
                  visit(eimg, g * cgo + k, eth * NZ + q / NZ, etw * NZ + q % NZ)
                end)
              end)
            end)
          end
        end
      end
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
    jitkc.require(false, "conv_winograd coop: no stage " .. tostring(stage))
  end
end

return M
