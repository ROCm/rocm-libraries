-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.direct: conv_wrw's direct loop (loop 5), a port of the hip kernel provider's k3WrwDirect (ConvWrwDirect.h,
-- ConvWrwGeom.h): gfx950, 16-bit, packed channels-last x and dy, unit height and width stride, unit height dilation
-- (or one filter row). The filter rows (taps), width (s), width dilation (dw), the tile, waves_q (wq) and the ring
-- slots (ns) are compile time; every problem size is runtime.
--
--   jitkc.import("k3.direct").run(E)   -- E: the descriptor's params by name, plus E.knob
--
-- GEMM per tap (r, s): M = input channels (x, the A operand), N = output channels (dy, B), reduction 32 output
-- columns a v_mfma_f32_16x16x32 step. One iteration a row: x row h is read at every filter-width shift (s dw
-- columns), and the dy rows h + ph - r of the filter height are held in a register ring, so one staged pair of rows
-- feeds every (r, s) tap.
-- An item is one (image, output depth) plane's 32-column strip over a row segment (segrows rows; the planner's
-- segs segments a plane). A workgroup of 8 waves owns a channel tile (group, depth tap t, bc input by bk output
-- channels) and walks its items wq at a time: the waves of an item split the channels (wc x wk), the wq items run
-- side by side and their sums meet in item order through LDS.
-- Rows reach LDS by 16-byte buffer -> LDS DMA into ns ring slots, each its own LDS array (so the transpose reads'
-- waits stay exact). The 4-channel groups of column x are XOR-rotated by 4 g(x) (g from three bits of x), so the
-- ds_read_b64_tr_b16 reads hit 32 distinct 8-byte slots; the DMA source address is the rotation's inverse.
-- Ping-pong: wave groups 0-3 and 4-7 run a half step apart; a step is a memory phase (transpose reads and the DMA
-- of the row ns - 1 ahead) and a compute phase (MFMAs at priority 1), each closed by a barrier.
-- A persistent grid walks (tile, item) units in one of two walks (the planner's, `tlong`): cells (0; cell =
-- piece x tiles + tile, workgroups striding over the cells; `tlen` pieces a tile of `sps` items) or a stream (1;
-- workgroup w takes units [w sps, w sps + sps) tile-major; a tile's pieces are the workgroups its units reach, and
-- its last piece writes zeros into the partial slots past its pieces, `tlen` the most pieces of any tile).
-- Workgroups take their logical index in XCD order (xcd 1).
-- Zero-padded products: the multiplies of x row h with dy row h + ph - r run exactly where the reference has them
-- (x row h of the item's segment or a padding row, dy row inside the output), so a non-finite value meets a padding
-- x of 0 as the reference does and never a dy row past the output; the last segment of a plane walks its bottom
-- padding rows.
-- Output (k3.out): the f32 partials [split][g][tap][k][c], or dw itself at one split.

local M = {}

local I32, I64 = "i32", "i64"

-- ConvWrwGeom.h k3dBit / k3dRot / k3dConflictFree / k3dRotation / k3dXCols / k3dLoads (jkl integers).
local function rbit(r, i)
  if r == 0 then return ({3, 1, 0})[i + 1] end
  if r == 1 then return ({1, 3, 0})[i + 1] end
  return ({0, 1, 3})[i + 1]
end
local function rot(r, c, x)
  return (((x >> rbit(r, 0)) & 1) | (((x >> rbit(r, 1)) & 1) << 1) | (((x >> rbit(r, 2)) & 1) << 2)) & (c // 16 - 1)
end
local function conflict_free(r, c, shifts)
  local c4 = c // 4
  for cb = 0, c4 - 1, 4 do
    for sh = 0, shifts - 1 do
      for ph = 0, 1 do
        for rd = 0, 1 do
          local seen = {}
          for l = ph * 32, ph * 32 + 31 do
            local x = (l // 16) * 8 + rd * 4 + (l % 16) // 4 + sh
            local off = (x * c4 + ((cb + l % 4) ~ (4 * rot(r, c, x)))) % 32
            if seen[off] then return false end
            seen[off] = true
          end
        end
      end
    end
  end
  return true
end
function M.rotation(c, shifts)
  if c < 32 or c > 512 or (c & (c - 1)) ~= 0 then return -1 end
  for r = 0, 2 do
    if conflict_free(r, c, shifts) then return r end
  end
  return -1
end
function M.xcols(bc, s, dw)
  return ((32 + (s - 1) * dw) * bc + 511) // 512 * 512 // bc
end
function M.loads(bc, bk, wq, s, dw)
  local nw = 8 // wq
  return (M.xcols(bc, s, dw) * bc // 512 + nw - 1) // nw + (32 * bk // 512 + nw - 1) // nw
end

local function lcm(a, b)
  local x, y = a, b
  while y ~= 0 do x, y = y, x % y end
  return a // x * b
end
local function log2(n)
  local l = 0
  while (1 << l) < n do l = l + 1 end
  return l
end

function M.run(E)
  local kn = E.knob
  local DT = kn.dtype
  jitkc.require(DT == "f16" or DT == "bf16", "k3.direct: 16-bit x and dy")
  jitkc.require(target.name == "gfx950", "k3.direct: gfx950 (16x16x32 atoms, transpose reads, 16-byte DMA)")
  local mfma = jitkc.import("std.mfma")
  local buffer = jitkc.import("std.buffer")
  local ldsTr = jitkc.import("std.lds")
  local sched = jitkc.import("std.sched")
  local A = mfma.atom{ab = DT, shape = "16x16x32"}

  local tile = kn.tile
  local BK, BC = tile // 1000000000, tile // 1000000 % 1000
  local WK, WC = tile // 100000 % 10, tile // 10000 % 10
  local WQ, NSLOT, R, S, DW = kn.wq, kn.ns, kn.taps, kn.s, kn.dw
  local NP = NSLOT - 1                          -- rows in flight ahead of the one multiplied
  local WAVES = 8
  local FC, FK = BC // (16 * WC), BK // (16 * WK)
  jitkc.require(WC * WK * WQ == WAVES and FC >= 1 and FK >= 1 and BC % (16 * WC) == 0 and BK % (16 * WK) == 0,
                "k3.direct: 8 waves of whole 16-channel fragments")
  jitkc.require(NSLOT >= 2 and NSLOT <= 5 and kn.sw == 1 and tile % 10000 == 32, "k3.direct: ring slots, sw 1, bq 32")

  -- Geometry (K3DGeom): rows of 16-byte DMA rounds (512 elements a wave), x rows of SCOLS columns of BC channels,
  -- dy rows of 32 columns of BK channels; a slot holds WQ items' rows and a drain round.
  local ROUND = 512
  local WIN = 32 + (S - 1) * DW                 -- x columns a strip's taps reach
  local SCOLS = M.xcols(BC, S, DW)
  local S_ELEMS, D_ELEMS = SCOLS * BC, 32 * BK
  local S_ROUNDS, D_ROUNDS = S_ELEMS // ROUND, D_ELEMS // ROUND
  local NW = WAVES // WQ                        -- waves an item
  local S_LOADS, D_LOADS = (S_ROUNDS + NW - 1) // NW, (D_ROUNDS + NW - 1) // NW
  local LOADS = S_LOADS + D_LOADS
  local D_BASE = WQ * S_ELEMS
  local DRAIN = WQ * (S_ELEMS + D_ELEMS)
  local SLOT = DRAIN + ROUND
  local KEEP = (NP - 1) * LOADS                 -- DMA left in flight when a row is read
  jitkc.require(KEEP <= 63 and LOADS <= 63, "k3.direct: the ring's loads in flight fit vmcnt")
  local ROTX, ROTD = M.rotation(BC, (S - 1) * DW + 1), M.rotation(BK, 1)
  jitkc.require(ROTX >= 0 and ROTD >= 0, "k3.direct: no conflict-free row rotation for this tile")
  local C4X, C4D = BC // 4, BK // 4
  local LC4X, LC4D = log2(C4X), log2(C4D)

  local function i32(v) return jitkc.const(I32, v) end
  local function wide(v) return v:cast(I64) end
  local OOB = i32(buffer.OOB)
  local function shr(v, n) return jitkc.ushr(v, i32(n)) end
  -- g(x) of a device column x for rotation r over rows of c channels.
  local function grot(r, c, x)
    local b0, b1, b2 = rbit(r, 0), rbit(r, 1), rbit(r, 2)
    return ((shr(x, b0) & 1) | ((shr(x, b1) & 1) << 1) | ((shr(x, b2) & 1) << 2)) & (c // 16 - 1)
  end
  -- Element offset of column x, channel group c4 (4 channels) in a row of c channels (K3DSwz::at).
  local function swz(r, c, x, c4) return (x * (c // 4) + (c4 ~ (grot(r, c, x) * 4))) * 4 end

  -- The ring slots: one LDS array each.
  local slot = {}
  for i = 0, NSLOT - 1 do slot[i] = jitkc.lds(DT, SLOT, {name = "k3d" .. i}) end

  local tid = jitkc.thread_id(0)
  local lane = tid % 64
  local wave = jitkc.uniform(tid / 64)
  local item = wave % WQ
  local rest = wave / WQ                        -- load wave within the item
  local cBase = (rest / WK) * (FC * 16)
  local kBase = (rest % WK) * (FK * 16)
  local wg = wave / 4                           -- ping-pong group

  -- Problem.
  local C, K = E.C, E.K
  local cg, kg = C / E.G, K / E.G
  local H, W, Ho, Wo = E.H, E.W, E.P, E.Q
  local cTiles = (cg + (BC - 1)) / BC
  local kTiles = (kg + (BK - 1)) / BK
  local tiles = E.G * E.T * cTiles * kTiles
  local colBlocks = (Wo + 31) / 32
  local segs, segRows = E.segs, E.segrows
  local items = E.N * E.Z * segs * colBlocks
  local splits, walk, per = E.tlen, E.tlong, E.sps
  local sRowBytes = W * C * 2
  local dRowBytes = Wo * K * 2
  -- Rows the last segment of a plane walks past the input (bottom padding): x row h pairs with dy row h + ph - r.
  local padB = jitkc.max(Ho + (R - 1) - E.pad_h - H, i32(0))
  local units = tiles * items
  -- The row loop's one count for the WQ > 1 items of a step (below).
  local itersAll = WQ > 1 and jitkc.opaque(segRows + (R - 1) + padB, "s") or nil
  local stream = walk:ne(0)

  -- The logical workgroup (XCD-contiguous) and its run of units.
  local nwg = jitkc.num_groups(0)
  local b = jitkc.block_id(0)
  local w = b
  if kn.xcd == 1 then w = jitkc.select((nwg & 7):eq(0), (b & 7) * (nwg / 8) + b / 8, b) end
  local u0 = jitkc.select(stream, w * per, w)
  local u1 = jitkc.select(stream, jitkc.min(w * per + per, units), tiles * splits)

  -- Per-lane LDS offsets of the transpose reads (row-independent): lane l reads 4 channels 4 (l % 4) .. at column
  -- (l / 16) 8 + (l % 16) / 4 (+ 4 for the second read); the read hands lane j channel j at those 4 columns.
  local xl = (lane / 16) * 8 + (lane % 16) / 4
  local c4l = lane % 4
  local sOff, dOff = {}, {}
  for s = 0, S - 1 do
    sOff[s] = {}
    for f = 0, FC - 1 do
      sOff[s][f] = {}
      for rd = 0, 1 do
        sOff[s][f][rd] = item * S_ELEMS + swz(ROTX, BC, xl + (rd * 4 + s * DW), (cBase + f * 16) / 4 + c4l)
      end
    end
  end
  for f = 0, FK - 1 do
    dOff[f] = {}
    for rd = 0, 1 do
      dOff[f][rd] = D_BASE + item * D_ELEMS + swz(ROTD, BK, xl + rd * 4, (kBase + f * 16) / 4 + c4l)
    end
  end

  -- DMA rounds this wave issues: the destination (wave-uniform; rounds past the row go to the drain round).
  local function sRound(i) return rest * S_LOADS + i end
  local function dRound(i) return rest * D_LOADS + i end
  local function sDst(i) return jitkc.select(sRound(i):lt(S_ROUNDS), item * S_ELEMS + sRound(i) * ROUND, i32(DRAIN)) end
  local function dDst(i)
    return jitkc.select(dRound(i):lt(D_ROUNDS), D_BASE + item * D_ELEMS + dRound(i) * ROUND, i32(DRAIN))
  end

  local function tr(base, o0, o1)
    local lo = ldsTr.read_tr16(base, o0)
    local hi = ldsTr.read_tr16(base, o1)
    return A:operand(jitkc.shuffle(lo, hi, {0, 1, 2, 3, 4, 5, 6, 7}))
  end
  local zfrag = A:operand(jitkc.splat(jitkc.const(DT, 0), 8))

  local acc, ring = {}, {}
  for r = 0, R - 1 do
    acc[r] = {}
    for s = 0, S - 1 do
      acc[r][s] = {}
      for x = 0, FC - 1 do
        acc[r][s][x] = {}
        for y = 0, FK - 1 do acc[r][s][x][y] = jitkc.var(A.acc_type, A:zero_acc()) end
      end
    end
    ring[r] = {}
    for y = 0, FK - 1 do ring[r][y] = jitkc.var(zfrag:type(), zfrag) end
  end

  local function bar()
    jitkc.barrier("lds_nowait")
    sched.fence()
  end
  local function drain_to(n) jitkc.wait{vm = n, lgkm = 0} end

  local UNROLL = lcm(NSLOT, R)
  local taps = E.T * R * S

  jitkc.while_({u0}, function(u) return u:lt(u1) end, function(u)
    -- The unit's tile, items [ib, ie), piece (split) and its tile's last piece.
    local tileS = u / items
    local ibS = u - tileS * items
    local ieS = jitkc.select((items - ibS):lt(u1 - u), items, ibS + (u1 - u))
    local tileFirst = tileS * items
    local firstW = tileFirst / per
    local tileC = u % tiles
    local splitC = u / tiles
    local ibC = splitC * per
    local tileI = jitkc.select(stream, tileS, tileC)
    local ib = jitkc.select(stream, ibS, ibC)
    local ie = jitkc.select(stream, ieS, jitkc.min(ibC + per, items))
    local split = jitkc.select(stream, w - firstW, splitC)
    local lastSplit = jitkc.select(stream, (tileFirst + items - 1) / per - firstW, splits - 1)
    local unext = jitkc.select(stream, u + (ieS - ibS), u + nwg)
    local k0 = (tileI % kTiles) * BK
    local c0 = (tileI / kTiles % cTiles) * BC
    local t = tileI / (kTiles * cTiles) % E.T
    local g = tileI / (kTiles * cTiles * E.T)
    for r = 0, R - 1 do
      for s = 0, S - 1 do
        for x = 0, FC - 1 do
          for y = 0, FK - 1 do acc[r][s][x][y]:set(A:zero_acc()) end
        end
      end
    end

    jitkc.for_(ib, ie, WQ, function(it0)
      local my = it0 + item
      local valid = my:lt(ie)
      local mv = jitkc.select(valid, my, i32(0))
      -- Item: (image, output depth, row segment, 32-column block), the block fastest.
      local cb = mv % colBlocks
      local ns = mv / colBlocks
      local nod = ns / segs
      local seg = ns - nod * segs
      local n = nod / E.Z
      local od = nod - n * E.Z
      local id = od * E.stride_d + t * E.dil_d - E.pad_d
      local live = jitkc.and_(valid, id:ult(E.D))
      local h0 = seg * segRows
      local h1 = jitkc.min(h0 + segRows, H)
      local q0 = cb * 32
      local xPlane = wide(H) * wide(W) * wide(C)
      local yPlane = wide(Ho) * wide(Wo) * wide(K)
      -- x reads zero where the depth tap is padding (dy is still read: a non-finite dy there meets x 0).
      local xr = buffer.resource(E.x:at(wide(n) * E.x_sn + wide(jitkc.select(live, id, i32(0))) * xPlane
                                        + wide(g * cg)),
                                 jitkc.select(live, (xPlane * 2):trunc(I32) - g * cg * 2, i32(0)))
      local yr = buffer.resource(E.y:at(wide(n) * E.y_sn + wide(od) * yPlane + wide(g * kg)),
                                 jitkc.select(valid, (yPlane * 2):trunc(I32) - g * kg * 2, i32(0)))
      -- Per-lane column parts of the DMA source offsets (out of range past the image or the group's channels).
      local sV, dV = {}, {}
      for i = 0, S_LOADS - 1 do
        local u2 = sRound(i) * (ROUND // 4) + lane * 2
        local x = shr(u2, LC4X)
        local chan = ((u2 & (C4X - 1)) ~ (grot(ROTX, BC, x) * 4)) * 4
        local col = q0 - E.pad_w + x
        local ok = jitkc.and_(jitkc.and_(sRound(i):lt(S_ROUNDS), x:lt(WIN)),
                              jitkc.and_(col:ult(W), (c0 + chan):lt(cg)))
        sV[i] = jitkc.select(ok, (col * C + c0 + chan) * 2, OOB)
      end
      for i = 0, D_LOADS - 1 do
        local u2 = dRound(i) * (ROUND // 4) + lane * 2
        local x = shr(u2, LC4D)
        local chan = ((u2 & (C4D - 1)) ~ (grot(ROTD, BK, x) * 4)) * 4
        local col = q0 + x
        local ok = jitkc.and_(dRound(i):lt(D_ROUNDS), jitkc.and_(col:lt(Wo), (k0 + chan):lt(kg)))
        dV[i] = jitkc.select(ok, (col * K + k0 + chan) * 2, OOB)
      end
      -- Iteration i: x row h0 + i - (R - 1) (zero outside the segment), dy row h + ph (zero outside the output).
      local function issue(si, i)
        local base = slot[si]
        local h = h0 + i - (R - 1)
        local oh = h + E.pad_h
        local sOk = jitkc.and_(h:ge(h0), h:lt(h1))
        local dOk = oh:ult(Ho)
        local sS = jitkc.select(sOk, h * sRowBytes, i32(0))
        local dS = jitkc.select(dOk, oh * dRowBytes, i32(0))
        for j = 0, D_LOADS - 1 do
          yr:load_lds(jitkc.uniform(base:at(dDst(j))), 16, jitkc.select(dOk, dV[j], OOB), dS)
        end
        for j = 0, S_LOADS - 1 do
          xr:load_lds(jitkc.uniform(base:at(sDst(j))), 16, jitkc.select(sOk, sV[j], OOB), sS)
        end
      end
      -- Prologue: rows 0 .. NP - 1 into slots 0 .. NP - 1; the ring starts empty.
      for i = 0, NP - 1 do issue(i, i32(i)) end
      for r = 0, R - 1 do
        for y = 0, FK - 1 do ring[r][y]:set(zfrag) end
      end
      -- The stagger: group 1 takes one barrier more and runs a half step behind group 0 from here on.
      jitkc.if_(wg:ne(0), function()
        jitkc.wait{vm = KEEP}
        bar()
      end)
      local lastSeg = seg:eq(segs - 1)
      -- Iterations of the row loop. With waves_q (WQ > 1) the WQ items of a step run side by side and share every
      -- workgroup barrier, so they take one count: the longest any item can need (a full segment, the filter's
      -- R - 1 rows and the bottom padding rows), as the original's segRows + R - 1. An item's iterations past its
      -- own rows add nothing: their x rows are not loaded (zero), so a product they form is a zero-padded one
      -- (+0; a non-finite dy there meets x 0 as the last segment's padding rows already have it meet), and rows past
      -- the bottom padding have no dy row inside the output. One item a step keeps its own count.
      local iters = WQ > 1 and itersAll
                    or ((h1 - h0) + (R - 1) + jitkc.select(lastSeg, padB, i32(0)))

      jitkc.for_(0, iters, UNROLL, function(base)
        for U = 0, UNROLL - 1 do
          local RS = U % NSLOT
          local IS = (U + NP) % NSLOT
          local i = base + U
          jitkc.if_(wg:eq(0), function() drain_to(KEEP) end)
          bar()
          sched.prio(0)
          local rs = slot[RS]
          local sf = {}
          for s = 0, S - 1 do
            sf[s] = {}
            for f = 0, FC - 1 do sf[s][f] = tr(rs, sOff[s][f][0], sOff[s][f][1]) end
          end
          local WR = (U + R - 1) % R
          for f = 0, FK - 1 do ring[WR][f]:set(tr(rs, dOff[f][0], dOff[f][1])) end
          issue(IS, i + NP)
          jitkc.if_(wg:ne(0), function() drain_to(KEEP) end)
          bar()
          sched.prio(1)
          -- x row h meets dy row h + ph - r where the reference has the product: h in the segment or a padding
          -- row, the dy row inside the output.
          local h = h0 + i - (R - 1)
          local function mul_row(j)
            local r = R - 1 - j
            local sl = (U + j) % R
            for s = 0, S - 1 do
              for x = 0, FC - 1 do
                for y = 0, FK - 1 do
                  local a = acc[r][s][x][y]
                  a:set(A:mma(sf[s][x], ring[sl][y]:get(), a:get()))
                end
              end
            end
          end
          -- With R > 1 filter rows, an interior step (x row in the segment, every row's dy row inside the output)
          -- multiplies all R rows behind one uniform branch and edge steps test each row: the per-row tests cost R
          -- branches and their scalar compares on every step. One row keeps its single test.
          local inSeg = jitkc.and_(h:ge(h0), h:lt(h1))
          local function edge()
            local xOk = jitkc.or_(inSeg, jitkc.or_(h:lt(0), h:ge(H)))
            for j = 0, R - 1 do
              local r = R - 1 - j
              jitkc.if_(jitkc.and_(xOk, (h + (E.pad_h - r)):ult(Ho)), function() mul_row(j) end)
            end
          end
          if R > 1 then
            local interior = jitkc.and_(inSeg, jitkc.and_((h + (E.pad_h - (R - 1))):ge(0), (h + E.pad_h):lt(Ho)))
            jitkc.if_(interior, function()
              for j = 0, R - 1 do mul_row(j) end
            end, edge)
          else
            edge()
          end
        end
      end)
      -- Drain: every DMA landed and every read retired before the next item's prologue.
      jitkc.wait{vm = 0, lgkm = 0}
      jitkc.if_(wg:eq(0), bar)
      bar()
      sched.prio(0)
    end)

    -- waves_q: the item waves of one channel slice add into item 0's, in item order.
    if WQ > 1 then
      local PER = S * FC * FK
      local red = jitkc.lds("f32", (WQ - 1) * NW * PER * 64 * 4, {name = "k3dred"})
      for r = 0, R - 1 do
        jitkc.if_(item:ne(0), function()
          local o = (((item - 1) * NW + rest) * PER) * 64 + lane
          for s = 0, S - 1 do
            for x = 0, FC - 1 do
              for y = 0, FK - 1 do
                red:store((o + ((s * FC + x) * FK + y) * 64) * 4, acc[r][s][x][y]:get(), 16)
              end
            end
          end
        end)
        jitkc.barrier("lds")
        jitkc.if_(item:eq(0), function()
          for q = 1, WQ - 1 do
            local o = (((q - 1) * NW + rest) * PER) * 64 + lane
            for s = 0, S - 1 do
              for x = 0, FC - 1 do
                for y = 0, FK - 1 do
                  local a = acc[r][s][x][y]
                  a:set(a:get() + red:load((o + ((s * FC + x) * FK + y) * 64) * 4, A.acc_type, 16))
                end
              end
            end
          end
        end)
        jitkc.barrier("lds")
      end
    end

    -- Results: lane holds c = cBase + x 16 + (lane / 16) 4 + e, k = kBase + y 16 + lane % 16; tap (t R + r) S + s.
    jitkc.if_(item:eq(0), function()
      local cl = c0 + cBase + (lane / 16) * 4
      local kl = k0 + kBase + lane % 16
      local OUT = jitkc.import("k3.out").writer(E, g, split)
      OUT.split(function(put)
        for r = 0, R - 1 do
          for s = 0, S - 1 do
            local tb = OUT.tap((t * R + r) * S + s)
            for x = 0, FC - 1 do
              for y = 0, FK - 1 do
                local c = cl + x * 16
                local k = kl + y * 16
                local v = acc[r][s][x][y]:get()
                jitkc.if_(jitkc.and_(c:lt(cg), k:lt(kg)), function()
                  for e = 0, 3 do put(tb, k, c + e, v:extract(e)) end
                end)
              end
            end
          end
        end
      end)
      -- A stream walk's last piece of a tile zeroes the partial slots past its pieces (partials only: one split
      -- writes dw).
      jitkc.if_(jitkc.and_(E.direct:eq(0), split:eq(lastSplit)), function()
        jitkc.for_(split + 1, splits, 1, function(z)
          local Z0 = jitkc.import("k3.out").writer(E, g, z)
          Z0.split(function(put)
            for r = 0, R - 1 do
              for s = 0, S - 1 do
                local tb = Z0.tap((t * R + r) * S + s)
                for x = 0, FC - 1 do
                  for y = 0, FK - 1 do
                    local c = cl + x * 16
                    local k = kl + y * 16
                    jitkc.if_(jitkc.and_(c:lt(cg), k:lt(kg)), function()
                      for e = 0, 3 do put(tb, k, c + e, jitkc.const("f32", 0.0)) end
                    end)
                  end
                end
              end
            end
          end)
        end)
      end)
    end)
    return unext
  end)
end

return M
