-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- dw.hankel: the matrix-core partial kernel of the depthwise backward weights (conv_depthwise_valu_wrw, variant
-- hankel). Port of the hip kernel provider's ConvDepthwiseHankelWrw.h (CONV_DW_VARIANT 2): hipconv's Hankel
-- construction on 4x4x4 MFMA with 16 channels as the instruction's 16 blocks. Channels-last, 16-bit, unit
-- dilation, compile-time filter and stride S (1 or 2, both axes), multiplier 1.
--
--   local hankel = jitkc.import("dw.hankel")
--   hankel.build(P, knob)   -- P: the partial kernel's params by name (dw.wrw's); knob: the descriptor's knobs
--
-- For input row y, channel c and a 4-column step q of the output tile:
--   A[s][k] = x[y][S (q + k) + s - pw]      (Hankel: the shift s on the column)
--   B[k][r] = dy[(y + ph - r) / S][q + k]   (the filter rows' dy rows as columns; zero where S does not divide)
--   C[s][r] += sum_k A[s][k] B[k][r]        = dw[c][r][s] over this row and step
-- Filters wider or taller than 4 tile into 4 x 4 tap groups (each its own accumulator).
--
-- Non-finite values follow PyTorch's backward weights (x's padding multiplies as zeros; positions past the output
-- row and filter rows without a dy row contribute nothing): columns past wo AND the lane's A with a block-uniform
-- mask of the columns before wo (only the tile that crosses wo is masked: the row loop is built masked and plain);
-- an input row with a real filter row that has no dy row here (outside the image or the partition, or at stride 2
-- the other parity) keeps the sums of those filter rows' lanes from before its products. A padding row (outside
-- the image) skips its products, as the original, and sets NaN in the sums whose dy column holds a non-finite
-- value, which is all its products could add.
--
-- At stride 2 the x row is staged in two phase rows (its even and its odd columns), so A[s][k] = phase (s % 2)
-- at k + s / 2: again a shift along one row, read as one 64-bit window a lane.
--
-- A block: 4 waves x nwg groups of 16 channels, a partition of output rows (one image at a time), every q-column
-- tile of those rows. A step stages g input rows: their x rows and the dy rows entering the ring (LDS,
-- channel-major rows; dy keeps the KH + g - 1 rows a step reads, plus a zero slot for taps with no row). The next
-- step's loads are in flight while a step multiplies. One f32 partial a (partition, channel, tap); the fold adds
-- them; with one partition the kernel writes dw itself (the fold's rounding).
-- LDS rows are plain (no swizzle), at a pitch of an odd number of dword pairs, so the 16 channel rows of a wave's
-- operand read land on distinct banks, plus a skew of two dwords every 8 rows; ring slots sit 8 dwords apart
-- modulo 32 banks. Staging loads are 16-byte buffer loads: rows and columns outside the image, and channels past
-- C, read zeros (each image under 2 GiB: applicability).
-- Bodies (knob form): 0, any thread stages any unit of the step's rows (the original's `partial`); 1, each wave
-- stages whole rows through the row's own buffer resource, its lanes' offsets fixed for a tile (`partialRows`);
-- a wave loads and stores only its own tasks' rows, and only rows that are staged.
-- Targets: gfx908 (f16), gfx90a, gfx942, gfx950 (std.mfma 4x4x4).

local dw = jitkc.import("dw.common")
local mfma = jitkc.import("std.mfma")

local M = {}
M.VERSION = 1

local THREADS = 256
local OOB = dw.OOB

local function i32(v) return jitkc.const("i32", v) end
local function i64(v) return type(v) == "number" and v or v:ucast("i64") end
local function zacc() return jitkc.splat(jitkc.const("f32", 0.0), 4) end

-- Row pitches (halves): whole dwords, an odd number of dword pairs.
local function pitchOf(dwords)
  return 2 * ((((dwords + 2) // 2) % 2 == 1) and dwords + 2 or dwords + 4)
end
-- A row's skew (halves): rows 8 apart start two dwords further along. `row` a number or an i32.
local function skewOf(row)
  if type(row) == "number" then return 4 * (row >> 3) end
  return (row >> 3) * 4
end

-- The schedule code q<Q>g<G>w<NWG> (the descriptor's `hankel` knob).
local function schedule(code)
  local out, i = {}, 1
  while i <= #code do
    local ch = code:sub(i, i)
    local j = i + 1
    while j <= #code and code:byte(j) >= 48 and code:byte(j) <= 57 do j = j + 1 end
    out[ch] = tonumber(code:sub(i + 1, j - 1))
    i = j
  end
  return out.q, out.g, out.w
end

-- Floor division (d > 0), device i32.
local function floorDiv(n, d)
  return jitkc.select(n:ge(0), n, n - (d - 1)) / d
end

-- The 8 channel halves of one column (vec<i32,4>) as vec<i16,8>.
local function halves(v) return v:bitcast("vec<i16,8>") end

-- A unit's 4 columns (vec<i32,4> each) to channel-major words: channel e's halves of columns j0..j3 (taking the
-- columns of `cols`), as vec<i16,n>.
local function channel_word(cols, e)
  local h = {}
  for k, col in ipairs(cols) do h[k] = halves(col):extract(e) end
  return jitkc.vec(table.unpack(h))
end

function M.build(P, knob)
  local KH, KW
  if knob.filter == "k3x3" then KH, KW = 3, 3
  elseif knob.filter == "k5x5" then KH, KW = 5, 5
  elseif knob.filter == "k7x7" then KH, KW = 7, 7
  else error("dw.hankel: filter " .. tostring(knob.filter)) end
  local Q, G, NWG = schedule(knob.hankel)
  local S = knob.hstride
  local FORM = knob.form
  local T = knob.dtype
  assert(T == "f16" or T == "bf16", "dw.hankel: 16-bit only")
  assert(Q % 4 == 0 and Q >= 4 and (S == 1 or S == 2) and (S == 1 or (KW + 3) // 4 <= 2))
  local E = dw.elem(T)
  local MM = mfma.atom{ab = T, shape = "4x4x4"}

  local RG, SG = (KH + 3) // 4, (KW + 3) // 4
  local CB = 64 * NWG
  local XG = S == 1 and (Q // 4 + SG) or (Q // 4 + (SG - 1) // 2 + 1)
  local DG = Q // 4
  local XP, DP = pitchOf(2 * XG), pitchOf(2 * DG)
  local PHASE = CB * XP + CB // 2
  local XB = S * CB * XP + S * CB // 2
  local SS = (CB * DP + CB // 2 + 63) // 64 * 64 + 16
  local SLOTS = KH + G - 1
  local XU, DU = S * XG * (CB // 8), DG * (CB // 8)
  local XPT, DPT = (G * XU + THREADS - 1) // THREADS, (G * DU + THREADS - 1) // THREADS

  local x, dy, dwp, partial = P.x, P.y, P.w, P.partial
  local C, Hi, Wi, Ho, Wo = P.C, P.H, P.W, P.P, P.Q
  local ph, pw = P.pad_h, P.pad_w
  local rows = P.N * P.P
  local rpp = P.rows_per_partition
  local taps = KH * KW

  local xs = jitkc.lds("i16", G * XB, {name = "hk_x"})
  local ring = jitkc.lds("i16", (SLOTS + 1) * SS, {name = "hk_ring"})

  local tid = jitkc.thread_id(0)
  local wave = jitkc.uniform(tid >> 6)
  local lane = tid & 63
  local cBlocks = jitkc.udiv(C + (CB - 1), CB)
  local partition = jitkc.udiv(jitkc.block_id(0), cBlocks)
  local c0 = (jitkc.block_id(0) - partition * cBlocks) * CB
  local b = wave * 16 + (lane >> 2)          -- the lane's channel (of its first group) in the block
  local i = lane & 3                         -- its A row (s) and B column (r)
  local laneDword = S == 1 and (i >> 1) or i32(0)
  local ab = S == 1 and ((i & 1) * 2) or ((i >> 1) * 2)   -- the window's byte align
  local laneB = b * DP + skewOf(b)

  -- The zero slot.
  jitkc.for_(tid, SS, THREADS, function(e) ring:store(SLOTS * SS + e, jitkc.const("i16", 0)) end)

  -- ---- staging (form 0: any thread any unit of the step's rows) ----
  -- Unit u of `units` units a row: row gr = all / units, then column word g = unit / (CB / 8), channels cv.
  local function units_of(N, UNITS)
    local list = {}
    for u = 0, N - 1 do
      local all = tid + u * THREADS
      local gr = jitkc.udiv(all, UNITS)
      local unit = all - gr * UNITS
      local g = jitkc.udiv(unit, CB // 8)
      local cv = (unit - g * (CB // 8)) * 8
      list[u] = {gr = gr, g = g, cv = cv, any = gr:lt(G)}
    end
    return list
  end
  local ux, ud = units_of(XPT, XU), units_of(DPT, DU)

  -- Loads a unit list's 4 columns a unit: rowOff(gr) -> element offset of the row in the image or nil-valid pair.
  local function stage_load(list, N, r, rowOffOf, col0, width)
    local v = {}
    for u = 0, N - 1 do
      local un = list[u]
      local off, okRow = rowOffOf(un.gr)
      local live = jitkc.and_(jitkc.and_(un.any, okRow), (c0 + un.cv + 8):le(C))
      v[u] = {}
      for jj = 0, 3 do
        local ix = col0 + un.g * 4 + jj
        local ok = jitkc.and_(live, dw.inside(ix, width))
        v[u][jj] = r:load(jitkc.select(ok, (off + ix * C + c0 + un.cv) * 2, i32(OOB)), "vec<i32,4>")
      end
    end
    return v
  end

  -- The epilogue's operands, formed before the loop and held in VGPRs (opaque copies): each lane's output
  -- bases in dw and the partial workspace, its channel bound and the direct / flip flags. Left to the backend
  -- they lived in SGPRs through the loop (the kernel-argument pointer, c0, the partition), which the loop's
  -- ~100 SGPRs pushed into VGPR-lane spills (gfx950 f16 3x3 q32g1w1: 4 lanes; gfx90a: 8).
  local function vcopy64(pv, T) return jitkc.opaque(pv:bitcast("i64")):bitcast(T) end
  local epi = {}
  for cg = 0, NWG - 1 do
    local c = c0 + b + 64 * cg
    epi[cg] = {
      ok = jitkc.opaque(jitkc.select(c:lt(C), i32(1), i32(0))):ne(0),
      dw = vcopy64(dwp:at(i64(c) * taps), "ptr<" .. T .. ",global>"),
      part = vcopy64(partial:at((i64(partition) * i64(C) + i64(c)) * taps), "ptr<f32,global>"),
    }
  end
  local directV = jitkc.opaque(P.direct):ne(0)
  local flipV = jitkc.opaque(P.flip):ne(0)

  local acc = {}
  for cg = 0, NWG - 1 do
    acc[cg] = {}
    for rg = 0, RG - 1 do
      acc[cg][rg] = {}
      for sg = 0, SG - 1 do acc[cg][rg][sg] = zacc() end
    end
  end
  local function flat(a)
    local out = {}
    for cg = 0, NWG - 1 do for rg = 0, RG - 1 do for sg = 0, SG - 1 do out[#out + 1] = a[cg][rg][sg] end end end
    return out
  end
  local function unflat(list)
    local a, n = {}, 1
    for cg = 0, NWG - 1 do
      a[cg] = {}
      for rg = 0, RG - 1 do
        a[cg][rg] = {}
        for sg = 0, SG - 1 do a[cg][rg][sg] = list[n]; n = n + 1 end
      end
    end
    return a
  end

  local first = partition * rpp
  local last = jitkc.min(rows, first + rpp)
  local nFirst = jitkc.udiv(first, Ho)
  local nLast = jitkc.udiv(jitkc.max(last, i32(1)) - 1, Ho)
  local xImgE = Hi * Wi * C
  local dImgE = Ho * Wo * C
  local tiles = jitkc.udiv(Wo + (Q - 1), Q)

  -- A padding row's contribution: 0 x dy over the tile's columns, so a lane's sums turn to NaN exactly when its dy
  -- column (B, the words the products would read) holds an infinity or a NaN (exponent all ones). One LDS read a
  -- step and tap group, no MFMA. Per dword, |h| + (0x8000 - EXP) sets a half's top bit iff |h| >= EXP (no carry
  -- between the halves: |h| <= 0x7fff).
  local EXP = T == "bf16" and 0x7f80 or 0x7c00
  local ABS = i32(0x7fff7fff)
  local BIAS = i32((0x8000 - EXP) * 0x10001)
  local NAN4 = jitkc.splat(jitkc.const("i32", 0x7fc00000):bitcast("f32"), 4)
  local function padRow(sums, bSlot)
    local a = unflat(flat(sums))
    for cg = 0, NWG - 1 do
      for rg = 0, RG - 1 do
        local m
        for qq = 0, Q - 1, 4 do
          local w = ring:load(bSlot[rg] + (64 * cg * DP + 32 * cg + qq), "vec<i16,4>"):bitcast("vec<i32,2>")
          for e = 0, 1 do
            -- packed halves: a non-finite high half carries into bit 31 by design, so the add wraps
            -- (jitkc.ir_flags("wrap"); under the default nsw LLVM may assume bit 31 clear)
            local u = jitkc.ir_flags("wrap", function() return (w:extract(e) & ABS) + BIAS end)
            m = m and (m | u) or u
          end
        end
        local bad = (m & i32(0x80008000)):ne(0)
        for sg = 0, SG - 1 do a[cg][rg][sg] = jitkc.select(bad, NAN4, a[cg][rg][sg]) end
      end
    end
    return table.unpack(flat(a))
  end

  local sums = {jitkc.for_(nFirst, nLast + 1, 1, flat(acc), function(n, ...)
    local cur = {...}
    -- The image's output rows [o0, o1) of the partition.
    local o0 = jitkc.max(first - n * Ho, i32(0))
    local o1 = jitkc.min(last - n * Ho, Ho)
    local xr = jitkc.buffer(x:at(i64(n) * i64(xImgE)), xImgE * 2)
    local dr = jitkc.buffer(dy:at(i64(n) * i64(dImgE)), dImgE * 2)
    return jitkc.for_(0, tiles, 1, cur, function(t, ...)
      local a = unflat({...})
      local q0 = t * Q
      local crosses = Wo:lt(q0 + Q)   -- the tile reaches past wo (block-uniform)
      local y0 = o0 * S - ph
      local y1 = (o1 - 1) * S - ph + KH
      -- Whether input row yy brings dy row oy into the ring.
      local function entering(yy)
        local num = yy + ph
        local oy = num / S
        local ok = jitkc.and_(jitkc.and_(yy:lt(y1), (num % S):eq(0)), jitkc.and_(oy:ge(o0), oy:lt(o1)))
        return ok, oy
      end
      local loadStep, storeStep
      if FORM == 0 then
        function loadStep(y)
          local sx = stage_load(ux, XPT, xr, function(gr)
            local yy = y + gr
            return yy * (Wi * C), jitkc.and_(jitkc.and_(yy:lt(y1), yy:ge(0)), yy:lt(Hi))
          end, q0 * S - pw, Wi)
          local sd = stage_load(ud, DPT, dr, function(gr)
            local ok, oy = entering(y + gr)
            return oy * (Wo * C), ok
          end, q0, Wo)
          return sx, sd
        end
        function storeStep(y, sx, sd)
          for u = 0, XPT - 1 do
            local un = ux[u]
            jitkc.if_(un.any, function()
              local base = un.gr * XB
              local v = sx[u]
              for e = 0, 7 do
                local row = un.cv + e
                if S == 1 then
                  local at = base + row * XP + skewOf(row) + un.g * 4
                  xs:store(at, channel_word({v[0], v[1], v[2], v[3]}, e))
                else
                  local at = base + row * XP + skewOf(row) + un.g * 2
                  xs:store(at, channel_word({v[0], v[2]}, e))
                  xs:store(at + PHASE, channel_word({v[1], v[3]}, e))
                end
              end
            end)
          end
          for u = 0, DPT - 1 do
            local un = ud[u]
            local ok, oy = entering(y + un.gr)
            jitkc.if_(jitkc.and_(un.any, ok), function()
              local slot = jitkc.urem(oy, SLOTS)
              local v = sd[u]
              for e = 0, 7 do
                local row = un.cv + e
                ring:store(slot * SS + row * DP + skewOf(row) + un.g * 4, channel_word({v[0], v[1], v[2], v[3]}, e))
              end
            end)
          end
        end
      else
        -- Form 1: each wave stages whole rows. Task t (wave-uniform) of a step's G * CH tasks of 64 units loads
        -- row t / CH through that row's own buffer resource; a lane's column and LDS offsets are fixed for the
        -- tile. A wave loads only its own tasks' rows, and only rows that are staged (an x row inside the image
        -- and before y1, a dy row entering the ring): block-uniform branches, as the original.
        local function rowplan(UNITS, PHASED, pitch, col0, width)
          local CH = (UNITS + 63) // 64
          local TASKS = G * CH
          local plan = {}
          for it = 0, (TASKS + 3) // 4 - 1 do
            local tk = wave + 4 * it
            local unit = jitkc.urem(tk, CH) * 64 + lane
            local live = jitkc.and_(tk:lt(TASKS), unit:lt(UNITS))
            local g = jitkc.udiv(unit, CB // 8)
            local cv = (unit - g * (CB // 8)) * 8
            local cols = {}
            for jj = 0, 3 do
              local ix = col0 + g * 4 + jj
              local ok = jitkc.and_(jitkc.and_(live, (c0 + cv + 8):le(C)), dw.inside(ix, width))
              cols[jj] = jitkc.select(ok, (ix * C + c0 + cv) * 2, i32(OOB))
            end
            plan.n = it + 1
          plan[it] = {tk = tk, gr = jitkc.udiv(tk, CH), any = tk:lt(TASKS), live = live, cols = cols,
                        lds = cv * pitch + skewOf(cv) + (PHASED and 2 or 4) * g}
          end
          return plan
        end
        local px = rowplan(XU, S == 2, XP, q0 * S - pw, Wi)
        local pd = rowplan(DU, false, DP, q0, Wo)
        local xRowB, dRowB = Wi * C * 2, Wo * C * 2
        local function xLive(yy) return jitkc.and_(jitkc.and_(yy:lt(y1), yy:ge(0)), yy:lt(Hi)) end
        -- A row not loaded is never stored: its words are poison (no moves).
        local function none4()
          local z = jitkc.splat(i32(0), 4)
          local u = jitkc.shuffle(z, z, {-1, -1, -1, -1})
          return u, u, u, u
        end
        function loadStep(y)
          local vx, vd = {}, {}
          for it = 0, px.n - 1 do
            local pl = px[it]
            local yy = y + pl.gr
            vx[it] = {jitkc.if_(jitkc.and_(pl.any, xLive(yy)), function()
              local r = jitkc.buffer(x:at(i64(n) * i64(xImgE) + i64(yy) * i64(Wi * C)), xRowB)
              local v = {}
              for jj = 0, 3 do v[jj + 1] = r:load(pl.cols[jj], "vec<i32,4>") end
              return table.unpack(v)
            end, none4)}
            for jj = 0, 3 do vx[it][jj] = vx[it][jj + 1] end
          end
          for it = 0, pd.n - 1 do
            local pl = pd[it]
            local ok, oy = entering(y + pl.gr)
            vd[it] = {jitkc.if_(jitkc.and_(pl.any, ok), function()
              local r = jitkc.buffer(dy:at(i64(n) * i64(dImgE) + i64(oy) * i64(Wo * C)), dRowB)
              local v = {}
              for jj = 0, 3 do v[jj + 1] = r:load(pl.cols[jj], "vec<i32,4>") end
              return table.unpack(v)
            end, none4)}
            for jj = 0, 3 do vd[it][jj] = vd[it][jj + 1] end
          end
          return vx, vd
        end
        function storeStep(y, vx, vd)
          for it = 0, px.n - 1 do
            local pl = px[it]
            -- Rows outside the image or past y1 are not staged: the products skip padding rows.
            jitkc.if_(jitkc.and_(jitkc.and_(pl.any, xLive(y + pl.gr)), pl.live), function()
              local base = pl.gr * XB + pl.lds
              local v = vx[it]
              for e = 0, 7 do
                local at = base + e * XP
                if S == 1 then
                  xs:store(at, channel_word({v[0], v[1], v[2], v[3]}, e))
                else
                  xs:store(at, channel_word({v[0], v[2]}, e))
                  xs:store(at + PHASE, channel_word({v[1], v[3]}, e))
                end
              end
            end)
          end
          for it = 0, pd.n - 1 do
            local pl = pd[it]
            local ok, oy = entering(y + pl.gr)
            jitkc.if_(jitkc.and_(jitkc.and_(pl.any, ok), pl.live), function()
              local base = jitkc.urem(oy, SLOTS) * SS + pl.lds
              local v = vd[it]
              for e = 0, 7 do ring:store(base + e * DP, channel_word({v[0], v[1], v[2], v[3]}, e)) end
            end)
          end
        end
      end
      jitkc.barrier("lds")   -- the previous tile's reads are done
      do
        local sx, sd = loadStep(y0)
        storeStep(y0, sx, sd)
      end
      jitkc.barrier("lds")
      -- The tile's steps. Only the tile that crosses wo masks A, so the loop is built twice, masked and
      -- plain, behind one block-uniform branch: a mask on every tile costs two VALU a fragment in the hot loop,
      -- and a branch per step around the products keeps both copies' registers live in one loop.
      local function yloop(masked)
        return jitkc.for_(y0, y1, G, flat(a), function(y, ...)
          local cur2 = unflat({...})
          -- The next step's loads in flight (rows past y1 are not staged: entering() and the x row tests).
          local nsx, nsd = loadStep(y + G)
          for g = 0, G - 1 do
            local yy = y + g
            -- Rows past the tile's last take no part.
            local live = yy:lt(y1)
            local before = flat(cur2)
            cur2 = unflat({jitkc.if_(live, function()
              local acc2 = unflat(before)
              local bSlot, keep = {}, {}
              for rg = 0, RG - 1 do
                local r = 4 * rg + i
                local num = yy + ph - r
                local oy = num / S
                local ok = jitkc.and_(jitkc.and_(r:lt(KH), num:ge(o0 * S)), jitkc.and_((num % S):eq(0), oy:lt(o1)))
                local slot = jitkc.select(ok, jitkc.urem(jitkc.select(ok, oy, i32(0)), SLOTS), i32(SLOTS))
                bSlot[rg] = slot * SS + laneB
                keep[rg] = jitkc.or_(ok, r:ge(KH))
              end
              -- A tap group is careful when one of its filter rows has no dy row here (block-uniform; at stride
              -- 2 every group, by parity): its lanes without a row keep their sums.
              local careful = {}
              for rg = 0, RG - 1 do
                local rHi = math.min(4 * rg + 3, KH - 1)
                careful[rg] = S ~= 1 and jitkc.const("i1", 1)
                              or jitkc.or_((yy + ph - rHi):lt(o0 * S), (yy + ph - 4 * rg):ge(o1 * S))
              end
              -- A padding row (x zeros: yy outside the image) skips its products, as the original; it only
              -- turns to NaN the sums whose dy column holds a non-finite value (PyTorch multiplies the padding).
              return jitkc.if_(jitkc.or_(yy:lt(0), yy:ge(Hi)), function() return padRow(acc2, bSlot) end,
                               function()
                local saved = flat(acc2)
                for cg = 0, NWG - 1 do
                  local ch = b + 64 * cg
                  local aBase = g * XB + (S == 1 and 0 or (i & 1) * PHASE) + ch * XP + skewOf(ch)
                  local aDw = (aBase >> 1) + laneDword    -- the lane's channel row in dwords
                  for qq = 0, Q - 1, 4 do
                    local SPAN = S == 1 and 2 * SG + 1 or SG + 2
                    local d = {}
                    for k = 0, SPAN - 1 do
                      d[k] = xs:bitcast("ptr<i32,lds>"):load(aDw + (qq // 2 + k), "i32")
                    end
                    local av = {}
                    for sg = 0, SG - 1 do
                      local w0 = S == 1 and 2 * sg or sg
                      local lo = jitkc.intrinsic("llvm.amdgcn.alignbyte", "i32", d[w0 + 1], d[w0], ab)
                      local hi = jitkc.intrinsic("llvm.amdgcn.alignbyte", "i32", d[w0 + 2], d[w0 + 1], ab)
                      av[sg] = jitkc.vec(lo, hi)
                    end
                    if masked then
                      -- A's k is output column q0 + qq + k: past wo the halves are zeroed with a block-uniform
                      -- mask.
                      local live4 = Wo - (q0 + qq)
                      local mlo = jitkc.select(live4:ge(2), i32(-1), jitkc.select(live4:ge(1), i32(0xffff), i32(0)))
                      local mhi = jitkc.select(live4:ge(4), i32(-1), jitkc.select(live4:ge(3), i32(0xffff), i32(0)))
                      local mask = jitkc.vec(mlo, mhi)
                      for sg = 0, SG - 1 do av[sg] = av[sg] & mask end
                    end
                    local bv = {}
                    for rg = 0, RG - 1 do
                      bv[rg] = ring:load(bSlot[rg] + (64 * cg * DP + 32 * cg + qq), "vec<i16,4>")
                    end
                    for rg = 0, RG - 1 do
                      for sg = 0, SG - 1 do
                        acc2[cg][rg][sg] = MM:mma(MM:operand(av[sg]), MM:operand(bv[rg]), acc2[cg][rg][sg])
                      end
                    end
                  end
                end
                local sv = unflat(saved)
                for cg = 0, NWG - 1 do
                  for rg = 0, RG - 1 do
                    local useNew = jitkc.or_(keep[rg], jitkc.not_(careful[rg]))
                    for sg = 0, SG - 1 do
                      acc2[cg][rg][sg] = jitkc.select(useNew, acc2[cg][rg][sg], sv[cg][rg][sg])
                    end
                  end
                end
                return table.unpack(flat(acc2))
              end)
            end, function() return table.unpack(before) end)})
          end
          jitkc.barrier("lds")
          -- The last step stages nothing (its loads read zeros): a block-uniform branch, as the original, so the
          -- staging transposes sit outside the MFMA path.
          jitkc.if_((y + G):lt(y1), function() storeStep(y + G, nsx, nsd) end)
          jitkc.barrier("lds")
          return table.unpack(flat(cur2))
        end)
      end
      local out = {jitkc.if_(crosses, function() return yloop(true) end, function() return yloop(false) end)}
      return table.unpack(out)
    end)
  end)}
  local final = unflat(sums)

  -- D: lane (channel b, j = lane % 4); slot v holds C[s = v][r = j].
  for cg = 0, NWG - 1 do
    local e = epi[cg]
    jitkc.if_(e.ok, function()
      for rg = 0, RG - 1 do
        for sg = 0, SG - 1 do
          for v = 0, 3 do
            local r = 4 * rg + i
            local s = 4 * sg + v
            if s < KW then
              jitkc.if_(r:lt(KH), function()
                local tap = r * KW + s
                local total = final[cg][rg][sg]:extract(v)
                jitkc.if_(directV, function()
                  local target = jitkc.select(flipV, (taps - 1) - tap, tap)
                  e.dw[i64(target)] = E.narrow(jitkc.const("f32", 0.0) + total)
                end, function()
                  e.part[i64(tap)] = total
                end)
              end)
            end
          end
        end
      end
    end)
  end
end

return M
