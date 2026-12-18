-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- dw.valu: the VALU depthwise convolution cores (conv_depthwise_valu_fwd / _bwd). Port of the hip kernel
-- provider's CONV_DEPTHWISE_VALU cores (hipconv's VALU depthwise kernels, rocm-libraries PR #10945, with
-- the provider's gather, phase and rowtile additions).
--
--   local valu = jitkc.import("dw.valu")
--   valu.build(P, knob, "fwd")       -- P: the kernel's params by name; knob: the descriptor's knobs
--
-- Variants (knob.variant), each a forward convolution of A into D (dw.common, "run geometry"):
--   floor      any filter, stride, dilation and padding, 1-D to 3-D. Channels-last: a thread owns
--              `wstrip` output columns of one channel; channels-first: one output. A 32-bit body and a
--              64-bit body (tensors or threads past 2^31) under a uniform branch.
--   microtile  channels-last 2-D, unit stride and dilation, compile-time filter: a th x tw output tile
--              a thread from its register input patch (no LDS).
--   fused      channels-last 2-D: the block stages its (bh + kh - 1) x (bw + kw - 1) x bk halo in LDS,
--              each thread copies an (rh + kh - 1) x (rw + kw - 1) patch to registers.
--   lds        as fused with the taps read from LDS (register-light); channels-last 2-D and 3-D, and
--              the channels-first plane tiles (an f32 tile with a pad column).
--   rowtile    channels-last 2-D, compile-time filter and stride: a th x tw tile of vec channels a lane,
--              the input rows streamed through registers (no LDS).
--   gather     backward data only, any stride: one dx element a thread, a sum over the taps that land on
--              it (no zero upsampling).
--   phase      backward data only, 2-D, compile-time filter and stride S, unit dilation: a thread owns
--              the S x S dx pixels sharing one dy window.
-- Accumulation: f32, one fma per tap in (kz, ky, kx) order, one rounding at the store. Every value
-- loaded outside the image is zero (a masked select, or a buffer offset past the records).
-- Targets: all (VALU, LDS, buffer resources; wave32 and wave64).

local dw = jitkc.import("dw.common")

local M = {}
M.VERSION = 1

local function zero() return jitkc.const("f32", 0.0) end

-- Integer helpers of one index width: "i32" (unsigned 32-bit division) or "i64".
local function ints(IT)
  local I = {}
  if IT == "i32" then
    function I.of(v) return v end
    function I.div(a, b) return jitkc.udiv(a, b) end
    function I.lo(v) return v end
  else
    function I.of(v)
      if type(v) == "number" or v:type() == "i64" then return v end
      return v:cast("i64")
    end
    function I.div(a, b) return a / b end
    function I.lo(v) return v:trunc("i32") end
  end
  return I
end

-- The workgroup barrier between an LDS stage and its reads: LDS only (the waves exchange nothing else),
-- which on gfx12 avoids the L0 invalidate of a full barrier.
local function lds_barrier() jitkc.barrier("lds") end

-- tid / q for a tid that varies only across waves (q a multiple of the wave size), made scalar.
local function wave_uniform_div(tid, q)
  if q % target.wave_size == 0 then return jitkc.uniform(tid / q) end
  return tid / q
end

-- ---- backward data: PyTorch semantics for non-finite filters ----
-- PyTorch's backward data sums the existing dy only, but the forward-form tiles (and the phase blocks) multiply
-- staged zeros (dy padding, positions past dy) by the filter, so a non-finite tap would turn such a product into
-- NaN. A thread whose filter has a non-finite tap recomputes its outputs from in-bounds products only
-- (dw.exact_forward / dw.exact_gather); with a finite filter (any real run) the cost is an fma a tap and a skipped
-- branch an output. Forward matches PyTorch as is (it multiplies the padding as zeros too). CTX: the run's geometry.
local CTX = {}
local function exact_forward(c) return dw.exact_forward(CTX.g, CTX.E, CTX.nhwc, c) end
local function exact_gather(n, k, iz, iy, ix) return dw.exact_gather(CTX.g, CTX.E, CTX.nhwc, n, k, iz, iy, ix) end

-- The epilogue hook (forward only) on an f32 result before its rounding, at the output element (n, k, z, p, q)
-- in i64 (the shared conv epilogue hook: a per-element operand's offsets may pass 2^31). The widening is dead
-- unless a chain reads a coordinate. track (backward data's tiles, a Lua boolean): the output joins the
-- thread's non-finite probe (dw.probe), and flush() rewrites the thread's outputs from in-bounds products when
-- the probe is NaN (dw.fixup: one wave-uniform branch after the variant's stores).
local PROBE = nil
local function hook(dir, v, coords, valid, track)
  if track then PROBE = dw.probe(PROBE, v) end
  if dir ~= "fwd" then return v end
  local wide = {}
  for name, c in pairs(coords) do wide[name] = c:type() == "i64" and c or c:cast("i64") end
  return (jitkc.epilogue("y", v, wide, valid))
end

-- Rewrites the thread's outputs when one it tracked is non-finite (backward data, above): device loops over the
-- output grid ext (extents a dimension) with at(i1, i2, ...) -> coords, valid, so the recompute is one copy
-- of code however large the register tile.
local function flush(ext, at)
  local g, E = CTX.g, CTX.E
  local probe = PROBE
  PROBE = nil
  if not probe then return end
  dw.fixup(probe, function()
    local function nest(d, idx)
      if d > #ext then
        local c, valid = at(table.unpack(idx))
        -- Opaque copies: the recompute's addresses must not reuse (and keep live through the hot loop)
        -- values the fast path formed from the same coordinates.
        local oc = {}
        for name, v in pairs(c) do oc[name] = jitkc.opaque(v) end
        c = oc
        jitkc.if_(valid, function()
          local o = dw.element(CTX.nhwc, g.C, c.n, c.k, c.z, c.p, c.q, g.Do, g.Ho, g.Wo)
          g.D[o] = E.narrow(exact_forward(c))
        end)
        return
      end
      jitkc.for_(0, ext[d], 1, function(i)
        local nxt = {table.unpack(idx)}
        nxt[d] = i
        nest(d + 1, nxt)
      end)
    end
    nest(1, {})
  end)
end

-- ---- floor: channels-last W-strip / channels-first one output a thread, any geometry ----

-- The floors' input operand at element index i (an IT value) where v holds. The 32-bit body loads through a
-- whole-tensor buffer resource, whose out-of-range offset reads 0: no 64-bit address and no select on the value
-- (a select of the widened value also kept f16 out of v_fma_mix_f32). The 64-bit body loads element 0 where v
-- fails, and forward selects 0 there (backward data drops the product instead).
local function floor_input(dir, g, E, IT)
  if IT == "i32" then
    local X = dw.rsrc(g.A, dw.bytes(E, {g.N, g.C, g.Di, g.Hi, g.Wi}))
    return function(v, i) return E.widen(X:load(dw.off(E, i, v), E.T)) end
  end
  return function(v, i)
    local x = E.widen(g.A[jitkc.select(v, i, jitkc.const("i64", 0))])
    if dir == "fwd" then return jitkc.select(v, x, zero()) end
    return x
  end
end

local function floor_nhwc(dir, g, E, WS, IT, depth)
  local I = ints(IT)
  local input = floor_input(dir, g, E, IT)
  local BLOCK = jitkc.block_size(0)
  local tid = I.of(jitkc.block_id(0)) * BLOCK + I.of(jitkc.thread_id(0))
  local Wtiles = (g.Wo + (WS - 1)) / WS
  local rest = I.div(tid, I.of(g.C))
  local k = I.lo(tid - rest * I.of(g.C))
  local nxt = I.div(rest, I.of(Wtiles))
  local wt = I.lo(rest - nxt * I.of(Wtiles))
  rest = I.div(nxt, I.of(g.Ho))
  local ho = I.lo(nxt - rest * I.of(g.Ho))
  local dout, n = jitkc.const("i32", 0), rest
  if depth then
    nxt = I.div(rest, I.of(g.Do))
    dout = I.lo(rest - nxt * I.of(g.Do))
    n = nxt
  end
  jitkc.if_(n:lt(I.of(g.N)), function()
    local wo0 = wt * WS
    local wp = g.w:at(k:cast("i64") * (g.kd * g.kh * g.kw):cast("i64"))
    local acc0 = {}
    for j = 1, WS do acc0[j] = zero() end
    local function row(acc, a_row, vy, kz, ky)
      return {jitkc.for_(0, g.kw, 1, acc, function(kx, ...)
        local a = {...}
        local wv = E.widen(wp[dw.tap_index(kz, ky, kx, g.kd, g.kh, g.kw, g.flip)])
        for j = 1, WS do
          local wo = wo0 + (j - 1)
          local iw = wo * g.sw - g.pw + kx * g.dw
          local v = jitkc.and_(vy, jitkc.and_(wo:lt(g.Wo), dw.inside(iw, g.Wi)))
          local x = input(v, a_row + I.of(iw) * I.of(g.C))
          if dir == "fwd" then
            -- PyTorch's forward multiplies the padding as zeros (0 x inf is NaN), as the tiles do.
            a[j] = jitkc.fma(wv, x, a[j])
          else
            -- PyTorch's backward data sums the existing dy only.
            a[j] = jitkc.select(v, jitkc.fma(wv, x, a[j]), a[j])
          end
        end
        return table.unpack(a)
      end)}
    end
    local function plane(acc, base, vz, kz, id)
      return {jitkc.for_(0, g.kh, 1, acc, function(ky, ...)
        local ih = ho * g.sh - g.ph + ky * g.dh
        local vy = jitkc.and_(vz, dw.inside(ih, g.Hi))
        local a_row = ((base + I.of(jitkc.select(vy, ih, 0))) * I.of(g.Wi)) * I.of(g.C) + I.of(k)
        return table.unpack(row({...}, a_row, vy, kz, ky))
      end)}
    end
    local acc
    if depth then
      acc = {jitkc.for_(0, g.kd, 1, acc0, function(kz, ...)
        local id = dout * g.sd - g.pd + kz * g.dd
        local vz = dw.inside(id, g.Di)
        local base = (I.of(n) * I.of(g.Di) + I.of(jitkc.select(vz, id, 0))) * I.of(g.Hi)
        return table.unpack(plane({...}, base, vz, kz, id))
      end)}
    else
      acc = plane(acc0, I.of(n) * I.of(g.Hi), jitkc.const("i1", 1), jitkc.const("i32", 0))
    end
    for j = 1, WS do
      local wo = wo0 + (j - 1)
      local o = (((I.of(n) * I.of(g.Do) + I.of(dout)) * I.of(g.Ho) + I.of(ho)) * I.of(g.Wo) + I.of(wo))
                * I.of(g.C) + I.of(k)
      local ok = wo:lt(g.Wo)
      local v = hook(dir, acc[j], {n = I.lo(n), k = k, z = dout, p = ho, q = wo}, ok)
      jitkc.if_(ok, function() g.D[o] = E.narrow(v) end)
    end
  end)
end

local function floor_nchw(dir, g, E, IT, depth)
  local I = ints(IT)
  local input = floor_input(dir, g, E, IT)
  local BLOCK = jitkc.block_size(0)
  local tid = I.of(jitkc.block_id(0)) * BLOCK + I.of(jitkc.thread_id(0))
  local total = I.of(g.N) * I.of(g.C) * I.of(g.Do) * I.of(g.Ho) * I.of(g.Wo)
  jitkc.if_(tid:lt(total), function()
    local rest = I.div(tid, I.of(g.Wo))
    local wo = I.lo(tid - rest * I.of(g.Wo))
    local nxt = I.div(rest, I.of(g.Ho))
    local ho = I.lo(rest - nxt * I.of(g.Ho))
    local dout = jitkc.const("i32", 0)
    if depth then
      rest = I.div(nxt, I.of(g.Do))
      dout = I.lo(nxt - rest * I.of(g.Do))
      nxt = rest
    end
    rest = I.div(nxt, I.of(g.C))
    local k = I.lo(nxt - rest * I.of(g.C))
    local n = rest
    local wp = g.w:at(k:cast("i64") * (g.kd * g.kh * g.kw):cast("i64"))
    local chan = I.of(n) * I.of(g.C) + I.of(k)
    local function plane(acc, base, vz, kz)
      return jitkc.for_(0, g.kh, 1, {acc}, function(ky, a)
        local ih = ho * g.sh - g.ph + ky * g.dh
        local vy = jitkc.and_(vz, dw.inside(ih, g.Hi))
        local a_row = (base + I.of(jitkc.select(vy, ih, 0))) * I.of(g.Wi)
        return jitkc.for_(0, g.kw, 1, {a}, function(kx, s)
          local iw = wo * g.sw - g.pw + kx * g.dw
          local v = jitkc.and_(vy, dw.inside(iw, g.Wi))
          local x = input(v, a_row + I.of(iw))
          local wv = E.widen(wp[dw.tap_index(kz, ky, kx, g.kd, g.kh, g.kw, g.flip)])
          if dir == "fwd" then
            -- PyTorch's forward multiplies the padding as zeros (0 x inf is NaN), as the tiles do.
            return jitkc.fma(wv, x, s)
          end
          -- PyTorch's backward data sums the existing dy only.
          return jitkc.select(v, jitkc.fma(wv, x, s), s)
        end)
      end)
    end
    local acc
    if depth then
      acc = jitkc.for_(0, g.kd, 1, {zero()}, function(kz, a)
        local id = dout * g.sd - g.pd + kz * g.dd
        local vz = dw.inside(id, g.Di)
        return plane(a, (chan * I.of(g.Di) + I.of(jitkc.select(vz, id, 0))) * I.of(g.Hi), vz, kz)
      end)
    else
      acc = plane(zero(), chan * I.of(g.Hi), jitkc.const("i1", 1), jitkc.const("i32", 0))
    end
    local o = ((chan * I.of(g.Do) + I.of(dout)) * I.of(g.Ho) + I.of(ho)) * I.of(g.Wo) + I.of(wo)
    local v = hook(dir, acc, {n = I.lo(n), k = k, z = dout, p = ho, q = wo}, jitkc.const("i1", 1))
    g.D[o] = E.narrow(v)
  end)
end

-- x and y below 2^31 bytes and the launched threads below 2^31: the 32-bit body.
local function fits32(g, E, threads)
  local lim = jitkc.const("i64", dw.RECORDS)
  return jitkc.and_(jitkc.and_(dw.bytes(E, {g.N, g.C, g.Di, g.Hi, g.Wi}):lt(lim),
                               dw.bytes(E, {g.N, g.C, g.Do, g.Ho, g.Wo}):lt(lim)),
                    threads:lt(lim))
end

local function floor(dir, g, E, K)
  local depth = K.ndims == 3
  local threads
  if K.layout == "NHWC" then
    threads = g.N:cast("i64") * g.Do:cast("i64") * g.Ho:cast("i64")
              * ((g.Wo + (K.wstrip - 1)) / K.wstrip):cast("i64") * g.C:cast("i64")
  else
    threads = g.N:cast("i64") * g.C:cast("i64") * g.Do:cast("i64") * g.Ho:cast("i64") * g.Wo:cast("i64")
  end
  local function body(IT)
    if K.layout == "NHWC" then floor_nhwc(dir, g, E, K.wstrip, IT, depth)
    else floor_nchw(dir, g, E, IT, depth) end
  end
  jitkc.if_(fits32(g, E, threads), function() body("i32") end, function() body("i64") end)
end

-- ---- microtile: register halo patch, no LDS (NHWC 2-D, unit stride and dilation) ----

local function microtile(dir, g, E, K)
  local KH, KW, TH, TW = K.kh, K.kw, K.th, K.tw
  local Htiles = (g.Ho + (TH - 1)) / TH
  local Wtiles = (g.Wo + (TW - 1)) / TW
  local tid = jitkc.global_id(0)
  local rest = jitkc.udiv(tid, g.C)
  local k = tid - rest * g.C
  local nxt = jitkc.udiv(rest, Wtiles)
  local wt = rest - nxt * Wtiles
  rest = jitkc.udiv(nxt, Htiles)
  local ht = nxt - rest * Htiles
  local n = rest
  jitkc.if_(n:lt(g.N), function()
    local ho0, wo0 = ht * TH, wt * TW
    local ih0, iw0 = ho0 - g.ph, wo0 - g.pw
    local X = dw.rsrc(g.A, dw.bytes(E, {g.N, g.C, g.Di, g.Hi, g.Wi}))
    local Y = dw.rsrc(g.D, dw.bytes(E, {g.N, g.C, g.Do, g.Ho, g.Wo}))
    local image = n * g.Hi * g.Wi
    local PH, PW = TH + KH - 1, TW + KW - 1
    local patch = {}
    for py = 0, PH - 1 do
      patch[py] = {}
      local ih = ih0 + py
      local vy = dw.inside(ih, g.Hi)
      for px = 0, PW - 1 do
        local iw = iw0 + px
        local v = jitkc.and_(vy, dw.inside(iw, g.Wi))
        patch[py][px] = E.widen(X:load(dw.off(E, (image + ih * g.Wi + iw) * g.C + k, v), E.T))
      end
    end
    local w = dw.taps(E, g.w:at(k:cast("i64") * (KH * KW)), 1, KH, KW, g.flip)
    local track = dir == "bwd"
    local acc = {}
    for ty = 0, TH - 1 do
      acc[ty] = {}
      for tx = 0, TW - 1 do acc[ty][tx] = zero() end
    end
    for ky = 0, KH - 1 do
      for kx = 0, KW - 1 do
        for ty = 0, TH - 1 do
          for tx = 0, TW - 1 do
            acc[ty][tx] = jitkc.fma(w[ky * KW + kx], patch[ty + ky][tx + kx], acc[ty][tx])
          end
        end
      end
    end
    for ty = 0, TH - 1 do
      local ho = ho0 + ty
      for tx = 0, TW - 1 do
        local wo = wo0 + tx
        local ok = jitkc.and_(ho:lt(g.Ho), wo:lt(g.Wo))
        local v = hook(dir, acc[ty][tx], {n = n, k = k, z = jitkc.const("i32", 0), p = ho, q = wo}, ok, track)
        Y:store(dw.off(E, ((n * g.Ho + ho) * g.Wo + wo) * g.C + k, ok), E.narrow(v))
      end
    end
    flush({TH, TW}, function(ty, tx)
      local ho, wo = ho0 + ty, wo0 + tx
      return {n = n, k = k, z = jitkc.const("i32", 0), p = ho, q = wo}, jitkc.and_(ho:lt(g.Ho), wo:lt(g.Wo))
    end)
  end)
end

-- ---- channels-last LDS stage: the halo'd [LD][LH][LW][BK] block, zeros outside ----

-- Stages the block of image n (element nBase) whose origin is (id0, ih0, iw0) and channel k0 into
-- `tile` (ptr<T,lds>, [pz][py][px][kc], kc innermost). NT threads, compile-time trip counts, every
-- load issued before the thread's LDS stores. 16-byte channel vectors where BK holds whole vectors
-- and C does (a uniform branch).
local function stage_channels_last(g, E, X, tile, nBase, LD, LH, LW, BK, NT, id0, ih0, iw0, k0)
  local tid = jitkc.thread_id(0)
  local VEC = 16 // E.EB
  local function scalar_form()
    local TOTAL = LD * LH * LW * BK
    local ITERS = (TOTAL + NT - 1) // NT
    local vals = {}
    for it = 0, ITERS - 1 do
      local idx = tid + it * NT
      local kc = idx % BK
      local t = idx / BK
      local px = t % LW
      t = t / LW
      local py = t % LH
      local pz = t / LH
      local id, ih, iw, kk = id0 + pz, ih0 + py, iw0 + px, k0 + kc
      local ok = jitkc.and_(jitkc.and_(dw.inside(id, g.Di), dw.inside(ih, g.Hi)),
                            jitkc.and_(dw.inside(iw, g.Wi), kk:lt(g.C)))
      vals[it] = X:load(dw.off(E, nBase + ((id * g.Hi + ih) * g.Wi + iw) * g.C + kk, ok), E.T)
    end
    for it = 0, ITERS - 1 do
      local idx = tid + it * NT
      if TOTAL % NT == 0 or it < ITERS - 1 then
        tile[idx] = vals[it]
      else
        jitkc.if_(idx:lt(TOTAL), function() tile[idx] = vals[it] end)
      end
    end
  end
  if BK % VEC ~= 0 then
    scalar_form()
    return
  end
  jitkc.if_((g.C % VEC):eq(0), function()
    local VT = "vec<" .. E.T .. "," .. VEC .. ">"
    local BV = BK // VEC
    local G = LD * LH * LW * BV
    local GITERS = (G + NT - 1) // NT
    local vals = {}
    for it = 0, GITERS - 1 do
      local gi = tid + it * NT
      local kv = gi % BV
      local t = gi / BV
      local px = t % LW
      t = t / LW
      local py = t % LH
      local pz = t / LH
      local id, ih, iw, kk = id0 + pz, ih0 + py, iw0 + px, k0 + kv * VEC
      local ok = jitkc.and_(jitkc.and_(dw.inside(id, g.Di), dw.inside(ih, g.Hi)),
                            jitkc.and_(dw.inside(iw, g.Wi), kk:lt(g.C)))
      vals[it] = X:load(dw.off(E, nBase + ((id * g.Hi + ih) * g.Wi + iw) * g.C + kk, ok), VT)
    end
    for it = 0, GITERS - 1 do
      local gi = tid + it * NT
      if G % NT == 0 or it < GITERS - 1 then
        tile:store(gi * VEC, vals[it])
      else
        jitkc.if_(gi:lt(G), function() tile:store(gi * VEC, vals[it]) end)
      end
    end
  end, scalar_form)
end

-- The block of a channels-last LDS tile: (n, [db,] hb, wb, kb) from block_id(0), channels fastest.
local function block_coords(g, BD, BH, BW, BK, depth)
  local blk = jitkc.block_id(0)
  local Kblocks = (g.C + (BK - 1)) / BK
  local Wblocks = (g.Wo + (BW - 1)) / BW
  local Hblocks = (g.Ho + (BH - 1)) / BH
  local kb = jitkc.urem(blk, Kblocks)
  blk = jitkc.udiv(blk, Kblocks)
  local wb = jitkc.urem(blk, Wblocks)
  blk = jitkc.udiv(blk, Wblocks)
  local hb = jitkc.urem(blk, Hblocks)
  blk = jitkc.udiv(blk, Hblocks)
  local db = jitkc.const("i32", 0)
  if depth then
    local Dblocks = (g.Do + (BD - 1)) / BD
    db = jitkc.urem(blk, Dblocks)
    blk = jitkc.udiv(blk, Dblocks)
  end
  return blk, db, hb, wb, kb
end

-- ---- fused / lds (channels-last, 2-D and 3-D) ----

local function tile_nhwc(dir, g, E, K)
  local depth = K.ndims == 3
  local KD = depth and K.kd or 1
  local KH, KW = K.kh, K.kw
  local BD, RD = depth and K.bd or 1, depth and K.rd or 1
  local BH, BW, BK, RH, RW = K.bh, K.bw, K.bk, K.rh, K.rw
  local LD, LH, LW = BD + KD - 1, BH + KH - 1, BW + KW - 1
  local NT = (BD // RD) * (BH // RH) * (BW // RW) * BK
  local tile = jitkc.lds(E.T, LD * LH * LW * BK)
  local n, db, hb, wb, kb = block_coords(g, BD, BH, BW, BK, depth)
  local do0, ho0, wo0, k0 = db * BD, hb * BH, wb * BW, kb * BK
  local X = dw.rsrc(g.A, dw.bytes(E, {g.N, g.C, g.Di, g.Hi, g.Wi}))
  local Y = dw.rsrc(g.D, dw.bytes(E, {g.N, g.C, g.Do, g.Ho, g.Wo}))
  local tid = jitkc.thread_id(0)
  local kl = tid % BK
  local k = k0 + kl
  local kv = k:lt(g.C)
  -- A channel past C reads the last channel's filter; its outputs are not stored.
  local kc = jitkc.select(kv, k, g.C - 1)
  local wp = g.w:at(kc:cast("i64") * (KD * KH * KW))
  -- fused keeps the filter in registers (the patch is reused across it), and so does lds for up to 27
  -- taps (3x3x3: 16-byte loads up front, as the original; tap a use cost 27 loads in the hot loop and ran
  -- at 0.91x); a larger lds filter (9x9) loads each tap where it is used (register-light: preloaded, 81
  -- taps took 166 VGPRs). A preloaded filter's loads issue ahead of the stage's, held packed (16-bit: two
  -- taps a register) and unpacked after the barrier: one memory latency for both, where loading it after
  -- the barrier waited a second one.
  local preload = K.variant == "fused" or KD * KH * KW <= 27
  local wvec, wunpack
  if preload then wvec, wunpack = dw.taps_of(E, {wp}, KD, KH, KW, g.flip, {lazy = true}) end
  stage_channels_last(g, E, X, tile, n * g.Di * g.Hi * g.Wi * g.C, LD, LH, LW, BK, NT,
                      do0 - g.pd, ho0 - g.ph, wo0 - g.pw, k0)
  lds_barrier()
  local w = preload and wunpack(wvec)[1] or nil

  local rest = wave_uniform_div(tid, BK)
  local wtile = rest % (BW // RW)
  rest = rest / (BW // RW)
  local htile = rest % (BH // RH)
  local dtile = rest / (BH // RH)
  local oz, oy, ox = dtile * RD, htile * RH, wtile * RW
  local track = dir == "bwd"
  local function lds_at(z, y, x)
    return E.widen(tile[((z * LH + y) * LW + x) * BK + kl])
  end
  local acc = {}
  for tz = 0, RD - 1 do
    acc[tz] = {}
    for ty = 0, RH - 1 do
      acc[tz][ty] = {}
      for tx = 0, RW - 1 do acc[tz][ty][tx] = zero() end
    end
  end
  if K.variant == "fused" then
    -- The (RH + KH - 1) x (RW + KW - 1) patch in registers (2-D only).
    local patch = {}
    for py = 0, RH + KH - 2 do
      patch[py] = {}
      for px = 0, RW + KW - 2 do patch[py][px] = lds_at(0, oy + py, ox + px) end
    end
    for ky = 0, KH - 1 do
      for kx = 0, KW - 1 do
        for ty = 0, RH - 1 do
          for tx = 0, RW - 1 do
            acc[0][ty][tx] = jitkc.fma(w[ky * KW + kx], patch[ty + ky][tx + kx], acc[0][ty][tx])
          end
        end
      end
    end
  else
    for kz = 0, KD - 1 do
      for ky = 0, KH - 1 do
        for kx = 0, KW - 1 do
          local t = (kz * KH + ky) * KW + kx
          local wv = w and w[t] or dw.tap(E, wp, t, KD * KH * KW, g.flip)
          for tz = 0, RD - 1 do
            for ty = 0, RH - 1 do
              for tx = 0, RW - 1 do
                acc[tz][ty][tx] = jitkc.fma(wv, lds_at(oz + tz + kz, oy + ty + ky, ox + tx + kx),
                                            acc[tz][ty][tx])
              end
            end
          end
        end
      end
    end
  end
  local nOut = n * g.Do * g.Ho * g.Wo * g.C
  for tz = 0, RD - 1 do
    local d = do0 + oz + tz
    for ty = 0, RH - 1 do
      local ho = ho0 + oy + ty
      for tx = 0, RW - 1 do
        local wo = wo0 + ox + tx
        local ok = jitkc.and_(jitkc.and_(kv, d:lt(g.Do)), jitkc.and_(ho:lt(g.Ho), wo:lt(g.Wo)))
        local v = hook(dir, acc[tz][ty][tx], {n = n, k = k, z = d, p = ho, q = wo}, ok, track)
        Y:store(dw.off(E, nOut + ((d * g.Ho + ho) * g.Wo + wo) * g.C + k, ok), E.narrow(v))
      end
    end
  end
  flush({RD, RH, RW}, function(tz, ty, tx)
    local d, ho, wo = do0 + oz + tz, ho0 + oy + ty, wo0 + ox + tx
    return {n = n, k = k, z = d, p = ho, q = wo},
           jitkc.and_(jitkc.and_(kv, d:lt(g.Do)), jitkc.and_(ho:lt(g.Ho), wo:lt(g.Wo)))
  end)
end

-- ---- lds, channels-first: plane tiles of BK channels, f32 in LDS with a pad column ----

local function tile_nchw(dir, g, E, K)
  local KH, KW, BH, BW, BK, RH, RW = K.kh, K.kw, K.bh, K.bw, K.bk, K.rh, K.rw
  local HH, HW, PITCH = BH + KH - 1, BW + KW - 1, BW + KW
  local TX, TY = BW // RW, BH // RH
  local THREADS = TX * TY * BK
  local TOTAL = BK * HH * HW
  local ITERS = (TOTAL + THREADS - 1) // THREADS
  local tile = jitkc.lds("f32", BK * HH * PITCH)
  local n, _, th, tw, cb = block_coords(g, 1, BH, BW, BK, false)
  local oy0, ox0 = th * BH, tw * BW
  local iy0, ix0 = oy0 - g.ph, ox0 - g.pw
  local c0 = cb * BK
  local tid = jitkc.thread_id(0)
  local X = dw.rsrc(g.A, dw.bytes(E, {g.N, g.C, g.Di, g.Hi, g.Wi}))
  local Y = dw.rsrc(g.D, dw.bytes(E, {g.N, g.C, g.Do, g.Ho, g.Wo}))
  local nBase = n * g.C * g.Hi * g.Wi
  local vals = {}
  for it = 0, ITERS - 1 do
    local i = tid + it * THREADS
    local col = i % HW
    local r = i / HW
    local row = r % HH
    local c = c0 + r / HH
    local iy, ix = iy0 + row, ix0 + col
    local ok = jitkc.and_(c:lt(g.C), jitkc.and_(dw.inside(iy, g.Hi), dw.inside(ix, g.Wi)))
    vals[it] = E.widen(X:load(dw.off(E, nBase + (c * g.Hi + iy) * g.Wi + ix, ok), E.T))
  end
  local tx = tid % TX
  local ty = (tid / TX) % TY
  local kc = wave_uniform_div(tid, TX * TY)
  local c = c0 + kc
  -- A block of one wave (no other wave of the block hides the stage's latency): the filter loads issue with the
  -- stage's (a channel past C reads the last channel's filter; its outputs are not stored), held packed through
  -- the stage and unpacked after the barrier: one memory latency for both (gfx950 matched, fwd b16x16x4 r4x4:
  -- n16 1.07x, n128 0.99-1.00x; bwd 0.97-0.98x). Larger blocks load it after the barrier: issued early it cost
  -- 2-5% there (gfx950 matched, bwd b16x32x2 r2x4 0.95-0.96x, b8x8x8 r2x2 0.98x, f16 3x3 b16x32x2 0.96x).
  -- A buffer resource needs a wave-uniform base: only when a channel's threads fill whole waves
  -- (TX x TY a multiple of the wave). Otherwise (8x8 tiles of 2x2: 16 threads a channel) the
  -- resource would be divergent and every tap load a waterfall loop: global loads instead.
  local uniformC = (TX * TY) % target.wave_size == 0
  local early = THREADS <= target.wave_size
  local wvec, wunpack
  if early then
    local cw = jitkc.select(c:lt(g.C), c, g.C - 1)
    wvec, wunpack = dw.taps_of(E, {g.w:at(cw:cast("i64") * (KH * KW))}, 1, KH, KW, g.flip,
                               {lazy = true, keep16 = true})
  end
  for it = 0, ITERS - 1 do
    local i = tid + it * THREADS
    local col = i % HW
    local r = i / HW
    local function put() tile[r * PITCH + col] = vals[it] end
    if TOTAL % THREADS == 0 or it < ITERS - 1 then put() else jitkc.if_(i:lt(TOTAL), put) end
  end
  lds_barrier()
  jitkc.if_(c:lt(g.C), function()
    local w = early and wunpack(wvec)[1]
      or dw.taps(E, g.w:at(c:cast("i64") * (KH * KW)), 1, KH, KW, g.flip, {uniform = uniformC})
    local track = dir == "bwd"
    local acc = {}
    for r = 0, RH - 1 do
      acc[r] = {}
      for j = 0, RW - 1 do acc[r][j] = zero() end
    end
    local base = kc * (HH * PITCH)
    for r = 0, RH - 1 do
      for ky = 0, KH - 1 do
        local rowp = base + (ty * RH + r + ky) * PITCH + tx * RW
        local seg = {}
        for j = 0, RW + KW - 2 do seg[j] = tile[rowp + j] end
        for kx = 0, KW - 1 do
          for j = 0, RW - 1 do
            -- f16 taps stay 16-bit (keep16), widened inside the fma (v_fma_mix_f32)
            acc[r][j] = jitkc.fma(E.widen(w[ky * KW + kx]), seg[j + kx], acc[r][j])
          end
        end
      end
    end
    local nOut = n * g.C * g.Ho * g.Wo
    for r = 0, RH - 1 do
      local oy = oy0 + ty * RH + r
      local orow = nOut + (c * g.Ho + oy) * g.Wo
      for j = 0, RW - 1 do
        local ox = ox0 + tx * RW + j
        local ok = jitkc.and_(oy:lt(g.Ho), ox:lt(g.Wo))
        local v = hook(dir, acc[r][j], {n = n, k = c, z = jitkc.const("i32", 0), p = oy, q = ox}, ok, track)
        Y:store(dw.off(E, orow + ox, ok), E.narrow(v))
      end
    end
    flush({RH, RW}, function(r, j)
      local oy, ox = oy0 + ty * RH + r, ox0 + tx * RW + j
      return {n = n, k = c, z = jitkc.const("i32", 0), p = oy, q = ox}, jitkc.and_(oy:lt(g.Ho), ox:lt(g.Wo))
    end)
  end)
end

-- ---- rowtile: register tile a lane, input rows streamed (NHWC 2-D) ----

local function rowtile(dir, g, E, K)
  local KH, KW, ST, TH, TW, V = K.kh, K.kw, K.stride, K.th, K.tw, K.vec
  local T, EB = E.T, E.EB
  local SW = (TW - 1) * ST + KW
  local RN = (TH - 1) * ST + KH
  local VT = V > 1 and ("vec<" .. T .. "," .. V .. ">") or T
  -- SLP would pair the two channels' fmas into vector fmas and sink them past the row fences.
  jitkc.autovectorize(false)
  local wt = jitkc.block_id(0)
  local ntl = jitkc.block_id(2)
  local Htiles = (g.Ho + (TH - 1)) / TH
  local n = ntl / Htiles
  local ht = ntl - n * Htiles
  local gch = jitkc.block_id(1) * jitkc.block_size(0) + jitkc.thread_id(0)
  jitkc.if_(gch:lt(g.C / V), function()
    local k0 = gch * V
    local function op(v) return T == "f16" and v or E.widen(v) end
    local wv = {}
    local acc = {}
    for c = 0, V - 1 do
      acc[c] = {}
      for ty = 0, TH - 1 do
        acc[c][ty] = {}
        for tx = 0, TW - 1 do acc[c][ty][tx] = zero() end
      end
    end
    -- Lane byte offsets of the row's pixels, the same in every row: a column left of the image wraps
    -- past 2^31, one right of it lands past the row's records.
    local ih0 = ht * (TH * ST) - g.ph
    local iw0 = wt * (TW * ST) - g.pw
    local rowBytes = g.Wi * g.C * EB
    local xo = {}
    for sx = 0, SW - 1 do xo[sx] = ((iw0 + sx) * g.C + k0) * EB end
    -- A row's loads (issue) and its FMA operands (split: an operand waits for its load).
    local function issueRow(r)
      local ih = ih0 + r
      local vy = dw.inside(ih, g.Hi)
      local xr = jitkc.buffer(g.A:at((n * g.Hi + jitkc.select(vy, ih, 0)):cast("i64") * (g.Wi * g.C):cast("i64")),
                              jitkc.select(vy, rowBytes, 0))
      local raw = {}
      for sx = 0, SW - 1 do raw[sx] = xr:load(xo[sx], VT) end
      return raw
    end
    local function operands(raw)
      local row = {}
      for sx = 0, SW - 1 do
        local v = raw[sx]
        row[sx] = {}
        for c = 0, V - 1 do row[sx][c] = op(V > 1 and v:extract(c) or v) end
      end
      return row
    end
    local function loadRow(r) return operands(issueRow(r)) end
    local function fmas(cur, r)
      for ty = 0, TH - 1 do
        local ky = r - ty * ST
        if ky >= 0 and ky < KH then
          for kx = 0, KW - 1 do
            for tx = 0, TW - 1 do
              for c = 0, V - 1 do
                local a, b = wv[c][ky * KW + kx], cur[tx * ST + kx][c]
                if T == "f16" then a, b = a:cast("f32"), b:cast("f32") end
                acc[c][ty][tx] = jitkc.fma(a, b, acc[c][ty][tx])
              end
            end
          end
        end
      end
    end
    -- The rows, streamed, a scheduling fence after each row's fmas keeping the rows apart. Wave64
    -- (CDNA): each row's loads issue before the previous row's fmas (two rows live); wave32 (RDNA): after
    -- them (one row live), which measured faster there on the HIP original.
    local sched = jitkc.import("std.sched")
    local prefetch = target.wave_size == 64
    -- The first row issues before the filters, whose branch on flip waits for its loads: one memory latency
    -- for the row and the filters, not one for the filters and another for the row. (Issuing the prefetched
    -- second row there too held more registers: gfx950 f32 5x5 t2x8, 95 -> 102 VGPRs; it issues after the
    -- branch, in flight while the first row's FMAs run, as before.)
    local raw0 = issueRow(0)
    -- The filters of the lane's channels under one branch, f16 kept 16-bit (the fma widens them:
    -- v_fma_mix_f32).
    local wps = {}
    for c = 0, V - 1 do wps[c + 1] = g.w:at((k0 + c):cast("i64") * (KH * KW)) end
    local taps = dw.taps_of(E, wps, 1, KH, KW, g.flip, {keep16 = true})
    for c = 0, V - 1 do wv[c] = taps[c + 1] end
    local cur = operands(raw0)
    local first = prefetch and RN > 1 and loadRow(1) or nil
    for r = 0, RN - 1 do
      local nxt
      if prefetch and r + 1 < RN then nxt = r == 0 and first or loadRow(r + 1) end
      fmas(cur, r)
      sched.fence()
      if r + 1 < RN then cur = prefetch and nxt or loadRow(r + 1) end
    end
    local wo0 = wt * TW
    local outRowBytes = g.Wo * g.C * EB
    for ty = 0, TH - 1 do
      local ho = ht * TH + ty
      local vo = ho:lt(g.Ho)
      local yr = jitkc.buffer(g.D:at((n * g.Ho + jitkc.select(vo, ho, 0)):cast("i64") * (g.Wo * g.C):cast("i64")),
                              jitkc.select(vo, outRowBytes, 0))
      for tx = 0, TW - 1 do
        local q = wo0 + tx
        local outs = {}
        for c = 0, V - 1 do
          local v = hook(dir, acc[c][ty][tx], {n = n, k = k0 + c, z = jitkc.const("i32", 0), p = ho, q = q},
                         jitkc.and_(vo, q:lt(g.Wo)))
          outs[#outs + 1] = E.narrow(v)
          -- The probe reads the stored value, so no f32 result outlives its store.
          if dir == "bwd" then PROBE = dw.probe(PROBE, outs[#outs]) end
        end
        -- Load-bearing for gfx1250's whole-vector buffer stores: the rowtile applicability's C % vec == 0 keeps
        -- this vector inside the row's resource (relaxing it needs Resource:store_partial here).
        yr:store((q * g.C + k0) * EB, V > 1 and jitkc.vec(table.unpack(outs)) or outs[1])
      end
    end
    flush({TH, TW, V}, function(ty, tx, c)
      local ho, q = ht * TH + ty, wo0 + tx
      return {n = n, k = k0 + c, z = jitkc.const("i32", 0), p = ho, q = q}, jitkc.and_(ho:lt(g.Ho), q:lt(g.Wo))
    end)
  end)
end

-- ---- gather: backward data, one dx element a thread, any stride (64-bit indices) ----

local function gather(g, E, K)
  local BLOCK = jitkc.block_size(0)
  local tid = jitkc.block_id(0):cast("i64") * BLOCK + jitkc.thread_id(0):cast("i64")
  local L = function(v) return v:cast("i64") end
  local total = L(g.N) * L(g.C) * L(g.Do) * L(g.Ho) * L(g.Wo)
  jitkc.if_(tid:lt(total), function()
    local k, ix, iy, iz, n
    local rest = tid
    local function take(d) local r = rest % L(d); rest = rest / L(d); return r:trunc("i32") end
    if K.layout == "NHWC" then
      k = take(g.C); ix = take(g.Wo); iy = take(g.Ho); iz = take(g.Do); n = rest
    else
      ix = take(g.Wo); iy = take(g.Ho); iz = take(g.Do); k = take(g.C); n = rest
    end
    local wp = g.w:at(L(k) * L(g.kd * g.kh * g.kw))
    -- The dy element of tap t on one axis: s = i + pad - t * dil on the stride grid, inside dy.
    -- TODO(break): a skipped tap is an if_ with results (no `continue` yet).
    local function axis(i, pad, t, dil, stride, extent)
      local s = i + pad - t * dil
      local o = s / stride
      return o, jitkc.and_(jitkc.and_(s:ge(0), (s % stride):eq(0)), o:lt(extent))
    end
    local function wloop(acc, base, vzy, kz, ky)
      return jitkc.for_(0, g.kw, 1, {acc}, function(kx, a)
        local ox, ok = axis(ix, g.pw, kx, g.dw, g.sw, g.Wi)
        return jitkc.if_(ok, function()
          local idx = K.layout == "NHWC" and ((base + L(ox)) * L(g.C) + L(k)) or (base + L(ox))
          local wv = E.widen(wp[dw.tap_index(kz, ky, kx, g.kd, g.kh, g.kw, g.flip)])
          return jitkc.fma(wv, E.widen(g.A[idx]), a)
        end, function() return a end)
      end)
    end
    local function hloop(acc, base, kz)
      return jitkc.for_(0, g.kh, 1, {acc}, function(ky, a)
        local oy, ok = axis(iy, g.ph, ky, g.dh, g.sh, g.Hi)
        return jitkc.if_(ok, function()
          return wloop(a, (base + L(oy)) * L(g.Wi), nil, kz, ky)
        end, function() return a end)
      end)
    end
    local plane0 = K.layout == "NHWC" and L(n) or (L(n) * L(g.C) + L(k))
    local acc = jitkc.for_(0, g.kd, 1, {zero()}, function(kz, a)
      local oz, ok = axis(iz, g.pd, kz, g.dd, g.sd, g.Di)
      return jitkc.if_(ok, function()
        return hloop(a, (plane0 * L(g.Di) + L(oz)) * L(g.Hi), kz)
      end, function() return a end)
    end)
    local o
    if K.layout == "NHWC" then
      o = (((L(n) * L(g.Do) + L(iz)) * L(g.Ho) + L(iy)) * L(g.Wo) + L(ix)) * L(g.C) + L(k)
    else
      o = (((L(n) * L(g.C) + L(k)) * L(g.Do) + L(iz)) * L(g.Ho) + L(iy)) * L(g.Wo) + L(ix)
    end
    g.D[o] = E.narrow(acc)
  end)
end

-- ---- phase: backward data by stride phase blocks (2-D, compile-time filter and stride) ----

-- The taps of phase (ry, rx): (ry + S m, rx + S mm) for the window's (m, mm) that land in the filter.
local function phase_nhwc(g, E, K)
  local sched = jitkc.import("std.sched")
  local KH, KW, S, VEC, CVB = K.kh, K.kw, K.stride, K.vec, K.bk
  local PIX = 256 // CVB
  local BC = CVB * VEC
  local MY, MX = (KH + S - 1) // S, (KW + S - 1) // S
  -- The filter slice in the element type (exact: the filter is stored in it), half the registers
  -- of f32 taps; the window and the taps of a 7x7 phase then fit wave32's 256 VGPRs.
  local sW = jitkc.lds(E.T, KH * KW * BC)
  local tid = jitkc.thread_id(0)
  local cblocks = (g.C + (BC - 1)) / BC
  local pblock = jitkc.udiv(jitkc.block_id(0), cblocks)
  local cb = (jitkc.block_id(0) - pblock * cblocks) * BC
  -- The block's filter slice, f32, taps reflected in convolution mode; zeros past C.
  local NW = KH * KW * BC
  for i0 = 0, NW - 1, 256 do
    local i = tid + i0
    local function put()
      local tap = i / BC
      local cc = i - tap * BC
      local ch = cb + cc
      local src = jitkc.select(g.flip, (KH * KW - 1) - tap, tap)
      local okc = ch:lt(g.C)
      local wv = g.w[jitkc.select(okc, ch, 0):cast("i64") * (KH * KW) + src:cast("i64")]
      sW[i] = jitkc.select(okc, wv, jitkc.const(E.T, 0.0))
    end
    if i0 + 256 <= NW then put() else jitkc.if_(i:lt(NW), put) end
  end
  lds_barrier()
  local qh = (g.Ho - 1 + g.ph) / S + 1
  local qw = (g.Wo - 1 + g.pw) / S + 1
  local cv = tid % CVB
  local tp = tid / CVB
  local c0 = cb + cv * VEC
  local pix = pblock * PIX + tp
  jitkc.if_(jitkc.and_(pix:lt(g.N * qh * qw), c0:lt(g.C)), function()
    local qx = pix % qw
    local rest = pix / qw
    local qy = rest % qh
    local n = rest / qh
    local VT = "vec<" .. E.T .. "," .. VEC .. ">"
    -- The dy window position (m, mm): whether it lies in dy, and its element offset at channel c0.
    local function window_at(m, mm)
      local oy, ox = qy - m, qx - mm
      local inn = jitkc.and_(jitkc.and_(oy:ge(0), oy:lt(g.Hi)), jitkc.and_(ox:ge(0), ox:lt(g.Wi)))
      local base = ((n * g.Hi + jitkc.select(inn, oy, 0)):cast("i64") * g.Wi:cast("i64")
                    + jitkc.select(inn, ox, 0):cast("i64")) * g.C:cast("i64") + c0:cast("i64")
      return inn, base
    end
    -- The S x S phases of one channel vector (lanes e of win, sW columns cv * VEC + e0 + e), each
    -- stored by store(d, outs) where its dx pixel exists.
    -- The element offset of dx pixel (y, x) at channel c0.
    local function pixel(y, x)
      return ((n * g.Ho + y):cast("i64") * g.Wo:cast("i64") + x:cast("i64")) * g.C:cast("i64") + c0:cast("i64")
    end
    local function phases(win, lanes, e0, store)
      local probe
      for ry = 0, S - 1 do
        local y = qy * S + ry - g.ph
        for rx = 0, S - 1 do
          local x = qx * S + rx - g.pw
          local acc = {}
          for e = 0, lanes - 1 do acc[e] = zero() end
          for m = 0, MY - 1 do
            if ry + S * m < KH then
              for mm = 0, MX - 1 do
                if rx + S * mm < KW then
                  local wbase = ((ry + S * m) * KW + rx + S * mm) * BC
                  for e = 0, lanes - 1 do
                    acc[e] = jitkc.fma(E.widen(sW[cv * VEC + e0 + (wbase + e)]), E.widen(win[m][mm][e]), acc[e])
                  end
                end
              end
            end
          end
          local ok = jitkc.and_(jitkc.and_(y:ge(0), y:lt(g.Ho)), jitkc.and_(x:ge(0), x:lt(g.Wo)))
          for e = 0, lanes - 1 do probe = dw.probe(probe, acc[e]) end
          jitkc.if_(ok, function()
            local outs = {}
            for e = 0, lanes - 1 do outs[e + 1] = E.narrow(acc[e]) end
            store(pixel(y, x), outs)
          end)
          -- One phase at a time: without the fence the scheduler hoists every phase's LDS taps.
          sched.fence()
        end
      end
      -- A window position outside dy is a staged zero, NaN times a non-finite tap where PyTorch sums the
      -- existing dy only: a thread with a non-finite output recomputes its pixels from the existing dy.
      dw.fixup(probe, function()
        jitkc.for_(0, S, 1, function(ry)
          jitkc.for_(0, S, 1, function(rx)
            local y = qy * S + ry - g.ph
            local x = qx * S + rx - g.pw
            jitkc.if_(jitkc.and_(jitkc.and_(y:ge(0), y:lt(g.Ho)), jitkc.and_(x:ge(0), x:lt(g.Wo))), function()
              jitkc.for_(0, lanes, 1, function(e)
                local c = c0 + e0 + e
                g.D[pixel(y, x) + (e0 + e):cast("i64")] = E.narrow(exact_gather(n, c, jitkc.const("i32", 0), y, x))
              end)
            end)
          end)
        end)
      end)
    end
    local z = jitkc.const(E.T, 0.0)
    jitkc.if_(jitkc.and_((c0 + VEC):le(g.C), (g.C % VEC):eq(0)), function()
      -- Whole vectors: one VEC-wide load a window position, one VEC-wide store a dx pixel.
      local win = {}
      for m = 0, MY - 1 do
        win[m] = {}
        for mm = 0, MX - 1 do
          local inn, base = window_at(m, mm)
          -- Masked as a whole vector and kept packed (VEC elements in VEC * EB / 4 registers): one
          -- select a lane per element would hold 16 x VEC registers for a 7x7 filter, past wave32's 256.
          local v = jitkc.select(inn, g.A:load(base, VT, E.EB), jitkc.splat(z, VEC))
          win[m][mm] = setmetatable({}, {__index = function(_, e) return v:extract(e) end})
        end
      end
      phases(win, VEC, 0, function(d, outs) g.D:store(d, jitkc.vec(table.unpack(outs)), E.EB) end)
    end, function()
      -- The channel tail: one channel at a time (a device loop), so one channel's window is live.
      jitkc.for_(0, VEC, 1, function(e)
        jitkc.if_((c0 + e):lt(g.C), function()
          local win = {}
          for m = 0, MY - 1 do
            win[m] = {}
            for mm = 0, MX - 1 do
              local inn, base = window_at(m, mm)
              win[m][mm] = {[0] = jitkc.select(inn, g.A[base + e:cast("i64")], z)}
            end
          end
          phases(win, 1, e, function(d, outs) g.D[d + e:cast("i64")] = outs[1] end)
        end)
      end)
    end)
  end)
end

local function phase_nchw(g, E, K)
  local KH, KW, S = K.kh, K.kw, K.stride
  local MY, MX = (KH + S - 1) // S, (KW + S - 1) // S
  local qh = (g.Ho - 1 + g.ph) / S + 1
  local qw = (g.Wo - 1 + g.pw) / S + 1
  local t = jitkc.global_id(0)
  jitkc.if_(t:lt(g.N * g.C * qh * qw), function()
    local qx = t % qw
    local rest = t / qw
    local qy = rest % qh
    rest = rest / qh
    local c = rest % g.C
    local n = rest / g.C
    local w = dw.taps(E, g.w:at(c:cast("i64") * (KH * KW)), 1, KH, KW, g.flip)
    local a0 = g.A:at((n * g.C + c):cast("i64") * (g.Hi * g.Wi):cast("i64"))
    local win = {}
    for m = 0, MY - 1 do
      win[m] = {}
      for mm = 0, MX - 1 do
        local oy, ox = qy - m, qx - mm
        local inn = jitkc.and_(jitkc.and_(oy:ge(0), oy:lt(g.Hi)), jitkc.and_(ox:ge(0), ox:lt(g.Wi)))
        local v = E.widen(a0[jitkc.select(inn, oy * g.Wi + ox, 0)])
        win[m][mm] = jitkc.select(inn, v, zero())
      end
    end
    local d0 = g.D:at((n * g.C + c):cast("i64") * (g.Ho * g.Wo):cast("i64"))
    local probe
    for ry = 0, S - 1 do
      local y = qy * S + ry - g.ph
      for rx = 0, S - 1 do
        local x = qx * S + rx - g.pw
        local acc = zero()
        for m = 0, MY - 1 do
          for mm = 0, MX - 1 do
            if ry + S * m < KH and rx + S * mm < KW then
              acc = jitkc.fma(w[(ry + S * m) * KW + rx + S * mm], win[m][mm], acc)
            end
          end
        end
        local ok = jitkc.and_(jitkc.and_(y:ge(0), y:lt(g.Ho)), jitkc.and_(x:ge(0), x:lt(g.Wo)))
        probe = dw.probe(probe, acc)
        jitkc.if_(ok, function() d0[y * g.Wo + x] = E.narrow(acc) end)
      end
    end
    -- The window's staged zeros (see phase_nhwc): a thread with a non-finite output recomputes its pixels.
    dw.fixup(probe, function()
      jitkc.for_(0, S, 1, function(ry)
        jitkc.for_(0, S, 1, function(rx)
          local y = qy * S + ry - g.ph
          local x = qx * S + rx - g.pw
          jitkc.if_(jitkc.and_(jitkc.and_(y:ge(0), y:lt(g.Ho)), jitkc.and_(x:ge(0), x:lt(g.Wo))), function()
            d0[y * g.Wo + x] = E.narrow(exact_gather(n, c, jitkc.const("i32", 0), y, x))
          end)
        end)
      end)
    end)
  end)
end

-- The numbers of a tile code ("b16x16x32r4x4" -> {16, 16, 32}, {4, 4}): digit runs split at 'x', the
-- block part before 'r' and the thread part after it. Plain string ops (no patterns in kernel code).
local function tile_numbers(code)
  local parts, cur, num = {{}, {}}, 1, ""
  local function flush()
    if num ~= "" then
      local t = parts[cur]
      t[#t + 1] = tonumber(num)
      num = ""
    end
  end
  for i = 2, #code do
    local ch = code:sub(i, i)
    if ch == "x" then flush()
    elseif ch == "r" then flush(); cur = 2
    else num = num .. ch end
  end
  flush()
  return parts[1], parts[2]
end

-- The knob vector as the cores read it: the descriptor's tile code (knob tile) expanded to its fields
-- (wstrip, th, tw, bd, bh, bw, bk, rd, rh, rw) and the baked filter extent k as kd, kh, kw.
local function expand(knob)
  local K = {dtype = knob.dtype, layout = knob.layout, ndims = knob.ndims, variant = knob.variant,
             stride = knob.stride, vec = knob.vec, kd = knob.k, kh = knob.k, kw = knob.k,
             wstrip = 0, th = 0, tw = 0, bd = 0, bh = 0, bw = 0, bk = 0, rd = 0, rh = 0, rw = 0}
  local code = knob.tile
  local kind = code:sub(1, 1)
  local a, b = tile_numbers(code)
  if code == "none" then
    -- no tile
  elseif kind == "w" then K.wstrip = a[1]
  elseif kind == "t" then K.th, K.tw = a[1], a[2]
  elseif kind == "c" then K.bk = a[1]
  elseif kind == "b" and #a == 3 then K.bh, K.bw, K.bk, K.rh, K.rw = a[1], a[2], a[3], b[1], b[2]
  elseif kind == "b" and #a == 4 then
    K.bd, K.bh, K.bw, K.bk, K.rd, K.rh, K.rw = a[1], a[2], a[3], a[4], b[1], b[2], b[3]
  else error("dw.valu: unknown tile code " .. code) end
  return K
end
M.expand = expand

-- Builds the kernel: P the params by name, knob the descriptor's knobs, dir "fwd" or "bwd".
function M.build(P, knob, dir)
  local K = expand(knob)
  local E = dw.elem(K.dtype)
  local v = K.variant
  local form = (v == "gather" or v == "phase") and "gather" or "forward"
  local g = dw.geometry(P, dir, form)
  g.w = P.w
  CTX = {g = g, E = E, nhwc = K.layout == "NHWC"}
  if v == "floor" then floor(dir, g, E, K)
  elseif v == "microtile" then microtile(dir, g, E, K)
  elseif v == "fused" or (v == "lds" and K.layout == "NHWC") then tile_nhwc(dir, g, E, K)
  elseif v == "lds" then tile_nchw(dir, g, E, K)
  elseif v == "rowtile" then rowtile(dir, g, E, K)
  elseif v == "gather" then gather(g, E, K)
  elseif v == "phase" and K.layout == "NHWC" then phase_nhwc(g, E, K)
  elseif v == "phase" then phase_nchw(g, E, K)
  else error("dw.valu: unknown variant " .. tostring(v)) end
end

return M
