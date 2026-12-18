-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.accurate: conv_wrw's fp32 accuracy floor (loop 10), a port of the hip kernel provider's ConvWrwAccurate
-- (ConvWrwAccurate.cpp, its gfx1250 bring-up). f32 x and dy, packed NCHW (layout 0) or NHWC (layout 1); runtime
-- filter, strides, dilations and padding.
--
--   jitkc.import("k3.accurate").run(E)   -- E: the descriptor's params by name, plus E.knob
--
-- Work: a block of bk x bc threads owns bk output by bc input channels (k0.., c0..) of group g at one filter tap, and
-- walks the reduction steps [bz sps, min((bz + 1) sps, steps)) of split bz, a step bq consecutive positions of the
-- flattened (n, oz, op, oq) order (loop 8's flat 1 steps and split boundaries). A thread owns one (k, c) pair and one
-- f64 accumulator. Per step:
--   - the step's positions are decoded once into LDS (dy element offset or -1 past the end, the x image base, and
--     the position's input coordinates at the block's tap);
--   - dy[k][q] and x[c][q] are staged as f32 (no rounding) into LDS rows of bq + 1 floats (the padded pitch keeps
--     adjacent channel owners off one bank), element by element through 64-bit offsets: lanes take consecutive
--     positions (channels-first) or consecutive channels (channels-last), so each load is coalesced on the tensor's
--     contiguous axis. Padding, channel tails and positions past the end stage 0;
--   - each thread widens its row pair to f64 and accumulates acc = fma(dy, x, acc) in f64, position by position in
--     order. Every f32 x f32 product is exact in f64. Positions past the end of the last step are 0 x 0 (dy and x
--     both staged 0), so they add +0 and change nothing; a padding position multiplies its dy by x = 0 (0 x NaN / Inf
--     propagates, as the reference's zero-padded products).
-- Output: the f64 partial [bz][g][tap'][k][c] (k3.out's f64 slab), or at one split dw itself, the f64 sum rounded
-- once to f32. tap' = tap (flip: T R S - 1 - tap). The engine's conv_wrw_reduce_accurate adds the f64 partials in
-- split order and rounds once, so dw is rounded exactly once whatever the split count.

local M = {}

function M.run(E)
  local kn = E.knob
  local I32, I64, F32, F64 = "i32", "i64", "f32", "f64"
  local CL = kn.layout == 1
  local TILE = kn.tile
  local BK, BC, BQ = TILE // 1000000000, TILE // 1000000 % 1000, TILE % 10000
  local THREADS = BK * BC
  jitkc.require(kn.dtype == "f32" and (BK == 8 or BK == 16) and (BC == 8 or BC == 16) and (BQ == 32 or BQ == 64)
                and jitkc.block_size(0) == THREADS,
                "conv_wrw accurate: f32, bk x bc threads of 8 or 16 channels, bq 32 or 64")
  -- Every load pass covers whole channel rows (channels-first) or whole position columns (channels-last).
  jitkc.require(THREADS % BQ == 0 or BQ % THREADS == 0, "conv_wrw accurate: whole load passes")
  local LD = BQ + 1
  local ys = jitkc.lds(F32, BK * LD, {name = "k3ay"})
  local xs = jitkc.lds(F32, BC * LD, {name = "k3ax"})
  local pX = jitkc.lds(I64, BQ, {name = "k3axb"})   -- x image base: n x_sn + g C/G x_sc
  local pY = jitkc.lds(I64, BQ, {name = "k3ayo"})   -- dy element offset at channel g K/G + k0, or -1 past the end
  local pD = jitkc.lds(I32, BQ, {name = "k3ad"})    -- oz sd - pd + t dd
  local pH = jitkc.lds(I32, BQ, {name = "k3ah"})    -- op sh - ph + r dh
  local pW = jitkc.lds(I32, BQ, {name = "k3aw"})    -- oq sw - pw + s dw
  local function wide(v) return v:cast(I64) end

  local C, K, G = E.C, E.K, E.G
  local cg, kg = C / G, K / G
  local taps = E.T * E.R * E.S
  local tid = jitkc.thread_id(0)
  local kt = (kg + (BK - 1)) / BK
  local bx, by, bz = jitkc.block_id(0), jitkc.block_id(1), jitkc.block_id(2)
  local ctile = bx / kt
  local k0 = (bx - ctile * kt) * BK
  local c0 = ctile * BC
  local g = by / taps
  local tap = by - g * taps
  local fs = tap % E.S
  local fr = (tap / E.S) % E.R
  local ft = tap / (E.S * E.R)
  local xd = ft * E.dil_d - E.pad_d
  local xh = fr * E.dil_h - E.pad_h
  local xw = fs * E.dil_w - E.pad_w
  local positions = wide(E.N) * wide(E.Z) * wide(E.P) * wide(E.Q)
  local steps = (positions + (BQ - 1)) / BQ
  local begin = wide(bz) * wide(E.sps)
  local fin = jitkc.min(begin + wide(E.sps), steps)
  local zero = jitkc.const(F32, 0.0)

  local function dyAt(q, ch)
    local yp = pY[q]
    local ok = jitkc.and_(yp:ge(0), (k0 + ch):lt(kg))
    local off = yp + wide(ch) * E.y_sk
    return jitkc.select(ok, E.y[jitkc.select(ok, off, jitkc.const(I64, 0))], zero)
  end
  local function xAt(q, ch)
    local id, ih, iw = pD[q], pH[q], pW[q]
    local inside = jitkc.and_(jitkc.and_(jitkc.and_(id:ge(0), id:lt(E.D)), jitkc.and_(ih:ge(0), ih:lt(E.H))),
                              jitkc.and_(iw:ge(0), iw:lt(E.W)))
    local ok = jitkc.and_(jitkc.and_(pY[q]:ge(0), (c0 + ch):lt(cg)), inside)
    local off = pX[q] + wide(c0 + ch) * E.x_sc + wide(id) * E.x_sd + wide(ih) * E.x_sh + wide(iw) * E.x_sw
    return jitkc.select(ok, E.x[jitkc.select(ok, off, jitkc.const(I64, 0))], zero)
  end
  -- One operand's rows (channels x bq positions) into its LDS rows: channels-first lanes walk positions,
  -- channels-last lanes walk channels.
  local function stage(dst, channels, at)
    for i0 = 0, channels * BQ - 1, THREADS do
      local i = tid + i0
      local ch, q
      if CL then
        ch, q = i % channels, i / channels
      else
        ch, q = i / BQ, i % BQ
      end
      jitkc.if_(i:lt(channels * BQ), function() dst[ch * LD + q] = at(q, ch) end)
    end
  end

  local k = tid / BC
  local c = tid % BC
  local acc = jitkc.for_(begin, fin, 1, {jitkc.const(F64, 0.0)}, function(step, acc)
    local q0 = step * BQ
    -- The position cache.
    jitkc.if_(tid:lt(BQ), function()
      local pos = q0 + wide(tid)
      local live = pos:lt(positions)
      local p = jitkc.select(live, pos, jitkc.const(I64, 0))
      local ow = (p % wide(E.Q)):trunc(I32)
      p = p / wide(E.Q)
      local oh = (p % wide(E.P)):trunc(I32)
      p = p / wide(E.P)
      local od = (p % wide(E.Z)):trunc(I32)
      local n = p / wide(E.Z)
      pX[tid] = n * E.x_sn + wide(g * cg) * E.x_sc
      pY[tid] = jitkc.select(live, n * E.y_sn + wide(g * kg + k0) * E.y_sk + wide(od) * E.y_sz
                                   + wide(oh) * E.y_sp + wide(ow) * E.y_sq, jitkc.const(I64, -1))
      pD[tid] = od * E.stride_d + xd
      pH[tid] = oh * E.stride_h + xh
      pW[tid] = ow * E.stride_w + xw
    end)
    jitkc.barrier("lds")
    stage(ys, BK, dyAt)
    stage(xs, BC, xAt)
    jitkc.barrier("lds")
    for r = 0, BQ - 1 do
      acc = jitkc.fma(ys[k * LD + r]:cast(F64), xs[c * LD + r]:cast(F64), acc)
    end
    -- The next step's position cache and rows overwrite what this step read.
    jitkc.barrier("lds")
    return acc
  end)

  local OUT = jitkc.import("k3.out").writer(E, g, bz, {f64 = true})
  jitkc.if_(jitkc.and_((k0 + k):lt(kg), (c0 + c):lt(cg)), function()
    OUT.put(OUT.tap(tap), k0 + k, c0 + c, acc)
  end)
end

return M
