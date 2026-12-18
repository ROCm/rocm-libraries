-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.smallk: conv_wrw's small-K loop (loop 9), a port of the hip kernel provider's k3WrwSmallK (ConvWrwSmallK.h, its
-- gfx1250 bring-up). Packed channels-last x and dy, at most 4 output channels a group (K / G <= 4).
--
--   jitkc.import("k3.smallk").run(E)   -- E: the descriptor's params by name, plus E.knob
--
-- Work: a block of bc threads owns bc input channels (c0..) of group g at one filter tap, and walks the reduction
-- steps [bz sps, min((bz + 1) sps, steps)) of split bz, a step bq consecutive positions of the flattened
-- (n, oz, op, oq) order (loop 8's flat 1 steps and split boundaries). A thread owns one input channel and every
-- output channel of the group, in f32: no LDS, no matrix padding, no barriers, no atomics.
--   - Four adjacent positions of one output row whose x lies inside the image: four independent f32 chains a channel
--     (acc[k][r] += dy[q + r][k] x[q + r][c]), all x and dy operands loaded before the FMAs.
--   - Any other position: one at a time into chain 0; padding gives x 0 and still multiplies dy (0 x NaN / Inf
--     propagates, as the matrix loops' zero-padded products do).
--   The position's coordinates and x / dy element offsets are carried across rows, planes and images (decoded once
--   a split), as in the original.
-- dy addresses are wave-uniform (positions times K); the K tail (K / G < 4) loads the group's last channel instead
-- and drops those chains at the store.
-- Output (k3.out): each chain pair summed in a fixed order ((a0 + a1) + a2) + a3, then the f32 partial (or dw at one
-- split), tap' = tap (flip: T R S - 1 - tap).

local M = {}

function M.run(E)
  local kn = E.knob
  local I32, I64, F32 = "i32", "i64", "f32"
  local DT = kn.dtype
  local TILE = kn.tile
  local BK, BC, BQ = TILE // 1000000000, TILE // 1000000 % 1000, TILE % 10000
  jitkc.require(BK == 4 and (BC == 64 or BC == 128 or BC == 256) and BQ > 0 and jitkc.block_size(0) == BC,
                "conv_wrw smallk: 4 output channels, whole wave32 blocks of input channels")
  local function wide(v) return v:cast(I64) end
  local function f32(v) return DT == "f32" and v or v:cast(F32) end

  local C, K, G = E.C, E.K, E.G
  local cg, kg = C / G, K / G
  local taps = E.T * E.R * E.S
  local tid = jitkc.thread_id(0)
  local c = jitkc.block_id(0) * BC + tid
  local by, bz = jitkc.block_id(1), jitkc.block_id(2)
  local g = by / taps
  local tap = by - g * taps
  local fs = tap % E.S
  local fr = (tap / E.S) % E.R
  local ft = tap / (E.S * E.R)

  local positions = wide(E.N) * wide(E.Z) * wide(E.P) * wide(E.Q)
  local steps = (positions + (BQ - 1)) / BQ
  local begin = wide(bz) * wide(E.sps)
  local fin = jitkc.min(begin + wide(E.sps), steps)
  local qBegin = begin * BQ
  local qEnd = jitkc.min(fin * BQ, positions)

  local zero = jitkc.const(F32, 0.0)
  local acc0 = {}
  for i = 1, 16 do acc0[i] = zero end   -- acc[k][r] at 4 k + r + 1

  -- Threads that own no input channel leave (no barriers or lane exchanges follow).
  jitkc.if_(c:lt(cg), function()
    -- The first position of the split, decoded once.
    local p = jitkc.min(qBegin, positions - 1)
    local ow = (p % wide(E.Q)):trunc(I32)
    p = p / wide(E.Q)
    local oh = (p % wide(E.P)):trunc(I32)
    p = p / wide(E.P)
    local od = (p % wide(E.Z)):trunc(I32)
    local n = p / wide(E.Z)
    local xd = ft * E.dil_d - E.pad_d
    local xh = fr * E.dil_h - E.pad_h
    local xw = fs * E.dil_w - E.pad_w
    local id = od * E.stride_d + xd
    local ih = oh * E.stride_h + xh
    local iw = ow * E.stride_w + xw
    -- x through its strides (channels contiguous, applicability), dy packed channels-last: positions K apart.
    local xsN, xsD, xsH, xsW = E.x_sn, E.x_sd, E.x_sh, E.x_sw
    local xo = n * xsN + wide(g * cg + c) + wide(id) * xsD + wide(ih) * xsH + wide(iw) * xsW
    local yo = qBegin * wide(K) + wide(g * kg)
    local xStepW = wide(E.stride_w) * xsW
    local xStepH = wide(E.stride_h) * xsH
    local xStepD = wide(E.stride_d) * xsD
    local xCarryH = xStepH - wide(E.Q) * xStepW
    local xCarryD = xStepD - wide(E.P) * xStepH
    local xCarryN = xsN - wide(E.Z) * xStepD
    local kLast = kg - 1
    local function dyAt(off, k)       -- channel k of the position at element offset off; the K tail reads kLast
      return f32(E.y[off + wide(jitkc.min(jitkc.const(I32, k), kLast))])
    end

    local init = {qBegin, ow, oh, od, id, ih, iw, xo, yo}
    for i = 1, 16 do init[#init + 1] = acc0[i] end
    local res = {jitkc.while_(init, function(q) return q:lt(qEnd) end,
      function(q, ow, oh, od, id, ih, iw, xo, yo, ...)
        local acc = {...}
        local rowIn = jitkc.and_(jitkc.and_(id:ge(0), id:lt(E.D)), jitkc.and_(ih:ge(0), ih:lt(E.H)))
        -- Four positions: no row crossing, no padded x (subtraction forms, as the original's).
        local four = jitkc.and_(jitkc.and_((qEnd - q):ge(4), (E.Q - ow):ge(4)),
                                jitkc.and_(rowIn, jitkc.and_(iw:ge(0), (E.W - iw):gt(E.stride_w * 3))))
        local out = {jitkc.if_(four, function()
          local xv, yv = {}, {}
          for r = 0, 3 do xv[r] = f32(E.x[xo + xStepW * r]) end
          for k = 0, 3 do
            yv[k] = {}
            for r = 0, 3 do yv[k][r] = dyAt(yo + wide(K) * r, k) end
          end
          local nacc = {}
          for k = 0, 3 do
            for r = 0, 3 do nacc[4 * k + r + 1] = jitkc.fma(yv[k][r], xv[r], acc[4 * k + r + 1]) end
          end
          nacc[17] = jitkc.const(I32, 4)
          return table.unpack(nacc)
        end, function()
          local inX = jitkc.and_(rowIn, jitkc.and_(iw:ge(0), iw:lt(E.W)))
          local xv = jitkc.select(inX, f32(E.x[jitkc.select(inX, xo, jitkc.const(I64, 0))]), zero)
          local nacc = {}
          for i = 1, 16 do nacc[i] = acc[i] end
          for k = 0, 3 do nacc[4 * k + 1] = jitkc.fma(dyAt(yo, k), xv, acc[4 * k + 1]) end
          nacc[17] = jitkc.const(I32, 1)
          return table.unpack(nacc)
        end)}
        local used = out[17]
        -- Advance; carry across rows, planes and images (the four-position path never crosses a row).
        local q2 = q + wide(used)
        local xo2 = xo + wide(used) * xStepW
        local yo2 = yo + wide(used) * wide(K)
        local iw2 = iw + used * E.stride_w
        local ow2 = ow + used
        local wrapW = ow2:eq(E.Q)
        local oh2 = jitkc.select(wrapW, oh + 1, oh)
        local wrapH = jitkc.and_(wrapW, oh2:eq(E.P))
        local od2 = jitkc.select(wrapH, od + 1, od)
        local wrapD = jitkc.and_(wrapH, od2:eq(E.Z))
        local i64z = jitkc.const(I64, 0)
        xo2 = xo2 + jitkc.select(wrapW, xCarryH, i64z) + jitkc.select(wrapH, xCarryD, i64z)
              + jitkc.select(wrapD, xCarryN, i64z)
        ow2 = jitkc.select(wrapW, jitkc.const(I32, 0), ow2)
        iw2 = jitkc.select(wrapW, xw, iw2)
        local ih2 = jitkc.select(wrapH, xh, jitkc.select(wrapW, ih + E.stride_h, ih))
        oh2 = jitkc.select(wrapH, jitkc.const(I32, 0), oh2)
        local id2 = jitkc.select(wrapD, xd, jitkc.select(wrapH, id + E.stride_d, id))
        od2 = jitkc.select(wrapD, jitkc.const(I32, 0), od2)
        local nxt = {q2, ow2, oh2, od2, id2, ih2, iw2, xo2, yo2}
        for i = 1, 16 do nxt[#nxt + 1] = out[i] end
        return table.unpack(nxt)
      end)}

    local W = jitkc.import("k3.out").writer(E, g, bz)
    W.split(function(put)
      local tb = W.tap(tap)
      for k = 0, 3 do
        local a = function(r) return res[9 + 4 * k + r + 1] end
        local sum = ((a(0) + a(1)) + a(2)) + a(3)   -- the original's fixed fold order
        jitkc.if_(jitkc.const(I32, k):lt(kg), function() put(tb, jitkc.const(I32, k), c, sum) end)
      end
    end)
  end)
end

return M
