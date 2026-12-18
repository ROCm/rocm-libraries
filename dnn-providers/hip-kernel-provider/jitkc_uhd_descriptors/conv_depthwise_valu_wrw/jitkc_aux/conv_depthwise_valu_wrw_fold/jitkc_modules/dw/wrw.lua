-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- dw.wrw: the VALU depthwise backward-weights kernels: the partial kernel (conv_depthwise_valu_wrw) and the
-- fold (conv_depthwise_valu_wrw_fold, an auxiliary of the same engine). Port of the VALU configs of the hip
-- kernel provider's CONV_DEPTHWISE_VALU_WRW (the schedule of hipconv's Hankel depthwise wgrad on plain vector
-- ALU).
--
--   local wrw = jitkc.import("dw.wrw")
--   wrw.build(P, knob)   -- the partial kernel
--   wrw.fold(P, knob)    -- the fold
--
-- The reduction over the rows (images x output depth x output rows) is cut into `partitions` runs of
-- `rows_per_partition` rows. The partial kernel sums one partition per output channel and tap in f32 into
-- `partial` [partition][K][taps]; the fold adds the partitions in partition order and rounds once into dw.
-- With one partition (`direct` 1) the partial kernel writes dw itself with the fold's rounding (the sum from
-- +0, rounded once) and no fold runs. No atomics: every run gives the same bits. Output channel k reads input
-- channel k / mult (the depth multiplier). True convolution writes dw reflected.
-- Wave-uniform loop positions (a strip's first column, a channels-last row) pass through jitkc.opaque into
-- VGPRs: left uniform, every per-column and per-row value derived from them was hoisted into SGPRs and spilled
-- (to memory on wave32).
-- Partial variants (knob variant):
--   floor  any filter, stride, dilation, padding, 1-D to 3-D. Channels-last: 64 channels a block, 4 lanes
--          splitting the taps; channels-first: one channel a block, the threads over the positions, a fixed
--          LDS tree a tap.
--   tile   a compile-time filter: every tap's sum in registers, dy read once a position; at unit width stride
--          and dilation, x read in strips of 8 columns (one read a filter row, not a tap). Channels-last: 4
--          lanes split the rows and add up in LDS in lane order; channels-first: the block's threads, then
--          the LDS tree.
--   vtile  channels-last, unit width stride and dilation, 2-D, multiplier 1: a thread owns cv consecutive
--          channels (one vector load a column) and every tap's sum of each, in strips of `strip` columns; the
--          block's other lanes split the rows, added in lane order through LDS.
-- Targets: all (VALU, LDS; wave32 and wave64).

local dw = jitkc.import("dw.common")

local M = {}
M.VERSION = 1

local BLOCK = 256
local CHANNELS = 64 -- channels-last floor / tile: channels a block (consecutive lanes)
local LANES = BLOCK // CHANNELS
local STRIP = 8 -- the tile's strip of output columns

local function zero() return jitkc.const("f32", 0.0) end
-- An i32 that is never negative (an extent, a clamped or in-range index) widened to i64: zero-extended, so a
-- wave-uniform one keeps its high word a constant 0 rather than a sign word in an SGPR.
local function i64(v) return type(v) == "number" and v or v:ucast("i64") end
local function clamp(v, extent)
  return jitkc.select(v:lt(0), jitkc.const("i32", 0), jitkc.select(v:ge(extent), extent - 1, v))
end

-- The problem: x (N, C, D, H, W), dy (N, K, Z, P, Q), dw (K, 1, T, R, S), K = mult C.
local function problem(P, knob)
  local p = {x = P.x, dy = P.y, dw = P.w, partial = P.partial, N = P.N, C = P.C, D = P.D, H = P.H, W = P.W,
             Z = P.Z, P = P.P, Q = P.Q, T = P.T, R = P.R, S = P.S, pd = P.pad_d, ph = P.pad_h, pw = P.pad_w,
             sd = P.stride_d, sh = P.stride_h, sw = P.stride_w, dd = P.dil_d, dh = P.dil_h, dl = P.dil_w,
             flip = P.flip:ne(0), partitions = P.partitions, rpp = P.rows_per_partition,
             direct = P.direct:ne(0), mult = knob.mult, nhwc = knob.layout == "NHWC"}
  p.K = p.C * p.mult
  p.taps = p.T * p.R * p.S
  p.rows = p.N * p.Z * p.P
  return p
end

-- Element offset (i64) of (n, c, z, y, x) in a packed tensor of `channels` channels and extents (d, h, w).
local function offset(p, n, c, z, y, x, channels, d, h, w)
  if p.nhwc then
    return (((i64(n) * i64(d) + i64(z)) * i64(h) + i64(y)) * i64(w) + i64(x)) * i64(channels) + i64(c)
  end
  return (((i64(n) * i64(channels) + i64(c)) * i64(d) + i64(z)) * i64(h) + i64(y)) * i64(w) + i64(x)
end

-- A tap's sum of output channel c: into the partition's slot, or (direct) into dw with the fold's rounding.
-- ep (optional, epilogue_operands): the same operands formed before a kernel's loops as VGPR copies.
local function put(p, E, partition, c, tap, taps, total, ep)
  if ep then
    jitkc.if_(ep.direct, function()
      ep.dw[i64(jitkc.select(ep.flip, taps - 1 - tap, tap))] = E.narrow(zero() + total)
    end, function()
      ep.part[i64(tap)] = total
    end)
    return
  end
  jitkc.if_(p.direct, function()
    local target = jitkc.select(p.flip, taps - 1 - tap, tap)
    p.dw[i64(c) * i64(taps) + i64(target)] = E.narrow(zero() + total)
  end, function()
    p.partial[(i64(partition) * i64(p.K) + i64(c)) * i64(taps) + i64(tap)] = total
  end)
end

-- put()'s operands for channel c, formed now and held in VGPRs (opaque copies): read only after a kernel's loops,
-- they otherwise stayed in SGPRs through them (the kernel-argument pointer, the partition), which the loops'
-- SGPR use pushed into VGPR-lane spills (channels-last 3x3x3 tile, f16: 6-8 lanes on gfx950).
local function epilogue_operands(p, E, partition, c, taps)
  local function vcopy64(pv, T) return jitkc.opaque(pv:bitcast("i64")):bitcast(T) end
  local function vbool(b) return jitkc.opaque(jitkc.select(b, jitkc.const("i32", 1), jitkc.const("i32", 0))):ne(0) end
  return {dw = vcopy64(p.dw:at(i64(c) * i64(taps)), "ptr<" .. E.T .. ",global>"),
          part = vcopy64(p.partial:at((i64(partition) * i64(p.K) + i64(c)) * i64(taps)), "ptr<f32,global>"),
          direct = vbool(p.direct), flip = vbool(p.flip)}
end

local function partition_rows(p, partition)
  local first = partition * p.rpp
  local last = jitkc.min(p.rows, first + p.rpp)
  return first, last
end

-- (n, oz, oy) of a row.
local function row_coords(p, row)
  local oy = row % p.P
  local oz = (row / p.P) % p.Z
  local n = row / (p.P * p.Z)
  return n, oz, oy
end

-- Sum over the block's 256 threads through LDS in a fixed tree; every thread gets the total.
local function block_sum(scratch, tid, value)
  scratch[tid] = value
  jitkc.barrier("lds")
  local half = BLOCK // 2
  while half > 0 do
    jitkc.if_(tid:lt(half), function() scratch[tid] = scratch[tid] + scratch[tid + half] end)
    jitkc.barrier("lds")
    half = half // 2
  end
  local total = scratch[0]
  jitkc.barrier("lds")
  return total
end

-- ---- floor ----

local function floor(p, E)
  local tid = jitkc.thread_id(0)
  local blk = jitkc.block_id(0)
  if p.nhwc then
    local chunks = (p.K + (CHANNELS - 1)) / CHANNELS
    local partition = jitkc.udiv(blk, chunks)
    local c = (blk - partition * chunks) * CHANNELS + tid % CHANNELS
    local lane = tid / CHANNELS
    local first, last = partition_rows(p, partition)
    jitkc.for_(lane, p.taps, LANES, function(tap)
      local kx = tap % p.S
      local ky = (tap / p.S) % p.R
      local kz = tap / (p.S * p.R)
      jitkc.if_(c:lt(p.K), function()
        -- Padding taps multiply x's padding as zeros (PyTorch: 0 x inf is NaN).
        local sum = jitkc.for_(first, last, 1, {zero()}, function(row, s0)
          local n, oz, oy = row_coords(p, row)
          local iz = oz * p.sd - p.pd + kz * p.dd
          local iy = oy * p.sh - p.ph + ky * p.dh
          local rowIn = jitkc.and_(dw.inside(iz, p.D), dw.inside(iy, p.H))
          return jitkc.for_(0, p.Q, 1, {s0}, function(ox, s)
            local ix = ox * p.sw - p.pw + kx * p.dl
            local ok = jitkc.and_(rowIn, dw.inside(ix, p.W))
            local g = E.widen(p.dy[offset(p, n, c, oz, oy, ox, p.K, p.Z, p.P, p.Q)])
            local xv = E.widen(p.x[offset(p, n, c / p.mult, clamp(iz, p.D), clamp(iy, p.H), clamp(ix, p.W),
                                          p.C, p.D, p.H, p.W)])
            return jitkc.fma(g, jitkc.select(ok, xv, zero()), s)
          end)
        end)
        put(p, E, partition, c, tap, p.taps, sum)
      end)
    end)
  else
    local scratch = jitkc.lds("f32", BLOCK)
    local partition = jitkc.udiv(blk, p.K)
    local c = blk - partition * p.K
    local first, last = partition_rows(p, partition)
    local positions = (last - first) * p.Q
    jitkc.for_(0, p.taps, 1, function(tap)
      local kx = tap % p.S
      local ky = (tap / p.S) % p.R
      local kz = tap / (p.S * p.R)
      local sum = jitkc.for_(tid, positions, BLOCK, {zero()}, function(pos, s)
        local row = first + pos / p.Q
        local ox = pos % p.Q
        local n, oz, oy = row_coords(p, row)
        local iz = oz * p.sd - p.pd + kz * p.dd
        local iy = oy * p.sh - p.ph + ky * p.dh
        local ix = ox * p.sw - p.pw + kx * p.dl
        local ok = jitkc.and_(jitkc.and_(dw.inside(iz, p.D), dw.inside(iy, p.H)), dw.inside(ix, p.W))
        local g = E.widen(p.dy[offset(p, n, c, oz, oy, ox, p.K, p.Z, p.P, p.Q)])
        local xv = E.widen(p.x[offset(p, n, c / p.mult, clamp(iz, p.D), clamp(iy, p.H), clamp(ix, p.W),
                                      p.C, p.D, p.H, p.W)])
        -- Padding multiplies as zeros (PyTorch: 0 x inf is NaN).
        return jitkc.fma(g, jitkc.select(ok, xv, zero()), s)
      end)
      local total = block_sum(scratch, tid, sum)
      jitkc.if_(tid:eq(0), function() put(p, E, partition, c, tap, p.taps, total) end)
    end)
  end
end

-- ---- tile: a compile-time filter, every tap's sum in registers ----

local function tile(p, E, KD, KH, KW)
  local TAPS = KD * KH * KW
  local FROWS = KD * KH
  local SPAN = STRIP + KW - 1
  local cs = p.nhwc and p.C or 1
  local csy = p.nhwc and p.K or 1

  -- dy at (n, c, oz, oy, ox) times the x under every tap, into the sums; x's padding multiplies as a zero
  -- (PyTorch: 0 x inf is NaN).
  local function taps_at(sums, c, n, oz, oy, ox)
    ox = jitkc.opaque(ox)
    local g = E.widen(p.dy[offset(p, n, c, oz, oy, ox, p.K, p.Z, p.P, p.Q)])
    local out = {table.unpack(sums)}
    -- The dilations in VGPRs (an opaque copy each position): the per-tap multiples would otherwise be
    -- hoisted out of the position loop as wave-uniform values, past CDNA's SGPRs for 49 taps.
    local dd, dh, dl = jitkc.opaque(p.dd), jitkc.opaque(p.dh), jitkc.opaque(p.dl)
    local ix0 = ox * p.sw - p.pw
    for kz = 0, KD - 1 do
      local iz = oz * p.sd - p.pd + kz * dd
      for ky = 0, KH - 1 do
        local iy = oy * p.sh - p.ph + ky * dh
        local rowIn = jitkc.and_(dw.inside(iz, p.D), dw.inside(iy, p.H))
        -- One base a filter row; the taps add the column.
        local xRow = offset(p, n, c / p.mult, clamp(iz, p.D), clamp(iy, p.H), 0, p.C, p.D, p.H, p.W)
        local ix = ix0
        for kx = 0, KW - 1 do
          if kx > 0 then ix = ix + dl end
          local ok = jitkc.and_(rowIn, dw.inside(ix, p.W))
          local xv = E.widen(p.x[xRow + i64(clamp(ix, p.W)) * i64(cs)])
          local t = (kz * KH + ky) * KW + kx + 1
          out[t] = jitkc.fma(g, jitkc.select(ok, xv, zero()), out[t])
        end
      end
    end
    return out
  end

  -- Output row `row` of channel c at unit width stride and dilation, strips of STRIP columns from oxBegin,
  -- oxStep apart: the strip's dy and, per filter row, the SPAN x values under it in registers.
  local function strips(sums, c, row, oxBegin, oxStep, xb)
    local n, oz, oy = row_coords(p, jitkc.opaque(row))
    local dyRow = offset(p, n, c, oz, oy, 0, p.K, p.Z, p.P, p.Q)
    local xRows, rowIn = {}, {}
    for kz = 0, KD - 1 do
      for ky = 0, KH - 1 do
        local iz = oz * p.sd - p.pd + kz * p.dd
        local iy = oy * p.sh - p.ph + ky * p.dh
        local r = kz * KH + ky
        rowIn[r] = jitkc.and_(dw.inside(iz, p.D), dw.inside(iy, p.H))
        xRows[r] = offset(p, n, c / p.mult, clamp(iz, p.D), clamp(iy, p.H), 0, p.C, p.D, p.H, p.W)
      end
    end
    return {jitkc.for_(oxBegin, p.Q, oxStep, sums, function(ox0, ...)
      ox0 = jitkc.opaque(ox0)
      local s = {...}
      local g = {}
      for t = 0, STRIP - 1 do
        local ox = ox0 + t
        local v = E.widen(p.dy[dyRow + i64(jitkc.min(ox, p.Q - 1)) * i64(csy)])
        g[t] = jitkc.select(ox:lt(p.Q), v, zero())
      end
      local ix0 = ox0 - p.pw
      local col, colIn = {}, {}
      for j = 0, SPAN - 1 do
        col[j] = i64(clamp(ix0 + j, p.W)) * i64(cs)
        colIn[j] = dw.inside(ix0 + j, p.W)
      end
      if xb then
        -- x below 2^31 bytes (xb: a whole-tensor buffer resource): no branch a filter row. Each x value loads at
        -- a 32-bit offset, out of range (hardware zero) outside x, so a padding row multiplies zeros as PyTorch
        -- does; the next row's SPAN loads issue before this row's FMAs (a scheduling fence after them). Under a
        -- branch a row, one row's loads were in flight at a time and the strip waited on every row (gfx950 PC
        -- sampling, 3x3x3 channels-last: 19.7% of the samples on those waits against the original's 14.0%).
        local sched = jitkc.import("std.sched")
        local function issue(r)
          local base = jitkc.select(rowIn[r], xRows[r]:trunc("i32"), jitkc.const("i32", 0))
          local v = {}
          for j = 0, SPAN - 1 do
            local ok = jitkc.and_(rowIn[r], colIn[j])
            v[j] = xb:load(dw.off(E, base + col[j]:trunc("i32"), ok), E.T)
          end
          return v
        end
        local cur = issue(0)
        for r = 0, FROWS - 1 do
          local nxt = r + 1 < FROWS and issue(r + 1) or nil
          local base = r * KW
          local v = {}
          for j = 0, SPAN - 1 do v[j] = E.widen(cur[j]) end
          for kx = 0, KW - 1 do
            for t = 0, STRIP - 1 do s[base + kx + 1] = jitkc.fma(g[t], v[t + kx], s[base + kx + 1]) end
          end
          sched.fence()
          cur = nxt
        end
        return table.unpack(s)
      end
      -- A filter row outside x adds nothing: skipped under a branch (uniform per wave where the row is), so
      -- the column masks are shared by the rows rather than combined with each. A dead column past the row
      -- (the tail strip) has g = 0. Neither is PyTorch's product (x's padding as a zero; nothing for a dead
      -- column) with a non-finite operand: see tile's PyTorch semantics below.
      for r = 0, FROWS - 1 do
        local base = r * KW
        local acc = {}
        for kx = 0, KW - 1 do acc[kx + 1] = s[base + kx + 1] end
        local upd = {jitkc.if_(rowIn[r], function()
          local v = {}
          for j = 0, SPAN - 1 do
            v[j] = jitkc.select(colIn[j], E.widen(p.x[xRows[r] + col[j]]), zero())
          end
          local a = {table.unpack(acc)}
          for kx = 0, KW - 1 do
            for t = 0, STRIP - 1 do a[kx + 1] = jitkc.fma(g[t], v[t + kx], a[kx + 1]) end
          end
          return table.unpack(a)
        end, function() return table.unpack(acc) end)}
        for kx = 0, KW - 1 do s[base + kx + 1] = upd[kx + 1] end
      end
      return table.unpack(s)
    end)}
  end

  -- PyTorch semantics, the cheap way. The strips multiply x's padding rows as zeros through the buffer form (as
  -- PyTorch: NaN for a non-finite dy) and skip them in the other (x past 2^31 bytes, channels-first), and multiply
  -- a dead column's g = 0 (NaN for a non-finite x there); every other product is one PyTorch forms. Where every dy position has a tap inside x (covered: per axis no padding,
  -- or padding within the filter's reach and a dilation within the extent) a non-finite dy reaches the
  -- position's other taps, so a channel whose sums are all finite matches PyTorch. Each thread folds its
  -- sums into tap 0's (dw.probe: + 0, or NaN), and a channel whose totals come out non-finite has its taps
  -- redone exactly (tap_exact) after the stores, behind one wave-uniform branch. Not covered: positions
  -- with exact taps (taps_at) throughout.
  local function reach(pad, dil, K, extent)
    return jitkc.or_(pad:eq(0), jitkc.and_(pad:le(dil * (K - 1)), dil:le(extent)))
  end
  local covered = jitkc.and_(jitkc.and_(reach(p.pd, p.dd, KD, p.D), reach(p.ph, p.dh, KH, p.H)),
                             reach(p.pw, p.dl, KW, p.W))
  local function probe_into_first(sums)
    local probe
    for t = 1, TAPS do probe = dw.probe(probe, sums[t]) end
    sums[1] = sums[1] + probe
    return sums
  end
  -- Tap t's (a device i32) exact sum of channel c over the positions from..to - 1 (step apart) of the rows
  -- first..last - 1, row-major.
  local function tap_exact(c, first, last, t, from, step)
    local xp, dyp = p.x, p.dy
    local kx = t % KW
    local ky = (t / KW) % KH
    local kz = t / (KW * KH)
    local count = (last - first) * p.Q
    return jitkc.for_(from, count, step, {zero()}, function(pos, s)
      local n, oz, oy = row_coords(p, first + pos / p.Q)
      local ox = pos % p.Q
      local iz = oz * p.sd - p.pd + kz * p.dd
      local iy = oy * p.sh - p.ph + ky * p.dh
      local ix = ox * p.sw - p.pw + kx * p.dl
      local ok = jitkc.and_(jitkc.and_(dw.inside(iz, p.D), dw.inside(iy, p.H)), dw.inside(ix, p.W))
      local g = E.widen(dyp[offset(p, n, c, oz, oy, ox, p.K, p.Z, p.P, p.Q)])
      local xv = E.widen(xp[offset(p, n, c / p.mult, clamp(iz, p.D), clamp(iy, p.H), clamp(ix, p.W),
                                   p.C, p.D, p.H, p.W)])
      return jitkc.fma(g, jitkc.select(ok, xv, zero()), s)
    end)
  end

  local tid = jitkc.thread_id(0)
  local blk = jitkc.block_id(0)
  local zeros = {}
  for t = 1, TAPS do zeros[t] = zero() end
  local fast = jitkc.and_(jitkc.and_(p.sw:eq(1), p.dl:eq(1)), covered)
  if p.nhwc then
    local chunks = (p.K + (CHANNELS - 1)) / CHANNELS
    local partition = jitkc.udiv(blk, chunks)
    local c = (blk - partition * chunks) * CHANNELS + tid % CHANNELS
    local lane = tid / CHANNELS
    local first, last = partition_rows(p, partition)
    local live = c:lt(p.K)
    local ep = epilogue_operands(p, E, partition, jitkc.select(live, c, jitkc.const("i32", 0)), TAPS)
    local sums = probe_into_first({jitkc.if_(live, function()
      -- The strips read x through a whole-tensor buffer resource (32-bit offsets): an x past 2^31 bytes takes the
      -- per-position path.
      local xBytes = dw.bytes(E, {p.N, p.C, p.D, p.H, p.W})
      local fits = xBytes:lt(jitkc.const("i64", dw.RECORDS))
      return jitkc.if_(jitkc.and_(fast, fits), function()
        local xb = dw.rsrc(p.x, xBytes)
        return table.unpack({jitkc.for_(first + lane, last, LANES, zeros, function(row, ...)
          return table.unpack(strips({...}, c, row, jitkc.const("i32", 0), STRIP, xb))
        end)})
      end, function()
        return table.unpack({jitkc.for_(first + lane, last, LANES, zeros, function(row, ...)
          local n, oz, oy = row_coords(p, jitkc.opaque(row))
          return table.unpack({jitkc.for_(0, p.Q, 1, {...}, function(ox, ...)
            return table.unpack(taps_at({...}, c, n, oz, oy, ox))
          end)})
        end)})
      end)
    end, function() return table.unpack(zeros) end)})
    -- The lanes' sums of a channel, added in lane order through LDS, one tap at a time.
    local lanes = jitkc.lds("f32", BLOCK)
    local lead = jitkc.and_(lane:eq(0), live)
    local probe = zero()
    for t = 0, TAPS - 1 do
      lanes[lane * CHANNELS + tid % CHANNELS] = sums[t + 1]
      jitkc.barrier("lds")
      probe = jitkc.if_(lead, function()
        local total = zero()
        for l = 0, LANES - 1 do total = total + lanes[l * CHANNELS + tid % CHANNELS] end
        put(p, E, partition, c, t, TAPS, total, ep)
        return dw.probe(probe, total)
      end, function() return probe end)
      jitkc.barrier("lds")
    end
    -- A lead lane whose channel came out non-finite redoes its taps alone.
    dw.fixup(probe, function()
      jitkc.for_(0, TAPS, 1, function(t)
        put(p, E, partition, c, t, TAPS, tap_exact(c, first, last, t, jitkc.const("i32", 0), 1), ep)
      end)
    end)
  else
    local scratch = jitkc.lds("f32", BLOCK)
    local partition = jitkc.udiv(blk, p.K)
    local c = blk - partition * p.K
    local first, last = partition_rows(p, partition)
    local xBytes = dw.bytes(E, {p.N, p.C, p.D, p.H, p.W})
    local fits = xBytes:lt(jitkc.const("i64", dw.RECORDS))
    local sums = probe_into_first({jitkc.if_(jitkc.and_(fast, fits), function()
      -- A thread takes strips of STRIP columns, consecutive threads consecutive strips.
      local xb = dw.rsrc(p.x, xBytes)
      local nstrips = (p.Q + (STRIP - 1)) / STRIP
      return table.unpack({jitkc.for_(tid, (last - first) * nstrips, BLOCK, zeros, function(q, ...)
        return table.unpack(strips({...}, c, first + q / nstrips, (q % nstrips) * STRIP, p.Q, xb))
      end)})
    end, function()
      return table.unpack({jitkc.for_(tid, (last - first) * p.Q, BLOCK, zeros, function(pos, ...)
        local n, oz, oy = row_coords(p, first + pos / p.Q)
        return table.unpack(taps_at({...}, c, n, oz, oy, pos % p.Q))
      end)})
    end)})
    local probe
    for t = 0, TAPS - 1 do
      local total = block_sum(scratch, tid, sums[t + 1])
      jitkc.if_(tid:eq(0), function() put(p, E, partition, c, t, TAPS, total) end)
      probe = dw.probe(probe, total)
    end
    -- The block's channel came out non-finite (the totals are block-uniform): the block redoes its taps.
    dw.fixup(probe, function()
      jitkc.for_(0, TAPS, 1, function(t)
        local total = block_sum(scratch, tid, tap_exact(c, first, last, t, tid, BLOCK))
        jitkc.if_(tid:eq(0), function() put(p, E, partition, c, t, TAPS, total) end)
      end)
    end)
  end
end

-- ---- vtile: channels-last vectors of cv channels, every tap's sum of each ----

local function vtile(p, E, KH, KW, CV, STRIPW)
  local TAPS = KH * KW
  local SPAN = STRIPW + KW - 1
  local VT = CV > 1 and ("vec<" .. E.T .. "," .. CV .. ">") or E.T
  local tid = jitkc.thread_id(0)
  local blk = jitkc.block_id(0)
  -- Lanes side by side along the channels: the channel vectors rounded up to a power of two, at most 64.
  local need = (p.C + (CV - 1)) / CV
  local lanesC = jitkc.const("i32", 64)
  for _, l in ipairs({32, 16, 8, 4, 2, 1}) do lanesC = jitkc.select(need:le(l), jitkc.const("i32", l), lanesC) end
  local lanesR = BLOCK / lanesC
  local chunks = (p.C + (lanesC * CV - 1)) / (lanesC * CV)
  local partition = jitkc.udiv(blk, chunks)
  local c = (blk - partition * chunks) * (lanesC * CV) + (tid % lanesC) * CV
  local lane = tid / lanesC
  local live = c:lt(p.C)
  local first, last = partition_rows(p, partition)
  local function load(ptr, idx)
    -- Aligned to the vector, at most 16 bytes (the widest load; f32 x 8 is two of them).
    local v = ptr:load(idx, VT, math.min(CV * E.EB, 16))
    local out = {}
    for e = 0, CV - 1 do out[e] = E.widen(CV > 1 and v:extract(e) or v) end
    return out
  end
  local zeros = {}
  for i = 1, TAPS * CV do zeros[i] = zero() end
  local function at(t, e) return t * CV + e + 1 end

  -- One strip [ox0, ox0 + STRIPW) of output row (n, oy). tail: the strip runs past the row; its dead columns'
  -- products are skipped (an inf / NaN in x never meets a column the convolution does not have).
  local function strip(s, n, oy, dyRow, ox0, tail)
    ox0 = jitkc.opaque(ox0)
    local g = {}
    for t = 0, STRIPW - 1 do
      local ox = tail and jitkc.min(ox0 + t, p.Q - 1) or (ox0 + t)
      g[t] = load(p.dy, dyRow + i64(ox) * i64(p.C))
    end
    for r = 0, KH - 1 do
      local iy = oy * p.sh - p.ph + r * p.dh
      local rowIn = dw.inside(iy, p.H)
      local xRow = ((i64(n) * i64(p.H) + i64(clamp(iy, p.H))) * i64(p.W)) * i64(p.C) + i64(c)
      local v = {}
      for j = 0, SPAN - 1 do
        local ix = ox0 - p.pw + j
        local ok = jitkc.and_(rowIn, dw.inside(ix, p.W))
        local raw = load(p.x, xRow + i64(clamp(ix, p.W)) * i64(p.C))
        v[j] = {}
        for e = 0, CV - 1 do v[j][e] = jitkc.select(ok, raw[e], zero()) end
      end
      for t = 0, STRIPW - 1 do
        local valid = tail and (ox0 + t):lt(p.Q) or nil
        for kx = 0, KW - 1 do
          for e = 0, CV - 1 do
            local f = jitkc.fma(g[t][e], v[t + kx][e], s[at(r * KW + kx, e)])
            s[at(r * KW + kx, e)] = valid and jitkc.select(valid, f, s[at(r * KW + kx, e)]) or f
          end
        end
      end
    end
    return s
  end

  local sums = {jitkc.if_(live, function()
    return table.unpack({jitkc.for_(first + lane, last, lanesR, zeros, function(row, ...)
      local oy = row % p.P
      local n = row / p.P
      local dyRow = ((i64(n) * i64(p.P) + i64(oy)) * i64(p.Q)) * i64(p.C) + i64(c)
      local full = p.Q / STRIPW
      local s = {jitkc.for_(0, full, 1, {...}, function(si, ...)
        return table.unpack(strip({...}, n, oy, dyRow, si * STRIPW, false))
      end)}
      return jitkc.if_((full * STRIPW):lt(p.Q), function()
        return table.unpack(strip({table.unpack(s)}, n, oy, dyRow, full * STRIPW, true))
      end, function() return table.unpack(s) end)
    end)})
  end, function() return table.unpack(zeros) end)}

  -- The row lanes' sums of a channel, added in lane order through LDS, one tap at a time.
  local lanes = jitkc.lds("f32", BLOCK * CV)
  for t = 0, TAPS - 1 do
    for e = 0, CV - 1 do lanes[tid * CV + e] = sums[at(t, e)] end
    jitkc.barrier("lds")
    jitkc.if_(jitkc.and_(lane:eq(0), live), function()
      for e = 0, CV - 1 do
        local total = jitkc.for_(0, lanesR, 1, {zero()}, function(l, acc)
          return acc + lanes[(l * lanesC + tid) * CV + e]
        end)
        put(p, E, partition, c + e, t, TAPS, total)
      end
    end)
    jitkc.barrier("lds")
  end
end

-- ---- fold: the partitions in order, rounded once into dw ----

-- P: w (dw), partial, K, T, R, S, partitions, flip.
function M.fold(P, knob)
  local E = dw.elem(knob.dtype)
  local taps = P.T * P.R * P.S
  local index = i64(jitkc.block_id(0)) * BLOCK + i64(jitkc.thread_id(0))
  local count = i64(P.K) * i64(taps)
  jitkc.if_(index:lt(count), function()
    -- Partition order, 16 loads in flight a thread.
    local groups = P.partitions / 16
    local total = jitkc.for_(0, groups, 1, {zero()}, function(gi, acc)
      local v = {}
      for j = 0, 15 do v[j] = P.partial[i64(gi * 16 + j) * count + index] end
      for j = 0, 15 do acc = acc + v[j] end
      return acc
    end)
    total = jitkc.for_(groups * 16, P.partitions, 1, {total}, function(pi, acc)
      return acc + P.partial[i64(pi) * count + index]
    end)
    local tap = (index % i64(taps)):trunc("i32")
    local c = index / i64(taps)
    local target = jitkc.select(P.flip:ne(0), taps - 1 - tap, tap)
    P.w[c * i64(taps) + i64(target)] = E.narrow(total)
  end)
end

local FILTERS = {k3x3 = {1, 3, 3}, k5x5 = {1, 5, 5}, k7x7 = {1, 7, 7}, k1x4 = {1, 1, 4}, k1x31 = {1, 1, 31},
                 k3x3x3 = {3, 3, 3}}

-- "v4s8" -> 4, 8
local function vtile_code(code)
  local s = 0
  for i = 1, #code do
    if code:sub(i, i) == "s" then s = i end
  end
  return tonumber(code:sub(2, s - 1)), tonumber(code:sub(s + 1))
end

-- Builds the partial kernel: P the params by name, knob the descriptor's knobs.
function M.build(P, knob)
  -- Scalar fmas in the original's order; SLP would pair them.
  jitkc.autovectorize(false)
  local E = dw.elem(knob.dtype)
  local p = problem(P, knob)
  if knob.variant == "floor" then floor(p, E)
  elseif knob.variant == "tile" then
    local f = FILTERS[knob.filter]
    tile(p, E, f[1], f[2], f[3])
  elseif knob.variant == "hankel" then
    jitkc.import("dw.hankel").build(P, knob)
  elseif knob.variant == "vtile" then
    local f = FILTERS[knob.filter]
    local cv, strip = vtile_code(knob.vtile)
    vtile(p, E, f[2], f[3], cv, strip)
  else error("dw.wrw: unknown variant " .. tostring(knob.variant)) end
end

return M
