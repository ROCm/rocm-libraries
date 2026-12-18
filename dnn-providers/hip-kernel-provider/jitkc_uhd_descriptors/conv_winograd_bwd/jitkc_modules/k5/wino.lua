-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k5.wino: the Winograd transforms of conv_winograd (port of the hip kernel provider's ConvWinogradCore.h K5Wino,
-- k5FilterTile, k5GatherFilter, k5InOffset, k5Live, k5LiveBwd2), shared by every variant.
--
--   local W = jitkc.import("k5.wino")
--   local T = W.tile(m)              -- {A = 4 or 6, R = 3 or 2 (filter taps), P = A * A, M = m}
--   W.bt(m, d) / W.g(m, w) / W.at(m, v)  -- 1-D transforms on jkl lists of f32 device values (0-based)
--   W.filter_tile(m, f)              -- G f G^T of one R x R filter (row-major list) -> P values (row-major)
--   W.input_tile(m, d)               -- B^T d B of one A x A patch -> P values
--   W.output_tile(m, v)              -- A^T v A of P values -> M x M outputs
--
-- Every transform is in f32 with the original's operation order (columns first, then rows), so a port's rounding
-- follows the original's: F(2,3) and F(4,3) are Lavin's; F(3,2) runs stride 2 on the four 2x2 phase
-- sub-filters, with F(2,3)'s B^T (its last rows of B^T and G negated together leave the products unchanged).

local M = {}

-- m 2: F(2,3); m 4: F(4,3); m 3: F(3,2) on the stride-2 phase sub-filters.
function M.tile(m)
  if m == 2 then return {A = 4, R = 3, P = 16, M = 2} end
  if m == 3 then return {A = 4, R = 2, P = 16, M = 3} end
  if m == 4 then return {A = 6, R = 3, P = 36, M = 4} end
  error("k5.wino: m must be 2, 3 or 4")
end

local function bt4(d)
  local d0, d1, d2, d3 = d[0], d[1], d[2], d[3]
  return {[0] = d0 - d2, d1 + d2, d2 - d1, d1 - d3}
end

function M.bt(m, d)
  if m == 2 or m == 3 then return bt4(d) end
  local d0, d1, d2, d3, d4, d5 = d[0], d[1], d[2], d[3], d[4], d[5]
  return {[0] = d0 * 4.0 - d2 * 5.0 + d4,
          (d1 + d2) * -4.0 + d3 + d4,
          (d1 - d2) * 4.0 - d3 + d4,
          (d3 - d1) * 2.0 - d2 + d4,
          (d1 - d3) * 2.0 - d2 + d4,
          d1 * 4.0 - d3 * 5.0 + d5}
end

function M.g(m, w)
  if m == 2 then
    local w0, w1, w2 = w[0], w[1], w[2]
    local t = (w0 + w2) * 0.5
    return {[0] = w0, t + w1 * 0.5, t - w1 * 0.5, w2}
  end
  if m == 3 then
    local w0, w1 = w[0], w[1]
    return {[0] = w0, (w0 + w1) * 0.5, (w0 - w1) * 0.5, -w1}
  end
  local w0, w1, w2 = w[0], w[1], w[2]
  local sixth = -1.0 / 6.0
  local e = w0 * (1.0 / 24.0) + w2 * (1.0 / 6.0)
  return {[0] = w0 * 0.25,
          (w0 + w1 + w2) * sixth,
          (w0 - w1 + w2) * sixth,
          e + w1 * (1.0 / 12.0),
          e - w1 * (1.0 / 12.0),
          w2}
end

function M.at(m, v)
  if m == 2 then
    local m0, m1, m2, m3 = v[0], v[1], v[2], v[3]
    return {[0] = m0 + m1 + m2, m1 - m2 - m3}
  end
  if m == 3 then
    local m0, m1, m2, m3 = v[0], v[1], v[2], v[3]
    return {[0] = m0 + m1 + m2, m1 - m2, m1 + m2 + m3}
  end
  local m0, m1, m2, m3, m4, m5 = v[0], v[1], v[2], v[3], v[4], v[5]
  local s12, d12, s34, d34 = m1 + m2, m1 - m2, m3 + m4, m3 - m4
  return {[0] = m0 + s12 + s34, d12 + d34 * 2.0, s12 + s34 * 4.0, d12 + d34 * 8.0 + m5}
end

-- A column (stride `step` from `start`) of a row-major 0-based list.
local function column(list, start, n, step)
  local c = {}
  for i = 0, n - 1 do c[i] = list[start + i * step] end
  return c
end

-- G f G^T: columns t[:, c] = G f[:, c], then rows u[p, :] = G t[p, :].
function M.filter_tile(m, f)
  local T = M.tile(m)
  local A, R = T.A, T.R
  local t = {}
  for c = 0, R - 1 do
    local o = M.g(m, column(f, c, R, R))
    for p = 0, A - 1 do t[p * R + c] = o[p] end
  end
  local u = {}
  for p = 0, A - 1 do
    local o = M.g(m, column(t, p * R, R, 1))
    for q = 0, A - 1 do u[p * A + q] = o[q] end
  end
  return u
end

-- B^T d B: columns first, then rows.
function M.input_tile(m, d)
  local A = M.tile(m).A
  local tmp = {}
  for j = 0, A - 1 do
    local o = M.bt(m, column(d, j, A, A))
    for i = 0, A - 1 do tmp[i * A + j] = o[i] end
  end
  local out = {}
  for i = 0, A - 1 do
    local o = M.bt(m, column(tmp, i * A, A, 1))
    for j = 0, A - 1 do out[i * A + j] = o[j] end
  end
  return out
end

-- A^T v A: columns (A^T over rows of each column), then rows.
function M.output_tile(m, v)
  local T = M.tile(m)
  local A, MM = T.A, T.M
  local tmp = {}
  for j = 0, A - 1 do
    local o = M.at(m, column(v, j, A, A))
    for i = 0, MM - 1 do tmp[i * A + j] = o[i] end
  end
  local y = {}
  for i = 0, MM - 1 do
    local o = M.at(m, column(tmp, i * A, A, 1))
    for j = 0, MM - 1 do y[i * MM + j] = o[j] end
  end
  return y
end

-- The stride-2 mode a forward-form launch runs: 0 stride 1; 1 forward phase gather (x); 2 backward-data phase
-- scatter (dx). It follows from the knobs (m 3 is F(3,2), stride 2 only).
function M.mode(m, dir)
  if m ~= 3 then return 0 end
  return dir == "fwd" and 1 or 2
end

-- The forward-form R x R filter (list, row-major) of out channel o and in channel i, both within group g, read from
-- the graph's K x C/G x 3 x 3 filter through its strides (E.wt, E.f_k, f_c, f_r, f_s): rotated by 180 degrees and
-- K/C-swapped for backward data, reflected for true convolution (E.flip), and cut to the phase sub-filter at stride
-- 2 (taps past the 3x3 are 0). `valid` (i1 or nil) zeroes every tap. i32 indices in, 64-bit offsets.
function M.gather_filter(E, m, dir, g, o, i, valid)
  local T = M.tile(m)
  local R = T.R
  local mode = M.mode(m, dir)
  local cgi, cgo = E.ci / E.G, E.co / E.G
  local kf, cf
  if mode == 0 then
    if dir == "fwd" then kf, cf = g * cgo + o, i else kf, cf = g * cgi + i, o end
  elseif mode == 1 then
    kf, cf = g * cgo + o, i >> 2
  else
    kf, cf = g * cgi + i, o >> 2
  end
  local flipped = E.flip:ne(0)
  -- Backward data rotates, true convolution reflects: together they cancel.
  local rot = dir == "bwd" and jitkc.not_(flipped) or flipped
  local phase = mode == 1 and (i & 3) or (mode == 2 and (o & 3) or nil)
  local base = kf:cast("i64") * E.f_k + cf:cast("i64") * E.f_c
  local f = {}
  local zero = jitkc.const("f32", 0.0)
  for t = 0, R - 1 do
    for u = 0, R - 1 do
      local r, s, inside
      if mode == 0 then
        r = jitkc.select(rot, jitkc.const("i32", 2 - t), jitkc.const("i32", t))
        s = jitkc.select(rot, jitkc.const("i32", 2 - u), jitkc.const("i32", u))
      else
        local ph, pw = phase >> 1, phase & 1
        if mode == 1 then
          r = ph + 2 * t
          s = pw + 2 * u
        else
          r = ph + (2 - 2 * t)
          s = pw + (2 - 2 * u)
        end
        inside = jitkc.and_(r:le(2), s:le(2))
        -- True convolution reflects the phase tap.
        r = jitkc.select(flipped, 2 - r, r)
        s = jitkc.select(flipped, 2 - s, s)
        -- A tap past the 3x3 reads tap (0, 0) and is zeroed.
        r = jitkc.select(inside, r, jitkc.const("i32", 0))
        s = jitkc.select(inside, s, jitkc.const("i32", 0))
      end
      local ok = inside
      if valid ~= nil then ok = ok == nil and valid or jitkc.and_(ok, valid) end
      local off = base + r:cast("i64") * E.f_r + s:cast("i64") * E.f_s
      if ok ~= nil then
        -- Out-of-range lanes read the filter's first element (always in range).
        off = jitkc.select(ok, off, jitkc.const("i64", 0))
      end
      local v = E.wt[off]
      if E.dtype ~= "f32" then v = v:cast("f32") end
      if ok ~= nil then v = jitkc.select(ok, v, zero) end
      f[t * R + u] = v
    end
  end
  return f
end

-- Direct-conv parity: whether forward-form output (oh, ow) has any input under its window (an output whose window
-- lies wholly in the padding is exactly 0). Modes 0 and 1 (stride-1 form, forward phase gather).
function M.live(E, mode, oh, ow)
  if mode == 1 then
    local h, w = oh * 2 - E.xph, ow * 2 - E.xpw
    return jitkc.and_(jitkc.and_((h + 2):ge(0), h:lt(E.xh)), jitkc.and_((w + 2):ge(0), w:lt(E.xw)))
  end
  local h, w = oh - E.ph, ow - E.pw
  return jitkc.and_(jitkc.and_((h + 2):ge(0), h:lt(E.hi)), jitkc.and_((w + 2):ge(0), w:lt(E.wi)))
end

-- Stride-2 backward data: whether dx at (h, w) has any dy element under the filter (dy extents E.hi, E.wi).
function M.live_bwd2(E, h, w)
  local h0, h1 = (h + E.xph - 1) >> 1, (h + E.xph) >> 1
  local w0, w1 = (w + E.xpw - 1) >> 1, (w + E.xpw) >> 1
  return jitkc.and_(jitkc.max(h0, 0):le(jitkc.min(h1, E.hi - 1)), jitkc.max(w0, 0):le(jitkc.min(w1, E.wi - 1)))
end

-- Whether an f32 value is an infinity or NaN (one class compare).
function M.nonfinite(v)
  return jitkc.fcmp("ueq", jitkc.abs(v), jitkc.const("f32", math.huge))
end

-- PyTorch's value of one output, summed directly in f32 (the fix-up for a non-finite Winograd output, rarely
-- taken). The transforms add and subtract every input of a tile: an infinity becomes NaN where it meets another
-- of opposite sign or a structural zero, and reaches tile neighbours the direct sum does not; so a non-finite
-- output is recomputed and a finite one is the Winograd value. Graph coordinates of the written tensor: forward
-- y[img][ch][h][w] multiplies the padding's zeros (PyTorch's padded convolution: 0 x inf = NaN); backward data
-- dx[img][ch][h][w] sums only the dy elements whose window holds it (PyTorch's gradient). mode 1 / 2: the graph's
-- stride 2. Through the source and filter strides; channels over all groups. Order: channels, then taps (rolled).
function M.exact(E, mode, img, ch, h, w)
  local I32, I64, F32 = "i32", "i64", "f32"
  local fwd = E.knob.direction == "fwd"
  local G = E.G
  local cin = E.ci / G                             -- summed channels a group (forward-form ci: C, 4C or K)
  local cout = E.co / G                            -- written channels a group (K, C or 4C)
  if mode == 1 then cin = cin / 4 end
  if mode == 2 then cout = cout / 4 end
  local g, cl = ch / cout, ch % cout
  local flipped = E.flip:ne(0)
  local zero = jitkc.const(F32, 0.0)
  local function f32(v) return E.dtype == "f32" and v or v:cast(F32) end
  -- Forward at stride 1: the forward form's own padding and extents (equal to xph, xpw, xh, xw), which the main
  -- loop holds; the sum then adds no kernel argument of its own (measured: sreg fwd keeps the base's lane spills).
  local XPH, XPW, XH, XW = E.xph, E.xpw, E.xh, E.xw
  if mode == 0 and fwd then XPH, XPW, XH, XW = E.ph, E.pw, E.hi, E.wi end
  return jitkc.for_(0, cin, 1, {zero}, function(c, s0)
    return jitkc.for_(0, 9, 1, {s0}, function(t, s1)
      local r, s = t / 3, t % 3
      local fr = jitkc.select(flipped, 2 - r, r)
      local fs = jitkc.select(flipped, 2 - s, s)
      local sh, sw, ok, kf, cf
      if fwd then
        local st = mode == 1 and 2 or 1
        sh, sw = h * st - XPH + r, w * st - XPW + s
        ok = jitkc.and_(jitkc.and_(sh:ge(0), sh:lt(XH)), jitkc.and_(sw:ge(0), sw:lt(XW)))
        kf, cf = ch, c
      else
        local oy, ox = h + XPH - r, w + XPW - s
        ok = jitkc.and_(oy:ge(0), ox:ge(0))
        if mode == 2 then
          ok = jitkc.and_(ok, ((oy | ox) & 1):eq(0))
          oy, ox = oy >> 1, ox >> 1
        end
        sh, sw = oy, ox
        ok = jitkc.and_(ok, jitkc.and_(sh:lt(E.hi), sw:lt(E.wi)))
        kf, cf = g * cin + c, cl
      end
      local sc = g * cin + c
      local a, b
      if E.exact32 then
        -- 32-bit offsets (the caller's plan keeps the launch's input span and the filter's below 2^31 elements):
        -- the strides' low dwords only, so half the argument SGPRs stay live through the caller's persistent loop.
        local off = img * E.s_n:trunc(I32) + sc * E.s_c:trunc(I32) + sh * E.s_h:trunc(I32) + sw * E.s_w:trunc(I32)
        a = f32(E.src[jitkc.select(ok, off, jitkc.const(I32, 0)):cast(I64)])
        b = f32(E.wt[(kf * E.f_k:trunc(I32) + cf * E.f_c:trunc(I32) + fr * E.f_r:trunc(I32)
                      + fs * E.f_s:trunc(I32)):cast(I64)])
      else
        local off = img:cast(I64) * E.s_n + sc:cast(I64) * E.s_c + sh:cast(I64) * E.s_h + sw:cast(I64) * E.s_w
        a = f32(E.src[jitkc.select(ok, off, jitkc.const(I64, 0))])
        b = f32(E.wt[kf:cast(I64) * E.f_k + cf:cast(I64) * E.f_c + fr:cast(I64) * E.f_r + fs:cast(I64) * E.f_s])
      end
      if fwd then
        return jitkc.fma(jitkc.select(ok, a, zero), b, s1)
      end
      return jitkc.select(ok, jitkc.fma(a, b, s1), s1)
    end)
  end)
end

-- Element offset (i64) and validity of the forward-form input at image img, virtual channel cc (over all groups),
-- virtual patch row / column vr, vc (tile origin plus patch index, before padding), through the source strides.
function M.in_offset(E, mode, img, cc, vr, vc)
  local ch, h, w, hs, ws
  if mode == 1 then
    local phase = cc & 3
    ch = cc >> 2
    h = vr * 2 + (phase >> 1) - E.xph
    w = vc * 2 + (phase & 1) - E.xpw
    hs, ws = E.xh, E.xw
  else
    ch = cc
    h = vr - E.ph
    w = vc - E.pw
    hs, ws = E.hi, E.wi
  end
  local ok = jitkc.and_(jitkc.and_(h:ge(0), h:lt(hs)), jitkc.and_(w:ge(0), w:lt(ws)))
  local off = img:cast("i64") * E.s_n + ch:cast("i64") * E.s_c + h:cast("i64") * E.s_h + w:cast("i64") * E.s_w
  return off, ok
end

return M
