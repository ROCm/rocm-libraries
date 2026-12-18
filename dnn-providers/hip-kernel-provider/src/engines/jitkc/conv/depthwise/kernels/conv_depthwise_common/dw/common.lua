-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- dw.common: what the depthwise convolution kernels (conv_depthwise_*) share: element conversions,
-- whole-tensor buffer resources, the filter taps under a runtime reflection, and the run geometry.
--
--   local dw = jitkc.import("dw.common")
--   local E = dw.elem(knob.dtype)               -- {T, EB, widen(v), narrow(v)}
--   local g = dw.geometry(P, "fwd", "forward")  -- the convolution the kernel runs (below)
--   local r = dw.rsrc(g.A, dw.bytes(E, {g.N, g.C, g.Di, g.Hi, g.Wi}))
--   local v = E.widen(r:load(dw.off(E, i, ok), E.T))   -- zero where ok is false
--
-- Every depthwise kernel runs a forward convolution of `A` into `D` (one input and one output channel
-- per group, K = C):
--   fwd                  A = x, D = y, the convolution's own padding, stride and dilation; the filter
--                        reflected in convolution mode.
--   bwd, form "forward"  backward data at unit stride as the forward convolution of dy (A = y) into dx
--                        (D = x): padding mirrored (pad' = dil (k - 1) - pad), the filter reflected once
--                        more (so convolution mode reads it as stored).
--   bwd, form "gather"   backward data at any stride in gather terms: A = dy with extents (Di, Hi, Wi) =
--                        (Z, P, Q), D = dx with extents (Do, Ho, Wo) = (D, H, W), the forward convolution's
--                        padding, stride and dilation, the filter reflected in convolution mode only.
-- P is the table of the kernel's params (x, w, y, N, C, D, H, W, Z, P, Q, T, R, S, pad_*, stride_*,
-- dil_*, flip). Extents are i32; offsets that can pass 2^31 are formed in i64 by the caller.
-- Targets: all (VALU, buffer resources).

local M = {}
M.VERSION = 1

-- A byte offset outside every resource: reads 0, stores are dropped.
M.OOB = -0x80000000
-- The most records a whole-tensor resource declares (offsets are 32-bit).
M.RECORDS = 0x7fffffff

-- Element type facts and the conversions of the f32 accumulation.
function M.elem(T)
  local E = {T = T, EB = T == "f32" and 4 or 2}
  -- An operand to f32. For f16 the backend folds both widenings of an fma into v_fma_mix_f32
  -- (the products are exact in f32), so the operands stay 16-bit in registers; bf16 widens by a shift.
  function E.widen(v)
    if T == "f32" then return v end
    return v:cast("f32")
  end
  -- The f32 result rounded once to T. For f16 the empty asm keeps the rounding a separate step: the
  -- backend would otherwise fold the last fma into v_fma_mixlo_f16, which rounds the exact value once
  -- and differs from f32-then-f16 in about 1 of 2000 near-halfway cases.
  function E.narrow(v)
    if T == "f32" then return v end
    if T == "f16" then v = jitkc.opaque(v) end
    return v:cast(T)
  end
  return E
end

-- The bytes of a tensor whose extents are listed (i32 device values or numbers), as an i64.
function M.bytes(E, extents)
  local b = jitkc.const("i64", E.EB)
  for _, e in ipairs(extents) do
    b = b * (type(e) == "number" and e or e:cast("i64"))
  end
  return b
end

-- A raw buffer resource over [p, p + bytes), records clamped to 2^31 - 1 (bytes an i64).
function M.rsrc(p, bytes)
  local lim = jitkc.const("i64", M.RECORDS)
  return jitkc.buffer(p, jitkc.select(bytes:lt(lim), bytes, lim))
end

-- The byte offset of i32 element index i, or OOB where ok is false.
function M.off(E, i, ok)
  local o = i * E.EB
  if ok == nil then return o end
  return jitkc.select(ok, o, jitkc.const("i32", M.OOB))
end

-- 0 <= a < bound for a signed a and a non-negative bound: one unsigned compare.
function M.inside(a, bound)
  return a:ult(bound)
end

-- The convolution the kernel runs (see the header). Fields: A, D (pointers), N, C, Di, Hi, Wi, Do, Ho,
-- Wo, kd, kh, kw, pd, ph, pw, sd, sh, sw, dd, dh, dw (i32 device values), flip (i1: read the filter
-- reflected).
function M.geometry(P, dir, form)
  local g = {N = P.N, C = P.C, kd = P.T, kh = P.R, kw = P.S,
             sd = P.stride_d, sh = P.stride_h, sw = P.stride_w,
             dd = P.dil_d, dh = P.dil_h, dw = P.dil_w}
  if dir == "fwd" then
    g.A, g.D = P.x, P.y
    g.Di, g.Hi, g.Wi, g.Do, g.Ho, g.Wo = P.D, P.H, P.W, P.Z, P.P, P.Q
    g.pd, g.ph, g.pw = P.pad_d, P.pad_h, P.pad_w
    g.flip = P.flip:ne(0)
  elseif form == "forward" then
    g.A, g.D = P.y, P.x
    g.Di, g.Hi, g.Wi, g.Do, g.Ho, g.Wo = P.Z, P.P, P.Q, P.D, P.H, P.W
    g.pd = P.dil_d * (P.T - 1) - P.pad_d
    g.ph = P.dil_h * (P.R - 1) - P.pad_h
    g.pw = P.dil_w * (P.S - 1) - P.pad_w
    g.flip = P.flip:eq(0)
  else
    g.A, g.D = P.y, P.x
    g.Di, g.Hi, g.Wi, g.Do, g.Ho, g.Wo = P.Z, P.P, P.Q, P.D, P.H, P.W
    g.pd, g.ph, g.pw = P.pad_d, P.pad_h, P.pad_w
    g.flip = P.flip:ne(0)
  end
  return g
end

-- The filter's taps of one channel as values (f32 operands, or kept 16-bit with opts.keep16 for f16),
-- w[(kz * KH + ky) * KW + kx] (0-based, flattened) for compile-time extents KD, KH, KW: the tap the
-- forward convolution's (kz, ky, kx) multiplies, reflected where flip (i1) holds: the filter loads once
-- and each tap selects between its two orders. opts.uniform: wp is wave-uniform; the taps then load
-- through one buffer resource at immediate offsets (a global load from a uniform address keeps a 64-bit
-- SGPR address a tap, which spilled SGPRs on gfx942 for a 7x7 filter). Otherwise the filter loads as
-- 16-byte vectors, as the HIP original's (one channel's 7x7 bf16 filter: 6 x 16 bytes + 1 element, not
-- 49 loads).
function M.taps(E, wp, KD, KH, KW, flip, opts)
  return M.taps_of(E, {wp}, KD, KH, KW, flip, opts)[1]
end

-- The taps of several channels (wps: their filter pointers), as M.taps each. Without opts.uniform the
-- channels' filters load under one branch on flip: the branch waits for its loads before it returns
-- them (the reflected order is an element permutation), so a branch a channel would wait once a channel,
-- and loads issued before the call (a caller's first input rows or LDS stage) wait together with them.
-- opts.lazy: the branch returns the loaded 16-byte vectors (reflected: their elements reversed), which hold a
-- 16-bit filter in half the registers, and the call returns (vectors, unpack): unpack(vectors) gives the taps
-- where the caller asks for them (after an LDS stage that runs while the filter is held).
function M.taps_of(E, wps, KD, KH, KW, flip, opts)
  local o = opts or {}
  local n = KD * KH * KW
  local function keep(v) return (o.keep16 and E.T == "f16") and v or E.widen(v) end
  if o.uniform then
    local raws = {}
    for ci, wp in ipairs(wps) do
      local r = jitkc.buffer(wp, n * E.EB)
      for i = 0, n - 1 do raws[#raws + 1] = r:load(i * E.EB, E.T) end
    end
    local function unpack(vals)
      local res = {}
      for ci = 1, #wps do
        local t = {}
        local b = (ci - 1) * n
        for i = 0, n - 1 do t[i] = keep(jitkc.select(flip, vals[b + n - i], vals[b + i + 1])) end
        res[ci] = t
      end
      return res
    end
    if o.lazy then return raws, unpack end
    return unpack(raws)
  end
  -- 16-byte vector loads at element alignment (the filter of a channel starts anywhere), the rest one element
  -- each: the kernels run with the IR vectorizers off, so scalar loads would stay n loads. Both orders under
  -- a uniform branch, the reflected one loading each chunk from its mirrored position: the branches load
  -- different addresses, so one order is live after it (taps chosen by selects sank into their uses and kept
  -- both orders live: a bf16 3x3 rowtile of two channels spilled on gfx1201).
  -- The n % L elements past the whole chunks: one more 16-byte load overlapping the chunks where n >= L (the
  -- last L elements, or the first L reflected), element loads otherwise. Element loads at the ends of both
  -- branches were folded into one load from a selected address past the merge, where it waited a second memory
  -- latency in the FMAs; extractions at different lanes are not folded.
  -- Lanes: chunk j's lane e is tap j L + e in both orders (reflected: element n - 1 - (j L + e), lane L - 1 - e of
  -- the chunk loaded at n - (j + 1) L); the tail vector's lane i - (n - L) is tap i (reflected: the first L
  -- elements, lane n - 1 - i).
  local L = 16 // E.EB
  local m = (n // L) * L
  local VT = "vec<" .. E.T .. "," .. L .. ">"
  local packed = o.lazy and m > 0
  -- The taps of one channel from its loaded vectors (packed: already in lane order).
  local function taps_from(raw, tail, reflect, out)
    for j = 0, m // L - 1 do
      local v = raw[j]
      for e = 0, L - 1 do out[#out + 1] = keep(v:extract((reflect and not packed) and (L - 1 - e) or e)) end
    end
    for i = m, n - 1 do
      local v
      if n >= L then
        v = tail:extract((reflect and not packed) and (n - 1 - i) or (i - (n - L)))
      else
        v = tail[i]
      end
      out[#out + 1] = keep(v)
    end
  end
  local function load(reflect)
    local out = {}
    local raw, tail = {}, {}
    for ci, wp in ipairs(wps) do
      raw[ci] = {}
      for j = 0, m // L - 1 do
        raw[ci][j] = wp:load(reflect and (n - (j + 1) * L) or (j * L), VT, E.EB)
      end
      if n > m and n >= L then
        tail[ci] = wp:load(reflect and 0 or (n - L), VT, E.EB)
      elseif n > m then
        tail[ci] = {}
        for i = m, n - 1 do tail[ci][i] = wp[reflect and (n - 1 - i) or i] end
      end
    end
    for ci = 1, #wps do taps_from(raw[ci], tail[ci], reflect, out) end
    return table.unpack(out)
  end
  if packed then
    -- No branch: each vector loads from its order's address (a uniform select) and nothing waits for it until
    -- unpack, which reverses the reflected order's vectors (a select a register between the two forms; a branch
    -- there instead duplicated the callers' FMAs into both arms). The tail is a vector of TL >= n - m elements
    -- overlapping the chunks: the last TL elements, or reflected the first TL reversed, so lane i - (n - TL) is
    -- tap i in both. TL is dword-granular: lanes of a wider (16-byte) tail left unused were reallocated while the
    -- load was in flight, and the reuse waited for it.
    local TL = 4 // E.EB
    while TL < n - m do TL = TL * 2 end
    local TT = TL == 1 and E.T or ("vec<" .. E.T .. "," .. TL .. ">")
    local function rev(x, k)
      k = k or L
      if k == 1 then return x end
      local e = {}
      for q = 0, k - 1 do e[q + 1] = x:extract(k - 1 - q) end
      return jitkc.vec(table.unpack(e))
    end
    local vals = {}
    for _, wp in ipairs(wps) do
      for j = 0, m // L - 1 do
        local off = jitkc.select(flip, jitkc.const("i32", n - (j + 1) * L), jitkc.const("i32", j * L))
        vals[#vals + 1] = wp:load(off, VT, E.EB)
      end
      if n > m then
        vals[#vals + 1] = wp:load(jitkc.select(flip, jitkc.const("i32", 0), jitkc.const("i32", n - TL)), TT, E.EB)
      end
    end
    local per = m // L + ((n > m) and 1 or 0)
    local function unpack(v)
      local res = {}
      for ci = 1, #wps do
        local t = {}
        local b = (ci - 1) * per
        local function fix(x) return jitkc.select(flip, rev(x), x) end
        for j = 0, m // L - 1 do
          local x = fix(v[b + j + 1])
          for e = 0, L - 1 do t[j * L + e] = keep(x:extract(e)) end
        end
        if n > m then
          local x = v[b + per]
          if TL == 1 then
            t[m] = keep(x)
          else
            x = jitkc.select(flip, rev(x, TL), x)
            for i = m, n - 1 do t[i] = keep(x:extract(i - (n - TL))) end
          end
        end
        res[ci] = t
      end
      return res
    end
    return vals, unpack
  end
  local vals = {jitkc.if_(flip, function() return load(true) end, function() return load(false) end)}
  local function unpack(v)
    local res = {}
    for ci = 1, #wps do
      local t = {}
      for i = 0, n - 1 do t[i] = v[(ci - 1) * n + i + 1] end
      res[ci] = t
    end
    return res
  end
  if o.lazy then return vals, unpack end
  return unpack(vals)
end

-- One tap of a compile-time filter of n taps, loaded where it is used: tap i, or n - 1 - i where flip.
function M.tap(E, wp, i, n, flip)
  return E.widen(wp[jitkc.select(flip, jitkc.const("i32", n - 1 - i), jitkc.const("i32", i))])
end

-- The flattened tap index of a runtime-extent filter (kd, kh, kw device i32), reflected where flip.
function M.tap_index(kz, ky, kx, kd, kh, kw, flip)
  local direct = (kz * kh + ky) * kw + kx
  local count = kd * kh * kw
  return jitkc.select(flip, count - 1 - direct, direct)
end

-- ---- exact outputs for non-finite operands (PyTorch semantics) ----

local function f32(v) return v:type() == "f32" and v or v:cast("f32") end

-- Backward data in the forward (or phase) form multiplies dy's staged zeros by the filter: with a non-finite
-- tap that product is NaN where PyTorch sums the existing dy only. Every other product is one PyTorch forms
-- too, so a finite output already matches PyTorch; only a non-finite one may differ. A variant folds each
-- output into a probe (probe(s, v) = v * 0 + s: NaN exactly when a folded value is inf or NaN) as it stores
-- it, and fixup(s, body) runs body -- the thread's outputs recomputed from in-bounds products, rewritten --
-- behind one wave-uniform branch (a ballot), so a wave of finite outputs pays one fma an output and a skipped
-- branch.
function M.probe(s, v)
  return jitkc.fma(f32(v), jitkc.const("f32", 0.0), s or jitkc.const("f32", 0.0))
end

function M.fixup(s, body)
  local bad = jitkc.fcmp("uno", s, s)
  local shuffle = jitkc.import("std.shuffle")
  jitkc.if_(jitkc.not_(shuffle.none(bad)), function() jitkc.if_(bad, body) end)
end

-- The same with results: keep()'s values, or redo()'s where probe s is NaN (or force, an i1, holds).
function M.redo(s, redo, keep, force)
  local bad = jitkc.fcmp("uno", s, s)
  if force then bad = jitkc.or_(bad, force) end
  local shuffle = jitkc.import("std.shuffle")
  return jitkc.if_(jitkc.not_(shuffle.none(bad)), function() return jitkc.if_(bad, redo, keep) end, keep)
end

-- Element offset (i64) of (n, k, z, y, x) in a packed tensor of extents (d, h, w) and C channels.
function M.element(nhwc, C, n, k, z, y, x, d, h, w)
  local L = function(v) return v:type() == "i64" and v or v:cast("i64") end
  if nhwc then return (((L(n) * L(d) + L(z)) * L(h) + L(y)) * L(w) + L(x)) * L(C) + L(k) end
  return (((L(n) * L(C) + L(k)) * L(d) + L(z)) * L(h) + L(y)) * L(w) + L(x)
end

-- Output (c.n, c.k, c.z, c.p, c.q) of the forward-form convolution g (geometry above, g.w the filter) from its
-- in-bounds products only, f32, in the tiles' tap order (kz, ky, kx).
function M.exact_forward(g, E, nhwc, c)
  local z0 = jitkc.const("f32", 0.0)
  local n, k, z, p, q = c.n, c.k, c.z, c.p, c.q
  if n:type() == "i64" then n = n:trunc("i32") end
  local wp = g.w:at(k:cast("i64") * (g.kd * g.kh * g.kw):cast("i64"))
  -- TODO(break): a skipped tap is an if_ with results (no `continue` yet).
  return jitkc.for_(0, g.kd, 1, {z0}, function(kz, s0)
    local iz = z * g.sd - g.pd + kz * g.dd
    return jitkc.for_(0, g.kh, 1, {s0}, function(ky, s1)
      local iy = p * g.sh - g.ph + ky * g.dh
      return jitkc.for_(0, g.kw, 1, {s1}, function(kx, s)
        local ix = q * g.sw - g.pw + kx * g.dw
        local ok = jitkc.and_(jitkc.and_(M.inside(iz, g.Di), M.inside(iy, g.Hi)), M.inside(ix, g.Wi))
        return jitkc.if_(ok, function()
          local a = E.widen(g.A[M.element(nhwc, g.C, n, k, iz, iy, ix, g.Di, g.Hi, g.Wi)])
          local t = E.widen(wp[M.tap_index(kz, ky, kx, g.kd, g.kh, g.kw, g.flip)])
          return jitkc.fma(t, a, s)
        end, function() return s end)
      end)
    end)
  end)
end

-- dx (n, k, iz, iy, ix) of backward data in gather terms (g the gather geometry): the dy elements on the stride
-- grid, in-bounds only, f32.
function M.exact_gather(g, E, nhwc, n, k, iz, iy, ix)
  local z0 = jitkc.const("f32", 0.0)
  local wp = g.w:at(k:cast("i64") * (g.kd * g.kh * g.kw):cast("i64"))
  local function axis(i, pad, t, dil, stride, extent)
    local s = i + pad - t * dil
    local o = s / stride
    return o, jitkc.and_(jitkc.and_(s:ge(0), (s % stride):eq(0)), o:lt(extent))
  end
  -- TODO(break): a skipped tap is an if_ with results (no `continue` yet).
  return jitkc.for_(0, g.kd, 1, {z0}, function(kz, s0)
    local oz, okz = axis(iz, g.pd, kz, g.dd, g.sd, g.Di)
    return jitkc.if_(okz, function()
      return jitkc.for_(0, g.kh, 1, {s0}, function(ky, s1)
        local oy, oky = axis(iy, g.ph, ky, g.dh, g.sh, g.Hi)
        return jitkc.if_(oky, function()
          return jitkc.for_(0, g.kw, 1, {s1}, function(kx, s)
            local ox, okx = axis(ix, g.pw, kx, g.dw, g.sw, g.Wi)
            return jitkc.if_(okx, function()
              local wv = E.widen(wp[M.tap_index(kz, ky, kx, g.kd, g.kh, g.kw, g.flip)])
              return jitkc.fma(wv, E.widen(g.A[M.element(nhwc, g.C, n, k, oz, oy, ox, g.Di, g.Hi, g.Wi)]), s)
            end, function() return s end)
          end)
        end, function() return s1 end)
      end)
    end, function() return s0 end)
  end)
end

return M
