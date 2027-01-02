-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.block.igemm: implicit-GEMM convolution operand A (channels-last input) as GEMM rows (L4).
--
--   local igemm = jitkc.import("std.block.igemm")
--   local px = igemm.pixel(m, {P = P, Q = Q, Z = Z}, geo)   -- output pixel m -> {img, d0, h0, w0} window origins
--   local base = igemm.base(px, {D = D, H = H, W = W, C = C}, cg_off)
--   local v = igemm.tap(rsrc, px, base, {t = qt, r = qr, s = qs}, c, dims, geo, vt, oob)  -- masked load
--
-- Semantics: m = ((img * Z + z) * P + p) * Q + q (std.index.split, remainder first), window origins
-- o * stride - pad (std.index.conv_origin) per spatial dim; a tap (t, r, s) at channel c reads input
-- (img, d0 + t dil_d, h0 + r dil_h, w0 + s dil_w, c) when 0 <= each coordinate < its extent (unsigned
-- compares) and the caller's channel predicate holds, else the buffer's out-of-range offset (reads 0:
-- zero padding with no branch). geo = {stride_d, pad_d, dil_d, stride_h, ...} (jkl or device values).
-- Evidence: std self-test blocks.jitkc (pixel / base / tap against the formulas); a WMMA implicit-GEMM
-- convolution uses the same arithmetic inline, with its coordinates from std.index. The B operand and the main
-- loop are std.block.gemm's.
-- Targets: all. Do not use when: the input is NCHW (use a transposed view; std.view).

local M = {}
M.VERSION = 1

local index = jitkc.import("std.index")

function M.pixel(m, d, geo)
  local q, p, t = table.unpack(index.split(m, {d.Q, d.P}))
  local img = t / d.Z
  return {img = img, q = q, p = p,
          d0 = index.conv_origin(t % d.Z, {stride = geo.stride_d, pad = geo.pad_d}),
          h0 = index.conv_origin(p, {stride = geo.stride_h, pad = geo.pad_h}),
          w0 = index.conv_origin(q, {stride = geo.stride_w, pad = geo.pad_w})}
end

function M.base(px, d, c_off)
  return (((px.img * d.D + px.d0) * d.H + px.h0) * d.W + px.w0) * d.C + (c_off or 0)
end

function M.tap(rsrc, px, base, tap, c, d, geo, vt, ok_c, esize)
  local td, th, tw = tap.t * (geo.dil_d or 1), tap.r * (geo.dil_h or 1), tap.s * (geo.dil_w or 1)
  local id, ih, iw = px.d0 + td, px.h0 + th, px.w0 + tw
  local ok = jitkc.and_(id:ult(d.D), jitkc.and_(ih:ult(d.H), iw:ult(d.W)))
  if ok_c then ok = jitkc.and_(ok_c, ok) end
  local off = (base + ((td * d.H + th) * d.W + tw) * d.C + c) * (esize or 2)
  return rsrc:load(jitkc.import("std.buffer").masked(off, ok), vt), ok
end

return M
