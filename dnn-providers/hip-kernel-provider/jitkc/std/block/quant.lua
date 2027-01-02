-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.block.quant: block-scaled quantization of register-resident values (L4).
--
--   local bq = jitkc.import("std.block.quant")
--   -- each lane holds `vals` (a jkl list of f32) of one group; `lanes` consecutive lanes share a group
--   local q = bq.int8_group(vals, {lanes = 4})        -- {scale (f32, same on the group's lanes), codes = {i8...}}
--   local y = bq.dequant_int8(codes, scale)           -- f32 list
--   local need = bq.lds_need()                         -- none: groups reduce in registers
--
-- Semantics: per group, amax = max |v| over the lanes' values (std.reduce.wave over `lanes` lanes, peer
-- "auto", order "down"), then std.quant.int8_sym: scale = amax / 127 (1 for an all-zero group),
-- code = clamp(rint(v * 127 / amax), -127, 127). Granularity is the caller's mapping of values to lanes:
-- per-token (a row), per-channel, or per-K-group (e.g. 32 elements = 4 lanes x 8).
-- Hook contract: none (no element leaves the block); quantize after the producing block's hook.
-- Evidence: std self-test blocks.jitkc (int8_group); the test kernel tests/kernels/rows_quant is the per-row form
-- with std.quant directly.
-- Targets: all. fp8 (OCP / FNUZ) and MX (E8M0 shared exponents, fp4 / fp6 codes) wait for the
-- low-precision type design; int4 packing (two codes per byte) is planned with it.
-- Do not use when: groups span workgroups (reduce the amax with std.xwg first).

local M = {}
M.VERSION = 1

local reduce, quant = jitkc.import("std.reduce"), jitkc.import("std.quant")

function M.lds_need() return {elem = "f32", count = 0, phase = "main"} end

function M.int8_group(vals, opts)
  local o = opts or {}
  local amax = jitkc.abs(vals[1])
  for i = 2, #vals do amax = jitkc.max(amax, jitkc.abs(vals[i])) end
  if (o.lanes or 1) > 1 then
    amax = reduce.wave(amax, reduce.max, {lanes = o.lanes, peer = o.peer or "auto", lane = o.lane})
  end
  local q = quant.int8_sym(amax)
  local codes = {}
  for i, v in ipairs(vals) do codes[i] = quant.to_int8(v, q.inv) end
  return {scale = q.scale, codes = codes, amax = amax}
end

function M.dequant_int8(codes, scale)
  local out = {}
  for i, c in ipairs(codes) do out[i] = c:cast("f32") * scale end
  return out
end

return M
