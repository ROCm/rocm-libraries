-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.alt: the alternating accumulation sign of conv_wrw's 16-bit WMMA loops on gfx12 (wrw DESIGN.md, "gfx12 WMMA
-- accumulation"). gfx12's f16 / bf16 WMMA rounds C + sum(products) toward -inf at about fp32 precision, so a long
-- reduction (wrw sums over every output position) drifts below the exact sum, by about its length times a fraction
-- of a unit in the last place. The loops negate every accumulator on entry to every reduction step and give the
-- step's products the accumulator's new sign (one operand's sign bits flipped on the steps that need it), so the
-- rounding falls on +x and -x in turn and its bias cancels; after an odd number of steps one more negation restores
-- the true sign. The same rounding of the same products, so other targets and dtypes are unchanged.
--
--   local ALT = jitkc.import("k3.alt").of(A, EB)  -- one local (the loop modules sit at Lua's 200-local limit)
--   if ALT.on then ...                            -- gfx12 16-bit WMMA
--   frag = ALT.flip(frag, neg)                    -- neg (uniform i1, or true): the fragment's elements negated
--   ALT.negate(vars)                              -- every jitkc.var in the (nested) table negated

local M = {}

-- True for the 16-bit WMMA atoms of gfx12 (std.wmma family "gfx12"): the only ones measured to round this way.
function M.applies(A, eb)
  return A.family == "gfx12" and eb == 2
end

-- A 16-bit fragment with every element's sign flipped where @p neg holds (a device i1, or jkl true: always): its
-- dwords xored with 0x80008000 (a uniform select of the mask, then one v_xor a dword).
function M.flip(A, v, neg)
  local words = A.k_per_lane // 2
  local mask = neg == true and jitkc.const("i32", 0x80008000)
               or jitkc.select(neg, jitkc.const("i32", 0x80008000), jitkc.const("i32", 0))
  local w = v:bitcast(words == 1 and "i32" or ("vec<i32," .. words .. ">"))
  if words == 1 then return (w ~ mask):bitcast(v:type()) end
  local e = {}
  for i = 0, words - 1 do e[i + 1] = w:extract(i) ~ mask end
  return jitkc.vec(table.unpack(e)):bitcast(v:type())
end

-- Negates every jitkc.var reachable through nested tables of @p vars (keys in a fixed order: 0-based arrays).
function M.negate(vars)
  if vars.get ~= nil and vars.set ~= nil then
    vars:set(-vars:get())
    return
  end
  local keys = {}
  for k in pairs(vars) do keys[#keys + 1] = k end
  table.sort(keys)
  for _, k in ipairs(keys) do M.negate(vars[k]) end
end

-- The handle the loops hold: {on, flip(v, neg), negate(vars)} for atom @p A (nil: an FMA loop, off) and element
-- size @p eb.
function M.of(A, eb)
  return {on = A ~= nil and M.applies(A, eb), flip = function(v, neg) return M.flip(A, v, neg) end, negate = M.negate}
end

return M
