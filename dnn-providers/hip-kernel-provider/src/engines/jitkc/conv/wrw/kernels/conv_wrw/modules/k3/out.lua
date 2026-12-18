-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k3.out: where a conv_wrw block's results go. With direct 0, the f32 partials of its split
-- (partial[bz][g][tap'][k][c]); with direct 1 (the plan has one split), dw itself through dw's strides, rounded
-- once to dtype (E.dw_dtype when set: the TF32-class sibling writes f32 dw from its bf16 loops; the reduce's
-- rounding of a single split). tap' is the block's flattened tap (t R + r) S + s, or
-- T R S - 1 - tap for true convolution.
--
--   local W = jitkc.import("k3.out").writer(E, g, bz [, {f64 = true}])
--   W.split(function(put)           -- the block's stores, once per destination (one uniform branch)
--     local tb = W.tap(tap)         -- per tap of the block
--     put(tb, k, c, v)              -- k, c within the group; v f32
--   end)
-- Partials go through one buffer resource over the block's slab (a 32-bit byte offset a store), dw through a
-- pointer formed once a tap (a 32-bit element offset a store); the direct / partial choice is one branch around the
-- whole store nest, not one a store (W.put keeps the per-store branch).
-- opts.f64 (the accuracy floor, loop 10): v is f64; the partials are f64 (8 bytes an element, the same
-- [split][g][tap'][k][c] order) and dw is v rounded once to dtype.

local M = {}

function M.writer(E, g, bz, opts)
  local I64 = "i64"
  local EB = (opts or {}).f64 and 8 or 4   -- bytes a partial
  local function wide(v) return v:cast(I64) end
  local DT = E.dw_dtype or E.knob.dtype   -- dw's element type (f32 for the TF32-class sibling's bf16 loops)
  local kg, cg = E.K / E.G, E.C / E.G
  local taps = E.T * E.R * E.S
  local kc = wide(kg) * wide(cg)
  local outBase = (wide(bz) * wide(E.G) + wide(g)) * wide(taps) * kc
  local flipped = E.flip:ne(0)
  local direct = E.direct:ne(0)
  local gBase = g * kg * E.w_s4   -- output channel g K/G + k
  -- The block's partial slab (taps x K/G x C/G f32, or f64) as a buffer resource: each store one 32-bit byte offset,
  -- no 64-bit address arithmetic a store. Partials exist only at 2+ splits, whose slabs together stay within the
  -- planner's 1 GiB workspace cap, so a slab and its offsets are below 2^30 bytes.
  -- Base and size are wave-uniform (block ids and kernel arguments), but K / G and C / G are VALU divisions: without
  -- jitkc.uniform the descriptor sat in VGPRs and LLVM wrapped every partial store in a readfirstlane waterfall loop.
  local slab = jitkc.import("std.buffer").resource(jitkc.uniform(E.partial:at(EB == 8 and outBase * 2 or outBase)),
                                                   jitkc.uniform((wide(taps) * kc * EB):trunc("i32")),
                                                   {unsigned = true})
  local W = {}
  local mode = nil    -- inside W.split: the destination its fn stores to
  function W.tap(tap)
    local tapOut = jitkc.select(flipped, taps - 1 - tap, tap)
    local rowOut = tapOut / E.S
    local s = tapOut - rowOut * E.S
    local t = rowOut / E.R
    local r = rowOut - t * E.R
    -- dw's pointer is formed where the tap is (outside any per-element branch), and only where dw is stored.
    local tb = {po = tapOut * (kg * cg)}
    if mode ~= "partial" then tb.dp = E.grad_w:at(wide(gBase + t * E.w_s1 + r * E.w_s2 + s * E.w_s3)) end
    return tb
  end
  -- dw spans fewer than 2^31 elements (applicability): 32-bit offsets.
  local function put_direct(tb, k, c, v)
    tb.dp[k * E.w_s4 + c * E.w_s5] = (DT == "f32" and EB == 4) and v or v:cast(DT)
  end
  local function put_partial(tb, k, c, v) slab:store((tb.po + k * cg + c) * EB, v) end
  function W.put(tb, k, c, v)
    jitkc.if_(direct, function() put_direct(tb, k, c, v) end, function() put_partial(tb, k, c, v) end)
  end
  function W.split(fn)
    jitkc.if_(direct, function()
      mode = "direct"
      fn(put_direct)
    end, function()
      mode = "partial"
      fn(put_partial)
    end)
    mode = nil
  end
  return W
end

return M
