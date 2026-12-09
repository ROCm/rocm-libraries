-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.reduce: lane-vector, wave and workgroup reductions with named strategies.
--
--   local reduce = jitkc.import("std.reduce")
--   local s = reduce.lanes(v, reduce.sum)                       -- fold the lanes of a vec value
--   local w = reduce.wave(x, reduce.sum, {peer = "bpermute"})   -- every lane gets the wave total
--   local b = reduce.block(x, jitkc.max, {threads = 256, strategy = "tree", tid = tid})
--   local s0, s1 = table.unpack(reduce.block_n({a, b}, reduce.sum, {strategy = "wave0", ...}))
--
-- Peers (how lane i reads lane i ^ m in reduce.wave):
--   "bpermute"  ds_bpermute for every step (any target).
--   "swizzle"   ds_swizzle (bitmask xor) inside 32-lane groups, ds_bpermute across them (wave64).
--   "dpp"       RDNA: DPP row_xmask inside 16-lane rows, permlanex16 across rows (wave32);
--               other targets fall back to "swizzle".
--   "auto"      "dpp" on RDNA, "swizzle" elsewhere (measured 3-5% over bpermute on CDNA).
-- Order: "down" (m = lanes/2 .. 1, the order every shipped kernel uses) or "up" (1 .. lanes/2).
-- The pairwise sums differ between orders, so the order is part of the numerical contract.
--
-- Workgroup strategies (reduce.block / block_n):
--   "tree"    LDS tree over `threads` slots, log2(threads) + 1 barriers. Allocates its own LDS.
--   "waves"   wave butterflies, one LDS exchange of the per-wave partials, every wave re-reduces
--             them (1 barrier). Allocates NW slots.
--   "wave0"   wave butterflies, lane 0 of each wave stores its partial, wave 0 reduces them and
--             broadcasts through slot 0 (2 barriers). FlyDSL's block_reduce.
--   "serial"  wave butterflies, then every thread adds the NW partials in order (1 barrier).
-- LDS ownership: a strategy that needs scratch takes `opts.scratch` (one jitkc.lds array per value,
-- caller-owned, so the caller decides reuse and placement) or allocates fresh arrays per call
-- (no reuse barrier needed). Barriers are emitted by the block; `opts.barrier` picks the kind
-- (nil -> jitkc.barrier(), "lds" -> jitkc.barrier("lds")).
-- Every result is a value every thread of the group holds. Identity (for masked lanes) defaults to
-- 0.0; pass opts.identity for max / min.
-- Targets: all; "dpp" is RDNA and gfx1250 (falls back to "swizzle" elsewhere). VERIFIED(hw) gfx1151 (wave32);
-- wave64 by the std self-test on gfx942 / gfx950 hardware.
-- Do not use when: the value is not 32 bits (peer moves are 32-bit), or the reduction crosses
-- workgroups (std.xwg).

local M = {}
M.VERSION = 1

local shuffle = jitkc.import("std.shuffle")

function M.sum(a, b) return a + b end
M.max = function(a, b) return jitkc.max(a, b) end
M.min = function(a, b) return jitkc.min(a, b) end

-- "vec<f32,8>" -> 8; scalar types -> nil.
local function vec_len(t)
  if t:sub(1, 4) ~= "vec<" then return nil end
  local body = t:sub(5, -2)
  for i = 1, #body do
    if body:sub(i, i) == "," then return tonumber(body:sub(i + 1)) end
  end
end
M.vec_len = vec_len

-- Left fold of the lanes of a vector value with op (scalars pass through).
function M.lanes(v, op)
  local n = vec_len(v:type())
  if not n then return v end
  local s = v:extract(0)
  for l = 1, n - 1 do s = op(s, v:extract(l)) end
  return s
end

-- The value lane ^ m holds (32-bit x).
local function peer(x, m, o)
  local WS = target.wave_size
  local how = o.peer or "auto"
  -- DPP row moves where std.target says the target has them: RDNA and gfx1250 (gfx12 ISA heritage)
  local rows = target.is_rdna or target.wmma_layout == "gfx1250"   -- std.target's has_dpp_row_xmask
  if how == "auto" then how = rows and "dpp" or "swizzle" end
  if how == "dpp" then
    if not rows then how = "swizzle"
    elseif m < 16 then return shuffle.dpp(x, shuffle.DPP.row_xmask(m))
    elseif m == 16 and WS == 32 then return shuffle.xor16(x)
    else how = "bpermute" end
  end
  if how == "swizzle" and m < 32 then
    local xi = x:bitcast("i32")
    return jitkc.intrinsic("llvm.amdgcn.ds.swizzle", "i32", xi, jitkc.const("i32", (m << 10) | 0x1F)):bitcast(x:type())
  end
  if how ~= "swizzle" and how ~= "bpermute" then error("std.reduce: unknown peer '" .. tostring(how) .. "'") end
  local lane = o.lane or (jitkc.thread_id(0) % WS)
  return jitkc.intrinsic("llvm.amdgcn.ds.bpermute", "i32", (lane ~ m) * 4, x:bitcast("i32")):bitcast(x:type())
end

-- The value lane ^ m holds (32-bit x), by the opts.peer mechanism: for modules that combine more
-- than one value per step (std.welford, std.scan).
M.peer = peer

-- Butterfly reduction of x over groups of opts.lanes (default the wave size) lanes.
-- opts: peer, order ("down" | "up"), lanes, lane (device lane id; default thread_id % wave),
-- fast_math (a jitkc.fast_math mode wrapped around the butterfly, e.g. "fast").
function M.wave(x, op, opts)
  local o = opts or {}
  local lanes = o.lanes or target.wave_size
  assert(lanes >= 1 and lanes <= target.wave_size and lanes & (lanes - 1) == 0,
         "std.reduce.wave: lanes must be a power of two <= wave size")
  local function run()
    local v = x
    if (o.order or "down") == "down" then
      local m = lanes // 2
      while m >= 1 do v = op(v, peer(v, m, o)); m = m // 2 end
    else
      local m = 1
      while m < lanes do v = op(v, peer(v, m, o)); m = m * 2 end
    end
    return v
  end
  if o.fast_math then return jitkc.fast_math(o.fast_math, run) end
  return run()
end

local function barrier(o)
  if o.barrier then jitkc.barrier(o.barrier) else jitkc.barrier() end
end

-- Workgroup reduction of several f32 values at once (shared barriers); returns a list.
-- opts: threads (workgroup size, required), strategy, tid, lane, wave (device ids; defaults from
-- thread_id), scratch (list of LDS arrays), identity, barrier, and the reduce.wave options.
function M.block_n(vals, op, opts)
  local o = opts
  local WS = target.wave_size
  local NT = assert(o.threads, "std.reduce.block: opts.threads (workgroup size) is required")
  local NW = math.max(1, (NT + WS - 1) // WS)
  local id = o.identity or 0.0
  local strategy = o.strategy or "wave0"
  local n = #vals
  local tid = o.tid or jitkc.thread_id(0)
  local function scratch(i, size) return (o.scratch and o.scratch[i]) or jitkc.lds("f32", size) end

  if strategy == "tree" then
    local out = {}
    for i = 1, n do
      local red = scratch(i, NT)
      red[tid] = vals[i]
      barrier(o)
      local s = NT // 2
      while s >= 1 do
        jitkc.if_(tid:lt(s), function() red[tid] = op(red[tid], red[tid + s]) end)
        barrier(o)
        s = s // 2
      end
      out[i] = red[0]
    end
    return out
  end

  local lane = o.lane or (tid % WS)
  local wave = o.wave or (tid // WS)
  local wo = {peer = o.peer, order = o.order, lane = lane, fast_math = o.fast_math}
  -- Scratch is allocated before any code is emitted: an LDS array is named after the op that
  -- allocates it, and the name reaches the code object (byte-identity with hand-written kernels).
  local red = {}
  if NW > 1 then for i = 1, n do red[i] = scratch(i, NW) end end
  local w = {}
  for i = 1, n do w[i] = M.wave(vals[i], op, wo) end
  if NW == 1 then return w end

  if strategy == "waves" then
    local out = {}
    for i = 1, n do
      local part = red[i]
      jitkc.if_(lane:eq(0), function() part[wave] = w[i] end)
      barrier(o)
      local p = jitkc.var("f32", id)
      jitkc.if_(lane:lt(NW), function() p:set(part[lane]) end)
      out[i] = M.wave(p:get(), op, wo)
    end
    return out
  end

  jitkc.if_(lane:eq(0), function()
    for i = 1, n do red[i][wave] = w[i] end
  end)
  barrier(o)
  if strategy == "serial" then
    local out = {}
    for i = 1, n do
      local tot = red[i][0]
      for k = 1, NW - 1 do tot = op(tot, red[i][k]) end
      out[i] = tot
    end
    return out
  end
  if strategy ~= "wave0" then error("std.reduce.block: unknown strategy '" .. tostring(strategy) .. "'") end
  jitkc.if_(wave:eq(0), function()
    local ok = lane:lt(NW)
    local s = jitkc.select(ok, lane, 0)
    local a = {}
    for i = 1, n do a[i] = jitkc.select(ok, red[i][s], id) end
    local r = {}
    for i = 1, n do r[i] = M.wave(a[i], op, wo) end
    jitkc.if_(lane:eq(0), function()
      for i = 1, n do red[i][0] = r[i] end
    end)
  end)
  barrier(o)
  local out = {}
  for i = 1, n do out[i] = red[i][0] end
  return out
end

-- Workgroup reduction of one f32 value; every thread gets the result.
function M.block(v, op, opts)
  return M.block_n({v}, op, opts)[1]
end

return M
