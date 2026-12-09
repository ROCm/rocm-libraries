-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.shuffle: cross-lane data movement with named patterns instead of magic constants.
--
--   local shuffle = jitkc.import("std.shuffle")
--   local peer = shuffle.xor16(x)               -- x from lane ^ 16 (v_permlanex16), i32 or f32
--   local w = shuffle.perm(a, b, shuffle.PERM.LO_HALVES)   -- v_perm_b32 byte select
--   local s = shuffle.dpp(x, shuffle.DPP.row_shr(1))       -- DPP move
--   local t = shuffle.swizzle(x, shuffle.SWIZZLE.xor(4))   -- ds_swizzle, bitmask mode
--   local y = shuffle.from_lane(x, src_lane)              -- ds_bpermute (any lane)
--   local r = shuffle.reduce(x, jitkc.max, 32)              -- butterfly over 32 lanes
--
-- Scope and targets:
--   xor16 / permlanex16: gfx10+ (RDNA, wave32 rows of 16): swaps the two 16-lane rows.
--   DPP row_share / row_xmask: gfx10+. row_shl/shr/ror, row_mirror, quad_perm: all DPP targets.
--   ds_swizzle, ds_bpermute, ballot, readfirstlane: every target.
-- Selector constants for permlanex16 are passed as signed i32 (0xfedcba98 is -19088744); the
-- helpers convert, so kernels write the hex patterns.
-- Targets: as listed above. VERIFIED(hw) gfx1151; wave64 parts (swizzle, bpermute, ballot.i64)
-- by the std self-test on gfx942 / gfx950 hardware.
-- Do not use when: a reduction is meant: std.reduce names the strategies and their order.

local M = {}
M.VERSION = 1

-- jkl integer 0..2^32-1 -> the i32 constant with the same bits.
local function i32(x)
  if x >= 0x80000000 then return x - 0x100000000 end
  return x
end
M.i32 = i32

local function as_i32(x)
  local t = x:type()
  if t == "i32" then return x, nil end
  return x:bitcast("i32"), t
end

-- ---- permlane (gfx10+) ---------------------------------------------------------------------

-- permlanex16 selects: lane i of one 16-lane row reads lane sel[i] of the OTHER row. Each
-- selector is 16 nibbles split over two words (lanes 0-7, lanes 8-15).
M.X16 = {
  IDENTITY = {0x76543210, 0xfedcba98},             -- lane i <- lane i of the other row (lane ^ 16)
  REVERSE  = {0x89abcdef, 0x01234567},             -- lane i <- lane 15 - i of the other row
}

-- shuffle.permlanex16(x, sel [, opts]): raw v_permlanex16 with selector pair `sel` (M.X16.*).
-- x is i32 or any 32-bit type (bitcast through i32). opts.fi (fetch inactive, default false),
-- opts.bound_ctrl (default true). With every lane active the two flags do not change the result.
-- opts.old: the instruction's "old" operand (i32; default x itself), for ports that pass a separately
-- converted copy (the BIR, and in some kernels the code object, depends on it).
function M.permlanex16(x, sel, opts)
  opts = opts or {}
  local fi = opts.fi or false
  local bc = opts.bound_ctrl
  if bc == nil then bc = true end
  local xi, t = as_i32(x)
  local r = jitkc.intrinsic("llvm.amdgcn.permlanex16.i32", "i32", opts.old or xi, xi, i32(sel[1]), i32(sel[2]), fi, bc)
  if t then return r:bitcast(t) end
  return r
end

-- x from lane ^ 16 (the other 16-lane row), wave32 gfx10+.
function M.xor16(x, opts) return M.permlanex16(x, M.X16.IDENTITY, opts) end

-- ---- v_perm_b32 -----------------------------------------------------------------------------

-- Byte selectors for perm(a, b, sel): the result's byte i is byte sel[i] of the 8-byte value
-- {a (bytes 7..4), b (bytes 3..0)}. Named for 16-bit halves:
M.PERM = {
  LO_HALVES    = 0x05040100,   -- {lo: b.lo16, hi: a.lo16}
  HI_HALVES    = 0x07060302,   -- {lo: b.hi16, hi: a.hi16}
  LO_HALVES_SW = 0x01000504,   -- {lo: a.lo16, hi: b.lo16}
  HI_HALVES_SW = 0x03020706,   -- {lo: a.hi16, hi: b.hi16}
}

-- v_perm_b32(a, b, sel) on i32 values; sel a jkl integer or an i32 device value.
function M.perm(a, b, sel)
  return jitkc.intrinsic("llvm.amdgcn.perm", "i32", a, b, sel)
end

-- Per-lane selectors for interleaving a word with its lane ^ 16 peer's (see std.wmma acc_to_b and
-- std.epilogue gather8): lanes of the low row take {own.lo, peer.lo}, the high row {peer.lo, own.lo}
-- (and the same for the high halves). `ln` is a std.wmma lanes table, which computes them once.
function M.half_selectors(ln)
  return ln.sel
end

-- Two f32 -> one i32 word of two 16-bit values (p0 in the low half). dtype "f16" | "bf16".
-- rounding "exact" (default): the conversion op. "fast" for bf16: round to nearest even by
-- integer arithmetic, without NaN handling (for finite values such as softmax probabilities).
function M.pack2(p0, p1, dtype, rounding)
  if dtype == "bf16" and rounding == "fast" then
    local r = {}
    for k, p in ipairs({p0, p1}) do
      local x = p:bitcast("i32")
      r[k] = x + 0x7FFF + ((x >> 16) & 1)
    end
    return M.perm(r[2], r[1], M.PERM.HI_HALVES)
  end
  return jitkc.vec(p0:cast(dtype), p1:cast(dtype)):bitcast("i32")
end

-- ---- DPP ------------------------------------------------------------------------------------

-- dpp_ctrl encodings (llvm.amdgcn.update.dpp). Row = 16 lanes.
M.DPP = {
  quad_perm = function(a, b, c, d) return a | (b << 2) | (c << 4) | (d << 6) end,
  row_shl = function(n) assert(n >= 1 and n <= 15); return 0x100 + n end,   -- lane i <- i + n
  row_shr = function(n) assert(n >= 1 and n <= 15); return 0x110 + n end,   -- lane i <- i - n
  row_ror = function(n) assert(n >= 1 and n <= 15); return 0x120 + n end,
  row_mirror = 0x140,          -- lane i <- 15 - i (within the row)
  row_half_mirror = 0x141,     -- lane i <- 7 - i (within each half row)
  row_share = function(n) assert(n >= 0 and n <= 15); return 0x150 + n end,  -- gfx10+: every lane <- lane n of its row
  row_xmask = function(n) assert(n >= 0 and n <= 15); return 0x160 + n end,  -- gfx10+: lane i <- i ^ n within the row
}

-- shuffle.dpp(x, ctrl [, opts]): DPP move of a 32-bit value. Lanes whose source is invalid keep
-- `opts.old` (default 0 with bound_ctrl). opts.row_mask / bank_mask default 0xf.
function M.dpp(x, ctrl, opts)
  opts = opts or {}
  local xi, t = as_i32(x)
  local old = opts.old and as_i32(opts.old) or jitkc.const("i32", 0)
  local bc = opts.bound_ctrl
  if bc == nil then bc = true end
  local r = jitkc.intrinsic("llvm.amdgcn.update.dpp.i32", "i32", old, xi, ctrl, opts.row_mask or 0xf,
                          opts.bank_mask or 0xf, bc)
  if t then return r:bitcast(t) end
  return r
end

-- ---- ds_swizzle / ds_bpermute ---------------------------------------------------------------

-- ds_swizzle offsets, bitmask mode (within 32-lane groups): lane i <- ((i & and) | or) ^ xor.
M.SWIZZLE = {
  bitmask = function(and_mask, or_mask, xor_mask) return (and_mask & 31) | ((or_mask & 31) << 5) | ((xor_mask & 31) << 10) end,
  xor = function(m) return 0x1f | ((m & 31) << 10) end,                 -- lane i <- i ^ m
  broadcast = function(lane, group) return (32 - group) | (lane << 5) end, -- lane i <- lane `lane` of its group of `group`
}

function M.swizzle(x, pattern)
  local xi, t = as_i32(x)
  local r = jitkc.intrinsic("llvm.amdgcn.ds.swizzle", "i32", xi, pattern)
  if t then return r:bitcast(t) end
  return r
end

-- x from lane `src` (device i32, any lane of the wave): ds_bpermute.
function M.from_lane(x, src)
  local addr = src * 4                     -- the byte address first (the order hand-written calls emit)
  local xi, t = as_i32(x)
  local r = jitkc.intrinsic("llvm.amdgcn.ds.bpermute", "i32", addr, xi)
  if t then return r:bitcast(t) end
  return r
end

-- ---- 32-lane halves of a wave64 (CDNA) ----------------------------------------------------

-- v_permlane32_swap (gfx950): {x', y'} with lanes 32-63 of x and lanes 0-31 of y exchanged; returns the
-- vec<i32,2> of the two results (extract(0) / extract(1)). jitkc.require elsewhere.
function M.permlane32_swap(x, y, opts)
  opts = opts or {}
  jitkc.require(jitkc.import("std.target").facts().has_permlane32_swap, "std.shuffle: permlane32_swap is gfx950-only")
  return jitkc.intrinsic("llvm.amdgcn.permlane32.swap", "{i32,i32}", x, y, opts.fi or false, opts.bound_ctrl or false)
end

-- x from lane ^ 32 (wave64). how = "auto" (default): v_permlane32_swap on gfx950 (swap x with itself,
-- take the half that is not x), ds_bpermute elsewhere; "bpermute" forces the LDS-pipe path.
-- Both are FlyDSL's lowering of shuffle_xor 32 (its CDNA attention kernel).
function M.xor32(x, how)
  local xi, t = as_i32(x)
  if (how or "auto") == "auto" and jitkc.import("std.target").facts().has_permlane32_swap then
    local r = M.permlane32_swap(xi, xi)
    local r0, r1 = r:extract(0), r:extract(1)
    local v = jitkc.select(r0:eq(xi), r1, r0)
    if t then return v:bitcast(t) end
    return v
  end
  local addr = ((jitkc.thread_id(0) & 63) ~ 32) * 4
  local r = jitkc.intrinsic("llvm.amdgcn.ds.bpermute", "i32", addr, xi)
  if t then return r:bitcast(t) end
  return r
end

-- ---- wave-level -----------------------------------------------------------------------------

-- Bitmask of the lanes where `pred` (i1) holds; wave32 -> i32, wave64 -> i64.
function M.ballot(pred)
  if target.wave_size == 64 then return jitkc.intrinsic("llvm.amdgcn.ballot.i64", "i64", pred) end
  return jitkc.intrinsic("llvm.amdgcn.ballot.i32", "i32", pred)
end

-- True on every lane when `pred` holds on no lane (wave-uniform).
function M.none(pred) return M.ballot(pred):eq(0) end

-- The value of the first active lane (scalar register): makes wave-uniform values visible as such.
function M.readfirstlane(x)
  local xi, t = as_i32(x)
  local r = jitkc.intrinsic("llvm.amdgcn.readfirstlane.i32", "i32", xi)
  if t then return r:bitcast(t) end
  return r
end

-- Butterfly reduction of x over groups of `lanes` lanes (2, 4, ..., wave size) with op(a, b);
-- every lane of a group ends with the result. RDNA and gfx1250 (gfx12 ISA heritage; std.target has_dpp_row_xmask /
-- has_permlanex16): DPP row_xmask inside a row, permlanex16 across rows; other targets: ds_swizzle (and ds_bpermute
-- across 32 lanes on wave64).
function M.reduce(x, op, lanes)
  lanes = lanes or target.wave_size
  -- std.target's has_permlanex16 / has_dpp_row_xmask, computed here (std.target has no facts for gfx906)
  local rows = target.is_rdna or target.wmma_layout == "gfx1250"
  local m = 1
  while m < lanes do
    local other
    if m == 16 and target.wave_size == 32 and rows then
      other = M.xor16(x)
    elseif m < 16 and rows then
      other = M.dpp(x, M.DPP.row_xmask(m))
    elseif m < 32 then
      other = M.swizzle(x, M.SWIZZLE.xor(m))
    else
      other = M.from_lane(x, (jitkc.thread_id(0) & (target.wave_size - 1)) ~ m)
    end
    x = op(x, other)
    m = m * 2
  end
  return x
end

-- Balanced tree reduction of a jkl list of device values with op2 (and op3 for 3-way nodes, e.g.
-- a 3-input max). Shorter dependency chains than a left fold.
function M.tree(vals, op2, op3)
  vals = {table.unpack(vals)}
  while #vals > 1 do
    local nxt, i = {}, 1
    if op3 then
      while i + 2 <= #vals do nxt[#nxt + 1] = op3(vals[i], vals[i + 1], vals[i + 2]); i = i + 3 end
    end
    while i + 1 <= #vals do nxt[#nxt + 1] = op2(vals[i], vals[i + 1]); i = i + 2 end
    for k = i, #vals do nxt[#nxt + 1] = vals[k] end
    vals = nxt
  end
  return vals[1]
end

-- Left fold (one dependency chain), for when the order must match a reference.
function M.fold(vals, op, init)
  local acc = init
  local i = 1
  if acc == nil then acc, i = vals[1], 2 end
  for k = i, #vals do acc = op(acc, vals[k]) end
  return acc
end

return M
