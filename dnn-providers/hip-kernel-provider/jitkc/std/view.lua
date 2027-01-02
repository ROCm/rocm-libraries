-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.view: tensor views: a base pointer, extents and strides, with bounds and buffer resources (L1).
--
--   local view = jitkc.import("std.view")
--   local Q = view.new{ptr = q, dims = {B, S, H, D}, strides = {sb, ss, sh, 1}}   -- element strides
--   local off = Q:offset({b, s, h, d})            -- element offset (i64 by default)
--   local v = Q:load({b, s, h, d0}, "vec<f16,8>") -- p:load at the offset
--   local ok = Q:valid({b, s, h, d0})             -- 0 <= each coordinate < its extent (unsigned compares)
--   local row = Q:slice({b, nil, h, nil})         -- fix b and h: a 2-D view [S, D] at the fixed origin
--   local T = Q:tile({0, s0, 0, 0}, {1, BS, 1, D}) -- sub-view: origin moved, extents = sizes (clamped:
--                                                 -- T.dims are the sizes, T.limit the parent's remainder)
--   local r = row:resource()                      -- std.buffer resource over the view's extent
--   local W = Q:window({b, s0, h, 0}, {1, BS, 1, D}) -- a tile with i32 in-window offsets: base formed once
--
-- Semantics:
--   offset(c) = sum c_i * stride_i, in `index` arithmetic: "i64" (default; coordinates and strides are
--   widened with :cast("i64"); jkl numbers fold) or "i32" (caller guarantees no overflow; cheaper).
--   Compile-time parts stay jkl numbers: a jkl coordinate times a jkl stride folds into the immediate.
--   valid(c): every device coordinate compared unsigned against its extent (a negative coordinate is
--   out of range); jkl coordinates are checked at compile time when the extent is a jkl number too.
--   tile(o, sizes): a view at ptr + offset(o) with dims = sizes and `limit` = parent dims - o (device):
--   valid() on a tile tests the parent's bounds, so tails mask themselves.
--   window(o, sizes): tile(o, sizes) whose offsets are "i32" built under jitkc.ir_flags("nsw"): the
--   64-bit base ptr + offset(o) is formed once, and each access adds an i32 offset that LLVM may split
--   (constant terms go to the instruction's offset field). The caller guarantees that every in-window
--   offset fits in i32 (a tile, a row of an image); valid() still tests the parent's bounds.
--   resource(): bytes = (sum (dims_i - 1) stride_i + 1) * element bytes (0 when any dim is 0), as an
--   i64 device value; out-of-range reads give 0 (std.buffer). The base must be wave-uniform.
-- Targets: all. Do not use when: strides are negative (offsets assume a non-negative layout), or the
-- tensor is a gather of rows (paged KV / MoE): that needs index tensors (requirement R-GATHER). Inside an
-- element loop, do not call :load / :store / :offset with i64 index on the whole tensor: each call rebuilds
-- the 64-bit sum of products (multiplies and 64-bit adds per access). Take a :window once per tile and
-- index the window.

local M = {}
M.VERSION = 2

local types = jitkc.import("std.types")

local View = {}
View.__index = View

local function elem_of_ptr(p)
  local t = p:type()
  for i = 5, #t do
    if t:sub(i, i) == "," then return t:sub(5, i - 1) end
  end
end

function M.new(p)
  if not (p.ptr and p.dims and p.strides) then error("std.view.new: pass ptr, dims and strides") end
  if #p.dims ~= #p.strides then error("std.view.new: dims and strides differ in length") end
  return setmetatable({ptr = p.ptr, dims = p.dims, strides = p.strides, index = p.index or "i64",
                       dtype = elem_of_ptr(p.ptr), limit = p.limit}, View)
end

local function widen(x, it)
  if type(x) == "number" then return x end
  return x:cast(it)
end

local function offset_of(self, c)
  local it = self.index
  local off = nil
  for i = 1, #self.dims do
    local ci = c[i]
    if ci ~= nil and not (type(ci) == "number" and ci == 0) then
      local s = self.strides[i]
      local term
      if type(ci) == "number" and type(s) == "number" then term = ci * s
      else term = widen(ci, it) * widen(s, it) end
      if off == nil then off = term
      elseif type(off) == "number" and type(term) == "number" then off = off + term
      elseif type(off) == "number" then off = term + off
      else off = off + term end
    end
  end
  if off == nil then return 0 end
  return off
end

function View:offset(c)
  if self.nsw then return jitkc.ir_flags("nsw", function() return offset_of(self, c) end) end
  return offset_of(self, c)
end

function View:at(c) return self.ptr:at(self:offset(c)) end
function View:load(c, t, align) return self.ptr:load(self:offset(c), t, align) end
function View:store(c, v, align) self.ptr:store(self:offset(c), v, align) end

function View:valid(c)
  local lim = self.limit or self.dims
  local ok = nil
  for i = 1, #self.dims do
    local ci, di = c[i], lim[i]
    if ci ~= nil then
      if type(ci) == "number" and type(di) == "number" then
        if ci < 0 or ci >= di then return jitkc.const("i1", 0) end
      else
        local x = type(ci) == "number" and jitkc.const(types.elem(di:type()), ci) or ci
        local t = x:ult(di)
        ok = ok and jitkc.and_(ok, t) or t
      end
    end
  end
  return ok or jitkc.const("i1", 1)
end

-- Fix the coordinates given (non-nil); the remaining dims form the new view.
function View:slice(c)
  local dims, strides, limit = {}, {}, self.limit and {} or nil
  for i = 1, #self.dims do
    if c[i] == nil then
      dims[#dims + 1] = self.dims[i]
      strides[#strides + 1] = self.strides[i]
      if limit then limit[#limit + 1] = self.limit[i] end
    end
  end
  return setmetatable({ptr = self:at(c), dims = dims, strides = strides, index = self.index, dtype = self.dtype,
                       limit = limit, nsw = self.nsw}, View)
end

function View:tile(origin, sizes)
  local limit = {}
  local lim = self.limit or self.dims
  for i = 1, #self.dims do
    local o = origin[i] or 0
    if type(o) == "number" and o == 0 then limit[i] = lim[i] else limit[i] = lim[i] - o end
  end
  return setmetatable({ptr = self:at(origin), dims = sizes, strides = self.strides, index = self.index,
                       dtype = self.dtype, limit = limit, nsw = self.nsw}, View)
end

-- A tile whose in-window offsets are i32 with no signed wrap: the base pointer is formed once, in the
-- parent's index arithmetic, and each access adds an i32 offset (constants reach the instruction's offset
-- field). The caller guarantees every in-window offset fits in i32.
function View:window(origin, sizes)
  local w = self:tile(origin, sizes)
  w.index = "i32"
  w.nsw = true
  return w
end

-- Bytes the view spans (i64 device value).
function View:bytes()
  local eb = types.bytes(self.dtype)
  local span = jitkc.const("i64", 1)
  local any_zero = nil
  for i = 1, #self.dims do
    local d = self.dims[i]
    local dd = type(d) == "number" and jitkc.const("i64", d) or d:cast("i64")
    span = span + (dd - 1) * widen(self.strides[i], "i64")
    local z = dd:eq(0)
    any_zero = any_zero and jitkc.or_(any_zero, z) or z
  end
  return jitkc.select(any_zero, jitkc.const("i64", 0), span * eb)
end

function View:resource(opts)
  return jitkc.import("std.buffer").resource(self.ptr, self:bytes(), opts)
end

return M
