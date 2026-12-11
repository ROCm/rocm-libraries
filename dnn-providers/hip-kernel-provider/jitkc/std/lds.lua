-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.lds: shared-memory (LDS) tile layouts and cooperative global -> LDS copies.
--
--   local lds = jitkc.import("std.lds")
--   local LA = lds.layout{rows = BM, cols = BK, pad = 8, buffers = 2}   -- padded, double-buffered
--   local As = LA:alloc("f16" [, extra [, name]])                       -- one static array (named: stable symbol)
--   local cp = lds.copy_plan{rows = BM, cols = BK, vec = 8, threads = NT, tid = tid}
--   local regs = cp:load_global(a, m0, K, k0, "vec<f16,8>")            -- rows m0.., columns k0..
--   cp:store(As, LA, buf, regs)                                         -- into buffer `buf`
--   local fa = LA:frag_base(W, ln, wave_row0)                            -- per-lane, once
--   local frag = W:load(As, LA:frag_at(fa, buf, 16 * i, kk))            -- a std.wmma fragment
--
-- Layouts (element offsets; `buf` selects one of `buffers` copies):
--   pad:     offset(buf, r, c) = buf * size + r * (cols + pad) + c. Padding a row-major [rows][K]
--            16-bit tile by 8 elements (16 B) removes the WMMA-fragment read conflicts on gfx11
--            (kb/gpu/gfx1151.md, VERIFIED).
--   swizzle: {swizzle = "xor", vec = v}: rows of `cols` elements (no pad), the v-element chunk index
--            XORed with (row mod chunks-per-row): offset = buf*size + r*cols + ((c/v) ^ (r % (cols/v)))*v + c%v.
--            Accesses must not cross a chunk (c % v + width <= v). Conflict-free column walks
--            without the padding's LDS cost.
--
--   rows_per_key = q (with swizzle = "xor"): the key is (r / q) % chunks, so it changes every q rows
--            (q rows of 16-bit cols elements = 128 B per key step on a 32-bank LDS: conv_fwd_igemm_wmma's
--            layout). Default q = 1.
--
-- Arena (kernel-owned LDS for several blocks):
--   local A = lds.arena{barrier = "lds", name = "smem"}   -- name (optional): the array's LDS symbol
--   local Ka = A:region("k", "f16", BN * D, "loop")       -- name, element type, count, phase
--   local Ra = A:region("red", "f32", NW, "epilogue")     -- another phase: overlays the first
--   A:alloc()                                             -- ONE jitkc.lds array; regions get .ptr (typed)
--   ... Ka.ptr ...;  A:enter("epilogue")                  -- barrier when the new phase reuses bytes
--   A:reserve(name, need) takes a block's lds_need() table {elem, count, phase}.
-- Regions of one phase are packed (16-byte aligned) in declaration order; each phase starts at byte 0, so
-- the array is the largest phase. Overlap is decided at compile time: enter() emits the barrier only when
-- the phase being left had regions (they may still be read by other waves) and the phase entered reuses
-- bytes. LDS symbols follow allocation order (or a name), never the program position.
--
-- gfx950 transposing read: lds.read_tr16(ptr, idx) -> vec<T,4> (ds_read_b64_tr_b16; T f16 / bf16 from
-- ptr's type); jitkc.require elsewhere.
--
-- Shifted window: lds.read_shifted(ptr, dword_base, nd, shift, align) -> vec<i32,nd>: nd dwords starting
-- `shift` bytes into a dword (a 16-bit window at an odd element): one aligned load, then v_alignbyte.
-- Copy plans: the tile is cut into `vec`-element chunks, chunk i = tid + n * threads goes to row
-- i / (cols/vec), column (i % (cols/vec)) * vec. When the chunk count is not a multiple of
-- `threads`, the last round carries `valid` (i1) and the caller must guard it (see :store, which
-- redirects idle stores to `dummy` when given).
-- Targets: all (plain offsets and loads); frag_base / frag_at / load_frag take any std.mma atom.
-- VERIFIED(hw) gfx1151 (std self-test; tests/kernels/gemm_blocks and gemm_sched through std.block.gemm).
-- Do not use when: the tile is written by buffer -> LDS DMA (lane-contiguous destinations: swizzle the
-- source address instead, kb/gpu/gfx950.md).

local M = {}
M.VERSION = 5

local Layout = {}
Layout.__index = Layout

function M.layout(p)
  local L = setmetatable({rows = p.rows, cols = p.cols, pad = p.pad or 0, buffers = p.buffers or 1,
                          swizzle = p.swizzle, vec = p.vec, rpk = p.rows_per_key}, Layout)
  if L.swizzle then
    assert(L.swizzle == "xor" and L.vec and L.pad == 0, "std.lds: swizzle = \"xor\" needs vec and no pad")
    assert(L.cols % L.vec == 0, "std.lds: cols must be a multiple of vec")
  end
  L.stride = L.cols + L.pad            -- elements between rows
  L.size = L.rows * L.stride           -- elements per buffer
  L.total = L.size * L.buffers         -- elements to allocate
  return L
end

-- Allocates the layout (all buffers) as one static LDS array of `elem` (anywhere: the array is static).
-- name: an explicit LDS symbol name (jitkc.lds{name}), independent of the allocation order.
function Layout:alloc(elem, extra, name)
  if name then return jitkc.lds(elem, self.total + (extra or 0), {name = name}) end
  return jitkc.lds(elem, self.total + (extra or 0))
end

-- Element offset of (r, c) in buffer `buf`. Any argument may be a jkl number or a device value.
function Layout:offset(buf, r, c)
  if self.swizzle then
    local chunks = self.cols // self.vec
    local cv = c // self.vec                       -- emitted before the key (the binary depends on op order)
    local ch = cv ~ (self.rpk and ((r / self.rpk) % chunks) or (r % chunks))
    return buf * self.size + r * self.cols + ch * self.vec + c % self.vec
  end
  return buf * self.size + r * self.stride + c
end

-- WMMA fragment reads (std.wmma atom W, lanes ln). Split in two so the per-lane part is computed
-- once and every fragment of a K step is that base plus a compile-time constant (which the
-- backend folds into the ds_load offset):
--   local fa = LA:frag_base(W, ln, wave_row0)          -- once, outside the loops
--   W:load(As, LA:frag_at(fa, buf, 16 * i, kk))        -- 16-row block i, K column kk (jkl ints)
function Layout:frag_base(W, ln, row0)
  if self.swizzle then
    local row = row0 + ln.idx
    return {row = row, k = W:k0(ln), key = row % (self.cols // self.vec), rowoff = row * self.cols}
  end
  if W.k_lane_invariant then return (row0 + ln.idx) * self.stride end
  return (row0 + ln.idx) * self.stride + W:k0(ln)
end
function Layout:frag_at(base, buf, drow, k)
  if self.swizzle then return self:offset(buf, base.row + drow, k + base.k) end
  return buf * self.size + base + (drow * self.stride + k)
end

-- Loads the std.wmma fragment (16-row block at drow, K column k) from layout memory `ptr`, for
-- either layout. A swizzled fragment run spans k_per_lane / vec chunks at XOR-permuted places:
-- one `vec`-element load per chunk, joined. drow must be a multiple of the swizzle period
-- (cols / vec rows) so the lane's key is unchanged: true for the 16-row blocks when cols/vec <= 16.
function Layout:load_frag(W, ptr, base, buf, drow, k)
  if not self.swizzle then return W:load(ptr, self:frag_at(base, buf, drow, k)) end
  local chunks = self.cols // self.vec
  assert(drow % chunks == 0, "std.lds: load_frag drow must keep the swizzle key")
  local pieces = W.k_per_lane // self.vec
  local vt = "vec<" .. W.ab .. "," .. self.vec .. ">"
  local e, v = {}, nil
  for p = 0, pieces - 1 do
    local kc = (type(base.k) == "number" and (k + base.k) // self.vec or (base.k + k) / self.vec) + p
    local off = buf * self.size + base.rowoff + drow * self.cols + (kc ~ base.key) * self.vec
    v = ptr:load(off, vt, 16)
    for l = 0, self.vec - 1 do e[#e + 1] = v:extract(l) end
  end
  if pieces == 1 then return v end
  return jitkc.vec(table.unpack(e))
end

-- ---- gfx950 transposing read --------------------------------------------------------------

function M.read_tr16(ptr, idx)
  jitkc.require(jitkc.import("std.target").facts().has_ds_read_tr16, "std.lds: read_tr16 (ds_read_b64_tr_b16) is gfx950-only")
  local t = ptr:type()
  local e
  for i = 5, #t do if t:sub(i, i) == "," then e = t:sub(5, i - 1); break end end
  if e ~= "f16" and e ~= "bf16" then error("std.lds.read_tr16: needs a ptr<f16|bf16,lds>, got " .. t) end
  return jitkc.intrinsic("llvm.amdgcn.ds.read.tr16.b64.v4" .. e, "vec<" .. e .. ",4>", ptr:at(idx))
end

-- ---- shifted window ------------------------------------------------------------------------

-- read_shifted(ptr, dword_base, nd, shift, align): the nd dwords that start `shift` bytes (0-3: a jkl
-- number or a device i32) past dword `dword_base` of the LDS array `ptr` (element type of 1, 2 or 4 bytes;
-- dword_base counts 4-byte words from ptr). Returns vec<i32,nd> (i32 when nd is 1). One load of nd + 1
-- dwords at `align` bytes (default 4), then one v_alignbyte per dword; shift 0 as a jkl number loads nd
-- dwords and needs no alignbyte. The load instruction follows `align`: pass what the layout guarantees for
-- dword_base (kb/gpu/cdna-common.md, LDS layout).
local SHIFT_BYTES = {i8 = 1, i16 = 2, f16 = 2, bf16 = 2, i32 = 4, f32 = 4}

function M.read_shifted(ptr, dword_base, nd, shift, align)
  local t = ptr:type()
  local e
  for i = 5, #t do if t:sub(i, i) == "," then e = t:sub(5, i - 1); break end end
  local per = 4 // (SHIFT_BYTES[e] or error("std.lds.read_shifted: needs an LDS array of 1-, 2- or 4-byte elements, got " .. t))
  local function load(n)
    local m = n * per
    local v = ptr:load(dword_base * per, m == 1 and e or ("vec<" .. e .. "," .. m .. ">"), align or 4)
    local want = n == 1 and "i32" or ("vec<i32," .. n .. ">")
    if v:type() ~= want then v = v:bitcast(want) end
    return v
  end
  if shift == 0 then return load(nd) end
  local w = load(nd + 1)
  local sh = type(shift) == "number" and jitkc.const("i32", shift) or shift
  local function at(i) return jitkc.intrinsic("llvm.amdgcn.alignbyte", "i32", w:extract(i + 1), w:extract(i), sh) end
  if nd == 1 then return at(0) end
  local r = jitkc.splat(jitkc.const("i32", 0), nd)
  for i = 0, nd - 1 do r = r:insert(i, at(i)) end
  return r
end

-- ---- arena -----------------------------------------------------------------------------------

local BYTES = {i8 = 1, i16 = 2, f16 = 2, bf16 = 2, i32 = 4, f32 = 4, i64 = 8, f64 = 8}
local Arena = {}
Arena.__index = Arena

function M.arena(p)
  return setmetatable({regions = {}, phases = {}, order = {}, barrier = (p and p.barrier) or "lds", current = nil,
                       allocated = false, name = p and p.name}, Arena)
end

function Arena:region(name, elem, count, phase)
  if self.allocated then error("std.lds.arena: region '" .. name .. "' declared after alloc()") end
  if self.regions[name] then error("std.lds.arena: region '" .. name .. "' declared twice") end
  local eb = BYTES[elem] or error("std.lds.arena: element type " .. tostring(elem))
  phase = phase or "main"
  if not self.phases[phase] then self.phases[phase] = 0; self.order[#self.order + 1] = phase end
  local off = (self.phases[phase] + 15) // 16 * 16
  local r = {name = name, elem = elem, count = count, phase = phase, offset = off, bytes = count * eb}
  self.phases[phase] = off + r.bytes
  self.regions[name] = r
  return r
end

function Arena:reserve(name, need) return self:region(name, need.elem, need.count, need.phase) end

function Arena:bytes()
  local m = 0
  for _, ph in ipairs(self.order) do m = math.max(m, self.phases[ph]) end
  return (m + 15) // 16 * 16
end

-- Allocates the single LDS array (kernel top level) and gives every region its typed pointer.
function Arena:alloc()
  if self.allocated then error("std.lds.arena: alloc() called twice") end
  self.allocated = true
  local total = self:bytes()
  if total == 0 then return end
  self.base = self.name and jitkc.lds("i8", total, {name = self.name}) or jitkc.lds("i8", total)
  -- regions in phase order, then declaration order (deterministic)
  for _, ph in ipairs(self.order) do
    for _, r in ipairs(self:list(ph)) do
      r.ptr = self.base:at(r.offset):bitcast("ptr<" .. r.elem .. ",lds>")
    end
  end
  self.current = self.order[1]
end

function Arena:list(phase)
  local out = {}
  for _, ph in ipairs(self.order) do
    if ph == phase then
      -- declaration order: offsets ascend within a phase
      local rs = {}
      for _, nm in ipairs(self:names()) do
        local r = self.regions[nm]
        if r.phase == phase then rs[#rs + 1] = r end
      end
      table.sort(rs, function(a, b) return a.offset < b.offset end)
      return rs
    end
  end
  return out
end

function Arena:names()
  local ns = {}
  for k in pairs(self.regions) do ns[#ns + 1] = k end   -- sorted below
  table.sort(ns)
  return ns
end

function Arena:region_ptr(name)
  local r = self.regions[name] or error("std.lds.arena: no region '" .. tostring(name) .. "'")
  if not r.ptr then error("std.lds.arena: region '" .. name .. "' used before alloc()") end
  return r.ptr
end

-- Switches to `phase`: a barrier (opts.barrier or the arena's) when the phase left had regions and the
-- phase entered overlaps them in bytes (always, when both are non-empty: phases start at byte 0).
function Arena:enter(phase, opts)
  if not self.phases[phase] then error("std.lds.arena: unknown phase '" .. tostring(phase) .. "'") end
  local from = self.current
  if from ~= phase and from and self.phases[from] > 0 and self.phases[phase] > 0 then
    local b = (opts and opts.barrier) or self.barrier
    if b == "all" then jitkc.barrier() else jitkc.barrier(b) end
  end
  self.current = phase
end

local Plan = {}
Plan.__index = Plan

-- lds.copy_plan{rows, cols, vec, threads, tid}: this thread's chunks of a rows x cols tile.
-- Entries {r, c, valid}: r and c are device values (c in elements), valid is nil when every
-- thread has the chunk.
function M.copy_plan(p)
  local cpr = p.cols // p.vec
  local total = p.rows * cpr
  local rounds = (total + p.threads - 1) // p.threads
  local plan = setmetatable({vec = p.vec, entries = {}}, Plan)
  for i = 0, rounds - 1 do
    local c = p.tid + i * p.threads
    local valid = (i + 1) * p.threads > total and c:lt(total) or nil
    plan.entries[#plan.entries + 1] = {r = c / cpr, c = (c % cpr) * p.vec, valid = valid}
  end
  return plan
end

-- Global loads of the plan's chunks from a row-major matrix: element (row0 + r) * ld + col0 + c.
-- `vt` the vector type ("vec<f16,8>"), `align` bytes (default 16). Returns a jkl list.
-- An idle chunk of the last round (valid false) reads the tile's first chunk (row0, col0) instead of its own
-- place: the plan's rows past the tile are not the caller's memory (a 64 x 16 tile of 128 chunks on 256 threads
-- would read rows row0 + 64 .. row0 + 127, past the end of a 128-row matrix). Its value is never stored.
function Plan:load_global(ptr, row0, ld, col0, vt, align)
  local regs = {}
  for i, e in ipairs(self.entries) do
    local r, c = e.r, e.c
    if e.valid then
      local zero = jitkc.const("i32", 0)
      r, c = jitkc.select(e.valid, r, zero), jitkc.select(e.valid, c, zero)
    end
    regs[i] = ptr:load((row0 + r) * ld + col0 + c, vt, align or 16)
  end
  return regs
end

-- The same chunks through a std.buffer resource `res` over the matrix: the per-lane byte offset
-- ((row0 + r) * ld + c) * esize is loop-invariant when row0 and ld are, and col0 (a K-loop
-- position, wave-uniform) goes to the scalar offset: no per-iteration address VALU, one VGPR per
-- chunk. `esize` element bytes (default 2). Precompute the lane offsets once with
-- Plan:buffer_offsets(row0, ld, esize) outside the loop and pass them as `offs`.
function Plan:buffer_offsets(row0, ld, esize)
  local offs = {}
  for i, e in ipairs(self.entries) do offs[i] = ((row0 + e.r) * ld + e.c) * (esize or 2) end
  return offs
end
function Plan:load_buffer(res, offs, col0, vt, esize)
  local regs = {}
  for i = 1, #self.entries do regs[i] = res:load(offs[i], vt, col0 * (esize or 2)) end
  return regs
end

-- Stores the plan's chunks (regs from load_global) into layout L, buffer `buf`. Rounds with a
-- `valid` predicate store to `dummy` (a private LDS offset) when idle, if given, else are guarded
-- with jitkc.if_.
function Plan:store(ptr, L, buf, regs, align, dummy)
  for i, e in ipairs(self.entries) do
    local dst = L:offset(buf, e.r, e.c)
    if e.valid and dummy then
      ptr:store(jitkc.select(e.valid, dst, dummy), regs[i], align or 16)
    elseif e.valid then
      jitkc.if_(e.valid, function() ptr:store(dst, regs[i], align or 16) end)
    else
      ptr:store(dst, regs[i], align or 16)
    end
  end
end

return M
