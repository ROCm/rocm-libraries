-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.copy: cooperative global -> LDS tile copies, split into stages (issue / commit) so a pipeline
-- can put other work between them (L1).
--
--   local copy = jitkc.import("std.copy")
--   local LA = jitkc.import("std.lds").layout{rows = BM, cols = BK, pad = 8, buffers = 2}
--   local As = LA:alloc("f16")
--   local cpA = copy.plan{rows = BM, cols = BK, vec = 8, threads = NT, tid = tid,
--                         src = a, ld = K, lds = As, layout = LA}           -- mode "regs" (default)
--   local regs = cpA:issue(m0, k0)        -- global loads of this thread's chunks -> registers
--   ...                                   -- compute on the other buffer
--   cpA:commit(buf, regs)                 -- registers -> LDS buffer `buf` (caller owns the barrier)
--
--   -- CDNA buffer -> LDS DMA: no registers, the data lands asynchronously; a barrier (vmcnt) publishes it
--   local cpB = copy.plan{rows = BN, cols = BK, vec = 2, threads = NT, tid = tid, mode = "dma",
--                         rsrc = jitkc.import("std.buffer").resource(b, N * K * 2), ld = K, esize = 2,
--                         lds = Bs, layout = LB}
--   cpB:issue(n0, k0, buf)                -- buffer_load_dword ... lds per chunk (commit is a no-op)
--
-- Plan: the rows x cols tile is cut into `vec`-element chunks; chunk i = tid + n * threads covers row
-- i / (cols / vec), columns (i % (cols / vec)) * vec .. + vec - 1 (std.lds copy_plan; plan.entries).
-- Sources: `src` (a global pointer: ptr:load, 16-byte aligned by default) or `rsrc` (a std.buffer
-- resource: out-of-range chunks read 0; the column origin goes to the scalar offset when `soff` = true).
-- Modes:
--   "regs"  issue = loads to registers, commit = LDS stores through layout:offset (pad / swizzle allowed).
--   "dma"   issue = buffer_load ... lds (CDNA only, jitkc.require elsewhere). The hardware writes lane l's
--           bytes at a wave-uniform base + l * (vec * esize), so the destination must be lane-contiguous:
--           an unpadded, unswizzled layout whose chunks follow the thread order (checked at compile time).
--           vec * esize must be a DMA size of the target (4 B on gfx942, 4 / 12 / 16 B on gfx950).
--   "async" global -> LDS without a resource (llvm.amdgcn.global.load.lds: global_load_lds_dword[x3/x4]):
--           as "dma" but from `src` (a global pointer; each lane's own address), so no resource and no
--           out-of-range zero fill: invalid chunks (plan.entries[i].valid) are skipped. Sizes:
--           target facts global_load_lds_sizes (1 / 2 / 4 B on CDNA, + 12 / 16 on gfx950).
-- Cache policy (plan option `policy`, std.buffer's names "default" | "stream" | "coherent"; bits: std.target
-- cache_policy): "async" sets it on each global -> LDS load; "dma" and "regs" from `rsrc` pass it to the resource's
-- loads (without it they keep the resource's own policy); "regs" from `src` takes only "default" (a global pointer
-- load has no policy operand: use an rsrc, or p:load's md = "nontemporal" for streaming).
-- Barrier contract: neither stage emits a barrier. "regs": commit's stores are visible after the caller's
-- jitkc.barrier("lds"). "dma" / "async": a wait on the vector-memory counter publishes them (jitkc.barrier(),
-- jitkc.barrier("lds") on CDNA, or jitkc.wait{vm = 0} + jitkc.barrier("lds_nowait")); jitkc.barrier("lds_nowait")
-- alone leaves them in flight (the prefetch of the next tile across a compute barrier).
-- Targets: "regs" all (VERIFIED(hw) gfx1151, gfx942, gfx950 through the GEMM kernels std was extracted from,
-- since removed; in tree: tests/kernels/gemm_blocks and gemm_sched through std.block.gemm); "dma" CDNA
-- (COMPILED; the same intrinsic is VERIFIED(hw) in flydsl_sdpa_cdna);
-- "async" CDNA (VERIFIED(hw) gfx942 / gfx950 by tests/std/selftest/buffer.jitkc).
-- Do not use when: the tile needs a transform on the way (convert, transpose): issue, transform the
-- registers, then commit.

local M = {}
M.VERSION = 3

local lds_mod = jitkc.import("std.lds")

local Plan = {}
Plan.__index = Plan

function M.plan(p)
  local mode = p.mode or "regs"
  if mode ~= "regs" and mode ~= "dma" and mode ~= "async" then
    error("std.copy.plan: mode must be \"regs\", \"dma\" or \"async\"")
  end
  if not (p.src or p.rsrc) then error("std.copy.plan: pass src (a global pointer) or rsrc (a std.buffer resource)") end
  local base = lds_mod.copy_plan{rows = p.rows, cols = p.cols, vec = p.vec, threads = p.threads, tid = p.tid}
  local cp = setmetatable({mode = mode, vec = p.vec, entries = base.entries, base = base, src = p.src, rsrc = p.rsrc,
                           ld = p.ld, esize = p.esize or 2, lds = p.lds, layout = p.layout, align = p.align or 16,
                           soff = p.soff, threads = p.threads, tid = p.tid, rows = p.rows, cols = p.cols,
                           policy = p.policy}, Plan)
  if p.policy ~= nil then
    if not jitkc.import("std.target").facts().cache_policy[p.policy] then
      error("std.copy.plan: unknown cache policy '" .. tostring(p.policy) .. "' (default, stream, coherent)")
    end
    if mode == "regs" and not p.rsrc and p.policy ~= "default" then
      error("std.copy.plan: a cache policy on mode \"regs\" needs an rsrc (a global pointer load has no policy operand)")
    end
  end
  if mode == "async" then
    local F = jitkc.import("std.target").facts()
    jitkc.require(#F.global_load_lds_sizes > 0, "std.copy: mode \"async\" (global -> LDS) is CDNA-only")
    if not p.src then error("std.copy.plan: mode \"async\" reads through a global pointer (src)") end
    local L = p.layout
    if L and (L.pad ~= 0 or L.swizzle) then
      error("std.copy.plan: mode \"async\" writes lane-contiguous LDS: the layout must have no pad and no swizzle")
    end
    local bytes = p.vec * cp.esize
    local ok = false
    for _, s in ipairs(F.global_load_lds_sizes) do ok = ok or s == bytes end
    jitkc.require(ok, "std.copy: a " .. bytes .. "-byte chunk is not a global -> LDS size on " .. target.name)
    if p.threads % F.wave ~= 0 then error("std.copy.plan: mode \"async\" needs whole waves (threads % wave_size == 0)") end
  end
  if mode == "dma" then
    local F = jitkc.import("std.target").facts()
    jitkc.require(F.has_buffer_load_lds, "std.copy: mode \"dma\" (buffer -> LDS) is CDNA-only")
    if not p.rsrc then error("std.copy.plan: mode \"dma\" reads through a std.buffer resource (rsrc)") end
    local L = p.layout
    if L and (L.pad ~= 0 or L.swizzle) then
      error("std.copy.plan: mode \"dma\" writes lane-contiguous LDS: the layout must have no pad and no swizzle")
    end
    local bytes = p.vec * cp.esize
    local ok = false
    for _, s in ipairs(F.buffer_load_lds_sizes) do ok = ok or s == bytes end
    jitkc.require(ok, "std.copy: a " .. bytes .. "-byte DMA chunk is not a buffer -> LDS size on " .. target.name)
    if p.threads % F.wave ~= 0 then error("std.copy.plan: mode \"dma\" needs whole waves (threads % wave_size == 0)") end
  end
  return cp
end

-- Stage 1. "regs": returns this thread's chunks (jkl list of vec<T, vec>) of the tile at (row0, col0).
-- "dma": writes LDS buffer `buf` directly and returns nil.
function Plan:issue(row0, col0, buf)
  if self.mode == "async" then
    local bytes = self.vec * self.esize
    local wave = jitkc.import("std.target").facts().wave
    local lane0 = self.tid - self.tid % wave
    for n, e in ipairs(self.entries) do
      local c0 = lane0 + (n - 1) * self.threads
      local cpr = self.cols // self.vec
      local first = self.layout:offset(buf or 0, c0 / cpr, (c0 % cpr) * self.vec)
      local dst = self.lds:at(jitkc.import("std.shuffle").readfirstlane(first))
      local g = self.src:at((row0 + e.r) * self.ld + col0 + e.c)
      local aux = 0
      if self.policy and self.policy ~= "default" then
        aux = jitkc.import("std.target").facts().cache_policy[self.policy].load
      end
      local function go() jitkc.intrinsic("llvm.amdgcn.global.load.lds", "void", g, dst, bytes, 0, aux) end
      if e.valid then jitkc.if_(e.valid, go) else go() end
    end
    return nil
  end
  if self.mode == "dma" then
    local bytes = self.vec * self.esize
    local wave = jitkc.import("std.target").facts().wave
    local lane0 = self.tid - self.tid % wave        -- first thread of this wave
    for n, e in ipairs(self.entries) do
      -- this wave's first chunk of round n lands at the layout offset of (row, col) of chunk lane0 + (n-1) threads
      local c0 = lane0 + (n - 1) * self.threads
      local cpr = self.cols // self.vec
      local first = self.layout:offset(buf or 0, c0 / cpr, (c0 % cpr) * self.vec)
      local dst = self.lds:at(jitkc.import("std.shuffle").readfirstlane(first))
      local off = ((row0 + e.r) * self.ld + col0 + e.c) * self.esize
      if e.valid then off = jitkc.import("std.buffer").masked(off, e.valid) end
      self.rsrc:load_lds(dst, bytes, off, nil, self.policy and {policy = self.policy} or nil)
    end
    return nil
  end
  local vt = "vec<" .. self:lds_type() .. "," .. self.vec .. ">"
  if self.rsrc then
    local offs = self.base:buffer_offsets(row0, self.ld, self.esize)
    if self.policy then
      -- as std.lds Plan:load_buffer, with the plan's policy on each load
      local regs, o = {}, {policy = self.policy}
      for i = 1, #self.entries do regs[i] = self.rsrc:load(offs[i], vt, col0 * self.esize, o) end
      return regs
    end
    return self.base:load_buffer(self.rsrc, offs, col0, vt, self.esize)
  end
  return self.base:load_global(self.src, row0, self.ld, col0, vt, self.align)
end

-- Element type of the destination (or source) pointer: "ptr<f16,lds>" -> "f16".
function Plan:lds_type()
  local t = (self.lds or self.src):type()
  for i = 5, #t do
    if t:sub(i, i) == "," then return t:sub(5, i - 1) end
  end
end

-- Stage 2. "regs": stores the chunks into LDS buffer `buf` of the layout (rounds with a `valid`
-- predicate store to `dummy` when idle, if given, else are guarded). "dma": nothing to do.
function Plan:commit(buf, regs, dummy)
  if self.mode == "dma" or self.mode == "async" then return end
  self.base:store(self.lds, self.layout, buf, regs, self.align, dummy)
end

return M
