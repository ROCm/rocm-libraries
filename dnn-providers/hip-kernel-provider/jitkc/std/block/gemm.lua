-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.block.gemm: a workgroup GEMM main loop over any std.mma matrix atom, split into stages (L4).
--
--   local gemm = jitkc.import("std.block.gemm")
--   local A = jitkc.import("std.mma").atom{ab = T}
--   local G = gemm.new{atom = A, bm = 128, bn = 128, bk = 32, waves_m = 2, waves_n = 2, tid = tid,
--                      a = a, lda = K, b = b, ldb = K, m0 = m0, n0 = n0, pad = 8, stages = 2}   -- top level
--   (lds = "auto" instead of pad: the target's LDS model derives each tile's pad / XOR swizzle, std.lds; fewer bank
--   conflicts, and less LDS can raise occupancy, which measured 0.69-1.80x against pad: kb/playbooks/gemm-wmma.md)
--   G:mainloop(k_begin, ktiles, {depth = 2, sched = "auto"})   -- std.pipeline.kloop over issue / commit / compute
--   G:store{ptr = c, ld = N, dtype = T, hook = "c"}           -- or G.C (a std.frag) for a custom epilogue
--
-- C (bm x bn, f32 accumulators) += A[m0.., k] * B[n0.., k]^T: A is M x K row-major, B is N x K row-major
-- (the "TN" layout every shipped GEMM uses). waves_m x waves_n waves each own a (bm/waves_m) x (bn/waves_n)
-- sub-tile of atoms. Stages (blocks are stage-split, L3 owns the order):
--   G:issue(k)          global loads of the A and B tiles at K offset k -> registers (std.copy)
--   G:commit(buf, regs) registers -> LDS buffer buf, then the LDS barrier (and one before it when stages = 1)
--   G:compute(buf)      every atom of the wave's sub-tile over the bk columns of LDS buffer buf
-- LDS: the block allocates its two layouts in new() (call it at kernel top level; G:lds_need() gives the
-- bytes for a std.lds arena plan). Barrier contract: commit ends with jitkc.barrier("lds"); compute
-- emits none; mainloop's prime commits tile 0 with its barrier.
-- Hook contract: store passes every f32 element through jitkc.epilogue(hook, v, {m = row, n = col}).
-- Schedule (mainloop opts.sched): "none" (default: no hints) | "auto" (the target's measured rule, std.target
-- facts().sched_hotloop: never, or tiles with at least that many MMA issue cycles per wave and K tile) |
-- "hotloop" (always). "hotloop" makes the steady-state body one schedule region with
-- the pattern std.sched.hotloop derives from this tile (G:hotloop(): MFMAs and fragment loads per wave, global
-- loads and LDS stores per thread, the atom's issue_cycles), unless the register guard at sched_of says the
-- pattern would not fit the register file; numerically a no-op.
-- Evidence: the test kernels tests/kernels/gemm_blocks (all matrix-core families, split-K by two passes) and
-- tests/kernels/gemm_sched (gemm_sched_mfma, gemm_sched_wmma: the schedule's ISA order and timing).
-- Targets: wmma_gfx11, wmma_gfx12, wmma_gfx1250 (COMPILED), mfma (any std.mma matrix atom); "dot" declines
-- (jitkc.require).
-- Do not use when: K is not a multiple of bk (no K tail masking), or the operands need a transform on
-- the way to LDS (issue, transform, commit by hand).

local M = {}
M.VERSION = 3

local lds_mod, copy, frag, pipeline = jitkc.import("std.lds"), jitkc.import("std.copy"), jitkc.import("std.frag"),
                                      jitkc.import("std.pipeline")
local types = jitkc.import("std.types")

local G = {}
G.__index = G

-- The two tile layouts: pad (default 8), or lds = "auto": std.lds derives each from the target's LDS model for the
-- accesses this block makes (the atom's fragment reads and the copy plan's 16-byte stores).
local function layouts(p, nt)
  local A, ST = p.atom, p.stages or 2
  if p.lds ~= "auto" then
    return lds_mod.layout{rows = p.bm, cols = p.bk, pad = p.pad or 8, buffers = ST},
           lds_mod.layout{rows = p.bn, cols = p.bk, pad = p.pad or 8, buffers = ST}
  end
  local vec = 16 // types.bytes(A.ab)
  local function one(rows)
    return lds_mod.layout{rows = rows, cols = p.bk, elem = A.ab, buffers = ST, swizzle = "auto",
                          accesses = {lds_mod.frag_access(A), lds_mod.copy_access{rows = rows, cols = p.bk, vec = vec,
                                                                                   threads = nt}}}
  end
  return one(p.bm), one(p.bn)
end

function M.lds_need(p)
  local esz = types.bytes(p.atom.ab)
  local per
  if p.lds == "auto" then
    local LA, LB = layouts(p, p.atom.wave * (p.waves_m or 1) * (p.waves_n or 1))
    per = LA.total + LB.total
  else
    per = (p.bm + p.bn) * (p.bk + (p.pad or 8)) * (p.stages or 2)
  end
  return {elem = p.atom.ab, count = per, bytes = per * esz, phase = p.phase or "main"}
end

function M.new(p)
  local A = p.atom
  jitkc.require(A.kind == "mfma" or A.kind == "wmma_gfx11" or A.kind == "wmma_gfx12" or A.kind == "wmma_gfx1250",
              "std.block.gemm: needs a matrix atom (mfma / wmma), got " .. tostring(A.kind))
  if A.lowp then error("std.block.gemm: low-precision atoms (" .. A.ab .. ") have no element type for the LDS tiles") end
  jitkc.require((A.blocks or 1) == 1, "std.block.gemm: the atom is " .. tostring(A.blocks) .. " independent blocks (4x4x4)")
  local WMn, WNn = p.waves_m or 1, p.waves_n or 1
  local BM, BN, BK = p.bm, p.bn, p.bk
  if BM % (A.m * WMn) ~= 0 or BN % (A.n * WNn) ~= 0 or BK % A.k ~= 0 then
    error("std.block.gemm: bm / bn must be multiples of atom m / n times the waves, bk of atom k")
  end
  local ST = p.stages or 2
  local NT = A.wave * WMn * WNn
  local VEC = 16 // types.bytes(A.ab)
  local g = setmetatable({atom = A, bm = BM, bn = BN, bk = BK, stages = ST, nt = NT, tm = BM // (A.m * WMn),
                          tn = BN // (A.n * WNn), m0 = p.m0, n0 = p.n0}, G)
  g.LA, g.LB = layouts(p, NT)
  if p.lds == "auto" then
    jitkc.note("std.block.gemm.lds", {a = g.LA.derived, b = g.LB.derived})
  end
  g.As, g.Bs = g.LA:alloc(A.ab), g.LB:alloc(A.ab)
  local tid = p.tid
  g.cpA = copy.plan{rows = BM, cols = BK, vec = VEC, threads = NT, tid = tid, src = p.a, ld = p.lda, lds = g.As, layout = g.LA}
  g.cpB = copy.plan{rows = BN, cols = BK, vec = VEC, threads = NT, tid = tid, src = p.b, ld = p.ldb, lds = g.Bs, layout = g.LB}
  local wave, lane = tid / A.wave, tid % A.wave
  local wm, wn = wave / WNn, wave % WNn
  g.ln = A:lanes(A.kind == "mfma" and lane or tid)
  g.fa = g.LA:frag_base(A, g.ln, wm * (g.tm * A.m))
  g.fb = g.LB:frag_base(A, g.ln, wn * (g.tn * A.n))
  g.wrow, g.wcol = wm * (g.tm * A.m), wn * (g.tn * A.n)
  g.C = frag.zero(A, "c", {tm = g.tm, tn = g.tn, ln = g.ln})
  return g
end

function G:issue(k) return {self.cpA:issue(self.m0, k), self.cpB:issue(self.n0, k)} end

function G:commit(buf, regs)
  if self.stages == 1 then jitkc.barrier("lds") end
  self.cpA:commit(buf, regs[1])
  self.cpB:commit(buf, regs[2])
  jitkc.barrier("lds")
end

function G:compute(buf)
  local A = self.atom
  for kk = 0, self.bk - 1, A.k do
    local af, bf = {}, {}
    for i = 0, self.tm - 1 do af[i] = A:operand(self.LA:load_frag(A, self.As, self.fa, buf, i * A.m, kk)) end
    for j = 0, self.tn - 1 do bf[j] = A:operand(self.LB:load_frag(A, self.Bs, self.fb, buf, j * A.n, kk)) end
    frag.mma(self.C, af, bf)
  end
end

-- One K tile's schedule (std.sched.hotloop) from this block's geometry: per wave tm x tn atoms over bk / k K
-- steps, one fragment load per atom row / column and K step, the copy plans' chunks per thread; depth (the
-- main loop's register prefetch) >= 2 means each LDS store writes registers loaded one step earlier.
function G:hotloop(depth)
  local A = self.atom
  local ksteps = self.bk // A.k
  local fbytes = types.bytes(A.frag_type)
  local function reads(n) return n * ksteps * ((fbytes + 15) // 16) end
  return jitkc.import("std.sched").hotloop{
    mma = self.tm * self.tn * ksteps, ksteps = ksteps, mma_cycles = A.issue_cycles, carried = (depth or 1) >= 2,
    ds_read = {reads(self.tm), reads(self.tn)}, read_bytes = {math.min(16, fbytes), math.min(16, fbytes)},
    vmem = {#self.cpA.entries, #self.cpB.entries}, ds_write = {#self.cpA.entries, #self.cpB.entries},
  }
end

-- The schedule mode of opts.sched: nil when the main loop gets no hints.
local function sched_of(self, opts)
  local mode = (opts and opts.sched) or "none"
  if mode == "none" then return nil end
  if mode == "auto" then
    -- the target's measured rule: never (false), or from this many MMA issue cycles per wave and K tile
    local min = jitkc.import("std.target").facts().sched_hotloop
    if min == false then return nil end
    local A = self.atom
    if (A.issue_cycles or 0) * self.tm * self.tn * (self.bk // A.k) < min then return nil end
  elseif mode ~= "hotloop" then
    error("std.block.gemm: sched must be \"none\", \"auto\" or \"hotloop\", got " .. tostring(mode))
  end
  local depth = (opts and opts.depth) or 1
  -- Register guard: the pattern keeps two K steps of fragments and the global loads in flight live at once. When
  -- accumulators + 2 steps of fragments + the load registers (x2 when carried) + 48 for addresses and temporaries
  -- reach the lane's register file (256 VGPRs wave32, 512 VGPRs + AGPRs CDNA), the loop gets no hints. Measured:
  -- gfx1151 128 x 64 x 64 (estimate 304) spilled 90 VGPRs with the pattern and ran 2.0-2.5x slower than none;
  -- gfx1201 128 x 64 x 64 (estimate 256) spilled 7 (VERIFIED(compiler)).
  local A = self.atom
  local fbytes = types.bytes(A.frag_type)
  local chunks = #self.cpA.entries + #self.cpB.entries
  local need = self.tm * self.tn * A.acc_slots + 2 * (self.tm + self.tn) * (fbytes // 4)
               + (depth >= 2 and 2 or 1) * chunks * 4 + 48
  if need >= (A.wave == 64 and 512 or 256) then
    jitkc.note("std.sched.hotloop", {form = "off", registers = need})
    return nil
  end
  local H = self:hotloop(depth)
  jitkc.note("std.sched.hotloop", {form = H.form, registers = need, pattern = H.pattern})
  return H
end

-- ktiles (device) tiles of bk starting at element k_begin; opts.depth = register prefetch (std.pipeline.kloop;
-- ktiles must be a multiple of depth and >= depth: put it in the descriptor's applicability); opts.sched (header).
function G:mainloop(k_begin, ktiles, opts)
  local ST = self.stages
  pipeline.kloop{
    tiles = ktiles, depth = (opts and opts.depth) or 1, schedule = sched_of(self, opts),
    load = function(t) return self:issue(k_begin + t * self.bk) end,
    compute = function(t) self:compute(ST == 1 and 0 or t % ST) end,
    commit = function(t, regs) self:commit(ST == 1 and 0 or t % ST, regs) end,
  }
end

-- Element-wise epilogue: rows m0 + wave row + tile row, columns likewise; f32 through the hook, then dtype.
function G:store(p)
  frag.store(self.C, {ptr = p.ptr, ld = p.ld, row0 = self.m0 + self.wrow, col0 = self.n0 + self.wcol, dtype = p.dtype,
                      hook = p.hook, coords = p.coords, valid = p.valid})
end

return M
