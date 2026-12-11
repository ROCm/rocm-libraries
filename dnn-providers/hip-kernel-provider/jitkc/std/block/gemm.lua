-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.block.gemm: a workgroup GEMM main loop over any std.mma matrix atom, split into stages (L4).
--
--   local gemm = jitkc.import("std.block.gemm")
--   local A = jitkc.import("std.mma").atom{ab = T}
--   local G = gemm.new{atom = A, bm = 128, bn = 128, bk = 32, waves_m = 2, waves_n = 2, tid = tid,
--                      a = a, lda = K, b = b, ldb = K, m0 = m0, n0 = n0, pad = 8, stages = 2}   -- top level
--   G:mainloop(k_begin, ktiles, {depth = 2})   -- std.pipeline.kloop over issue / commit / compute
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
-- Evidence: the test kernel tests/kernels/gemm_blocks (all matrix-core families, split-K by two passes).
-- Targets: wmma_gfx11, wmma_gfx12, wmma_gfx1250 (COMPILED), mfma (any std.mma matrix atom); "dot" declines
-- (jitkc.require). Parity with tuned kernels needs schedule control (R-SCHED): this block is the portable,
-- correct form; gemm_mfma / gemm_wmma_lds keep their hand-scheduled loops.
-- Do not use when: K is not a multiple of bk (no K tail masking), or the operands need a transform on
-- the way to LDS (issue, transform, commit by hand).

local M = {}
M.VERSION = 1

local lds_mod, copy, frag, pipeline = jitkc.import("std.lds"), jitkc.import("std.copy"), jitkc.import("std.frag"),
                                      jitkc.import("std.pipeline")
local types = jitkc.import("std.types")

local G = {}
G.__index = G

function M.lds_need(p)
  local esz = types.bytes(p.atom.ab)
  local per = (p.bm + p.bn) * (p.bk + (p.pad or 8)) * (p.stages or 2)
  return {elem = p.atom.ab, count = per, bytes = per * esz, phase = p.phase or "main"}
end

function M.new(p)
  local A = p.atom
  jitkc.require(A.kind == "mfma" or A.kind == "wmma_gfx11" or A.kind == "wmma_gfx12" or A.kind == "wmma_gfx1250",
              "std.block.gemm: needs a matrix atom (mfma / wmma), got " .. tostring(A.kind))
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
  g.LA = lds_mod.layout{rows = BM, cols = BK, pad = p.pad or 8, buffers = ST}
  g.LB = lds_mod.layout{rows = BN, cols = BK, pad = p.pad or 8, buffers = ST}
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
    for i = 0, self.tm - 1 do af[i] = A:operand(A:load(self.As, self.LA:frag_at(self.fa, buf, i * A.m, kk))) end
    for j = 0, self.tn - 1 do bf[j] = A:operand(A:load(self.Bs, self.LB:frag_at(self.fb, buf, j * A.n, kk))) end
    frag.mma(self.C, af, bf)
  end
end

-- ktiles (device) tiles of bk starting at element k_begin; opts.depth = register prefetch (std.pipeline.kloop;
-- ktiles must be a multiple of depth and >= depth: put it in the descriptor's applicability).
function G:mainloop(k_begin, ktiles, opts)
  local ST = self.stages
  pipeline.kloop{
    tiles = ktiles, depth = (opts and opts.depth) or 1,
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
