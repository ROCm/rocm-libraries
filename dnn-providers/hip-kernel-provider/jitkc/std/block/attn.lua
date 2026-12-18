-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.block.attn: one KV-tile step of flash attention on register fragments (L4).
--
-- Status: this module shows the direction jitkc's std library is going (what is possible). It is
-- informative, not a finished effort, and no shipped kernel uses it.
--
--   local attn = jitkc.import("std.block.attn")
--   local S = jitkc.import("std.softmax").online{scale = sm_scale * LOG2E}
--   -- per KV tile: s_vals = this lane's S^T = K Q^T scores (jkl list of the 8 f32 slots of each key block),
--   -- o = jkl list of jitkc.var accumulators (O^T fragments), v = jkl list of V^T A-operand fragments
--   attn.step{atom = W, ln = ln, softmax = S, s = s_vals, o = o, v = v, masked = true, via = "perm"}
--   local fin = S:finish()          -- then scale O by fin.inv_l in the epilogue (std.epilogue)
--
-- Composition: st = S:step(scores) (std.softmax), S:rescale(o, st), P^T as the next
-- product's B operand (std.wmma acc_to_b: "perm" or "select"), O^T[j] += V^T[j] P^T (std.mma). Each
-- piece is an existing std module.
-- Layout: the gfx11 S^T layout (lane l owns query l % 16, its 8 slots are keys 2i + l / 16), so a block
-- needs atom.kind == "wmma_gfx11" (jitkc.require otherwise). gfx12 / MFMA versions need frag.convert's
-- "direct" path plus a softmax combine over their row owners: std-side work, planned.
-- Hook contract: the caller applies jitkc.prologue("s", ...) to s before the step (bias / softcap / mask).
-- Evidence: std self-test blocks.jitkc (attn.step on gfx11, which checks only that V = 0 keeps O = 0):
-- COMPILED and runs; the attention values are UNVERIFIED(hw) in tree.
-- Targets: gfx11 (WMMA). Do not use when: the KV loop needs interleaved stages (softmax(i) with mma(i+1)):
-- that is L3 (std.pipeline) and needs schedule control (R-SCHED).

local M = {}
M.VERSION = 1

function M.step(p)
  local W = p.atom
  jitkc.require(W.kind == "wmma_gfx11", "std.block.attn: the step is described for the gfx11 WMMA layout")
  local st = p.softmax:step(p.s, {masked = p.masked})
  p.softmax:rescale(p.o, st)
  local pb = W:acc_to_b(st.p, p.via or "perm", p.ln)
  for j = 1, #p.o do p.o[j]:set(W:mma(p.v[j], pb, p.o[j]:get())) end
  return st
end

return M
