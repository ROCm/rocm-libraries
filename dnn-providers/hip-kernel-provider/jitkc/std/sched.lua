-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.sched: scheduling hints and waits with named masks instead of magic numbers (L3).
--
--   local sched = jitkc.import("std.sched")
--   sched.fence()                                  -- llvm.amdgcn.sched.barrier(0): the machine scheduler moves
--                                                     nothing across it; instruction selection still can (pitfalls 32)
--   sched.group(sched.MASK.mfma, 1, 0)             -- sched_group_barrier: 1 MFMA in sync group 0
--   sched.pattern({{"mfma", 1}, {"ds_read", 2}}, 4)  -- 4 x (1 MFMA, 2 DS reads), one sync group
--   local r = sched.region({{"ds_read", 2}, {"mfma", 1}}, function() return G:compute(buf) end, {reps = 4})
--   sched.iglp(0)                                  -- llvm.amdgcn.iglp.opt(0)
--   sched.prio(2)                                  -- s_setprio 2
--   sched.wait_vm(0)                               -- vector-memory counter 0 (jitkc.wait, every generation)
--
-- Masks (llvm.amdgcn.sched.group.barrier / sched.barrier, AMDGPU docs): none 0, alu 1, valu 2, salu 4,
-- mfma 8 (also WMMA), vmem 16, vmem_read 32, vmem_write 64, ds 128, ds_read 256, ds_write 512, trans 1024.
-- These are compile-time hints: the backend may emit no instruction (judge them by the ISA order;
-- kb/gpu/gfx950.md), and LLVM's scheduler may still move other code. A sched.barrier mask names what
-- MAY cross it (0 = nothing).
-- region(pattern, fn, opts): a schedule region (jitkc.schedule): fn's straight-line code, then the pattern's
-- sched_group_barriers with the region's own sync id (opts: reps, sync, fence). Prefer it to pattern():
-- the compiler checks the region is one basic block and never shares a sync id between regions.
-- Waits: wait_vm(n) / wait_lgkm(n) / wait_all() are jitkc.wait in the target generation's encoding (gfx9
-- s_waitcnt vmcnt[3:0]+[15:14] / expcnt[6:4] / lgkmcnt[11:8]; gfx10/11 layouts; gfx12 split counters);
-- on CDNA they emit the same immediate as the hand-spelled encoding std 1.0 used.
-- Targets: all. VERIFIED by the shipped kernels that spell the same calls (gemm_mfma, gemm_wmma_lds,
-- conv_fwd_igemm_wmma, flydsl_sdpa_cdna); region by tests/std/selftest/lang.jitkc.
-- Do not use when: a correctness ordering is needed (fences order memory, not these): use jitkc.barrier.

local M = {}
M.VERSION = 2

M.MASK = {none = 0, alu = 1, valu = 2, salu = 4, mfma = 8, wmma = 8, vmem = 16, vmem_read = 32, vmem_write = 64,
          ds = 128, ds_read = 256, ds_write = 512, trans = 1024}

function M.fence(mask) jitkc.intrinsic("llvm.amdgcn.sched.barrier", "void", mask or 0) end

function M.group(mask, size, sync)
  if type(mask) == "string" then mask = M.MASK[mask] or error("std.sched.group: unknown mask '" .. mask .. "'") end
  jitkc.intrinsic("llvm.amdgcn.sched.group.barrier", "void", mask, size, sync or 0)
end

-- `reps` repetitions of the list of {mask name, count} groups, all in sync group `sync`.
function M.pattern(groups, reps, sync)
  for _ = 1, reps or 1 do
    for _, g in ipairs(groups) do M.group(g[1], g[2], sync) end
  end
end

function M.iglp(n) jitkc.intrinsic("llvm.amdgcn.iglp.opt", "void", n) end
-- s_setprio takes an i16 immediate (0..3); jitkc.setprio types and range-checks it (LLVM 24 rejects an i32).
function M.prio(n) jitkc.setprio(n) end

-- One schedule region (jitkc.schedule): returns fn's results.
function M.region(groups, fn, opts) return jitkc.schedule(groups, fn, opts) end

function M.wait_vm(n) jitkc.wait{vm = n or 0} end
function M.wait_lgkm(n) jitkc.wait{lgkm = n or 0} end
function M.wait_all() jitkc.wait{vm = 0, lgkm = 0, exp = 0} end

return M
