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
--   local H = sched.hotloop{mma = 16, ksteps = 4, mma_cycles = 32, ds_read = {8, 8}, read_bytes = {8, 8},
--                           vmem = {2, 2}, ds_write = {2, 2}, carried = true}   -- one K tile's counts
--   jitkc.schedule(H.pattern, function() ... end, {fence = H.fence})   -- or std.pipeline.kloop{schedule = H}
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
-- Hot-loop schedule (hotloop): the sched_group_barrier pattern of one K tile of a GEMM main loop, derived
-- from the tile's instruction counts and the atom's issue cycles; no per-kernel numbers. After rocKE
-- helpers/schedule.py (HotLoopInstList, emit_hotloop_v3, emit_wmma_compute_schedule), itself a port of CK's
-- BlockwiseGemmXdlops_pipeline_hotloop_inst and comp_v3 HotLoopScheduler (blkgemmpipe_scheduler.hpp,
-- blockwise_gemm_pipeline_xdlops_v3.hpp). Inputs (per wave, one K tile of `ksteps` atom K steps):
--   mma          matrix instructions                     mma_cycles  the atom's issue_cycles (nil: WMMA)
--   ds_read      {A, B} fragment loads, as the code issues them; read_bytes {A, B} bytes per load
--   vmem         {A, B} global loads per thread           ds_write    {A, B} LDS stores per thread
--   carried      true when the tile's LDS stores write registers loaded one step earlier (register
--                prefetch depth >= 2), false when they write this body's own loads
-- Derived (CK v3 quantities): loads under 16 bytes pair into ds_read2 (count halved); a 16-byte (or paired)
-- read issues in 8 cycles, else 4; ds_reads per MFMA shadow rate = (mma_cycles - 4 + 2c - 1) // 2c (at least
-- 1; WMMA: the step's reads spread over its WMMAs). Pattern: step 0's fragment reads, then every MFMA in
-- order, each followed by `rate` reads of the next K step's fragments (the step's last MFMA takes the rest),
-- the global loads spread over the first K step's MFMAs (early, so each has the rest of the body to arrive before
-- its store waits on it), and the LDS stores either after all of the step's global loads are issued (carried) or
-- after the last MFMAs (not carried: the stores wait on this body's loads). Two departures from CK v3:
-- - CK's MFMAs consume fragments read in the previous iteration; a block that reads and consumes a tile's
--   fragments in one body cannot issue MFMAs before their reads, so the reads lead each K step here;
-- - CK stores a step's registers before the loads that refill them (fewer live registers). Its store must then
--   wait for every load in flight (s_wait_loadcnt 1-2), so no load overlaps that wait; storing after the new
--   loads waits only for the previous step's (loadcnt 6-11 as without hints). gfx1201, 128 x 64 x 32 at 8192^3:
--   the CK order ran 0.63x of no hints, VERIFIED(timing, ISA).
-- Returns {form ("carried" | "inline"), pattern (jitkc.schedule groups), fence, counts}.
-- Targets: all. VERIFIED by the shipped kernels that spell the same calls (conv_fwd_igemm_wmma,
-- flydsl_sdpa_cdna) and by tests/kernels/gemm_sched (hotloop: tests/test_gemm_sched.cpp); region by
-- tests/std/selftest/lang.jitkc.
-- Do not use when: a correctness ordering is needed (fences order memory, not these): use jitkc.barrier.

local M = {}
M.VERSION = 3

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

-- ---- hot-loop schedule from tile geometry ----------------------------------------------------

-- Issue cycles of one ds_read (CK v3): a 16-byte read 8, a narrower one 4.
function M.ds_read_cycles(bytes) return bytes >= 16 and 8 or 4 end

local function pair(t, who)
  if type(t) ~= "table" or type(t[1]) ~= "number" or type(t[2]) ~= "number" then
    error("std.sched.hotloop: " .. who .. " must be {A, B} (jkl integers)")
  end
  return t[1], t[2]
end

-- The instruction counts of one K tile (see the header).
function M.hotloop_counts(p)
  local ks = p.ksteps or 1
  if type(p.mma) ~= "number" or p.mma < ks or p.mma % ks ~= 0 then
    error("std.sched.hotloop: mma must be a positive multiple of ksteps")
  end
  local L = {mma = p.mma, ksteps = ks, mma_cycles = p.mma_cycles, carried = p.carried or false}
  local ra, rb = pair(p.ds_read, "ds_read")
  local ba, bb = pair(p.read_bytes, "read_bytes")
  L.vmem_a, L.vmem_b = pair(p.vmem, "vmem")
  L.dsw_a, L.dsw_b = pair(p.ds_write, "ds_write")
  -- narrower than 16 bytes: two loads pair into one ds_read2 (CK's halving). LLVM pairs a row's fragments of two
  -- consecutive K steps (gfx942, 16x16x16 bf16: offset0:160 offset1:164, 32 bytes apart), so one read2 serves two
  -- steps: the reads come in units of two K steps, all needed by the unit's first (VERIFIED(compiler))
  local paired = ba < 16 or bb < 16
  L.dsr = (ba >= 16 and ra or ra // 2) + (bb >= 16 and rb or rb // 2)
  L.dsr_cycles = M.ds_read_cycles(math.min(ba >= 16 and ba or 2 * ba, bb >= 16 and bb or 2 * bb))
  L.unit = (paired and ks % 2 == 0) and 2 or 1
  L.steps = ks // L.unit
  L.dsr_step = (L.dsr + L.steps - 1) // L.steps
  local per = p.mma // L.steps
  if p.mma_cycles then
    -- ds_reads that fit in one MFMA's shadow (CK v3: (mfma_cycle - 4 + 2c - 1) // 2c), at least 1
    local c = L.dsr_cycles
    L.rate = math.max(1, (p.mma_cycles - 4 + 2 * c - 1) // (2 * c))
  else
    L.rate = (L.dsr_step + per - 1) // per            -- WMMA: the step's reads spread over its WMMAs
  end
  return L
end

-- sched.hotloop{mma, ksteps, mma_cycles, ds_read, read_bytes, vmem, ds_write, carried}:
-- {form, pattern, fence = false, counts}.
function M.hotloop(p)
  local L = M.hotloop_counts(p)
  local pattern = {}
  local mname = p.mma_cycles and "mfma" or "wmma"
  local function g(name, n)
    if n <= 0 then return end
    local last = pattern[#pattern]
    if last and last[1] == name then last[2] = last[2] + n else pattern[#pattern + 1] = {name, n} end
  end
  local per = L.mma // L.steps
  local V = L.vmem_a + L.vmem_b
  local W = L.dsw_a + L.dsw_b
  -- MFMA index -> the global loads after it: spread over the first K step's MFMAs, so each load has the rest of
  -- the body (and, carried, the next step) to arrive before its store waits on it
  local vm = {}
  for i = 0, V - 1 do
    local at = (i * per) // V
    vm[at] = (vm[at] or 0) + 1
  end
  -- carried: the stores (of registers loaded one step earlier: long arrived) right after the step's loads, spread
  -- over the next half step of MFMAs; not carried: after the last W MFMAs
  local wr = {}
  if L.carried then
    local last = V > 0 and ((V - 1) * per) // V or 0          -- the MFMA after which the last load goes
    local span = math.max(1, per // 2)
    for i = 0, W - 1 do
      local at = math.min(L.mma - 1, last + 1 + (i * span) // W)
      wr[at] = (wr[at] or 0) + 1
    end
  end
  g("ds_read", L.dsr_step)
  local done_reads = L.dsr_step
  for t = 0, L.mma - 1 do
    local s = t // per
    g(mname, 1)
    if s < L.steps - 1 then
      -- the next K step's fragments, `rate` per MFMA of this step
      local want = math.min(L.dsr, (s + 2) * L.dsr_step)
      local n = math.min(L.rate, want - done_reads)
      if t % per == per - 1 then n = want - done_reads end   -- the step's last MFMA takes the remainder
      g("ds_read", n)
      done_reads = done_reads + n
    end
    g("vmem_read", vm[t] or 0)
    if L.carried then g("ds_write", wr[t] or 0)
    elseif t >= L.mma - W then g("ds_write", 1) end
  end
  return {form = L.carried and "carried" or "inline", pattern = pattern, fence = true, counts = L}
end

function M.wait_vm(n) jitkc.wait{vm = n or 0} end
function M.wait_lgkm(n) jitkc.wait{lgkm = n or 0} end
function M.wait_all() jitkc.wait{vm = 0, lgkm = 0, exp = 0} end

return M
