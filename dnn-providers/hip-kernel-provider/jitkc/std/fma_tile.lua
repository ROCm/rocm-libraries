-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.fma_tile: a thread's VALU register-tile GEMM (f32 FMAs) in the issue order RDNA and CDNA want (L2).
--
--   local ft = jitkc.import("std.fma_tile")
--   local P = ft.plan{tm = 8, tn = 8, kv = 4}       -- 8 x 8 outputs a thread, 4 reduction elements a step
--   local acc = P:zero()                             -- P.n accumulators (f32, or vec<f32,2> when packed), slots 1 .. P.n
--   -- one step: a[i] (i = 0 .. tm-1) and b[j] (j = 0 .. tn-1) hold kv reduction elements each, as a vec<T,kv>
--   -- (one LDS read) or a jkl array indexed 0 .. kv-1; T = f32, f16 or bf16 (widened to f32 here)
--   acc = P:step(acc, a, b)                          -- out(i, j) += a[i][e] * b[j][e] for e = 0 .. kv-1, in order
--   local v = P:get(acc, i, j)                       -- one output (f32)
--   -- in a loop: jitkc.for_(lo, hi, step, P:zero(), function(k, ...) ... return table.unpack(P:step({...}, a, b)) end)
--   -- or one jitkc.var per slot (acc[s]:get() / :set()), created where the kernel creates its loop state
--
-- Arithmetic: each output takes its reduction elements in order, one fused multiply-add (one rounding) per product:
-- the bits of a per-output loop in reduction order, on every target, packed or not, whatever the issue order.
-- Issue order (one step): the accumulators split into groups of `group` (slots in row-major order of (i, j));
-- group g takes element e in round g + e, and a round interleaves its groups one FMA at a time (a skewed outer
-- product). So two neighbouring FMAs never update the same accumulator, an accumulator's next update comes about
-- `group` FMAs later (no dependency stall: `s_delay_alu`), and outside a step's first and last round two
-- neighbouring FMAs belong to different reduction elements.
-- Why the elements alternate (RDNA dual issue, kb/gpu/rdna-common.md §VOPD): a v_dual_fmac_f32 pair needs its two
-- src0 operands in different VGPR banks (register mod 4), its two src1 operands likewise, and one even and one odd
-- destination (VERIFIED(assembler) gfx11, gfx12). A fragment read as one vector load sits in consecutive registers
-- from a multiple of 4, so element e of every fragment is in bank e mod 4: FMAs of one element never pair, FMAs of
-- two elements do. LLVM forms the pairs after register allocation from neighbouring instructions; given a whole
-- step as one block, the scheduler regroups the FMAs by element and the pairs are lost, so on targets with VOPD
-- (wave32 gfx11, gfx12) a scheduling barrier every `group` FMAs holds the order (`pin`).
-- Measured (compiler, LLVM 24; tests/kernels/valu_gemm, 8 x 8 a thread, bk 16, f32; the per-output reduction order
-- with one fence a step in brackets): FMAs paired gfx1201 91% (56%), gfx1151 85% (35%); s_delay_alu a loop
-- 6 (152) and 8 (80); 138 VGPRs (118: the held order keeps every fragment of the step live). gfx942: 512
-- v_pk_fma_f32 for 1024 FMAs plus 128 v_mov building the B pairs, 652 VALU against 1036.
-- 16-bit operands: widened once, at their first use. Without packed f32 the widened value goes through
-- jitkc.opaque, or LLVM folds the conversion into every FMA (v_fma_mix_f32: a VOP3P that never pairs and keeps the
-- 16-bit source live). f16 without packed f32 (`f16` "auto") keeps the per-output order instead, with the conversions
-- folded into v_fma_mix_f32: the widened tile order ran 0.88x (gfx1151) and 0.89x (gfx1201) of it on valu_gemm
-- 4096^3 though it issued fewer instructions (982 against 1128 a loop) at the same occupancy (VERIFIED(timing)).
-- Measured (timing, valu_gemm 4096^3, per-output time / tile time): f32 gfx1201 1.23, gfx1151 1.05, gfx942 1.08;
-- f16 gfx942 1.25 (packed).
-- Options of plan{...}:
--   tm, tn     outputs a thread (rows, columns); jkl integers >= 1
--   kv         reduction elements a step (default 1)
--   group      accumulators a skew group (default 8; at most the accumulator count). Smaller leaves fewer unpaired
--              FMAs at a step's ends (2 x group of the step's FMAs) but brings an accumulator's next update closer:
--              gfx1201 8 x 8, group 4: 93% paired, 26 s_delay_alu; 8: 91%, 6; 16: 85%, 6
--   pin        "auto" (default: on VOPD targets, unpacked) | true | false: a scheduling barrier every `group` FMAs
--   fence      "step" (default): llvm.amdgcn.sched.barrier(0) after the step, so the scheduler cannot hoist a later
--              step's operand reads over it (registers: a fenceless 64 x 64 f32 fma tile took 238-271 VGPRs on
--              gfx942, src/engines/jitkc/conv/gemm/NOTES.md); "none": the caller fences
--   f16        "auto" (default): f16 operands on a target without packed f32 run the per-output order (above);
--              "tile": the tile order there too
--   pack       "auto" (default): on targets with packed f32 (target.has_packed_fp32: gfx90a, gfx942, gfx950, gfx1250)
--              and an even tn, column pairs (i, j), (i, j + 1) are one std.math.fma2 (v_pk_fma_f32): the B pair is
--              built once per (pair, element) and serves the tm rows, the A operand is a splat. "none": scalar
--              FMAs. "fma2": pairs on every target (two scalar FMAs where packed f32 is absent)
-- Targets: all. COMPILED gfx1151, gfx1201, gfx942 (tests/kernels/valu_gemm, ISA rules in valu_gemm.test.json);
-- hardware: tests/kernels/valu_gemm/valu_gemm.cases.json (jitkc-tools run against the CPU reference).
-- Do not use when: the type has a matrix core on the target (std.block.gemm), or the products may be fused
-- further (dot2 forms change the rounding).

local M = {}
M.VERSION = 1

local math_ = jitkc.import("std.math")
local types = jitkc.import("std.types")

-- VOPD dual issue (v_dual_*): wave32 gfx11, gfx12 (and gfx1250)
local VOPD = target.wave_size == 32 and target.gfx_major >= 11

local function int(v, who)
  if type(v) ~= "number" or v ~= math.floor(v) or v < 1 then
    error("std.fma_tile.plan: " .. who .. " must be a jkl integer >= 1")
  end
  return v
end

local Plan = {}
Plan.__index = Plan

-- The issue order of one step: a list of {slot, element} (see the header).
local function sequence(n, kv, g)
  local seq = {}
  local G = (n + g - 1) // g
  for r = 0, G + kv - 2 do
    -- active groups gi = r - e, ascending; position t of group gi is slot gi * g + (t + gi) mod g, so neighbouring
    -- groups' FMAs are g + 1 slots apart (one even, one odd destination when slots sit in consecutive registers)
    local active = {}
    for gi = math.max(0, r - kv + 1), math.min(G - 1, r) do active[#active + 1] = gi end
    for t = 0, g - 1 do
      for _, gi in ipairs(active) do
        local size = math.min(g, n - gi * g)
        local s = (t + gi) % g
        if s < size then seq[#seq + 1] = {gi * g + s + 1, r - gi} end
      end
    end
  end
  return seq
end

function M.plan(p)
  local P = setmetatable({}, Plan)
  P.tm, P.tn = int(p.tm, "tm"), int(p.tn, "tn")
  P.kv = int(p.kv or 1, "kv")
  local pack = p.pack or "auto"
  if pack == "auto" then
    P.packed = target.has_packed_fp32 and P.tn % 2 == 0
  elseif pack == "fma2" then
    if P.tn % 2 ~= 0 then error("std.fma_tile.plan: pack \"fma2\" needs an even tn") end
    P.packed = true
  elseif pack == "none" then
    P.packed = false
  else
    error("std.fma_tile.plan: pack must be \"auto\", \"none\" or \"fma2\"")
  end
  P.fence = p.fence or "step"
  if P.fence ~= "step" and P.fence ~= "none" then error("std.fma_tile.plan: fence must be \"step\" or \"none\"") end
  P.w = P.packed and 2 or 1                      -- columns a slot
  P.n = P.tm * (P.tn // P.w)
  P.group = math.min(P.n, p.group and int(p.group, "group") or 8)
  P.seq = sequence(P.n, P.kv, P.group)
  P.f16 = p.f16 or "auto"
  if P.f16 ~= "auto" and P.f16 ~= "tile" then error("std.fma_tile.plan: f16 must be \"auto\" or \"tile\"") end
  local pin = p.pin
  if pin == nil or pin == "auto" then pin = VOPD and not P.packed end
  P.pin = pin and true or false
  return P
end

-- Slot (1-based) and lane (0; 0 or 1 when packed) of output (i, j).
function Plan:slot(i, j)
  return i * (self.tn // self.w) + j // self.w + 1, j % self.w
end

function Plan:zero()
  local z = jitkc.const("f32", 0.0)
  local acc = {}
  for s = 1, self.n do acc[s] = self.packed and jitkc.splat(z, 2) or z end
  return acc
end

function Plan:get(acc, i, j)
  local s, l = self:slot(i, j)
  if self.packed then return acc[s]:extract(l) end
  return acc[s]
end

local WIDEN = {f32 = true, f16 = true, bf16 = true}

-- f16 without packed f32 (std.fma_tile f16 "auto"): each output's products in a row, the conversions left for LLVM
-- to fold into v_fma_mix_f32 (the order this module replaces for f32; see the header).
local function per_output(P, acc, a, b)
  local function f32s(v)
    local out = {}
    for e = 0, P.kv - 1 do
      local x
      if type(v) == "table" then x = v[e] else x = v:extract(e) end
      out[e] = x:type() == "f32" and x or x:cast("f32")
    end
    return out
  end
  local A, B = {}, {}
  for i = 0, P.tm - 1 do A[i] = f32s(a[i]) end
  for j = 0, P.tn - 1 do B[j] = f32s(b[j]) end
  local out = {}
  for i = 0, P.tm - 1 do
    for j = 0, P.tn - 1 do
      local s = i * P.tn + j + 1
      local v = acc[s]
      for e = 0, P.kv - 1 do v = jitkc.fma(A[i][e], B[j][e], v) end
      out[s] = v
    end
  end
  if P.fence == "step" then jitkc.intrinsic("llvm.amdgcn.sched.barrier", "void", 0) end
  return out
end

local function elem_type(v)
  if type(v) == "table" then return v[0]:type() end
  return (types.parts(v:type()))
end

function Plan:step(acc, a, b)
  if #acc ~= self.n then error("std.fma_tile.step: " .. self.n .. " accumulators expected, got " .. #acc) end
  if self.f16 == "auto" and not self.packed and (elem_type(a[0]) == "f16" or elem_type(b[0]) == "f16") then
    return per_output(self, acc, a, b)
  end
  local kv = self.kv
  -- operand elements as f32, made at their first use (not all at the step's top: shorter live ranges)
  local A, B, bp = {}, {}, {}
  local function wide(cache, src, idx, e, who)
    local key = idx * kv + e
    if cache[key] then return cache[key] end
    local v = src[idx]
    if v == nil then error("std.fma_tile.step: no " .. who .. "[" .. idx .. "]") end
    local x
    if type(v) == "table" then x = v[e] else x = v:extract(e) end
    if x == nil then error("std.fma_tile.step: " .. who .. "[" .. idx .. "] has no element " .. e) end
    local t = x:type()
    if not WIDEN[t] then error("std.fma_tile.step: " .. who .. " elements must be f32, f16 or bf16, got " .. t) end
    if t ~= "f32" then
      x = x:cast("f32")
      if not self.packed then x = jitkc.opaque(x) end   -- no v_fma_mix_f32 fold (header)
    end
    cache[key] = x
    return x
  end
  local out = {}
  for s = 1, self.n do out[s] = acc[s] end
  local npc = self.tn // self.w
  for q, it in ipairs(self.seq) do
    local s, e = it[1], it[2]
    local i, j = (s - 1) // npc, ((s - 1) % npc) * self.w
    local ai = wide(A, a, i, e, "a")
    if self.packed then
      local key = j * kv + e
      if not bp[key] then bp[key] = jitkc.vec(wide(B, b, j, e, "b"), wide(B, b, j + 1, e, "b")) end
      out[s] = math_.fma2(ai, bp[key], out[s])
    else
      out[s] = jitkc.fma(ai, wide(B, b, j, e, "b"), out[s])
    end
    if self.pin and q % self.group == 0 and q < #self.seq then
      jitkc.intrinsic("llvm.amdgcn.sched.barrier", "void", 0)
    end
  end
  if self.fence == "step" then jitkc.intrinsic("llvm.amdgcn.sched.barrier", "void", 0) end
  return out
end

return M
