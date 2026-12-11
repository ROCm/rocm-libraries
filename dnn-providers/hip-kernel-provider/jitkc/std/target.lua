-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.target: per-architecture facts derived from the compiler's target table, in one place.
-- Higher std layers read these instead of branching on target.name.
--
--   local T = jitkc.import("std.target")
--   local f = T.facts()           -- the facts of the target being compiled (table below)
--   if f.mma == "mfma" then ... end
--   T.require(f.has_permlanex16, "std.x: needs v_permlanex16")   -- clean decline, with the target named
--   T.status("std.mfma")          -- "VERIFIED(hw)" | "COMPILED" | "SOURCED" for this target
--
-- Facts (a jkl table; every field is present on every target, false/0/"" when absent):
--   name           base processor ("gfx942" for "gfx942:sramecc+")
--   arch           "cdna1" | "cdna2" | "cdna3" | "cdna4" | "rdna2" | "rdna3" | "rdna3.5" | "rdna4" | "gfx1250"
--   wave           wave size (32 | 64)
--   mma            matrix-core family: "mfma" (gfx9 CDNA), "wmma_gfx11" (RDNA3/3.5), "wmma_gfx12"
--                  (RDNA4), "wmma_gfx1250" (gfx1250: its own 16x16x32 atoms), "dot" (no matrix core:
--                  VALU dot products, gfx1030)
--   xcds           XCDs a dispatch is dealt across round-robin (8 on gfx942 / gfx950, else 1)
--   lds_banks      LDS banks x 4 bytes (32; 64 on gfx950). The XOR-swizzle period is lds_banks * 4 B.
--   lds_read_period_bytes  conflict period of 64/128-bit LDS reads (128 B; 256 B on gfx950)
--   has_permlanex16, has_dpp_row_xmask   RDNA (gfx10+) and gfx1250 cross-row moves
--   has_permlane32_swap  gfx950 (v_permlane32_swap_b32; jitkc.intrinsic "{i32,i32}")
--   has_ds_read_tr16     gfx950 (ds_read_b64_tr_b16)
--   has_buffer_load_lds  CDNA buffer -> LDS DMA; buffer_load_lds_sizes = {1, 2, 4} (+ 12, 16 on gfx950)
--   global_load_lds_sizes  global -> LDS (no resource) sizes, the same set (CDNA; {} elsewhere)
--   has_bf16_cvt         hardware f32 -> bf16 conversion (v_cvt_pk_bf16_f32): gfx950 (kernels rely on it)
--   has_fp8_cvt          fp8/bf8 conversions (cvt.pk.fp8.f32): gfx942 (FNUZ), gfx950 / gfx12 / gfx1250 (OCP)
--   fp8_format           "fnuz" (gfx942) | "ocp" (gfx950, gfx12, gfx1250) | "" (none)
--   has_fdot2            v_dot2_f32_f16 (llvm.amdgcn.fdot2): gfx908/90a/942/950 and RDNA
--   buffer_rsrc_word3    the compiler's default resource flags (target.buffer_rsrc_word3)
--   buffer_whole_vector_range  a buffer load's range check covers its whole vector: one straddling num_records
--                        reads all zeros (gfx1250, SOURCED kb/gpu/gfx1250.md); elsewhere each dword is checked
--   sched_hotloop        "auto" schedule hints of std.block.gemm's main loop (std.sched.hotloop), set from
--                        measurement only (tests/kernels/gemm_sched, hotloop against none, interleaved, bit-identical
--                        outputs; kb/playbooks/gemm-wmma.md §Derived hot-loop schedule): false (never), or the least
--                        MMA issue cycles per wave and K tile (A.issue_cycles x MMAs) at which hints are used.
--                        gfx90a 0 (faster in all 24 measured configurations, 1.05-1.33x); gfx942 1024 (1.03-1.09x in
--                        every configuration with >= 1024 cycles; at 512, 128x128x32 with 16x16x16 ran 0.85-1.05x);
--                        false where no tile class won throughout (gfx950, gfx1151, gfx1201) and where never measured
-- Labels per fact: kb/gpu/gfx942.md, gfx950.md, gfx1151.md, matrix-instructions.md (VERIFIED or SOURCED
-- there), and src/core/intrinsics.cpp (what the compiler admits; a fact here never admits an intrinsic
-- the table refuses).
-- Hardware verification of std itself: VERIFIED(hw) = a std self-test or a std-built kernel passed on
-- that GPU; COMPILED = compiles there, never run; SOURCED = from documents only.
-- Do not use for: facts the compiler already exposes (wave_size, lds_bytes, has_wmma, has_mfma,
-- has_packed_fp32: v_pk_fma_f32 and the other packed f32 ops); read `target` for those.
-- Targets: the target table except gfx906 and gfx9-4-generic (no facts yet: an error, like an unknown target).

local M = {}
M.VERSION = 4

local function base_name()
  local n = target.name
  for i = 1, #n do
    if n:sub(i, i) == ":" then return n:sub(1, i - 1) end
  end
  return n
end

local function arch_of(n, f)
  if n == "gfx908" then return "cdna1" end
  if n == "gfx90a" then return "cdna2" end
  if n == "gfx942" then return "cdna3" end
  if n == "gfx950" then return "cdna4" end
  if target.wmma_layout == "gfx1250" then return "gfx1250" end
  if f == 10 then return "rdna2" end
  if f == 12 then return "rdna4" end
  if f == 11 then
    if n:sub(1, 6) == "gfx115" then return "rdna3.5" end
    return "rdna3"
  end
  return nil
end

local cache
function M.facts()
  if cache and cache.name == base_name() then return cache end
  local n = base_name()
  local g = target.gfx_major
  local arch = arch_of(n, g)
  if not arch then error("std.target: no facts for target " .. target.name .. " (add a row to std/target.lua)") end
  local mma
  if target.has_mfma then mma = "mfma"
  elseif target.wmma_layout == "gfx11" then mma = "wmma_gfx11"
  elseif target.wmma_layout == "gfx12" then mma = "wmma_gfx12"
  elseif target.wmma_layout == "gfx1250" then mma = "wmma_gfx1250"
  else mma = "dot" end
  local cdna = target.is_cdna and target.wave_size == 64
  local rdna_like = target.is_rdna or arch == "gfx1250"
  cache = {
    name = n,
    arch = arch,
    wave = target.wave_size,
    mma = mma,
    xcds = (n == "gfx942" or n == "gfx950") and 8 or 1,
    lds_banks = n == "gfx950" and 64 or 32,
    lds_read_period_bytes = n == "gfx950" and 256 or 128,
    has_permlanex16 = rdna_like,
    has_dpp_row_xmask = rdna_like,
    has_permlane32_swap = n == "gfx950",
    has_ds_read_tr16 = n == "gfx950",
    has_buffer_load_lds = cdna,
    buffer_load_lds_sizes = cdna and (n == "gfx950" and {1, 2, 4, 12, 16} or {1, 2, 4}) or {},
    -- global -> LDS without a resource (llvm.amdgcn.global.load.lds, std.copy "async"): CDNA sizes as above
    global_load_lds_sizes = cdna and (n == "gfx950" and {1, 2, 4, 12, 16} or {1, 2, 4}) or {},
    has_bf16_cvt = n == "gfx950",
    has_fp8_cvt = n == "gfx942" or n == "gfx950" or g == 12,
    fp8_format = n == "gfx942" and "fnuz" or ((n == "gfx950" or g == 12) and "ocp" or ""),
    has_fdot2 = n == "gfx908" or n == "gfx90a" or n == "gfx942" or n == "gfx950" or target.is_rdna,
    buffer_rsrc_word3 = target.buffer_rsrc_word3,
    buffer_whole_vector_range = n == "gfx1250",
    sched_hotloop = (n == "gfx90a" and 0) or (n == "gfx942" and 1024) or false,
  }
  return cache
end

-- jitkc.require with the target named in the message.
function M.require(cond, why)
  jitkc.require(cond, why .. " (target " .. target.name .. ")")
end

-- Hardware verification status of std modules per target (see the header). One row per module;
-- targets not listed are COMPILED when the module's compile matrix passes, else unsupported.
-- gfx1151: jitkc_test_std / gemm_std / layernorm_bwd / fused kernel; gfx942 (MI325X) and gfx950
-- (MI355X): the same binaries, 2026-11-19; gfx1201: the std.wmma kernels. Until a074cd4a43b jitkc_test_std
-- ran no module self-test (its file match never hit). Since then its 12 module self-tests passed, 2026-12-03,
-- on gfx908 (MI100), gfx90a (MI210), gfx942 (MI325X) and gfx1201 (wave32, also the legacy std_selftest):
-- every module they import is confirmed there (std.block.rows
-- on gfx942 rests on the 2026-11-19 kernels). gfx1151 and gfx950 rows await their own module-test runs.
-- gfx908, gfx90a: std.mfma / std.mma / std.block.gemm also by jitkc_test_mfma, 2026-12-03.
local HW = {
  ["std.wmma"]       = {gfx1151 = true, gfx1201 = true},
  ["std.mfma"]       = {gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.block.attn"] = {gfx1151 = true},
  ["std.softmax"]    = {gfx1151 = true},
  ["std.epilogue"]   = {gfx1151 = true},
  ["std.mask"]       = {gfx1151 = true},
  ["std.sched"]      = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.reduce"]      = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.shuffle"]     = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.buffer"]      = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.convert"]     = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.quant"]       = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.rng"]         = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.math"]        = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.mma"]         = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.target"]      = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.version"]     = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.index"]       = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.view"]        = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.lds"]         = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.copy"]        = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.grid"]        = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.welford"]     = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.scan"]        = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.xwg"]         = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.frag"]        = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.tiles"]       = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.pipeline"]    = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.block.rows"]  = {gfx1151 = true, gfx942 = true, gfx950 = true},
  ["std.block.gemm"]  = {gfx1151 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.block.quant"] = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.block.moe"]   = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
  ["std.block.igemm"] = {gfx1151 = true, gfx1201 = true, gfx908 = true, gfx90a = true, gfx942 = true, gfx950 = true},
}
function M.status(module)
  local row = HW[module]
  if row and row[base_name()] then return "VERIFIED(hw)" end
  return "COMPILED"
end

return M
