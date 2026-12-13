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
--   local m = T.lds()             -- the target's LDS bank-conflict model (block "LDS bank-conflict models" below)
--
-- Facts (a jkl table; every field is present on every target, false/0/"" when absent):
--   name           base processor ("gfx942" for "gfx942:sramecc+")
--   arch           "gcn5" (gfx906) | "cdna1" | "cdna2" | "cdna3" | "cdna4" | "rdna2" | "rdna3" | "rdna3.5" | "rdna4" |
--                  "gfx1250"
--   wave           wave size (32 | 64)
--   mma            matrix-core family: "mfma" (gfx9 CDNA), "wmma_gfx11" (RDNA3/3.5), "wmma_gfx12"
--                  (RDNA4), "wmma_gfx1250" (gfx1250: its own 16x16x32 atoms), "dot" (no matrix core:
--                  VALU dot products, gfx906 and gfx1030)
--   xcds           XCDs a dispatch is dealt across round-robin (8 on gfx942 / gfx950, else 1)
--   lds_banks      LDS banks x 4 bytes as the ISA references give them (32; 64 on gfx950). On gfx950 only the b64 /
--                  b128 / tr16 reads conflict on the 256-byte period that implies; b32 / b96 reads and every write
--                  conflict on 128 bytes (measured, LDS block below): take periods from lds(), not from this.
--   lds_read_period_bytes  conflict period of 64/128-bit LDS reads (128 B; 256 B on gfx950)
--   has_permlanex16, has_dpp_row_xmask   RDNA (gfx10+) and gfx1250 cross-row moves
--   has_permlane32_swap  gfx950 (v_permlane32_swap_b32; jitkc.intrinsic "{i32,i32}")
--   has_ds_read_tr16     gfx950 (ds_read_b64_tr_b16)
--   has_buffer_load_lds  CDNA buffer -> LDS DMA; buffer_load_lds_sizes = {1, 2, 4} (+ 12, 16 on gfx950)
--   global_load_lds_sizes  global -> LDS (no resource) sizes, the same set (CDNA; {} elsewhere)
--   has_bf16_cvt         hardware f32 -> bf16 conversion (v_cvt_pk_bf16_f32): gfx950 (kernels rely on it)
--   has_fp8_cvt          fp8/bf8 conversions (cvt.pk.fp8.f32): gfx942 (FNUZ), gfx950 / gfx12 / gfx1250 (OCP)
--   fp8_format           "fnuz" (gfx942) | "ocp" (gfx950, gfx12, gfx1250) | "" (none)
--   has_fdot2            v_dot2_f32_f16 (llvm.amdgcn.fdot2): gfx906/908/90a/942/950 and RDNA
--   buffer_rsrc_word3    the compiler's default resource flags (target.buffer_rsrc_word3)
--   buffer_whole_vector_range  a buffer load's range check covers its whole vector: one straddling num_records
--                        reads all zeros (gfx1250, SOURCED kb/gpu/gfx1250.md); elsewhere each dword is checked
--   sched_hotloop        "auto" schedule hints of std.block.gemm's main loop (std.sched.hotloop), set from
--                        measurement only (tests/kernels/gemm_sched, hotloop against none, interleaved, bit-identical
--                        outputs; kb/playbooks/gemm-wmma.md §Derived hot-loop schedule): false (never), or the least
--                        MMA issue cycles per wave and K tile (A.issue_cycles x MMAs) at which hints are used.
--                        CDNA (gfx908, gfx90a, gfx942, gfx950) 1024: every measured configuration at >= 1024 cycles ran
--                        0.98-1.42x (gfx908 0.98-1.42, gfx90a 1.00-1.41, gfx942 1.00-1.07, gfx950 1.00-1.32; 7 tiles,
--                        2-4 atoms, 2048-8192 cubes), below it losses down to 0.76 (64x64 tiles). RDNA false: no order
--                        and no tile class ran >= 0.98x throughout (gfx1100, gfx1150, gfx1151, gfx1201: ties at best,
--                        losses on 64x64 tiles); gfx1250 false (never measured).
--   cache_policy         the cache-policy operand (aux) of the buffer and global -> LDS intrinsics per named policy:
--                        cache_policy.<name>.load / .store (an i32; std.buffer `policy`, std.copy `policy`).
--                        "default" = 0 on every target. "stream" = the bits LLVM gives a `!nontemporal` global access
--                        (data used once). "coherent" = the bits LLVM gives a relaxed agent-scope atomic access (bypass
--                        the caches that are not coherent across the device). Bits per generation: CACHE_POLICY below;
--                        semantics kb/gpu/cdna-common.md, gfx908.md, gfx1151.md, gfx1250.md (§Cache policy).
-- Labels per fact: kb/gpu/gfx942.md, gfx950.md, gfx1151.md, matrix-instructions.md (VERIFIED or SOURCED
-- there), and src/core/intrinsics.cpp (what the compiler admits; a fact here never admits an intrinsic
-- the table refuses).
-- Hardware verification of std itself: VERIFIED(hw) = a std self-test or a std-built kernel passed on
-- that GPU; COMPILED = compiles there, never run; SOURCED = from documents only.
-- Do not use for: facts the compiler already exposes (wave_size, lds_bytes, has_wmma, has_mfma,
-- has_packed_fp32: v_pk_fma_f32 and the other packed f32 ops); read `target` for those.
-- gfx906 (GCN5, Vega 20; no matrix cores, wave64): the facts above from the Vega 7nm ISA reference (SOURCED: 32 LDS
-- banks; no DPP row masks or permlanex16, no transposing reads, no bf16 / fp8 conversions; v_dot2_f32_f16) and the
-- compiler (VERIFIED(compiler): src/core/intrinsics.cpp admits fdot2 there; tests/std/check_std.py and
-- check_cache_policy.py compile every std self-test and the cache policies on gfx906, the gfx9 glc / slc bits).
-- has_buffer_load_lds false and no global -> LDS sizes: the ISA has the LDS bit on MUBUF / global loads, but
-- std.buffer's DMA path is CDNA-only (never compiled or run on gfx906). No std module has run on gfx906 hardware
-- (status COMPILED). The LDS model row is measured (block below).
-- Targets: the target table except gfx9-4-generic (no facts yet: an error, like an unknown target); lds(): every
-- table target.

local M = {}
M.VERSION = 7

local function base_name()
  local n = target.name
  for i = 1, #n do
    if n:sub(i, i) == ":" then return n:sub(1, i - 1) end
  end
  return n
end

local function arch_of(n, f)
  if n == "gfx906" then return "gcn5" end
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

-- Cache-policy bits per ISA generation and named policy (the aux operand of llvm.amdgcn.raw.ptr.buffer.load / .store /
-- .load.lds and llvm.amdgcn.global.load.lds). Operand bits: gfx9 bit 0 glc, bit 1 slc; gfx940 / gfx950 bit 0 sc0,
-- bit 1 nt, bit 4 sc1; gfx10 / gfx11 bit 0 glc, bit 1 slc, bit 2 dlc; gfx12 / gfx1250 bits 0-2 th, bits 3-4 scope.
-- Each value is what LLVM emits for the global-memory form of the policy on that generation (VERIFIED: compiled
-- and checked in the ISA on every row's targets by tests/std/check_cache_policy.py, which compares the two forms):
--   stream    load / store with !nontemporal     coherent  load atomic / store atomic monotonic syncscope("agent")
local CACHE_POLICY = {
  gfx9   = {stream = {load = 3, store = 3}, coherent = {load = 1, store = 0}},   -- glc slc | glc, -
  gfx940 = {stream = {load = 2, store = 2}, coherent = {load = 16, store = 16}}, -- nt | sc1
  gfx10  = {stream = {load = 2, store = 3}, coherent = {load = 5, store = 0}},   -- slc, glc slc | glc dlc, -
  gfx11  = {stream = {load = 6, store = 7}, coherent = {load = 1, store = 0}},   -- slc dlc, glc slc dlc | glc, -
  gfx12  = {stream = {load = 1, store = 1}, coherent = {load = 16, store = 16}}, -- th:NT | scope:SCOPE_DEV
}
local CACHE_GEN = {gcn5 = "gfx9", cdna1 = "gfx9", cdna2 = "gfx9", cdna3 = "gfx940", cdna4 = "gfx940", rdna2 = "gfx10",
                   rdna3 = "gfx11", ["rdna3.5"] = "gfx11", rdna4 = "gfx12", gfx1250 = "gfx12"}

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
    has_fdot2 = n == "gfx906" or n == "gfx908" or n == "gfx90a" or n == "gfx942" or n == "gfx950" or target.is_rdna,
    buffer_rsrc_word3 = target.buffer_rsrc_word3,
    buffer_whole_vector_range = n == "gfx1250",
    sched_hotloop = mma == "mfma" and 1024 or false,
    cache_policy = {default = {load = 0, store = 0}, stream = CACHE_POLICY[CACHE_GEN[arch]].stream,
                    coherent = CACHE_POLICY[CACHE_GEN[arch]].coherent},
  }
  return cache
end

-- ---- LDS bank-conflict models ---------------------------------------------------------------------------
-- One row per processor (every table target, gfx906 too), one entry per LDS access class:
--   read_b32 / b64 / b96 / b128, write_b32 / b64 / b96 / b128   ds_read_b* / ds_write_b* (ds_load / ds_store)
--   read2_b32, write2_b32   ds_read2_b32 / ds_write2_b32 with adjacent offsets (8 bytes at 4-byte alignment)
--   read2_b64, write2_b64   ds_read2_b64 / ds_write2_b64 (two 8-byte offsets); read2st64_b64 ds_read2st64_b64 (offsets
--                           in units of 512 bytes). A pair with other offsets: each offset one pass of the same rule
--   read_tr16_b64, read_tr8_b64, read_tr4_b64, read_tr6_b96   ds_read_b64_tr_b16 / _b8 / _b4, ds_read_b96_tr_b6 (gfx950)
--   read2st64_b32, write2st64_b32   ds_read2st64_b32 / ds_write2st64_b32 with offsets 0 and 1 (256 bytes apart)
--   write2st64_b64          ds_write2st64_b64 with offsets 0 and 1 (512 bytes apart; CDNA)
--   read_b8, read_b16, write_b8, write_b16   sub-dword ds_read_u8 / i8 / u16 / i16 (and _d16 / _d16_hi),
--                           ds_write_b8 / b16 (one dword a lane: lanes on different bytes of one dword share it)
--   (RDNA: read2_b64 / write2_b64 are ds_load_2addr_b64 / ds_store_2addr_b64)
-- Entry: phase = lane masks (two lanes share a phase when parity(lane & m) agrees for every m; {} = the whole
-- wave), period = bytes (in one phase, different dwords with equal (dword * 4) % period conflict; one dword read
-- by several lanes is one access), passes (default 1; read2/write2: the two offsets are two passes), floor (default
-- 0: the fewest cycles one instruction takes), pending (true: an assumed entry listed for the lds_banks probe, not
-- measured yet; std.lds never forms a pair or split access from it). Cost of one instruction = sum over passes and
-- phases of the largest number of distinct dwords on one bank, at least floor.
-- `like` copies another row; a row's `label` replaces the copied labels it does not outrank (never an upgrade);
-- entries in the row override. Labels: VERIFIED(probe ...) = measured (kb/tools/jitkc_lds_data.json), SOURCED(...)
-- = a named source, UNVERIFIED(...) = assumed. kb/tools/jitkc_lds.py parses this block (literal tables, strings,
-- integers only) and gates it (--self-test); std.lds derives layouts from it (M.lds()).
-- BEGIN LDS MODELS
local LDS = {
  -- CDNA: measured on gfx906, gfx908, gfx90a (MI210), gfx942 (MI325X) and gfx950 (MI355X). Reads follow rocKE's
  -- gfx90a rules; gfx950's b64 / b128 reads (and ds_read_b64_tr_b16) have a 256-byte period, its b96 reads the gfx90a
  -- rule. Writes have a throughput floor (cycles an instruction takes at least): b32 4, b64 6, b96 10, b128 13
  -- (10 on gfx906 / gfx908), write2 6; conflicts add above it. With the floor a 2-way b32 write costs no more than a
  -- conflict-free one, so the probe cannot tell the b32 write phases (lane bit 5) from one whole-wave phase: rocKE's
  -- phases are kept.
  gfx942 = {wave = 64, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(MI300 CDNA3 ISA sec. 11.1 p.84: 32 banks x 4 B, the 128-byte period)",
    read_b32 = {phase = {32}, period = 128}, read_b64 = {phase = {32, 16}, period = 128},
    read_b96 = {phase = {32, 20, 8}, period = 128}, read_b128 = {phase = {32, 20, 8}, period = 128},
    read2_b32 = {phase = {32}, period = 128, passes = 2},
    write_b32 = {phase = {32}, period = 128, floor = 4}, write_b64 = {phase = {32, 16}, period = 128, floor = 6},
    write_b96 = {phase = {32, 16, 8}, period = 128, floor = 10}, write_b128 = {phase = {32, 16, 8}, period = 128, floor = 13},
    write2_b32 = {phase = {32}, period = 128, passes = 2, floor = 6},
    -- the pairs LLVM forms from two 8-byte accesses with one base (b64 fragment reads, paired K steps): one pass per
    -- offset, each read_b64's gfx942 rule, on every CDNA target measured (gfx950 too: not its 256-byte b64 rule);
    -- write2_b64's floor is write_b128's (13; 10 on gfx906 / gfx908)
    read2_b64 = {phase = {32, 16}, period = 128, passes = 2},
    read2st64_b64 = {phase = {32, 16}, period = 128, passes = 2},
    write2_b64 = {phase = {32, 16}, period = 128, passes = 2, floor = 13},
    -- not probed yet (pending): the st64 pairs as their adjacent pairs' rule per offset, sub-dword accesses as b32 at
    -- dword granularity
    read2st64_b32 = {phase = {32}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the adjacent pair's or the b32 rule assumed)"},
    write2st64_b32 = {phase = {32}, period = 128, passes = 2, floor = 6, pending = true, label = "UNVERIFIED(not probed: the adjacent pair's or the b32 rule assumed)"},
    write2st64_b64 = {phase = {32, 16}, period = 128, passes = 2, floor = 13, pending = true, label = "UNVERIFIED(not probed: the adjacent pair's or the b32 rule assumed)"},
    read_b8 = {phase = {32}, period = 128, pending = true, label = "UNVERIFIED(not probed: the adjacent pair's or the b32 rule assumed)"},
    read_b16 = {phase = {32}, period = 128, pending = true, label = "UNVERIFIED(not probed: the adjacent pair's or the b32 rule assumed)"},
    write_b8 = {phase = {32}, period = 128, floor = 4, pending = true, label = "UNVERIFIED(not probed: the adjacent pair's or the b32 rule assumed)"},
    write_b16 = {phase = {32}, period = 128, floor = 4, pending = true, label = "UNVERIFIED(not probed: the adjacent pair's or the b32 rule assumed)"}},
  gfx90a = {like = "gfx942", label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(MI200 CDNA2 ISA sec. 11.1 p.86: 32 banks x 4 B)"},
  -- gfx950: the CDNA4 ISA (sec. 11.1 p.95) gives 64 banks x 4 B (a 256-byte period) for the whole LDS; the probe measures
  -- that period only on b64 / b128 / tr16 reads; b32 and b96 reads, read2 and every write conflict on a 128-byte
  -- period (a lane stride of 32 dwords costs as much as 64: kb/tools/jitkc_lds_data.json, patterns stride32 / stride64).
  gfx950 = {like = "gfx942", label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json)",
    read_b64 = {phase = {32}, period = 256, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(CDNA4 ISA sec. 11.1 p.95: 64 banks x 4 B)"},
    read_b128 = {phase = {32, 28}, period = 256, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(CDNA4 ISA sec. 11.1 p.95: 64 banks x 4 B)"},
    read_tr16_b64 = {phase = {32}, period = 256, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(CDNA4 ISA sec. 11.1 p.95: 64 banks x 4 B)"},
    -- the narrower transposing reads (CDNA4 ISA sec. 11.4 p.98): tr8 / tr4 as tr16; tr6 (12 bytes a lane) phases of
    -- 16 lanes (lane bits 5, 4) on the 256-byte period
    read_tr8_b64 = {phase = {32}, period = 256},
    read_tr4_b64 = {phase = {32}, period = 256},
    read_tr6_b96 = {phase = {32, 16}, period = 256}},
  gfx908 = {like = "gfx942", label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(MI100 CDNA1 ISA sec. 11.1 p.85: 32 banks x 4 B)",
    write_b128 = {phase = {32, 16, 8}, period = 128, floor = 10},
    write2_b64 = {phase = {32, 16}, period = 128, passes = 2, floor = 10},
    write2st64_b64 = {phase = {32, 16}, period = 128, passes = 2, floor = 10, pending = true, label = "UNVERIFIED(not probed: the adjacent pair's or the b32 rule assumed)"}},
  gfx906 = {like = "gfx908", label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(Vega 7nm ISA sec. 10.1 p.82: 32 banks x 4 B)"},
  ["gfx9-4-generic"] = {like = "gfx942", label = "UNVERIFIED(generic: gfx942 rules; gfx950 wide reads differ)"},
  -- RDNA4: rocKE's gfx1201 profile, measured on gfx1200 and gfx1201.
  gfx1201 = {wave = 32, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(RDNA4 ISA sec. 12.1 p.144: 64 banks, a set of 32 per SIMD pair)",
    read_b32 = {phase = {}, period = 128},
    read_b64 = {phase = {16}, period = 128},
    read_b96 = {phase = {16, 8}, period = 128},
    read_b128 = {phase = {16, 8}, period = 128},
    read2_b32 = {phase = {}, period = 128, passes = 2},
    write_b32 = {phase = {}, period = 128, label = "SOURCED(rocKE analysis/lds gfx1201 profile; this GPU's probe drifted up to 15%: gfx1200 measures the same rule)"},
    write_b64 = {phase = {16}, period = 128, label = "SOURCED(rocKE analysis/lds gfx1201 profile; this GPU's probe drifted up to 15%: gfx1200 measures the same rule)"},
    write_b96 = {phase = {16, 8}, period = 128, label = "SOURCED(rocKE analysis/lds gfx1201 profile; this GPU's probe drifted up to 15%: gfx1200 measures the same rule)"},
    write_b128 = {phase = {16, 8}, period = 128},
    write2_b32 = {phase = {}, period = 128, passes = 2, label = "UNVERIFIED(this GPU's probe fits within 17% only; gfx1200 measures two b32 passes)"},
    read2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"}},
  gfx1200 = {wave = 32, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(RDNA4 ISA sec. 12.1 p.144: 64 banks, a set of 32 per SIMD pair)",
    read_b32 = {phase = {}, period = 128},
    read_b64 = {phase = {16}, period = 128},
    read_b96 = {phase = {16, 8}, period = 128},
    read_b128 = {phase = {16, 8}, period = 128},
    read2_b32 = {phase = {}, period = 128, passes = 2},
    write_b32 = {phase = {}, period = 128, label = "UNVERIFIED(probe: fits within 5%, drift 5.3%)"},
    write_b64 = {phase = {16}, period = 128},
    write_b96 = {phase = {16, 8}, period = 128},
    write_b128 = {phase = {16, 8}, period = 128},
    write2_b32 = {phase = {}, period = 128, passes = 2},
    read2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"}},
  ["gfx12-generic"] = {like = "gfx1201", label = "UNVERIFIED(generic: gfx1201 rules)"},
  gfx1250 = {like = "gfx1201", label = "UNVERIFIED(gfx12 heritage: gfx1201 rules; no hardware)"},
  -- RDNA2 / RDNA3 / RDNA3.5: measured on gfx1030, gfx1101, gfx1150 and gfx1151. b96 / b128 loads serve 8 lanes a
  -- phase like CDNA reads (lane bit 4 ^ bit 2, bit 3), not RDNA4's consecutive groups of 8; the rest as gfx1201.
  gfx1151 = {wave = 32, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json)",
    read_b32 = {phase = {}, period = 128},
    read_b64 = {phase = {16}, period = 128},
    read_b96 = {phase = {20, 8}, period = 128},
    read_b128 = {phase = {20, 8}, period = 128},
    read2_b32 = {phase = {}, period = 128, passes = 2},
    write_b32 = {phase = {}, period = 128},
    write_b64 = {phase = {16}, period = 128, label = "UNVERIFIED(probe: fits within 5%, drift 6.7%)"},
    write_b96 = {phase = {16, 8}, period = 128},
    write_b128 = {phase = {16, 8}, period = 128},
    write2_b32 = {phase = {}, period = 128, passes = 2},
    read2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"}},
  gfx1101 = {wave = 32, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json); SOURCED(RDNA3 ISA sec. 12.1 p.118: 64 banks, a set of 32 per SIMD pair)",
    read_b32 = {phase = {}, period = 128},
    read_b64 = {phase = {16}, period = 128},
    read_b96 = {phase = {20, 8}, period = 128},
    read_b128 = {phase = {20, 8}, period = 128},
    read2_b32 = {phase = {}, period = 128, passes = 2},
    write_b32 = {phase = {}, period = 128},
    write_b64 = {phase = {16}, period = 128},
    write_b96 = {phase = {16, 8}, period = 128},
    write_b128 = {phase = {16, 8}, period = 128},
    write2_b32 = {phase = {}, period = 128, passes = 2},
    read2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"}},
  gfx1150 = {wave = 32, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json)",
    read_b32 = {phase = {}, period = 128},
    read_b64 = {phase = {16}, period = 128},
    read_b96 = {phase = {20, 8}, period = 128},
    read_b128 = {phase = {20, 8}, period = 128},
    read2_b32 = {phase = {}, period = 128, passes = 2},
    write_b32 = {phase = {}, period = 128},
    write_b64 = {phase = {16}, period = 128},
    write_b96 = {phase = {16, 8}, period = 128},
    write_b128 = {phase = {16, 8}, period = 128},
    write2_b32 = {phase = {}, period = 128, passes = 2},
    read2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"}},
  gfx1030 = {wave = 32, label = "VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json)",
    read_b32 = {phase = {}, period = 128},
    read_b64 = {phase = {16}, period = 128},
    read_b96 = {phase = {20, 8}, period = 128},
    read_b128 = {phase = {20, 8}, period = 128},
    read2_b32 = {phase = {}, period = 128, passes = 2},
    write_b32 = {phase = {}, period = 128},
    write_b64 = {phase = {16}, period = 128},
    write_b96 = {phase = {16, 8}, period = 128},
    write_b128 = {phase = {16, 8}, period = 128},
    write2_b32 = {phase = {}, period = 128, passes = 2},
    read2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2_b64 = {phase = {16}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write2st64_b32 = {phase = {}, period = 128, passes = 2, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    read_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b8 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"},
    write_b16 = {phase = {}, period = 128, pending = true, label = "UNVERIFIED(not probed: the b64 or b32 rule per offset assumed)"}},
  gfx1100 = {like = "gfx1101", label = "UNVERIFIED(family: measured on gfx1101 / gfx1150 / gfx1151)"},
  gfx1102 = {like = "gfx1101", label = "UNVERIFIED(family: measured on gfx1101 / gfx1150 / gfx1151)"},
  gfx1103 = {like = "gfx1101", label = "UNVERIFIED(family: measured on gfx1101 / gfx1150 / gfx1151)"},
  gfx1152 = {like = "gfx1150", label = "UNVERIFIED(family: measured on gfx1101 / gfx1150 / gfx1151)"},
  gfx1153 = {like = "gfx1150", label = "UNVERIFIED(family: measured on gfx1101 / gfx1150 / gfx1151)"},
  ["gfx11-generic"] = {like = "gfx1101", label = "UNVERIFIED(generic: measured on gfx1101 / gfx1150 / gfx1151)"},
  gfx1031 = {like = "gfx1030", label = "UNVERIFIED(family: measured on gfx1030)"},
  gfx1032 = {like = "gfx1030", label = "UNVERIFIED(family: measured on gfx1030)"},
  gfx1033 = {like = "gfx1030", label = "UNVERIFIED(family: measured on gfx1030)"},
  gfx1034 = {like = "gfx1030", label = "UNVERIFIED(family: measured on gfx1030)"},
  gfx1035 = {like = "gfx1030", label = "UNVERIFIED(family: measured on gfx1030)"},
  gfx1036 = {like = "gfx1030", label = "UNVERIFIED(family: measured on gfx1030)"},
}
-- END LDS MODELS

local LDS_CLASSES = {"read_b32", "read_b64", "read_b96", "read_b128", "read2_b32", "read2_b64", "read2st64_b64",
                     "read_tr16_b64", "read_tr8_b64", "read_tr4_b64", "read_tr6_b96",
                     "write_b32", "write_b64", "write_b96", "write_b128", "write2_b32", "write2_b64",
                     "read2st64_b32", "write2st64_b32", "write2st64_b64", "read_b8", "read_b16", "write_b8", "write_b16"}
local LABEL_RANK = {UNVERIFIED = 0, SOURCED = 1, VERIFIED = 2}
local function label_rank(l)
  for i = 1, #l do if l:sub(i, i) == "(" then return LABEL_RANK[l:sub(1, i - 1)] end end
  return LABEL_RANK[l]
end

local lds_rows = {}
local function lds_row(name, depth)
  if lds_rows[name] then return lds_rows[name] end
  local raw = LDS[name]
  if not raw or (depth or 0) > 8 then error("std.target: no LDS model for target " .. name .. " (add a row to std/target.lua)") end
  local row = {wave = raw.wave, label = raw.label}
  if raw.like then
    local base = lds_row(raw.like, (depth or 0) + 1)
    row.wave = row.wave or base.wave
    for _, c in ipairs(LDS_CLASSES) do
      local e = base[c]
      if e then
        local lab = e.label
        if raw.label and label_rank(raw.label) <= label_rank(lab) then lab = raw.label end
        row[c] = {phase = e.phase, period = e.period, passes = e.passes, floor = e.floor, label = lab, pending = e.pending}
      end
    end
  end
  for _, c in ipairs(LDS_CLASSES) do
    local e = raw[c]
    if e then
      row[c] = {phase = e.phase, period = e.period, passes = e.passes or 1, floor = e.floor or 0, label = e.label or raw.label,
                pending = e.pending or false}
    end
  end
  lds_rows[name] = row
  return row
end

-- The LDS bank-conflict model of the target being compiled: {wave, label, <class> = {phase, period, passes, floor,
-- label, pending}} (the block above, `like` resolved). An error on a target without a row.
function M.lds()
  local row = lds_row(base_name())
  if row.wave ~= target.wave_size then
    error("std.target: the LDS model of " .. target.name .. " is for wave" .. row.wave .. ", the target runs wave" .. target.wave_size)
  end
  return row
end
M.LDS_CLASSES = LDS_CLASSES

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
