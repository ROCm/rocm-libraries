# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
CUOccupancy measurement utilities: occupancy formula and custom-kernel ASM parsing.

Production code — must not import hip-python or perform GPU runtime queries.
HIP-based occupancy measurement lives in the test layer:
    tensilelite/Tests/unit/occupancy_hip_testutil.py
"""

from math import ceil
from typing import Optional, Tuple

import rocisa


# ── Occupancy computation formula ─────────────────────────────────────────────

def compute_occupancy_from_resources(
    vgpr_count: int,
    lds_bytes: int,
    sgpr_count: int,
    num_threads: int,
    physical_vgpr: int,
    physical_sgpr: int,
    device_lds: int,
    max_waves_per_simd: int,
) -> int:
    """Compute CUOccupancy from kernel resource counts (no GPU needed).

    Mirrors getCUOccupancy in KernelWriterAssembly.py (gfx9, wave64): the
    waves the CU's 4 SIMDs can hold are shared among whole workgroups, so a
    1- or 2-wave workgroup fits more times per CU than a 4-wave one and a
    >256-thread workgroup fewer. VGPRs are allocated in physical_vgpr / 64
    blocks, and multi-wave workgroups are capped at the CU's 16 barriers.

    For ArchAccUnifiedRegs ISAs the unified physical_vgpr pool (512 on gfx950)
    is divided by vgpr_count (=.amdhsa_next_free_vgpr).

    Args:
        vgpr_count:         Unified VGPR count (from .amdhsa_next_free_vgpr or scan).
        lds_bytes:          Static LDS from group_segment_fixed_size.
        sgpr_count:         SGPR count.
        num_threads:        Block size (NumThreads or .max_flat_workgroup_size).
        physical_vgpr:      Hardware VGPR pool per SIMD (512 ArchAccUnifiedRegs; 256 otherwise).
        physical_sgpr:      Hardware SGPR pool per SIMD (800 for gfx9).
        device_lds:         Total LDS per CU (163840 B for gfx950).
        max_waves_per_simd: Hardware wave cap per SIMD (8 ArchAccUnifiedRegs; 10 otherwise).

    Returns:
        Max active workgroups per CU (TensileLite's CUOccupancy).
    """
    simds_per_cu        = 4
    max_barriers_per_cu = 16  # LLVM getMaxWorkGroupsPerCU on gfx9
    waves_per_workgroup = max(int(ceil(num_threads / 64.0)), 1)
    # The per-SIMD VGPR file splits into 64 allocation blocks (getVgprOccupancy):
    # 8 VGPRs on the 512-entry unified file, 4 on a 256-entry one.
    vgpr_align          = physical_vgpr // 64
    vgprs_aligned       = int(ceil(max(vgpr_count, 1) / vgpr_align)) * vgpr_align
    waves_per_simd      = min(physical_vgpr // vgprs_aligned, max_waves_per_simd)
    # TODO: SGPR allocation granularity and the reserved SGPRs (VCC etc.) are not modeled.
    if sgpr_count > 0:
        waves_per_simd  = min(waves_per_simd, physical_sgpr // sgpr_count)
    wave_occ            = simds_per_cu * waves_per_simd // waves_per_workgroup
    if waves_per_workgroup > 1:
        wave_occ        = min(wave_occ, max_barriers_per_cu)
    lds_occ             = device_lds // max(((lds_bytes + 255) // 256) * 256, 256) if lds_bytes > 0 else wave_occ

    return max(1, min(wave_occ, lds_occ))


# ── Build-time helpers ────────────────────────────────────────────────────────

def _arch_caps_for_kernel(kernel) -> Optional[Tuple[int, int, int, int]]:
    """Return (physical_vgpr, physical_sgpr, device_lds, max_waves_per_simd) for a kernel.

    Single-sourced from rocisa: the four values are computed from the pure per-ISA cap
    functions ``rocisa.archCapsForIsa`` / ``rocisa.regCapsForIsa`` (same derivation
    KernelWriterAssembly.getSourceFileString applies to the live caps), so there are no
    hand-maintained hardware constants to keep in sync with rocisa/hardware_caps.hpp.
    Those functions are pure (ISA in → caps out) and need no ``init()``/``setKernel()``/
    assembler, so this works as the custom-kernel fallback where the rocisa singleton was
    never setKernel'd for the target ISA.

    Returns None when the standalone wave64 per-SIMD occupancy formula is not validated for
    the arch (archCap ``HasWave64CUOccupancyModel`` is 0, i.e. wave32 RDNA), or when rocisa
    cannot compute caps for the ISA at all — callers must treat None as "cannot compute →
    skip CUOccupancy override" to avoid emitting incorrect caps for unsupported archs.
    """
    isa = tuple(kernel.get("ISA", (9, 0, 8)))

    try:
        archCaps = rocisa.archCapsForIsa(isa)
        regCaps  = rocisa.regCapsForIsa(isa)
    except Exception:
        # rocisa cannot compute caps for this platform (e.g. gfx0): skip rather than
        # emit garbage occupancy.
        return None

    if not archCaps.get("HasWave64CUOccupancyModel"):
        # wave32 RDNA (gfx10/gfx11/gfx12.0): the ceil(numThreads/256) slot model is
        # wave64-specific and would mis-count, so skip the override.
        return None

    # physical_vgpr: unified-reg archs (gfx90a/gfx942/gfx950) expose twice MaxVgpr; matches
    # getSourceFileString's live-caps passthrough (MaxVgpr * 2 if ArchAccUnifiedRegs else 1).
    physical_vgpr      = regCaps["MaxVgpr"] * (2 if archCaps.get("ArchAccUnifiedRegs") else 1)
    physical_sgpr      = regCaps["PhysicalMaxSgpr"]
    device_lds         = archCaps["DeviceLDS"]
    max_waves_per_simd = archCaps["MaxWavesPerSimd"]

    return physical_vgpr, physical_sgpr, device_lds, max_waves_per_simd


def compute_occupancy_from_asm_source(
    kernel,
    asm_source: str,
    arch_caps: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[int]:
    """Parse .amdhsa_* directives from a hand-written custom kernel .s and return CUOccupancy.

    Used by KernelWriterAssembly.getSourceFileString for custom kernels that bypass the
    normal checkResources path.  For ArchAccUnifiedRegs ISAs .amdhsa_next_free_vgpr is
    the combined unified VGPR total (regularVgprs + accVgprs).

    The regex tolerates inline comments after values (e.g. ``.amdhsa_next_free_vgpr 256 // vgprs``).

    Args:
        kernel:     Kernel dict with ``"ISA"`` and ``"NumThreads"``.
        asm_source: Full text of the .s file.
        arch_caps:  Optional ``(physical_vgpr, physical_sgpr, device_lds, max_waves_per_simd)``
                    from rocisa; when None, falls back to :func:`_arch_caps_for_kernel`.

    Returns:
        Computed CUOccupancy (>= 1) or None if any required directive is missing.
    """
    import re as _re

    def _parse(directive: str, text: str) -> Optional[int]:
        m = _re.search(r'\.' + directive + r'\s+(\d+)', text)
        return int(m.group(1)) if m else None

    vgpr_total = _parse('amdhsa_next_free_vgpr', asm_source)
    sgpr_total = _parse('amdhsa_next_free_sgpr', asm_source)
    lds_size   = _parse('amdhsa_group_segment_fixed_size', asm_source)

    if vgpr_total is None or sgpr_total is None or lds_size is None:
        return None

    num_threads = kernel.get('NumThreads', 256)
    if arch_caps is not None:
        phy_vgpr, phy_sgpr, device_lds, max_waves = arch_caps
    else:
        _caps = _arch_caps_for_kernel(kernel)
        if _caps is None:
            # Unsupported ISA: skip rather than emit wrong occupancy.
            return None
        phy_vgpr, phy_sgpr, device_lds, max_waves = _caps

    try:
        return compute_occupancy_from_resources(
            vgpr_count=vgpr_total,
            lds_bytes=lds_size,
            sgpr_count=sgpr_total,
            num_threads=num_threads,
            physical_vgpr=phy_vgpr,
            physical_sgpr=phy_sgpr,
            device_lds=device_lds,
            max_waves_per_simd=max_waves,
        )
    except Exception:
        return None
