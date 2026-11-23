# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Concrete gfx1250 ELF identity and wave32 launch checks (not oldgen inputs)."""

from ._codeobject import GeneratorError, elf_flags, hkp_pack_module, verify_arch

# llvm/BinaryFormat/ELF.h: EF_AMDGPU_MACH_AMDGCN_GFX1250. Neither the gfx12
# generic machine nor gfx1250-strict is the concrete target this cohort declares.
ELF_MACH_GFX1250 = 0x49


def verify_target(blob: bytes, described: dict, where: str) -> None:
    verify_arch(described, "gfx1250", where)
    machine, generic_version = elf_flags(blob, where)
    if machine != ELF_MACH_GFX1250 or generic_version != 0:
        raise GeneratorError(
            f"{where}: gfx1250 ELF e_flags require machine 0x49/generic version0; "
            f"found {machine:#x}/{generic_version}"
        )


def verify_launch(blob: bytes, symbol: str, threads: int, where: str) -> dict:
    hkp = hkp_pack_module()
    document = hkp._metadata_document(hkp.amdgcn_object(blob, where), where)
    kernel = next(k for k in document["amdhsa.kernels"] if k[".name"] == symbol)
    wave = kernel.get(".wavefront_size")
    maximum = kernel.get(".max_flat_workgroup_size")
    required = kernel.get(".reqd_workgroup_size")
    if wave != 32 or maximum != threads or required not in (None, [threads, 1, 1]):
        raise GeneratorError(
            f"{where}: launch requires wave32/block{threads}; ELF declares "
            f"wave{wave}/max{maximum}/required{required}"
        )
    return {"wavefront_size": wave, "max_flat_workgroup_size": maximum}
