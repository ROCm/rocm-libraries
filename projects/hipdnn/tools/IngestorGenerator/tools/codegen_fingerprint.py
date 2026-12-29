#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The codegen fingerprint of a rocKE catalog: what a trained ranker's timings came from.

`catalog_fingerprint.py` hashes the KDP's descriptor fields, so a change to the code a kernel's
builder emits under an unchanged spec leaves it as it was. This hashes the LLVM IR each rocke
kernel of a KDP lowers to, built from its `kernel_source` by the packer's own `hkp_pack.rocke_compile.build_rocke_kernel`
(every check the packer applies before it compiles), at one LLVM flavor: the IR is what the packer's
`code_object_identity` digests besides the COMGR ISA name and options, so a compiler update
within the flavor leaves the fingerprint as it is, while an edit to the builder, a helper it
calls or rocKE's lowering moves it. Lowering only: no COMGR, no device.

    codegen_fingerprint.py <kdp.json> --arch gfx942 --llvm-flavor llvm24

The rocke package (`rocke/platform/python`), the library tree (`rocke/library`) and
`hkp_pack` (`descriptor-packaging/python`) are put on the import path from this checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[5]
_PROVIDER = _REPO / "dnn-providers/hip-kernel-provider"
_IMPORT_ROOTS = (
    _PROVIDER / "rocke/platform/python",
    _PROVIDER / "rocke/library",
    _PROVIDER / "descriptor-packaging/python",
)


def _import_paths() -> None:
    for root in _IMPORT_ROOTS:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    # The packer's backend: the Python lowerer, which rocKE holds byte-identical to the C++ one.
    os.environ["ROCKE_BACKEND"] = "python"


def kernel_irs(kernel_source: dict, arch: str, llvm_flavor: str) -> tuple[str, ...]:
    """The LLVM IR texts of one rocke `kernel_source`, built by the packer's own
    `build_rocke_kernel`: one per kernel, in link order for a `KernelModule`."""
    _import_paths()
    from hkp_pack import rocke_compile
    from rocke.core.lower_llvm import lower_kernel_to_llvm
    from rocke.helpers import KernelModule

    if kernel_source.get("kind") != "rocke":
        raise ValueError(f"not a rocke kernel_source: {kernel_source.get('kind')!r}")
    kernel, compile_arch = rocke_compile.build_rocke_kernel(
        kernel_source["source"],
        kernel_source["builder"],
        kernel_source["spec"],
        arch,
        kernel_source.get("target", rocke_compile.ROCKE_TARGET_NATIVE),
    )
    kernels = kernel.kernels if isinstance(kernel, KernelModule) else (kernel,)
    return tuple(
        lower_kernel_to_llvm(k, llvm_flavor=llvm_flavor, arch=compile_arch)
        for k in kernels
    )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _kernel_digest(irs: tuple[str, ...]) -> str:
    # A single kernel digests its IR; a module digests its kernels' digests in link order.
    if len(irs) == 1:
        return _sha256(irs[0])
    return _sha256(",".join(_sha256(ir) for ir in irs))


def codegen_fingerprint(kdp: dict, arch: str, llvm_flavor: str) -> str:
    """The sha256 of every rocke kernel's IR in `kdp`, keyed by descriptor name, at
    `llvm_flavor`; independent of kernel order and of descriptor ids."""
    kernels = sorted(
        (
            descriptor["name"],
            _kernel_digest(kernel_irs(descriptor["kernel_source"], arch, llvm_flavor)),
        )
        for descriptor in kdp["kernelDescriptors"]
    )
    document = {"arch": arch, "llvm_flavor": llvm_flavor, "kernels": kernels}
    return _sha256(json.dumps(document, sort_keys=True, separators=(",", ":")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kdp", type=Path)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--llvm-flavor", required=True)
    args = parser.parse_args(argv)
    kdp = json.loads(args.kdp.read_text(encoding="utf-8"))
    print(codegen_fingerprint(kdp, args.arch, args.llvm_flavor))
    return 0


if __name__ == "__main__":
    sys.exit(main())
