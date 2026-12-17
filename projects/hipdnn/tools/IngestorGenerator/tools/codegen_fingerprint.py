#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The codegen fingerprint of a rocKE catalog: what a trained ranker's timings came from.

`catalog_fingerprint.py` hashes the KDP's descriptor fields, so a change to the code a kernel's
builder emits under an unchanged spec leaves it as it was. This hashes, per launch, the packer's
own `hkp_pack.rocke_compile.code_object_identity`: the LLVM IR of every kernel the launch
compiles (in link order for a `KernelModule`), the COMGR ISA name and the COMGR options. Each
launch is built by the packer's `build_rocke_kernel` (every check the packer applies before it
compiles) and lowered at one pinned LLVM flavor; the ISA name is the one a compiler of that
flavor's LLVM major is passed. So a compiler update within the flavor leaves the fingerprint as
it is, while an edit to the builder, a helper it calls, rocKE's lowering or the options a kernel
implies moves it. A launch's value equals the `identity` a pack at the same flavor stamps on it,
for a pack built without `ROCKE_DEBUG_LOC` (debug locations embed absolute source paths, so
this tool always lowers without them). Lowering only: no COMGR, no device.

    codegen_fingerprint.py <kdp.json>... --arch gfx942 --llvm-flavor llvm24 [--per-kernel]

Several KDPs (the packs of one catalog or slot) give one fingerprint, independent of how the
kernels are split across them. `--per-kernel` prints each launch's identity instead.

The rocke package (`rocke/platform/python`), the library tree (`rocke/library`) and
`hkp_pack` (`descriptor-packaging/python`) are put on the import path from this checkout.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

_REPO = Path(__file__).resolve().parents[5]
_PROVIDER = _REPO / "dnn-providers/hip-kernel-provider"
_IMPORT_ROOTS = (
    _PROVIDER / "rocke/platform/python",
    _PROVIDER / "rocke/library",
    _PROVIDER / "descriptor-packaging/python",
)
_LLVM_FLAVOR = re.compile(r"llvm(\d+)")


def _import_paths() -> None:
    for root in _IMPORT_ROOTS:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))


#: The environment a launch is built and lowered in, restored afterwards: the packer's
#: backend (the Python lowerer, which rocKE holds byte-identical to the C++ one), and no
#: debug locations, whose absolute source paths would tie the fingerprint to the checkout.
_LOWERING_ENV = {"ROCKE_BACKEND": "python", "ROCKE_DEBUG_LOC": None}


@contextlib.contextmanager
def _lowering_env() -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in _LOWERING_ENV}
    try:
        for name, value in _LOWERING_ENV.items():
            _set_env(name, value)
        yield
    finally:
        for name, value in saved.items():
            _set_env(name, value)


def _set_env(name: str, value: str | None) -> None:
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def llvm_major(llvm_flavor: str) -> int:
    """The LLVM major of a flavor name such as ``llvm24``."""
    match = _LLVM_FLAVOR.fullmatch(llvm_flavor)
    if match is None:
        raise ValueError(f"not an LLVM flavor (llvm24): {llvm_flavor!r}")
    return int(match.group(1))


def compile_inputs(
    kernel_source: dict, arch: str, llvm_flavor: str
) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """What the packer would hand COMGR for one rocke `kernel_source` on shard `arch`,
    with a compiler of `llvm_flavor`: the IR texts (one per kernel, in link order for a
    `KernelModule`), the ISA name and the options. Built by the packer's own
    `build_rocke_kernel`; lowered and named as `compile_kernel` / `compile_module` do.
    """
    _import_paths()
    from hkp_pack import rocke_compile
    from rocke.core.arch import base_arch_from_target_id
    from rocke.core.lower_llvm import lower_kernel_to_llvm
    from rocke.helpers import KernelModule
    from rocke.helpers.compile import comgr_isa_name, comgr_options_for_module

    if kernel_source.get("kind") != "rocke":
        raise ValueError(f"not a rocke kernel_source: {kernel_source.get('kind')!r}")
    with _lowering_env():
        kernel, compile_arch = rocke_compile.build_rocke_kernel(
            kernel_source["source"],
            kernel_source["builder"],
            kernel_source["spec"],
            arch,
            kernel_source.get("target", rocke_compile.ROCKE_TARGET_NATIVE),
        )
        kernels = kernel.kernels if isinstance(kernel, KernelModule) else (kernel,)
        lower_arch = base_arch_from_target_id(compile_arch)
        irs = tuple(
            lower_kernel_to_llvm(k, llvm_flavor=llvm_flavor, arch=lower_arch)
            for k in kernels
        )
    # One kernel's options, or a module's: its kernels share one code object, so the
    # rule `compile_module` applies refuses kernels that imply different ones.
    options = comgr_options_for_module(kernels)
    isa = comgr_isa_name(compile_arch, llvm_major(llvm_flavor))
    return irs, isa, tuple(options)


def kernel_irs(kernel_source: dict, arch: str, llvm_flavor: str) -> tuple[str, ...]:
    """The LLVM IR texts of one rocke `kernel_source`: one per kernel, in link order for
    a `KernelModule`."""
    return compile_inputs(kernel_source, arch, llvm_flavor)[0]


def launch_identity(kernel_source: dict, arch: str, llvm_flavor: str) -> str:
    """The packer's `code_object_identity` of one rocke `kernel_source` at `llvm_flavor`."""
    _import_paths()
    from hkp_pack.rocke_compile import code_object_identity

    irs, isa, options = compile_inputs(kernel_source, arch, llvm_flavor)
    return code_object_identity(irs, isa, options)


def launch_identities(
    kdps: Iterable[dict], arch: str, llvm_flavor: str
) -> list[tuple[str, str, str]]:
    """Sorted `(descriptor name, launch name, identity)` for every launch of every rocke
    descriptor in `kdps`. A single-launch descriptor's launch name is ""."""
    _import_paths()
    from hkp_pack.sources import kernel_sources

    # The launches of one module share its kernel_source, so each is built once.
    identities: dict[str, str] = {}
    rows = []
    for kdp in kdps:
        for descriptor in kdp["kernelDescriptors"]:
            for launch, source in kernel_sources(descriptor).items():
                key = json.dumps(source, sort_keys=True)
                if key not in identities:
                    identities[key] = launch_identity(source, arch, llvm_flavor)
                rows.append((descriptor["name"], launch or "", identities[key]))
    return sorted(rows)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def codegen_fingerprints(kdps: Iterable[dict], arch: str, llvm_flavor: str) -> str:
    """The sha256 of every launch's identity across `kdps`, keyed by descriptor and launch
    name, at `llvm_flavor`; independent of kernel order, descriptor ids and how the kernels
    are split across KDPs."""
    document = {
        "arch": arch,
        "llvm_flavor": llvm_flavor,
        "launches": launch_identities(kdps, arch, llvm_flavor),
    }
    return _sha256(json.dumps(document, sort_keys=True, separators=(",", ":")))


def codegen_fingerprint(kdp: dict, arch: str, llvm_flavor: str) -> str:
    """`codegen_fingerprints` of one KDP."""
    return codegen_fingerprints([kdp], arch, llvm_flavor)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kdps", type=Path, nargs="+")
    parser.add_argument("--arch", required=True)
    parser.add_argument("--llvm-flavor", required=True)
    parser.add_argument(
        "--per-kernel",
        action="store_true",
        help="print each launch's identity instead of the fingerprint",
    )
    args = parser.parse_args(argv)
    kdps = [json.loads(p.read_text(encoding="utf-8")) for p in args.kdps]
    if args.per_kernel:
        for name, launch, identity in launch_identities(
            kdps, args.arch, args.llvm_flavor
        ):
            print(f"{identity}  {name}{'/' + launch if launch else ''}")
    else:
        print(codegen_fingerprints(kdps, args.arch, args.llvm_flavor))
    return 0


if __name__ == "__main__":
    sys.exit(main())
