# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/_emit_common.py -- shared driver for the Python reference
# emitters. Every <family>_emit.py parses the same argv (config index in
# argv[1], optional mode in argv[2] defaulting to "ll"), then dispatches on the
# mode: "ll" prints lower_kernel_to_llvm, "ir" prints the ck.dsl.ir/v1
# serialization, "verify" prints verifier diagnostics, "hip-case" prints the
# kernel's HIP source identity case (see hip_case), and any other mode is a
# usage error. run_emit() centralizes that boilerplate so each emitter only has
# to provide its config selector and kernel builder.
from __future__ import annotations

import io
import sys
import traceback
from typing import TYPE_CHECKING

from rocke.core.ir_serialize import serialize
from rocke.core.verify import verify

if TYPE_CHECKING:
    from rocke.core.ir import KernelDef

# The "ll" mode must emit the NATIVE Python engine's .ll regardless of the
# package-default backend (this driver is the python reference oracle). On
# trees that expose the native lowerer directly (post-flip), use it; on older
# reference trees that lack it, the public lower_kernel_to_llvm IS the native
# lowerer (no backend dispatch there), so fall back to it.
try:
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python as _native_lower
except ImportError:  # pragma: no cover - older reference tree
    from rocke import lower_kernel_to_llvm as _native_lower


# The emitter modes run_emit accepts. A bespoke emitter that parses its own argv
# accepts the same names.
MODES = ("ll", "ir", "verify", "hip-case")


def _write_llvm_at_flavors(
    kernel: KernelDef, arch: str, flavors: list[str], llvm_flavor_frame
) -> None:
    """Lower ``kernel`` at each of ``flavors`` and write their frames
    (``llvm_flavor_frame``); a flavor whose lowering raises gets a failure
    frame and its traceback on stderr, and the next flavor still lowers, as it
    would in a process of its own."""
    for flavor in flavors:
        try:
            text = _native_lower(kernel, arch=arch, llvm_flavor=flavor)
        except Exception:  # noqa: BLE001 -- the failure is this flavor's result
            sys.stderr.write(llvm_flavor_frame(flavor, None))
            traceback.print_exc(file=sys.stderr)
            text = None
        sys.stdout.write(llvm_flavor_frame(flavor, text))


def hip_case(kernel: KernelDef, arch: str) -> str:
    """The "hip-case" text for one kernel: its HIP source identity case
    (``rocke.tests.hip_identity_cases``). An emitter that builds several kernels
    for one config prints one case per kernel, back to back.

    ``hip_case_text`` is imported here rather than at the top so that the other
    modes still run against a reference Python root (``run_diff.py --pyroot``)
    that predates its module."""
    from rocke.tests.hip_identity_cases import hip_case_text

    return hip_case_text(kernel, arch)


def run_emit(spec_fn, build_fn, *, usage=None, arch="gfx950"):
    """Drive one parity emitter and return its process exit code.

    spec_fn(idx) returns either a spec or a (spec, arch) tuple; a bare spec uses
    the `arch` argument (default "gfx950"), while a tuple supplies its own arch.
    build_fn(spec, arch=arch) returns the kernel. The selected mode (argv[2], default
    "ll") chooses the native Python lowerer, serialize, verifier-diagnostic or
    hip_case output, or, in the ll-at-flavors mode, the frames of the native
    lowering at each flavor argv[3] names (rocke.tests.llvm_flavor_frames): the
    kernel is built once, under the process's own flavor, on the premise that
    building does not read the flavor; an unrecognized mode is rejected.

    The "ll" mode deliberately uses the NATIVE Python lowerer
    (``_lower_kernel_to_llvm_python``) rather than the backend-dispatching
    ``lower_kernel_to_llvm``: this driver is the differential gate's PYTHON
    REFERENCE oracle, so it must produce the Python engine's .ll regardless of
    the package-default backend (which may now be the C++ engine). Pinning the
    native lowerer keeps the gate a true python-vs-cpp comparison after the
    default flip.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):
        # An emitter process prints the text's own bytes, UTF-8 with LF line
        # ends on every OS, as rocke_ir_lower_cli does: Windows would otherwise
        # write CRLF, and a consumer that hashes or compares the bytes (a
        # golden digest, the differential gate) would see different output. A
        # caller that captures the output in a stream of its own
        # (python_batch_worker's StringIO) keeps that stream as it is.
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    if len(sys.argv) < 2:
        sys.stderr.write(usage or "usage: <config_index> [ll|ir|verify|hip-case]\n")
        return 2
    idx = int(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "ll"
    flavors: list[str] = []
    if mode not in MODES:
        # The ll-at-flavors mode is not in MODES, which bespoke emitters accept
        # too (see rocke.tests.llvm_flavor_frames). Imported here rather than at
        # the top, as hip_case_text is, so that the other modes still run against
        # a reference Python root (run_diff.py --pyroot) that predates it.
        from rocke.tests import llvm_flavor_frames

        if mode != llvm_flavor_frames.LL_AT_FLAVORS_MODE:
            sys.stderr.write(f"unknown mode {mode}\n")
            return 2
        flavors = llvm_flavor_frames.flavors_of_argument(
            sys.argv[3] if len(sys.argv) > 3 else ""
        )
        if not flavors:
            sys.stderr.write(f"usage: <config_index> {mode} <flavor,...>\n")
            return 2
        sys.stdout.write(llvm_flavor_frames.LL_AT_FLAVORS_ACKNOWLEDGEMENT)
    selected = spec_fn(idx)
    if isinstance(selected, tuple):
        # A config either uses the default arch or pins its own (an arch-specific
        # kernel). Byte-identity is a property of this exact (spec, arch): both
        # engines must agree, including agreeing to reject a (spec, arch) that
        # the target does not support. There is no global arch override.
        spec, arch = selected
    else:
        spec = selected
    kernel = build_fn(spec, arch=arch)
    if flavors:
        _write_llvm_at_flavors(
            kernel, arch, flavors, llvm_flavor_frames.llvm_flavor_frame
        )
    elif mode == "ll":
        text = _native_lower(kernel, arch=arch)
        sys.stdout.write(text)
    elif mode == "ir":
        sys.stdout.write(serialize(kernel))
    elif mode == "hip-case":
        sys.stdout.write(hip_case(kernel, arch))
    else:  # verify
        sys.stdout.write("".join(str(d) + "\n" for d in verify(kernel)))
    return 0
