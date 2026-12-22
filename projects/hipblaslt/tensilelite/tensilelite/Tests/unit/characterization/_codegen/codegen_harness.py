################################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
################################################################################
"""Shared CPU-only codegen-emit harness for the characterization suites.

This is *not* a test module (no ``test_`` prefix, not collected). It drives the
real TensileLite assembly emitter end-to-end **without a GPU**:

    logic YAML  ->  parseLibraryLogicFile  ->  Solution(s)
                ->  generateKernelObjectsFromSolutions  ->  kernel dict(s)
                ->  KernelWriterAssembly.getSourceFileString  ->  assembly text

Every kernel is emitted in-process with native rocisa.

Only the *emit* is exercised here; assembling to a code object (amdclang++) and
running on hardware are deliberately out of scope. The emitted text is
deterministic given a pinned toolchain/ISA once random label suffixes are
canonicalized (see :func:`canonicalize_asm`), which makes it an ideal golden
target for the codegen surface (``KernelWriterAssembly``, ``KernelWriter``,
``Components/*``, ``Asm*``).

Usage from a suite::

    from codegen_harness import emit_kernels_from_logic
    results = emit_kernels_from_logic(LOGIC_PATH)      # [(basename, canon_src, err), ...]

The expensive toolchain/cap-map build is cached process-wide so many suites
share one construction.
"""

import contextlib
import copy
import functools
import re
import shutil

from rocisa_test_state import preserve_rocisa_kernel_state
from toolchain_test_helpers import shared_assembler, shared_full_isa_info_map

# --- assembly canonicalization ---------------------------------------------

# The emitter tags branch/loop labels with a random 16-char [A-Z0-9] suffix
# (e.g. ``label_NoBranch_T8JHFHKM7BO5OHXW``). That suffix is the *only* source
# of run-to-run nondeterminism in the emitted text. We map each distinct random
# token to a stable sequential id by first-appearance order, which preserves the
# label<->reference correspondence while removing the randomness.
_RANDOM_LABEL_SUFFIX = re.compile(r"_[A-Z0-9]{16}\b")

# The WMMA matrix-reuse operand (`... matrix_a_reuse` / `matrix_b_reuse`) is a
# performance hint whose *presence* is rendered from rocisa's internal MMA
# scheduler state, which carries across kernels in a process. So the same kernel
# emits the hint or not depending on emit order / warm-state — a benign,
# correctness-neutral churn (like register numbering). We strip it so goldens
# key on the stable structure. Documented as a pinned finding in resistance.md.
_MATRIX_REUSE = re.compile(r" matrix_[ab]_reuse\b")

# InsertClusterBarrierPass::makeRandomHash uses 16 ASCII letters/digits.
# RegionClonePass can wrap these labels as label_<spec>_<original>_<index>.
_CLUSTER_BARRIER_LABEL_HASH = re.compile(
    r"(?<![\w.$])((?:label_[A-Za-z0-9_]+_)?label_skipCBPreSignal_(?:LCL_)?"
    r"|label_[A-Za-z0-9_]+?_CBWaveNz_)([A-Za-z0-9]{16})(?=(?:_[0-9]+)*(?![\w.$]))"
)


def normalize_cluster_barrier_labels(text: str) -> str:
    """Replace cluster-barrier hashes in raw assembly by first-appearance order.

    Run before canonicalize_asm, which recognizes only uppercase letters and digits.
    """
    ids: dict[str, int] = {}

    def replace(match: re.Match[str]) -> str:
        prefix, suffix = match.groups()
        return f"{prefix}L{ids.setdefault(suffix, len(ids))}"

    return _CLUSTER_BARRIER_LABEL_HASH.sub(replace, text)


def canonicalize_asm(text):
    """Return ``text`` with random label suffixes replaced by stable ids.

    Deterministic and order-preserving: the Nth *distinct* random suffix seen
    becomes ``_LBL{N}`` everywhere it appears, so a label definition and its
    branch targets stay consistent.
    """
    if text is None:
        return None
    if isinstance(text, (bytes, bytearray)):
        text = text.decode(errors="replace")
    text = _MATRIX_REUSE.sub("", text)
    mapping = {}

    def _repl(m):
        tok = m.group(0)
        if tok not in mapping:
            mapping[tok] = f"_LBL{len(mapping)}"
        return mapping[tok]

    return _RANDOM_LABEL_SUFFIX.sub(_repl, text)


# --- toolchain / cap-map (cached) ------------------------------------------


@functools.lru_cache(maxsize=1)
def _toolchain():
    """The shared assembler and read-only map covering every supported ISA."""
    return shared_assembler(), shared_full_isa_info_map()


def get_assembler():
    return _toolchain()[0]


def get_isa_info_map():
    return _toolchain()[1]


# --- global-state isolation -------------------------------------------------
#
# Parsing a logic file / deriving a Solution mutates process-global state
# (``globalParameters`` and ``validParameters["ISA"]`` via
# ``assignGlobalParameters``). Left unrestored, that leaks into unrelated tests
# (e.g. ``test_validateParameterTypes`` compares a precomputed type map against
# a fresh one over ``validParameters``). Wrap every emit in this context so the
# harness is a no-op on shared state.


@contextlib.contextmanager
def _isolated_globals():
    from tensilelite.Common.GlobalParameters import globalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved_gp = copy.deepcopy(dict(globalParameters))
    saved_vp = copy.deepcopy(dict(validParameters))
    with preserve_rocisa_kernel_state():
        try:
            yield
        finally:
            globalParameters.clear()
            globalParameters.update(saved_gp)
            validParameters.clear()
            validParameters.update(saved_vp)


def _init_rocisa_for(kernel):
    """Initialize the rocIsa singleton for ``kernel``'s own ISA + wavefront.

    The singleton is process-global; whichever arch emitted last sets its
    state. Re-initializing per kernel makes each emit independent of order, so
    the goldens are stable whether a suite runs alone or after others.
    """
    import rocisa

    isa = tuple(kernel["ISA"])
    wavefront = kernel["WavefrontSize"]
    asmpath = shutil.which("amdclang++") or "/usr/bin/amdclang++"
    ri = rocisa.rocIsa.getInstance()
    ri.init(isa, asmpath)
    ri.setKernel(isa, wavefront)
    return ri


# The gfx942/gfx950 basename fixtures include non-default StreamKAtomic and
# MbskPrefetchMethod tags because these controls change the emitted assembly.
# Compiler context: AMD clang 23.0.0git, ROCm llvm-project aa451e1fe6a7.
# --- solution / kernel emit -------------------------------------------------


def _solutions_from_logic_unguarded(logic_path):
    import tensilelite.LibraryIO as L

    asm = get_assembler()
    lib = L.parseLibraryLogicFile(str(logic_path), asm, False, False, False, get_isa_info_map(), False)
    sols = lib.solutions
    return list(sols.values()) if isinstance(sols, dict) else list(sols)


def solutions_from_logic(logic_path):
    """Parse a logic YAML into a list of fully-derived ``Solution`` objects.

    Runs under global-state isolation so it does not leak into other tests.
    """
    with _isolated_globals():
        return _solutions_from_logic_unguarded(logic_path)


def _prepare_kernel(kernel, splitGSU=False):
    """Set the per-kernel fields ``writeSolutionsAndKernels`` sets before emit."""
    from tensilelite.SolutionStructs.Naming import getKernelFileBase

    base = getKernelFileBase(splitGSU, kernel)
    kernel["BaseName"] = base
    return base


_GFX1250 = (12, 5)


def _result_tuple(base, res, canonical):
    src = res.src
    if canonical:
        src = canonicalize_asm(src)
    elif isinstance(src, (bytes, bytearray)):
        src = src.decode(errors="replace")
    return base, src, res.err


def _emit_in_process(kwa, kernel, splitGSU, canonical):
    from tensilelite.create_library.run import processKernelSource

    ri = _init_rocisa_for(kernel)
    base = _prepare_kernel(kernel, splitGSU)
    res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), splitGSU, kernel)
    return _result_tuple(base, res, canonical)


def emit_prepared_kernels(kwa, kernels, splitGSU=False, canonical=True):
    """Return ``[(basename, source, err), ...]`` by emitting each kernel in-process."""
    return [_emit_in_process(kwa, kernel, splitGSU, canonical) for kernel in kernels]


def emit_one_kernel(kwa, kernel, splitGSU=False, canonical=True):
    """Emit one kernel with the same ISA split as :func:`emit_prepared_kernels`."""
    return emit_prepared_kernels(kwa, [kernel], splitGSU=splitGSU, canonical=canonical)[0]


def run_where_backend_matches_isa(isa, fn, *args):
    """Run ``fn(*args)`` in-process; native rocisa handles every ISA."""
    return fn(*args)


def emit_kernels_from_logic(logic_path, splitGSU=False, canonical=True, limit=None,
                            global_overrides=None, with_kernels=False, select=None):
    """Emit assembly for every unique kernel produced by ``logic_path``.

    Returns a list of ``(basename, source, err)`` tuples, sorted by basename for
    stable ordering. ``source`` is canonicalized assembly text when
    ``canonical`` is True (the default). ``err`` is the emitter return code
    (0 == ok); a nonzero ``err`` is itself real covered behavior worth pinning.

    ``limit`` caps the number of kernels emitted (after a stable sort by kernel
    name) — used to draw a few representative kernels from very large tuned
    logic files (e.g. the StreamK corpus) without emitting thousands.

    ``global_overrides`` sets ``globalParameters`` entries for this emit only, before the
    solutions derive, since derivation reads some of them; ``with_kernels`` appends each emitted kernel object to its tuple. ``select``
    maps the derived kernel list to the kernels to emit, after ``limit``.
    """
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.Common.GlobalParameters import globalParameters
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.SolutionStructs.Naming import getKernelFileBase

    asm = get_assembler()

    with _isolated_globals():
        globalParameters.update(global_overrides or {})
        sols = _solutions_from_logic_unguarded(logic_path)
        kernels = generateKernelObjectsFromSolutions(sols)
        if limit is not None:
            # stable subset by kernel name so the cap is deterministic
            kernels = sorted(kernels, key=lambda k: getKernelFileBase(splitGSU, k))[:limit]
        if select is not None:
            kernels = select(kernels)
        kwa = KernelWriterAssembly(asm, DebugConfig())
        results = emit_prepared_kernels(kwa, kernels, splitGSU=splitGSU, canonical=canonical)
        if with_kernels:
            results = [result + (kernel,) for result, kernel in zip(results, kernels)]

    results.sort(key=lambda t: t[0])
    return results


def emit_one(logic_path, index=0, canonical=True):
    """Convenience: emit a single kernel's (basename, source, err)."""
    return emit_kernels_from_logic(logic_path, canonical=canonical)[index]


def emit_helpers_from_logic(logic_path):
    """Emit the *helper* kernels (beta-only, conversion, activation-enum, …) for
    the solutions in ``logic_path``.

    These are the HIP C++ kernels written into Kernels.cpp alongside the asm
    GEMM kernels — a separate emit path (``KernelWriterBetaOnly`` /
    ``KernelWriterConversion`` / ``KernelWriterModules``) from the assembly one.
    Returns a sorted list of ``(name, err)`` tuples. The source is HIP C++ (no
    MMA scheduler state) but we still key the golden on identity + return code
    for consistency with the asm suites.
    """
    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions,
        generateKernelHelperObjects,
    )

    asm = get_assembler()
    out = []
    with _isolated_globals():
        sols = _solutions_from_logic_unguarded(logic_path)
        kernels = generateKernelObjectsFromSolutions(sols)
        khos = generateKernelHelperObjects(kernels, str(asm.path), get_isa_info_map())
        for ko in khos:
            name = ko.getKernelName()
            err, _src = ko.getSourceFileString()
            ko.getHeaderFileString()  # exercise header emit too
            out.append((name, err))
    return sorted(out)
