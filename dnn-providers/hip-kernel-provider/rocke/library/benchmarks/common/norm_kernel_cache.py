# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-disk ``KernelArtifact`` cache for the norm2d/batchnorm2d AOT sweeps.

``norm_bench_common``'s docstring explains why this family has no persistent
HSACO cache dir like conv's ``kernel_cache.KernelCache``: its candidate space
is normally a few dozen entries, cheap enough to just compile on demand. That
assumption breaks for batchnorm2d's ``n_groups > 1`` masked tail on large-C
shapes, where the candidate count runs into the hundreds -- compiling all of
them inline, inside a GPU-device-pinned shard worker (``run_norm_shards.py``),
serializes CPU-bound compile time behind 8-way GPU parallelism and starves it
of the other ~248 idle cores on an 8-GPU box. The fix is the same shape conv
already uses (``benchmark_implicit_gemm_conv.py``'s ``--compile-all`` /
``--run-from-cache``): compile once, across as many CPU workers as the box
has (``norm_compile_all.py``), then have the GPU-pinned run phase load
already-built artifacts instead of building them.

``KernelArtifact`` (``rocke.helpers.compile.KernelArtifact``) is a plain
``@dataclass`` of picklable data (a frozen ``KernelDef`` IR tree, IR/LLVM
text, hsaco bytes, timings) built before any GPU/HIP handle exists, so the
cache is just ``pickle.dump``/``pickle.load`` of the whole object -- no need
to reconstruct a ``KernelLauncher`` from raw hsaco+signature separately; every
existing caller already does ``KernelLauncher.from_artifact(artifact)``, which
keeps working unchanged on an unpickled artifact.

The key of :func:`compile_candidate_cached` is the compiled binary's own
content key (:func:`~benchmarks.common.kernel_cache.comgr_input_key` over the
lowered ``ComgrInput`` -- the same content-addressing conv's
``kernel_cache.KernelCache`` uses), not ``candidate.name``/dims. Naming alone is
not identity: a ``candidate.name`` is reused across every shape a
shape-specialized candidate is asked for (only the ``spec`` passed to
``build()`` makes the emitted body shape-specific), and for a **dynamic**
(AOT-generic) candidate -- ``spec.dynamic is True``, see
``instances/common/batchnorm2d.py``/``layernorm2d.py``'s ``dynamic`` spec
field -- the same name additionally collides a training and an inference
dynamic candidate that build genuinely different kernel bodies. Keying on the
lowered IR/ISA/options content instead means two builds that emit the same
code always share one entry and two that differ always get their own,
regardless of what their candidates happen to be named -- exactly the property
``norm_compile_all.py`` needs for its "compile a dynamic candidate once, every
MIOpen-driver case that resolves to it hits the SAME cache entry" design.

Building the IR to compute this key is cheap (pure lowering, no COMGR/HSACO
compile) -- the same two-phase split ``benchmarks.common.kernel_sweep``'s
``_emit``/``_emit_worker``/``_compile_worker`` already uses: compute the cheap
content key first, pay the expensive HSACO compile only on a cache miss.

The multi-kernel helpers below (split, NHWC, read-once, backward statistics
pass) key on their kernel names plus :func:`_code_digest` (kernel ABI string,
``rocke`` source tree, lowering backend, engine binaries, LLVM flavor), so a
code change is a miss there too.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path
from typing import Any

from benchmarks.common.kernel_cache import comgr_input_key
from benchmarks.common.norm_bench_common import compile_candidate


def _code_digest() -> str:
    """Digest of everything a cached artifact is built from.

    The batchnorm kernel ABI string (explicitly, so a signature change can never
    reuse an entry even if a kernel keeps its name), the whole ``rocke`` Python
    source tree (builders, helpers, lowerers), the lowering backend (``resolve_backend()``: the default lowers in the C++
    engine, ``ROCKE_BACKEND=python`` in Python), the C++ engine binaries
    themselves and the LLVM flavor the IR is lowered for. Part of every key, so
    a change to a builder, a shared helper, the lowerer, the backend, a rebuilt
    engine or the toolchain flavor is a cache miss instead of serving the old
    binary under an unchanged candidate name.
    """
    global _SOURCE_DIGEST
    if _SOURCE_DIGEST is None:
        import rocke

        root = Path(rocke.__file__).resolve().parent
        h = hashlib.sha1()
        for p in sorted(root.rglob("*.py")):
            h.update(p.relative_to(root).as_posix().encode("utf-8"))
            h.update(p.read_bytes())
        _SOURCE_DIGEST = h.hexdigest()[:12]
    from rocke.core.backend import resolve_backend

    from rocke.dispatch.families.batchnorm import BATCHNORM_ABI_VERSION

    return (
        f"{BATCHNORM_ABI_VERSION}|{_SOURCE_DIGEST}|{resolve_backend()}"
        f"|{_engine_digest()}|{_llvm_flavor()}"
    )


_ENGINE_MODULES = ("rocke_engine", "rocke_library_engine")


def _engine_digest() -> str:
    """Once-per-process digest of the C++ engine files ``import_engine()`` would
    load (``none`` when no engine is importable, e.g. under ``ROCKE_BACKEND=python``
    without a build). The files are located without importing them."""
    global _ENGINE_DIGEST
    if _ENGINE_DIGEST is None:
        import importlib.util

        h = hashlib.sha1()
        found = False
        for name in _ENGINE_MODULES:
            try:
                spec = importlib.util.find_spec(name)
            except (ImportError, ValueError):
                spec = None
            origin = getattr(spec, "origin", None)
            if origin and Path(origin).is_file():
                found = True
                h.update(name.encode("utf-8"))
                with open(origin, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
        _ENGINE_DIGEST = h.hexdigest()[:12] if found else "none"
    return _ENGINE_DIGEST


def _llvm_flavor() -> str:
    """The LLVM flavor lowering would pick now: ``ROCKE_LLVM_FLAVOR`` when set,
    else the flavor of the compiler rocKE's discovery loads (``unresolved`` if it
    cannot be determined, e.g. no COMGR and no ``ROCKE_LLVM_FLAVOR``)."""
    env = os.environ.get("ROCKE_LLVM_FLAVOR", "")
    if env:
        return env
    from rocke.core.llvm_profile import measured_flavor_for_llvm
    from rocke.runtime.comgr import loaded_compiler_info

    try:
        info = loaded_compiler_info()
    except Exception:  # noqa: BLE001 - key input only; compile reports the real error
        return "unresolved"
    if info is None or info.llvm_version is None:
        return "unresolved"
    major = info.llvm_version[0]
    return measured_flavor_for_llvm(major) or f"major{major}"


_SOURCE_DIGEST: "str | None" = None
_ENGINE_DIGEST: "str | None" = None


def _load_or_compile(path: Path, name: str, build) -> Any:
    """Return the pickled artifact at *path*; on a miss run ``build()`` (honouring
    ``ROCKE_NORM_CACHE_ONLY=1``, which turns a miss into an error) and store it."""
    if path.is_file():
        with path.open("rb") as fh:
            return pickle.load(fh)
    if os.environ.get("ROCKE_NORM_CACHE_ONLY") == "1":
        raise RuntimeError(
            f"AOT cache miss (ROCKE_NORM_CACHE_ONLY=1): {name} -> {path}"
        )
    artifact = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".pkl.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        pickle.dump(artifact, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)  # atomic: a reader never observes a partial file
    return artifact


def _hashed_path(cache_dir: str, prefix: str, raw: str) -> Path:
    digest = hashlib.sha1(f"{raw}|{_code_digest()}".encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / f"{prefix}{digest}.pkl"


def cache_key(*, family: str, candidate: Any, spec: Any, arch: str) -> str:
    """Content key for one ``(candidate, spec)`` pair's compiled binary.

    Builds and lowers the kernel (cheap -- see the module docstring) purely
    to hash what it would compile to; the caller still owns the actual
    (expensive) compile on a miss.
    """
    from rocke.helpers.compile import lower_kernel_for_comgr

    kernel_def = candidate.build(spec, arch)
    comgr_input = lower_kernel_for_comgr(kernel_def, arch=arch)
    digest = comgr_input_key(comgr_input)
    return f"{family}_{digest}"


def compile_candidate_cached(
    spec: Any,
    candidate: Any,
    *,
    arch: str,
    cache_dir: str,
    family: str,
    **_ignored: Any,
):
    """Load *candidate*'s ``KernelArtifact`` from *cache_dir*, compiling + caching on a miss.

    ``**_ignored`` accepts (and drops) a caller's leftover ``dims``/``dtype``
    kwargs from before this cache keyed on compiled content instead of case
    shape -- neither affects the key or the build now, only ``spec`` does.
    """
    key = cache_key(family=family, candidate=candidate, spec=spec, arch=arch)
    return _load_or_compile(
        Path(cache_dir) / f"{key}.pkl",
        candidate.name,
        lambda: compile_candidate(spec, candidate, arch=arch),
    )


def compile_split_cached(
    cand: Any,
    kind: str,
    *,
    dtype: str,
    arch: str,
    cache_dir: str,
    out_dtype: str = "",
):
    """Load / build one kernel (``kind`` = ``"reduce"`` or ``"apply"``) of a
    dynamic split candidate. The key is the kernel name alone (shape- and
    split-plan-free): the split geometry is a runtime kernarg."""
    from rocke.helpers.compile import compile_kernel

    spec = cand.spec(dtype, arch, out_dtype)
    kname = spec.kernel_name(kind)
    raw = f"batchnorm2d_split|dynamic|{dtype}|{arch}|{cand.name}|{kname}"

    def build():
        kdef = (
            cand.build_reduce(spec, arch)
            if kind == "reduce"
            else cand.build_apply(spec, arch)
        )
        return compile_kernel(kdef, arch=arch)

    return _load_or_compile(
        _hashed_path(cache_dir, "batchnorm2d_split_", raw), kname, build
    )


def compile_nhwc_cached(
    cand: Any,
    kind: str,
    *,
    dtype: str,
    arch: str,
    cache_dir: str,
    out_dtype: str = "",
):
    """Load / build one kernel of an NHWC candidate. The key is the candidate and
    kernel name alone (both inference statistic forms share one kernel): shape and
    launch plan are runtime kernel arguments."""
    from rocke.helpers.compile import compile_kernel

    spec = cand.spec(dtype, arch, out_dtype)
    kname = spec.kernel_name(kind)
    raw = f"batchnorm2d_nhwc|dynamic|{dtype}|{arch}|{cand.name}|{kname}"
    return _load_or_compile(
        _hashed_path(cache_dir, "batchnorm2d_nhwc_", raw),
        kname,
        lambda: compile_kernel(cand.build(kind, spec, arch), arch=arch),
    )


def compile_mcw_cached(
    cand: Any, *, dtype: str, arch: str, cache_dir: str, out_dtype: str = ""
):
    """Load / build the kernel of a multi-channel-per-wave candidate. The key is the
    candidate and kernel name alone: the shape is a runtime kernel argument."""
    from rocke.helpers.compile import compile_kernel

    spec = cand.spec(dtype, arch, out_dtype)
    kname = spec.kernel_name()
    raw = f"batchnorm2d_mcw|dynamic|{dtype}|{arch}|{cand.name}|{kname}"
    return _load_or_compile(
        _hashed_path(cache_dir, "batchnorm2d_mcw_", raw),
        kname,
        lambda: compile_kernel(cand.build("fused", spec, arch), arch=arch),
    )


def compile_ro_cached(
    cand: Any, *, dtype: str, arch: str, cache_dir: str, out_dtype: str = ""
):
    """Load / build the kernel of a read-once candidate. The key is the candidate
    and kernel name alone: shape and launch plan are runtime kernel arguments."""
    from rocke.helpers.compile import compile_kernel

    spec = cand.spec(dtype, arch, out_dtype)
    kname = spec.kernel_name("bwd" if cand.backward else "train")
    raw = f"batchnorm2d_ro|dynamic|{dtype}|{arch}|{cand.name}|{kname}"
    return _load_or_compile(
        _hashed_path(cache_dir, "batchnorm2d_ro_", raw),
        kname,
        lambda: compile_kernel(cand.build(spec), arch=arch),
    )


def compile_bwd_stats_cached(rplan: Any, *, dtype: str, arch: str, cache_dir: str):
    """Load / build the kernels of the statistics pass of a backward candidate (the
    training twin ``rplan.stats_candidate`` of :func:`bwd_recompute_plan`), in
    launch order. Same keys as the forward sweeps use for these kernels: the pass
    is the ordinary training kernel launched with a null ``Y``."""
    from rocke.dispatch.families import batchnorm as dsp

    twin = rplan.stats_candidate
    if twin is None:  # fused kernel: no statistics pass
        return []
    kw = {"dtype": dtype, "arch": arch, "cache_dir": cache_dir}
    if isinstance(twin, dsp.BatchNormSplitCandidate):
        return [compile_split_cached(twin, kd, **kw) for kd in ("reduce", "apply")]
    if isinstance(twin, dsp.BatchNormNhwcCandidate):
        return [compile_nhwc_cached(twin, kd, **kw) for kd in twin.kinds]
    if isinstance(twin, dsp.BatchNormMcwCandidate):
        return [compile_mcw_cached(twin, **kw)]
    if isinstance(twin, dsp.BatchNormRoCandidate):
        return [compile_ro_cached(twin, **kw)]
    # one-block dynamic: the kernel does not depend on the shape
    probe = dsp.BatchNormRequest(n=8, c=8, h=1, w=1, arch=arch, dtype=dtype)
    return [
        compile_candidate_cached(
            twin.select_spec(probe),
            twin,
            arch=arch,
            cache_dir=cache_dir,
            family="batchnorm2d",
            dims={"n": 8, "c": 8, "h": 1, "w": 1, "training": True},
            dtype=dtype,
        )
    ]
