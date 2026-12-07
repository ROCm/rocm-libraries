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

The key is the compiled binary's own content key
(:func:`~benchmarks.common.kernel_cache.comgr_input_key` over the lowered
``ComgrInput`` -- the same content-addressing conv's ``kernel_cache.KernelCache``
uses), not ``candidate.name``/dims. Naming alone is not identity: a
``candidate.name`` is reused across every shape a shape-specialized candidate
is asked for (only the ``spec`` passed to ``build()`` makes the emitted body
shape-specific), and for a **dynamic** (AOT-generic) candidate --
``spec.dynamic is True``, see ``instances/common/batchnorm2d.py``/
``layernorm2d.py``'s ``dynamic`` spec field -- the same name additionally
collides a training and an inference dynamic candidate that build genuinely
different kernel bodies (the reduction the training path adds is not visible
in the name alone). Keying on the lowered IR/ISA/options content instead
means two builds that emit the same code always share one entry and two that
differ always get their own, regardless of what their candidates happen to be
named -- exactly the property ``norm_compile_all.py`` needs for its
"compile a dynamic candidate once, every MIOpen-driver case that resolves to
it hits the SAME cache entry" design, without depending on the name encoding
every axis that affects the body.

Building the IR to compute this key is cheap (pure Python lowering, no
COMGR/HSACO compile) -- the same two-phase split
``benchmarks.common.kernel_sweep``'s ``_emit``/``_emit_worker``/
``_compile_worker`` already uses: compute the cheap content key first, pay the
expensive HSACO compile only on a cache miss.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

from benchmarks.common.kernel_cache import comgr_input_key
from benchmarks.common.norm_bench_common import compile_candidate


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
    path = Path(cache_dir) / f"{key}.pkl"
    if path.is_file():
        with path.open("rb") as fh:
            return pickle.load(fh)

    artifact = compile_candidate(spec, candidate, arch=arch)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per writer (pid), not a single shared ``.pkl.tmp`` name: two
    # processes racing the same cache miss (common under
    # norm_compile_all.py's many parallel workers) must not clobber each
    # other's temp file before the atomic rename.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        pickle.dump(artifact, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)  # atomic: a reader never observes a partial file
    return artifact
