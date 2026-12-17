# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""One-shot `IR -> LLVM IR -> HSACO` compile pipeline.

`compile_kernel(kernel)` is the most-common end of the pipeline: it
takes a `KernelDef` produced by an instance builder and returns a
`KernelArtifact` containing:

  - `kernel`        : the original `KernelDef`
  - `ir_text`       : MLIR-style textual IR dump (for inspection)
  - `llvm_text`     : the AMDGPU LLVM IR text the comgr toolchain
                      consumes
  - `hsaco`         : the assembled HSA code object as bytes
  - `timings`       : per-stage `time.perf_counter()` measurements in
                      milliseconds (`ir_build`, `ir_lower_llvm`,
                      `comgr_bc`, `comgr_relocatable`, `comgr_executable`,
                      `total`)

Use `compile_kernel(...)` from a kernel-author script when:

  - You want to *run* the kernel: feed `artifact.hsaco` into
    `rocke.runtime.Runtime.load_module()`.

  - You want to *inspect* the lowered IR: write `artifact.llvm_text`
    next to a `.ll` file and run `llc -mtriple=amdgcn-amd-amdhsa
    -mcpu=gfx950 ...` or feed it through `clang -x ir -target ...`.

  - You want to *measure* codegen time without the per-call overhead
    of re-importing the comgr ctypes wrapper: the helper memoises the
    comgr load.

Existing callers choose targets before calling this module:

  - ``library/builders/common/bake_off_direct_conv_4c.py`` forwards ``--isa`` as
    ``isa=`` when present; otherwise it forwards ``--arch`` (default ``gfx950``).
  - ``benchmark/gemm/fp16_rcr_sweep.py`` starts with ``--arch`` or
    ``GemmSweepConfig.arch``, carries it through dispatch records, then passes
    it as ``arch=`` in ``compile_variant``.
  - ``instances/common/moe_sorting.py`` resolves ``MoeSortingLauncher.arch``
    before compilation: an explicit value wins; otherwise ``get_device_arch()``
    queries HIP, with ``gfx950`` as the fallback if discovery fails.

With ``arch=``, ``compile_kernel`` builds the COMGR ISA name from
``ArchTarget.isa_triple`` and the derived compiler target. With neither argument,
it uses its own ``isa="amdgcn-amd-amdhsa--gfx950"`` default without querying HIP.

Example with a fixed target:

    from rocke.helpers import compile_kernel
    artifact = compile_kernel(kernel, arch="gfx950")
    print(f"codegen total {artifact.timings['total']:.2f} ms")
    Path("out.hsaco").write_bytes(artifact.hsaco)

A builder whose launch needs more than one kernel (a split-KV decode and the
kernel merging its splits, say) returns a :class:`KernelModule` instead: the
primary kernel plus role-keyed companions. :func:`compile_module` lowers each
kernel exactly as ``compile_kernel`` would and links them into ONE code object
that exports every symbol:

    module = KernelModule(primary=decode, companions={"merge": merge})
    artifact = compile_module(module, arch="gfx11-generic")
    artifact.kernel_name        # decode.name
    artifact.companion_names    # {"merge": merge.name}
"""

from __future__ import annotations

import contextvars
import functools
import re
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from ..core.arch import (
    ArchTarget,
    arch_from_isa,
    base_arch_from_target_id,
    compiler_target_for_llvm_major,
    known_arches,
    target_id_from_isa,
)
from ..core.codegen_policy import codegen_policy_for_kernel
from ..core.ir import KernelDef
from ..core.ir_print import print_ir
from ..core.lower_hip import lower_kernel_to_hip
from ..core.lower_llvm import _lower_kernel_to_llvm_python
from ..core.passes import PassStats, optimize_kernel
from ..runtime.comgr import (
    build_hsaco_from_llvm_ir,
    build_hsaco_from_llvm_modules,
    loaded_compiler_info,
    require_options_accepted,
)

# Kernel attribute (bool) a builder sets on a kernel whose code generation
# depends on what the compiling process compiled before (it emits
# ``iglp_opt(1)``; see ``build_hsaco_from_llvm_ir``): ``compile_kernel`` then
# compiles it in a fresh process. Compile policy only: no lowerer reads it, so
# the LLVM IR is the same with or without it.
COMGR_FRESH_PROCESS_ATTR = "comgr_fresh_process"


@dataclass
class KernelArtifact:
    """Output from ``compile_kernel`` or ``compile_kernel_via_hip``.

    ``isa`` records the COMGR ISA name for the compiler target used to build
    ``hsaco``, including any target features. It is not a device query result.
    ``options`` records the COMGR options it was compiled with (empty from
    ``compile_kernel_via_hip``, which does not compile through COMGR).
    """

    kernel: KernelDef
    ir_text: str
    llvm_text: str
    hsaco: bytes
    timings: Dict[str, float] = field(default_factory=dict)
    pass_stats: PassStats = field(default_factory=PassStats)
    isa: str = "amdgcn-amd-amdhsa--gfx950"
    options: Tuple[str, ...] = ()

    @property
    def kernel_name(self) -> str:
        return self.kernel.name

    @property
    def hsaco_bytes(self) -> int:
        return len(self.hsaco)


class KernelCompiler(Protocol):
    """A compiler :func:`use_compiler` routes :func:`compile_kernel` to: called with
    the kernel and the keyword arguments the caller gave ``compile_kernel``, it
    returns the :class:`KernelArtifact` ``compile_kernel`` returns."""

    def __call__(self, kernel: KernelDef, /, **options: Any) -> KernelArtifact: ...


# The compiler use_compiler routes compile_kernel to, in its scope.
_compiler_override: contextvars.ContextVar[KernelCompiler | None] = (
    contextvars.ContextVar("rocke_compiler_override", default=None)
)


@contextmanager
def use_compiler(compiler: KernelCompiler) -> Iterator[None]:
    """Context: each :func:`compile_kernel` call inside returns
    ``compiler(kernel, **options)``, ``options`` being the keyword arguments the
    caller gave, instead of lowering and compiling. A run that records launches
    without a GPU hands it a stand-in that returns an artifact holding a
    placeholder code object. While ``compiler`` runs, ``compile_kernel``
    compiles for real, so a compiler that only watches (counts the kernels, say)
    can hand the call on to it. The previous compiler is back on exit, also when
    the body raises; scopes nest, and each thread or task sees only its own (a
    context variable)."""
    token = _compiler_override.set(compiler)
    try:
        yield
    finally:
        _compiler_override.reset(token)


def _routed_by_use_compiler(
    compile_fn: Callable[..., KernelArtifact],
) -> Callable[..., KernelArtifact]:
    """``compile_fn``, or inside :func:`use_compiler` the scope's compiler, called
    with the same kernel and keyword arguments; the one place a call is handed on."""

    @functools.wraps(compile_fn)
    def compile_or_route(kernel: KernelDef, /, **options: Any) -> KernelArtifact:
        compiler = _compiler_override.get()
        if compiler is None:
            return compile_fn(kernel, **options)
        token = _compiler_override.set(None)
        try:
            return compiler(kernel, **options)
        finally:
            _compiler_override.reset(token)

    return compile_or_route


@_routed_by_use_compiler
def compile_kernel(
    kernel: KernelDef,
    *,
    arch: Optional[str] = None,
    isa: str = "amdgcn-amd-amdhsa--gfx950",
    capture_ir_text: bool = True,
    optimize_ir: bool = False,
    backend: Optional[str] = None,
    spec: Optional[object] = None,
) -> KernelArtifact:
    """Lower `kernel` to a `KernelArtifact` ready for HIP module load.

    Pass a target ID through `arch`, such as ``"gfx942"`` or ``"gfx1250-strict"``.
    Alternatively, pass a COMGR ISA name through `isa`, such as
    ``"amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-"``. `arch` takes precedence;
    if neither is supplied, the target is ``gfx950``. This function does not
    query a GPU; callers may resolve `arch` from HIP before calling it. See the
    module docstring for examples of CLI, configuration, and launcher inputs.

    The target helpers remove profile suffixes such as ``-strict`` from the
    compiler target and retain features such as ``:sramecc+:xnack-``. The base
    architecture selects rocKE lowering. A processor that the compiler COMGR
    loads was measured not to accept is compiled for the generic target its
    catalog row points at, with a warning, or refused with ``ValueError`` when
    there is none (see :func:`~rocke.core.arch.compiler_target_for_llvm_major`).
    The loaded compiler decides this, not ``ROCKE_LLVM_FLAVOR``, which only
    chooses the emitted IR's conventions. A COMGR compiler whose version is
    unknown or newer than every qualified lane leaves the processor's name
    unchanged; building then refuses that compiler with COMGR's own error. The
    resulting COMGR ISA name is passed to `build_hsaco_from_llvm_ir` and
    recorded in `KernelArtifact.isa`. COMGR checks compiler support when
    compilation runs.

    `capture_ir_text` controls whether the MLIR-style textual dump is
    populated. Disable for tight sweep loops where the dump is
    discarded.

    `backend` selects which engine produces the lowered AMDGPU ``.ll``:
    ``"python"`` (the native lowerer, byte-identical to the historical
    path), ``"cpp"`` (serialize the kernel and lower it through the C++
    engine), or ``"both"`` (lower with both and assert byte-equality,
    returning the Python result). When unset, the ``ROCKE_BACKEND``
    environment variable is consulted, else the package default (currently
    the **C++** engine). The cpp/both paths are **family-agnostic**: they
    lower from the built kernel's serialized ``ck.dsl.ir/v1`` IR, so no
    per-family wiring is needed (the legacy ``spec`` argument is accepted
    for backward compatibility but is no longer consulted).

    A kernel carrying ``COMGR_FRESH_PROCESS_ATTR`` is compiled in a fresh
    process (``build_hsaco_from_llvm_ir(..., fresh_process=True)``); every
    other kernel compiles in this process.

    A kernel whose COMGR options include a ``-mllvm`` option the loaded
    compiler does not accept raises
    :class:`~rocke.runtime.compiler_options.CompilerOptionNotAccepted` (a
    ``ValueError``) before anything is lowered or compiled.

    Inside :func:`use_compiler` the call goes to that scope's compiler instead.
    """
    _lower_arch, isa = _resolve_compile_target(arch, isa)
    options = accepted_comgr_options(kernel)

    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    pass_stats = optimize_kernel(kernel) if optimize_ir else PassStats()
    t_pass = time.perf_counter()
    ir_text = print_ir(kernel) if capture_ir_text else ""
    t1 = time.perf_counter()
    llvm_text = _lower_llvm_via_backend(
        kernel, arch=_lower_arch, backend=backend, spec=spec
    )
    t2 = time.perf_counter()
    hsaco, comgr_t = build_hsaco_from_llvm_ir(
        llvm_text,
        isa=isa,
        options=options,
        fresh_process=bool(kernel.attrs.get(COMGR_FRESH_PROCESS_ATTR)),
    )
    t3 = time.perf_counter()

    timings["ir_opt"] = (t_pass - t0) * 1000.0
    timings["ir_build"] = (t1 - t_pass) * 1000.0
    timings["ir_lower_llvm"] = (t2 - t1) * 1000.0
    timings["comgr_bc"] = comgr_t.bc * 1000.0
    timings["comgr_relocatable"] = comgr_t.relocatable * 1000.0
    timings["comgr_executable"] = comgr_t.executable * 1000.0
    timings["total"] = (t3 - t0) * 1000.0

    return KernelArtifact(
        kernel=kernel,
        ir_text=ir_text,
        llvm_text=llvm_text,
        hsaco=hsaco,
        timings=timings,
        pass_stats=pass_stats,
        isa=isa,
        options=tuple(options),
    )


# A companion role names metadata fields (`<role>_symbol`, `<role>_signature`)
# in packaged descriptors, so it is held to a lowercase identifier.
_COMPANION_ROLE = re.compile(r"[a-z][a-z0-9_]*\Z")


@dataclass(frozen=True)
class KernelModule:
    """Several kernels that ship, load and launch as ONE code object.

    ``primary`` is the kernel a catalog descriptor names as its symbol.
    ``companions`` maps a role -- a lowercase identifier such as ``"merge"`` --
    to each further kernel the same object exports. A host that launched the
    primary from a loaded module finds a companion in that same module by its
    name; packaged descriptors carry it as ``<role>_symbol`` metadata.

    Every kernel name must be distinct (they share one symbol table), and there
    must be at least one companion: a lone kernel is a plain ``KernelDef``.
    """

    primary: KernelDef
    companions: Mapping[str, KernelDef]

    def __post_init__(self) -> None:
        if not isinstance(self.primary, KernelDef):
            raise TypeError(
                f"KernelModule.primary must be a KernelDef, not "
                f"{type(self.primary).__name__}"
            )
        companions = dict(self.companions)
        if not companions:
            raise ValueError(
                "KernelModule needs at least one companion; return the KernelDef "
                "itself for a single kernel"
            )
        for role, kernel in companions.items():
            if not isinstance(role, str) or not _COMPANION_ROLE.match(role):
                raise ValueError(
                    f"companion role {role!r} must be a lowercase identifier "
                    f"([a-z][a-z0-9_]*): it names descriptor metadata fields"
                )
            if not isinstance(kernel, KernelDef):
                raise TypeError(
                    f"companion {role!r} must be a KernelDef, not "
                    f"{type(kernel).__name__}"
                )
        names = [self.primary.name] + [k.name for k in companions.values()]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(
                f"KernelModule kernels share the name(s) {repeated}; one code "
                f"object exports each symbol once"
            )
        object.__setattr__(self, "companions", companions)

    @property
    def kernels(self) -> Tuple[KernelDef, ...]:
        """Every kernel, primary first, then companions in declaration order."""
        return (self.primary, *self.companions.values())


@dataclass
class ModuleArtifact:
    """Output from :func:`compile_module`: one code object, several kernels.

    ``ir_texts`` and ``llvm_texts`` follow ``module.kernels`` order. ``isa``
    is the COMGR ISA name and ``options`` the COMGR options the module was
    linked and compiled with, as in :class:`KernelArtifact`.
    """

    module: KernelModule
    ir_texts: Tuple[str, ...]
    llvm_texts: Tuple[str, ...]
    hsaco: bytes
    timings: Dict[str, float] = field(default_factory=dict)
    pass_stats: Tuple[PassStats, ...] = ()
    isa: str = "amdgcn-amd-amdhsa--gfx950"
    options: Tuple[str, ...] = ()

    @property
    def kernel_name(self) -> str:
        """The primary kernel's symbol."""
        return self.module.primary.name

    @property
    def companion_names(self) -> Dict[str, str]:
        """``{role: symbol}`` for every companion, in declaration order."""
        return {role: k.name for role, k in self.module.companions.items()}

    @property
    def hsaco_bytes(self) -> int:
        return len(self.hsaco)


def compile_module(
    module: KernelModule,
    *,
    arch: Optional[str] = None,
    isa: str = "amdgcn-amd-amdhsa--gfx950",
    capture_ir_text: bool = True,
    optimize_ir: bool = False,
    backend: Optional[str] = None,
) -> ModuleArtifact:
    """Lower every kernel of `module` and link them into one code object.

    Target resolution, IR passes and the lowering backend are exactly
    :func:`compile_kernel`'s, applied per kernel, so each kernel's ``.ll`` is
    the text ``compile_kernel`` would produce for it alone (and the cpp/both
    backends hold the same byte-identity contract per kernel). The texts are
    then linked at bitcode level and code-generated once, see
    :func:`rocke.runtime.comgr.build_hsaco_from_llvm_modules`.

    COMGR codegen options are module-wide, so every kernel must imply the same
    options (see :func:`comgr_options_for_module`); a disagreement raises
    ``ValueError`` rather than compiling one kernel under another's flags.
    A kernel carrying ``COMGR_FRESH_PROCESS_ATTR`` raises ``ValueError`` too:
    a linked module compiles in this process, which that kernel must not.
    Options the loaded compiler does not accept raise as in
    :func:`compile_kernel`. Target resolution and per-kernel lowering can also
    raise ``ValueError``, as in :func:`compile_kernel`, before any link.
    """
    lower_arch, isa = _resolve_compile_target(arch, isa)
    kernels = module.kernels

    fresh = [k.name for k in kernels if k.attrs.get(COMGR_FRESH_PROCESS_ATTR)]
    if fresh:
        raise ValueError(
            f"KernelModule kernels {fresh} need a fresh-process compile "
            f"({COMGR_FRESH_PROCESS_ATTR}); compile them with compile_kernel"
        )

    options = comgr_options_for_module(kernels)
    require_options_accepted(
        options, needed_by=f"KernelModule kernels {[k.name for k in kernels]}"
    )

    timings: Dict[str, float] = {}
    t0 = time.perf_counter()
    pass_stats = tuple(
        optimize_kernel(k) if optimize_ir else PassStats() for k in kernels
    )
    t_pass = time.perf_counter()
    ir_texts = tuple(print_ir(k) if capture_ir_text else "" for k in kernels)
    t1 = time.perf_counter()
    llvm_texts = tuple(
        _lower_llvm_via_backend(k, arch=lower_arch, backend=backend, spec=None)
        for k in kernels
    )
    t2 = time.perf_counter()
    hsaco, comgr_t = build_hsaco_from_llvm_modules(llvm_texts, isa=isa, options=options)
    t3 = time.perf_counter()

    timings["ir_opt"] = (t_pass - t0) * 1000.0
    timings["ir_build"] = (t1 - t_pass) * 1000.0
    timings["ir_lower_llvm"] = (t2 - t1) * 1000.0
    timings["comgr_bc"] = comgr_t.bc * 1000.0
    timings["comgr_link"] = comgr_t.link * 1000.0
    timings["comgr_relocatable"] = comgr_t.relocatable * 1000.0
    timings["comgr_executable"] = comgr_t.executable * 1000.0
    timings["total"] = (t3 - t0) * 1000.0

    return ModuleArtifact(
        module=module,
        ir_texts=ir_texts,
        llvm_texts=llvm_texts,
        hsaco=hsaco,
        timings=timings,
        pass_stats=pass_stats,
        isa=isa,
        options=tuple(options),
    )


def _comgr_llvm_major() -> int | None:
    """The LLVM major of the compiler COMGR loads, else ``None``.

    ``None`` when COMGR cannot be loaded or its compiler cannot be queried;
    building then refuses with COMGR's own error.
    """
    info = loaded_compiler_info()
    if info is None or info.llvm_version is None:
        return None
    return info.llvm_version[0]


def comgr_isa_name(arch: str, llvm_major: Optional[int]) -> str:
    """The COMGR ISA name a compile for target ``arch`` passes to the LLVM
    ``llvm_major`` compiler.

    The processor is the compiler target for that major
    (:func:`~rocke.core.arch.compiler_target_for_llvm_major`); ``None`` is a
    compiler whose version is unknown. A pure function: a host without COMGR
    can compute the name a compile with a given compiler would use.
    """
    lower_arch = base_arch_from_target_id(arch)
    compiler_target = compiler_target_for_llvm_major(arch, llvm_major)
    base_isa = ArchTarget.from_gfx(lower_arch).isa_triple
    return f"{base_isa[: -len(lower_arch)]}{compiler_target}"


def _resolve_compile_target(arch: Optional[str], isa: str):
    """``(lowering arch, COMGR ISA name)`` for :func:`compile_kernel` inputs.

    The compiler target is chosen for the compiler COMGR loads
    (:func:`~rocke.core.arch.compiler_target_for_llvm_major`), whatever flavor
    the IR is emitted for.
    """
    llvm_major = _comgr_llvm_major()
    if arch is not None:
        return base_arch_from_target_id(arch), comgr_isa_name(arch, llvm_major)
    # Derive both names from the caller's ISA name. Use the base architecture
    # for lowering and preserve compiler features in the COMGR ISA name.
    target_id = target_id_from_isa(isa)
    gfx = arch_from_isa(isa)
    compiler_target = compiler_target_for_llvm_major(target_id, llvm_major)
    isa = f"{isa[: -len(target_id)]}{compiler_target}"
    return (gfx if gfx in known_arches() else None), isa


@dataclass(frozen=True)
class ComgrInput:
    """Everything :func:`build_hsaco_from_llvm_ir` needs to compile a kernel.

    The HSACO is a pure function of these three fields and the COMGR library
    that compiles them, which is what lets a caller key a binary cache on them
    and skip the (expensive) COMGR step when they have not changed.
    ``fresh_process`` (the kernel's ``COMGR_FRESH_PROCESS_ATTR``) is how to
    compile it, so that this holds for a kernel whose code generation would
    otherwise depend on the process's earlier compiles.
    """

    kernel_name: str
    llvm_text: str
    isa: str
    options: tuple
    fresh_process: bool = False


def lower_kernel_for_comgr(
    kernel: KernelDef,
    *,
    arch: Optional[str] = None,
    isa: str = "amdgcn-amd-amdhsa--gfx950",
    backend: Optional[str] = None,
) -> ComgrInput:
    """The lowering half of :func:`compile_kernel`, without running COMGR.

    Resolves the target the same way and lowers through the same backend, so
    :func:`compile_comgr_input` of the result produces the binary
    ``compile_kernel(kernel, arch=arch)`` would, and it refuses the same
    compiler options ``compile_kernel`` refuses. The ISA name is chosen for the
    compiler COMGR loads in this process; where COMGR cannot be loaded, the
    processor keeps its name.
    """
    lower_arch, isa = _resolve_compile_target(arch, isa)
    options = accepted_comgr_options(kernel)
    llvm_text = _lower_llvm_via_backend(
        kernel, arch=lower_arch, backend=backend, spec=None
    )
    return ComgrInput(
        kernel_name=kernel.name,
        llvm_text=llvm_text,
        isa=isa,
        options=tuple(options),
        fresh_process=bool(kernel.attrs.get(COMGR_FRESH_PROCESS_ATTR)),
    )


def compile_comgr_input(comgr_input: ComgrInput) -> bytes:
    """The COMGR half of :func:`compile_kernel`: the code object of a
    :func:`lower_kernel_for_comgr` result, built in this process or, for a
    kernel that asks for one, in a fresh process."""
    hsaco, _ = build_hsaco_from_llvm_ir(
        comgr_input.llvm_text,
        isa=comgr_input.isa,
        options=list(comgr_input.options),
        fresh_process=comgr_input.fresh_process,
    )
    return bytes(hsaco)


def _lower_llvm_via_backend(
    kernel: KernelDef,
    *,
    arch: Optional[str],
    backend: Optional[str],
    spec: Optional[object],
) -> str:
    """Produce the AMDGPU ``.ll`` text through the selected backend.

    The default (``backend`` unset and ``ROCKE_BACKEND`` unset) resolves to
    the package default backend. Lowering is family-agnostic: it goes through
    the serialized ``ck.dsl.ir/v1`` artifact of the built ``kernel``, so the
    instance-level ``spec`` is NOT required for any family.

      - ``"python"`` calls the native lowerer (byte-identical historical path);
      - ``"cpp"`` serializes ``kernel`` and lowers it through the C++ engine,
        falling back to the native lowerer (recorded) on engine unavailability
        or rejection;
      - ``"both"`` lowers with both and asserts byte-equality.

    ``backend`` overrides the env/default precedence when given. ``spec`` is
    accepted for backward compatibility but is no longer consulted (the
    serialized-IR hand-off makes it unnecessary).
    """
    from ..core.backend import BACKEND_ENV, lower_kernel_via_backend, resolve_backend

    chosen = resolve_backend(backend)
    if backend is not None and chosen != resolve_backend():
        # An explicit backend= argument was passed that differs from the
        # resolved default; honour it by lowering against that backend
        # directly rather than the chokepoint's env-resolved default.
        import os

        prev = os.environ.get(BACKEND_ENV)
        os.environ[BACKEND_ENV] = chosen
        try:
            return lower_kernel_via_backend(
                kernel,
                arch=arch,
                python_lower=_lower_kernel_to_llvm_python,
            )
        finally:
            if prev is None:
                os.environ.pop(BACKEND_ENV, None)
            else:
                os.environ[BACKEND_ENV] = prev

    return lower_kernel_via_backend(
        kernel,
        arch=arch,
        python_lower=_lower_kernel_to_llvm_python,
    )


def comgr_options_for_kernel(kernel: KernelDef) -> List[str]:
    """Return AMDGPU codegen options implied by kernel attrs.

    ``-amdgpu-mfma-vgpr-form`` makes the backend select the VGPR form of every
    MFMA. A kernel asks for it directly (``mfma_vgpr_form``) or by allowing
    zero AGPRs, which the backend can only honour with every MFMA in VGPR
    form: without the option a compiler may use AGPRs anyway or fail to
    allocate registers. The option is therefore part of the kernel, not a hint.

    A pure function of the kernel: it loads no compiler and checks nothing
    against one, so a host without COMGR can compute what a compile would
    pass. :func:`accepted_comgr_options` adds that check.
    """

    options = ["-O3"]
    agpr_alloc = kernel.attrs.get("agpr_alloc")
    if kernel.attrs.get("mfma_vgpr_form") or _is_zero_agpr_alloc(agpr_alloc):
        options.extend(["-mllvm", "-amdgpu-mfma-vgpr-form"])
    return options


def comgr_options_for_module(kernels: Sequence[KernelDef]) -> List[str]:
    """Return the AMDGPU codegen options a :class:`KernelModule` of ``kernels``
    compiles with.

    Its kernels link into one code object, so they must imply one set of
    options (:func:`comgr_options_for_kernel`); a disagreement raises
    ``ValueError`` rather than compiling one kernel under another's flags. A
    pure function, like :func:`comgr_options_for_kernel`.
    """
    options = [comgr_options_for_kernel(k) for k in kernels]
    if any(o != options[0] for o in options[1:]):
        detail = ", ".join(f"{k.name}: {o}" for k, o in zip(kernels, options))
        raise ValueError(
            f"KernelModule kernels need one set of COMGR codegen options to share "
            f"a code object; they imply {detail}"
        )
    return options[0]


def accepted_comgr_options(kernel: KernelDef) -> list[str]:
    """The COMGR options ``kernel`` compiles with, checked against the loaded
    compiler.

    These are the options :func:`compile_kernel` and
    :func:`lower_kernel_for_comgr` pass to COMGR. Raises
    :class:`~rocke.runtime.compiler_options.CompilerOptionNotAccepted` (a
    ``ValueError``) when the loaded compiler does not accept one of them,
    ``ValueError`` when the table has no answer for one, and
    :class:`~rocke.runtime.comgr.ComgrError` when a ``-mllvm`` option is needed
    and no queryable COMGR loads (see
    :func:`~rocke.runtime.comgr.require_options_accepted`).
    """
    options = comgr_options_for_kernel(kernel)
    require_options_accepted(options, needed_by=f"kernel '{kernel.name}'")
    return options


def _is_zero_agpr_alloc(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        parts = value.strip().split(",")
    elif isinstance(value, (tuple, list)):
        parts = list(value)
    else:
        return False
    if len(parts) != 2:
        return False
    try:
        return int(parts[0]) == 0 and int(parts[1]) == 0
    except (TypeError, ValueError):
        return False


def compile_kernel_via_hip(
    kernel: KernelDef,
    *,
    arch: str = "gfx950",
    extra_flags: Optional[List[str]] = None,
    timeout_s: int = 240,
) -> KernelArtifact:
    """Lower ``kernel`` to HIP C++ and compile it with ``amdclang++``.

    ``arch`` accepts the same target IDs as :func:`compile_kernel`. The base
    architecture is passed to ``lower_kernel_to_hip``; the compiler target
    is passed to amdclang++ as ``--offload-arch``. Neither is discovered from
    a GPU.  The compiler target is chosen for amdclang++'s clang
    (:func:`~rocke.core.arch.compiler_target_for_llvm_major`), as
    :func:`compile_kernel` does for the compiler COMGR loads: a clang newer
    than every qualified lane was never measured, so the processor keeps its
    name.

    Requires amdclang++ on ``PATH`` and a kernel supported by the HIP lowerer.
    An explicit scheduler policy is rejected because this path does not emit
    the LLVM function attribute used by the COMGR path.

    Returns a :class:`KernelArtifact` with the compiled output in ``hsaco``,
    an empty ``llvm_text``, and timings for HIP lowering and compilation.
    """
    policy = codegen_policy_for_kernel(kernel)
    if policy.scheduler_strategy is not None:
        raise ValueError(
            "compile_kernel_via_hip does not support scheduler_strategy; "
            "use compile_kernel so the policy is emitted as an LLVM function attribute"
        )

    timings: Dict[str, float] = {}
    t0 = time.perf_counter()
    ir_text = print_ir(kernel)
    t1 = time.perf_counter()
    lower_arch = base_arch_from_target_id(arch)
    compiler_target = compiler_target_for_llvm_major(arch, _hip_compiler_llvm_major())
    hip_src = lower_kernel_to_hip(kernel, arch=lower_arch)
    t2 = time.perf_counter()
    flags = ["-O3"]
    if extra_flags:
        flags.extend(extra_flags)
    with tempfile.TemporaryDirectory() as td:
        stem = kernel.name.replace(".", "_")[:80] or "kernel"
        src_path = Path(td) / f"{stem}.hip"
        hsaco_path = Path(td) / f"{stem}.hsaco"
        src_path.write_text(hip_src, encoding="utf-8")
        proc = subprocess.run(
            [
                "amdclang++",
                "--offload-device-only",
                "-x",
                "hip",
                f"--offload-arch={compiler_target}",
                *flags,
                str(src_path),
                "-o",
                str(hsaco_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"amdclang++ failed for kernel '{kernel.name}' (arch={arch}):\n"
                f"--- stdout ---\n{proc.stdout[-2000:]}\n"
                f"--- stderr ---\n{proc.stderr[-2000:]}"
            )
        hsaco = hsaco_path.read_bytes()
    t3 = time.perf_counter()
    timings["ir_build"] = (t1 - t0) * 1000.0
    timings["ir_lower_hip"] = (t2 - t1) * 1000.0
    timings["hip"] = (t3 - t2) * 1000.0
    timings["total"] = (t3 - t0) * 1000.0
    isa = f"amdgcn-amd-amdhsa--{compiler_target}"
    return KernelArtifact(
        kernel=kernel,
        ir_text=ir_text,
        llvm_text="",  # HIP path doesn't produce LLVM IR text directly
        hsaco=hsaco,
        timings=timings,
        pass_stats=PassStats(),
        isa=isa,
    )


def _hip_compiler_llvm_major() -> int:
    """The LLVM major of ``amdclang++`` on ``PATH``.

    Read from ``amdclang++ --version``: the compiler COMGR loads and
    ``ROCKE_LLVM_FLAVOR`` describe a different compiler, so they say nothing
    about the names amdclang++ accepts.
    """
    proc = subprocess.run(
        ["amdclang++", "--version"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    match = re.search(r"clang version (\d+)\.", proc.stdout)
    if proc.returncode != 0 or match is None:
        raise RuntimeError(
            "cannot read the LLVM version of amdclang++ - `amdclang++ --version` "
            f"exited {proc.returncode}, expected a line 'clang version "
            f"<major>.<minor>...'; output:\n{proc.stdout[-2000:]}{proc.stderr[-2000:]}"
        )
    return int(match.group(1))


def emit_device_llvm_ir_via_hip(
    kernel: KernelDef,
    *,
    arch: str = "gfx950",
    extra_flags: Optional[List[str]] = None,
    timeout_s: int = 120,
) -> str:
    """Lower ``kernel`` to HIP C++ and ask amdclang++ to emit device LLVM IR.

    Target selection matches :func:`compile_kernel_via_hip`: the base
    architecture selects HIP lowering and the compiler target becomes
    amdclang++'s ``--offload-arch`` argument.

    Uses ``-S -emit-llvm --offload-device-only``. Tests can compare the
    returned ``target datalayout`` with rocKE's LLVM lowering for the same
    target.

    Args:
        kernel: The kernel to lower.
        arch: Target ID, such as ``gfx950`` or ``gfx1250-strict``.
        extra_flags: amdclang++ flags appended after ``-O3``.
        timeout_s: Subprocess timeout in seconds.

    Returns:
        The generated ``.ll`` files joined with filename comments.

    Raises:
        RuntimeError: If amdclang++ fails or produces no ``.ll`` files.
        FileNotFoundError: If amdclang++ cannot be located.
        subprocess.TimeoutExpired: If amdclang++ exceeds ``timeout_s``.
    """
    lower_arch = base_arch_from_target_id(arch)
    compiler_target = compiler_target_for_llvm_major(arch, _hip_compiler_llvm_major())
    hip_src = lower_kernel_to_hip(kernel, arch=lower_arch)
    flags = ["-O3"]
    if extra_flags:
        flags.extend(extra_flags)
    with tempfile.TemporaryDirectory() as td:
        stem = kernel.name.replace(".", "_")[:80] or "kernel"
        src_path = Path(td) / f"{stem}.hip"
        ll_path = Path(td) / f"{stem}.ll"
        src_path.write_text(hip_src, encoding="utf-8")
        proc = subprocess.run(
            [
                "amdclang++",
                "--offload-device-only",
                "-x",
                "hip",
                f"--offload-arch={compiler_target}",
                "-S",
                "-emit-llvm",
                *flags,
                str(src_path),
                "-o",
                str(ll_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"amdclang++ -emit-llvm failed for kernel '{kernel.name}' (arch={arch}):\n"
                f"--- stdout ---\n{proc.stdout[-2000:]}\n"
                f"--- stderr ---\n{proc.stderr[-2000:]}"
            )
        # amdclang++ may emit multiple .ll files (per-arch or per-module splits);
        # collect all of them.
        ll_files = sorted(Path(td).glob("*.ll"))
        if not ll_files:
            raise RuntimeError(
                f"amdclang++ -emit-llvm produced no .ll files in {td} (expected at least one)"
            )
        parts = []
        for f in ll_files:
            parts.append(f"; ===== {f.name} =====\n")
            parts.append(f.read_text(encoding="utf-8"))
        return "".join(parts)
