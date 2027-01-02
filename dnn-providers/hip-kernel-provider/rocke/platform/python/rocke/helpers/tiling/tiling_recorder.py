# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""External emit RECORDER + `b`-witness gate for the tiling layout-viz auto-pipeline.

The recorder DECORATES the tiling VERBS for the duration of a build so every mem<->register
movement and register op announces itself as a frozen node -- with **no core edits** and **no
author burden**. It rebinds the verb NAMES in the build function's module globals (where bare
`store_fragment(...)` calls actually resolve) plus the emit / package-alias namespaces, and
`TileMma.__call__` on the class, captures a node beside each call to the original (the recorder
emits no IR of its own, so the emitted IR is byte-identical), and restores every binding on exit --
even on exception.

The `b`-witness completeness gate then counts the memory reads, the global and LDS stores of the
kinds the verbs emit, and the MMA ops actually emitted into `kernel.body.ops`, and reconciles them
against the memory instructions each recorded verb call emitted (measured around the call) and the
MMA atoms the recorded ``TileMma`` calls issued, raising :class:`CoverageError` on any of them
unaccounted -- a LOUD refusal, never a silent wrong render (a kernel that moves data outside the
registered verbs, e.g. a raw ``b.global_load``, ``b.global_store`` or ``b.mma``, is caught here;
a store of another kind, such as a buffer store, is not counted).

PROTOTYPE MARKER (Milestone 0 / Phase A): :func:`verify_roundtrip` is a minimal addressing round-trip
that will move to ``visualization/auto_pipeline.py`` in Phase C (with the buffer-half key + the MMA
soundness gate). The recorder + witness below are the durable Phase-A surface.
"""
from __future__ import annotations

import numbers
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import ceil
from typing import Any, Callable, Iterator

from ...core.ir import Type
from ...core.storage import storage_to_elements
from ...core.value_sources import MEMORY_READ_OPS

# --------------------------------------------------------------------------------------------------
# Recorded node model
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineTransaction:
    """One mem<->register movement (a verb call), captured at the boundary with its descriptors.

    ``fill`` is register-only (no space/addressing); ``load``/``store`` carry the memory descriptors.
    ``origin`` keeps the raw ``window.origin`` entries (ints for constant origins, SSA ``Value``
    handles for symbolic ones) -- resolved later by the driver, never coerced here.
    """

    kind: str  # "load" | "store" | "fill"
    seq: int
    space: str  # "global" | "lds" | "reg" (fill)
    space_id: int  # id() of the ptr/smem Value -- identity key for a memory space
    space_name: str
    tile_desc: Any  # the frozen TileDesc (carries .layout, .register_count, .shape)
    dtype_name: str
    strides: tuple[Any, ...] | None
    lengths: tuple[Any, ...] | None
    origin: tuple[Any, ...] | None
    register_count: int
    vw: int  # registers per access, as the verb decided it
    swizzle: Any
    produces: int | None = (
        None  # id() of the SSA Value this node yields (the loaded/filled fragment)
    )
    consumes: tuple[
        int, ...
    ] = ()  # id()s of the SSA Values this node reads (the stored fragment)
    # The memory instructions the verb call emitted, counted around it (0 for a fill): one per
    # access, or more where an access is split -- a 3-word packed group stored a word at a time,
    # a vector that straddles a bound accessed element by element where it is partly valid.
    memory_ops: int = 0

    @property
    def encoding(self) -> Any:
        return self.tile_desc.layout

    def static_strides(self) -> tuple[int, ...]:
        """The recorded strides as ints, for an analysis that computes concrete addresses. A
        runtime stride (a kernel-parameter Value) has no value at build time, so it is refused.
        """
        if self.strides is None:
            raise ValueError(
                f"transaction {self.kind}/{self.space_name} carries no strides (a register-only fill?)"
            )
        runtime = [
            (axis, stride)
            for axis, stride in enumerate(self.strides)
            if not isinstance(stride, numbers.Integral)
        ]
        if runtime:
            axis, stride = runtime[0]
            raise ValueError(
                f"transaction {self.kind}/{self.space_name}: strides[{axis}] is a runtime "
                f"value ({stride!r}) -- this analysis computes concrete addresses; record a "
                "kernel built with int strides"
            )
        return tuple(int(stride) for stride in self.strides)

    @property
    def tensor(self) -> Any:
        """The memory ``TensorDesc`` this load / store addressed, rebuilt from the recorded lengths,
        strides and dtype (the addressing facts). The address replays use it for LDS transactions,
        whose lengths are ints."""
        from .descriptors import make_tensor_desc

        if self.kind == "fill":
            raise ValueError(
                "a fill transaction moves no memory -- it has no tensor descriptor"
            )
        return make_tensor_desc(self.lengths, self.strides, Type(self.dtype_name))

    @property
    def op_fanout(self) -> int:
        """The accesses this verb makes: one per ``vw`` registers. An access is one memory
        instruction unless the verb splits it; ``memory_ops`` counts the instructions.
        """
        if self.kind == "fill":
            return 0
        return ceil(self.register_count / self.vw)


@dataclass(frozen=True)
class PipelineOp:
    """One register<->register op: a ``transform_fragment`` (reorder|cross_lane) or the MMA."""

    kind: str  # "reorder" | "cross_lane" | "mma"
    seq: int
    src_enc: Any = None
    tgt_enc: Any = None
    a_enc: Any = (
        None  # CONSUMED operand encodings (the TileMma fragments, not a load view)
    )
    b_enc: Any = None
    c_enc: Any = None
    a_canon: Any = (
        None  # the atom's canonical refs (the fixed machine) -- for the soundness gate
    )
    b_canon: Any = None
    c_canon: Any = None
    atom_shape: tuple[int, ...] | None = None
    atom_count: int = 0  # number of `tile.mma` the TileMma call explodes into
    # The MMA's A and B math dtypes: the one home views read operand widths and labels from.
    # Required on an "mma" op, absent on a transform.
    a_dtype: Type | None = None
    b_dtype: Type | None = None
    note: str = ""
    produces: int | None = (
        None  # id() of the SSA Value this op yields (transform / mma output)
    )
    consumes: tuple[
        int, ...
    ] = ()  # id()s of the SSA Values this op reads (operands / transform src)

    def __post_init__(self) -> None:
        dtypes = (self.a_dtype, self.b_dtype)
        if self.kind == "mma" and None in dtypes:
            raise ValueError(
                f"PipelineOp failed - kind='mma' with a_dtype={self.a_dtype!r}, "
                f"b_dtype={self.b_dtype!r}, expected the MMA's A and B IR types (TileMma.a_dtype, "
                "TileMma.b_dtype)"
            )
        for role, dtype in zip("ab", dtypes):
            if dtype is not None and not isinstance(dtype, Type):
                raise TypeError(
                    f"PipelineOp failed - {role}_dtype={dtype!r} "
                    f"({type(dtype).__name__}), expected an IR type such as rocke.core.ir.F16"
                )
        if self.kind != "mma" and dtypes != (None, None):
            raise ValueError(
                f"PipelineOp failed - kind={self.kind!r} with operand dtypes, expected none: "
                "only an 'mma' op has A and B operands"
            )


@dataclass
class RecordedPipeline:
    """The ordered chain of transactions + ops captured from one build, plus the memory spaces."""

    nodes: list[Any] = field(default_factory=list)
    spaces: dict[int, str] = field(default_factory=dict)  # space_id -> space_name
    arch: str | None = None  # gfx target -- the DRIVER's SoT for nbanks/wave_size
    wave_size: int | None = None  # lanes per wave -- NOT assumed 64
    arch_declared: bool = (
        False  # True when the CALLER supplied arch/wave_size to record_build (a kernel
    )
    # with no TileMma has no other source); a recorded TileMma must then AGREE

    @property
    def transactions(self) -> list[PipelineTransaction]:
        return [n for n in self.nodes if isinstance(n, PipelineTransaction)]

    @property
    def ops(self) -> list[PipelineOp]:
        return [n for n in self.nodes if isinstance(n, PipelineOp)]

    def lds_spaces(self) -> list[int]:
        """space_ids that are written AND read in LDS (round-trip candidates), in first-seen order."""
        seen: list[int] = []
        for t in self.transactions:
            if t.space == "lds" and t.space_id not in seen:
                seen.append(t.space_id)
        return seen

    def block_diagram(self, out_path: str, *, title: str = "") -> str:
        """Render the Level-0 pipeline block diagram (labelled boxes + flow) to ``out_path``. Thin
        wrapper over :func:`visualization.block_diagram.block_diagram` -- matplotlib stays lazy.
        """
        from .visualization.block_diagram import block_diagram

        return block_diagram(self, out_path, title=title)


class CoverageError(RuntimeError):
    """Raised when emitted memory/mma ops are NOT fully accounted by the recorded nodes."""


# --------------------------------------------------------------------------------------------------
# The recorder: decorate the verbs (external), capture-before-delegate, restore on exit
# --------------------------------------------------------------------------------------------------

# The documented coverage surface: a new tiling verb opts in by joining this registry.
_MEMORY_VERBS = ("load_fragment", "store_fragment", "fill_fragment")
_OP_VERBS = ("transform_fragment",)


class _Recorder:
    """Mutable accumulator the verb wrappers append to (closed over by the wrappers)."""

    def __init__(self) -> None:
        self.pipeline = RecordedPipeline()
        self._seq = 0

    def _next(self) -> int:
        s = self._seq
        self._seq += 1
        return s

    def add_memory(
        self,
        b: Any,
        kind: str,
        ptr: Any,
        window: Any,
        tile_desc: Any,
        swizzle: Any,
        *,
        packed_runs_aligned: bool = False,
        memory_ops: int,
        produces: int | None = None,
        consumes: tuple[int, ...] = (),
    ) -> None:
        from .clipping import is_lds

        space = "lds" if is_lds(ptr) else "global"
        tensor = window.tensor
        vw = _access_vw(
            b,
            kind,
            ptr,
            window,
            tile_desc,
            swizzle,
            packed_runs_aligned=packed_runs_aligned,
        )
        node = PipelineTransaction(
            kind=kind,
            seq=self._next(),
            space=space,
            space_id=id(ptr),
            space_name=getattr(ptr, "name", "?"),
            tile_desc=tile_desc,
            dtype_name=tensor.dtype.name,
            strides=tuple(tensor.strides),
            lengths=tuple(tensor.lengths),
            origin=tuple(window.origin),
            register_count=tile_desc.register_count,
            vw=vw,
            swizzle=swizzle,
            produces=produces,
            consumes=tuple(consumes),
            memory_ops=memory_ops,
        )
        self.pipeline.nodes.append(node)
        self.pipeline.spaces[node.space_id] = node.space_name

    def add_fill(self, fragment: Any) -> None:
        td = fragment.tile_desc
        self.pipeline.nodes.append(
            PipelineTransaction(
                kind="fill",
                seq=self._next(),
                space="reg",
                space_id=id(fragment),
                space_name="reg",
                tile_desc=td,
                dtype_name=getattr(fragment.dtype, "name", "?"),
                strides=None,
                lengths=None,
                origin=None,
                register_count=td.register_count,
                vw=1,
                swizzle=False,
                produces=id(fragment.value),
                consumes=(),
            )
        )

    def add_transform(
        self,
        fragment: Any,
        target_desc: Any,
        *,
        produces: int | None = None,
        consumes: tuple[int, ...] = (),
    ) -> None:
        from .transforms import classify_transform

        src = fragment.tile_desc.layout
        tgt = target_desc.layout
        kind = classify_transform(src, tgt)
        self.pipeline.nodes.append(
            PipelineOp(
                kind=kind if kind in ("reorder", "cross_lane") else "reorder",
                seq=self._next(),
                src_enc=src,
                tgt_enc=tgt,
                note=str(kind),
                produces=produces,
                consumes=tuple(consumes),
            )
        )

    def add_mma(
        self,
        mma: Any,
        a_fragment: Any,
        b_fragment: Any,
        accumulator: Any,
        *,
        produces: int | None = None,
        consumes: tuple[int, ...] = (),
    ) -> None:
        m_sub, n_sub, k_sub = (
            mma.subtiles
        )  # public surface (front-door TileMma or a raw plan)
        atom_count = m_sub * n_sub * k_sub
        # a_enc/b_enc = the CONSUMED operand encodings (the fragments the kernel feeds in -- for CRC these
        # are its OWN interleaved distributions, NOT TileMma's broken interleaved output). a_canon/b_canon/
        # c_canon = the CANONICAL machine refs from the `canonical_layouts` helper (atom-canonical by
        # construction, style-immutable -- the trusted tee path; NOT the public `*_layout` accessor).
        from .mma.warp_encoding import canonical_layouts

        a_canon, b_canon, c_canon = canonical_layouts(mma.traits, mma.subtiles)
        self.pipeline.nodes.append(
            PipelineOp(
                kind="mma",
                seq=self._next(),
                a_enc=a_fragment.tile_desc.layout,
                b_enc=b_fragment.tile_desc.layout,
                c_enc=accumulator.tile_desc.layout,
                a_canon=a_canon,
                b_canon=b_canon,
                c_canon=c_canon,
                atom_shape=tuple(mma.atom_shape),
                atom_count=atom_count,
                a_dtype=mma.a_dtype,
                b_dtype=mma.b_dtype,
                note="TileMma",
                produces=produces,
                consumes=tuple(consumes),
            )
        )
        if self.pipeline.arch is None:  # the recording's SoT for arch/wave-size
            self.pipeline.arch = mma.target
            self.pipeline.wave_size = mma.wave_size
        elif self.pipeline.arch_declared and (
            (self.pipeline.arch, self.pipeline.wave_size) != (mma.target, mma.wave_size)
        ):
            raise ValueError(  # fail LOUD: a silent mismatch would make every
                f"recorded MMA targets {mma.target}/wave{mma.wave_size}, but record_build was told "
                f"{self.pipeline.arch}/wave{self.pipeline.wave_size}. Every bank, width and residency number "
                "downstream is derived from this -- fix the caller, do not let them disagree."
            )


def _access_vw(
    b: Any,
    kind: str,
    ptr: Any,
    window: Any,
    tile_desc: Any,
    swizzle: Any,
    *,
    packed_runs_aligned: bool = False,
) -> int:
    """The registers one access of the verb covers, as the verb decided it (an access is one
    memory instruction unless the verb splits it: a 3-word packed group is stored a word at a
    time). An LDS access by the verbs' run rule (the validated bank-conflict helper), whose storage
    units are turned into registers (a word of packed data holds several); a global access by its
    bound-check plan (``explain_bounds_checks`` with the verb's ``packed_runs_aligned``, the
    decision the verb took; a store is its plan's ``store_width`` wide: one element, or one
    whole-word group of packed data, on the one-index form)."""
    from .clipping import explain_bounds_checks, is_lds
    from .lds_conflict import access_width

    if is_lds(ptr):
        units = access_width(tile_desc, window.tensor, swizzle)
        return storage_to_elements(window.tensor.dtype.name, units)
    plan = explain_bounds_checks(
        b, ptr, window, tile_desc, packed_runs_aligned=packed_runs_aligned
    )
    if kind == "store":
        return plan.store_width
    return plan.vector_width


def _namespaces(build_fn: Callable) -> list[dict]:
    """Every namespace where a bare verb name could resolve: the build fn's module globals + the
    emit / transforms / package-`__init__` modules (for qualified callers)."""
    import rocke.helpers.tiling as _pkg
    from . import emit as _emit
    from . import transforms as _transforms

    return [build_fn.__globals__, _emit.__dict__, _transforms.__dict__, _pkg.__dict__]


@contextmanager
def record_pipeline(build_fn: Callable) -> Iterator[RecordedPipeline]:
    """Decorate the tiling verbs for the duration of the block, yield the accumulating pipeline,
    and restore every binding on exit (even on exception)."""
    from . import emit as _emit
    from . import transforms as _transforms
    from .mma.mma_operation import TileMma

    rec = _Recorder()
    namespaces = _namespaces(build_fn)
    originals = {
        "load_fragment": _emit.load_fragment,
        "store_fragment": _emit.store_fragment,
        "fill_fragment": _emit.fill_fragment,
        "transform_fragment": _transforms.transform_fragment,
    }

    def _wrap_load(orig):
        def w(b, ptr, window, tile_desc, thread, **kw):
            before = _memory_op_count(op_histogram(b.kernel))
            res = orig(
                b, ptr, window, tile_desc, thread, **kw
            )  # delegate first: capture the produced value
            rec.add_memory(
                b,
                "load",
                ptr,
                window,
                tile_desc,
                kw.get("lds_swizzle", False),
                packed_runs_aligned=kw.get("packed_runs_aligned", False),
                memory_ops=_memory_op_count(op_histogram(b.kernel)) - before,
                produces=id(res.value),
            )
            return res

        return w

    def _wrap_store(orig):
        def w(b, ptr, window, fragment, thread, **kw):
            # Delegate first, so a store the verb refuses is refused in the verb's own words.
            before = _memory_op_count(op_histogram(b.kernel))
            res = orig(b, ptr, window, fragment, thread, **kw)
            rec.add_memory(
                b,
                "store",
                ptr,
                window,
                fragment.tile_desc,
                kw.get("lds_swizzle", False),
                packed_runs_aligned=kw.get("packed_runs_aligned", False),
                memory_ops=_memory_op_count(op_histogram(b.kernel)) - before,
                consumes=(id(fragment.value),),
            )
            return res

        return w

    def _wrap_fill(orig):
        def w(b, fragment, scalar):
            res = orig(b, fragment, scalar)  # fragment.value is bound by now
            rec.add_fill(fragment)
            return res

        return w

    def _wrap_transform(orig):
        def w(b, fragment, target_desc, **kw):
            res = orig(b, fragment, target_desc, **kw)
            rec.add_transform(
                fragment,
                target_desc,
                produces=id(res.value),
                consumes=(id(fragment.value),),
            )
            return res

        return w

    wrappers = {
        "load_fragment": _wrap_load(originals["load_fragment"]),
        "store_fragment": _wrap_store(originals["store_fragment"]),
        "fill_fragment": _wrap_fill(originals["fill_fragment"]),
        "transform_fragment": _wrap_transform(originals["transform_fragment"]),
    }

    # Save + rebind every namespace slot that currently holds the original verb.
    restore: list[tuple[dict, str, Any]] = []
    for name, orig in originals.items():
        for ns in namespaces:
            if ns.get(name, None) is orig:
                restore.append((ns, name, orig))
                ns[name] = wrappers[name]

    mma_orig = TileMma.__call__

    def _wrap_mma_call(self, b, a_fragment, b_fragment, accumulator):
        out = mma_orig(self, b, a_fragment, b_fragment, accumulator)
        rec.add_mma(
            self,
            a_fragment,
            b_fragment,
            accumulator,
            produces=id(out.value),
            consumes=(
                id(a_fragment.value),
                id(b_fragment.value),
                id(accumulator.value),
            ),
        )
        return out

    TileMma.__call__ = _wrap_mma_call
    try:
        yield rec.pipeline
    finally:
        for ns, name, orig in restore:
            ns[name] = orig
        TileMma.__call__ = mma_orig


def record_build(
    build_fn: Callable,
    *args: Any,
    declared_arch: str | None = None,
    declared_wave_size: int | None = None,
    **kwargs: Any,
) -> tuple[Any, RecordedPipeline]:
    """Run ``build_fn(*args, **kwargs)`` with the verbs decorated; return ``(result, pipeline)``.

    ``declared_arch`` / ``declared_wave_size`` carry the target RESOLVED BY THE CALLER into the recording.
    Supply them for any kernel with **no ``TileMma``** -- a reduction, a scan, an elementwise pass, an
    LDS-combining epilogue -- because a recorded ``TileMma`` is otherwise the only source
    (:meth:`_Recorder.add_mma`), and without them the round-trip and geometry drivers raise. Both must be
    given together. When a ``TileMma`` IS recorded it must AGREE, or ``add_mma`` raises.

    The names are deliberately NOT ``arch`` / ``wave_size``: most tiled build functions in this repo take
    their own ``arch=`` keyword, and a same-named parameter here would SWALLOW it -- the build fn would
    silently fall back to its default while the recording was labelled with the caller's value. Anything you
    pass as ``arch=`` is forwarded to ``build_fn`` untouched, which is what you want."""
    if (declared_arch is None) != (declared_wave_size is None):
        raise ValueError(
            "record_build: pass declared_arch and declared_wave_size TOGETHER (or neither) -- a "
            "half-declared target silently leaves the other to be scavenged from a recorded TileMma."
        )
    with record_pipeline(build_fn) as pipeline:
        if declared_arch is not None:
            pipeline.arch = declared_arch
            pipeline.wave_size = declared_wave_size
            pipeline.arch_declared = True
        result = build_fn(*args, **kwargs)
    return result, pipeline


# --------------------------------------------------------------------------------------------------
# The `b`-witness completeness gate
# --------------------------------------------------------------------------------------------------

# The ops the witness counts as moving data between memory and registers: every op that reads
# memory (core's one list, MEMORY_READ_OPS) and the global and LDS stores the tiling verbs emit.
# Other stores (buffer stores, flag stores, async LDS-to-global copies) are not counted.
_MEM_OP_NAMES = MEMORY_READ_OPS | frozenset(
    {
        "memref.global_store",
        "memref.global_store_typed",
        "memref.global_store_vN",
        "tile.smem_store",
        "tile.smem_store_vN",
        "tile.smem_store_vN_f32",
    }
)
_MMA_OP_NAMES = frozenset({"tile.mma"})


def _memory_op_count(histogram: dict[str, int]) -> int:
    """The ops of an op histogram (:func:`op_histogram`) that move data between memory and
    registers (``_MEM_OP_NAMES``): the count the witness reconciles, and the count each recorded
    verb call is measured by."""
    return sum(histogram.get(name, 0) for name in _MEM_OP_NAMES)


def op_histogram(kernel: Any) -> dict[str, int]:
    """Count every op name in the kernel body, recursing into nested regions (scf.for/scf.if)."""
    hist: dict[str, int] = {}

    def walk(region: Any) -> None:
        for op in region.ops:
            hist[op.name] = hist.get(op.name, 0) + 1
            for sub in op.regions:
                walk(sub)

    walk(kernel.body)
    return hist


@dataclass
class WitnessReport:
    mem_expected: int
    mem_counted: int
    mma_expected: int
    mma_counted: int
    histogram: dict[str, int]

    @property
    def mem_ok(self) -> bool:
        return self.mem_expected == self.mem_counted

    @property
    def mma_ok(self) -> bool:
        return self.mma_expected == self.mma_counted

    @property
    def ok(self) -> bool:
        return self.mem_ok and self.mma_ok


def witness(
    pipeline: RecordedPipeline, kernel: Any, *, raise_on_gap: bool = True
) -> WitnessReport:
    """Reconcile the kernel's memory and MMA ops against the recorded nodes: every op that reads
    memory, and every global or LDS store of the kinds the tiling verbs emit (``_MEM_OP_NAMES``),
    must have been emitted by a recorded verb call (each call's count is measured around it, so a
    packed group stored a word at a time and a straddling vector's per-element accesses are
    accounted for), and every ``tile.mma`` issued by a recorded ``TileMma`` call. A store of another
    kind (a buffer store, a flag store, an async LDS-to-global copy) is not counted, so one outside
    the verbs goes unseen.

    Raises :class:`CoverageError` (when ``raise_on_gap``) if either category is unaccounted -- the
    LOUD refusal that turns a cross-module / non-verb miss (e.g. a raw ``b.global_load``, a raw
    ``b.global_store`` or ``b.mma``) into a hard stop rather than a silently short pipeline.
    """
    hist = op_histogram(kernel)
    mem_expected = sum(
        t.memory_ops for t in pipeline.transactions if t.kind in ("load", "store")
    )
    mem_counted = _memory_op_count(hist)
    mma_expected = sum(o.atom_count for o in pipeline.ops if o.kind == "mma")
    mma_counted = sum(hist.get(n, 0) for n in _MMA_OP_NAMES)
    report = WitnessReport(mem_expected, mem_counted, mma_expected, mma_counted, hist)
    if raise_on_gap and not report.ok:
        raise CoverageError(
            "unrecorded data movement -- viz can't cover this kernel: "
            f"mem expected={mem_expected} counted={mem_counted}, "
            f"mma expected={mma_expected} counted={mma_counted} "
            f"(histogram={hist})"
        )
    return report


# --------------------------------------------------------------------------------------------------
# Minimal addressing round-trip (PROTOTYPE -> moves to auto_pipeline.py in Phase C)
# --------------------------------------------------------------------------------------------------


def _elem_addresses(t: PipelineTransaction, n_lanes: int) -> dict[tuple[int, int], int]:
    """(lane, register) -> element address for an LDS transaction, replaying the real emit map."""
    from .lds_conflict import addr_map

    origin = tuple(int(o) for o in t.origin)  # Milestone 0: constant LDS origins
    accesses, vw = addr_map(
        t.tile_desc,
        t.tensor,
        origin=origin,
        n_lanes=n_lanes,
        lds_swizzle=t.swizzle,
    )
    out: dict[tuple[int, int], int] = {}
    for a in accesses:
        for i in range(a["vw"]):
            out[(a["lane"], a["reg0"] + i)] = a["base"] + i
    return out


def _labels(
    t: PipelineTransaction, n_lanes: int
) -> dict[tuple[int, int], tuple[int, ...]]:
    """(lane, register) -> the logical tile coordinate the encoding places there."""
    from .register_mapper import RegisterMapper

    rm = RegisterMapper(t.encoding)
    return {
        (lane, reg): rm.matrix_coordinates(lane, reg)
        for lane in range(n_lanes)
        for reg in range(rm.num_vector_items)
    }


def verify_roundtrip(
    pipeline: RecordedPipeline, *, n_lanes: int | None = None
) -> list[int]:
    """For each LDS space with a store then a read, assert the read recovers, at each address, the
    logical label the store placed there. Returns the space_ids verified. Raises AssertionError with
    the first offending ``(lane, reg)`` on failure.

    Milestone 0 pairs the FIRST store with the FIRST read per space (the toy is single-buffer, so
    every K-iteration's pair is identical). The buffer-half key + MMA-soundness gate arrive in the
    Phase-C driver.
    """
    # Wave size is a property of the recorded pipeline's MMA, never a constant: assuming 64 silently
    # replays half a wave on a 32-lane (RDNA) target and "verifies" a round-trip that never happened.
    if n_lanes is None:
        n_lanes = pipeline.wave_size
    if not n_lanes:
        raise ValueError(
            "verify_roundtrip needs the wave size: this pipeline recorded no TileMma, so "
            "`pipeline.wave_size` is unset. Pass n_lanes= explicitly for the target you are checking."
        )

    verified: list[int] = []
    for space_id in pipeline.lds_spaces():
        stores = [
            t
            for t in pipeline.transactions
            if t.space_id == space_id and t.kind == "store"
        ]
        reads = [
            t
            for t in pipeline.transactions
            if t.space_id == space_id and t.kind == "load"
        ]
        if not stores or not reads:
            continue
        store, read = stores[0], reads[0]
        store_addr = _elem_addresses(store, n_lanes)
        store_label = _labels(store, n_lanes)
        content: dict[int, tuple[int, ...]] = {}
        for key, addr in store_addr.items():
            lbl = store_label[key]
            if addr in content and content[addr] != lbl:
                raise AssertionError(
                    f"store collision on space {store.space_name!r} addr {addr}: "
                    f"{content[addr]} vs {lbl}"
                )
            content[addr] = lbl
        read_addr = _elem_addresses(read, n_lanes)
        read_label = _labels(read, n_lanes)
        for key, addr in read_addr.items():
            if addr not in content:
                raise AssertionError(
                    f"round-trip GAP on space {read.space_name!r}: read {key} -> addr {addr} "
                    f"was never written"
                )
            got, expected = content[addr], read_label[key]
            if got != expected:
                raise AssertionError(
                    f"round-trip MISMATCH on space {read.space_name!r}: read {key} -> addr {addr} "
                    f"got label {got}, expected {expected}"
                )
        verified.append(space_id)
    return verified
