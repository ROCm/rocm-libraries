# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Predict the latency of a stored kernel on a GEMM size, on the CPU.

Two kinds of backend answer the same question, "how long does this kernel take on this size".

- ``roofline`` is a first-order model in this file, with no dependency. It counts tiles, waves
  of workgroups, loop iterations and bytes, and bounds them by the nominal matrix throughput,
  L2 bandwidth and HBM bandwidth of the device. It is a ranking aid, not a measurement, and it
  is unvalidated, so an agent must say so when it reports a number from it.
- ``origami-analytical`` and ``formocast`` are Origami's models, through the ``origami-score``
  executable. That executable scores the stored kernel of an exact row, so each (kernel, size)
  pair is laid out as one exact row of a scratch probe file, and the incumbent's latency
  (``base_us``) is read back. The edited endpoint the scorer also computes is a probe artefact
  and is discarded.
"""

import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from tensilelite.Kintsugi.schema import ROW_SCHEME

from ..schema import edit_id, encode, sha256
from .spec import TYPE_BYTES


@dataclass(frozen=True)
class Hardware:
    """Nominal device limits. Peaks are dense matrix TFLOPS by input type class."""

    arch: str
    name: str
    compute_units: int
    clock_ghz: float
    hbm_gbps: float
    lds_bytes: int
    peak_tflops: dict
    l2_bytes_per_clock_per_cu: float = 64.0
    launch_us: float = 4.0
    source: str = "nominal public specifications"

    def peak(self, a, b, compute):
        """Peak TFLOPS for these types; an eighth of the f16 peak when the class has none."""
        return self.peak_tflops.get(type_class(a, b, compute)) or self.peak_tflops["f16"] / 8


# Nominal values from public product specifications. Override any field with ``hardware``.
HARDWARE = {
    "gfx942": Hardware(
        "gfx942",
        "MI300X",
        304,
        2.1,
        5300.0,
        65536,
        {"f16": 1307.4, "f8": 2614.9, "i8": 2614.9, "xf32": 653.7, "f32": 163.4, "f64": 163.4},
    ),
    "gfx950": Hardware(
        "gfx950",
        "MI355X",
        256,
        2.4,
        8000.0,
        163840,
        {
            "f16": 2516.6,
            "f8": 5033.2,
            "i8": 5033.2,
            "f6": 10066.3,
            "f4": 10066.3,
            "f32": 157.3,
            "f64": 78.6,
        },
    ),
    "gfx90a": Hardware(
        "gfx90a",
        "MI250X (one die)",
        110,
        1.7,
        1638.4,
        65536,
        {"f16": 191.5, "i8": 191.5, "f32": 47.9, "f64": 47.9},
    ),
    "gfx1201": Hardware(
        "gfx1201",
        "Radeon RX 9070 XT",
        64,
        2.97,
        644.6,
        65536,
        {"f16": 194.7, "f8": 389.4, "i8": 389.4, "f32": 48.7},
    ),
    "gfx1100": Hardware(
        "gfx1100",
        "Radeon RX 7900 XTX",
        96,
        2.5,
        960.0,
        65536,
        {"f16": 122.8, "i8": 122.8, "f32": 61.4},
    ),
}


# Every ``peak_tflops`` key ``type_class`` returns.
PEAK_CLASSES = ("f64", "xf32", "i8", "f32", "f16", "f8", "f6", "f4")


def type_class(a, b, compute):
    """The ``peak_tflops`` key for these input and compute type characters."""
    # Complex double is double precision; by its 16 bytes alone it would read as fp32.
    if compute in ("D", "Z") or a in ("D", "Z"):
        return "f64"
    if a == "X" or compute == "X":
        return "xf32"
    sizes = [TYPE_BYTES.get(value, 2) for value in (a, b) if value]
    widest = max(sizes, default=2)
    if a in ("I8",) or b in ("I8",):
        return "i8"
    if widest >= 4:
        return "f32"
    if widest >= 2:
        return "f16"
    if widest >= 1:
        return "f8"
    if widest >= 0.75:
        return "f6"
    return "f4"


def hardware(arch, compute_units=None, override=None):
    """The device the model assumes, the nominal row of ``arch`` with ``override`` on top.

    An architecture without a row takes its limits from origami-score's profile of it
    (``hardware_from_origami``) when the scorer has one, else it needs an override with every
    field.
    """
    override = dict(override or {})
    base = HARDWARE.get(arch)
    if base is None:
        needed = {"compute_units", "clock_ghz", "hbm_gbps", "peak_tflops"}
        if needed <= set(override):
            base = Hardware(arch, arch, 1, 1.0, 1.0, 65536, {"f16": 1.0}, source="user")
        else:
            base, reason = _origami_limits(arch)
        if base is None:
            raise ValueError(
                f"The roofline model has no nominal limits for {arch}, and origami-score gives "
                f"none ({reason}). Pass hardware with {', '.join(sorted(needed))} "
                "(peak_tflops by class: f16, f8, i8, f32, ...)."
            )
    if compute_units:
        override["compute_units"] = compute_units
    if override:
        known = set(Hardware.__dataclass_fields__) - {"arch"}
        unknown = set(override) - known
        if unknown:
            raise ValueError(f"unknown hardware fields {sorted(unknown)}")
        source = base.source if set(override) == {"compute_units"} else "nominal, with overrides"
        base = replace(base, **override, source=source)
    return base


def _origami_limits(arch):
    """``(limits, None)`` from origami-score's profile of ``arch``, or ``(None, why not)``."""
    from .zeroshot.scoring import native_module

    try:
        module, _ = native_module()
        return (
            hardware_from_origami(arch, module.hardware_profile(arch), module.instructions(arch)),
            None,
        )
    except (ValueError, ImportError, OSError) as error:
        return None, str(error)


def origami_class(name, bits):
    """The ``peak_tflops`` key of an Origami data type, or None for a type with no class."""
    if name.startswith("Complex") or bits <= 0:
        return None
    if name.startswith("X"):
        return f"xf{bits}"
    return f"{'i' if name.startswith('Int') else 'f'}{bits}"


def hardware_from_origami(arch, hardware, instructions):
    """The roofline's device limits for an architecture, from Origami's profile of it.

    ``hardware`` and ``instructions`` are the scorer module's ``hardware_profile`` and
    ``instructions``. The peak of a type class is its fastest matrix instruction on every
    compute unit. The memory bound is the DRAM bandwidth Origami's model has on the profile,
    ``mem3_perf_ratio`` bytes per compute clock times the clock.
    """
    units, clock = int(hardware["N_CU"]), float(hardware["compute_clock_ghz"])
    peaks = {}
    for name, entry in instructions.items():
        key = origami_class(name, entry["bits"])
        best = max(
            (2 * m * n * k / cycles for m, n, k, cycles in entry["instructions"] if cycles > 0),
            default=0.0,
        )
        if key and best > 0:
            peaks[key] = max(peaks.get(key, 0.0), best * clock * 1e9 * units / 1e12)
    if "f16" not in peaks:
        raise ValueError(
            f"Origami lists no fp16 matrix instruction for {arch}: the roofline has no "
            "reference peak"
        )
    return Hardware(
        arch,
        (hardware.get("device") or {}).get("name") or arch,
        units,
        clock,
        float(hardware["mem3_perf_ratio"]) * clock,
        int(hardware["lds_capacity"]),
        peaks,
        source="Origami's hardware table and the profile's device record",
    )


@dataclass(frozen=True)
class Types:
    """Type characters of the A, B and D matrices and of the accumulator."""

    a: str
    b: str
    d: str
    compute: str

    @classmethod
    def of(cls, problem_type):
        """Storage types, with TF32 matrix math shown as the ``X`` input type."""
        from .corpus import features

        found = features(problem_type)
        a, b = found["a"], found["b"]
        if found["tf32"]:
            a, b = ("X" if value == "S" else value for value in (a, b))
        return cls(a, b, found["d"], found["compute"])


@dataclass(frozen=True)
class Geometry:
    """What the model reads from a stored kernel."""

    tile0: int
    tile1: int
    depth: int
    split: int  # 0 or less means the runtime chooses
    stream_k: bool
    threads: int
    wave: int
    lds: int
    matrix: bool
    swap: bool

    @classmethod
    def of(cls, solution, problem_type, stream_k=None):
        """Read the stored fields (or decode the solution name); None without a macro tile."""
        values = dict(solution)
        if not all(
            type(values.get(name)) is int for name in ("MacroTile0", "MacroTile1", "DepthU")
        ):
            from ..graph import decode_solution_name

            values.update(decode_solution_name(values.get("SolutionNameMin") or ""))
        try:
            tile0, tile1, depth = (
                int(values[name]) for name in ("MacroTile0", "MacroTile1", "DepthU")
            )
        except (KeyError, TypeError, ValueError):
            return None
        if min(tile0, tile1, depth) <= 0:
            return None
        threads = values.get("NumThreads")
        if type(threads) is not int or threads <= 0:
            group = values.get("WorkGroup") or [256]
            threads = math.prod(group) if all(type(item) is int for item in group) else 256
        split = values.get("GlobalSplitU")
        return cls(
            tile0=tile0,
            tile1=tile1,
            depth=depth,
            split=split if type(split) is int else 1,
            stream_k=(
                stream_k
                if stream_k is not None
                else type(values.get("StreamK")) is int and values["StreamK"] > 0
            ),
            threads=threads,
            wave=values.get("WavefrontSize") if values.get("WavefrontSize") in (32, 64) else 64,
            lds=values.get("LdsNumBytes") if type(values.get("LdsNumBytes")) is int else 0,
            matrix=bool(values.get("EnableMatrixInstruction", True))
            and bool(values.get("MatrixInstruction", [1])),
            swap=problem_type.get("Index01B") == 0,
        )


def _sizes(assertion):
    """An ``{index: size}`` assertion, stored as a mapping or a one-mapping list."""
    if isinstance(assertion, list) and assertion and isinstance(assertion[0], dict):
        assertion = assertion[0]
    if not isinstance(assertion, dict):
        return {}
    return {
        int(key): value for key, value in assertion.items() if type(value) is int and value >= 0
    }


def not_applicable(solution, problem, types, problem_type=None, *, stream_k=False):
    """Why a kernel cannot serve a size by its own predicates, or None if it can.

    With ``problem_type``, the predicates TensileLite's ``CompoundPredicates`` derives from the
    kernel's fields are checked too (``runtime_predicates``).
    """
    m, n, k, batch = problem["m"], problem["n"], problem["k"], problem["batch"]
    dims = {0: m, 1: n, 2: batch, 3: k}
    for name, value in (
        ("AssertFree0ElementMultiple", m),
        ("AssertFree1ElementMultiple", n),
        ("AssertSummationElementMultiple", k),
    ):
        step = solution.get(name, 1)
        if type(step) is int and step > 1 and value % step:
            return f"{name} {step}"
    for index, size in _sizes(solution.get("AssertSizeEqual")).items():
        if index in dims and size >= 0 and dims[index] != size:
            return f"AssertSizeEqual {index}={size}"
    for index, size in _sizes(solution.get("AssertSizeGreaterThan")).items():
        if index in dims and not dims[index] > size:
            return f"AssertSizeGreaterThan {index}>{size}"
    for index, size in _sizes(solution.get("AssertSizeLessThan")).items():
        if index in dims and not dims[index] < size:
            return f"AssertSizeLessThan {index}<{size}"
    anyless = _sizes(solution.get("AssertAnySizeLessThan"))
    if anyless and not any(index in dims and dims[index] < size for index, size in anyless.items()):
        return "AssertAnySizeLessThan"
    low, high = solution.get("AssertAIGreaterThanEqual", -1), solution.get(
        "AssertAILessThanEqual", -1
    )
    if (type(low) in (int, float) and low > 0) or (type(high) in (int, float) and high > 0):
        intensity = arithmetic_intensity(problem, types)
        if type(low) in (int, float) and low > 0 and intensity < low:
            return f"AssertAIGreaterThanEqual {low}"
        if type(high) in (int, float) and high > 0 and intensity > high:
            return f"AssertAILessThanEqual {high}"
    if problem_type is not None:
        return runtime_predicates(solution, problem, problem_type, types, stream_k=stream_k)
    return None


MIN_K_FOR_GSU = 32  # Contractions.MIN_K_FOR_GSU
BUFFER_LOAD_LIMIT = 1 << 32
BUFFER_STORE_LIMIT = 0xFFFFF000  # BufferStoreOffsetLimitCheck::BufferOOBBytes
MAX_GSU_WORKSPACE = 128 << 20  # MAX_GSU_WORKSPACE_SIZE of WorkspaceCheck
# The reason of the WorkspaceCheck task predicate, which the Prediction library evaluates only
# under uniform summation order (a request's own workspace limit applies under either).
WORKSPACE_CAP = "WorkspaceCheck: split workspace above 128 MiB"


def _int(solution, name, default=None):
    value = solution.get(name, default)
    return value if type(value) is int else default


def runtime_predicates(solution, problem, problem_type, types, *, stream_k=False):
    """The size predicates library creation attaches to a kernel, evaluated on one size.

    Mirrors ``Contractions.ProblemPredicate.CompoundPredicates`` and the C++ predicates of
    ``ContractionProblemPredicates.hpp``. A problem that names only its sizes is taken as
    ``REQUEST_ASSUMPTIONS`` say (packed, beta zero, C equal to D); one that states a request
    field (``REQUEST_FIELDS``) is evaluated as stated. It checks leading free sizes against the
    global read vector widths, the minimum K of a split reduction, an exact batch, the 32-bit
    buffer load and store extents, and the split workspace cap. A field the record does not
    store is not checked here; the written file is checked again after TensileLite derives
    every field (``library.validate``).
    """
    m, n, k, batch = problem["m"], problem["n"], problem["k"], problem["batch"]
    trans_a, trans_b = bool(problem_type.get("TransposeA")), bool(problem_type.get("TransposeB"))
    tlua, tlub = not trans_a, trans_b
    width_a, width_b = _int(solution, "GlobalReadVectorWidthA", 1), _int(
        solution, "GlobalReadVectorWidthB", 1
    )
    if tlua and width_a > 1 and m < width_a:
        return f"LeadingFree0SizesGreaterOrEqual {width_a}"
    if tlub and width_b > 1 and n < width_b:
        return f"LeadingFree1SizesGreaterOrEqual {width_b}"
    equal = _int(solution, "BatchSizeEqual")
    if equal is not None and batch != equal:
        return f"BatchSizeEqual {equal}"
    split = _int(solution, "GlobalSplitU", 1)
    if solution.get("_GlobalAccumulation") not in (None, "None") and not stream_k:
        if split not in (-1, 0, 1) and k < split * MIN_K_FOR_GSU:
            return f"GlobalSplitUCheckMinK {split}x{MIN_K_FOR_GSU}"
    beyond = offset_limit(solution, problem, problem_type, types)
    if beyond is not None:
        return beyond
    per_element = solution.get("_WorkspaceSizePerElemC")
    if type(per_element) in (int, float) and per_element > 0 and split > 1:
        if m * n * batch * per_element * split > MAX_GSU_WORKSPACE:
            return WORKSPACE_CAP
    return request_predicates(solution, problem, problem_type, types, stream_k=stream_k)


def offset_limit(solution, problem, problem_type, types):
    """The 32-bit buffer offset predicate a kernel fails at a size (``BufferLoadOffsetLimitCheck``
    of A or B, ``BufferStoreOffsetLimitCheck``), or None.

    Whatever else the kernel asserts, it cannot address the operands of a size it fails here."""
    m, n, k = problem["m"], problem["n"], problem["k"]
    trans_a, trans_b = bool(problem_type.get("TransposeA")), bool(problem_type.get("TransposeB"))
    tlua, tlub = not trans_a, trans_b
    width_a, width_b = _int(solution, "GlobalReadVectorWidthA", 1), _int(
        solution, "GlobalReadVectorWidthB", 1
    )
    tile0, tile1, depth = (_int(solution, name) for name in ("MacroTile0", "MacroTile1", "DepthU"))
    a_bytes, b_bytes = TYPE_BYTES.get(types.a, 2), TYPE_BYTES.get(types.b, 2)
    d_bytes = TYPE_BYTES.get(types.d, 2)
    if solution.get("BufferLoad") is True and None not in (tile0, tile1, depth):
        shift_a = (
            width_a if tlua and _int(solution, "AssertFree0ElementMultiple", 1) < width_a else 0
        )
        shift_b = (
            width_b if tlub and _int(solution, "AssertFree1ElementMultiple", 1) < width_b else 0
        )
        # (leading dimension, second size, depth or tile) of A and B, as stored column-major.
        lda, ldb = problem.get("lda"), problem.get("ldb")
        lda = (k if trans_a else m) if lda is None else lda
        ldb = (n if trans_b else k) if ldb is None else ldb
        a_extent = (lda, k, depth) if not trans_a else (lda, m, tile0)
        b_extent = (ldb, n, tile1) if not trans_b else (ldb, k, depth)
        for name, (lead, size, step), shift, element in (
            ("A", a_extent, shift_a, a_bytes),
            ("B", b_extent, shift_b, b_bytes),
        ):
            if (lead * min(step, size) + shift) * element >= BUFFER_LOAD_LIMIT:
                return f"BufferLoadOffsetLimitCheck {name}"
    if solution.get("BufferStore") is True and tile1 is not None:
        ldd = problem.get("ldd")
        if (m if ldd is None else ldd) * min(tile1, n) * d_bytes >= BUFFER_STORE_LIMIT:
            return "BufferStoreOffsetLimitCheck"
    return None


# What the size model takes a request to be when it names only its sizes. A certificate is a
# statement about requests inside these; ``outside_assumptions`` names what one steps out of.
REQUEST_ASSUMPTIONS = (
    {
        "name": "storage",
        "assumed": "packed column-major",
        "meaning": "every leading dimension is the stored row count, every batch stride the "
        "matrix size",
        "fields": [f"ld{o}" for o in "abcd"] + [f"stride_{o}" for o in "abcd"],
        "predicates": [
            "BufferLoadOffsetLimitCheck",
            "BufferStoreOffsetLimitCheck",
            "StrideAEqual",
            "StrideBEqual",
            "StrideCEqual",
            "StrideDEqual",
            "StrideAMultiple",
            "StrideBMultiple",
        ],
    },
    {
        "name": "beta",
        "assumed": 0,
        "meaning": "C is not read: the arithmetic intensity counts A, B and D bytes only",
        "fields": ["beta"],
        "predicates": [
            "BetaZero",
            "AIGreaterThanEqual",
            "AILessThanEqual",
            "BufferLoadOffsetLimitCheck_Beta",
        ],
    },
    {
        "name": "c_equals_d",
        "assumed": True,
        "meaning": "when beta is nonzero the result overwrites C; with beta zero C is not read",
        "fields": ["c_equals_d"],
        "predicates": ["CEqualsD"],
    },
    {
        "name": "alpha",
        "assumed": "host scalar",
        "meaning": "alpha is one host value; a device scalar or a vector needs the library's "
        "alpha-vector modes",
        "fields": ["alpha_source"],
        "predicates": ["UseScaleAlphaVec"],
    },
    {
        "name": "workspace_bytes",
        "assumed": MAX_GSU_WORKSPACE,
        "meaning": "the caller's workspace holds any split reduction below the runtime's cap; "
        "an automatic split is taken as admitted",
        "fields": ["workspace_bytes"],
        "predicates": ["WorkspaceCheck"],
    },
)
REQUEST_FIELDS = frozenset(
    {field for item in REQUEST_ASSUMPTIONS for field in item["fields"]} | {"alpha"}
)
ASSUMPTIONS_SCHEMA = "kintsugi.request-assumptions/1"


def request_assumptions():
    """The assumptions as a JSON-ready record for a job, a plan or another tool."""
    return {
        "schema": ASSUMPTIONS_SCHEMA,
        "scope": "a library's selection check, and every throughput-loss statistic, holds for "
        "requests inside these",
        "assumptions": [dict(item) for item in REQUEST_ASSUMPTIONS],
    }


# The stride assertions a kernel can carry (Contractions.ASSERT_DIM_MAP_PREDICATES), each with
# the operand it reads and whether the stride must equal or be a multiple of the value.
STRIDE_ASSERTIONS = {
    "AssertStrideAEqual": ("a", "equal"),
    "AssertStrideBEqual": ("b", "equal"),
    "AssertStrideCEqual": ("c", "equal"),
    "AssertStrideDEqual": ("d", "equal"),
    "AssertStrideAMultiple": ("a", "multiple"),
    "AssertStrideBMultiple": ("b", "multiple"),
}


class ReplayUnavailable(ValueError):
    """A stated request whose admission this model cannot decide; no verdict is given."""


def stored_shape(m, n, k, trans_a, trans_b):
    """``{operand: (rows, columns)}`` as stored column-major; a transposed operand is K-first."""
    return {
        "a": (k, m) if trans_a else (m, k),
        "b": (n, k) if trans_b else (k, n),
        "c": (m, n),
        "d": (m, n),
    }


def request_strides(problem, problem_type):
    """``{operand: (1, leading dimension, batch stride)}`` of a request.

    A leading dimension or batch stride the request does not state (absent or None) is the
    packed one; a stated value is kept as it is, zero included.
    """
    shape = stored_shape(
        problem["m"],
        problem["n"],
        problem["k"],
        bool(problem_type.get("TransposeA")),
        bool(problem_type.get("TransposeB")),
    )
    strides = {}
    for operand, (rows, columns) in shape.items():
        lead, stride = problem.get(f"ld{operand}"), problem.get(f"stride_{operand}")
        lead = rows if lead is None else lead
        strides[operand] = (1, lead, lead * columns if stride is None else stride)
    return strides


def outside_assumptions(request, problem_type=None):
    """Names of the assumptions ``request`` (sizes plus any request field) does not meet."""
    found = []
    if request.get("beta"):
        found.append("beta")
        if request.get("c_equals_d") is False:
            found.append("c_equals_d")
    if request.get("alpha_source", "host") != "host":
        found.append("alpha")
    workspace = request.get("workspace_bytes")
    if workspace is not None and workspace < MAX_GSU_WORKSPACE:
        found.append("workspace_bytes")
    layout = REQUEST_ASSUMPTIONS[0]["fields"]
    if any(request.get(key) is not None for key in layout):
        packed = {key: value for key, value in request.items() if key not in layout}
        if request_strides(request, problem_type or {}) != request_strides(
            packed, problem_type or {}
        ):
            found.insert(0, "storage")
    return found


def required_workspace(solution, problem, problem_type, *, stream_k=False):
    """Bytes of split workspace the runtime requires of a request, counted as
    ``ContractionSolution::requiredWorkspaceSizeGsu`` does, which is whole tiles times the
    split the launch uses. An automatic split (``GlobalSplitU`` -1) is taken from
    ``automatic_split`` at the request's ``compute_units``, with the limit stated there. A
    Stream-K kernel never needs more than it is given. ReplayUnavailable when the split or
    the kernel's accounting is not modelled.
    """
    per_element, split = solution.get("_WorkspaceSizePerElemC"), _int(solution, "GlobalSplitU", 1)
    if stream_k or type(per_element) not in (int, float) or per_element <= 0 or split in (0, 1):
        return 0
    custom = solution.get("CustomKernel")
    # A generated kernel records its own name there and keeps the generated accounting
    # (ContractionSolution::requiredWorkspaceSizeForSplitTiles).
    if custom and not (
        isinstance(custom, dict) and (custom.get("generated") or not custom.get("name"))
    ):
        raise ReplayUnavailable("the workspace of a custom kernel is not modelled")
    tile0, tile1 = _int(solution, "MacroTile0"), _int(solution, "MacroTile1")
    if not tile0 or not tile1:
        raise ReplayUnavailable("the kernel record has no macro tile")
    m, n, k, batch = problem["m"], problem["n"], problem["k"], problem["batch"]
    if split < 0:
        split = automatic_split(
            solution, problem_type, problem.get("compute_units"), m, n, batch, k
        )
    if split <= 1:
        return 0
    return math.ceil(m / tile0) * math.ceil(n / tile1) * split * batch * tile0 * tile1 * per_element


def automatic_split(solution, problem_type, compute_units, m, n, batch, k):
    """The split Origami's grid selection chooses for an automatic kernel at one size, from
    TensileLite's ``AutomaticSplit``. ``compute_units`` is the count HIP reports for the device.

    The runtime computes its own split (``calculateAutoGSU``). Where Origami's is the lower
    one, the replay counts less workspace than the runtime requires, and it can admit a
    kernel that the runtime refuses for workspace. ReplayUnavailable if the split cannot be
    resolved.
    """

    class Stored(dict):
        def getAttributes(self):
            return self

    try:
        from tensilelite.Kintsugi.automatic import AutomaticSplit, UnresolvedSplit
    except ImportError as error:
        raise ReplayUnavailable(f"no automatic-split resolver: {error}") from None
    try:
        # A header without FusedA2A is not a fused GEMM (Contractions.CompoundPredicates);
        # a stored solution that carries its own problem type keeps it.
        header = {"FusedA2A": "Disabled", **problem_type}
        launch = AutomaticSplit.bind(Stored({"ProblemType": header, **solution}), compute_units)
        return launch.resolve(m, n, batch, k)
    except (UnresolvedSplit, KeyError, TypeError) as error:
        raise ReplayUnavailable(f"automatic split unresolved: {error}") from None


def request_predicates(solution, problem, problem_type, types, *, stream_k=False):
    """The predicates that read what a request states beyond its sizes (None if admitted).

    They are the stride assertions (``STRIDE_ASSERTIONS``) on the request's effective strides, a
    required alpha, a library without beta, the 32-bit extent of C when beta reads it, and the
    split workspace against a stated caller workspace. A problem that states no request field
    is not evaluated here, since it is the assumed request.
    """
    if REQUEST_FIELDS.isdisjoint(problem):
        return None
    strides = request_strides(problem, problem_type)
    for name, (operand, kind) in STRIDE_ASSERTIONS.items():
        for index, value in _sizes(solution.get(name)).items():
            stride = strides[operand][index] if index < 3 else None
            if stride is None or (
                stride != value if kind == "equal" else value == 0 or stride % value
            ):
                return f"{name} {index}{'=' if kind == 'equal' else '%'}{value}"
    if solution.get("AssertAlphaValue") in (1, [1]) and problem.get("alpha", 1) != 1:
        return "AlphaValue 1"
    if problem.get("beta"):
        if problem_type.get("UseBeta") is False:
            return "BetaZero"
        tile1 = _int(solution, "MacroTile1")
        extent = strides["c"][1] * min(tile1 or 0, problem["n"]) * TYPE_BYTES.get(types.d, 2)
        if solution.get("BufferLoad") is True and extent >= BUFFER_LOAD_LIMIT:
            return "BufferLoadOffsetLimitCheck_Beta"
    workspace = problem.get("workspace_bytes")
    if workspace is not None:
        needed = required_workspace(solution, problem, problem_type, stream_k=stream_k)
        if needed > workspace:
            return f"WorkspaceCheck: the split workspace {needed} exceeds the request's {workspace}"
    return None


def arithmetic_intensity(problem, types):
    """Flops over A, B and C bytes, as ContractionProblemGemm computes it. Beta is zero unless
    the request states one; then beta*C joins the flops and C is read as well as written."""
    m, n, k, batch = problem["m"], problem["n"], problem["k"], problem["batch"]
    read_c = 2 if problem.get("beta") else 1
    flops = 2 * m * n * k * batch + (2 * m * n * batch if read_c == 2 else 0)
    size = (
        m * k * batch * TYPE_BYTES.get(types.a, 2)
        + k * n * batch * TYPE_BYTES.get(types.b, 2)
        + read_c * m * n * batch * TYPE_BYTES.get(types.d, 2)
    )
    return flops / size


def ideal_us(problem, types, device):
    """The size's own roofline plus launch time, in microseconds. No kernel can be faster."""
    m, n, k, batch = problem["m"], problem["n"], problem["k"], problem["batch"]
    flops = 2 * m * n * k * batch
    size = (
        m * k * batch * TYPE_BYTES.get(types.a, 2)
        + k * n * batch * TYPE_BYTES.get(types.b, 2)
        + m * n * batch * TYPE_BYTES.get(types.d, 2)
    )
    peak = device.peak(types.a, types.b, types.compute) * 1e12
    return max(flops / peak, size / (device.hbm_gbps * 1e9)) * 1e6 + device.launch_us


SPLITS = (1, 2, 4, 8, 16, 32)
OVERLAP_LOSS = 0.05


class Roofline:
    """A first-order latency model of tiles, waves, loop iterations and bytes. Unvalidated."""

    name = "roofline"
    kind = "analytical"

    def __init__(self, device):
        self.device = device

    def describe(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "hardware": {
                key: value
                for key, value in self.device.__dict__.items()
                if key not in ("l2_bytes_per_clock_per_cu",)
            },
            "limits": (
                "First-order model: wave and tile quantization, loop iterations bounded by the "
                "nominal matrix peak and an assumed L2 bandwidth per CU, and the HBM bound. It "
                "ignores scheduling, cache reuse across workgroups, instruction latency and "
                "clocks under load. The shorter of compute and HBM time is taken as 95% hidden. "
                "Not validated against measurements."
            ),
        }

    def latency(self, geometry, problem, types, vector_rate=None):
        """``(microseconds, None)``, or ``(None, reason)`` when no split fits the loop count.

        An unsplit launch fits any K. At K = 0 it has no loop iteration and runs the epilogue
        alone. ``vector_rate`` is the fraction of the peak a kernel without a matrix instruction
        reaches (default 1/8, a flat guess); a caller that models the kernel's register
        blocking passes its own.
        """
        device = self.device
        m, n, k, batch = problem["m"], problem["n"], problem["k"], problem["batch"]
        if geometry.swap:
            m, n = n, m
        tiles = math.ceil(m / geometry.tile0) * math.ceil(n / geometry.tile1) * batch
        waves = max(1, geometry.threads // geometry.wave)
        resident = 4 if geometry.lds <= 0 else max(1, min(4, device.lds_bytes // geometry.lds))
        resident = max(1, min(resident, 16 // waves if waves < 16 else 1))
        busy = min(1.0, waves * resident / 4)
        peak = device.peak(types.a, types.b, types.compute) * 1e12
        vector = 0.125 if vector_rate is None else vector_rate
        rate = peak / device.compute_units * busy * (1.0 if geometry.matrix else vector)
        clock = device.clock_ghz * 1e9
        bandwidth = device.l2_bytes_per_clock_per_cu * clock
        a_bytes, b_bytes = TYPE_BYTES.get(types.a, 2), TYPE_BYTES.get(types.b, 2)
        iteration = max(
            2 * geometry.tile0 * geometry.tile1 * geometry.depth / rate,
            (geometry.tile0 * a_bytes + geometry.tile1 * b_bytes) * geometry.depth / bandwidth,
        )
        epilogue = (
            geometry.tile0 * geometry.tile1 * TYPE_BYTES.get(types.d, 2) / bandwidth + 600 / clock
        )
        loops = math.ceil(k / geometry.depth)
        slots = device.compute_units * resident
        if geometry.stream_k:
            work = tiles * loops
            per_cu = math.ceil(work / slots) * resident
            fixup = 0.0
            if tiles % device.compute_units:
                fixup = geometry.tile0 * geometry.tile1 * 8 / bandwidth
            compute = per_cu * iteration + math.ceil(tiles / slots) * resident * epilogue + fixup
        else:
            splits = [geometry.split] if geometry.split > 0 else SPLITS
            compute = math.inf
            for split in splits:
                # At K = 0 the loop count is 0 and the host still launches unsplit.
                if split > max(loops, 1):
                    continue
                units = tiles * split
                rounds = math.ceil(units / slots) * resident
                time_ = rounds * (math.ceil(loops / split) * iteration + epilogue)
                if split > 1:
                    reduction = m * n * batch * 4 * split * 2 / (device.hbm_gbps * 1e9)
                    time_ += reduction + device.launch_us * 1e-6
                compute = min(compute, time_)
            if compute == math.inf:
                return None, "GlobalSplitU exceeds the loop count of this K"
        memory = (
            m * k * batch * a_bytes
            + k * n * batch * b_bytes
            + m * n * batch * TYPE_BYTES.get(types.d, 2)
        ) / (device.hbm_gbps * 1e9)
        # The shorter of the two phases is assumed mostly hidden behind the longer one.
        hidden = max(compute, memory) + OVERLAP_LOSS * min(compute, memory)
        return hidden * 1e6 + device.launch_us, None


@dataclass
class Scores:
    """Latency in microseconds by (kernel row, size column); pairs without one are absent."""

    backend: dict
    latency: dict = field(default_factory=dict)
    reasons: dict = field(default_factory=dict)  # reason -> count of cells without an answer
    complete: bool = True

    def note(self, reason):
        self.reasons[reason] = self.reasons.get(reason, 0) + 1


def _stream_k(kernel):
    return getattr(kernel, "stream_k", None)


def roofline_scores(model, kernels, problems, problem_type, types, deadline=None):
    """Score every (kernel, size) pair the kernel's predicates allow, until ``deadline``."""
    scores = Scores(model.describe())
    geometries = [
        Geometry.of(kernel.solution, problem_type, _stream_k(kernel)) for kernel in kernels
    ]
    for index, kernel in enumerate(kernels):
        if deadline is not None and time.monotonic() > deadline:
            scores.complete = False
            reason = "time budget reached before every kernel was modeled"
            missing = (len(kernels) - index) * len(problems)
            scores.reasons[reason] = scores.reasons.get(reason, 0) + missing
            break
        geometry = geometries[index]
        for column, size in enumerate(problems):
            reason = not_applicable(
                kernel.solution, size, types, problem_type, stream_k=bool(_stream_k(kernel))
            )
            if reason is None and geometry is None:
                reason = "no macro tile in the stored kernel"
            if reason is None:
                value, reason = model.latency(geometry, size, types)
                if value is not None:
                    scores.latency[index, column] = value
                    continue
            scores.note(reason)
    return scores


PROBE_PARAM = "PrefetchGlobalRead"
# The detail an origami-score build without structural (compile_time) edit scoring returns for
# the probe edit. Such a build scores only launch edits (GlobalSplitU, WorkGroupMapping), which
# the analytical model refuses before it computes the incumbent latency.
_STALE_SCORER = "unsupported parameter"


class OrigamiProbe:
    """Origami's models through ``origami-score``, one probe exact row per (kernel, size)."""

    kind = "analytical"

    def __init__(self, model, executable=None, chunk=2000, compute_units=None):
        if model not in ("origami-analytical", "formocast"):
            raise ValueError(f"unknown Origami model {model!r}")
        self.name = model
        self.executable = executable or os.environ.get("KINTSUGI_SCORER", "origami-score")
        self.chunk = chunk
        self.compute_units = compute_units

    def available(self):
        return shutil.which(self.executable) is not None

    @staticmethod
    def refuses(solution, stream_k=None):
        """Why origami-score cannot score a stored kernel at all, if it is known in advance."""
        legacy = type(solution.get("StreamK")) is int and solution["StreamK"] > 0
        if (
            stream_k
            or legacy
            or solution.get("_GlobalAccumulation") == "PartialsBuffer"
            or solution.get("TileProcessingStrategy") == "StreamK"
        ):
            return "origami-score scores grid kernels; this one is a Stream-K kernel"
        if solution.get("ClusterDim", [1, 1]) not in ([1, 1], None):
            return "origami-score scores unclustered kernels"
        return None

    @staticmethod
    def unprobeable(solution):
        """Why the probe edit cannot be laid on a stored kernel, or None if it can."""
        value = solution.get(PROBE_PARAM)
        if type(value) is not int or not 0 <= value <= 16:
            return (
                f"the stored kernel has no {PROBE_PARAM} in 0..16, so origami-score has no "
                "probe edit to score it through"
            )
        return None

    def stale(self):
        return (
            f"{self.executable} predates structural (compile_time) edit scoring and cannot "
            "score a stored kernel; rebuild it from shared/origami "
            "(-DORIGAMI_BUILD_EDIT_DELTA_CLI=ON)"
        )

    def describe(self):
        return {
            "name": self.name,
            "kind": "simulation" if self.name == "formocast" else "analytical",
            "executable": self.executable,
            "limits": (
                "Origami's estimate of each stored kernel at each size, read as the incumbent "
                "latency of a probe edit. A kernel the runtime splits automatically "
                "(GlobalSplitU 0 or less) is scored at split 1. Not a measurement."
            ),
        }

    def scores(self, kernels, cells, header, problems, deadline=None):
        """Score ``cells`` (kernel row, size column) in chunks, until ``deadline``.

        Raises ValueError when the executable is not on ``PATH``.
        """
        from ..scoring import OrigamiScorer

        result = Scores(self.describe())
        if not self.available():
            raise ValueError(
                f"{self.executable} is not on PATH: build origami-score (shared/origami, "
                "-DORIGAMI_BUILD_EDIT_DELTA_CLI=ON) and set KINTSUGI_SCORER, or use the roofline backend"
            )
        probed = []
        for cell in cells:
            reason = self.unprobeable(kernels[cell[0]].solution)
            if reason is None:
                probed.append(cell)
            else:
                result.note(reason)
        cells = probed
        with tempfile.TemporaryDirectory(prefix="kintsugi-probe-") as scratch:
            for start in range(0, len(cells), self.chunk):
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    result.complete = False
                    reason = "time budget reached before this pair was scored"
                    result.reasons[reason] = result.reasons.get(reason, 0) + len(cells) - start
                    break
                chunk = cells[start : start + self.chunk]
                plan, order = self._probe(Path(scratch), kernels, chunk, header, problems)
                scorer = OrigamiScorer(self.executable, self.name, Path(scratch), timeout=remaining)
                try:
                    response = scorer.predict(plan)
                except subprocess.TimeoutExpired:
                    result.complete = False
                    reason = "time budget reached before this pair was scored"
                    result.reasons[reason] = result.reasons.get(reason, 0) + len(cells) - start
                    break
                rows = {row["edit_id"]: row for row in response["predictions"]}
                for identifier, cell in order:
                    row = rows.get(identifier)
                    if row and row["status"] == "ok" and row["base_us"]:
                        result.latency[cell] = row["base_us"]
                    elif row and row["detail"] == _STALE_SCORER:
                        result.note(self.stale())
                    else:
                        result.note(row["detail"] if row else "no score")
        return result

    def _probe(self, scratch, kernels, cells, header, problems):
        """Write a scratch Equality file, one exact row per cell; return the plan and order.

        ``order`` pairs each probe edit's id with its cell. A kernel the runtime splits
        automatically is stored with GlobalSplitU 1.
        """
        slots, solutions = {}, []
        rows, edits, order = [], [], []
        for kernel_index, _ in cells:
            if kernel_index not in slots:
                solution = dict(kernels[kernel_index].solution)
                if type(solution.get("GlobalSplitU")) is not int or solution["GlobalSplitU"] <= 0:
                    solution["GlobalSplitU"] = 1
                solution["SolutionIndex"] = len(solutions)
                slots[kernel_index] = len(solutions)
                solutions.append(solution)
        for kernel_index, problem_index in cells:
            size = problems[problem_index]
            rows.append(
                [[size["m"], size["n"], size["batch"], size["k"]], [slots[kernel_index], 0.0]]
            )
        logic = {
            "MinimumRequiredVersion": header.get("MinimumRequiredVersion") or "5.0.0",
            "ScheduleName": header.get("ScheduleName"),
            "ArchitectureName": header["ArchitectureName"],
            # The scorer compares a logic file's CUCount with its own count, which is in
            # Origami's unit. A plan that states the count is checked on the scorer's response
            # in the unit HIP reports, so its scratch logic states none.
            "CUCount": None if self.compute_units is not None else header.get("CUCount"),
            "DeviceNames": header.get("DeviceNames") or [],
            "ProblemType": header["ProblemType"],
            "Solutions": solutions,
            "IndexOrder": [2, 3, 0, 1],
            "ExactLogic": rows,
            "RangeLogic": None,
            "PerfMetric": "DeviceEfficiency",
            "LibraryType": "Equality",
        }
        import yaml

        data = yaml.safe_dump(logic, sort_keys=False).encode("utf-8")
        name = f"probe-{sha256(data)[:12]}.yaml"
        (scratch / name).write_bytes(data)
        source = dict(
            logic_file=name,
            logic_sha256=sha256(data),
            tensilelite_git="0" * 40,
            edit_id_scheme=ROW_SCHEME,
        )
        for ordinal, (kernel_index, problem_index) in enumerate(cells):
            solution = solutions[slots[kernel_index]]
            before = solution[PROBE_PARAM]  # scores() drops the kernels unprobeable() refuses
            after = 2 if before == 1 else 1
            size = problems[problem_index]
            edit = {
                "tier": "compile_time",
                "exact_index": ordinal,
                "solution_index": slots[kernel_index],
                "problem": dict(m=size["m"], n=size["n"], k=size["k"], batch=size["batch"]),
                "param": PROBE_PARAM,
                "from": before,
                "to": after,
                # The probe reads only the incumbent endpoint; the edited one is discarded.
                "legal": True,
                "reject_reasons": [],
                "state": {PROBE_PARAM: after},
                "removed": [],
            }
            edit["id"] = edit_id(edit, source)
            edits.append(edit)
            order.append((edit["id"], (kernel_index, problem_index)))
        plan = {
            "arch": header["ArchitectureName"],
            # The count HIP reports. A forecast of a device that reports another is refused.
            "compute_units": self.compute_units,
            "problem_type": header["ProblemType"],
            "source": source,
            "edits": edits,
        }
        encode(plan)  # fail here, not in the scorer, on a value JSON cannot carry
        return plan, order


def backend_names():
    return ("roofline", "origami-analytical", "formocast")


def origami_hardware(executable=None):
    """What origami-score models for each architecture Origami names.

    The scorer module gives its architectures and the profile it builds for each from its
    reference device record, returned as ``{"compute_units", "formocast"}``. ``formocast`` says
    whether Formocast has constants for the architecture. An architecture without a record
    maps to the scorer's reason (a string). Empty when there is no scorer module to ask.
    """
    from .zeroshot.scoring import native_module

    try:
        module, _ = native_module(executable)
    except (ValueError, ImportError, OSError):
        return {}
    modeled = {}
    for arch in module.architectures():
        try:
            profile = module.hardware_profile(arch)
        except ValueError as error:
            modeled[str(arch)] = str(error)
            continue
        modeled[str(arch)] = {
            "compute_units": int(profile["N_CU"]),
            "formocast": profile.get("formocast") is not None,
        }
    return modeled


def origami_modeled(executable=None, backend="origami-analytical"):
    """The architectures an Origami backend can score. origami-score must have a profile for
    one (a reference device record), and for ``formocast`` also Formocast's own constants."""
    return sorted(
        arch
        for arch, found in origami_hardware(executable).items()
        if isinstance(found, dict) and (backend != "formocast" or found["formocast"])
    )


def origami_unsupported(
    arch, compute_units=None, executable=None, backend="origami-analytical", nominal=None
):
    """Why an Origami backend of origami-score cannot model this device, or None if it can.

    ``compute_units`` is the count HIP reports for the device. ``nominal`` is the count of a
    nominal device in Origami's unit, which is the unit of the scorer's own count.
    """
    probe = OrigamiProbe("origami-analytical", executable)
    if not probe.available():
        return (
            f"{probe.executable} is not installed: build origami-score (shared/origami, "
            "-DORIGAMI_BUILD_EDIT_DELTA_CLI=ON) and set KINTSUGI_SCORER"
        )
    if arch is None:
        return None
    hardware = origami_hardware(probe.executable)
    if not hardware:
        return f"no scorer module beside {probe.executable}: rebuild origami-score"
    modeled = hardware.get(arch)
    if modeled is None:
        return (
            f"Origami's hardware table names no architecture {arch} (it names "
            f"{', '.join(sorted(hardware))})"
        )
    if not isinstance(modeled, dict):
        return f"origami-score has no hardware model for {arch}: {modeled}"
    if backend == "formocast" and not modeled["formocast"]:
        return f"Formocast has no constants for {arch}"
    units = modeled["compute_units"]
    if nominal is not None and nominal != units:
        return f"origami-score models {arch} with {units} CUs, not {nominal}"
    if compute_units is None:
        return None
    reported = _reported_units(arch, units, probe.executable)
    if reported is None:
        return (
            f"origami-score models {arch} with {units} of Origami's CUs, which cannot be "
            "converted to the count HIP reports (the conversion needs Origami's Python package "
            "with hardware_t.get_simds_per_cu)"
        )
    if reported != compute_units:
        stated = "" if reported == units else f" ({reported} as HIP reports them)"
        return f"origami-score models {arch} with {units} CUs{stated}, not {compute_units}"
    return None


def _reported_units(arch, units, executable):
    """The CU count HIP reports for the device origami-score models for ``arch``, or None.

    ``units`` is Origami's count. It is kept where no scorer module states the device record.
    """
    from ..scoring import reported_units as convert
    from .zeroshot.scoring import native_module

    try:
        profile = native_module(executable)[0].hardware_profile(arch)
    except (ValueError, ImportError, OSError):
        return units
    return convert(arch, profile)


def reported_units(arch, nominal):
    """The CU count HIP reports for a device with ``nominal`` of Origami's CUs.

    None without Origami's ratio, which needs Origami's Python package.
    """
    from ..scoring import reported_units as convert

    return convert(arch, {"N_CU": nominal, "device": {"kind": "nominal"}})


def resolve(name, arch=None, compute_units=None, nominal=None):
    """The analytical backend to use for a device.

    ``auto`` is Origami's analytical model when origami-score is installed and models the
    device, else the roofline. An explicitly named Origami backend that cannot run for a given
    ``arch`` is an error that says why, never a silent fallback; without ``arch`` it is returned
    unchecked. ``compute_units`` and ``nominal`` are those of ``origami_unsupported``.
    """
    if name in (None, "auto"):
        if origami_unsupported(arch, compute_units, nominal=nominal) is None:
            return "origami-analytical"
        return "roofline"
    if name not in backend_names():
        raise ValueError(
            f"unknown analytical backend {name!r}; expected one of {', '.join(backend_names())}"
        )
    if name != "roofline":
        reason = origami_unsupported(arch, compute_units, backend=name, nominal=nominal)
        if reason is not None and arch is not None:
            raise ValueError(f"The {name} backend cannot run here: {reason}. Use roofline.")
    return name
