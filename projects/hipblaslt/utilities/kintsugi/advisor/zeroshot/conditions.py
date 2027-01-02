# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The run-time conditions a frozen zero-shot library must be exercised under.

A condition is what a request states beyond its problem type and its sizes, such as a nonzero
beta, C in the same memory as D or apart from it, a bias vector of some type, an activation,
padded leading dimensions or batch strides, the batch layout, the alpha source, operand
scaling, or a small workspace. Exercising one means timing a request that states it and
capturing the kernel that served it; nothing here checks a kernel's output. The batch count is
a size. The evaluation sizes draw it, and a condition on a batch is planned at a batched size.

No list of cases is written by hand. Per library the conditions come from:

- the values its ``ProblemType`` header enables (each activation of its whitelist, each bias
  data type, its alpha-vector bits, its scaling and batch layout) and its kernels' fields;
- the request predicates of the runtime, that is every predicate of
  ``ContractionProblemPredicates.hpp`` that reads a request property (``predicate_reads``), the
  alpha-vector modes of ``ScaleAlphaVec.hpp`` with the modes the host sets, and the stride
  assertions of ``Contractions.py``;
- the benchmark client, that is its argument table and parser, the activations its epilogue
  switch forwards and the layout it raises leading dimensions and strides to.

Every (library, condition) pair is ``planned`` or ``excluded`` with a reason and its evidence
(``for_library``). ``OTHER_PREDICATES`` and ``OTHER_OPTIONS`` name every runtime predicate and
client option that is not a condition; ``unclassified`` reports any other.

No bench flag is built in. The methodology gives the arguments of a condition; the request a
rendered command makes the client issue is then derived from that command and the client's
own defaults (``request_of``) and must be the condition and nothing else (``check_case``).
The dispatch replay reads the same derived request. A condition whose parameters the
shipped default methodology keeps at the client's default request (``client_defaults``, read
from the client's option table) is excluded by the plan (``left_to_base``) when the library's
base cases issue that request, because they time it. A base case that does not issue that request
leaves the condition planned and named.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import math
import os
import re
import shlex
import string
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

SCHEMA = "kintsugi.eval-conditions/2"
PROJECT = Path(__file__).resolve().parents[4]  # the hipBLASLt project
SOURCES = {
    "predicates": "tensilelite/include/Tensile/ContractionProblemPredicates.hpp",
    "task_predicates": "tensilelite/include/Tensile/ContractionTaskPredicates.hpp",
    "alpha_modes": "tensilelite/include/Tensile/ScaleAlphaVec.hpp",
    "assertions": "tensilelite/tensilelite/Contractions.py",
    "bench": "clients/bench/src/client.cpp",
    "bench_parser": "clients/bench/include/program_options.hpp",
    "bench_names": "clients/common/include/hipblaslt_datatype2string.hpp",
    "bench_cases": "clients/common/include/testing_matmul.hpp",
    "bench_layout": "clients/common/src/hipblaslt_arguments.cpp",
}
# What the hipBLASLt host makes of a request, copied from HOST_SOURCE. A session that reads no
# existing logic is denied that directory, so the catalog cannot read it. ``host_facts`` reads
# the file where it is allowed, and a test pins these copies to it.
HOST_SOURCE = "library/src/amd_detail/rocblaslt/src/tensile_host.cpp"
HOST_VECTOR_MODE = 1  # an alpha vector is requested as mode 1; a device scalar as its own bit
HOST_ACTIVATIONS = {  # the epilogue the client sets, and the activation the host requests for it
    "RELU": "relu",
    "GELU": "gelu",
    "SWISH_EXT": "silu",
    "CLAMP_EXT": "clamp",
    "SIGMOID": "sigmoid",
}
# The accessor of ContractionProblemGemm a predicate must call to read a request property.
ACCESSORS = {
    "storage": r"\.strides\(\)",
    "beta": r"\.beta\(\)|betaRestriction\(\)|arithmeticIntensity\(\)",
    "c_equals_d": r"cEqualsD\(\)",
    "alpha": r"alphaRestriction\(\)|useScaleAlphaVec\(\)|deviceScalarAlpha\(\)",
    "bias": r"useBias\(\)|\.bias\(\)|biasSrc\(\)",
    "activation": r"activation(Type|Enum|ComputeType|NoGuard)\(\)",
    "batch_layout": r"stridedBatched\(\)",
    "scaling": r"useScaleAB\(\)|useScaleCD\(\)",
}
# Runtime predicates that read no request property of ACCESSORS, by what they do read.
OTHER_PREDICATES = {
    "sizes: evaluated on M, N, K and batch, which the sampled and evaluation sizes cover": (
        "Free0SizeMultiple Free1SizeMultiple BatchSizeMultiple BatchSizeEqual BoundSizeMultiple "
        "SynchronizerSizeCheck ProblemSizeEqual MaxProblemSizeGreaterThan SizeEqual "
        "SizeGreaterThan SizeLessThan SizeMultiple SizeInRange LeadingFree0SizesGreaterOrEqual "
        "LeadingFree1SizesGreaterOrEqual WorkgroupNumberCheck PersistentKernelCheck "
        "GlobalSplitUCheckMinK"
    ),
    "problem type: an equality on the library header, enumerated by the coverage gate": (
        "TypesEqual OperationIdentifierEqual HighPrecisionAccumulate AmaxDCheck PeerDCheck "
        "GroupedGemm UseGradient UseE DataTypeE UseGateResidual GateResidualDataTypeWhiteList "
        "Sparse MetadataLayout SwizzleTensorA SwizzleTensorB FusedA2A F32XdlMathOp "
        "SupportDeviceUserArguments MXBlockA MXBlockB MXBlockFreeA MXBlockFreeB DataTypeMXSA "
        "DataTypeMXSB MXScaleFormatEquals MXScalesPreSwizzled ScaleBlockSizeA Int4EncodingA "
        "ScaleZeroPointA"
    ),
    "dispatch: the device, the handle's policy or the library's matching table": (
        "KernelLanguageCompatible DeterministicMode CUEfficiency ExperimentalStreamK "
        "ExperimentalMLP WorkgroupMappingXCCCheck EqualityMatching RangeMatching "
        "FreeSizeMatching PredictionMatching GridBasedMatching MeshBasedMatching"
    ),
    "kernel variant: the FAST_ACCUM variant library creation restricts a logic file to": (
        "WmmaHighPrecisionVariantEqual"
    ),
}
# Client options that qualify a condition, read into the request and never a condition alone.
QUALIFIERS = ("alphai", "betai", "bias_type", "bias_source", "any_stride")
# The word of a timing command where the arguments of a condition are placed.
PLACE = "{condition}"
# The executable whose arguments are read word for word, as its parser reads them. Any other
# executable is a replacement runner, and only the client options among its words are read.
RUNNER = "hipblaslt-bench"
# The spelling the client rewrites before it parses (fix_batch of clients/bench/src/client.cpp).
LEGACY = {"--batch": "--batch_count"}
# A number as the client's sscanf reads all of it. sscanf takes a leading part of any other word
# (1 of 1_000) without an error.
NUMBERS = {
    float: re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"),
    int: re.compile(r"[+-]?\d+"),
}
# The value types of the client's options (program_options.hpp, set_val) that are numbers,
# by the syntax of each; a string or a character is any word.
VALUE_SYNTAX = {
    "float": NUMBERS[float],
    "double": NUMBERS[float],
    "int": NUMBERS[int],
    "int32_t": NUMBERS[int],
    "int64_t": NUMBERS[int],
    "uint32_t": re.compile(r"\+?\d+"),
    "size_t": re.compile(r"\+?\d+"),
}
# What each of those types holds. sscanf reports no error for a number outside its type.
VALUE_RANGE = {
    "float": "float32",
    "double": "float64",
    "int": (-(2**31), 2**31 - 1),
    "int32_t": (-(2**31), 2**31 - 1),
    "int64_t": (-(2**63), 2**63 - 1),
    "uint32_t": (0, 2**32 - 1),
    "size_t": (0, 2**64 - 1),
}
# The OTHER_OPTIONS class a condition's arguments may also state.
CONDITION_VALUES = "a value of a planned condition that the dispatch does not read"
# Client options that state no condition, by what they do state.
OTHER_OPTIONS = {
    "sizes": "sizem sizen sizek",
    "problem type": (
        "function precision a_type b_type c_type d_type compute_type compute_input_typeA "
        "compute_input_typeB scale_type transA transB"
    ),
    CONDITION_VALUES: ("activation_arg1 activation_arg2 bias_stride"),
    "methodology setting: initialization, verification, iterations, timing, output": (
        "initialization verify verify_strict post_bench_verify_iters ulp uniform_check iters "
        "cold_iters adaptive adaptive_warmup_time adaptive_sample_time adaptive_measure_time "
        "adaptive_max_measure_time adaptive_min_iters adaptive_max_iters "
        "adaptive_noise_threshold adaptive_stability_threshold adaptive_stability_window "
        "adaptive_stability_interval rotating flush icache_rotate use_gpu_timer "
        "print_kernel_info output_json skip_slow_solution_ratio"
    ),
    "kernel selection: how a step picks or forces a kernel": (
        "algo_method solution_index solution_uid requested_solution api_method"
    ),
    "problem-type variant or device policy, enumerated by the coverage gate and the scorer": (
        "lde stride_e use_e aux_type gradient swizzleA swizzleB int4_encoding amaxScaleA "
        "amaxScaleB amaxD grouped_gemm use_user_args partitions split_dim part_place_a "
        "part_place_b part_place_c part_place_d splitk wgm cotenant-cus cotenant-max-occupancy "
        "sm_count_target streamk_tile_scheduling hybrid_assignment_policy "
        "uniform_summation_order HMM"
    ),
    "kernel variant of an installed library, which a zero-shot build does not write": (
        "fast_accum"
    ),
    "tooling": "device log_function_name function_filter dump_matrix help version",
}
OPERANDS = "abcd"
PLACEHOLDERS = (
    {"activation", "bias_type", "bias_source", "workspace_bytes", "alpha"}
    | {f"ld{operand}" for operand in OPERANDS}
    | {f"stride_{operand}" for operand in OPERANDS}
)
# The layout the client raises a request to (Arguments::raise_to_packed_layout), as its source
# states it; ``client_layout`` refuses a client whose rule is another.
PACKED_LAYOUT = (
    ("lda", "transA == 'N' ? M[i] : K[i]"),
    ("ldb", "transB == 'N' ? K[i] : N[i]"),
    ("ldc", "M[i]"),
    ("ldd", "M[i]"),
    ("lde", "M[i]"),
    ("stride_a", "lda[i] * (transA == 'N' ? K[i] : M[i])"),
    ("stride_b", "ldb[i] * (transB == 'N' ? N[i] : K[i])"),
    ("stride_c", "ldc[i] * N[i]"),
    ("stride_d", "ldd[i] * N[i]"),
    ("stride_e", "lde[i] * N[i]"),
)
# Every field of a request, as ``request_of`` derives it.
FIELDS = (
    ("beta", "alpha", "alpha_source", "c_equals_d", "bias", "bias_type", "bias_source")
    + ("activation", "batch", "batch_layout")
    + tuple(f"ld{operand}" for operand in OPERANDS)
    + tuple(f"stride_{operand}" for operand in OPERANDS)
    + tuple(f"scale_{operand}" for operand in OPERANDS)
    + ("workspace_bytes",)
)
# The request fields the size model reads (models.REQUEST_FIELDS).
MODEL_FIELDS = (
    ("beta", "alpha", "alpha_source", "c_equals_d")
    + tuple(f"ld{operand}" for operand in OPERANDS)
    + tuple(f"stride_{operand}" for operand in OPERANDS)
    + ("workspace_bytes",)
)
# A default the client writes as a plain decimal number, which C++ and Python read alike. It
# has no leading zero (octal in C++), suffix or exponent, and no more digits than a literal of
# 64 bits has. An integer has no sign, as it is a size.
_INTEGER = r"(?:0|[1-9]\d{0,18})"
# What a C++ int and a C++ integer literal hold. A product of int literals is defined only
# inside the first, and a plain literal is read as written only inside the second.
INT_MAX, LITERAL_MAX = 2**31 - 1, 2**63 - 1
ALPHA_DEFAULT = re.compile(rf"-?{_INTEGER}(?:\.\d{{1,30}})?")
# The default of --workspace as the client's option table writes it, a product of such
# integers, alone or as what the option takes when the client's tuning mode is off. A timing
# command clears that mode.
WORKSPACE_DEFAULT = re.compile(
    r"(?:tuningEnv && tuningMaxWorkSpace \? atoi\(tuningMaxWorkSpace\) : )?"
    rf"({_INTEGER}(?: ?\* ?{_INTEGER})*)"
)


class CatalogError(RuntimeError):
    """A source the catalog derives from is absent or does not have the expected form."""


# --- sources ---------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _text(name):
    try:
        return (PROJECT / SOURCES[name]).read_text()
    except OSError as error:
        raise CatalogError(f"{SOURCES[name]}: {error.strerror or error}") from None


_LITERAL = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)


@functools.lru_cache(maxsize=None)
def _code(name):
    """The source with comments and string literals blanked; every offset is kept."""
    return _LITERAL.sub(lambda match: re.sub(r"[^\n]", " ", match.group()), _text(name))


def _line(text, offset):
    return text.count("\n", 0, offset) + 1


def _need(found, what, name):
    if not found:
        raise CatalogError(f"{SOURCES[name]}: {what} not found")
    return found


def _closing(code, start, name, pair="{}"):
    """Offset of the bracket that closes the one at ``start``."""
    depth = 0
    for offset in range(start, len(code)):
        if code[offset] == pair[0]:
            depth += 1
        elif code[offset] == pair[1]:
            depth -= 1
            if not depth:
                return offset
    raise CatalogError(f"{SOURCES[name]}: unbalanced {pair[0]} at line {_line(code, start)}")


def sources():
    """``{name: {path, sha256}}`` of every file the catalog reads."""
    return {
        name: {"path": path, "sha256": hashlib.sha256(_text(name).encode()).hexdigest()}
        for name, path in SOURCES.items()
    }


@functools.lru_cache(maxsize=None)
def _structs():
    """``[(name, base clause, start, end)]`` of every struct of the predicate header, at any
    depth or indentation, by its matching braces."""
    code = _code("predicates")
    found = []
    for match in re.finditer(r"\bstruct\s+(\w+)\b([^;{]*)\{", code):
        end = _closing(code, match.end() - 1, "predicates")
        found.append((match.group(1), match.group(2), match.start(), end))
    return _need(found, "predicate structs", "predicates")


@functools.lru_cache(maxsize=None)
def runtime_predicates():
    """``{predicate: {line, reads}}`` of every problem predicate of the runtime, by the name it
    is serialized under, and the request properties (``ACCESSORS``) its code reads."""
    text, code, structs = _text("predicates"), _code("predicates"), _structs()
    bodies = {name: code[start:end] for name, _, start, end in structs}
    out = {}
    for match in re.finditer(r'static\s+std::string\s+Type\(\)\s*\{\s*return\s+"(\w+)"', text):
        inside = [item for item in structs if item[2] <= match.start() <= item[3]]
        if not inside:
            raise CatalogError(
                f"{SOURCES['predicates']}:{_line(text, match.start())}: a predicate type "
                "outside any struct"
            )
        _, bases, start, end = min(inside, key=lambda item: item[3] - item[2])
        inherited = [body for name, body in bodies.items() if re.search(rf"\b{name}\b", bases)]
        body = code[start:end] + "".join(inherited)
        reads = sorted(key for key, accessor in ACCESSORS.items() if re.search(accessor, body))
        out[match.group(1)] = {"line": _line(text, start), "reads": reads}
    return _need(out, "predicate types", "predicates")


def predicate_reads(prop):
    """The runtime predicates that read request property ``prop``."""
    return sorted(name for name, item in runtime_predicates().items() if prop in item["reads"])


@functools.lru_cache(maxsize=None)
def alpha_modes():
    """``{vector_mask, device_scalar_bit, request_modes, host_modes}``.

    ``request_modes`` is what a problem may request (``ScaleAlphaVec.hpp``), that is 0, each
    vector bit and the device-scalar bit. ``host_modes`` is what the hipBLASLt host sets on a
    problem (``HOST_VECTOR_MODE``).
    """
    text = _text("alpha_modes")

    def constant(name):
        found = re.search(rf"{name}\s*=\s*(0x[0-9a-fA-F]+|\d+)", text)
        return int(_need(found, name, "alpha_modes").group(1), 0)

    mask, bit = constant("ScaleAlphaVecVectorMask"), constant("ScaleAlphaVecDeviceScalarBit")
    return {
        "vector_mask": mask,
        "device_scalar_bit": bit,
        "request_modes": [0] + [1 << i for i in range(mask.bit_length()) if mask >> i & 1] + [bit],
        "host_modes": sorted({0, HOST_VECTOR_MODE, bit}),
    }


def host_facts():
    """``{vector_mode, activations}`` as ``HOST_SOURCE`` states them, for the test that pins
    ``HOST_VECTOR_MODE`` and ``HOST_ACTIVATIONS``. Not for a session that reads no existing
    logic, which is denied the file."""
    try:
        host = (PROJECT / HOST_SOURCE).read_text()
    except OSError as error:
        raise CatalogError(f"{HOST_SOURCE}: {error.strerror or error}") from None
    calls = re.findall(r"setUseScaleAlphaVec\(([^;]*)\);", host)
    modes = set()
    for call in calls:
        unknown = re.sub(
            r"prob\.deviceScalarAlpha|TensileLite::ScaleAlphaVecDeviceScalarBit|"
            r"prob\.scaleAlphaVec != nullptr|[\s?:]",
            "",
            call,
        )
        if unknown or "scaleAlphaVec != nullptr" not in call:
            raise CatalogError(f"{HOST_SOURCE}: unread alpha mode expression {call!r}")
        modes.add(1)  # a bool, so the vector is requested as mode 1
    start = host.find("getTensileActivationType(rocblaslt_epilogue")
    body = host[start : host.find("return TensileLite::ActivationType::None", start)]
    activations = {}
    for cases, activation in re.findall(
        r"((?:case ROCBLASLT_EPILOGUE_\w+:\s*)+)return TensileLite::ActivationType::(\w+);", body
    ):
        for case in re.findall(r"ROCBLASLT_EPILOGUE_(\w+)", cases):
            activations[case] = activation.lower()
    if len(modes) != 1 or not activations:
        raise CatalogError(f"{HOST_SOURCE}: the host's alpha modes or activations were not found")
    return {"vector_mode": modes.pop(), "activations": activations}


@functools.lru_cache(maxsize=None)
def stride_assertions():
    """``{kernel field: runtime predicate}`` of the stride assertions a kernel can carry."""
    for node in ast.walk(ast.parse(_text("assertions"))):
        if isinstance(node, ast.Assign) and any(
            getattr(target, "id", None) == "ASSERT_DIM_MAP_PREDICATES" for target in node.targets
        ):
            table = ast.literal_eval(node.value)
            return {key: value for key, value in table.items() if "Stride" in key}
    raise CatalogError(f"{SOURCES['assertions']}: ASSERT_DIM_MAP_PREDICATES not found")


def _literal(raw):
    """A default as the client writes it (a number, a bool or a string); None if an expression."""
    raw = raw.strip()
    if raw in ("true", "false"):
        return raw == "true"
    if re.fullmatch(r'"[^"]*"', raw):
        return raw[1:-1]
    for kind in (lambda text: int(text, 0), float):
        try:
            return kind(raw)
        except ValueError:
            pass
    return None


@functools.lru_cache(maxsize=None)
def bench_options():
    """``{option: {line, flag, list, type, short, default, written, help}}`` of every entry of
    every option group of the benchmark client.

    ``flag`` says it takes no value, and ``list`` that it holds every value it is given.
    ``type`` is the C++ type of its value, if it has one, and ``short`` its one-letter
    spelling, if any. ``default`` is its literal default, if any, and ``written`` the text of
    its default in the source with whitespace collapsed. Both are None unless the option is
    declared once and states one default. The table and its rows are read-only."""
    text, code = _text("bench"), _code("bench")
    out, repeated = {}, set()
    for group in re.finditer(r"\badd_options\s*\(\s*\)", code):
        position, first = group.end(), True
        while True:
            position += len(code[position:]) - len(code[position:].lstrip())
            if code[position : position + 1] != "(":
                if first:  # a group written another way, so what it declares is not read
                    where = f"{SOURCES['bench']}:{_line(text, group.start())}"
                    raise CatalogError(f"{where}: an option group without a readable option")
                break
            first = False
            end = _closing(code, position, "bench", "()")
            entry, bare = text[position : end + 1], code[position : end + 1]
            name = re.match(r'\(\s*"([\w-]+)(?:,(\w))?"\s*[,)]', entry)
            if not name:
                raise CatalogError(
                    f"{SOURCES['bench']}:{_line(text, position)}: an option without a name"
                )
            stated = list(re.finditer(r"\bdefault_value\s*\(", bare))
            default, written = (stated[0] if stated else None), None
            if default:
                close = _closing(bare, default.end() - 1, "bench", "()")
                raw = entry[default.end() : close]
                default, written = _literal(raw), " ".join(raw.split())
                # Stated again, or under an actual_value, another value is the client's, and the
                # first default_value is then no default to read.
                if len(stated) > 1 or re.search(r"\bactual_value\s*\(", bare):
                    default = written = None
            repeated.update({name.group(1)} & out.keys())
            out[name.group(1)] = {
                "line": _line(text, position),
                # The client's parser sets a value<bool> without reading a word, and
                # bool_switch is that type (client_parser).
                "flag": bool(re.search(r"\bbool_switch\b|\bvalue\s*<\s*bool\s*>", bare))
                or not re.search(r"\bvalue(Vec)?\s*<", bare),
                "list": bool(re.search(r"\bvalueVec\s*<", bare)),
                "type": (re.search(r"\bvalue(?:Vec)?\s*<\s*([\w:]+)\s*>", bare) or [None, None])[1],
                "short": name.group(2),
                "default": default,
                "written": written,
                "help": "".join(re.findall(r'"((?:\\.|[^"\\])*)"', entry)[1:]),
            }
            position = end + 1
    for name in repeated:  # declared twice, so which default the client takes is not read here
        out[name]["default"] = out[name]["written"] = None
    # Cached and shared. Read-only, so a caller cannot change what the next one reads.
    return MappingProxyType(
        {name: MappingProxyType(row) for name, row in _need(out, "options", "bench").items()}
    )


def _codes(option):
    """``{code: word}`` of an option whose help reads ``0 = None, 1 = scalar, ...``."""
    found = re.findall(r"(\d+)\s*=\s*([A-Za-z]+)", bench_options()[option]["help"])
    return {int(code): word.lower() for code, word in found}


def _listed(option):
    """The values an option's help lists after its last colon."""
    listed = bench_options()[option]["help"].split(":")[-1].split("(")[0]
    return re.findall(r"[A-Za-z0-9_]+", listed)


def client_defaults():
    """The value of each parameter in the client's default request, as a new object.

    The alpha is the default of ``--alpha`` and the workspace the default of ``--workspace``
    with the tuning mode off, both read from the client's option table. The padding is 0 by
    the layout the client raises a request to (``client_layout``), and no option gives it.
    Raises CatalogError if the table gives one of the two options another type, or writes its
    default in a way whose C++ value is not plainly the number read here.
    """
    options = bench_options()
    alpha, workspace = options.get("alpha", {}), options.get("workspace", {})
    written = alpha.get("written") or ""
    plain = alpha.get("type") == "double" and ALPHA_DEFAULT.fullmatch(written)
    # An integer literal is one C++ reads as written only inside LITERAL_MAX.
    if not plain or ("." not in written and abs(int(written)) > LITERAL_MAX):
        raise CatalogError(f"{SOURCES['bench']}: --alpha has no plain numeric default")
    size = WORKSPACE_DEFAULT.fullmatch(workspace.get("written") or "")
    total = _product([int(factor) for factor in size[1].split("*")]) if size else None
    if workspace.get("type") != "size_t" or total is None:
        raise CatalogError(f"{SOURCES['bench']}: the default of --workspace changed")
    client_layout()  # CatalogError unless the client raises a request to the packed layout
    value = float(written)  # as the client holds it, a double
    return {
        "padding": 0,
        "alpha": int(value) if value.is_integer() else value,
        "workspace_bytes": total,
    }


def _product(factors):
    """The product of integer literals as C++ evaluates it, left to right, or None where
    that is not plainly the number. That is one literal past ``LITERAL_MAX``, or a factor or
    a product so far past ``INT_MAX`` (int arithmetic, whatever follows)."""
    limit = LITERAL_MAX if len(factors) == 1 else INT_MAX
    total = 1
    for factor in factors:
        total *= factor
        if factor > limit or total > limit:
            return None
    return total


def __getattr__(name):
    # BASE is the value the shipped default methodology gives each parameter, by name, read
    # from that document on use. No source is needed for it, and no constant states it.
    if name == "BASE":
        from . import methodology

        found = {}
        for entry in methodology.default()["conditions"].values():
            found.update(entry.get("parameters", {}))
        return found
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@functools.lru_cache(maxsize=None)
def bench_activations():
    """``{client name: {activation, forwarded}}`` of every ``--activation_type`` value but none.

    ``forwarded`` is the line of the client's epilogue switch that sets an epilogue for the
    name, or None when the client accepts the name and then requests no activation.
    ``activation`` is the runtime activation the host requests for that epilogue
    (``HOST_ACTIVATIONS``).
    """
    names = _text("bench_names")
    start = names.find("string_to_hipblaslt_activation_type")
    accepted = re.findall(r'value == "(\w+)"', names[start : names.find("}", start)])
    _need(accepted, "activation names", "bench_names")
    cases, forwarded = _text("bench_cases"), {}
    for match in re.finditer(
        r"case hipblaslt_activation_type::(\w+):\s*epilogue\[i\]\s*=\s*HIPBLASLT_EPILOGUE_(\w+);",
        cases,
    ):
        if "BIAS" not in match.group(2):  # the bias switch repeats the same names
            forwarded.setdefault(match.group(1), (match.group(2), _line(cases, match.start())))
    _need(forwarded, "the epilogue switch on arg.activation_type", "bench_cases")
    out = {}
    for name in accepted:
        if name != "none":
            epilogue, line = forwarded.get(name, (None, None))
            if epilogue is not None and epilogue not in HOST_ACTIVATIONS:
                raise CatalogError(
                    f"{SOURCES['bench_cases']}:{line}: the client sets epilogue {epilogue}, "
                    "whose host activation is not recorded (HOST_ACTIVATIONS)"
                )
            out[name] = {"activation": HOST_ACTIVATIONS.get(epilogue), "forwarded": line}
    return out


@functools.lru_cache(maxsize=None)
def client_layout():
    """The client's layout rule, checked against ``PACKED_LAYOUT``. Leading dimensions are
    raised to the stored row count, strides to the matrix size unless ``--any_stride``."""
    text = _text("bench_layout")
    start = text.find("void Arguments::raise_to_packed_layout(bool strides)")
    body = text[start : text.find("\n}", start)] if start >= 0 else ""
    found = tuple(re.findall(r"raise\((\w+)\[i\],\s*(.+?)\);", body))
    guard = body.find("if(!strides)")
    if (
        found != PACKED_LAYOUT
        or not 0 < body.find("raise(lde[i]") < guard < body.find("raise(stride_a[i]")
        or "raise_to_packed_layout(!any_stride)" not in _text("bench")
    ):
        raise CatalogError(f"{SOURCES['bench_layout']}: the client's layout rule changed")
    return {"strides_kept_with": "any_stride", "rule": [list(item) for item in found]}


# The functions of the client's parser the request derivation follows, as their source reads
# with comments and strings blanked and blanks joined. ``client_parser`` compares them whole,
# because an edit to any of them is a reason to read the parser again.
PARSER = {
    # a scalar option, where every statement assigns, so the later value counts
    "value::actual_value": (
        r"\bclass value\s*:\s*public value_base\b.*?\bvalue& actual_value\(T val\)\s*",
        "{ if(m_var_ptr) *m_var_ptr = std::move(val); else m_var = std::move(val); "
        "m_has_actual = true; return *this; }",
    ),
    # a list option, where every statement appends
    "valueVec::actual_value": (
        r"\bclass valueVec\s*:\s*public value_base\b.*?\bvalueVec& actual_value\(T val\)\s*",
        "{ if(m_var_ptr) { if(!m_has_actual && m_has_default) (*m_var_ptr).clear(); "
        "(*m_var_ptr).push_back(val); } else { if(!m_has_actual && m_has_default) "
        "m_var.clear(); m_var.push_back(val); } m_has_actual = true; return *this; }",
    ),
    # a value<bool> is set without reading a word
    "the value<bool> branch of set_val": (
        r"else if\(auto\* ptr = dynamic_cast<value<bool>\*>\(m_val\.get\(\)\)\)\s*",
        "{ ptr->actual_value(true); return; }",
    ),
    # an option is an exact name, and its value is read from the next word
    "the match in parse_option": (
        r"if\(\*argv == prefix \+ tok->str\(\)\)\s*",
        "{ ++argv; --argc; if(opt.get_val().get()) opt.set_val(argc, argv, prefix + tok->str()); "
        "vm[canonical_name] = variable_value(opt.get_val()); return; }",
    ),
}
# What else the parser must hold. bool_switch is value<bool>, a value that was read is
# consumed, and every word is read in order.
PARSER_LINES = (
    "using bool_switch = value<bool>;",
    "if(!match) throw std::invalid_argument(argc ? + inopt : + inopt); ++argv; --argc; } };",
    "while(argc) parse_option(argc, argv, vm, ignoreUnknown);",
)


@functools.lru_cache(maxsize=None)
def client_parser():
    """How the client reads its arguments, checked against its parser's source.

    An argument is an option only by its exact name. A ``value<bool>`` option (``bool_switch``
    is that type) is set without reading a word; any other option with a value reads the next
    word. An option stated again takes the later value, unless it holds a list
    (``valueVec``), which then holds both. Raises CatalogError if a function of ``PARSER`` or
    a line of ``PARSER_LINES`` does not read as recorded here.
    """
    code = _code("bench_parser")
    joined = " ".join(code.split())
    for what, (signature, wanted) in PARSER.items():
        found = re.search(signature + r"\{", code, re.S)
        body = ""
        if found:
            end = _closing(code, found.end() - 1, "bench_parser")
            body = " ".join(code[found.end() - 1 : end + 1].split())
        if body != wanted:
            raise CatalogError(
                f"{SOURCES['bench_parser']}: the client's argument parser changed ({what})"
            )
    for line in PARSER_LINES:
        if line not in joined:
            raise CatalogError(
                f"{SOURCES['bench_parser']}: the client's argument parser changed ({line})"
            )
    return {
        "option": "an exact name; a value is the next word",
        "switch": "value<bool> (bool_switch): set without reading a word",
        "stated_again": {"value": "the later value counts", "valueVec": "both values are held"},
    }


def _type_names():
    """``({type char: client name}, code -> char)``, the launcher's table and the generator's."""
    try:
        from tensilelite.Common.DataType import DataType

        from ...launch import type_names
    except Exception as error:  # noqa: BLE001 - no generator: the types are unknown
        raise CatalogError(f"the generator's data types: {error}") from None
    return type_names("storage"), lambda code: DataType(code).toChar()


def library_activations(header):
    """The activations the library's whitelist predicate admits (the generator's own table)."""
    if not header.get("Activation"):
        return []
    kind = str(header.get("ActivationType", "none")).lower()
    if kind not in ("all", "hipblaslt_all"):
        return [] if kind == "none" else [kind]
    try:
        from tensilelite.Activation import ActivationType
        from tensilelite.Common.DataType import DataType

        support = ActivationType.SupportedBy
        names = ActivationType.getEnumStrList(
            DataType(header.get("ActivationComputeDataType", 0)),
            support.ALL if kind == "all" else support.HIPBLASLT,
            includeNone=False,
            exportType=(
                ActivationType.Export.GRADONLY
                if header.get("UseGradient")
                else ActivationType.Export.NORMAL
            ),
        )
    except Exception as error:  # noqa: BLE001 - no generator: the whitelist is unknown
        raise CatalogError(f"the generator's activation table: {error}") from None
    return [str(name).lower() for name in names]


def library_bias_types(header):
    """``[(type, argument)]`` of the bias data types the header enables.

    ``type`` is the client's name of the data type (its type char if the client has none);
    ``argument`` is the ``--bias_type`` value that requests it, which is that name if the
    client lists it, ``default`` if it is the library's D type, else None.
    """
    if not header.get("UseBias"):
        return []
    names, char = _type_names()
    accepted = _listed("bias_type")
    d_type = char(header["DestDataType"]) if "DestDataType" in header else None
    out = []
    for code in header.get("BiasDataTypeList") or []:
        kind = char(code)
        name = names.get(kind, kind)
        argument = name if name in accepted else None
        if argument is None and kind == d_type and "default" in accepted:
            argument = "default"
        out.append((name, argument))
    return out


# --- the request a command makes the client issue --------------------------------------------


def request_options():
    """The client options ``request_of`` reads, those of a condition and the qualifiers."""
    return {name for condition in conditions() for name in condition.options} | set(QUALIFIERS)


def _held(kind, word):
    """Whether the client's value type ``kind`` holds the number ``word``. That is an integer
    inside its range, or a real number that stays finite and, unless it is zero, stays nonzero."""
    import numpy

    held = VALUE_RANGE[kind]
    if type(held) is tuple:
        return held[0] <= int(word) <= held[1]
    with numpy.errstate(over="ignore", under="ignore"):
        read = float(getattr(numpy, held)(float(word)))
    # Zero is judged by its digits, because float() itself reads 1e-400 as zero.
    written = re.search(r"[1-9]", re.split(r"[eE]", word)[0]) is not None
    return math.isfinite(read) and bool(read) == written


def _occurrences(command, arguments=None):
    """``({option: [(in the condition's arguments, value)]}, problems)`` of every statement of
    a client option in a rendered command, in the order the client reads them.

    ``arguments`` are the rendered arguments of a condition; ``command`` then holds the word
    ``PLACE`` once, where they go. After the executable ``RUNNER`` every word is read as the
    client's parser reads it, that is an option by its exact name or its one-letter spelling, the
    value of an option as the next word, and nothing else. The words of another executable
    are read for the client options among them (``--name value`` or ``--name=value``).
    """
    options, reading = bench_options(), request_options()
    client_parser()
    short = {option["short"]: name for name, option in options.items() if option["short"]}
    problems = []
    try:
        words = [(word, False) for word in shlex.split(command)]
        if arguments is not None:
            placed = [(word, True) for word in shlex.split(arguments)]
            at = [index for index, (word, _) in enumerate(words) if word == PLACE]
            if len(at) == 1:
                words[at[0] : at[0] + 1] = placed
            else:
                problems.append(f"the command places a condition's arguments {len(at)} times")
                words = [found for found in words if found[0] != PLACE] + placed
    except ValueError as error:
        return {}, [f"the command does not parse: {error}"]
    runner = next(
        (
            index
            for index, (word, inside) in enumerate(words)
            if not inside and os.path.basename(word) == RUNNER
        ),
        None,
    )
    strict = runner is not None
    found, index = {}, runner + 1 if strict else 0
    while index < len(words):
        token, inside = words[index]
        token = LEGACY.get(token, token) if strict else token
        index += 1
        name, joined, attached = token[2:].partition("=") if token.startswith("--") else ("",) * 3
        if strict and re.fullmatch(r"-[A-Za-z]", token):
            name = short.get(token[1:], "")
        elif not strict and inside and re.fullmatch(r"-[A-Za-z]", token):
            # The one-letter options are sizes, iterations and the like.
            problems.append(f"{token}: a condition states an option by its full name")
            continue
        option = options.get(name)
        if option is None:
            abbreviated = sorted(full for full in reading if name and full.startswith(name))
            if abbreviated and not joined:
                problems.append(
                    f"--{name} abbreviates --{abbreviated[0]}: state the option in full"
                )
            elif strict:
                # A replacement runner has options of its own, and only the client's are read.
                problems.append(f"{token} is not an option of the client")
            continue
        if joined and strict:
            problems.append(f"{token}: the client reads the value of an option as the next word")
            continue
        if option["flag"]:
            value = True if not joined else attached
        elif joined:
            value = attached
        elif index < len(words) and (strict or not words[index][0].startswith("--")):
            value = words[index][0]
            index += 1
        else:
            problems.append(f"--{name} has no value")
            continue
        syntax = VALUE_SYNTAX.get(option["type"])
        if syntax and not (syntax.fullmatch(str(value)) and _held(option["type"], str(value))):
            # The client refuses the word, reads a leading part of it, or reads a number its
            # type does not hold, so it is not a statement.
            problems.append(f"--{name} {value} is not a value of the option")
            continue
        found.setdefault(name, []).append((inside, value))
    return found, problems


def _restated(found, replaceable):
    """Why the statements of ``_occurrences`` are not one request (empty if they are).

    An option is stated once. The one exception is the replacement the client's parser makes
    of a scalar option, where the timing command states it and the arguments of a condition,
    placed after that, state it again. Only an option of that condition (``replaceable``)
    may be replaced, and a condition states nothing but the options of run-time conditions.
    An iteration count, an initialization or a transpose is the timing command's to state.
    """
    options = bench_options()
    values = set(OTHER_OPTIONS[CONDITION_VALUES].split())
    allowed = request_options() | values
    problems = []
    for name, items in found.items():
        origins = [inside for inside, _ in items]
        if any(origins) and name not in allowed:
            problems.append(
                f"--{name} is not an option of a run-time condition: the timing command and "
                "its settings state it"
            )
        if len(items) == 1:
            continue
        if options[name]["list"]:
            problems.append(f"--{name} is stated twice: the client would hold both values")
        elif origins == [False, True] and name in replaceable:
            continue
        elif origins == [False, True]:
            problems.append(
                f"--{name} is stated by the timing command: the arguments of this condition "
                f"may restate only {', '.join('--' + n for n in sorted(replaceable)) or 'nothing'}"
            )
        elif origins == [True, False]:
            problems.append(
                f"--{name} is stated again after the condition's arguments: the client reads "
                "the later value"
            )
        else:
            times = "twice" if len(items) == 2 else f"{len(items)} times"
            problems.append(f"--{name} is stated {times}")
    return problems


def stated(command, arguments=None, replaceable=()):
    """``({option: value}, problems)`` of the client options a rendered command states, read as
    the client's parser reads them (``client_parser``), each with its last value.

    ``arguments`` are the rendered arguments of a condition, placed at the word ``PLACE`` of
    ``command``. Stating an option twice is a problem (``_restated`` has the one exception);
    so is an option without its value, joined to it by ``=`` or abbreviated.
    """
    found, problems = _occurrences(command, arguments)
    problems += _restated(found, frozenset(replaceable))
    return {name: items[-1][1] for name, items in found.items()}, problems


# How the client converts alpha and beta, by the compute type of the problem
# (set_alpha_type and convert_alpha_beta of clients/common/include/hipblaslt_arguments.hpp):
# TensileLite's type character -> the conversion. A complex A input keeps both parts.
SCALARS = {"S": "float32", "C": "float32", "D": "float64", "Z": "float64", "H": "float16"}
INTEGER_SCALARS = {"I": 2**31}  # int32_t, so the fraction is dropped
# The options that hold the parts of alpha and beta, with the client's defaults.
SCALAR_PARTS = {"alpha": 1.0, "alphai": 0.0, "beta": 0.0, "betai": 0.0}


def _complex(header):
    """Whether the client hands the library complex scalars. It does for a complex A input
    (``Talpha`` of clients/common/include/testing_matmul.hpp), in complex fp32 for a complex
    fp16 or bf16 input, and the imaginary part of alpha and beta is read for those alone.
    The A input is the header's storage type of A, or its data type. A header that names
    neither is read by its compute type."""
    _type_names()  # CatalogError without the generator's data types
    from tensilelite.Common.DataType import DataType

    for key in ("DataTypeA", "DataType", "ComputeDataType"):
        try:
            return DataType(header[key]).isComplex()
        except Exception:  # noqa: BLE001 - no such type in the header
            continue
    return False


def client_scalar(value, header):
    """``(value as the client hands it to the library, problem or None)`` of a stated alpha or
    beta part, converted to the scalar type of the library's compute type. Without a header
    the value is kept; with one whose compute type the client has no scalar type for, the
    value is kept and the problem says so."""
    import numpy

    if header is None:
        return value, None
    if not math.isfinite(value):
        return 0.0, f"{value} is not a finite scalar"
    try:
        char = _type_names()[1](header["ComputeDataType"])
    except Exception:  # noqa: BLE001 - no compute type, or one the generator does not know
        char = None
    if char in INTEGER_SCALARS:
        if not abs(value) < INTEGER_SCALARS[char]:
            return value, f"{value} does not fit the client's integer scalar"
        return float(int(value)), None
    if char in SCALARS:
        with numpy.errstate(over="ignore"):
            converted = float(getattr(numpy, SCALARS[char])(value))
        if not math.isfinite(converted):
            return value, f"{value} is not finite in the client's {SCALARS[char]} scalar"
        return converted, None
    with numpy.errstate(over="ignore"):
        kept = {float(getattr(numpy, kind)(value)) for kind in set(SCALARS.values())}
    if kept == {value} and value == int(value) and abs(value) < min(INTEGER_SCALARS.values()):
        return value, None  # every scalar type of the client holds it as it is
    return value, (
        "the library header names no compute type the client has a scalar type for: what "
        "it makes of alpha and beta is unknown"
    )


def stored(size, layout):
    """``{operand: (rows, columns)}`` as stored column-major; N keeps an operand as it is."""
    from ..models import stored_shape

    return stored_shape(size["m"], size["n"], size["k"], layout[:1] != "N", layout[1:2] != "N")


def request_of(command, size, layout, header=None, arguments=None, replaceable=()):
    """The request the client issues for a rendered command, as ``(request, problems)``.

    The request holds every field of ``FIELDS``, from the options the command states and the
    client's defaults for the rest, in the layout the client raises it to (``client_layout``).
    ``header`` resolves the default bias type to the library's D type and converts alpha and
    beta as the client does (``client_scalar``). ``arguments`` and ``replaceable`` are as for
    ``stated``. Every statement of an option must be a value of it, not only the one that
    counts.
    """
    stated_, problems = _occurrences(command, arguments)
    problems += _restated(stated_, frozenset(replaceable))
    found = {name: items[-1][1] for name, items in stated_.items()}
    options = bench_options()
    client_layout()
    truth = {"true": True, "false": False, "1": True, "0": False}

    def convert(name, kind, raw):
        try:
            if kind is bool:
                return raw if type(raw) is bool else truth[str(raw).lower()]
            if kind in NUMBERS and not NUMBERS[kind].fullmatch(str(raw)):
                raise ValueError(raw)
            return kind(raw)
        except (KeyError, ValueError):
            problems.append(f"--{name} {raw} is not a value of the option")
            return None

    def value(name, kind, default=None):
        for _, earlier in stated_.get(name, [])[:-1]:
            convert(name, kind, earlier)  # the client reads it too, and refuses a bad one
        raw = found.get(name, options.get(name, {}).get("default"))
        if raw is None:
            return default
        converted = convert(name, kind, raw)
        return default if converted is None else converted

    def scalar(name, default):
        converted, problem = client_scalar(value(name, float, default), header)
        if problem and name in found and problem not in problems:
            problems.append(problem)
        return converted

    # Every part is read, whether or not it counts.
    parts = {name: scalar(name, default) for name, default in SCALAR_PARTS.items()}
    if header is not None and not _complex(header):
        # convert_alpha_beta of the client keeps the real part alone for a real scalar type
        for name in ("alphai", "betai"):
            if parts[name]:
                problems.append(
                    f"--{name} {found[name]}: the client drops the imaginary part of a real "
                    "scalar"
                )
            parts[name] = 0.0

    def both(name):
        real, imaginary = parts[name], parts[name + "i"]
        return f"{real}+{imaginary}i" if imaginary else real

    request = {
        "beta": both("beta"),
        "alpha": both("alpha"),
        "c_equals_d": value("c_equal_d", bool, False),
        "bias": value("bias_vector", bool, False),
        "bias_source": value("bias_source", str, "d").lower(),
        "batch": value("batch_count", int, 1),
        "workspace_bytes": value("workspace", int) if "workspace" in found else None,
    }
    device = value("device_scalar_alpha", bool, False)
    vector = value("scaleAlpha_vector", bool, False)
    if device and vector:
        problems.append("--device_scalar_alpha and --scaleAlpha_vector are both stated")
    request["alpha_source"] = "device" if device else "vector" if vector else "host"
    kind = value("bias_type", str, "default")
    if kind == "default" and header is not None and "DestDataType" in header:
        names, char = _type_names()
        d_type = char(header["DestDataType"])
        kind = names.get(d_type, d_type)
    request["bias_type"] = kind
    if request["bias"] and request["bias_source"] in ("a", "b"):
        # clients/bench/src/client.cpp refuses such a bias without a bias stride, and
        # testing_matmul.hpp requests the A or B source only in gradient mode.
        problems.append(
            f"a bias from source {request['bias_source']} needs the client's gradient mode "
            f"and a bias stride of at least {'M' if request['bias_source'] == 'a' else 'N'}: "
            "no document states that recipe, and this check does not read it"
        )
    name, known = value("activation_type", str, "none"), bench_activations()
    request["activation"] = (known.get(name) or {}).get("activation") or "none"
    if name != "none" and name not in known:
        problems.append(f"--activation_type {name} is not a value of the client")
    elif name != "none" and request["activation"] == "none":
        # the client accepts the name and then requests no activation
        problems.append(f"the client does not forward --activation_type {name} to the epilogue")
    mode = value("batch_mode", int, 0)
    request["batch_layout"] = _codes("batch_mode").get(mode, f"mode {mode}")
    stride = value("bias_stride", int, 0)
    if request["bias_source"] == "d" and mode == 0 and stride > size["m"]:
        # clients/bench/src/client.cpp refuses it, with or without a bias vector
        problems.append(
            f"--bias_stride {stride} is above M ({size['m']}): the client refuses it for a "
            "bias that follows D"
        )
    keep = value("any_stride", bool, False)
    for operand, (rows, columns) in stored(size, layout).items():
        lead = max(value(f"ld{operand}", int, 0), rows)
        stride = value(f"stride_{operand}", int)
        if keep and stride is None:
            problems.append(f"--any_stride is stated without --stride_{operand}")
        request[f"ld{operand}"] = lead
        request[f"stride_{operand}"] = (
            stride if keep and stride is not None else max(stride or 0, lead * columns)
        )
    for side in "ABCD":
        code = value(f"scale{side}", int, 0)
        request[f"scale_{side.lower()}"] = _codes(f"scale{side}").get(code)
        if request[f"scale_{side.lower()}"] not in ("none", "scalar", "vector"):
            problems.append(f"--scale{side} {code} is not scalar or vector scaling")
    return {field: request[field] for field in FIELDS}, problems


def replay_fields(request):
    """The part of a request the dispatch replay reads, the size model's request fields."""
    return {field: request[field] for field in MODEL_FIELDS if request.get(field) is not None}


def header_refuses(request, header):
    """``(reason, evidence)`` if a predicate of the library header refuses the request."""
    modes = alpha_modes()

    def says(key, default=None):
        return {key: header.get(key, default)}

    if request["beta"] and header.get("UseBeta", True) is False:
        return "the header has UseBeta false: BetaZero refuses a nonzero beta", says("UseBeta")
    if request["bias"]:
        if not header.get("UseBias"):
            return "the header has UseBias 0: UseBias refuses a request with a bias", says(
                "UseBias", 0
            )
        enabled = [name for name, _ in library_bias_types(header)]
        if request["bias_type"] not in enabled:
            return (
                f"BiasDataTypeWhiteList refuses a {request['bias_type']} bias: the header "
                f"enables {', '.join(enabled) or 'none'}",
                says("BiasDataTypeList"),
            )
        source = str(header.get("BiasSrc", "D")).lower()
        if request["bias_source"] != source:
            return (
                f"BiasSrcWhiteList refuses bias source {request['bias_source']}: the header "
                f"has {source}",
                says("BiasSrc", "D"),
            )
    if request["activation"] != "none":
        admitted = library_activations(header)
        evidence = {key: header.get(key) for key in ("Activation", "ActivationType")}
        if not admitted:
            return "the header enables no activation", evidence
        if request["activation"] not in admitted:
            return (
                f"{request['activation']} is not in the library's ActivationEnumWhiteList "
                f"({', '.join(admitted)})",
                evidence,
            )
    mode = header.get("UseScaleAlphaVec", 0)
    mode = int(mode) if type(mode) in (int, bool) else 0
    if request["alpha_source"] == "device" and not mode & modes["device_scalar_bit"]:
        return (
            f"the header has UseScaleAlphaVec {mode}: a device-scalar alpha needs the scalar "
            f"bit {modes['device_scalar_bit']:#x}",
            says("UseScaleAlphaVec", 0),
        )
    if request["alpha_source"] == "vector" and not mode & 1:
        return (
            f"the header has UseScaleAlphaVec {mode}: UseScaleAlphaVec refuses request mode 1",
            says("UseScaleAlphaVec", 0),
        )
    if request["batch"] > 1 and not header.get("Batched", True):
        return "the header has Batched false", says("Batched")
    strided = bool(header.get("StridedBatched", True))
    if (request["batch_layout"] == "strided") != strided:
        return (
            f"the header has StridedBatched {str(strided).lower()}: StridedBatched refuses a "
            f"{request['batch_layout']} batch",
            says("StridedBatched", True),
        )
    wanted = str(header.get("UseScaleAB") or "").lower()
    # None is a code that is no scaling format, which request_of has named
    for kind in sorted({request["scale_a"], request["scale_b"]} - {"none", wanted, None}):
        return (
            f"the header has UseScaleAB {header.get('UseScaleAB') or ''!r}: UseScaleAB refuses "
            f"{kind} scaling",
            says("UseScaleAB", ""),
        )
    if {request["scale_c"], request["scale_d"]} - {"none", None} and not header.get("UseScaleCD"):
        return "the header has UseScaleCD false: UseScaleCD refuses C/D scaling", says(
            "UseScaleCD", False
        )
    return None


def mandatory(header):
    """The request settings a library's header makes mandatory for every case."""
    return {} if header.get("StridedBatched", True) else {"batch_layout": "general"}


def library_base(header, size, layout):
    """The request every case of a library starts from, the client's default request at the
    case's batch, with the settings the header makes mandatory."""
    request, _ = request_of("", size, layout, header)
    return dict(request, batch=size.get("batch", 1), **mandatory(header))


# --- the conditions --------------------------------------------------------------------------

_WANTED = {
    "nonzero": (lambda got: bool(got), 1.0),
    "not 1": (lambda got: got != 1, 2.0),
    "above 1": (lambda got: got >= 2, 2),
    "below the cap": (lambda got: got is not None and got < _cap(), 0),
}


def _cap():
    from ..models import MAX_GSU_WORKSPACE

    return MAX_GSU_WORKSPACE


@dataclass(frozen=True)
class Condition:
    """One condition, with the request fields it changes and what stating it needs."""

    name: str
    reads: str  # the request property (ACCESSORS, or workspace) it varies
    changes: tuple = ()  # (field, value or key of _WANTED) pairs, the condition on the base request
    options: tuple = ()  # client options that state it; all must exist
    parameters: tuple = ()  # values the methodology must give
    optional: tuple = ()  # values it gives when the arguments hold the placeholder of the name
    setting: str = ""  # the methodology entry, if not the name
    predicates: tuple = ()  # runtime predicates beyond those that read the property
    client: tuple = ()  # (placeholder, value) pairs the catalog itself supplies
    padded: str = ""  # "ld" or "stride", the layout fields that must exceed the base's
    meaning: str = ""

    def varies(self):
        """The request fields a case of this condition may differ from the base in."""
        fields = {field for field, _ in self.changes}
        if self.padded:
            fields |= {f"stride_{operand}" for operand in OPERANDS}
        if self.padded == "ld":  # the client raises a stride with its leading dimension
            fields |= {f"ld{operand}" for operand in OPERANDS}
        return fields

    def batched(self):
        """Whether a case of this condition needs a size whose batch is above 1."""
        return dict(self.changes).get("batch") == "above 1"

    def holds(self, request, base):
        """Why ``request`` is not this condition (empty if it is)."""
        why = []
        for field, wanted in self.changes:
            got = request[field]
            if wanted in _WANTED:
                if not _WANTED[wanted][0](got):
                    why.append(f"{field} is {got}: it must be {wanted}")
            elif got != wanted:
                why.append(f"{field} is {got}: it must be {wanted}")
        if self.padded:
            prefix = "ld" if self.padded == "ld" else "stride_"
            why += [
                f"{prefix}{o} is {request[prefix + o]}: it must exceed the packed "
                f"{base[prefix + o]}"
                for o in OPERANDS
                if request[prefix + o] <= base[prefix + o]
            ]
        return why

    def example(self, base):
        """A request that is this condition on ``base``, for the header's verdict."""
        changed = {field: _WANTED.get(value, (None, value))[1] for field, value in self.changes}
        return dict(base, **changed)


def _fixed():
    modes = alpha_modes()
    strided = (("batch", "above 1"), ("batch_layout", "strided"))
    out = [
        Condition(
            "beta",
            "beta",
            (("beta", "nonzero"), ("c_equals_d", True)),
            ("beta", "c_equal_d"),
            meaning="a nonzero beta, the result overwriting C",
        ),
        Condition(
            "c_differs_from_d",
            "c_equals_d",
            (("beta", "nonzero"), ("c_equals_d", False)),
            ("beta",),
            meaning="a nonzero beta with C and D in separate memory",
        ),
        Condition(
            "c_equals_d",
            "c_equals_d",
            (("c_equals_d", True),),
            ("c_equal_d",),
            meaning="C and D in the same memory with beta zero",
        ),
        Condition(
            "padded_leading_dimensions",
            "storage",
            options=("lda", "ldb", "ldc", "ldd"),
            parameters=("padding",),
            padded="ld",
            meaning="every leading dimension above the stored row count",
        ),
        Condition(
            "padded_batch_strides",
            "storage",
            strided,
            ("stride_a", "stride_b", "stride_c", "stride_d", "batch_count"),
            parameters=("padding",),
            padded="stride",
            meaning="a strided batch whose strides exceed the matrix size",
        ),
        Condition(
            "general_batched",
            "batch_layout",
            (("batch", "above 1"), ("batch_layout", "general")),
            ("batch_mode", "batch_count"),
            meaning="a general (pointer-array) batch of more than one matrix",
        ),
        Condition(
            "alpha_host_scalar",
            "alpha",
            (("alpha", "not 1"),),
            ("alpha",),
            optional=("alpha",),
            meaning="a host alpha other than 1",
        ),
        Condition(
            "alpha_device_scalar",
            "alpha",
            (("alpha_source", "device"),),
            ("device_scalar_alpha",),
            meaning="alpha read as one scalar from device memory",
        ),
    ]
    for mode in modes["request_modes"]:
        if mode not in (0, modes["device_scalar_bit"]):
            out.append(
                Condition(
                    "alpha_vector" if mode == 1 else f"alpha_vector_mode_{mode}",
                    "alpha",
                    (("alpha_source", "vector"),),
                    ("scaleAlpha_vector",),
                    client=(("alpha_mode", mode),),
                    meaning=f"an alpha vector (request mode {mode})",
                )
            )
    out += [
        Condition(
            f"scale_ab_{kind}",
            "scaling",
            (("scale_a", kind), ("scale_b", kind)),
            ("scaleA", "scaleB"),
            meaning=f"{kind} scaling of A and B",
        )
        for kind in ("scalar", "vector")
    ]
    out += [
        Condition(
            "scale_cd",
            "scaling",
            (("scale_c", "scalar"), ("scale_d", "scalar")),
            ("scaleC", "scaleD"),
            meaning="scalar scaling of C and D",
        ),
        Condition(
            "workspace",
            "workspace",
            (("workspace_bytes", "below the cap"),),
            ("workspace",),
            parameters=("workspace_bytes",),
            predicates=("WorkspaceCheck",),
            meaning="a caller workspace below the runtime's split-workspace cap",
        ),
    ]
    return out


def _activation(value, client):
    return Condition(
        f"activation_{value}",
        "activation",
        (("activation", value),),
        ("activation_type",),
        setting="activation",
        client=(("activation", client),),
        meaning=f"the {value} activation",
    )


def _bias(name, argument, source="d"):
    return Condition(
        "bias" if name == "default" else f"bias_{name.lower()}",
        "bias",
        (("bias", True), ("bias_type", name), ("bias_source", source)),
        ("bias_vector", "bias_type"),
        setting="bias",
        client=(("bias_type", argument), ("bias_source", source)),
        meaning=f"a bias vector of the {name} type",
    )


def conditions(header=None):
    """Every condition, in a fixed order.

    Without a header these are the fixed conditions, an activation per value the client can
    name and a bias of the client's default type. With one, what the library enables is
    enumerated first, that is an activation for every value of its whitelist and a bias for
    every data type it lists, whether or not the client can request it.
    """
    fixed, known = _fixed(), bench_activations()
    # the client name that requests each runtime activation; an unforwarded name requests none
    names = {item["activation"]: name for name, item in known.items() if item["activation"]}
    unforwarded = [name for name, item in known.items() if not item["activation"]]
    values = list(names) + unforwarded
    if header is None:
        bias = [_bias("default", "default")]
    else:
        values += [value for value in library_activations(header) if value not in values]
        source = str(header.get("BiasSrc", "D")).lower()
        bias = [_bias(name, argument, source) for name, argument in library_bias_types(header)]
        bias = bias or [_bias("default", "default", source)]
    activations = [
        _activation(value, names.get(value, value if value in unforwarded else None))
        for value in values
    ]
    return fixed[:3] + bias + activations + fixed[3:]


def _workspace(kernel):
    per_element, split = kernel.get("_WorkspaceSizePerElemC"), kernel.get("GlobalSplitU", 1)
    return type(per_element) in (int, float) and per_element > 0 and split not in (0, 1)


def _unstatable(condition, header):
    """``(reason, evidence)`` if no request of the client can be this condition."""
    options, modes, placed = bench_options(), alpha_modes(), dict(condition.client)
    if condition.reads == "activation":
        name = placed["activation"]
        if name is None:
            return (
                "the client has no --activation_type value that requests "
                f"{dict(condition.changes)['activation']}",
                {"client": SOURCES["bench_names"]},
            )
        known = bench_activations()[name]
        if known["forwarded"] is None:
            forwarded = sorted(n for n, item in bench_activations().items() if item["forwarded"])
            return (
                f"the client accepts --activation_type {name} and never forwards it: its "
                f"epilogue switch sets only {', '.join(forwarded)}",
                {"client": SOURCES["bench_cases"]},
            )
    if condition.reads == "bias" and header is not None and header.get("UseBias"):
        if not library_bias_types(header):
            return (
                "the header enables a bias and lists no bias data type",
                {"BiasDataTypeList": header.get("BiasDataTypeList")},
            )
        if placed["bias_type"] is None:
            return (
                f"the client's --bias_type accepts {', '.join(_listed('bias_type'))}: none "
                f"requests a {dict(condition.changes)['bias_type']} bias",
                {"client": f"{SOURCES['bench']}:{options['bias_type']['line']}"},
            )
        if placed["bias_source"] not in _listed("bias_source"):
            return (
                f"the client's --bias_source has no value {placed['bias_source']}",
                {"client": f"{SOURCES['bench']}:{options['bias_source']['line']}"},
            )
    mode = placed.get("alpha_mode")
    if mode is not None and mode not in modes["host_modes"]:
        return (
            f"no hipBLASLt request reaches alpha-vector mode {mode}: the host sets only modes "
            f"{modes['host_modes']}",
            {"host_modes": modes["host_modes"], "host": HOST_SOURCE},
        )
    missing = [name for name in condition.options if name not in options]
    if missing:
        return (
            f"the benchmark client has no option {', '.join(missing)} to state it",
            {"client": SOURCES["bench"]},
        )
    return None


def for_library(header, kernels):
    """Every condition of one library, as ``[{condition, status, reason, evidence}]``.

    ``header`` is the ``ProblemType`` of the frozen logic file, ``kernels`` its stored
    solutions. A condition is excluded when no client request can be it, when a predicate of
    the header refuses such a request, or (workspace) when no kernel splits. ``planned``
    carries the count of kernels whose own assertions read the condition.
    """
    base = library_base(header, {"m": 1, "n": 1, "k": 1, "batch": 1}, "NN")
    out = []
    for condition in conditions(header):
        row = {"condition": condition.name, "status": "planned"}
        refusal = _unstatable(condition, header) or header_refuses(condition.example(base), header)
        if not refusal and condition.name == "workspace":
            if not any(_workspace(kernel) for kernel in kernels):
                refusal = (
                    "no kernel of the library uses a split workspace",
                    {"kernels": len(kernels), "_WorkspaceSizePerElemC above 0 with a split": 0},
                )
        if refusal:
            row.update(status="excluded", reason=refusal[0], evidence=refusal[1])
        else:
            asserting = _asserting(condition, kernels)
            if asserting:
                row["kernel_assertions"] = asserting
        out.append(row)
    return out


def _asserting(condition, kernels):
    """``{field: kernels}``, how many kernels carry an assertion that reads the condition."""
    fields = ()
    if condition.reads == "storage":
        fields = tuple(stride_assertions())
    elif condition.name == "alpha_host_scalar":
        fields = ("AssertAlphaValue",)
    if "batch" in dict(condition.changes):
        fields += ("BatchSizeEqual",)
    counts = {}
    for field in fields:
        count = sum(1 for kernel in kernels if kernel.get(field) not in (None, -1, {}, []))
        if count:
            counts[field] = count
    return counts


def definitions(header=None):
    """Each condition as data, with what it changes, the predicates that read it and the client
    options that state it, with the source line of each."""
    predicates, options = runtime_predicates(), bench_options()
    task = _text("task_predicates")
    out = {}
    for condition in conditions(header):
        names = sorted(set(predicate_reads(condition.reads)) | set(condition.predicates))
        located = []
        for name in names:
            if name in predicates:
                located.append(f"{name} ({SOURCES['predicates']}:{predicates[name]['line']})")
            else:
                found = _need(re.search(rf"struct {name}\b", task), name, "task_predicates")
                located.append(
                    f"{name} ({SOURCES['task_predicates']}:{_line(task, found.start())})"
                )
        out[condition.name] = {
            "meaning": condition.meaning,
            "reads": condition.reads,
            "changes": dict(condition.changes),
            "padded": condition.padded,
            "predicates": located,
            "options": [
                f"--{name} ({SOURCES['bench']}:{options[name]['line']})"
                for name in condition.options
                if name in options
            ],
            "parameters": list(condition.parameters),
            "setting": condition.setting or condition.name,
        }
    return out


# --- one case --------------------------------------------------------------------------------


def case_values(condition, size, layout, parameters):
    """The values of a condition's placeholders at one size, those the catalog supplies and
    those the methodology's parameters compute."""
    values = {key: value for key, value in condition.client if key != "alpha_mode"}
    shape = stored(size, layout)
    if condition.padded == "ld":
        for operand, (rows, _) in shape.items():
            values[f"ld{operand}"] = rows + parameters["padding"]
    if condition.padded == "stride":
        for operand, (rows, columns) in shape.items():
            values[f"stride_{operand}"] = rows * columns + parameters["padding"]
    if condition.name == "workspace":
        values["workspace_bytes"] = parameters["workspace_bytes"]
    if isinstance(parameters, dict):
        values.update({n: parameters[n] for n in condition.optional if n in parameters})
    return values


def methodology_gaps(condition, entry, command):
    """Why the methodology cannot place ``condition`` (empty if it can).

    ``entry`` is its ``conditions`` entry (``{arguments, parameters, source, status}``),
    ``command`` the timing template the arguments are placed in. What the rendered command
    then requests is ``check_case``'s question.
    """
    key = condition.setting or condition.name
    if not isinstance(entry, dict):
        return [f"no conditions entry {key}"]
    gaps = []
    placed = command.split().count(PLACE)
    if not placed:
        gaps.append("the timing command has no {condition} placeholder")
    elif placed > 1:
        gaps.append(f"the timing command holds {{condition}} {placed} times: once places it")
    parameters = entry.get("parameters") or {}
    stating = [name for name in condition.optional if name in _placed(entry.get("arguments"))]
    if not isinstance(parameters, dict):
        if condition.parameters or stating:
            return [*gaps, f"conditions entry {key}: parameters must be an object"]
        parameters = {}  # nothing reads them, so they are left as they are
    for name in condition.parameters:
        value = parameters.get(name)
        if type(value) is not int or value < 1:
            gaps.append(f"conditions entry {key} gives no integer parameter {name}")
    gaps += [
        f"conditions entry {key} gives no numeric parameter {name}"
        for name in stating
        if not _number(parameters.get(name))
    ]
    return gaps


def _number(value):
    """Whether a value is a finite number, as a parameter the arguments may state is."""
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _placed(arguments):
    """The placeholders of an entry's arguments, as the methodology's check names them."""
    try:
        return {name for _, name, _, _ in string.Formatter().parse(str(arguments)) if name}
    except ValueError:
        return set()


def _computed(condition):
    """``{parameter: [(option, placeholder)]}`` of a condition, the options whose value is
    computed from each parameter (``case_values``)."""
    prefix = {"ld": "ld", "stride": "stride_"}.get(condition.padded)
    if prefix:
        return {"padding": [(prefix + operand, prefix + operand) for operand in OPERANDS]}
    options = [name for name in condition.options if name != "batch_count"]
    return {name: [(option, name)] for option, name in zip(options, _parameters(condition))}


def _parameters(condition):
    return (*condition.parameters, *condition.optional)


def _default(condition, name, value):
    """Whether a parameter holds its value in the client's default request
    (``client_defaults``). It is an integer, except that the alpha may be written as a real
    number."""
    default = client_defaults().get(name)
    if name in condition.optional:
        # The alpha. The client holds its default in a double, and a request is compared as one.
        try:
            return type(value) in (int, float) and float(value) == float(default)
        except OverflowError:  # an integer no double holds
            return False
    return type(value) is int and value == default


def binding(condition, entry, given=None):
    """The parameters of a methodology entry that its cases must request (``unrequested``).

    ``given`` is ``{parameters an override gave a value}`` for an entry of the default
    Kintsugi ships. There a parameter the condition must give always binds. One the
    arguments may state themselves (``optional``, the alpha) binds when an override gave it
    or the arguments hold its placeholder, because the default's own alpha says nothing of
    arguments an override wrote without ``{alpha}``. ``given`` None is a replacement
    methodology. There a parameter the condition must give does not bind, and the optional
    one binds when the arguments hold its placeholder.
    """
    recorded, placed = entry.get("parameters"), _placed(entry.get("arguments"))
    if not isinstance(recorded, dict):
        return []
    names = []
    for name, computed in _computed(condition).items():
        binds = any(field in placed for _, field in computed)  # the arguments read it
        if name in condition.parameters:
            binds = given is not None
        elif given is not None:
            binds = binds or name in given
        if binds and name in recorded:
            names.append(name)
    return names


def unrequested(condition, entry, given, values, request, command, size, layout, header):
    """Why a case does not request what the binding parameters of its entry give (empty if it
    does). ``given`` is as for ``binding``.

    ``request`` is the request of the case, ``values`` its placeholder values
    (``case_values``), ``command`` its command with ``PLACE`` for the arguments. In every
    field a parameter computes, the request must be the one its options alone make with
    the computed values. Arguments that give an option another value, or build one around
    the placeholder, would time that value under the recorded parameter.
    """
    names = binding(condition, entry, given)
    pairs = [(name, *pair) for name in names for pair in _computed(condition)[name]]
    key = condition.setting or condition.name
    # One that binds beside arguments without its placeholder is a number too.
    odd = [name for name in names if name in condition.optional and not _number(values[name])]
    if odd or not pairs:
        return [f"conditions entry {key} gives no numeric parameter {name}" for name in odd]
    alone = " ".join(f"--{option} {values[field]}" for _, option, field in pairs)
    wanted, problems = request_of(command, size, layout, header, alone, restatable(condition))
    if problems:  # the values themselves are no request of the options
        stated = ", ".join(f"{name} {entry['parameters'][name]}" for name in names)
        return [f"conditions entry {key} gives {stated}: {problems[0]}"]
    other = {
        name: [
            field for found, _, field in pairs if found == name and request[field] != wanted[field]
        ]
        for name in names
    }
    return [
        f"conditions entry {key} gives parameter {name} {entry['parameters'][name]}, and a "
        f"case of its arguments requests another {', '.join(fields)}"
        for name, fields in other.items()
        if fields
    ]


def left_to_base(condition, entry, timed=True):
    """``(reason, evidence)`` if a methodology entry leaves ``condition`` to the base cases.

    It does when its arguments are the condition's options, each with the placeholder
    computed from a parameter and nothing else, and every parameter holds its value in the
    client's default request (``client_defaults``). Each case would then issue the library's
    base request, which the base cases time, so the condition gets no case of its own. Any
    other entry is checked as a case. This is the shipped default's to say, for the client it
    is written for (``evaluation``), and a replacement methodology states a value to time.
    With ``timed`` False the condition needs a batch and no base case of the library has one,
    and the reason says that no case issues such a request.
    """
    computed = _computed(condition)
    if not computed or not isinstance(entry, dict):
        return None
    wanted = sorted(
        (f"--{option}", f"{{{field}}}") for found in computed.values() for option, field in found
    )
    words = str(entry.get("arguments")).split()
    given = entry.get("parameters")
    if len(words) % 2 or sorted(zip(words[::2], words[1::2])) != wanted:
        return None
    if not isinstance(given, dict) or set(given) != set(computed):
        return None
    if not all(_default(condition, name, given[name]) for name in computed):
        return None
    stated = ", ".join(f"{name} {given[name]}" for name in computed)
    key = condition.setting or condition.name
    reason = f"the methodology gives {stated}, the value of the client's default request, "
    if timed:
        reason += (
            f"which the base cases time; another value in conditions.{key}.parameters is "
            "timed as this condition, on a fresh size that fits it"
        )
    else:
        reason += (
            "and no base case of the library has a batch above 1: no case issues such a "
            f"request; another value in conditions.{key}.parameters needs a fresh size with one"
        )
    return reason, {"parameters": {name: given[name] for name in computed}}


def restatable(condition):
    """The options a condition's arguments may state again after the timing command. They are
    its own without the batch count, which is the case's and the timing command's to state."""
    own = set(condition.options) | ({"bias_source"} if condition.reads == "bias" else set())
    return frozenset(own - {"batch_count"})


def check_case(condition, command, size, layout, header, arguments=None):
    """``(request, problems)`` of one rendered case, the request it makes the client issue
    and why that request is not the condition and nothing else.

    ``condition`` None is a base case, for which the request must be the library's base
    request. For a condition, ``command`` holds the word ``PLACE`` where its rendered
    ``arguments`` go.
    """
    request, problems = request_of(
        command,
        size,
        layout,
        header,
        arguments if condition else None,
        restatable(condition) if condition else (),
    )
    base = library_base(header, size, layout)
    if request["batch"] != base["batch"]:
        problems.append(
            f"the command states batch {request['batch']}; the case is planned at batch "
            f"{base['batch']}"
        )
    varies = (condition.varies() if condition else set()) | {"batch"}
    if condition:
        problems += condition.holds(request, base)
    problems += [
        f"{field} is {request[field]}, not the {base[field]} of the library's base request"
        for field in FIELDS
        if field not in varies and request[field] != base[field]
    ]
    refusal = header_refuses(request, header)
    if refusal:
        problems.append(f"the library refuses the request: {refusal[0]}")
    return request, problems


def unclassified():
    """Runtime predicates and client options no table here names, as ``{predicates, options}``.

    Empty when every predicate reads a request property of ``ACCESSORS`` or is in
    ``OTHER_PREDICATES``, and every option states or qualifies a condition or is in
    ``OTHER_OPTIONS``.
    """
    other = {name for names in OTHER_PREDICATES.values() for name in names.split()}
    predicates = [
        name
        for name, item in runtime_predicates().items()
        if not item["reads"] and name not in other
    ]
    named = request_options()
    named |= {name for names in OTHER_OPTIONS.values() for name in names.split()}
    return {
        "predicates": sorted(predicates),
        "options": sorted(name for name in bench_options() if name not in named),
    }


def clear_cache():
    for cached in (
        _text,
        _code,
        _structs,
        runtime_predicates,
        alpha_modes,
        stride_assertions,
        bench_options,
        bench_activations,
        client_layout,
        client_parser,
    ):
        getattr(cached, "cache_clear", lambda: None)()


def catalog(libraries):
    """The catalog of a job. ``libraries`` is ``[(type, layout, header, kernels, reason)]``.

    ``reason`` is why a frozen library gets no case at all (it is outside the coverage gate's
    covered set), or None; its conditions are still listed, and every one that would be
    planned is excluded with that reason.
    """
    rows, counts, defined = [], {"planned": 0, "excluded": 0}, {}
    for label, layout, header, kernels, reason in libraries:
        found = for_library(header, kernels)
        for row in found:
            if reason and row["status"] == "planned":
                row.update(status="excluded", reason=reason, evidence={"covered": False})
            counts[row["status"]] += 1
        defined.update(definitions(header))
        rows.append(
            {
                "type": label,
                "layout": layout,
                "covered": not reason,
                "mandatory": mandatory(header),
                "conditions": found,
            }
        )
    return {
        "schema": SCHEMA,
        "sources": sources(),
        "client_layout": client_layout(),
        "client_parser": client_parser(),
        "definitions": defined,
        "libraries": rows,
        "counts": counts,
    }
