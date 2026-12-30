# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Give every MX block-scaled or 4-/6-bit GEMM request of an architecture one verdict per stage.

A case is one request class hipBLASLt can receive. It is a problem type of TensileLite's
typed-GEMM table with an MX matrix class input, a layout, a block scale mode (or none) on A and
on B, and a storage order on A and on B. The axes come from their owners.

- Operand types and scale types come from ``SolutionStructs/Validators/MXScaleFormat.py`` and
  the typed-GEMM table (``coverage.candidates``).
- Scale formats (the layout a kernel reads) come from ``ValidParameters["MXScaleFormat"]``.
- Scale modes (scale type, block size, layout need), storage orders, the type map, backend
  routing and the bench client's argument checks come from the hipBLASLt sources, copied in
  ``mx_api.json`` (``API``) because the server may run without them. ``api_tables`` derives
  the copy again and the tests compare.
- hipBLASLt never passes a free block, so a 2D scale tile is no request (``FREE_BLOCK``).

``verdict`` gives a case one verdict per stage (``STAGES``). The stages are API and backend
routing, generation (TensileLite derives a kernel whose scale layout the scale modes can use),
assembly, scoring (a probe in which the scorer build takes the operands and blocks and ranks
the kernel), loader, publication (the artifact gate accepts the file as this case) and launch
(a GPU stage, never run here and reported with the request that would establish it). The
generation stage keeps every kernel it tried with the generator's words for each refusal.

A case is ``served`` when every CPU stage passes. ``plan`` then gives the problem fields,
parameters, probe kernel and size lattice ``synth.synthesize`` builds its library from.
``section`` is the MX part of the coverage report and job gate.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import functools
import hashlib
import json
import multiprocessing
import os
import re
import stat
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import coverage
from . import names as names_module

SCHEMA = "kintsugi.mx-coverage/2"
STAGES = ("api", "generation", "assembly", "scoring", "loader", "publication", "launch")
CPU_STAGES = STAGES[1:-1]
ENUM = "HIPBLASLT_MATMUL_MATRIX_SCALE_"
COLUMN = "column"
REFERENCE_SIZE = {"m": 1024, "n": 1024, "k": 1024, "batch": 1}
WORKERS_ENV = "KINTSUGI_MX_WORKERS"  # processes ``matrix`` probes the labels in

Case = collections.namedtuple("Case", "label layout scale_a scale_b store_a store_b")

# --- the hipBLASLt API, as its sources define it ---------------------------------------------

# Files under projects/hipblaslt that ``API`` copies and ``API_RULES`` quotes.
SOURCES = {
    "header": "library/include/hipblaslt/hipblaslt.h",
    "modes": "library/src/amd_detail/rocblaslt/src/rocblaslt_auxiliary.cpp",
    "host": "library/src/amd_detail/rocblaslt/src/tensile_host.cpp",
    "need": "library/src/amd_detail/rocblaslt/src/include/mx_scale_format.hpp",
    "setup": "library/src/amd_detail/rocblaslt/src/include/mx_scale_setup.hpp",
    "matmul": "library/src/amd_detail/rocblaslt/src/include/rocblaslt_mat_utils.hpp",
    "order": "library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp",
    "types": "library/src/amd_detail/rocblaslt/src/include/tensile_type_map.hpp",
    "utility": "library/src/amd_detail/rocblaslt/src/include/utility.hpp",
    "handle": "library/src/amd_detail/rocblaslt/src/handle.cpp",
    "names": "library/src/amd_detail/include/hipblaslt_type_strings.hpp",
    "bench": "clients/bench/src/client.cpp",
    "bench_formats": "clients/common/include/hipblaslt_datatype2string.hpp",
    "bench_matmul": "clients/common/include/testing_matmul.hpp",
}
API_FILE = Path(__file__).with_name("mx_api.json")
# ``api_tables`` of the sources, read once at import (before any library-free guard starts).
API = json.loads(API_FILE.read_text())
# Rules that ``api`` and ``bench_blockers`` apply in code, with the source lines that state each.
API_RULES = {
    "swizzle": (
        "order",
        [
            "bool swizzleA = matA->order != HIPBLASLT_ORDER_COL && matA->order != HIPBLASLT_ORDER_ROW;"
        ],
    ),
    "swizzle_ops": (
        "matmul",
        [
            "if(swizzleA && matmul_descr->op_A != HIPBLAS_OP_T)",
            "if(swizzleB && matmul_descr->op_B != HIPBLAS_OP_N)",
        ],
    ),
    "tile128x4": (
        "matmul",
        [
            "if(!(tiledA && (tiledB || orderB == HIPBLASLT_ORDER_COL) && scaleA && scaleB))",
            "if(!isFp6Datatype(typeA) || !isFp6Datatype(typeB))",
            "if(opA != HIPBLAS_OP_T || opB != HIPBLAS_OP_N)",
            "if(m % 256 != 0 || k % 128 != 0 || n % (tiledB ? 256 : 128) != 0 || lda != k || ldb != k)",
        ],
    ),
    "scale_pair": (
        "matmul",
        [
            "&& scaleAType != RocblasltContractionProblem::ScalingFormat::None",
            "&& scaleBType != RocblasltContractionProblem::ScalingFormat::None",
            "&& scaleAType != scaleBType)",
        ],
    ),
    "layout": ("host", ["|| rocblaslt_mx_scale_layout_ok(need, s.problemType.mxScaleFormat);"]),
    "free_block": (
        "setup",
        [
            "problem.setMXScaleA(mxType, mxBlock, {}, padScaleTensorFreeDim);",
            "problem.setMXScaleB(mxType, mxBlock, {}, padScaleTensorFreeDim);",
        ],
    ),
    "rocroller": (
        "host",
        [
            "if(isFp4A && isFp4B && isShuffledScale)",
            "if(isFp8A && isFp8B && isShuffledScale)",
            "&& (isBlockScaling(prob.scaleAType) || isBlockScaling(prob.scaleBType)));",
        ],
    ),
    "rocroller_default": ("handle", ["useRocRoller = -1;"]),
    "fp8_encoding": ("host", ["if(!isFnuz(prob.a_type) && !isFnuz(prob.b_type))"]),
    # No validator ties a 4- or 6-bit input to a block scale mode. This check of the batch
    # offsets is the only use of hip_datatype_is_mxtype in the library.
    "narrow_unscaled": ("matmul", ["if((batch_offset_a != 0 && hip_datatype_is_mxtype(type_a))"]),
    "bench_block": ("bench", ["Block scaling only supports f32 as compute type not "]),
    "bench_swizzle": ("bench", ["&& (arg.transA != 'T' || arg.transB != 'N'"]),
    "bench_swizzle_applied": (
        "bench_matmul",
        [
            "bool do_swizzle_a = arg.swizzle_a && isSwizzleSupported(TiA);",
            "bool do_swizzle_b = arg.swizzle_b && isSwizzleSupported(TiB);",
        ],
    ),
}
FREE_BLOCK = (
    "hipBLASLt attaches MX scales without a free block (mx_scale_setup.hpp: setMXScaleA(mxType, "
    "mxBlock, {}, padScaleTensorFreeDim)), so MXBlockFreeA/B stay 1: a 2D scale tile exists only "
    "in TensileLite's own client"
)


def _between(text, start, end):
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def _braces(text, start):
    """The brace-delimited block that opens at or after ``start``."""
    begin = text.index("{", start)
    depth = 0
    for at in range(begin, len(text)):
        depth += {"{": 1, "}": -1}.get(text[at], 0)
        if depth == 0:
            return text[begin : at + 1]
    raise ValueError("unbalanced braces")


def _grouped(text, label, value):
    """``{label: fields}`` of a switch. Each run of case labels takes the next value's named
    groups, or None when the run ends at a break or default."""
    out, pending = {}, []
    for found in re.finditer(f"{label}|{value}|(?P<stop>default:|break;)", text):
        fields = {k: v for k, v in found.groupdict().items() if v is not None}
        if "stop" in fields:
            out.update(dict.fromkeys(pending))
            pending = []
        elif "label" in fields:
            pending.append(fields["label"])
        else:
            out.update(dict.fromkeys(pending, fields))
            pending = []
    return out


def _enum(header, name, prefix):
    """``{enumerator without prefix: value}`` of a C enum; ValueError for a line it cannot read."""
    text = header[: header.index(f"}} {name};")]
    body = text[text.rindex("typedef enum") :].split("{", 1)[1]
    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", body, flags=re.S)
    out, value = {}, -1
    for item in filter(None, (part.strip() for part in body.split(","))):
        found = re.fullmatch(rf"{prefix}(\w+)(?:\s*=\s*(-?(?:0x)?[0-9A-Fa-f]+))?", item)
        if not found:
            raise ValueError(f"{name}: cannot read the enumerator {item!r}")
        value = int(found[2], 0) if found[2] else value + 1
        out[found[1]] = value
    return out


def _same(name, copies):
    if not copies or any(copy != copies[0] for copy in copies):
        raise ValueError(f"{name}: hipBLASLt maps A and B, or its setup paths, differently")
    return copies[0]


def api_tables(root):
    """``API`` as the hipBLASLt sources under ``root`` (projects/hipblaslt) define it.

    ValueError when a source reads differently for A and B, or cannot be read at all.
    """
    read = {name: (Path(root) / path).read_text() for name, path in SOURCES.items()}
    header, host, bench = read["header"], read["host"], read["bench"]
    values = _enum(header, "hipblasLtMatmulMatrixScale_t", ENUM)
    values.pop("END", None)
    formats = [
        {
            name: (found or {}).get("format")
            for name, found in _grouped(
                _braces(read["modes"], read["modes"].index(f"_DESC_{side}_SCALE_MODE:")),
                rf"case {ENUM}(?P<label>\w+):",
                rf"scale{side}Type\s*=\s*RocblasltContractionProblem::ScalingFormat::"
                r"(?P<format>\w+);",
            ).items()
        }
        for side in "AB"
    ]
    attached = []
    for side in "AB":
        for found in re.finditer(rf"switch\(prob\.scale{side}Type\)", host):
            switch = _grouped(
                _braces(host, found.start()),
                r"case RocblasltContractionProblem::ScalingFormat::(?P<label>\w+):",
                rf"setHostMXScale{side}\(\s*tensileProblem,\s*rocisa::DataType::(?P<scale>\w+),"
                r"\s*(?P<block>\d+)",
            )
            attached.append({k: [v["scale"], int(v["block"])] for k, v in switch.items() if v})
    needs = _grouped(
        _between(
            read["need"],
            "rocblaslt_mx_scale_need_for(RocblasltContractionProblem::ScalingFormat scale)",
            "rocblaslt_mx_scale_need_combine",
        ),
        r"case Scale::(?P<label>\w+):",
        r"return rocblaslt_mx_scale_need::(?P<need>\w+);",
    )
    fits = _between(read["need"], "rocblaslt_mx_scale_layout_ok", "rocblaslt_mx_scale_mismatch")
    valid = _between(read["matmul"], "inline bool isValidOrderForDatatype", "return true;")
    swizzle = {
        m[1]: m[2]
        for m in re.finditer(r"datatype == (HIP_\w+) && order != HIPBLASLT_ORDER_(\w+)", valid)
    }
    tiled = re.search(r"isFp6Datatype\(datatype\) && order != HIPBLASLT_ORDER_(\w+)", valid)[1]
    six = re.findall(r"HIP_R_6F_\w+", _between(read["matmul"], "inline bool isFp6Datatype", "}"))
    swizzle.update(dict.fromkeys(six, tiled))
    route = _between(host, "bool useRocRoller(", "namespace")
    # Before it reads the value of HIPBLASLT_USE_ROCROLLER, the handle turns rocRoller off
    # for some architectures. Anything else it decides there is an error, not an empty list.
    asked = 'std::getenv("HIPBLASLT_USE_ROCROLLER");'
    first = _between(read["handle"], asked, "if(rocRollerEnvVal)")[len(asked) :]
    first = re.sub(r"//[^\n]*", "", first)
    named = r'arch\.find\("\w+"\) != std::string::npos'
    off = rf"(?:else\s+)?if\({named}(?:\s*\|\|\s*{named})*\)\s*\{{\s*useRocRoller = 0;\s*\}}\s*"
    if first.strip() and not re.fullmatch(rf"\s*(?:{off})+else\s*", first):
        raise ValueError(
            "handle.cpp: cannot read the rule that turns rocRoller off for an architecture"
        )
    never = re.findall(r'arch\.find\("(\w+)"\)', first)
    # The check of the fp8 encoding returns early unless an input is FNUZ, then refuses a
    # block scale on the architectures whose name starts with the prefix it compares.
    encoding = re.sub(
        r"//[^\n]*", "", _braces(host, host.index("rocblaslt_status validateFp8InputEncoding("))
    )
    either = r"\(isBlockScaling\(prob\.scaleAType\) \|\| isBlockScaling\(prob\.scaleBType\)\)"
    refused = re.search(
        r"if\(!isFnuz\(prob\.a_type\) && !isFnuz\(prob\.b_type\)\)\s*"
        r"return rocblaslt_status_success;\s*"
        r"const bool (?P<flag>\w+)\s*=\s*std::string_view\(handle->properties\.gcnArchName\)"
        r'\.substr\(0, (?P<length>\d+)\)\s*==\s*"(?P<prefix>\w+)";\s*'
        rf"if\((?P=flag) && {either}\)\s*return rocblaslt_status_(?P<status>\w+);",
        encoding,
    )
    if not refused or int(refused["length"]) != len(refused["prefix"]):
        raise ValueError(
            "tensile_host.cpp: cannot read the rule of validateFp8InputEncoding for a block scale"
        )
    block = _between(bench, "// Block scaling only allows", "// Require int4 A")
    checks = {
        "block_scaling": re.findall(
            r"hipblaslt_scaling_format::(\w+):",
            _between(read["bench_formats"], "inline bool isBlockScaling", "return true;"),
        ),
        "block_inputs": sorted(set(re.findall(r"arg\.a_type != (HIP_\w+)", block))),
        "block_outputs": sorted(set(re.findall(r"arg\.d_type != (HIP_\w+)", block))),
        "block_compute": re.findall(r"arg\.compute_type != (HIPBLAS_COMPUTE_\w+)", block),
        "swizzle": {
            side: [
                list(pair)
                for pair in re.findall(
                    r'arg\.(a_type|b_type) != string_to_hip_datatype\("(\w+)"\)',
                    _between(bench, f"if(arg.swizzle_{side.lower()}", f"For swizzle-{side}"),
                )
            ]
            for side in "AB"
        },
        "swizzle_applied": re.findall(
            r"case (HIP_\w+):",
            _between(read["bench_matmul"], "bool isSwizzleSupported", "return true;"),
        ),
    }
    mx = _same("MX scale setup", attached)
    uneven = sorted(
        n for n in values if formats[0].get(n) in mx and formats[1].get(n) != formats[0][n]
    )
    if uneven:
        raise ValueError(f"MX scale modes that A and B map differently: {uneven}")
    return {
        # [value, the ScalingFormat the A switch stores, the one the B switch stores]
        "modes": {
            name: [value, formats[0].get(name), formats[1].get(name)]
            for name, value in values.items()
        },
        "mx": mx,
        "needs": {name: found["need"] for name, found in needs.items() if found},
        "layouts": {
            m[1]: re.findall(r"Layout::(\w+)", m[2])
            for m in re.finditer(r"case rocblaslt_mx_scale_need::(\w+):\s*return ([^;]*);", fits)
        },
        "bench": {
            m[2]: int(m[1])
            for m in re.finditer(
                r"if\(s == (\d+)\)\s*return hipblaslt_scaling_format::(\w+);", bench
            )
        },
        "orders": _enum(header, "hipblasLtOrder_t", "HIPBLASLT_ORDER_"),
        "swizzle_order": swizzle,
        "types": {
            m[1]: m[2]
            for m in re.finditer(
                r"case (HIP_\w+):\s*return rocisa::DataType::(\w+);",
                _between(read["types"], "hipDataType_to_tensile_type", "default:"),
            )
        },
        "bench_types": {
            m[2]: m[1]
            for m in re.finditer(
                r'value == "(\w+)"[^?\n]*\? (?:static_cast<hipDataType>\()?(HIP_\w+)\)?\s*:',
                read["names"],
            )
        },
        "bench_checks": checks,
        "block_scaling": re.findall(
            r"ScalingFormat::(\w+):",
            _between(read["utility"], "inline bool isBlockScaling", "return true;"),
        ),
        # ``never`` lists architectures whose handle turns rocRoller off, ``tensilelite_pairs``
        # input types that stay on TensileLite with pre-swizzled scales on both operands, and
        # ``block_scaled`` architectures rocRoller has block-scaled kernels for.
        "rocroller": {
            "never": never,
            "tensilelite_pairs": re.findall(
                r"bool isF\w+A\s*= \(prob\.a_type == static_cast<hipDataType>\((HIP_\w+)\)\);",
                route,
            ),
            "block_scaled": re.findall(
                r"isBlockScaling\(prob\.scaleBType\)\)\s*&& std::string\("
                r'handle->properties\.gcnArchName\)\.find\("(\w+)"\) == std::string::npos',
                host,
            ),
        },
        # ``inputs`` lists the types validateFp8InputEncoding checks, ``block_scaled`` the
        # architecture name prefixes it refuses them on with a block scale on either operand,
        # and ``status`` the rocblaslt status it returns for them.
        "fp8_encoding": {
            "inputs": re.findall(r"type == (HIP_\w+)", encoding),
            "block_scaled": [refused["prefix"]],
            "status": refused["status"],
        },
    }


# --- the catalog -----------------------------------------------------------------------------


def _char(enum_name):
    from rocisa.enum import DataTypeEnum
    from tensilelite.Common.DataType import DataType

    return DataType(getattr(DataTypeEnum, enum_name).value).toChar()


@functools.lru_cache(maxsize=None)
def matrix_types():
    """Type chars of the MX matrix classes, from TensileLite's scale-format validator."""
    from tensilelite.Common.DataType import DataType
    from tensilelite.SolutionStructs.Validators import MXScaleFormat as validator

    return tuple(sorted(DataType(value).toChar() for value in validator._MX_ALL))


@functools.lru_cache(maxsize=None)
def scale_types():
    """Type chars of the MX scale types the validator names."""
    from tensilelite.Common.DataType import DataType
    from tensilelite.SolutionStructs.Validators import MXScaleFormat as validator

    return tuple(sorted(DataType(v).toChar() for v in validator._E8_ONLY | validator._FP4_SCALES))


@functools.lru_cache(maxsize=None)
def scale_formats():
    """The scale layouts a kernel can declare (``MXScaleFormat``; ``Auto`` resolves to one)."""
    from tensilelite.Common.ValidParameters import validParameters

    return tuple(validParameters["MXScaleFormat"][1:])


@functools.lru_cache(maxsize=None)
def hip_types():
    """``{type char: hipDataType}`` of the types the API maps."""
    return {_char(enum_name): hip for hip, enum_name in API["types"].items()}


@functools.lru_cache(maxsize=None)
def modes():
    """The block scale modes that attach an MX scale, ``{mode: {format, scale, block, need}}``."""
    out = {}
    for name, (value, fmt, _) in API["modes"].items():
        if fmt in API["mx"]:
            scale, block = API["mx"][fmt]
            out[name] = {
                "value": value,
                "format": fmt,
                "scale": _char(scale),
                "block": block,
                "need": API["needs"][fmt],
            }
    return out


def mode_class(name):
    """What a public scale mode is, an MX mode or why it is no MX case."""
    fmt = API["modes"][name][1]
    if fmt is None:
        return "refused by the API (invalid scale mode)"
    if fmt in API["mx"]:
        return "mx"
    if fmt in ("Scalar", "Vector"):
        return "tensor-wide scaling (UseScaleAB): a scaled variant, not an MX block"
    return "a block scale the host attaches no MX block for (int4 group scales)"


def dispositions():
    """``{label: "mx" or why not}`` for every problem type of the typed-GEMM table. A type is an
    MX label when either input is an MX matrix class."""
    classes = set(matrix_types())
    return {
        label: (
            "mx"
            if classes & set(row["key"][:2])
            else "neither input is an MX matrix class (Validators/MXScaleFormat.py)"
        )
        for label, row in coverage.candidates().items()
    }


def labels():
    """The MX labels (``dispositions``), in table order."""
    return tuple(label for label, found in dispositions().items() if found == "mx")


def narrow(key):
    """Whether a typed-GEMM key has an input below 8 bits (the f8f6f4 instruction family)."""
    return any(t in coverage.FAMILY_CAPS for t in key[:2])


@functools.lru_cache(maxsize=None)
def _tiled_order():
    return API["swizzle_order"][next(h for h in API["swizzle_order"] if "_6F_" in h)]


def storages(char):
    """The storage orders of an operand type, column and its swizzled (or tiled) order."""
    order = API["swizzle_order"].get(hip_types().get(char))
    return (COLUMN, "tiled" if order == _tiled_order() else "swizzled")


def _known(only):
    """The MX labels of ``only`` (all of them for None), in table order; ValueError for a
    name that is no MX label."""
    known = labels()
    unknown = sorted(set(only or ()) - set(known))
    if unknown:
        raise ValueError(f"not MX labels: {unknown}")
    return [label for label in known if only is None or label in set(only)]


def cases(only=None):
    """Every case, as (type, layout, scale mode of A and of B, storage of A and of B).

    A request without a block scale is a case only for a type with a 4- or 6-bit input. For
    the other types it is the base type (``coverage.matrix``) or its swizzled variant.
    ValueError for a label of ``only`` that is no MX label.
    """
    scales = (None, *modes())
    for label in _known(only):
        key = coverage.candidates()[label]["key"]
        for layout in coverage.LAYOUTS:
            for scale_a in scales:
                for scale_b in scales:
                    if not (scale_a or scale_b or narrow(key)):
                        continue
                    for store_a in storages(key[0]):
                        for store_b in storages(key[1]):
                            yield Case(label, layout, scale_a, scale_b, store_a, store_b)


def case_id(case):
    return (
        f"{case.label} {case.layout} {case.scale_a or 'none'}+{case.scale_b or 'none'} "
        f"{case.store_a}/{case.store_b}"
    )


def parse_id(text):
    """The case of a ``case_id``; ValueError for anything else."""
    try:
        label, layout, scales, stores = text.split(" ")
        scale_a, scale_b = (None if s == "none" else s for s in scales.split("+"))
        store_a, store_b = stores.split("/")
    except ValueError:
        raise ValueError(f"not an MX case: {text!r}") from None
    case = Case(label, layout, scale_a, scale_b, store_a, store_b)
    known = set(modes()) | {None}
    if label not in coverage.candidates() or layout not in coverage.LAYOUTS:
        raise ValueError(f"not an MX case: {text!r}")
    if {scale_a, scale_b} - known or {store_a, store_b} - {COLUMN, "swizzled", "tiled"}:
        raise ValueError(f"not an MX case: {text!r}")
    return case


def tag(layout, case=None):
    """The file tag of a library's record and audit, its layout and for an MX library the
    scale modes and storage of its case id (``case``) too."""
    if not case:
        return layout
    tail = re.sub(r"[^a-z0-9]+", "_", case.split(" ", 2)[2].lower()).strip("_")
    return f"{layout}_{tail}"


def plain(case):
    """Whether ``case`` is the base problem type (no block scale, both operands in column order)."""
    return case[2:] == (None, None, COLUMN, COLUMN)


def plain_case(label, layout):
    return Case(label, layout, None, None, COLUMN, COLUMN)


def need(case):
    """What the scale modes require of a kernel's scale layout (the host's combine rule)."""
    found = {modes()[s]["need"] for s in (case.scale_a, case.scale_b) if s}
    return "Any" if not found else found.pop() if len(found) == 1 else "Conflict"


# The ProblemType keys of an MX case's operands (``problem`` sets all but the free block).
# A request that states one of them restricts a job's MX cases by it.
PROBLEM_KEYS = tuple(
    f"{stem}{side}"
    for stem in ("MXBlock", "MXBlockFree", "DataTypeMXS", "SwizzleTensor")
    for side in "AB"
)


def problem(case):
    """The ProblemType fields a case adds to its base type."""
    fields = {}
    for side, scale, store in zip("AB", case[2:4], case[4:6]):
        if scale:
            fields[f"MXBlock{side}"] = modes()[scale]["block"]
            fields[f"DataTypeMXS{side}"] = modes()[scale]["scale"]
        if store != COLUMN:
            fields[f"SwizzleTensor{side}"] = True
    return fields


def axes():
    """The catalog and where each axis comes from."""
    used = {t for label in labels() for t in coverage.candidates()[label]["key"][:2]}
    every = {t for row in coverage.candidates().values() for t in row["key"][:2]}
    return {
        "operand_types": {
            "values": sorted(used),
            "source": "SolutionStructs/Validators/MXScaleFormat.py (_MX_ALL) x TensileLite's "
            "typed-GEMM table",
            "excluded": {
                t: "no problem type of the typed-GEMM table pairs it with an MX matrix class"
                for t in sorted(every - used)
            },
        },
        "scale_types": {
            "values": list(scale_types()),
            "source": "SolutionStructs/Validators/MXScaleFormat.py (_E8_ONLY, _FP4_SCALES)",
        },
        "scale_modes": {
            "values": {
                name: {k: row[k] for k in ("scale", "block", "need")}
                for name, row in modes().items()
            },
            "source": "hipblasLtMatmulMatrixScale_t, as rocblaslt_auxiliary.cpp and "
            "tensile_host.cpp map it",
            "excluded": {
                name: mode_class(name) for name in API["modes"] if mode_class(name) != "mx"
            },
        },
        "block_sizes": sorted({row["block"] for row in modes().values()}),
        "free_block": {"values": [1], "excluded": {"above 1": FREE_BLOCK}},
        "scale_formats": {
            "values": list(scale_formats()),
            "source": "ValidParameters['MXScaleFormat']",
            "needs": {k: v for k, v in API["layouts"].items() if v},
        },
        "storage": {
            "values": [COLUMN, "swizzled", "tiled"],
            "source": "hipblasLtOrder_t, isValidOrderForDatatype",
            "orders": {
                char: API["swizzle_order"].get(hip_types()[char], "any swizzled order")
                for char in sorted(used)
            },
        },
        "layouts": list(coverage.LAYOUTS),
    }


# --- stage 1: API and backend routing --------------------------------------------------------


def _where(name):
    return SOURCES[name].rsplit("/", 1)[-1]


def api(arch, case):
    """Whether hipBLASLt accepts the request of ``case``, and which backend answers it.

    ``status`` is ``pass`` (a TensileLite library answers it), ``conditional`` (only with
    rocRoller turned off) or ``excluded`` (a validator refuses it). The host's check of a
    FNUZ fp8 input (``validateFp8InputEncoding``) refuses one with a block scale on the
    architectures ``API["fp8_encoding"]`` lists, whatever the backend. Any other FNUZ input
    on a target that computes the other encoding is excluded at the generation stage
    (``coverage._rule``).
    """

    def out(status, reason, source, **extra):
        return dict(status=status, reason=reason, source=source, **extra)

    row = coverage.candidates()[case.label]
    types = row["key"][:2]
    tiled = [store == "tiled" for store in case[4:6]]
    for side, char, store, op, wanted in zip("AB", types, case[4:6], case.layout, "TN"):
        if store == COLUMN:
            continue
        if store != storages(char)[1]:
            return out(
                "excluded",
                f"{char} has no {store} order (isValidOrderForDatatype)",
                _where("matmul"),
            )
        if op != wanted:
            return out(
                "excluded",
                f"a swizzled {side} needs op({side}) = {wanted} (validateMatmulSwizzleArgs)",
                _where("matmul"),
            )
    tile_modes = [bool(s) and modes()[s]["need"] == "PreSwizzled128x4" for s in case[2:4]]
    if any(tiled) or any(tile_modes):
        six = [storages(char)[1] == "tiled" for char in types]
        if not (tiled[0] and all(tile_modes)) or not all(six) or case.layout != "TN":
            return out(
                "excluded",
                "the tiled order and the 128x4 scale mode are one input layout: accepted only "
                "together, on 6-bit A and B in TN, with B tiled or in column order "
                "(validateFp6Tile128x4Args)",
                _where("matmul"),
            )
    if case.scale_a and case.scale_b and case.scale_a != case.scale_b:
        return out(
            "excluded",
            "A and B carry different scale modes: two scales must be of one format "
            "(rocblaslt_epilogue_valid_args)",
            _where("matmul"),
        )
    wanted = need(case)
    formats = [modes()[s]["format"] if s else None for s in case[2:4]]
    encoding = API["fp8_encoding"]
    if (
        any(f in API["block_scaling"] for f in formats)
        and any(arch.startswith(name) for name in encoding["block_scaled"])
        and any(hip_types().get(char) in encoding["inputs"] for char in types)
    ):
        return out(
            "excluded",
            f"a FNUZ fp8 input with a block scale is refused on {arch} with "
            f"rocblaslt_status_{encoding['status']} (validateFp8InputEncoding)",
            _where("host"),
        )
    route = API["rocroller"]
    reason = (
        "no rule ties a 4- or 6-bit input to a block scale mode: the type map names it and the "
        "scale-mode switch leaves the MX block 0"
        if plain(case) and narrow(row["key"])
        else "accepted; the TensileLite library lookup answers it"
    )
    if any(name in arch for name in route["never"]) or not any(
        f in API["block_scaling"] for f in formats
    ):
        return out("pass", reason, _where("host"), backend="tensilelite", need=wanted)
    pre = [f for f in API["needs"] if API["needs"][f] == "PreSwizzled"]
    hip = [hip_types()[char] for char in types]
    if all(f in pre for f in formats) and any(hip == [t, t] for t in route["tensilelite_pairs"]):
        return out("pass", reason, _where("host"), backend="tensilelite", need=wanted)
    served = any(name in arch for name in route["block_scaled"])
    return out(
        "conditional",
        "by default hipBLASLt answers this request from rocRoller, not from a TensileLite "
        "library (useRocRoller)"
        + ("" if served else f", and rocRoller has no block-scaled kernel for {arch}")
        + "; a library is consulted only with HIPBLASLT_USE_ROCROLLER=0",
        _where("host"),
        backend="rocroller",
        need=wanted,
    )


# --- stages 2 and 3: generation and assembly -------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """A requirement the generator (or the assembler) states for a probe kernel, and the
    parameters that meet it."""

    name: str
    trigger: str  # the refusal that states the requirement
    repairs: tuple  # each way to meet it, parameters or a function of the trigger's match
    source: str  # the generator file, under tensilelite/tensilelite
    quotes: tuple  # its words there, the requirement first (pinned by the tests)


RULES = (
    Rule(
        "subtile",
        r"MX requires UseSubtileImpl",
        ({"UseSubtileImpl": True},),
        "SolutionStructs/Solution.py",
        ("MX requires UseSubtileImpl",),
    ),
    Rule(
        # The subtile writer selects the scaled f8f6f4 instruction for 4-bit operands.
        "subtile-instruction",
        r"invalid instruction: v_mfma_f32_\d+x\d+x\d+_f4\b",
        ({"UseSubtileImpl": True},),
        "Components/Subtile/Kernel.py",
        ("return InstType.INST_F4",),
    ),
    Rule(
        "no-split",
        r"UseSubtileImpl=1 without persistence requires GlobalSplitU=1",
        ({"GlobalSplitU": 1},),
        "SolutionStructs/Solution.py",
        ("UseSubtileImpl=1 without persistence requires GlobalSplitU=1",),
    ),
    Rule(
        "tdm",
        r"MXScaleFormat=InMemorySwizzle requires MXLoadInst=TDM",
        ({"TDMInst": 3},),
        "SolutionStructs/Solution.py",
        ("MXScaleFormat=InMemorySwizzle requires MXLoadInst=TDM ",),
    ),
    Rule(
        "lds-transpose",
        r"TileMajor[AB] with TDM requires LDSTrInst=True",
        ({"LDSTrInst": True},),
        "SolutionStructs/Solution.py",
        ("TileMajor%s with TDM requires LDSTrInst=True",),
    ),
    Rule(
        "lds-buffer",
        r"LDSTrInst implementation does not support 1LDSBuffer=0",
        ({"1LDSBuffer": 1},),
        "SolutionStructs/Solution.py",
        ("Current LDSTrInst implementation does not support 1LDSBuffer=0",),
    ),
    Rule(
        "pointer-swap",
        r"LDSTrInst \+ ExpandPointerSwap not supported",
        ({"ExpandPointerSwap": False},),
        "SolutionStructs/Solution.py",
        ("LDSTrInst + ExpandPointerSwap not supported",),
    ),
    Rule(
        # A swizzled operand is read through DirectToVgpr, by the subtile writer or by the TDM.
        "swizzle",
        r"Tensor ([AB]) swizzling requires DirectToVgpr[AB]",
        (
            lambda found: {f"DirectToVgpr{found[1]}": True},
            {"UseSubtileImpl": True},
            {"TDMInst": 3},
        ),
        "SolutionStructs/Solution.py",
        (
            "swizzling requires DirectToVgpr",
            "The subtile global-read emitter walks the swizzled A layout itself",
            "swizzled-TDM stages A through LDS via tensor_load_to_lds instead",
        ),
    ),
    Rule(
        "narrow-lds-transpose",
        r"FP4 requires LDSTrInst == True",
        ({"LDSTrInst": True},),
        "SolutionStructs/Solution.py",
        ("Currently FP4 requires LDSTrInst == True for UnrolledMajorLDSA == False",),
    ),
    Rule(
        "lds-pad",
        r"TDM requires LdsBlockSizePerPad([AB]) != 0 when LdsPad[AB] != 0",
        (lambda found: {f"LdsPad{found[1]}": 0},),
        "SolutionStructs/Solution.py",
        ("TDM requires LdsBlockSizePerPad",),
    ),
    Rule(
        "transposed-read-width",
        r"requires lrvw[AB] == (\d+) for",
        (lambda found: {"LocalReadVectorWidth": int(found[1])},),
        "SolutionStructs/Solution.py",
        ("requires lrvwA == {maxLRVWA} for datatype",),
    ),
    Rule(
        "local-read-width",
        r"LocalReadVectorWidth < MIInputPerThread (\d+)",
        (lambda found: {"LocalReadVectorWidth": int(found[1])},),
        "SolutionStructs/Solution.py",
        ("LocalReadVectorWidth < MIInputPerThread %d",),
    ),
    Rule(
        "scale-read-width",
        r"M-major MX-scale local read for ([AB]) requires VectorWidth[AB] >= "
        r"MatrixInstK // MXBlock[AB] \((\d+)\)",
        (lambda found: {f"VectorWidth{found[1]}": int(found[2])},),
        "SolutionStructs/Solution.py",
        ("M-major MX-scale local read for {tc} requires ",),
    ),
    Rule(
        "read-width",
        r"MatrixInst[MN] (\d+) % GlobalReadVectorWidth([AB]) \d+ must be 0",
        (lambda found: {f"GlobalReadVectorWidth{found[2]}": int(found[1])},),
        "SolutionStructs/Solution.py",
        ("GlobalReadVectorWidthB %u must be 0",),
    ),
)
# The kernel writers a probe starts from, which are TensileLite's main one, its subtile one and
# loads through the TDM. A refusal closes only the writer it came from.
PATHS = (
    ("main", {}),
    ("subtile", {"UseSubtileImpl": True}),
    ("tdm", {"TDMInst": 3}),
)

# Refusals that hold for every probe kernel of the writer they came from, as
# (pattern, kind, generator file, its words there). With ``custom`` the generator says only a
# handwritten custom kernel implements it, with ``writer`` the kernel writer has no code for
# the operands, ``rule`` is a stated limit and ``instruction`` a stated limit of one matrix
# instruction.
REFUSALS = (
    (
        r"UseSubtileImpl=1 requires MatrixInst 16x16",
        "instruction",
        "SolutionStructs/Solution.py",
        "UseSubtileImpl=1 requires MatrixInst 16x16",
    ),
    (
        r"HostPreSwizzle128x4 is only implemented by handwritten",
        "custom",
        "SolutionStructs/Validators/MXScaleFormat.py",
        "MXScaleFormat=HostPreSwizzle128x4 is only implemented by handwritten ",
    ),
    (
        r"Unsupported data types for MFMA instruction",
        "writer",
        "Components/Subtile/Kernel.py",
        "Unsupported data types for MFMA instruction",
    ),
    (
        r"Could not find valid memory instruction for operation=\w+, width=",
        "writer",
        "KernelWriterAssembly.py",
        "Could not find valid memory instruction for operation=%s, width=%f",
    ),
    (
        r"Compoment \w+ Not Found",
        "writer",
        "KernelWriterAssembly.py",
        "Compoment lraTileAssignment Not Found",
    ),
    (
        r"localReadMX: unsupported MX-scale local read",
        "writer",
        "Components/LocalRead.py",
        "localReadMX: unsupported MX-scale local read for tc=%s ",
    ),
    (
        r"unsupport mx block \d+",
        "writer",
        "KernelWriterAssembly.py",
        "unsupport mx block {block}",
    ),
    (
        r"LocalReadVectorWidth[AB] \d+ is less than MIInput",
        "writer",
        "SolutionStructs/Validators/LocalReadPrefetch.py",
        "is less than MIInput",
    ),
    (
        r"UseSubtileImpl=1 fp6 requires both operands 6-bit",
        "rule",
        "SolutionStructs/Solution.py",
        "UseSubtileImpl=1 fp6 requires both operands 6-bit",
    ),
    (
        r"UseSubtileImpl=1 fp6 does not support SwizzleTensor",
        "rule",
        "SolutionStructs/Solution.py",
        "UseSubtileImpl=1 fp6 does not support SwizzleTensor",
    ),
    (
        r"No TLU=1 subtile geometry for dtype",
        "rule",
        "SolutionStructs/Solution.py",
        "No TLU=1 subtile geometry for dtype",
    ),
    (
        r"UseSubtileImpl=1 TLU=1 is not implemented for dtype",
        "rule",
        "SolutionStructs/Solution.py",
        "UseSubtileImpl=1 TLU=1 is not implemented for dtype",
    ),
    (
        r"fp8 LR offsets are not wired for mixed TLU layouts",
        "rule",
        "Components/Subtile/SubtileLREmit.py",
        "fp8 LR offsets are not wired for mixed TLU layouts",
    ),
    (
        r"128 and 2D MX scales require WMMA_V3",
        "rule",
        "SolutionStructs/Solution.py",
        "128 and 2D MX scales require WMMA_V3",
    ),
    (
        r"Invalid MX scale-format combination",
        "rule",
        "SolutionStructs/Validators/MXScaleFormat.py",
        "Invalid MX scale-format combination %s: %s; ",
    ),
    (
        r"MX scales on one tensor only",
        "rule",
        "SolutionStructs/Solution.py",
        "MX scales on one tensor only (MXBlockA=%d, MXBlockB=%d)",
    ),
    (
        r"MXScaleFormat=HostPreSwizzle is only implemented on the",
        "rule",
        "SolutionStructs/Solution.py",
        "MXScaleFormat=HostPreSwizzle is only implemented on the",
    ),
    (
        r"MXScaleFormat=HostPreSwizzle requires MXLoadInst=BufferLoad",
        "rule",
        "SolutionStructs/Solution.py",
        "MXScaleFormat=HostPreSwizzle requires MXLoadInst=BufferLoad",
    ),
    (
        r"MXLoadInst=TDM currently always produces MXScaleFormat=InMemorySwizzle",
        "rule",
        "SolutionStructs/Solution.py",
        "MXLoadInst=TDM currently always produces MXScaleFormat=InMemorySwizzle ",
    ),
    (
        r"MXScaleFormat=NoSwizzle is not implemented for UseSubtileImpl=1",
        "rule",
        "SolutionStructs/Solution.py",
        "MXScaleFormat=NoSwizzle is not implemented for UseSubtileImpl=1 ",
    ),
    (
        r"MXScaleFormat=NoSwizzle is not supported on",
        "rule",
        "SolutionStructs/Solution.py",
        "MXScaleFormat=NoSwizzle is not supported on",
    ),
    (
        r"MXScaleFormat=\w+ requires archCaps.HasMXScaleSwizzle",
        "rule",
        "SolutionStructs/Solution.py",
        "MXScaleFormat=%s requires archCaps.HasMXScaleSwizzle",
    ),
    (
        r"MXLoadInst=TDM requires asmCaps.HasTDM",
        "rule",
        "SolutionStructs/Solution.py",
        "MXLoadInst=TDM requires asmCaps.HasTDM",
    ),
    (
        r"This arch does not support TDM",
        "rule",
        "SolutionStructs/Solution.py",
        "This arch does not support TDM",
    ),
    (
        r"Tensor [AB] swizzling supports",
        "rule",
        "SolutionStructs/Solution.py",
        "Tensor A swizzling supports TN or TT only",
    ),
    (
        r"SwizzleTensor[AB] with TDM (supports|requires|does not support)",
        "rule",
        "SolutionStructs/Solution.py",
        "with TDM supports TN only",
    ),
    (
        r"SwizzleTensor with UseSubtileImpl is validated on",
        "rule",
        "SolutionStructs/Solution.py",
        "SwizzleTensor with UseSubtileImpl is validated on",
    ),
    (
        r"no DirectToVgpr support for this input data type",
        "rule",
        "SolutionStructs/Solution.py",
        "no DirectToVgpr support for this input data type",
    ),
    (
        r"expecting MFMA for MX datatypes",
        "rule",
        "SolutionStructs/Solution.py",
        "expecting MFMA for MX datatypes",
    ),
)
KINDS = {
    "custom": "TensileLite generates no kernel for it: only a handwritten custom kernel "
    "implements it",
    "writer": "TensileLite's kernel writer has no code for these operands",
    "rule": "TensileLite's rule",
    "persisting": "TensileLite's rule, still refused once the parameter it asks for is set",
    "instruction": "TensileLite's rule for the matrix instruction",
    "table": "TensileLite's instruction tables",
    "isa": "the assembler rejects the matrix instruction itself",
    "capability": "the architecture cannot compute these types",
}
# The assembler refusing the operand formats written for the matrix instruction.
_ASSEMBLER_REFUSAL = re.compile(r"^invalid operand for instruction: v_(s?mfma|s?wmma)")
# Kinds that hold for every probe kernel of a writer, so no other kernel of it is tried.
_CLOSING = ("custom", "writer", "rule", "instruction", "table")
_REPAIR_LIMIT = 24  # derivations spent meeting the requirements of one probe kernel


@functools.lru_cache(maxsize=None)
def _generator_line(source, quote):
    """``file:line`` of ``quote`` in the generator, or the file when it moved."""
    import tensilelite

    path = Path(tensilelite.__file__).resolve().parent / source
    try:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if quote in line:
                return f"{source}:{number}"
    except OSError:
        pass
    return source


def _classify(text):
    """``(kind, source)`` of a refusal ``REFUSALS``, the tables or the assembler explain, else
    (None, None)."""
    if coverage._TABLE_REFUSAL.search(text):
        return "table", "SolutionStructs/Validators/MatrixInstruction.py"
    if coverage._ISA_REFUSAL.search(text) or _ASSEMBLER_REFUSAL.search(text):
        return "isa", "the ROCm assembler"
    for pattern, kind, source, quote in REFUSALS:
        if re.search(pattern, text):
            return kind, _generator_line(source, quote)
    return None, None


def _short(reason):
    text = str(reason).replace("codegen: ", "", 1).split(": {")[0]
    return re.sub(r",? kernel=\S+", "", text).strip()[:300]


def _genomes(shape):
    """Small kernels of one instruction, by wave tile, depth in units of its K, and prefetch."""
    depth = max(32, shape[2])
    return [
        dict(wt0=t, wt1=t, wg0=2, wg1=2, du=d * depth, pgr=p, lds1=0, sk=0)
        for t, d, p in ((4, 2, 1), (2, 1, 2), (2, 2, 2), (4, 1, 2), (2, 2, 1), (1, 2, 1), (1, 1, 2))
    ]


def _pinned(pins):
    return ", ".join(f"{name}={value}" for name, value in pins.items()) or "no parameter"


def _describe(genome):
    return (
        f"wave tile {genome['wt0']}x{genome['wt1']}, wave group {genome['wg0']}x{genome['wg1']}, "
        f"DepthU {genome['du']}, PrefetchGlobalRead {genome['pgr']}"
    )


def _repairs(reasons, pins):
    """The parameter sets that meet a requirement ``reasons`` state and ``pins`` do not, with
    the rule of each."""
    out = []
    for rule in RULES:
        for hit in filter(None, (re.search(rule.trigger, reason) for reason in reasons)):
            for repair in rule.repairs:
                wanted = repair(hit) if callable(repair) else repair
                unmet = any(pins.get(name) != value for name, value in wanted.items())
                if unmet and (rule, wanted) not in out:
                    out.append((rule, wanted))
    return out


def _met(reasons, pins):
    """``(kind, source, refusal)`` of a requirement the generator repeats although ``pins``
    hold every parameter a rule asks for it, else None."""
    for rule in RULES:
        for reason in reasons:
            if re.search(rule.trigger, reason) and not _repairs([reason], pins):
                source = _generator_line(rule.source, rule.quotes[0])
                return "persisting", source, f"{reason} (still refused with {_pinned(pins)})"
    return None


def _derive(oracle, shape, genome, start, record):
    """Derive one probe kernel, meeting each requirement the generator or the assembler states
    in every way ``RULES`` knows.

    Returns ``(found, ends)``, the kernel that assembled or how each line of repairs ended.
    """
    from . import synth

    stack, seen, ends = [(dict(start), ())], set(), []
    while stack and len(seen) < _REPAIR_LIMIT:
        pins, applied = stack.pop()
        key = json.dumps(pins, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        certificate = oracle.derive(dict(synth.mi_params(genome, shape), **pins))
        at, reasons = "generator", [_short(r) for r in certificate.reasons]
        if certificate.legal:
            why = oracle.assembles(certificate)
            at, reasons = "assembler", [why] if why else []
        record(dict(at=at, rules=list(applied), pins=dict(pins), refusals=reasons))
        if not reasons:
            return dict(certificate=certificate, pins=pins, rules=list(applied)), ends
        repairs = _repairs(reasons, pins)
        # The stack is last in, first out, so pushing in reverse tries the first way first.
        for rule, wanted in reversed(repairs):
            stack.append((dict(pins, **wanted), applied + (rule.name,)))
        if not repairs:
            kinds = [(_classify(r), r) for r in reasons] or [
                ((None, None), "refused without a reason")
            ]
            (kind, source), refusal = next((k for k in kinds if k[0][0]), kinds[0])
            if kind is None:
                kind, source, refusal = _met(reasons, pins) or (kind, source, refusal)
            ends.append(dict(at=at, kind=kind, source=source, refusal=refusal))
    if stack or not ends:
        why = (
            "the repair limit was reached"
            if stack
            else "every repair led to a kernel already tried"
        )
        ends.append(dict(at="generator", kind=None, source=None, refusal=why))
    return None, ends


def _search(oracle, shapes, formats):
    """Find a kernel the generator derives and the assembler accepts, and keep all it tried.

    Each scale format and instruction is tried from every kernel writer (``PATHS``). A writer
    is closed by a refusal that holds for all its kernels (``_CLOSING``), or by two probe
    kernels that end only on the assembler's refusal of the instruction or on requirements
    that persist once met; otherwise it stays unexplained. Returns ``found`` (None without a
    kernel), ``generated`` (whether any kernel was derived), ``attempts`` and ``closed``.
    """
    attempts, closed, generated = [], [], False
    for fmt in formats:
        for shape in shapes:
            for name, path in PATHS:
                held, open_ends, agreed = None, [], 0
                for genome in _genomes(shape):

                    def record(attempt, genome=genome):
                        kernel = _describe(genome)
                        attempts.append(
                            dict(format=fmt, instruction=shape, kernel=kernel, **attempt)
                        )

                    start = dict(path, **({"MXScaleFormat": fmt} if fmt else {}))
                    found, ends = _derive(oracle, shape, genome, start, record)
                    generated = (
                        generated or bool(found) or any(e["at"] == "assembler" for e in ends)
                    )
                    if found:
                        found.update(instruction=shape, genome=genome, format=fmt)
                        return dict(found=found, generated=True, attempts=attempts)
                    if any(end["kind"] is None for end in ends):
                        open_ends = open_ends or [e for e in ends if e["kind"] is None]
                        continue
                    held = ends
                    agreed += 1
                    if all(end["kind"] in _CLOSING for end in ends) or agreed > 1:
                        break
                # Unexplained unless a refusal closed the writer or two kernels agreed.
                explained = held and (agreed > 1 or all(e["kind"] in _CLOSING for e in held))
                for end in held if explained else open_ends or held or []:
                    kind = end["kind"] if explained else None
                    closed.append(dict(end, kind=kind, format=fmt, instruction=shape, writer=name))
    return dict(found=None, generated=generated, attempts=attempts, closed=closed)


def _root_cause(closed):
    """``(status, kind, reason, source)`` of a search that found no kernel, taken from the
    searches that reached the assembler if any did, else from all."""
    closed = [c for c in closed if c["at"] == "assembler"] or closed
    unknown = [c for c in closed if c["kind"] is None]
    if unknown or not closed:
        first = (
            unknown[0]
            if unknown
            else dict(format=None, instruction=None, writer="no", refusal="nothing was tried")
        )
        return (
            "unexplained",
            None,
            f"no kernel in {len(closed)} searches (scale format, instruction, kernel writer), "
            f"and nothing explains {len(unknown)} of them; {first['format'] or 'no MX'} "
            f"{first['instruction']} ({first['writer']} writer): {first['refusal']}",
            None,
        )
    order = dict(custom=0, writer=1, rule=2, persisting=3, isa=4, instruction=5, table=6)
    ranked = sorted(closed, key=lambda c: order[c["kind"]])
    seen = list(dict.fromkeys((c["format"], c["refusal"]) for c in ranked))
    # The first four, and every requirement that persists once met. That one is the limit of
    # a writer whose other rules the search met, so it is never among the "more".
    persisting = {(c["format"], c["refusal"]) for c in ranked if c["kind"] == "persisting"}
    shown = [entry for at, entry in enumerate(seen) if at < 4 or entry in persisting]
    text = "; ".join(f"{fmt + ': ' if fmt else ''}{refusal}" for fmt, refusal in shown)
    more = f" (and {len(seen) - len(shown)} more)" if len(seen) > len(shown) else ""
    first = ranked[0]
    return "excluded", first["kind"], f"{KINDS[first['kind']]}: {text}{more}", first["source"]


_SCALED = {}


def _unscaled(arch, row, blocks, oracle):
    """``(refused, attempts)``, the instructions of the tables whose scaled form (for an MX
    block of each of ``blocks``) the target's assembler does not have, with its words, and
    the lookups as attempts.

    An instruction TensileLite cannot name is not refused, because that is no answer of the
    assembler. ``oracle`` makes an oracle.
    """
    key = (arch, tuple(row["key"]), blocks)
    if key not in _SCALED:
        refused, attempts = {}, []
        for shape in coverage.mi_shapes(row["fields"]):
            for block in blocks:
                mnemonic, why = oracle().instruction(shape, mx_block=block)
                attempts.append(
                    dict(
                        instruction=shape,
                        kernel=f"the scaled instruction of an MX block of {block}"
                        + (f" ({mnemonic})" if mnemonic else ""),
                        at="assembler" if mnemonic else "generator",
                        refusals=[why] if why else [],
                    )
                )
                if mnemonic and why:
                    refused[str(shape)] = f"{why}: {mnemonic}"
                    break
        _SCALED[key] = (refused, attempts)
    return _SCALED[key]


_LIVE = {}


def _live_shapes(arch, oracle, key, shapes):
    """``(live, refused, attempts)``, the instructions TensileLite's tables allow for these
    MAC types and MX operands, its words for the first one they do not, and the probes."""
    if key not in _LIVE:
        from . import synth

        live, refused, attempts = [], None, []
        for shape, certificate in zip(
            shapes, oracle.derive_many([synth.mi_probe(shape) for shape in shapes])
        ):
            table = [r for r in map(str, certificate.reasons) if coverage._TABLE_REFUSAL.search(r)]
            if table:
                refused = refused or f"{shape}: {_short(table[0])}"
                attempts.append(
                    dict(
                        instruction=shape,
                        kernel=_describe(synth.mi_probe_genome(shape)),
                        at="generator",
                        refusals=[_short(table[0])],
                    )
                )
            else:
                live.append(shape)
        _LIVE[key] = (live, refused, attempts)
    return _LIVE[key]


def _lattice(state):
    return {
        axis: int(state.get(name) or 1)
        for axis, name in (
            ("m", "AssertFree0ElementMultiple"),
            ("n", "AssertFree1ElementMultiple"),
            ("k", "AssertSummationElementMultiple"),
        )
    }


def snap(shapes, lattice, seen):
    """``shapes`` moved onto ``lattice`` (the element multiples every kernel of the variant
    asserts); a moved size that lands on a size of ``seen`` or of this list is dropped."""
    out = []
    for shape in shapes:
        moved = {
            axis: max(step, round(shape[axis] / step) * step) for axis, step in lattice.items()
        }
        fresh = dict(shape, **moved)
        key = (fresh["m"], fresh["n"], fresh["k"], fresh.get("batch", 1))
        if key in seen and any(fresh[axis] != shape[axis] for axis in lattice):
            continue
        seen.add(key)
        out.append(fresh)
    return out


# --- stages 4 to 7 ---------------------------------------------------------------------------

_NATIVE = {}


def represented(arch, logic_type):
    """``(ok, evidence)``, whether the scorer build takes the operand types of a problem type
    and the MX block sizes the runtime gives the ranking for it (``scoring.ranking_blocks``)
    as its inputs, by its own report (``scoring.capability``).

    A build without that report cannot show what it reads, so an MX problem type is not
    represented there; an unscaled one has no block to show.
    """
    from . import scoring

    blocks = {name: int(logic_type.get(name) or 0) for name in ("MXBlockA", "MXBlockB")}
    capability = getattr(scoring, "capability", None)
    if capability is None:
        if not any(blocks.values()):
            return True, None
        return False, {
            "reason": "this scorer build does not report which inputs it reads "
            "(no scoring.capability), so nothing shows that it takes the MX block sizes"
        }
    report = capability(arch, logic_type)
    evidence = {key: report.get(key) for key in ("status", "reason", "types", "mx")}
    if report.get("status") != "scoreable":
        return False, dict(evidence, reason=f"the scorer's own report: {report.get('reason')}")
    listed = report.get("mx") or {}
    # A report names what the ranking is given ``ranking_inputs`` or ``scorer_inputs``.
    inputs = listed.get("ranking_inputs") or listed.get("scorer_inputs") or {}
    carried = {
        "MXBlockA": inputs.get("a_mx_block_size", 0),
        "MXBlockB": inputs.get("b_mx_block_size", 0),
    }
    given = scoring.ranking_blocks(logic_type)
    if carried != given:
        return False, dict(
            evidence, reason=f"the scorer's inputs carry MX blocks {carried}, not {given}"
        )
    return True, evidence


def _scoring(arch, case, oracle, found, plan_):
    """Whether the scorer build ranks the kernel, takes the case's operands and blocks, and
    synthesis starts from it, with a probe at every step."""
    from .. import models
    from . import oracle as oracle_module
    from . import scoring, synth

    if arch not in _NATIVE:
        _NATIVE[arch] = coverage._SCORER.get(arch) or scoring.probe_native(arch=arch)
    native = _NATIVE[arch]
    if not native["available"]:
        return dict(status="blocked", reason=f"origami-score cannot rank: {native['detail']}")
    try:
        models.hardware(arch, None, None)
    except Exception as error:  # noqa: BLE001 - the profile table's own refusal
        return dict(status="blocked", reason=f"no device profile for {arch}: {error}"[:300])
    logic_type = oracle_module.logic(arch, oracle, [])[0]["ProblemType"]
    state = {**found["certificate"].state, "CUCount": None, "SolutionIndex": 0}
    stored = scoring.runtime_fields(state)

    def rank(problem_type):
        try:
            answer = scoring.RuntimeScorer(arch, problem_type).probe(stored, REFERENCE_SIZE)
        except Exception as error:  # noqa: BLE001 - the binding refusing its inputs
            answer = {"status": "error", "detail": f"{type(error).__name__}: {error}"[:200]}
        return {key: answer.get(key) for key in ("status", "mi_known", "detail", "us")}

    probe = rank(logic_type)
    if not (probe["status"] == "ok" and probe["mi_known"]):
        return dict(
            status="blocked",
            reason="the scorer binding cannot score the kernel: rank_latency returned "
            f"{probe} for {found['instruction']} at {REFERENCE_SIZE}",
            probe=probe,
        )
    ok, evidence = represented(arch, logic_type)
    if not ok:
        unscaled = rank({**logic_type, "MXBlockA": 0, "MXBlockB": 0})
        return dict(
            status="blocked",
            reason=f"{evidence['reason']}; rank_latency returns {probe['us']} us with the MX "
            f"blocks and {unscaled['us']} us without them",
            probe=probe,
            probe_without_blocks=unscaled,
            capability=evidence,
        )
    try:
        synthesis = synth.Synthesis(
            arch, case.label, case.layout, progress=lambda _m: None, mx=plan_
        )
        seeding = synthesis.choose_mode()
    except oracle_module.ToolError as error:
        return dict(status="error", reason=f"toolchain: {error}"[:300], probe=probe)
    except Exception as error:  # noqa: BLE001 - Kintsugi's own limit on a legal kernel
        return dict(
            status="blocked",
            reason=f"synthesis cannot start: {type(error).__name__}: {error}"[:300],
            probe=probe,
        )
    if synthesis.mode != "mi":
        return dict(
            status="blocked",
            reason="synthesis found no kernel it can score: " + "; ".join(seeding["refused"])[:300],
            probe=probe,
        )
    return dict(
        status="pass",
        reason="",
        probe=probe,
        capability=evidence,
        details=dict(
            problem_type=synthesis.oracle.problem_name,
            epilogue=synthesis.epilogue,
            notes=synthesis.notes,
            kernel_family=seeding,
        ),
    )


def _written(arch, case, oracle, found):
    """Loader and publication verdicts of a one-kernel library of the case."""
    from .. import library as advisor_library
    from . import oracle as oracle_module

    logic, _ = oracle_module.logic(arch, oracle, [found["certificate"]])
    data = advisor_library.render(logic, "Kintsugi MX stage probe: one kernel, not a library.")
    with tempfile.TemporaryDirectory(prefix="kintsugi-mx-") as scratch:
        path = Path(scratch).resolve() / f"{arch}_{oracle.problem_name}.yaml"
        path.write_bytes(data.encode("utf-8"))
        loaded = advisor_library.validate(path, None, None)
        gate = artifact_problem(arch, case, path, path.parent)
    if loaded["status"] == "accepted":
        loader = dict(status="pass", reason="")
    else:
        why = loaded.get("detail") or loaded.get("reason") or loaded.get("refused") or loaded
        loader = dict(
            status="fail", reason=f"TensileLite's loader: {loaded['status']}: {why}"[:300]
        )
    publication = (
        dict(status="pass", reason="")
        if gate is None
        else dict(status="fail", reason=f"the artifact gate: {gate}"[:300])
    )
    return loader, publication


def bench_blockers(case):
    """Why hipblaslt-bench cannot make the request of ``case`` (empty if it can), from the
    client's own argument checks."""
    checks = API["bench_checks"]
    a, b, d, c = coverage.candidates()[case.label]["key"][:4]
    hip, names = hip_types(), API["bench_types"]
    out = []
    scaled = [modes()[s]["format"] for s in case[2:4] if s]
    for side, char, scale in zip("AB", (a, b), case[2:4]):
        if not scale:
            continue
        fmt = modes()[scale]["format"]
        if fmt not in API["bench"]:
            out.append(f"the bench has no --scale{side} value for {scale}")
        if fmt in checks["block_scaling"] and hip[char] not in checks["block_inputs"]:
            out.append(f"the bench refuses a block scale on a {names[hip[char]]} {side}")
    if any(fmt in checks["block_scaling"] for fmt in scaled):
        if hip[d] not in checks["block_outputs"]:
            out.append(f"the bench refuses a block scale with a {names[hip[d]]} output")
        if c != "S":
            out.append("the bench refuses a block scale unless the compute type is f32")
    for side, char, store in zip("AB", (a, b), case[4:6]):
        if store == COLUMN:
            continue
        allowed = any(
            names[hip[a if field == "a_type" else b]] == name
            for field, name in checks["swizzle"][side]
        )
        if case.layout != "TN" or not allowed:
            out.append(f"the bench refuses --swizzle{side} for this layout and these types")
        elif hip[char] not in checks["swizzle_applied"]:
            out.append(
                f"the bench drops --swizzle{side} for {names[hip[char]]} "
                "(isSwizzleSupported does not list the type)"
            )
    return out


def request(case):
    """The hipBLASLt request of ``case``, what a client sets on the matmul descriptor and the
    matrix layouts."""
    a, b, d = coverage.candidates()[case.label]["key"][:3]
    hip = hip_types()
    out = {"a_type": hip[a], "b_type": hip[b], "d_type": hip[d]}
    for side, char, op, scale, store in zip("ab", (a, b), case.layout, case[2:4], case[4:6]):
        out[f"op_{side}"] = "HIPBLAS_OP_N" if op == "N" else "HIPBLAS_OP_T"
        if scale:
            out[f"{side}_scale_mode"] = ENUM + scale
        if store != COLUMN:
            order = API["swizzle_order"].get(hip[char])
            out[f"{side}_order"] = (
                f"HIPBLASLT_ORDER_{order}" if order else "any swizzled hipblasLtOrder_t"
            )
    return out


def launch_command(case, lattice=None):
    """hipblaslt-bench's problem arguments of a case, from its argument table."""
    a, b, d, c = coverage.candidates()[case.label]["key"][:4]
    names = {char: API["bench_types"].get(hip) for char, hip in hip_types().items()}
    size = {axis: REFERENCE_SIZE[axis] for axis in "mnk"}
    size.update({axis: max(size[axis], step) for axis, step in (lattice or {}).items()})
    command = ["hipblaslt-bench", "-m", size["m"], "-n", size["n"], "-k", size["k"]]
    command += ["--transA", case.layout[0], "--transB", case.layout[1]]
    command += ["--a_type", names[a], "--b_type", names[b], "--c_type", names[d]]
    command += ["--d_type", names[d], "--compute_type", names[c]]
    for side, scale, store in zip("AB", case[2:4], case[4:6]):
        if scale:
            command += [f"--scale{side}", API["bench"][modes()[scale]["format"]]]
        if store != COLUMN:
            command += [f"--swizzle{side}", "true"]
    return " ".join(str(part) for part in command)


def _launch(case, api_verdict, lattice):
    blocked = bench_blockers(case)
    return dict(
        status="not_run",
        reason="a GPU stage: nothing on the CPU shows that hipBLASLt launches a kernel of the "
        "case's library",
        backend="HIPBLASLT_USE_ROCROLLER=0" if api_verdict.get("backend") == "rocroller" else None,
        command=None if blocked else launch_command(case, lattice),
        blocked=blocked,
        request=request(case),
        establishes="with the job's frozen library of the case in the device library, the "
        "request launches a solution whose UID is one of that library's; hipblaslt-bench makes "
        "the request where it can (command), any other client sets the request's attributes; "
        "the timing options are those of the job's evaluation plan",
    )


# --- the verdict of a case -------------------------------------------------------------------

_SKIPPED = dict(status="skipped", reason="an earlier stage did not pass")
_LIBRARY = {}


def _stages(arch, case, api_verdict):
    """Generation to launch of a case the API accepts.

    A finished result is kept per problem type and need; one with a tool failure is not.
    """
    fields, wanted = problem(case), api_verdict["need"]
    key = (arch, case.label, case.layout, json.dumps(fields, sort_keys=True), wanted)
    if key not in _LIBRARY:
        stages = _probe(arch, case, api_verdict, fields, wanted)
        if any(stage["status"] == "error" for stage in stages.values()):
            return stages
        _LIBRARY[key] = stages
    return _LIBRARY[key]


def _probe(arch, case, api_verdict, fields, wanted):
    from . import oracle as oracle_module

    stages = dict.fromkeys(CPU_STAGES, _SKIPPED)
    stages["launch"] = dict(_SKIPPED)
    row = coverage.candidates()[case.label]
    capability = coverage._rule(arch, row)
    if capability:  # the target cannot compute the types at all, so there is nothing to derive
        stages["generation"] = dict(
            status="excluded", kind="capability", reason=capability, source=None, attempts=[]
        )
        return stages
    ptype = oracle_module.problem_type(case.label, case.layout, False)
    ptype.update(fields)
    formats = [f for f in API["layouts"][wanted] if f in scale_formats()] or [None]
    mx_sides = tuple(bool(fields.get(f"MXBlock{side}")) for side in "AB")
    blocks = tuple(sorted({fields[f"MXBlock{s}"] for s in "AB" if fields.get(f"MXBlock{s}")}))
    attempts = []

    @functools.lru_cache(maxsize=1)
    def make():
        return oracle_module.Oracle(arch, ptype, toolchain=oracle_module.toolchain(arch))

    try:
        shapes = coverage.mi_shapes(row["fields"])
        refused, tried = _unscaled(arch, row, blocks, make) if blocks else ({}, [])
        attempts += tried
        shapes = [shape for shape in shapes if str(shape) not in refused]
        if not shapes:
            # No scaled matrix instruction on the target, so no kernel can be derived.
            stages["generation"] = dict(
                _SKIPPED, reason="no scaled matrix instruction: see assembly", attempts=attempts
            )
            stages["assembly"] = dict(
                status="excluded",
                kind="isa",
                reason=f"{KINDS['isa']}: " + "; ".join(list(dict.fromkeys(refused.values()))[:3]),
                source="the ROCm assembler",
            )
            return stages
        oracle = make()
        memo = (arch, *row["key"][:2], blocks)
        shapes, table, tried = _live_shapes(arch, oracle, memo, shapes)
        attempts += tried
        if not shapes:
            quote = "Invalid MFMA configuration" if "MFMA" in str(table) else "Invalid WMMA"
            stages["generation"] = dict(
                status="excluded",
                kind="table",
                reason=f"{KINDS['table']} list no matrix instruction for these MAC types on "
                f"{arch}; {table}",
                source=_generator_line("SolutionStructs/Validators/MatrixInstruction.py", quote),
                attempts=attempts,
            )
            return stages
        result = _search(oracle, shapes, formats)
    except oracle_module.ProblemRefused as error:
        stages["generation"] = dict(
            status="excluded",
            kind="rule",
            reason=str(error)[:300],
            source="ProblemType",
            attempts=attempts,
        )
        return stages
    except oracle_module.ToolError as error:
        stages["generation"] = dict(
            status="error", reason=f"toolchain: {error}"[:300], attempts=attempts
        )
        return stages
    found, attempts = result["found"], attempts + result["attempts"]
    if found is None:
        status, kind, reason, source = _root_cause(result["closed"])
        failed = dict(status=status, kind=kind, reason=reason, source=source, attempts=attempts)
        if not result["generated"]:
            stages["generation"] = failed
        else:
            # The generator derived a kernel; what failed is the assembler.
            stages["generation"] = dict(status="pass", reason="", attempts=attempts)
            stages["assembly"] = {k: v for k, v in failed.items() if k != "attempts"}
        return stages
    state = found["certificate"].state
    kernel = {
        "instruction": found["instruction"],
        "scale_format": state.get("MXScaleFormat") if any(mx_sides) else None,
        "rules": [
            {"rule": rule.name, "requires": rule.quotes[0].strip(), "source": rule.source}
            for rule in RULES
            if rule.name in found["rules"]
        ],
        "pins": found["pins"],
        "probe": found["genome"],
        "lattice": _lattice(state),
        "solution": state.get("SolutionNameMin"),
    }
    stages["generation"] = dict(status="pass", reason="", attempts=attempts, kernel=kernel)
    stages["assembly"] = dict(status="pass", reason="")
    stages["scoring"] = _scoring(arch, case, oracle, found, _plan(case, kernel))
    try:
        stages["loader"], stages["publication"] = _written(arch, case, oracle, found)
    except OSError as error:  # the probe file could not be written or read, so no verdict
        failure = dict(status="error", reason=f"the stage probe failed: {error}"[:300])
        stages["loader"] = stages["publication"] = failure
    stages["launch"] = _launch(case, api_verdict, kernel["lattice"])
    return stages


def _plan(case, kernel):
    return {
        "case": case_id(case),
        "base": plain(case),  # the base library of its type, not an MX library
        "problem": problem(case),
        "pins": dict(kernel["pins"]),
        "instruction": list(kernel["instruction"]),
        "probe": dict(kernel["probe"]),
        "lattice": dict(kernel["lattice"]),
    }


# stage status -> the case's status when that stage is the first that did not pass
_CASE_STATUS = {
    "excluded": "excluded",
    "unexplained": "inconclusive",
    "blocked": "gap",
    "fail": "gap",
    "error": "error",
}


def verdict(arch, case):
    """One verdict per stage of ``case`` on ``arch``, and the case's status.

    The status is ``served`` when every CPU stage passes, ``gap`` when a kernel assembles but
    Kintsugi cannot score or publish it, ``excluded`` when the API, the generator's rules or
    tables, or the assembler rule it out, ``inconclusive`` with no kernel and nothing that
    explains it, and ``error`` when a tool failed.
    """
    first = api(arch, case)
    out = {
        "case": case_id(case),
        "type": case.label,
        "layout": case.layout,
        "scale": [case.scale_a, case.scale_b],
        "storage": [case.store_a, case.store_b],
        "problem": problem(case),
    }
    if first["status"] == "excluded":
        stages = {"api": first, **dict.fromkeys(STAGES[1:], _SKIPPED)}
        return dict(out, status="excluded", stage="api", reason=first["reason"], stages=stages)
    stages = {"api": first, **_stages(arch, case, first)}
    if all(stages[name]["status"] == "pass" for name in CPU_STAGES):
        note = first["reason"] if first["status"] == "conditional" else ""
        return dict(out, status="served", stage=None, reason=note, stages=stages)
    failed = [name for name in CPU_STAGES if stages[name]["status"] not in ("pass", "skipped")]
    if not failed:  # a stage that was never evaluated is no pass
        return dict(out, status="error", stage=None, reason="a stage was skipped", stages=stages)
    # The status is that of the first stage that did not pass, or of the first whose probe
    # failed; the reason names each one.
    first = next((name for name in failed if stages[name]["status"] == "error"), failed[0])
    return dict(
        out,
        status=_CASE_STATUS[stages[first]["status"]],
        stage=first,
        reason="; ".join(f"{name}: {stages[name]['reason']}" for name in failed),
        stages=stages,
    )


def plan(arch, case, scored=True):
    """What ``synth.synthesize`` builds the library of ``case`` from, else None.

    A served case has a plan. With ``scored`` false, so has any case whose kernel assembled.
    Synthesis then ranks with whatever the scorer build gives, which the scoring stage has not
    accepted.
    """
    found = verdict(arch, case)
    kernel = found["stages"]["generation"].get("kernel")
    usable = found["status"] == "served" or (not scored and kernel)
    return _plan(case, kernel) if usable and kernel else None


def base_probe(arch, label, layout):
    """The base (unscaled, column-order) verdict of a type with a 4- or 6-bit input, in the
    shape ``coverage.probe`` returns."""
    found = verdict(arch, plain_case(label, layout))
    stages = found["stages"]
    kernel = stages["generation"].get("kernel") or {}
    out = {
        "type": label,
        "layout": layout,
        "key": coverage.candidates()[label]["key"],
        "status": found["status"],
        "served": found["status"] == "served",
        "reason": found["reason"],
        "api": stages["api"]["reason"],
        "stage": found["stage"],
    }
    if kernel:
        out["legal_matrix_instruction"] = kernel["instruction"]
    if found["status"] == "served":
        out.update(stages["scoring"]["details"], ranked_by_origami=True, reason="")
    elif found["status"] == "gap":
        out["reason"] = (
            f"legal on {arch} ({kernel.get('instruction')} assembles), but {found['reason']}"
        )
    elif found["stage"] == "api":
        out["layout_independent"] = True
    return out


# --- the matrix of an architecture ------------------------------------------------------------

_MATRIX = {}


def forget(arch):
    """Drop what this process keeps of the MX probes of ``arch``, that is its cases and what
    the stages of a case keep for every later caller (their keys start with the architecture).
    It is for ``coverage.prepare``, which probes from nothing the process kept, and for after
    a run in which the file-read guard refused a read, since a probe turns the refusal into a
    verdict."""
    _MATRIX.pop(arch, None)
    _NATIVE.pop(arch, None)
    for table in (_SCALED, _LIVE, _LIBRARY):
        for key in [key for key in table if key[0] == arch]:
            table.pop(key, None)


def _label_rows(arch, label):
    """Verdicts of every case of ``label`` the API accepts, and why it refuses the others."""
    rows, refused = [], collections.Counter()
    for case in cases(only=(label,)):
        first = api(arch, case)
        if first["status"] == "excluded":
            refused[first["reason"]] += 1
        else:
            rows.append(verdict(arch, case))
    return rows, dict(refused)


def _pack(rows, refused):
    """Rows with their stage evidence interned, so equal evidence is stored once."""
    table, index, packed = [], {}, []
    for row in rows:
        text = json.dumps(row["stages"], sort_keys=True)
        if text not in index:
            index[text] = len(table)
            table.append(row["stages"])
        packed.append([row["case"], row["status"], row["stage"], row["reason"], index[text]])
    return {"evidence": table, "rows": packed, "api_refused": refused}


def _unpack(record):
    rows = []
    for name, status, stage, reason, where in record["rows"]:
        case = parse_id(name)
        rows.append(
            {
                "case": name,
                "type": case.label,
                "layout": case.layout,
                "scale": [case.scale_a, case.scale_b],
                "storage": [case.store_a, case.store_b],
                "problem": problem(case),
                "status": status,
                "stage": stage,
                "reason": reason,
                "stages": record["evidence"][where],
            }
        )
    return rows, record["api_refused"]


def api_key():
    """What the key of a label's cached rows holds beside the coverage cache's own key, the
    digest of the API tables the cases are listed from."""
    return {"api": hashlib.sha256(API_FILE.read_bytes()).hexdigest()}


def _cache_file(arch, label, settings=None, key=None):
    """``(path, key)`` of a label's cached rows, or (None, None) without a cache or a key.
    ``settings`` is ``coverage._settings()`` as the caller read them, else as they are at the
    call. ``key`` is the full key as the caller computed it for its request, else it is
    computed here."""
    directory = (settings or coverage._settings())[0]
    if key is None and directory is not None:
        key = coverage._cache_key(arch)
        key = None if key is None else dict(key, **api_key())
    if directory is None or key is None:
        return None, None
    name = hashlib.sha256(label.encode()).hexdigest()[:12]
    return coverage._cache_path(directory, f"mx-{name}", arch, key), key


def _digest(rows, refused):
    """sha256 of a label's rows and refusals in the coverage cache's own encoding, where a tuple
    is no list and the keys of every object are in their order."""
    text = json.dumps(coverage._encode([rows, refused]))
    return hashlib.sha256(text.encode()).hexdigest()


def _load(arch, label, settings=None, key=None):
    """A label's cached rows, or None if they are absent, of another key or label, or not the
    rows that were stored (``rows_sha256`` is the digest of the rows as they were probed). A
    process that only reads the cache, and every thread while the cache is prepared, take only
    a prepare step's record; the step holds what it read from then on (``coverage._keep``).
    ``settings`` and ``key`` are as for ``_cache_file``."""
    settings = settings or coverage._settings()
    path, key = _cache_file(arch, label, settings, key)
    if path is None:
        return None
    strict = settings[1] or not coverage.cache_writable()
    found = _read(path, key, label, strict)
    if strict and found is not None:
        coverage._keep(path, _digest(*found))
    return found


def _read(path, key, label, prepared=False):
    """The rows of the record at ``path`` if it is that of ``key`` and ``label`` and every
    case in it is of ``label``, else None. With ``prepared``, only a record that a prepare
    step published is taken (its mark is the digest of the rows, and no row is a tool
    failure), and a record that cannot be read is a miss (``coverage._entry``)."""
    try:
        text = coverage._entry(path) if prepared else coverage._entry_text(path)
        if text is None:
            return None  # not a regular file
        record = json.loads(text)
        if record.get("schema") != SCHEMA or record.get("key") != key:
            return None
        if record.get("label") != label:
            return None
        found = _unpack(record)
        # A case names its type, and the key is the same for every type, so a record that
        # holds a case of another type is not this label's, whatever its header says.
        if any(row["type"] != label for row in found[0]):
            return None
        digest = _digest(*found)
        if record.get("rows_sha256") != digest or (prepared and record.get("prepared") != digest):
            return None
        if prepared and any(row["status"] == "error" for row in found[0]):
            return None  # a tool failure is no fact about the architecture; no step publishes one
        return found
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


def _store(arch, label, rows, refused):
    pending = coverage._pending()  # of a thread that prepares the cache, which keeps the record
    if pending is None and not coverage.cache_writable():
        return  # the cache is only read
    path, key = _cache_file(arch, label)
    if path is None or any(row["status"] == "error" for row in rows):
        return  # a tool failure is no fact about the architecture
    record = dict(_pack(rows, refused), schema=SCHEMA, key=key, label=label)
    tmp = None
    try:
        record["rows_sha256"] = _digest(rows, refused)
        if _digest(*_unpack(json.loads(json.dumps(record)))) != record["rows_sha256"]:
            return  # a reader would not get these rows back, so not stored (as in coverage's cache)
        if pending is not None:  # published by ``coverage.prepare`` once the probes have ended
            record["prepared"] = record["rows_sha256"]
            pending[path] = (json.dumps(record).encode(), record["prepared"])
            return
        with coverage._CACHE_LOCK:  # in the directory and mode set while the lock is held
            if not coverage.cache_writable() or path.parent != coverage._cache_dir():
                return
            if _read(path, key, label, True) is not None:
                # A prepare step published this record meanwhile. It stays, because a build's own
                # in its place would stop every process that only reads the cache.
                return
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                handle, tmp = tempfile.mkstemp(
                    dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
                )
                with os.fdopen(handle, "w") as out:
                    json.dump(record, out)
                os.replace(tmp, path)
                tmp = None
            finally:
                # Inside the hold, so no thread makes the cache read only, or starts to prepare
                # it, between a write that failed and the removal of what it left.
                if tmp and os.path.exists(tmp):
                    os.unlink(tmp)
    except (OSError, TypeError, ValueError, LookupError, AttributeError):
        pass


def _compute(arch, label):
    """A label's rows, stored unless the library-free guard active here has refused a read.

    A probe turns a refused read into a verdict like any failure of its own, and a verdict
    this process keeps (``_LIBRARY``) answers a later probe without a new refusal, so the rows
    of a session whose audit is not clean are not TensileLite's answer. Nor are rows that
    were probed while the guard ended or another began."""
    from . import guard

    active = guard.active()
    found = _label_rows(arch, label)
    if guard.active() is active and (active is None or not active.violations):
        _store(arch, label, *found)
    return found


def _pooled(arch, label, cache_dir, rules):
    """One label's rows in a spawned process, under the library-free rules of the process that
    asked (``rules`` are its denied and allowed roots, or None when it runs unguarded).

    Returns ``(rows and refusals, audit)``. The first is None when the guard stopped the probe,
    and the second holds the guard's violations and accessed paths for the caller to account
    for.
    """
    from . import guard

    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    coverage.set_cache_dir(cache_dir)
    if rules is None:
        return _compute(arch, label), None
    active = guard.LibraryFree.recorded(rules["denied"], rules["allowed"])
    found = None
    with active:
        try:
            found = _compute(arch, label)
        except PermissionError:
            pass  # recorded by the guard as a violation
    return found, {"violations": active.violations, "accessed": active.accessed}


def matrix(arch, only=None, progress=None, workers=None):
    """``{label: (rows, api_refused)}`` of ``arch``, the verdict of every case the API accepts
    and per label how many cases each API rule refuses. Cached per label.

    More than two unprobed labels are probed in ``workers`` spawned processes (``WORKERS_ENV``,
    else a third of the CPUs), each under the library-free guard of this process if it has
    one. Their accesses and violations are added to it, and a violation raises CoverageError.
    A script that calls this needs the ``__main__`` guard. Raises ValueError for a label that
    is no MX label. A process that only reads the coverage cache probes nothing and raises
    CoverageError where the cache holds no record of a label that a prepare step published
    (``coverage.unprepared``).
    """
    from . import guard

    wanted = _known(only)
    # Read once, because the rows are held under what they are read under. Where the cache is
    # only read that is the cache directory and the full key, computed once. Such a process
    # plans from the cache's records, not from what it probed or read under other settings,
    # and looks each record up with the key it holds the rows under.
    directory, read_only = settings = coverage._settings()
    snapshot = coverage._snapshot(arch, settings)
    api = api_key() if read_only else None
    memo = _MATRIX.setdefault(coverage._held_as(arch, api, snapshot), {})
    key = dict(snapshot[2], **api) if read_only and snapshot[2] is not None else None
    for label in wanted:
        if label not in memo:
            if not read_only:
                cached = _load(arch, label)
            else:  # under the settings and the key that were read above; no key, no record
                cached = _load(arch, label, settings, key) if key is not None else None
            if cached is not None:
                memo[label] = cached
    missing = [label for label in wanted if label not in memo]
    if missing and read_only:  # such a process plans from the cache or stops
        more = f" and {len(missing) - 3} more types" if len(missing) > 3 else ""
        raise coverage.unprepared(arch, f"MX cases of {', '.join(missing[:3])}{more}")
    workers = workers or int(os.environ.get(WORKERS_ENV) or (os.cpu_count() or 2) // 3)
    if len(missing) > 2 and workers > 1:
        active = guard.active()
        rules = {"denied": list(active.denied), "allowed": list(active.allowed)} if active else None
        context = multiprocessing.get_context("spawn")
        # A probe process only stores its label's rows, so it gets no cache where it may not write.
        cache_dir = directory if coverage.cache_writable() else None
        with ProcessPoolExecutor(
            max_workers=min(workers, len(missing)), mp_context=context
        ) as pool:
            jobs = {label: pool.submit(_pooled, arch, label, cache_dir, rules) for label in missing}
            counted = set()  # the labels whose process's audit is counted in ``active``

            def count_audit(label, audit):
                if audit:
                    active.violations.extend(audit["violations"])
                    for path, count in audit["accessed"].items():
                        active.accessed[path] = active.accessed.get(path, 0) + count
                counted.add(label)

            def count_others(wait):
                """Count the audit of each process not counted yet that answered. With
                ``wait`` that is once its job is done, else only if it is done at the call."""
                for label, job in jobs.items():
                    if label in counted or job.cancelled() or not (wait or job.done()):
                        continue
                    if job.exception() is None:
                        count_audit(label, job.result()[1])

            try:
                for done, (label, job) in enumerate(jobs.items(), 1):
                    found, audit = job.result()
                    count_audit(label, audit)
                    if found is None:
                        raise coverage.CoverageError(
                            f"the MX probe of {label} read a path the file-read guard denies: "
                            f"{audit['violations'][-1]['path']}"
                        )
                    if coverage._pending() is not None:
                        # A prepare step keeps the record before the rows can be reached.
                        _store(arch, label, *found)
                    memo[label] = found
                    if progress:
                        progress(
                            f"checked TensileLite support for the MX cases of {label} on {arch} "
                            f"({done} of {len(missing)})"
                        )
            except BaseException:
                # The pool waits for its other processes when the block is left. What each
                # one that answers checked is counted first. Its rows are not used, but its
                # audit is the session's all the same. If that wait is interrupted, those
                # that have answered are still counted.
                try:
                    count_others(wait=True)
                finally:
                    count_others(wait=False)
                raise
    else:
        for label in missing:
            if progress:
                progress(f"checking TensileLite support for the MX cases of {label} on {arch}")
            memo[label] = _compute(arch, label)
    return {label: memo[label] for label in wanted}


# --- the artifact gate -----------------------------------------------------------------------


def forms(label, layout):
    """No forms. This is what the generic form probe (``coverage.variants``) is handed for a label.

    The MX cases get their staged verdicts here and are built and gated as ``mx_libraries``,
    so the generic probe neither repeats them nor lists its one fixed-kernel MX row.
    """
    return []


def form_label(case):
    """The label that names a case as a form of its type (``axes.join``), the type with the
    case's MX and swizzle fields."""
    from . import axes

    return axes.join(case.label, problem(case))


def solutions_problem(path, case):
    """None if every solution of the logic file reads a scale layout the case's scale modes
    can use (``MXScaleFormat``, resolved over the file's defaults), else why not."""
    import yaml

    allowed = API["layouts"][need(case)]
    if not allowed:
        return None
    try:
        with open(path) as handle:
            logic = yaml.safe_load(handle)
        default = (logic.get("DefaultSolution") or {}).get("MXScaleFormat")
        found = [s.get("MXScaleFormat", default) for s in logic.get("Solutions") or []]
    except Exception as error:  # noqa: BLE001 - an unreadable file is not a library
        return f"unreadable solutions: {error}"[:200]
    wrong = sorted({str(value) for value in found if value not in allowed})
    if wrong or not found:
        return (
            f"solutions declare MXScaleFormat {wrong or 'nothing'}; the scale modes "
            f"{[case.scale_a, case.scale_b]} need one of {allowed}"
        )
    return None


def solution_formats(data):
    """What ``solutions_problem`` reads of a logic file, from the file's bytes, that is the
    scale layout of each solution, parsed from the text stream ``open`` gives for a file of
    those bytes. It is a function of the bytes alone, which check processes run beside the gate
    of a build of the driver's command line (``_libraries_ahead``)."""
    import io

    import yaml

    logic = yaml.safe_load(io.TextIOWrapper(io.BytesIO(data)))
    default = (logic.get("DefaultSolution") or {}).get("MXScaleFormat")
    return [s.get("MXScaleFormat", default) for s in logic.get("Solutions") or []]


class _Other(Exception):
    """What a loop that reads ahead was to read is not a regular file read to its end, so it
    is not read ahead."""


class _Read:
    """A logic file as ``_solutions_read`` read it, with the name ``open`` gives its file
    object and its bytes, or the error that opening it raised."""

    def __init__(self, name, data, error):
        self.name, self.data, self.error = name, data, error


def _regular(path):
    """Whether ``path`` is the name of a regular file, through any link. A regular file cannot
    keep a loop that reads ahead waiting."""
    try:
        return isinstance(path, str) and stat.S_ISREG(os.stat(path).st_mode)
    except (OSError, ValueError):
        return False


def _solutions_read(path, case):
    """The reading half of ``solutions_problem`` for a loop that reads ahead. Returns None
    where it has nothing to check, else ``(case, allowed, read)`` with the file opened and
    read here, once and to its end (``_Read``); an error of opening it is kept for the
    library's turn. Raises ``_Other`` for what is not a regular file (asked of the descriptor
    opened, without waiting for what it names; nothing is read of it) or could not be read to
    its end."""
    allowed = API["layouts"][need(case)]
    if not allowed:
        return None
    try:
        name = os.fspath(path)  # as ``open`` names its file object, and words its errors
        descriptor = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except Exception as caught:  # noqa: BLE001 - kept for the library's turn
        return case, allowed, _Read(path, None, caught)
    try:
        try:
            found = os.fstat(descriptor)
            if not stat.S_ISREG(found.st_mode):
                raise _Other(path)
            pieces, most = [], min(found.st_size + 1, 1 << 30)
            while piece := os.read(descriptor, most):
                pieces.append(piece)
                most = 1 << 16
        finally:
            os.close(descriptor)
    except OSError:
        raise _Other(path) from None
    return case, allowed, _Read(name, b"".join(pieces), None)


def _solutions_judged(read, made=()):
    """The judging half of ``solutions_problem``, for what ``_solutions_read`` returned, with
    its statements at their depth. ``made`` is ``(solution_formats(bytes),)`` of exactly the
    bytes read, where a check process parsed them. Without it they are parsed here from the
    text stream ``open`` gives for a file of those bytes, under the file's name. That is the
    interpreter's own stream, which decodes as it does there, so the parse, an error and
    its words are the same (a regular file gives each read in full, as the bytes held do)."""
    import io

    import yaml

    if read is None:
        return None
    case, allowed, kept = read
    try:
        if kept.error is not None:
            raise kept.error
        if made:
            found = made[0]
        else:
            held = io.BytesIO(kept.data)
            held.name = kept.name
            logic = yaml.safe_load(io.TextIOWrapper(held))
            default = (logic.get("DefaultSolution") or {}).get("MXScaleFormat")
            found = [s.get("MXScaleFormat", default) for s in logic.get("Solutions") or []]
    except Exception as error:  # noqa: BLE001 - an unreadable file is not a library
        return f"unreadable solutions: {error}"[:200]
    wrong = sorted({str(value) for value in found if value not in allowed})
    if wrong or not found:
        return (
            f"solutions declare MXScaleFormat {wrong or 'nothing'}; the scale modes "
            f"{[case.scale_a, case.scale_b]} need one of {allowed}"
        )
    return None


def _artifact_judged(begun, made=()):
    """The judging half of ``artifact_problem``, for its reading half ``(why, read)``, that is the
    header's answer and, where it has none, what ``_solutions_read`` read of the file."""
    why, read = begun
    return why or _solutions_judged(read, made)


def _libraries_ahead(arch, libraries, by_case, out_dir, always_on):
    """``((lib, name, begun), made)`` of every built MX library of ``libraries``, in their
    order, for the loop of ``section`` in a build of the driver's command line. Check
    processes are asked for at the first library ``artifact_problem`` would check. While
    they run and this process's parser is a new process's (``coverage.window``), such a
    library is begun here, up to one per check process ahead of the one judged. Its header
    is checked and, where the header has no answer, its solutions are read (``begun`` is the
    reading half of ``artifact_problem``), in the order and at the depth they are there,
    and the bytes read are parsed by a check process meanwhile. Otherwise ``begun`` is None
    and the library is checked in its turn by ``artifact_problem``. An error of a reading
    half is raised at its library's turn, and no library after it is read.

    Nothing is read ahead of what could keep a reader waiting. A library whose logic file
    is not the name of a regular file (``_regular``, ``_solutions_read``) ends the reading
    ahead. The libraries before it are judged and the check processes let go; it and every
    library after it are then checked in their turn by ``artifact_problem``."""
    count = sum(
        1
        for lib in libraries
        if isinstance(lib, dict) and lib.get("mx") and lib.get("outcome") == "built"
    )
    at = 0  # libraries[at:] are not read ahead
    with coverage.window(solution_formats, count) as ahead:
        while at < len(libraries):
            lib = libraries[at]
            try:
                name = lib.get("mx")
                if not name or lib.get("outcome") != "built":
                    at += 1
                    continue
                begun = data = None
                if name in by_case and out_dir is not None:
                    ahead.ask()  # a library to check, whose solutions are a whole file to parse
                    if ahead.pooled():
                        case, path = parse_id(name), lib.get("logic_file")
                        if not _regular(path):
                            raise _Other(path)
                        attached = (lib.get("required_settings") or {}).get("fields")
                        requested = (always_on or {}).get("epilogue") or ()
                        why = coverage.artifact_problem(
                            arch, form_label(case), case.layout, path, out_dir, attached, requested
                        )
                        read = None if why else _solutions_read(path, case)
                        begun, data = (why, read), read[2].data if read else None
            except _Other:  # left, with the libraries after it, to ``artifact_problem``
                break
            except Exception as error:  # noqa: BLE001 - raised at this library's turn
                ahead.hold(error)
                at = len(libraries)
                break
            at += 1
            ahead.add((lib, name, begun), data)
            while ahead.full():
                yield ahead.next()
        while ahead:
            yield ahead.next()
    # No check process is left, and nothing is read ahead from here on.
    for lib in libraries[at:]:
        name = lib.get("mx")
        if name and lib.get("outcome") == "built":
            yield (lib, name, None), ()


def artifact_problem(arch, case, path, out_dir, attached=None, requested=()):
    """None if ``path`` is a logic file in ``out_dir`` of ``case`` on ``arch``, else why not.

    TensileLite must read the header as the case's problem type, key by key
    (``coverage.artifact_problem`` of ``form_label``), and every solution must read a scale
    layout the case's scale modes can use. ``attached`` and ``requested`` are the fields of
    required epilogue features of the library, accepted as on a base library.
    """
    why = coverage.artifact_problem(
        arch, form_label(case), case.layout, path, out_dir, attached, requested
    )
    return why or solutions_problem(path, case)


# --- the report and the job gate --------------------------------------------------------------


def _entry(row):
    return {"case": row["case"], "stage": row["stage"], "reason": row["reason"]}


def section(arch, found, libraries=None, types=None, out_dir=None, always_on=None, cases=None):
    """The MX part of the coverage report of ``arch`` from ``matrix`` output.

    With a job's ``libraries`` (rows that name an ``mx`` case) it is the job's MX gate too.
    Every served case of ``types`` needs an accepted library that ``artifact_problem``
    accepts. ``always_on`` is the job's required settings, for attached scaling. ``cases`` is
    the restriction a job's scope records (``scope_cases``); the cases it excludes are outside the
    scope, so they neither need a library nor fail the job, and a library of one is refused.
    The counts and ``complete`` are the architecture's whatever the scope.
    """
    always_on = names_module.current("required_settings", always_on)
    outside = set((cases or {}).get("excluded") or ())
    scoped = {label: v for label, v in found.items() if types is None or label in types}
    rows = [row for label in found for row in found[label][0]]
    in_scope = [row for label in scoped for row in scoped[label][0] if row["case"] not in outside]
    by_status = collections.Counter(row["status"] for row in rows)
    refused = collections.Counter()
    for _, api_refused in found.values():
        refused.update(api_refused)
    excluded = collections.defaultdict(lambda: {"cases": 0, "examples": []})
    for row in rows:
        if row["status"] == "excluded":
            stage = row["stages"][row["stage"]]
            group = excluded[(row["stage"], stage.get("kind") or "rule", stage["reason"])]
            group["cases"] += 1
            if len(group["examples"]) < 3:
                group["examples"].append(row["case"])
            if stage.get("source"):
                group["source"] = stage["source"]
    failing = [row for row in rows if row["status"] in coverage.FAILING]
    # A served plain case is its base (type, layout) pair, which the base gate requires.
    required = [
        row["case"]
        for row in in_scope
        if row["status"] == "served" and not plain(parse_id(row["case"]))
    ]
    statuses = ("served", *coverage.FAILING, "excluded")
    result = {
        "schema": SCHEMA,
        "arch": arch,
        "source": "the MX catalog (mx.axes) x TensileLite's typed-GEMM table, staged per case",
        "stages": list(STAGES),
        "labels": len(found),
        "cases": sum(by_status.values()) + sum(refused.values()),
        "counts": {
            "api_refused": sum(refused.values()),
            **{status: by_status.get(status, 0) for status in statuses},
            "conditional": sum(row["stages"]["api"]["status"] == "conditional" for row in rows),
            "custom_kernel": sum(g["cases"] for k, g in excluded.items() if k[1] == "custom"),
        },
        "served": [row["case"] for row in rows if row["status"] == "served"],
        "gaps": [_entry(row) for row in rows if row["status"] == "gap"],
        "inconclusive": [_entry(row) for row in rows if row["status"] == "inconclusive"],
        "errors": [_entry(row) for row in rows if row["status"] == "error"],
        "excluded": [
            dict(stage=stage, kind=kind, reason=reason, **group)
            for (stage, kind, reason), group in sorted(
                excluded.items(), key=lambda i: -i[1]["cases"]
            )
        ],
        "api_refused": dict(refused.most_common()),
        "launch": "not run for any case: a GPU stage (each case that reaches it carries its "
        "request)",
        "required": required,
        "complete": not failing,
    }
    if cases is not None:
        result["excluded_by_scope"] = sorted(outside)
    # A failing plain case is its base (type, layout) pair, and the base gate names it.
    reasons = [
        f"{row['status']}: MX {row['case']}: {row['reason']}"[:400]
        for row in in_scope
        if row["status"] in coverage.FAILING and not plain(parse_id(row["case"]))
    ]
    if libraries is not None:
        by_case = {row["case"]: row for row in in_scope}
        accepted, problems = {}, {}
        if not coverage.stated() or not isinstance(libraries, (list, tuple)):
            for lib in libraries:
                name = lib.get("mx")
                if not name or lib.get("outcome") != "built":
                    continue
                if name not in by_case:
                    problems[name] = "not an MX case of the job's scope"
                elif out_dir is None:
                    problems[name] = "no job directory to check the logic file in"
                else:
                    why = artifact_problem(
                        arch,
                        parse_id(name),
                        lib.get("logic_file"),
                        out_dir,
                        (lib.get("required_settings") or {}).get("fields"),
                        (always_on or {}).get("epilogue") or (),
                    )
                    if why is None and lib.get("logic_file") in accepted.values():
                        why = f"logic file shared with another library: {lib.get('logic_file')}"
                    if why is None:
                        accepted[name] = lib.get("logic_file")
                    else:
                        problems[name] = why
        else:
            # The same loop in a build of the driver's command line, where the libraries are read
            # ahead of the one judged while check processes parse them (``_libraries_ahead``).
            ahead = _libraries_ahead(arch, libraries, by_case, out_dir, always_on)
            with contextlib.closing(ahead):
                for (lib, name, begun), made in ahead:
                    if name not in by_case:
                        problems[name] = "not an MX case of the job's scope"
                    elif out_dir is None:
                        problems[name] = "no job directory to check the logic file in"
                    else:
                        if begun is None:
                            why = artifact_problem(
                                arch,
                                parse_id(name),
                                lib.get("logic_file"),
                                out_dir,
                                (lib.get("required_settings") or {}).get("fields"),
                                (always_on or {}).get("epilogue") or (),
                            )
                        else:
                            why = _artifact_judged(begun, made)
                        if why is None and lib.get("logic_file") in accepted.values():
                            why = f"logic file shared with another library: {lib.get('logic_file')}"
                        if why is None:
                            accepted[name] = lib.get("logic_file")
                        else:
                            problems[name] = why
        outcomes = {lib.get("mx"): lib.get("outcome") for lib in libraries if lib.get("mx")}
        result["covered"] = [name for name in required if name in accepted]
        result["uncovered"] = [
            {
                "case": name,
                "outcome": outcomes.get(name, "not built"),
                **({"problem": problems[name]} if name in problems else {}),
            }
            for name in required
            if name not in accepted
        ]
        reasons += [
            f"uncovered: MX {u['case']}" + (f": {u['problem']}" if "problem" in u else "")
            for u in result["uncovered"]
        ]
        reasons += [
            f"MX library {name}: {why}" for name, why in problems.items() if name not in required
        ]
    result["reasons"] = reasons
    return result


def counted(counts):
    """The counts of ``section`` as a line says them.

    The line holds the cases the API accepts by status, in the words of
    ``coverage.STATUS_WORDS``, with how many of the unsupported ones only a hand-written
    kernel reads, then the cases the API refuses and, apart, how many of all of them the API
    accepts only under a condition. A count without words here is printed by its name; one
    the counts lack is left out."""
    left = dict(counts)
    said = []
    for status, word in coverage.STATUS_WORDS.items():
        if status not in left:
            continue
        text = f"{left.pop(status)} {word}"
        if status == "excluded" and "custom_kernel" in left:
            text += f" ({left.pop('custom_kernel')} of them left to a hand-written kernel)"
        said.append(text)
    if "api_refused" in left:
        said.append(f"{left.pop('api_refused')} refused by the hipBLASLt API")
    conditional = left.pop("conditional", None)
    said += [f"{name} {count}" for name, count in left.items()]
    line = ", ".join(said)
    if conditional is not None:
        line += f"; {conditional} accepted by the API only under a condition"
    return line


def summary(found):
    """The line a command prints of ``section``, with the MX cases of the architecture by status,
    and for a job the MX libraries its scope requires with how many are missing."""
    line = "MX cases of the architecture: " + counted(found["counts"])
    if "uncovered" in found:
        required = coverage.some(len(found["required"]), "MX library", "MX libraries")
        line += f"; {required} required in scope, {len(found['uncovered'])} missing"
    return line


def plans(found, types=None, excluded=()):
    """The plans of the served MX cases of ``types`` in ``matrix`` output, the MX libraries a
    job must build. ``excluded`` are the case ids its scope leaves out (``scope_cases``)."""
    out = []
    for label, (rows, _) in found.items():
        if types is not None and label not in types:
            continue
        for row in rows:
            case = parse_id(row["case"])
            if row["status"] == "served" and not plain(case) and row["case"] not in excluded:
                out.append(_plan(case, row["stages"]["generation"]["kernel"]))
    return out


def gated(found, types=None):
    """The rows of ``matrix`` output a job of ``types`` answers for beside its base pairs, the
    cases that are served (each needs a library) or are a gap, inconclusive or an error."""
    return [
        row
        for label, (rows, _) in found.items()
        if types is None or label in types
        for row in rows
        if row["status"] != "excluded" and not plain(parse_id(row["case"]))
    ]


def scope_cases(found, types, cases):
    """A job's MX restriction as its scope records it, ``{"required", "excluded"}``, each a
    sorted list of case ids of ``gated(found, types)``. ``required`` are the served cases the
    job builds, ``excluded`` the ones its request leaves out. Raises ValueError if ``cases``
    is not that, which means another shape, a name that is no such case or is in both lists,
    or a served case that is in neither.
    """
    try:
        required, excluded = (set(cases[name]) for name in ("required", "excluded"))
    except (KeyError, TypeError):
        raise ValueError('mx_cases is {"required": [case ids], "excluded": [case ids]}') from None
    rows = {row["case"]: row for row in gated(found, types)}
    unknown = sorted((required | excluded) - rows.keys())
    if unknown:
        raise ValueError(f"mx_cases names no MX case of the job's scope: {unknown[:3]}")
    if required & excluded:
        raise ValueError(f"mx_cases requires and excludes {sorted(required & excluded)[:3]}")
    served = {name for name, row in rows.items() if row["status"] == "served"}
    if required != served - excluded:
        odd = sorted(required ^ (served - excluded))
        raise ValueError(f"mx_cases must require the served cases it does not exclude: {odd[:3]}")
    return {"required": sorted(required), "excluded": sorted(excluded)}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.mx",
        description="The support check of an architecture's MX and 4-/6-bit cases, stage by "
        "stage. Exit 0 when no listed case is not buildable, undetermined or a check error, 1 "
        "otherwise, 2 when the check cannot run or an argument names no data type or case. "
        "With a single case to print, exit 0 whatever its status.",
    )
    parser.add_argument("--arch")
    parser.add_argument(
        "--type",
        action="append",
        dest="types",
        help="data type, such as f8->f32/f32 (repeatable)",
    )
    parser.add_argument("--case", help="print every stage's result for one case id")
    parser.add_argument("--output", help="write the report as JSON here")
    parser.add_argument("--coverage-cache", metavar="DIR")
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--api-tables",
        metavar="HIPBLASLT",
        help="print the API tables of a projects/hipblaslt tree (the content of mx_api.json)",
    )
    args = parser.parse_args(argv)
    if args.api_tables:
        print(json.dumps(api_tables(args.api_tables), indent=1))
        return 0
    if not args.arch:
        parser.error("--arch is required")
    if args.coverage_cache:
        coverage.set_cache_dir(args.coverage_cache)
    try:
        coverage.preflight(args.arch)
        if args.case:
            print(json.dumps(verdict(args.arch, parse_id(args.case)), indent=1, default=str))
            return 0
        found = matrix(args.arch, only=args.types, workers=args.workers)
        result = section(args.arch, found)
    except (coverage.CoverageError, ValueError) as error:
        print(f"mx: {error}", file=sys.stderr)
        return 2
    result["axes"] = axes()
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=1, default=str) + "\n")
    some = coverage.some
    print(
        f"{args.arch} MX support check: {some(result['cases'], 'case')} of "
        f"{some(result['labels'], 'data type')}: {counted(result['counts'])}"
    )
    words = coverage.STATUS_WORDS
    for group in result["excluded"][:12]:
        print(
            f"  {words['excluded']} ({some(group['cases'], 'case')}, at {group['stage']}): "
            f"{group['reason']}"[:240]
        )
    for name, status in (("gaps", "gap"), ("inconclusive", "inconclusive"), ("errors", "error")):
        for item in result[name][:20]:
            print(f"  {words[status]}: {item['case']}: {item['reason']}"[:240])
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
