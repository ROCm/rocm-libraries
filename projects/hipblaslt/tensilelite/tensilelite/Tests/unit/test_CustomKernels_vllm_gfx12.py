# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The vLLM skinny TN custom kernels for gfx1200 and gfx1201
(CustomKernels/vllm/*_gfx1200.s, *_gfx1201.s) and the Range logic that routes to
them (asm_full/gfx1200/Range/, asm_full/gfx1201/Range/)."""

import itertools
import math
import os
import re
from copy import deepcopy

import pytest
import yaml
from logic_corpus import needs_logic_corpus, require_logic_file

import tensilelite
from tensilelite.CustomKernels import (
    getCustomKernelConfig,
    readCustomKernelConfig,
    validateCustomKernelMetadata,
)
from tensilelite.resources import custom_kernel_names, custom_kernel_text
from tensilelite.SolutionStructs.Problem import ProblemType

pytestmark = pytest.mark.unit

_CK_ROOT = os.path.join(os.path.dirname(tensilelite.__file__), "CustomKernels")
_CUSTOM_TESTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "custom")

# Per architecture: its ISA, and the header its Range files carry. The rows were
# measured on one device of each, and hipBLASLt applies them on any device of
# that architecture that reports the same CU count (HIP counts workgroup
# processors): 16 on the RX 9060 XT, 32 on the RX 9070 XT.
_ARCHS = {
    "gfx1200": {"ISA": [12, 0, 0], "CUCount": 16, "DeviceNames": ["Device 7580"]},
    "gfx1201": {"ISA": [12, 0, 1], "CUCount": 32, "DeviceNames": ["Device 73f0"]},
}

# The shipped kernels, each name read as (architecture, family, type of C and D,
# n, tile); wvSplitK takes A and B of that type, wvSplitKQ FP8 A and B. Which
# ones ship follows each architecture's measured Range rows, so the set is read
# from the tree, and test_range_logic_uses_every_kernel ties it to the rows.
_NAME = re.compile(
    r"^(?:(wvSplitK)_vllm_(bf16|f16)_tn_n([1-5])_(y\du\d)"
    r"|(wvSplitKQ)_vllm_f8_(bf16|f16)_tn_n([1-4])_(y\du\d))_(gfx120[01])$"
)


def _parse(name):
    m = _NAME.match(name)
    if not m:
        return None
    family, dt, n, tile = next(m.groups()[i : i + 4] for i in (0, 4) if m.group(i + 1))
    return m.group(9), family, dt, int(n), tile


_KERNELS = {name: _parse(name) for name in custom_kernel_names() if _parse(name)}

_ARGS = [
    "SizeSum",
    "SizeFree0",
    "AddressA",
    "AddressB",
    "ComputeUnits",
    "SizeFree1",
    "StrideA0",
    "StrideB0",
    "AddressC",
    "AddressD",
    "Alpha",
    "Beta",
    "StrideC0",
    "StrideD0",
]
_ARG_BYTES = {"int32": 4, "float32": 4, "address": 8}
_UNIT_STRIDE_KEYS = (
    "AssertStrideAEqual",
    "AssertStrideBEqual",
    "AssertStrideCEqual",
    "AssertStrideDEqual",
)


@pytest.mark.parametrize("arch", sorted(_ARCHS))
def test_kernel_names(arch):
    """Every vLLM kernel of the architecture has a name that gives its family,
    types, n and tile."""
    shipped = {
        name for name in custom_kernel_names() if name.endswith(f"_{arch}") and "_vllm_" in name
    }
    assert shipped and shipped == {name for name, k in _KERNELS.items() if k[0] == arch}


@pytest.mark.parametrize("name", sorted(_KERNELS))
def test_kernel_target_and_code_object(name):
    """Built for its architecture with 32-lane waves. The runtime loads only code
    objects built for the device's own architecture, so gfx1200 and gfx1201 each
    have their own kernels. Library logic references these kernels, so
    TensileCreateLibrary links each into one code object with Tensile's kernels,
    at hipBLASLt's default code object v4; ld.lld rejects mixed ABI versions,
    and the directive in the .s overrides the assembler's
    -mcode-object-version."""
    arch = _KERNELS[name][0]
    text = custom_kernel_text(name)
    assert re.search(rf'^\s*\.amdgcn_target\s+"amdgcn-amd-amdhsa--{arch}"\s*$', text, re.M)
    assert re.search(rf"^amdhsa\.target:\s+amdgcn-amd-amdhsa--{arch}\s*$", text, re.M)
    assert re.search(r"^\s*\.amdhsa_code_object_version\s+4\s*$", text, re.M)
    assert re.search(r"^\s*\.amdhsa_wavefront_size32\s+1\s*$", text, re.M)


@pytest.mark.parametrize("name", sorted(n for n, k in _KERNELS.items() if k[0] == "gfx1200"))
def test_gfx1200_kernel_is_its_gfx1201_twin(name):
    """gfx1200 and gfx1201 share an ISA, so each gfx1200 kernel is its gfx1201
    twin with the architecture renamed, and both assemble to the same machine
    code. Nothing else keeps the copies in step: a fix to one must reach the
    other, and a deliberate difference has to change this test."""
    twin = name.removesuffix("_gfx1200") + "_gfx1201"
    assert custom_kernel_text(name) == custom_kernel_text(twin).replace("gfx1201", "gfx1200")


@pytest.mark.parametrize(
    "name",
    sorted(
        f for f in os.listdir(_CUSTOM_TESTS) if re.fullmatch(r"custom_vllm_\w+_gfx1200\.yaml", f)
    ),
)
def test_gfx1200_tensile_yaml_is_its_gfx1201_twin(name):
    """Each gfx1200 Tensile YAML in Tests/custom is its gfx1201 twin with the
    architecture renamed, except for the two lines that choose the device: the
    skip mark, which skips gfx1201 rather than gfx1200, and DeviceNames."""

    def read(fileName):
        with open(os.path.join(_CUSTOM_TESTS, fileName)) as f:
            return f.read()

    devices = {arch: f'DeviceNames: ["{_ARCHS[arch]["DeviceNames"][0]}"]' for arch in _ARCHS}
    twin = (
        read(name.removesuffix("_gfx1200.yaml") + "_gfx1201.yaml")
        .replace("gfx1201", "gfx1200")
        .replace("skip-gfx1200", "skip-gfx1201")
        .replace(devices["gfx1201"], devices["gfx1200"])
    )
    assert read(name) == twin


@pytest.mark.parametrize("name", sorted(_KERNELS))
def test_kernel_config(name):
    """TN with a skinny n, the layout torch.mm(x, w.t()) and F.linear reach
    hipBLASLt with, and a bias of D's type on each row of D: a null bias
    address adds nothing, so the kernels also serve GEMMs without a bias. Rows
    past m read the last row and are not written, so m has no bound, and the
    tokens past the LDS stage are staged in chunks (wvSplitK) or read from
    global memory (wvSplitKQ), so K has none either. Each row of D is reduced
    by one wave in the same order wherever it falls, so the kernels declare
    uniformSummationOrder."""
    _, family, dt, n, _ = _KERNELS[name]
    valid, msg = validateCustomKernelMetadata(name, _CK_ROOT)
    assert valid, msg

    config = getCustomKernelConfig(name, {}, _CK_ROOT)
    pt = config["ProblemType"]
    d = {"bf16": "b", "f16": "h"}[dt]
    a = "F8" if family == "wvSplitKQ" else d
    assert (pt["DataType"], pt["DestDataType"], pt["ComputeDataType"]) == (a, d, "s")
    assert (pt["TransposeA"], pt["TransposeB"]) == (True, False)
    assert pt.get("UseScaleAB", "") == ("Scalar" if family == "wvSplitKQ" else "")
    assert not pt.get("Activation") and not pt.get("UseScaleAlphaVec")
    assert (pt["UseBias"], pt["BiasSrc"], pt["BiasDataTypeList"]) == (1, "D", [d])
    assert readCustomKernelConfig(name, _CK_ROOT)["Features"]["SupportsBias"] is True

    assert config["AssertSizeEqual"] == {1: n, 2: 1}
    assert "AssertSizeGreaterThan" not in config
    assert "AssertSizeLessThan" not in config
    assert config["AssertSummationElementMultiple"] == {"wvSplitK": 8, "wvSplitKQ": 16}[family]
    assert config["StaggerU"] == 0
    for key in _UNIT_STRIDE_KEYS:
        assert config[key] == {0: 1}, key
    assert config["WavefrontSize"] == 32

    ck = config["CustomKernel"]
    assert ck["grid"] == ["ComputeUnits", "One", "One"]
    assert ck["threads"] == [32, 16, 1]
    scales = ["AddressScaleA", "AddressScaleB"] if family == "wvSplitKQ" else []
    assert [arg["semantic"] for arg in ck["args"]] == [*_ARGS, *scales, "AddressBias"]
    assert ck["uniformSummationOrder"] is True


@pytest.mark.parametrize("name", sorted(_KERNELS))
def test_args_match_kernarg_layout(name):
    """hipBLASLt packs these kernels' arguments from custom.config alone, back to
    back, so the list must match the kernel's own argument metadata: an argument
    missing from custom.config would leave the kernel reading past the buffer."""
    args = getCustomKernelConfig(name, {}, _CK_ROOT)["CustomKernel"]["args"]
    lines = custom_kernel_text(name).splitlines()
    start = lines.index("---") + 1
    kernel = yaml.safe_load("\n".join(lines[start : lines.index("...", start)]))["amdhsa.kernels"][
        0
    ]
    assert len(args) == len(kernel[".args"])
    offset = 0
    for arg, meta in zip(args, kernel[".args"]):
        size = _ARG_BYTES[arg["type"]]
        assert (meta[".offset"], meta[".size"]) == (offset, size), (arg["semantic"], meta)
        assert (meta[".value_kind"] == "global_buffer") == (arg["type"] == "address"), (
            arg["semantic"],
            meta,
        )
        offset += size
    assert kernel[".kernarg_segment_size"] == offset


_HALF, _BFLOAT16, _FLOAT8 = 4, 7, 15


def _header(arch):
    return {
        "ScheduleName": arch,
        "ArchitectureName": arch,
        "CUCount": _ARCHS[arch]["CUCount"],
        "DeviceNames": _ARCHS[arch]["DeviceNames"],
        "LibraryType": "Range",
    }


def _range(arch, stem):
    return f"{arch}/Range/{arch}_Cijk_Alik_Bljk_{stem}_UserArgs.yaml"


def _tn_problem_type(dataType, destDataType, useScaleAB=None, bias=False):
    """Plain TN GEMM, with every unlisted field at its TensileLite default."""
    problemType = {
        "OperationType": "GEMM",
        "DataType": dataType,
        "DestDataType": destDataType,
        "ComputeDataType": 0,
        "HighPrecisionAccumulate": True,
        "TransposeA": True,
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
        "SupportUserArgs": True,
    }
    if useScaleAB is not None:
        problemType["UseScaleAB"] = useScaleAB
    if bias:
        problemType.update(UseBias=1, BiasSrc="D", BiasDataTypeList=[destDataType])
    return problemType


def _boxes_overlap(a, b):
    """Range keys [m_min, m_max, n_min, n_max, batch_min, batch_max, K_min, K_max]."""
    for dim in range(4):
        loA, hiA, loB, hiB = a[2 * dim], a[2 * dim + 1], b[2 * dim], b[2 * dim + 1]
        if (hiA != -1 and hiA < loB) or (hiB != -1 and hiB < loA):
            return False
    return True


def _box_covered(box, boxes):
    """Whether every problem in Range key box lies in one of boxes. Checks one
    problem per cell of the grid that all their bounds cut each dimension into."""
    span = lambda b, dim: (b[2 * dim], math.inf if b[2 * dim + 1] == -1 else b[2 * dim + 1] + 1)
    corners = []
    for dim in range(4):
        lo, hi = span(box, dim)
        cuts = {x for b in (box, *boxes) for x in span(b, dim)}
        corners.append(sorted(x for x in cuts if lo <= x < hi))
    inside = lambda p, b: all(span(b, dim)[0] <= p[dim] < span(b, dim)[1] for dim in range(4))
    return all(any(inside(p, b) for b in boxes) for p in itertools.product(*corners))


def _kernels(arch, family, dt):
    return {name for name, (a, f, d, _, _) in _KERNELS.items() if (a, f, d) == (arch, family, dt)}


# (stem, problem type, kernel family, type of C and D, stem of the plain file)
_RANGE_FILES = [
    ("BBS_BH", _tn_problem_type(_BFLOAT16, _BFLOAT16), "wvSplitK", "bf16", None),
    ("HHS_BH", _tn_problem_type(_HALF, _HALF), "wvSplitK", "f16", None),
    (
        "BBS_BH_Bias_B",
        _tn_problem_type(_BFLOAT16, _BFLOAT16, bias=True),
        "wvSplitK",
        "bf16",
        "BBS_BH",
    ),
    ("HHS_BH_Bias_H", _tn_problem_type(_HALF, _HALF, bias=True), "wvSplitK", "f16", "HHS_BH"),
    ("F8BS_BH_SAB", _tn_problem_type(_FLOAT8, _BFLOAT16, "Scalar"), "wvSplitKQ", "bf16", None),
    ("F8HS_BH_SAB", _tn_problem_type(_FLOAT8, _HALF, "Scalar"), "wvSplitKQ", "f16", None),
    (
        "F8BS_BH_Bias_B_SAB",
        _tn_problem_type(_FLOAT8, _BFLOAT16, "Scalar", bias=True),
        "wvSplitKQ",
        "bf16",
        "F8BS_BH_SAB",
    ),
    (
        "F8HS_BH_Bias_H_SAB",
        _tn_problem_type(_FLOAT8, _HALF, "Scalar", bias=True),
        "wvSplitKQ",
        "f16",
        "F8HS_BH_SAB",
    ),
]


@needs_logic_corpus
@pytest.mark.parametrize("arch", sorted(_ARCHS))
@pytest.mark.parametrize(
    "stem,problemType,family,dt,plainStem", _RANGE_FILES, ids=[f[0] for f in _RANGE_FILES]
)
def test_range_logic(arch, stem, problemType, family, dt, plainStem):
    """hipBLASLt reaches the gfx12 skinny TN kernels through these Range files,
    on devices of the architecture that report the header's CU count. A custom
    kernel takes the logic file's problem type, and these kernels support no
    activation or scale vector, so the type must be plain TN GEMM in the
    kernels' data types, with scalar A and B scales for FP8; the bias files add
    a bias of D's type, and the same kernels serve both, since a null bias
    address adds nothing. Types are compared after TensileLite fills in
    defaults. Keys are [m_min, m_max, n_min, n_max, batch_min, batch_max, K_min,
    K_max], -1 unbounded. hipBLASLt takes the first row containing the problem,
    so the rows must not overlap, and each must sit inside its kernel's
    predicates. Each solution lists its kernel's arguments, and refuses a user
    split-K or WGM override: the kernels take neither, and hipBLASLt would run a
    split-K by passing the workspace as C and D."""
    with open(require_logic_file(_range(arch, stem))) as f:
        doc = yaml.safe_load(f)
    header = _header(arch)
    assert {k: doc[k] for k in header} == header
    actualType = ProblemType(deepcopy(doc["ProblemType"]), False).state
    expectedType = ProblemType(deepcopy(problemType), False).state
    assert actualType == expectedType

    names = {s["SolutionIndex"]: s["CustomKernel"]["name"] for s in doc["Solutions"]}
    rows = [(key, names[index]) for key, (index, _) in doc["ExactLogic"]]
    assert {name for _, name in rows} == set(names.values())
    assert set(names.values()) <= _kernels(arch, family, dt)
    for i, (a, nameA) in enumerate(rows):
        for b, nameB in rows[i + 1 :]:
            assert not _boxes_overlap(a, b), (a, nameA, b, nameB)

    if plainStem:
        # A problem without a bias also matches the bias type. hipBLASLt searches
        # the plain-GEMM file first, so rows inside its rows keep those problems
        # on the plain-GEMM rows.
        with open(require_logic_file(_range(arch, plainStem))) as f:
            plainRows = [key for key, _ in yaml.safe_load(f)["ExactLogic"]]
        for key, name in rows:
            assert _box_covered(key, plainRows), (key, name)

    semantics = lambda ck: [a["semantic"] for a in ck["args"]]
    for s in doc["Solutions"]:
        name = s["CustomKernel"]["name"]
        config = getCustomKernelConfig(name, {}, _CK_ROOT)
        assert semantics(s["CustomKernel"]) == semantics(config["CustomKernel"]), name
        for key in ("grid", "threads", "macrotile"):
            assert s["CustomKernel"][key] == config["CustomKernel"][key], (name, key)
        assert (s["ISA"], s["WavefrontSize"]) == (_ARCHS[arch]["ISA"], 32), name
        params = s["InternalSupportParams"]
        assert (params["SupportUserGSU"], params["SupportCustomWGM"]) == (False, False), name
    for key, name in rows:
        config = getCustomKernelConfig(name, {}, _CK_ROOT)
        for dim in range(4):
            lo, hi = key[2 * dim], key[2 * dim + 1]
            if dim in config.get("AssertSizeEqual", {}):
                assert lo == hi == config["AssertSizeEqual"][dim], (name, dim)
        assert key[6] >= config["AssertSummationElementMultiple"], name


@needs_logic_corpus
@pytest.mark.parametrize("arch", sorted(_ARCHS))
def test_range_logic_uses_every_kernel(arch):
    """Every kernel of the architecture that ships is in a Range row."""
    used = set()
    for stem, *_ in _RANGE_FILES:
        with open(require_logic_file(_range(arch, stem))) as f:
            used |= {s["CustomKernel"]["name"] for s in yaml.safe_load(f)["Solutions"]}
    assert used == {name for name, k in _KERNELS.items() if k[0] == arch}
