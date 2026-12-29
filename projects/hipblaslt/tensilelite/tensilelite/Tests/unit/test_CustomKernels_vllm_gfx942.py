# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx942 vLLM wvSplitK kernels and the 80 CU Range file that routes BF16 TN
GEMMs with one and two tokens to them. test_CustomKernels_vllm_gfx12.py checks
the gfx12 ones, test_CustomKernelMetadata.py the gfx950 ones."""

import os
import re
from copy import deepcopy

import pytest
import yaml

import tensilelite
from logic_corpus import needs_logic_corpus, require_logic_file
from tensilelite.CustomKernels import (
    getCustomKernelConfig,
    readCustomKernelConfig,
    validateCustomKernelMetadata,
)
from tensilelite.resources import custom_kernel_names, custom_kernel_text
from tensilelite.SolutionStructs.Problem import ProblemType

pytestmark = pytest.mark.unit

_CK_ROOT = os.path.join(os.path.dirname(tensilelite.__file__), "CustomKernels")
_KERNELS = {f"wvSplitK_vllm_bf16_tn_n{n}_y2u2_gfx942": n for n in (1, 2)}
_LDS_BYTES = 65536
_ARGS = [
    ("int32", "SizeSum"),
    ("int32", "SizeFree0"),
    ("address", "AddressA"),
    ("address", "AddressB"),
    ("int32", "ComputeUnits"),
    ("int32", "SizeFree1"),
    ("int32", "StrideA0"),
    ("int32", "StrideB0"),
    ("address", "AddressC"),
    ("address", "AddressD"),
    ("float32", "Alpha"),
    ("float32", "Beta"),
    ("int32", "StrideC0"),
    ("int32", "StrideD0"),
]
_LOGIC = "aquavanjaram/gfx942_80cu/{}/aquavanjaram_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml"


def _logic(kind):
    with open(require_logic_file(_LOGIC.format(kind))) as f:
        return yaml.load(f, Loader=yaml.CSafeLoader) if hasattr(yaml, "CSafeLoader") else yaml.safe_load(f)


def test_kernel_names():
    shipped = {n for n in custom_kernel_names() if n.endswith("_gfx942") and "_vllm_" in n}
    assert shipped == set(_KERNELS)


@pytest.mark.parametrize("name", sorted(_KERNELS))
def test_kernel_target_and_code_object(name):
    """gfx942, 64-lane waves, code object v4 like the kernels it is linked with,
    the whole 64 KB of LDS and no scratch, which hipBLASLt does not set up."""
    text = custom_kernel_text(name)
    assert re.search(r'^\s*\.amdgcn_target\s+"amdgcn-amd-amdhsa--gfx942"\s*$', text, re.M)
    assert re.search(r"^\s*\.amdhsa_code_object_version\s+4\s*$", text, re.M)
    assert re.search(rf"^\s*\.amdhsa_group_segment_fixed_size\s+{_LDS_BYTES}\s*$", text, re.M)
    assert re.search(r"^\s*\.amdhsa_private_segment_fixed_size\s+0\s*$", text, re.M)
    assert re.search(r"^\s*\.amdhsa_user_sgpr_kernarg_preload_length\s+14\s*$", text, re.M)


@pytest.mark.parametrize("name", sorted(_KERNELS))
def test_kernel_config(name):
    """TN with n tokens and no bias. Rows past m read the last row and are not
    written, and K past the LDS stage is staged in chunks, so neither has a
    bound. Each row of D is reduced by one wave in the same order wherever it
    falls, so the kernels declare uniformSummationOrder."""
    valid, msg = validateCustomKernelMetadata(name, _CK_ROOT)
    assert valid, msg
    config = getCustomKernelConfig(name, {}, _CK_ROOT)
    pt = config["ProblemType"]
    assert (pt["DataType"], pt["DestDataType"], pt["ComputeDataType"]) == ("b", "b", "s")
    assert (pt["TransposeA"], pt["TransposeB"]) == (True, False)
    assert not pt.get("UseBias") and not pt.get("Activation") and not pt.get("UseScaleAlphaVec")
    assert readCustomKernelConfig(name, _CK_ROOT)["Features"]["SupportsBias"] is False

    assert config["AssertSizeEqual"] == {1: _KERNELS[name], 2: 1}
    assert "AssertSizeGreaterThan" not in config and "AssertSizeLessThan" not in config
    assert config["AssertSummationElementMultiple"] == 8
    assert config["StaggerU"] == 0 and config["WavefrontSize"] == 64
    for tensor in "ABCD":
        assert config[f"AssertStride{tensor}Equal"] == {0: 1}, tensor

    ck = config["CustomKernel"]
    assert ck["grid"] == ["ComputeUnits", "One", "One"]
    assert ck["threads"] == [64, 16, 1]
    assert [(arg["type"], arg["semantic"]) for arg in ck["args"]] == _ARGS
    assert ck["uniformSummationOrder"] is True


@pytest.mark.parametrize("name", sorted(_KERNELS))
def test_args_match_kernarg_layout(name):
    """hipBLASLt packs the arguments from custom.config alone, back to back."""
    lines = custom_kernel_text(name).splitlines()
    start = lines.index("---") + 1
    kernel = yaml.safe_load("\n".join(lines[start : lines.index("...", start)]))["amdhsa.kernels"][0]
    offset = 0
    assert len(kernel[".args"]) == len(_ARGS)
    for (kind, semantic), meta in zip(_ARGS, kernel[".args"]):
        size = 8 if kind == "address" else 4
        assert (meta[".offset"], meta[".size"]) == (offset, size), semantic
        assert (meta[".value_kind"] == "global_buffer") == (kind == "address"), semantic
        offset += size
    assert kernel[".kernarg_segment_size"] == offset


@needs_logic_corpus
def test_range_logic():
    """The Range file has the header and problem type of the plain-GEMM Equality
    file beside it, so both share a placeholder. Keys are [m_min, m_max, n_min,
    n_max, batch_min, batch_max, K_min, K_max], -1 unbounded, and hipBLASLt takes
    the first row that holds the problem, so rows must not overlap."""
    doc, equality = _logic("Range"), _logic("Equality")
    assert doc["LibraryType"] == "Range"
    assert (doc["ArchitectureName"], doc["CUCount"]) == ("gfx942", 80)
    for key in ("ScheduleName", "ArchitectureName", "CUCount", "DeviceNames"):
        assert doc[key] == equality[key], key
    problemType = lambda d: ProblemType(deepcopy(d["ProblemType"]), False).state
    assert problemType(doc) == problemType(equality)

    names = {s["SolutionIndex"]: s["CustomKernel"]["name"] for s in doc["Solutions"]}
    rows = [(key, names[index]) for key, (index, _) in doc["ExactLogic"]]
    assert {name for _, name in rows} == set(names.values()) == set(_KERNELS)
    inf = float("inf")
    span = lambda key, dim: (key[2 * dim], inf if key[2 * dim + 1] == -1 else key[2 * dim + 1])
    for i, (a, _) in enumerate(rows):
        for b, _ in rows[i + 1 :]:
            assert any(span(a, d)[1] < span(b, d)[0] or span(b, d)[1] < span(a, d)[0] for d in range(4)), (a, b)
    for key, name in rows:
        assert span(key, 1) == (_KERNELS[name], _KERNELS[name]) and span(key, 2) == (1, 1), key
    # Equality is searched first, so a size left there would never reach the rows.
    for (m, n, batch, k), _ in equality["ExactLogic"]:
        inside = lambda key: all(lo <= v <= hi for v, (lo, hi) in zip((m, n, batch, k), (span(key, d) for d in range(4))))
        assert not any(inside(key) for key, _ in rows), (m, n, batch, k)


@needs_logic_corpus
def test_range_solutions_match_the_kernels():
    """A solution repeats its kernel's custom.config, and refuses a user split-K
    or WGM override, which the kernels do not take."""
    for s in _logic("Range")["Solutions"]:
        name = s["CustomKernel"]["name"]
        config = getCustomKernelConfig(name, {}, _CK_ROOT)
        for key in ("args", "grid", "threads", "macrotile"):
            assert s["CustomKernel"][key] == config["CustomKernel"][key], (name, key)
        for key in ("AssertSizeEqual", "AssertSummationElementMultiple", "WavefrontSize", "StaggerU"):
            assert s[key] == config[key], (name, key)
        assert s["ISA"] == [9, 4, 2] and s["SolutionNameMin"] == name
        params = s["InternalSupportParams"]
        assert (params["SupportUserGSU"], params["SupportCustomWGM"]) == (False, False), name
