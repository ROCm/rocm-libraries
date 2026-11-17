################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

import itertools
import math
import os
import re
from copy import deepcopy
from pathlib import Path
from textwrap import dedent, indent

import pytest
import yaml

import tensilelite
import tensilelite.CustomKernels as ck_mod
import tensilelite.logic.handle_custom_kernel as hck_mod
from tensilelite.resources import custom_kernel_names, custom_kernel_text
from tensilelite.AddCustomConfig import (
    _fmt_yaml_args,
    _fmt_yaml_inline,
    _fmt_yaml_scalar,
    _parse_tensile_yaml,
    _read_asm_file,
    build_custom_config_yaml,
    inject_custom_config,
)
from tensilelite.Contractions import ASSERT_DIM_MAP_PREDICATES, ProblemPredicate
from tensilelite.Contractions import CustomKernel as ContractionsCustomKernel
from tensilelite.Common.ValidParameters import (
    ASSERT_DIM_MAP_PARAMETERS,
    checkParametersAreValid,
    validParameters,
)
from tensilelite.CustomKernels import (
    _readEmbeddedYaml,
    _buildCustomKernelFromMetadata,
    _metadataArgToCustomArg,
    getCustomKernelConfig,
    getCustomKernelFilepath,
    isCustomKernelConfig,
    iterCustomKernelFiles,
    readCustomKernelConfig,
    validateCustomKernelMetadata,
)
from tensilelite.SolutionStructs.Problem import ProblemType
from tensilelite.Toolchain.Assembly import validateCustomKernelMetadataAtBuild
from tensilelite.ValidateMetadata import validate_all

from logic_corpus import needs_logic_corpus, require_logic_file

pytestmark = pytest.mark.unit


def write_kernel(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    config_block = indent(dedent(config).strip(), "  ")
    path.write_text(
        ".amdgpu_metadata\n"
        "---\n"
        "custom.config:\n"
        f"{config_block}\n"
        "amdhsa.kernels:\n"
        f"  - .name: {path.stem}\n"
        "    .max_flat_workgroup_size: 64\n"
        "    .args:\n"
        "      - .name: D\n"
        "        .size: 8\n"
        "        .offset: 0\n"
        "        .value_kind: global_buffer\n"
        "...\n"
    )


def test_validate_external_requires_full_custom_kernel_fields(tmp_path):
    write_kernel(tmp_path / "external.s", """\
          Source:
            Origin: test
          Version: 1.0.0
          Features: {}
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
          CustomKernel:
            args: []
            macrotile: [16, 16, 16]
            threads: [64, 1, 1]
        """)

    valid, msg = validateCustomKernelMetadata("external", str(tmp_path))

    assert not valid
    assert "CustomKernel.grid" in msg


@pytest.mark.parametrize("value,ok", [("true", True), ("false", True), ("yes_please", False), ("1", False)])
def test_validate_uniform_summation_order_must_be_bool(tmp_path, value, ok):
    """hipBLASLt reads CustomKernel.uniformSummationOrder as a bool, so anything
    else would silently leave the kernel refused under uniform summation order."""
    write_kernel(tmp_path / "external.s", f"""\
          Source:
            Origin: test
          Version: 1.0.0
          Features: {{}}
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {{}}
          MatrixInstruction: [16, 16, 16, 1]
          CustomKernel:
            args: []
            macrotile: [16, 16, 16]
            threads: [64, 1, 1]
            grid: [ComputeUnits, One, One]
            uniformSummationOrder: {value}
        """)

    valid, msg = validateCustomKernelMetadata("external", str(tmp_path))

    assert valid is ok, msg
    if not ok:
        assert "CustomKernel.uniformSummationOrder" in msg


def _rocroller_mx_kernel(unroll_line="unroll: 2", workspace_lines=""):
    return f"""\
          Source:
            Origin: rocroller
          Version: 1.0.0
          Features: {{}}
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType:
            MXBlockA: 32
            MXBlockB: 32
          MatrixInstruction: [16, 16, 128, 1]
          CustomKernel:
            args: []
            macrotile: [16, 16, 128]
            threads: [64, 1, 1]
            grid: [TilesX, TilesY, Batch]
            {unroll_line}
            {workspace_lines}
        """


@pytest.mark.parametrize("unroll_line,ok", [
    ("unroll: 2", True),
    ("unroll: 4", True),
    ("", False),
    ("unroll: 0", False),
    ("unroll: true", False),
    ("unroll: two", False),
])
def test_validate_rocroller_mx_kernel_declares_its_unroll(tmp_path, unroll_line, ok):
    """hipBLASLt's rocRoller-off selector matches a rocRoller MX kernel to
    rocRoller's pick on CustomKernel.unroll and never picks one without it."""
    write_kernel(tmp_path / "rr.s", _rocroller_mx_kernel(unroll_line))

    valid, msg = validateCustomKernelMetadata("rr", str(tmp_path))

    assert valid is ok, msg
    if not ok:
        assert "CustomKernel.unroll" in msg


@pytest.mark.parametrize("occupancy_line,ok", [("occupancy: 2", True), ("", False), ("occupancy: 0", False)])
def test_validate_rocroller_streamk_kernel_declares_its_occupancy(tmp_path, occupancy_line, ok):
    """A rocRoller Stream-K launch reproduces rocRoller's grid only from the
    kernel's declared occupancy."""
    write_kernel(tmp_path / "rr.s", _rocroller_mx_kernel(
        workspace_lines=f"workspaceType: RocRollerStreamK\n            {occupancy_line}"))

    valid, msg = validateCustomKernelMetadata("rr", str(tmp_path))

    assert valid is ok, msg
    if not ok:
        assert "CustomKernel.occupancy" in msg


def test_validate_only_rocroller_mx_kernels_need_an_unroll(tmp_path):
    """Other external kernels, and a rocRoller kernel without MX scales, are
    not served by the rocRoller-off selector."""
    write_kernel(tmp_path / "other.s", _rocroller_mx_kernel("").replace("Origin: rocroller", "Origin: test"))
    write_kernel(tmp_path / "plain.s", _rocroller_mx_kernel("").replace(
        "MXBlockA: 32\n            MXBlockB: 32", "MXBlockA: 0"))

    for name in ("other", "plain"):
        valid, msg = validateCustomKernelMetadata(name, str(tmp_path))
        assert valid, msg


def _kernel_declaring_unroll(origin_line):
    return f"""\
          {origin_line}
          InternalSupportParams:
            KernArgsVersion: 0
          MXScaleFormat: NoSwizzle
          ProblemType: {{MXBlockA: 32, MXBlockB: 32}}
          MatrixInstruction: [16, 16, 128, 1]
          CustomKernel:
            args: []
            macrotile: [16, 16, 128]
            threads: [64, 1, 1]
            grid: [TilesX, TilesY, Batch]
            unroll: 2
        """


@pytest.mark.parametrize("origin_line", ["Source: {Origin: aiter}", "Source: {Origin: RocRoller}", ""])
def test_only_a_rocroller_kernel_may_declare_an_unroll(tmp_path, origin_line):
    """hipBLASLt's rocRoller-off selector serves any custom kernel that declares
    an unroll as a rocRoller kernel, so no other origin may declare one."""
    write_kernel(tmp_path / "k.s", _kernel_declaring_unroll(origin_line))

    with pytest.raises(RuntimeError, match="CustomKernel.unroll"):
        getCustomKernelConfig("k", {}, str(tmp_path))
    valid, msg = validateCustomKernelMetadata("k", str(tmp_path))
    assert not valid
    assert "CustomKernel.unroll (rocRoller kernels only" in msg


def test_a_rocroller_kernel_keeps_its_unroll(tmp_path):
    write_kernel(tmp_path / "k.s", _kernel_declaring_unroll("Source: {Origin: rocroller}"))

    assert getCustomKernelConfig("k", {}, str(tmp_path))["CustomKernel"]["unroll"] == 2
    valid, msg = validateCustomKernelMetadata("k", str(tmp_path))
    assert "CustomKernel.unroll (rocRoller" not in msg


def test_validate_tensile_kernel_only_needs_kern_args_version(tmp_path):
    """TensileLite-generated kernels carry only InternalSupportParams.KernArgsVersion;
    ProblemType and tuning state come from the consuming logic file or test YAML."""
    write_kernel(tmp_path / "tensile.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
        """)

    valid, msg = validateCustomKernelMetadata("tensile", str(tmp_path))

    assert valid, msg


def test_validate_tensile_kernel_missing_kern_args_version_fails(tmp_path):
    write_kernel(tmp_path / "tensile.s", """\
          InternalSupportParams: {}
        """)

    valid, msg = validateCustomKernelMetadata("tensile", str(tmp_path))

    assert not valid
    assert "InternalSupportParams.KernArgsVersion" in msg


def test_build_validation_passes_for_minimal_tensile_kernel(tmp_path):
    write_kernel(tmp_path / "tensile.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
        """)
    kernels = [{"CustomKernel": {"name": "tensile"}}]

    assert validateCustomKernelMetadataAtBuild(kernels, str(tmp_path)) == 0


def test_validate_all_uses_recursive_loader_discovery(tmp_path):
    write_kernel(tmp_path / "nested" / "kernel.s", """\
          Source:
            Origin: test
          InternalSupportParams:
            KernArgsVersion: 0
        """)

    errors, warnings = validate_all(str(tmp_path), strict=True)

    assert len(errors) == 1
    assert warnings == []
    assert "nested" in errors[0]


def test_get_custom_kernel_config_infers_metadata_only_kernel(tmp_path):
    write_kernel(tmp_path / "metadata_only.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
        """)

    config = getCustomKernelConfig("metadata_only", {}, str(tmp_path))

    assert config["CustomKernel"]["name"] == "metadata_only"
    assert config["CustomKernel"]["args"][0]["semantic"] == "AddressD"
    assert config["CustomKernel"]["threads"] == [64, 1, 1]


def test_parse_tensile_yaml_fails_when_kernel_not_found(tmp_path):
    yaml_path = tmp_path / "custom.yaml"
    yaml_path.write_text(dedent("""\
        BenchmarkProblems:
          -
            - OperationType: GEMM
            - ForkParameters:
              - CustomKernel:
                - name: present_kernel
                  args: []
                  macrotile: [16, 16, 16]
                  threads: [64, 1, 1]
                  grid: [TilesX, TilesY, Batch]
        """))

    with pytest.raises(RuntimeError, match="Kernel 'missing_kernel' not found"):
        _parse_tensile_yaml(str(yaml_path), "missing_kernel")


def test_read_asm_file_reports_invalid_metadata_yaml(tmp_path):
    asm_path = tmp_path / "bad.s"
    asm_path.write_text(dedent("""\
        .amdgpu_metadata
        ---
        custom.config: [
        ...
        """))

    with pytest.raises(RuntimeError, match="Failed to parse .amdgpu_metadata YAML"):
        _read_asm_file(str(asm_path))


def test_inject_custom_config_dry_run_does_not_modify_file(tmp_path, capsys):
    asm_path = tmp_path / "dry_run.s"
    asm_path.write_text(dedent("""\
        .amdgpu_metadata
        ---
        amdhsa.kernels: []
        ...
        """))
    before = asm_path.read_text()
    file_info = _read_asm_file(str(asm_path))
    config_yaml = build_custom_config_yaml("test", None)

    assert inject_custom_config(file_info, str(asm_path), config_yaml, dry_run=True)
    assert asm_path.read_text() == before
    assert "custom.config block that would be inserted" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Custom-kernel predicates
# --------------------------------------------------------------------------- #


def test_valid_parameters_accept_size_multiple_256():
    checkParametersAreValid(("AssertFree0ElementMultiple", [256]), validParameters)
    checkParametersAreValid(("AssertFree1ElementMultiple", [256]), validParameters)
    checkParametersAreValid(("AssertSummationElementMultiple", [256]), validParameters)
    checkParametersAreValid(("AssertSizeEqual", [{}, {0: 1}, {0: 1, 1: 4}]), validParameters)
    checkParametersAreValid(("AssertSizeGreaterThan", [{}, {1: 8}]), validParameters)


def test_get_custom_kernel_config_preserves_size_multiple_predicate(tmp_path):
    """AssertFree0/1ElementMultiple: 256 must survive custom.config loading
    so AITER kernels can emit runtime size-multiple predicates."""
    write_kernel(tmp_path / "with_predicate.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
          AssertFree0ElementMultiple: 256
          AssertFree1ElementMultiple: 256
        """)

    config = getCustomKernelConfig("with_predicate", {}, str(tmp_path))

    assert config["AssertFree0ElementMultiple"] == 256
    assert config["AssertFree1ElementMultiple"] == 256


@pytest.mark.parametrize("layout", [None, "Auto"])
def test_get_custom_kernel_config_requires_mx_scale_layout(tmp_path, layout):
    lines = ["InternalSupportParams:", "  KernArgsVersion: 0"]
    if layout:
        lines.append(f"MXScaleFormat: {layout}")
    lines += ["ProblemType: {MXBlockA: 32, MXBlockB: 32}", "MatrixInstruction: [16, 16, 16, 1]"]
    write_kernel(tmp_path / "mx_kernel.s", "\n".join(lines))

    with pytest.raises(RuntimeError, match="MXScaleFormat"):
        getCustomKernelConfig("mx_kernel", {}, str(tmp_path))


def test_get_custom_kernel_config_keeps_declared_mx_scale_layout(tmp_path):
    write_kernel(tmp_path / "mx_kernel.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          MXScaleFormat: HostPreSwizzle
          ProblemType: {MXBlockA: 32, MXBlockB: 32}
          MatrixInstruction: [16, 16, 16, 1]
        """)

    assert getCustomKernelConfig("mx_kernel", {}, str(tmp_path))["MXScaleFormat"] == "HostPreSwizzle"


def test_get_custom_kernel_config_rejects_bad_predicate_value(tmp_path):
    write_kernel(tmp_path / "bad_predicate.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
          AssertFree0ElementMultiple: -1
        """)

    with pytest.raises(Exception, match="AssertFree0ElementMultiple"):
        getCustomKernelConfig("bad_predicate", {}, str(tmp_path))


def test_get_custom_kernel_config_preserves_assert_size_equal(tmp_path):
    write_kernel(tmp_path / "size_equal.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
          AssertSizeEqual: {0: 1}
        """)

    config = getCustomKernelConfig("size_equal", {}, str(tmp_path))

    assert config["AssertSizeEqual"] == {0: 1}


def test_get_custom_kernel_config_rejects_bad_assert_size_equal(tmp_path):
    write_kernel(tmp_path / "bad_size_equal.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
          AssertSizeEqual: 1
        """)

    with pytest.raises(Exception, match="AssertSizeEqual"):
        getCustomKernelConfig("bad_size_equal", {}, str(tmp_path))


def test_problem_predicate_emits_size_multiple_for_assert_free0():
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertFree0ElementMultiple", 256))

    assert pred is not None
    assert pred.tag == "Free0SizeMultiple"
    assert pred.value == 256


def test_problem_predicate_emits_size_multiple_for_assert_free1():
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertFree1ElementMultiple", 256))

    assert pred is not None
    assert pred.tag == "Free1SizeMultiple"
    assert pred.value == 256


def test_problem_predicate_drops_value_one():
    """value==1 means "no constraint" and must not produce a runtime predicate."""
    assert ProblemPredicate.FromOriginalKeyPair(("AssertFree0ElementMultiple", 1)) is None


def test_problem_predicate_emits_size_equal_for_assert_size_equal():
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertSizeEqual", {0: 1}))

    assert pred is not None
    assert pred.tag == "SizeEqual"
    assert pred.index == 0
    assert pred.value == 1
    assert ProblemPredicate.FromOriginalKeyPair(("AssertSizeEqual", {})) is None
    assert ProblemPredicate.FromOriginalKeyPair(("AssertSizeEqual", {0: -1})) is None


def test_problem_predicate_ands_multi_dim_assert_size_equal():
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertSizeEqual", {0: 1, 1: 4}))

    assert pred is not None
    assert pred.tag == "And"
    dims = {(p.index, p.value) for p in pred.value}
    assert dims == {(0, 1), (1, 4)}
    assert all(p.tag == "SizeEqual" for p in pred.value)


def test_problem_predicate_rejects_non_dict_assert_size_equal():
    with pytest.raises(RuntimeError, match="must be a dict"):
        ProblemPredicate.FromOriginalKeyPair(("AssertSizeEqual", 1))
    with pytest.raises(RuntimeError, match="must be a dict"):
        ProblemPredicate.FromOriginalKeyPair(("AssertSizeGreaterThan", 1))


def test_assert_dim_map_registries_agree():
    """A key validated as an {index: value} map must also emit a predicate, or a
    custom.config would accept it and then silently drop the constraint."""
    assert set(ASSERT_DIM_MAP_PARAMETERS) == set(ASSERT_DIM_MAP_PREDICATES)
    assert set(ASSERT_DIM_MAP_PARAMETERS) <= set(validParameters)


def test_problem_predicate_emits_size_greater_than():
    """N > 8 guards the tail fixup, which underflows below one wave tile."""
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertSizeGreaterThan", {1: 8}))

    assert pred is not None
    assert pred.tag == "SizeGreaterThan"
    assert pred.index == 1
    assert pred.value == 8
    assert ProblemPredicate.FromOriginalKeyPair(("AssertSizeGreaterThan", {})) is None


def test_valid_parameters_reject_assert_size_equal_bad_map():
    with pytest.raises(Exception, match="Index must be int"):
        checkParametersAreValid(("AssertSizeEqual", [{"0": 1}]), validParameters)
    with pytest.raises(Exception, match="Index must be >= 0"):
        checkParametersAreValid(("AssertSizeEqual", [{-1: 1}]), validParameters)
    with pytest.raises(Exception, match="Size must be int"):
        checkParametersAreValid(("AssertSizeEqual", [{0: 1.5}]), validParameters)


@pytest.mark.parametrize(
    "key, tag", [("AssertStrideAMultiple", "StrideAMultiple"), ("AssertStrideBMultiple", "StrideBMultiple")]
)
def test_problem_predicate_emits_stride_multiple(key, tag):
    pred = ProblemPredicate.FromOriginalKeyPair((key, {1: 4}))

    assert pred is not None
    assert pred.tag == tag
    assert pred.index == 1
    assert pred.value == 4
    assert ProblemPredicate.FromOriginalKeyPair((key, {})) is None
    assert ProblemPredicate.FromOriginalKeyPair((key, {1: -1})) is None
    with pytest.raises(RuntimeError, match="must be a dict"):
        ProblemPredicate.FromOriginalKeyPair((key, 4))
    with pytest.raises(RuntimeError, match="Multiple must be > 0"):
        ProblemPredicate.FromOriginalKeyPair((key, {1: 0}))


def _write_minimal_yaml_with_predicate(yaml_path, predicate_value):
    yaml_path.write_text(dedent(f"""\
        BenchmarkProblems:
          -
            - OperationType: GEMM
            - ForkParameters:
              - CustomKernel:
                - name: predicated_kernel
                  args: []
                  macrotile: [256, 256, 64]
                  threads: [256, 1, 1]
                  grid: [TilesX, TilesY, One]
              - AssertFree0ElementMultiple: {predicate_value}
        """))


def test_parse_tensile_yaml_copies_single_valued_predicate(tmp_path):
    yaml_path = tmp_path / "predicate.yaml"
    _write_minimal_yaml_with_predicate(yaml_path, "[256]")

    config = _parse_tensile_yaml(str(yaml_path), "predicated_kernel")

    assert config["AssertFree0ElementMultiple"] == 256


def test_parse_tensile_yaml_copies_assert_size_equal(tmp_path):
    yaml_path = tmp_path / "size_equal.yaml"
    yaml_path.write_text(dedent("""\
        BenchmarkProblems:
          -
            - OperationType: GEMM
            - ForkParameters:
              - CustomKernel:
                - name: predicated_kernel
                  args: []
                  macrotile: [256, 256, 64]
                  threads: [256, 1, 1]
                  grid: [TilesX, TilesY, One]
              - AssertSizeEqual: [{0: 1}]
        """))

    config = _parse_tensile_yaml(str(yaml_path), "predicated_kernel")

    assert config["AssertSizeEqual"] == {0: 1}


def test_predicate_keys_round_trip_from_yaml_to_loader(tmp_path):
    yaml_path = tmp_path / "predicate_keys.yaml"
    yaml_path.write_text(dedent("""\
        BenchmarkProblems:
          -
            - OperationType: GEMM
            - ForkParameters:
              - CustomKernel:
                - name: predicated_kernel
                  args: []
                  macrotile: [256, 256, 64]
                  threads: [256, 1, 1]
                  grid: [TilesX, TilesY, One]
              - AssertStrideAMultiple: [{1: 4}]
              - AssertStrideBMultiple: [{1: 4}]
              - AssertTensorBytesLessThan: [2147483648]
              - AssertAnySizeLessThan: [{0: 5, 1: 5}]
              - AssertMXScalesPreSwizzled: [True]
        """))

    config = _parse_tensile_yaml(str(yaml_path), "predicated_kernel")
    rendered = build_custom_config_yaml(origin="test", config=config)

    assert "AssertStrideAMultiple: { 1: 4 }" in rendered
    assert "AssertStrideBMultiple: { 1: 4 }" in rendered
    assert "AssertTensorBytesLessThan: 2147483648" in rendered
    assert "AssertAnySizeLessThan: { 0: 5, 1: 5 }" in rendered
    assert "AssertMXScalesPreSwizzled: true" in rendered

    write_kernel(tmp_path / "predicate_keys.s", f"""\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {{}}
          MatrixInstruction: [16, 16, 16, 1]
          AssertStrideAMultiple: {config["AssertStrideAMultiple"]}
          AssertStrideBMultiple: {config["AssertStrideBMultiple"]}
          AssertTensorBytesLessThan: {config["AssertTensorBytesLessThan"]}
          AssertAnySizeLessThan: {config["AssertAnySizeLessThan"]}
          AssertMXScalesPreSwizzled: {config["AssertMXScalesPreSwizzled"]}
        """)
    loaded = getCustomKernelConfig("predicate_keys", {}, str(tmp_path))

    assert loaded["AssertStrideAMultiple"] == {1: 4}
    assert loaded["AssertStrideBMultiple"] == {1: 4}
    assert loaded["AssertTensorBytesLessThan"] == 2147483648
    assert loaded["AssertAnySizeLessThan"] == {0: 5, 1: 5}
    assert loaded["AssertMXScalesPreSwizzled"] is True


def test_mx_scale_format_round_trips_from_yaml_to_loader(tmp_path):
    yaml_path = tmp_path / "mx_scale_format.yaml"
    yaml_path.write_text(dedent("""\
        BenchmarkProblems:
          -
            - OperationType: GEMM
            - ForkParameters:
              - CustomKernel:
                - name: swizzled_kernel
                  args: []
                  macrotile: [256, 256, 64]
                  threads: [256, 1, 1]
                  grid: [TilesX, TilesY, One]
              - MXScaleFormat: [HostPreSwizzle]
        """))

    config = _parse_tensile_yaml(str(yaml_path), "swizzled_kernel")
    rendered = build_custom_config_yaml(origin="test", config=config)

    assert "MXScaleFormat: HostPreSwizzle" in rendered

    write_kernel(tmp_path / "swizzled_kernel.s", f"""\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {{}}
          MatrixInstruction: [16, 16, 16, 1]
          MXScaleFormat: {config["MXScaleFormat"]}
        """)
    write_kernel(tmp_path / "plain_kernel.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
        """)

    swizzled = getCustomKernelConfig("swizzled_kernel", {}, str(tmp_path))
    plain = getCustomKernelConfig("plain_kernel", {}, str(tmp_path))

    assert swizzled["MXScaleFormat"] == "HostPreSwizzle"
    assert plain.get("MXScaleFormat", "NoSwizzle") == "NoSwizzle"


def test_parse_tensile_yaml_rejects_multi_valued_predicate(tmp_path):
    yaml_path = tmp_path / "multi_predicate.yaml"
    _write_minimal_yaml_with_predicate(yaml_path, "[128, 256]")

    with pytest.raises(RuntimeError, match="single-valued ForkParameter"):
        _parse_tensile_yaml(str(yaml_path), "predicated_kernel")


def test_parse_tensile_yaml_rejects_scalar_predicate(tmp_path):
    yaml_path = tmp_path / "scalar_predicate.yaml"
    _write_minimal_yaml_with_predicate(yaml_path, "256")

    with pytest.raises(RuntimeError, match="single-valued ForkParameter"):
        _parse_tensile_yaml(str(yaml_path), "predicated_kernel")


def test_parse_tensile_yaml_rejects_bad_predicate_value(tmp_path):
    yaml_path = tmp_path / "bad_predicate.yaml"
    _write_minimal_yaml_with_predicate(yaml_path, "[0]")

    with pytest.raises(Exception, match="Invalid parameter value: AssertFree0ElementMultiple"):
        _parse_tensile_yaml(str(yaml_path), "predicated_kernel")


def test_build_custom_config_yaml_emits_predicate_after_mi():
    config = {
        "ProblemType": {"OperationType": "GEMM"},
        "MatrixInstruction": [16, 16, 16, 1],
        "CustomKernel": {
            "args": [],
            "macrotile": [256, 256, 64],
            "threads": [256, 1, 1],
            "grid": ["TilesX", "TilesY", "One"],
        },
        "AssertFree0ElementMultiple": 256,
        "AssertFree1ElementMultiple": 256,
        "AssertSizeEqual": {0: 1},
        "AssertSizeGreaterThan": {1: 8},
        "StaggerU": 0,
        "WavefrontSize": 64,
    }

    rendered = build_custom_config_yaml(origin="test", config=config)

    mi_idx = rendered.index("MatrixInstruction:")
    f0_idx = rendered.index("AssertFree0ElementMultiple:")
    f1_idx = rendered.index("AssertFree1ElementMultiple:")
    size_idx = rendered.index("AssertSizeEqual:")
    stagger_idx = rendered.index("StaggerU:")
    wf_idx = rendered.index("WavefrontSize:")

    assert mi_idx < f0_idx < wf_idx
    assert mi_idx < f1_idx < wf_idx
    assert mi_idx < size_idx < wf_idx
    assert mi_idx < stagger_idx < wf_idx
    assert "AssertFree0ElementMultiple: 256" in rendered
    assert "AssertFree1ElementMultiple: 256" in rendered
    assert "AssertSizeEqual: { 0: 1 }" in rendered
    assert "AssertSizeGreaterThan: { 1: 8 }" in rendered
    assert "StaggerU: 0" in rendered


# --------------------------------------------------------------------------- #
# AddCustomConfig YAML formatting helpers
# --------------------------------------------------------------------------- #


def test_fmt_yaml_scalar_bool_none_int():
    assert _fmt_yaml_scalar(True) == "true"
    assert _fmt_yaml_scalar(False) == "false"
    assert _fmt_yaml_scalar(None) == "null"
    assert _fmt_yaml_scalar(7) == "7"


def test_fmt_yaml_inline_list_dict_scalar_nested():
    assert _fmt_yaml_inline([1, 2, 3]) == "[1, 2, 3]"
    assert _fmt_yaml_inline({"a": 1, "b": True}) == "{ a: 1, b: true }"
    assert _fmt_yaml_inline("TilesX") == "TilesX"
    assert _fmt_yaml_inline([{"k": [1, 2]}]) == "[{ k: [1, 2] }]"


def test_fmt_yaml_args_empty_single_multiple():
    assert _fmt_yaml_args([]) == "args: []"

    single = _fmt_yaml_args([{"type": "address", "semantic": "AddressD"}])
    assert single == "    args: [ { type: address, semantic: AddressD } ]"

    three = _fmt_yaml_args([
        {"type": "address", "semantic": "AddressD"},
        {"type": "uint32", "semantic": "SizeFree0"},
        {"type": "uint32", "semantic": "SizeFree1"},
    ])
    lines = three.split("\n")
    assert len(lines) == 3
    assert lines[0].startswith("    args: [ { type: address, semantic: AddressD },")
    assert lines[1].strip() == "{ type: uint32, semantic: SizeFree0 },"  # middle arm
    assert lines[2].strip() == "{ type: uint32, semantic: SizeFree1 } ]"


# --------------------------------------------------------------------------- #
# build_custom_config_yaml variants
# --------------------------------------------------------------------------- #


def test_build_config_provenance_only():
    out = build_custom_config_yaml("aiter", None, repository="http://x", version="2.0")
    assert "Origin: aiter" in out
    assert 'Repository: "http://x"' in out
    assert "Version: 2.0" in out
    assert "SupportsBias: false" in out
    assert "KernArgsVersion: 0" in out
    assert "WavefrontSize: 64" in out
    assert "ProblemType:" not in out
    assert "CustomKernel:" not in out
    assert "MatrixInstruction:" not in out


def test_build_config_features_and_isp_overrides():
    config = {
        "Features": {"SupportsBias": True},
        "InternalSupportParams": {"KernArgsVersion": 2, "UseUniversalArgs": True},
        "WavefrontSize": 32,
    }
    out = build_custom_config_yaml("wave", config)
    assert "SupportsBias: true" in out
    assert "SupportsUserArgs: false" in out  # defaulted flag
    assert "KernArgsVersion: 2" in out
    assert "UseUniversalArgs: True" in out
    assert "WavefrontSize: 32" in out


def test_build_config_mi_without_macrotile_no_enable():
    out = build_custom_config_yaml("aiter", {"MatrixInstruction": [16, 16, 16, 1]})
    assert "MatrixInstruction: [16, 16, 16, 1]" in out
    assert "EnableMatrixInstruction" not in out
    assert "MIWaveTile" not in out


def test_build_config_full_mi_emits_wavetile():
    config = {
        "MatrixInstruction": [16, 16, 16, 1],
        "CustomKernel": {"macrotile": [256, 256, 64], "threads": [256, 1, 1]},
        "WavefrontSize": 64,
    }
    out = build_custom_config_yaml("aiter", config)
    assert "EnableMatrixInstruction: True" in out
    assert "MIWaveTile:" in out


# --------------------------------------------------------------------------- #
# _parse_tensile_yaml error / edge branches
# --------------------------------------------------------------------------- #


def test_parse_tensile_yaml_malformed_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("BenchmarkProblems: [\n")
    with pytest.raises(RuntimeError, match="Failed to parse TensileLite YAML"):
        _parse_tensile_yaml(str(p))


def test_parse_tensile_yaml_missing_benchmark_problems(tmp_path):
    p = tmp_path / "nobp.yaml"
    p.write_text("GlobalParameters: {}\n")
    with pytest.raises(RuntimeError, match="does not contain BenchmarkProblems"):
        _parse_tensile_yaml(str(p))


def test_parse_tensile_yaml_no_custom_kernel(tmp_path):
    p = tmp_path / "nock.yaml"
    p.write_text(dedent("""\
        BenchmarkProblems:
          -
            - OperationType: GEMM
            - ForkParameters:
              - MatrixInstruction:
                - [16, 16, 16, 1]
        """))
    with pytest.raises(RuntimeError, match="No CustomKernel entry found"):
        _parse_tensile_yaml(str(p))


def test_parse_tensile_yaml_first_kernel_with_mi_and_wavefront(tmp_path):
    p = tmp_path / "ok.yaml"
    p.write_text(dedent("""\
        BenchmarkProblems:
          -
            - OperationType: GEMM
            - ForkParameters:
              - CustomKernel:
                - name: first_kernel
                  args: []
                  macrotile: [16, 16, 16]
                  threads: [64, 1, 1]
                  grid: [TilesX, TilesY, Batch]
              - MatrixInstruction:
                - [16, 16, 16, 1]
              - WavefrontSize:
                - 32
        """))

    config = _parse_tensile_yaml(str(p))  # kernel_name=None -> first kernel

    assert "CustomKernel" in config
    assert "name" not in config["CustomKernel"]
    assert config["MatrixInstruction"] == [16, 16, 16, 1]
    assert config["WavefrontSize"] == 32


# --------------------------------------------------------------------------- #
# _read_asm_file detection + edges
# --------------------------------------------------------------------------- #


def test_read_asm_file_detects_threads_and_wavefront(tmp_path):
    p = tmp_path / "k.s"
    p.write_text(dedent("""\
        .amdgpu_metadata
        ---
        amdhsa.kernels:
          - .name: k
            .reqd_workgroup_size: [256, 1, 1]
            .wavefront_size: 64
        ...
        """))

    info = _read_asm_file(str(p))

    assert info["detected"]["threads"] == [256, 1, 1]
    assert info["detected"]["wavefront_size"] == 64
    assert info["has_custom_config"] is False
    assert info["insert_idx"] is not None
    assert info["origin"] == tmp_path.name


def test_read_asm_file_flags_existing_custom_config(tmp_path):
    p = tmp_path / "k.s"
    p.write_text(dedent("""\
        .amdgpu_metadata
        ---
        custom.config:
          InternalSupportParams:
            KernArgsVersion: 0
        amdhsa.kernels: []
        ...
        """))

    assert _read_asm_file(str(p))["has_custom_config"] is True


def test_read_asm_file_no_metadata_section(tmp_path):
    p = tmp_path / "k.s"
    p.write_text("s_nop 0\ns_endpgm\n")

    info = _read_asm_file(str(p))

    assert info["insert_idx"] is None
    assert info["detected"] == {}


# --------------------------------------------------------------------------- #
# inject_custom_config real write + no-section
# --------------------------------------------------------------------------- #


def test_inject_custom_config_writes_block(tmp_path):
    p = tmp_path / "k.s"
    p.write_text(dedent("""\
        .amdgpu_metadata
        ---
        amdhsa.kernels: []
        ...
        """))
    info = _read_asm_file(str(p))

    assert inject_custom_config(info, str(p), build_custom_config_yaml("test", None))
    assert "custom.config:" in p.read_text()


def test_inject_custom_config_no_section_returns_false(tmp_path, capsys):
    p = tmp_path / "k.s"
    p.write_text("s_nop 0\n")
    info = _read_asm_file(str(p))

    assert inject_custom_config(info, str(p), "custom.config:\n  x: 1") is False
    assert "No .amdgpu_metadata" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# CustomKernels._metadataArgToCustomArg semantic mapping
# --------------------------------------------------------------------------- #


def _meta_arg(name, size=4, value_kind="by_value"):
    return {".name": name, ".size": size, ".value_kind": value_kind}


def test_metadata_arg_global_buffer_is_address():
    assert _metadataArgToCustomArg(_meta_arg("D", 8, "global_buffer")) == {
        "type": "address", "semantic": "AddressD"
    }


def test_metadata_arg_size8_is_float64():
    assert _metadataArgToCustomArg(_meta_arg("beta", 8)) == {
        "type": "float64", "semantic": "Beta"
    }


def test_metadata_arg_default_uint32():
    assert _metadataArgToCustomArg(_meta_arg("alpha", 4)) == {
        "type": "uint32", "semantic": "Alpha"
    }


def test_metadata_arg_cucount_is_compute_units():
    assert _metadataArgToCustomArg(_meta_arg("cuCount", 4))["semantic"] == "ComputeUnits"
    assert _metadataArgToCustomArg(_meta_arg("ComputeUnits", 4))["semantic"] == "ComputeUnits"


def test_metadata_arg_activation_index():
    assert _metadataArgToCustomArg(_meta_arg("activationAlpha", 4)) == {
        "type": "float32", "semantic": "ActivationArg"
    }
    assert _metadataArgToCustomArg(_meta_arg("activationBeta", 8)) == {
        "type": "float64", "semantic": "ActivationArg", "index": 1
    }


def test_metadata_arg_regex_semantics():
    assert _metadataArgToCustomArg(_meta_arg("SizesFree0"))["semantic"] == "SizeFree0"
    assert _metadataArgToCustomArg(_meta_arg("SizesSum0"))["semantic"] == "SizeSum"
    assert _metadataArgToCustomArg(_meta_arg("SizesSum1"))["semantic"] == "SizeSum1"
    assert _metadataArgToCustomArg(_meta_arg("strideA0"))["semantic"] == "StrideA0"
    assert _metadataArgToCustomArg(_meta_arg("strideMetadata0"))["semantic"] == "StrideMetadata0"
    assert _metadataArgToCustomArg(_meta_arg("StrideE0"))["semantic"] == "StrideE0"


@pytest.mark.parametrize("alg", [1, 2])
def test_metadata_arg_magic_size_name_carries_algorithm(alg):
    number = _metadataArgToCustomArg(_meta_arg("MagicNumberSizeAlg%dI" % alg))
    shift = _metadataArgToCustomArg(_meta_arg("MagicShiftSizeAlg%dJ" % alg))
    assert number["semantic"] == "MagicNumberSizeAlg%d" % alg and number["index"] == 0
    assert shift["semantic"] == "MagicShiftSizeAlg%d" % alg and shift["index"] == 1


@pytest.mark.parametrize("name", ["MagicNumberSizeI", "MagicShiftSizeJ",
                                  "MagicNumberSizeAlg0I", "MagicNumberSizeAlg3I"])
def test_metadata_arg_magic_size_without_a_supported_algorithm_raises(name):
    # A name that does not say which algorithm packed the value is not guessed.
    with pytest.raises(RuntimeError, match="Unknown amdgpu_metadata arg name"):
        _metadataArgToCustomArg(_meta_arg(name))


def test_metadata_arg_streamk_dynamic_semantics():
    assert _metadataArgToCustomArg(_meta_arg("TotalItems"))["semantic"] == "TotalItems"
    assert _metadataArgToCustomArg(_meta_arg("SKTiles"))["semantic"] == "SKTiles"
    assert _metadataArgToCustomArg(_meta_arg("SKSplit"))["semantic"] == "SKSplit"
    assert _metadataArgToCustomArg(_meta_arg("SKItersPerWI"))["semantic"] == "SKItersPerWI"
    assert _metadataArgToCustomArg(_meta_arg("SKGrid"))["semantic"] == "SKGrid"


def test_metadata_arg_missing_field_raises():
    with pytest.raises(RuntimeError, match="missing required field"):
        _metadataArgToCustomArg({".name": "D"})


def test_metadata_arg_unknown_name_raises():
    with pytest.raises(RuntimeError, match="Unknown amdgpu_metadata arg name"):
        _metadataArgToCustomArg(_meta_arg("totallyBogusArg"))


# --------------------------------------------------------------------------- #
# validate_all (non-strict) + validateCustomKernelMetadataAtBuild branches
# --------------------------------------------------------------------------- #


def test_validate_all_non_strict_reports_warnings(tmp_path):
    write_kernel(tmp_path / "bad.s", """\
          Source:
            Origin: test
          InternalSupportParams:
            KernArgsVersion: 0
        """)

    errors, warnings = validate_all(str(tmp_path), strict=False)

    assert errors == []
    assert len(warnings) == 1


def test_validate_at_build_counts_issues_and_dedups(tmp_path):
    write_kernel(tmp_path / "good.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
        """)
    write_kernel(tmp_path / "bad.s", """\
          InternalSupportParams: {}
        """)
    kernels = [
        {"CustomKernel": {"name": "good"}},
        {"CustomKernel": {"name": "bad"}},
        {"CustomKernel": {"name": "good"}},  # duplicate -> validated once
        {"SomethingElse": 1},                # no CustomKernel -> skipped
        {"CustomKernel": {"name": ""}},      # empty name -> skipped
    ]

    assert validateCustomKernelMetadataAtBuild(kernels, str(tmp_path)) == 1


# --------------------------------------------------------------------------- #
# HandleCustomKernel branch coverage
# --------------------------------------------------------------------------- #


def test_handle_custom_kernel_uses_mapping_name(monkeypatch):
    monkeypatch.setattr(
        hck_mod, "getCustomKernelConfig",
        lambda name, isp, directory=None, *, problemType=None: {"MatrixInstruction": [16, 16, 16, 1]},
    )
    sol = {"CustomKernel": {"name": "k0"}}

    out, is_custom = hck_mod.handleCustomKernel(sol, {})

    assert is_custom is True
    assert out["MatrixInstruction"] == [16, 16, 16, 1]


def test_handle_custom_kernel_skips_on_config_error(monkeypatch, capsys):
    def _raise(name, isp, directory=None, *, problemType=None):
        raise RuntimeError("missing custom.config")

    monkeypatch.setattr(hck_mod, "getCustomKernelConfig", _raise)
    sol = {"CustomKernelName": "k0"}

    out, is_custom = hck_mod.handleCustomKernel(sol, {})

    assert is_custom is False
    assert out is sol


# --------------------------------------------------------------------------- #
# CustomKernels._buildCustomKernelFromMetadata: grid selection + error branches
# --------------------------------------------------------------------------- #

_D_ARG = {".name": "D", ".size": 8, ".value_kind": "global_buffer"}
_NUMWG_ARG = {".name": "numWG", ".size": 4, ".value_kind": "by_value"}


def _kernel_yaml(args, name="k"):
    return {"amdhsa.kernels": [{".name": name, ".max_flat_workgroup_size": 256, ".args": args}]}


def test_build_from_metadata_no_kernels_raises():
    with pytest.raises(RuntimeError, match="no amdhsa.kernels entries"):
        _buildCustomKernelFromMetadata("k", {}, {"MatrixInstruction": [16, 16, 16, 1]})


def test_build_from_metadata_no_args_raises():
    full = {"amdhsa.kernels": [{".name": "k"}]}
    with pytest.raises(RuntimeError, match="no .args"):
        _buildCustomKernelFromMetadata("k", full, {"MatrixInstruction": [16, 16, 16, 1]})


@pytest.mark.parametrize("batched", [False, True])
def test_build_from_metadata_streamk_grid_excludes_batch(batched):
    ck = _buildCustomKernelFromMetadata(
        "k", _kernel_yaml([_D_ARG]),
        {"MatrixInstruction": [16, 16, 16, 1], "TileProcessingStrategy": "StreamK",
         "WorkAssignment": "StaticGrid", "ProblemType": {"Batched": batched}},
    )
    assert ck["grid"] == ["StreamKNoBatch", "One", "One"]


_SK3_TF32_KERNELS = [
    "Custom_Cijk_Ailk_Bljk_S_MX_B_BIAS_HA_S_SAV_NTD_SK3_UserArgs_MT256x256x32_MI16x16x1_shortname0_gfx950",
    "Custom_Cijk_Ailk_Bjlk_S_MX_B_BIAS_HA_S_SAV_NTD_SK3_UserArgs_MT256x256x32_MI16x16x1_shortname0_gfx950",
    "Custom_Cijk_Alik_Bljk_S_MX_B_BIAS_HA_S_SAV_NTD_SK3_UserArgs_MT256x256x32_MI16x16x1_shortname0_gfx950",
]


@pytest.mark.parametrize("name", _SK3_TF32_KERNELS)
def test_sk3_tf32_custom_kernel_launches_batch_inclusive_grid(name):
    # The host's sk.grid already counts every batch's tiles, and these kernels
    # index the flat problem-wide tile space from WorkGroup0. StreamKWithBatch
    # would launch sk.grid * batch work groups, which overflows the 32-bit
    # global work size for large batch counts.
    config = getCustomKernelConfig(name, {})
    assert config["CustomKernel"]["grid"] == ["StreamKNoBatch", "One", "One"]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("num_workgroups_arg", [False, True])
def test_build_from_metadata_persistent_data_parallel_grid(batched, num_workgroups_arg):
    args = [_D_ARG] + ([_NUMWG_ARG] if num_workgroups_arg else [])
    ck = _buildCustomKernelFromMetadata(
        "k", _kernel_yaml(args),
        {"MatrixInstruction": [16, 16, 16, 1], "TileProcessingStrategy": "DataParallel",
         "WorkAssignment": "StaticGrid", "ProblemType": {"Batched": batched}},
    )
    assert ck["grid"] == ["PersistentGrid", "One", "One"]


def test_prebuilt_custom_config_preserves_persistent_policy_and_layout(tmp_path):
    write_kernel(tmp_path / "persistent.s", """
        InternalSupportParams:
          KernArgsVersion: 2
          PersistentLoopArgsVersion: 0
        TileProcessingStrategy: DataParallel
        WorkAssignment: StaticGrid
    """)
    config = getCustomKernelConfig("persistent", {}, str(tmp_path))
    assert config["TileProcessingStrategy"] == "DataParallel"
    assert config["WorkAssignment"] == "StaticGrid"
    assert config["InternalSupportParams"]["KernArgsVersion"] == 2
    assert config["InternalSupportParams"]["PersistentLoopArgsVersion"] == 0
    assert config["CustomKernel"]["name"] == "persistent"
    assert config["CustomKernel"]["grid"] == ["PersistentGrid", "One", "One"]


@pytest.mark.parametrize("old,new,value", [
    ("StreamKXCCMapping", "PersistentXCCMapping", 2),
    ("StreamKWorkStealing", "WorkQueueStealing", 1),
])
def test_custom_shared_controls_survive_until_policy_inheritance(tmp_path, old, new, value):
    for suffix, extra in (("old", ""), ("equal", f"{new}: {value}")):
        name = f"shared_{suffix}"
        write_kernel(tmp_path / f"{name}.s", f"""
            InternalSupportParams:
              KernArgsVersion: 2
            {old}: {value}
            {extra}
        """)
        config = getCustomKernelConfig(name, {}, str(tmp_path))
        assert config[new] == value
        assert old not in config
        assert "TileProcessingStrategy" not in config
    write_kernel(tmp_path / "conflict.s", f"""
        InternalSupportParams:
          KernArgsVersion: 2
        {old}: {value}
        {new}: 0
    """)
    with pytest.raises(ValueError, match=f"Conflicting {old} and {new}"):
        getCustomKernelConfig("conflict", {}, str(tmp_path))


def test_custom_config_rejects_unknown_persistent_argument_layout(tmp_path):
    write_kernel(tmp_path / "unknown_layout.s", """
        InternalSupportParams:
          KernArgsVersion: 3
          PersistentLoopArgsVersion: 9
    """)
    with pytest.raises(ValueError, match="Unsupported PersistentLoopArgsVersion"):
        getCustomKernelConfig("unknown_layout", {}, str(tmp_path))


def test_build_from_metadata_numworkgroups_grid():
    ck = _buildCustomKernelFromMetadata(
        "k", _kernel_yaml([_NUMWG_ARG, _D_ARG]),
        {"MatrixInstruction": [16, 16, 16, 1]},
    )
    assert ck["grid"][0] == "TilesXYBatchGSU"


@pytest.mark.parametrize("segment, padding", [(16, 4), (12, None)])
def test_build_from_metadata_pads_trailing_group_size(segment, padding):
    """The kernarg segment can end past the trailing groupSize; the gap is padding."""
    full = _kernel_yaml([dict(_D_ARG, **{".offset": 0}),
                         {".name": "groupSize", ".size": 4, ".offset": 8,
                          ".value_kind": "by_value"}])
    full["amdhsa.kernels"][0][".kernarg_segment_size"] = segment
    ck = _buildCustomKernelFromMetadata("k", full, {"MatrixInstruction": [16, 16, 16, 1]})
    assert ck["args"][-1]["semantic"] == "ScaleBlockSizeA"
    assert ck["args"][-1].get("padding") == padding


def test_build_from_metadata_default_multidim_grid():
    # Version 0 split-K kernels need one work group per GSU slice along Y.
    ck = _buildCustomKernelFromMetadata(
        "k", _kernel_yaml([_D_ARG]), {"MatrixInstruction": [16, 16, 16, 1]}
    )
    assert ck["grid"] == ["TilesX", "TilesYGSU", "Batch"]


@pytest.mark.parametrize("name", ["foreign_WGM", "foreign_WGM_"])
def test_build_from_metadata_wgm_name_without_rocroller_args_stays_multidim(name):
    ck = _buildCustomKernelFromMetadata(
        name, _kernel_yaml([_D_ARG]), {"MatrixInstruction": [16, 16, 16, 1]}
    )
    assert ck["grid"] == ["TilesX", "TilesYGSU", "Batch"]


def test_build_from_metadata_rocroller_wgm_args_flatten_workgroup_x():
    wgm = {
        "type": "CommandArgument",
        "name": "WGM",
        ".size": 4,
        ".value_kind": "by_value",
    }
    magic = {
        ".name": "MagicMultiple_22",
        ".size": 4,
        ".value_kind": "by_value",
        ".variableType": {"dataType": "Int32"},
        ".expression": {"type": "MagicMultiple", "arg": wgm},
    }
    ck = _buildCustomKernelFromMetadata(
        "not_named_for_wgm",
        _kernel_yaml([magic, _D_ARG]),
        {"MatrixInstruction": [16, 16, 16, 1]},
    )
    assert ck["grid"] == ["TilesXY", "One", "Batch"]


def test_build_from_metadata_macrotile_name_fallback():
    # No MatrixInstruction -> computed macrotile is 0, so it falls back to the
    # MTxxx token parsed out of the kernel name.
    ck = _buildCustomKernelFromMetadata("foo_MT128x256x64_bar", _kernel_yaml([_D_ARG]), {})
    assert ck["macrotile"] == [128, 256, 64]


def test_build_from_metadata_does_not_read_a_rocroller_tile_name():
    # A rocRoller capture declares its tile in custom.config; the WGT_ token in
    # its name is not a source for it.
    ck = _buildCustomKernelFromMetadata(
        "RR_GEMM_TN_FP8_FP8_Float_Float_Float_WGT_128x256x64_UR_2", _kernel_yaml([_D_ARG]), {}
    )
    assert ck["macrotile"] == [0, 0, 0]


# --------------------------------------------------------------------------- #
# validateCustomKernelMetadata edge branches
# --------------------------------------------------------------------------- #


def test_validate_metadata_no_custom_config_reports_unreadable(tmp_path):
    p = tmp_path / "raw.s"
    p.write_text(".amdgpu_metadata\n---\namdhsa.kernels: []\n...\n")  # no custom.config

    valid, msg = validateCustomKernelMetadata("raw", str(tmp_path))

    assert not valid
    assert "Cannot read custom.config" in msg


def test_validate_metadata_internal_support_params_not_mapping(tmp_path):
    write_kernel(tmp_path / "k.s", """\
          InternalSupportParams: not_a_dict
        """)

    valid, msg = validateCustomKernelMetadata("k", str(tmp_path))

    assert not valid
    assert "InternalSupportParams (mapping)" in msg


def test_validate_metadata_custom_kernel_not_mapping(tmp_path):
    write_kernel(tmp_path / "k.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          CustomKernel: not_a_dict
        """)

    valid, msg = validateCustomKernelMetadata("k", str(tmp_path))

    assert not valid
    assert "CustomKernel (mapping)" in msg


def test_validate_external_allows_individual_dynamic_semantics(tmp_path):
    write_kernel(tmp_path / "external.s", """\
          Source:
            Origin: test
          Version: 1.0.0
          Features: {}
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
          CustomKernel:
            args:
              - {type: uint32, semantic: SKSplit}
              - {type: uint32, semantic: SKItersPerWI}
            macrotile: [16, 16, 16]
            threads: [64, 1, 1]
            grid: [TilesX, TilesY, One]
        """)

    valid, msg = validateCustomKernelMetadata("external", str(tmp_path))

    assert valid, msg

# --------------------------------------------------------------------------- #
# Remaining CustomKernels branch coverage
# --------------------------------------------------------------------------- #


def test_is_custom_kernel_config_generated_is_false():
    # A generated (Tensile-emitted) CustomKernel mapping is NOT treated as a
    # handwritten custom kernel.
    assert isCustomKernelConfig({"CustomKernel": {"name": "k", "generated": True}}) is False
    assert isCustomKernelConfig({"CustomKernel": {"name": "k"}}) is True


def test_get_custom_kernel_filepath_recursive_fallback(tmp_path):
    # When no flat <dir>/<name>.s exists, the loader searches subdirectories.
    nested = tmp_path / "aiter"
    nested.mkdir()
    write_kernel(nested / "k.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
        """)
    assert getCustomKernelFilepath("k", str(tmp_path)) == str(nested / "k.s")


def test_read_custom_kernel_config_non_mapping_raises(tmp_path):
    p = tmp_path / "k.s"
    p.write_text(".amdgpu_metadata\n---\ncustom.config:\n  - 1\n  - 2\n...\ns_nop 0\n")
    with pytest.raises(RuntimeError, match="must be a YAML mapping"):
        readCustomKernelConfig("k", str(tmp_path))

def _write_metadata(path, yaml_text):
    path.write_text(".amdgpu_metadata\n---\n" + dedent(yaml_text) + "...\ns_nop 0\n")

def test_read_custom_kernel_config_parses_only_the_config_section(tmp_path):
    # The rest of the metadata can be 1 MB of rocRoller kernel graph, so only
    # custom.config is parsed. A broken amdhsa section is not noticed by this
    # read; parsing the whole block still reports it.
    _write_metadata(tmp_path / "k.s", """\
        custom.config:
          InternalSupportParams:
            KernArgsVersion: 0
        amdhsa.kernels: [unclosed
        """)
    expected = {"InternalSupportParams": {"KernArgsVersion": 0}}
    assert readCustomKernelConfig("k", str(tmp_path)) == expected
    with pytest.raises(RuntimeError, match="Failed to parse YAML"):
        _readEmbeddedYaml("k", str(tmp_path))

def test_read_custom_kernel_config_entry_with_comments_blank_lines_and_neighbours(tmp_path):
    _write_metadata(tmp_path / "k.s", """\
        amdhsa.version: [1, 2]
        custom.config:
          # a comment
          A: 1

          B:
            - x
            - y
        # a comment in column 0 does not end the entry
          C: {d: 2}
        amdhsa.kernels: []
        """)
    assert readCustomKernelConfig("k", str(tmp_path)) == {"A": 1, "B": ["x", "y"], "C": {"d": 2}}

def test_read_custom_kernel_config_flow_style_entry(tmp_path):
    _write_metadata(tmp_path / "k.s", """\
        custom.config: {A: 1, B: [2, 3]}
        amdhsa.kernels: []
        """)
    assert readCustomKernelConfig("k", str(tmp_path)) == {"A": 1, "B": [2, 3]}

def test_read_custom_kernel_config_quoted_key_takes_the_whole_block_path(tmp_path):
    _write_metadata(tmp_path / "k.s", """\
        "custom.config":
          A: 1
        """)
    assert readCustomKernelConfig("k", str(tmp_path)) == {"A": 1}

def test_read_custom_kernel_config_duplicate_entry_takes_the_whole_block_path(tmp_path):
    # PyYAML keeps the last of two duplicate keys, so slicing on the first one
    # would return a different config from a whole-block parse.
    _write_metadata(tmp_path / "k.s", """\
        custom.config:
          A: 1
        other: 0
        custom.config:
          A: 2
        """)
    contents = ck_mod.getCustomKernelContents("k", str(tmp_path))
    assert ck_mod._customConfigYaml(contents) is None
    assert readCustomKernelConfig("k", str(tmp_path)) == {"A": 2}

def test_read_custom_kernel_config_key_text_inside_a_quoted_scalar_takes_the_whole_block_path(tmp_path):
    # The first column-0 "custom.config:" line is part of a multi-line quoted
    # scalar, not a key.
    _write_metadata(tmp_path / "k.s", """\
        note: "text
        custom.config: not a key"
        custom.config:
          A: 1
        """)
    assert readCustomKernelConfig("k", str(tmp_path)) == {"A": 1}

@pytest.mark.parametrize("indicator", ["|", ">", "|+"])
@pytest.mark.parametrize("configIsLast", [False, True])
def test_read_custom_kernel_config_keeps_the_final_newline_of_a_block_scalar(
    tmp_path, indicator, configIsLast
):
    # A block scalar ending the custom.config entry keeps its final newline,
    # whether another key follows the entry or the entry ends the block.
    _write_metadata(tmp_path / "k.s", f"""\
        custom.config:
          A: 1
          B: {indicator}
            text
        """ + ("" if configIsLast else "amdhsa.kernels: []\n"))
    expected = {"A": 1, "B": "text\n"}
    assert readCustomKernelConfig("k", str(tmp_path)) == expected
    assert ck_mod._readEmbeddedYaml("k", str(tmp_path))["custom.config"] == expected

def test_read_custom_kernel_config_without_the_entry_still_raises(tmp_path):
    _write_metadata(tmp_path / "k.s", "amdhsa.kernels: []\n")
    with pytest.raises(RuntimeError, match="has no custom.config"):
        readCustomKernelConfig("k", str(tmp_path))

def test_read_custom_kernel_config_error_inside_the_entry_is_reported(tmp_path):
    _write_metadata(tmp_path / "k.s", """\
        custom.config:
          A: [1
        """)
    with pytest.raises(RuntimeError, match="Failed to parse YAML"):
        readCustomKernelConfig("k", str(tmp_path))

def test_read_custom_kernel_config_flow_mapping_closed_in_column_zero(tmp_path):
    # Valid YAML, but the closing brace in column 0 ends the slice before the
    # mapping is closed, so the slice alone does not parse.
    _write_metadata(tmp_path / "k.s", """\
        custom.config: {
          A: 1
        }
        amdhsa.kernels: []
        """)
    assert readCustomKernelConfig("k", str(tmp_path)) == {"A": 1}

def test_read_custom_kernel_config_alias_to_an_anchor_outside_the_entry(tmp_path):
    # The anchor is defined before custom.config, outside the slice.
    _write_metadata(tmp_path / "k.s", """\
        shared: &p {A: 1}
        custom.config:
          X: *p
        """)
    assert readCustomKernelConfig("k", str(tmp_path)) == {"X": {"A": 1}}

def test_read_custom_kernel_config_matches_a_full_parse_of_shipped_kernels():
    # Kernels whose file is under 600 KB keep the whole-block comparison cheap.
    # One rocRoller kernel, about 1 MB of metadata and about 0.5 s to parse in
    # full, is added so that a rocRoller kernel is compared as well. The other
    # rocRoller kernels are read through the same slice by validate_all in
    # test_custom_kernel_cli, but their content is not compared here.
    paths = [p for p in iterCustomKernelFiles() if os.path.getsize(p) < 600_000]
    assert paths
    names = [os.path.basename(p)[:-2] for p in paths] + [_LARGE_METADATA_KERNEL]
    for name in names:
        assert readCustomKernelConfig(name) == _readEmbeddedYaml(name)["custom.config"], name

_REAL_ENTRY = "custom.config:\n  A: 1\n"

@pytest.mark.parametrize("before", [
    pytest.param("", id="plain"),
    pytest.param("custom.config:x: 1\n", id="key-continues-after-the-colon"),
    pytest.param("customXconfig:\n  Z: 0\n", id="other-character-for-the-dot"),
    pytest.param('note: "see custom.config: here"\n', id="text-inside-a-line"),
    pytest.param("outer:\n  custom.config:\n    Z: 0\n", id="indented"),
])
def test_custom_config_yaml_slices_the_real_entry_past_lookalike_lines(before):
    # readCustomKernelConfig returns the right config even when a lookalike
    # makes it parse the whole block, so the config alone cannot show that the
    # slice was used. The whole block of a rocRoller kernel is about 1 MB.
    contents = ".amdgpu_metadata\n---\n" + before + _REAL_ENTRY + "...\ns_nop 0\n"
    assert ck_mod._customConfigYaml(contents) == _REAL_ENTRY

def test_custom_config_yaml_is_the_whole_entry_and_nothing_else_for_shipped_kernels():
    # Every shipped kernel takes the slice, and the slice holds custom.config
    # and no other top-level key. A scanner that returns None, or one that does
    # not stop at the end of the entry, would still give the right config
    # through a whole-block parse, so check the slice itself.
    names = [os.path.basename(p)[:-2] for p in iterCustomKernelFiles()]
    assert names
    for name in names:
        text = ck_mod._customConfigYaml(ck_mod.getCustomKernelContents(name))
        assert text is not None, name
        assert list(yaml.load(text, Loader=ck_mod.SafeLoader)) == ["custom.config"], name

def test_build_from_metadata_non_dict_yaml_raises():
    with pytest.raises(RuntimeError, match="no parseable .amdgpu_metadata"):
        _buildCustomKernelFromMetadata("k", None, {"MatrixInstruction": [16, 16, 16, 1]})


def test_build_from_metadata_mi_length9_derives_wave_from_mi():
    # MI of length >= 9 carries MIWaveTile (mi[5:7]) / MIWaveGroup (mi[7:9])
    # inline, so macrotile is computed from them.
    full = {"amdhsa.kernels": [{".name": "k", ".max_flat_workgroup_size": 256,
                                ".args": [{".name": "D", ".size": 8, ".value_kind": "global_buffer"}]}]}
    ck = _buildCustomKernelFromMetadata("k", full, {"MatrixInstruction": [16, 16, 16, 1, 1, 4, 4, 2, 2]})
    # macrotile0 = mi0 * wt0 * wg0 = 16 * 4 * 2 = 128
    assert ck["macrotile"][0] == 16 * 4 * 2
    assert ck["macrotile"][1] == 16 * 4 * 2


def test_get_custom_kernel_config_strips_unknown_metadata_key(tmp_path):
    # A non-tunable, non-passthrough key (e.g. provenance) is dropped from the
    # solution dict rather than fed to the solution.
    write_kernel(tmp_path / "k.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
          Version: 9.9.9
        """)
    config = getCustomKernelConfig("k", {}, str(tmp_path))
    assert "Version" not in config


def test_get_custom_kernel_config_respects_explicit_custom_kernel(tmp_path):
    # An explicit CustomKernel block is used verbatim (no auto-inference).
    write_kernel(tmp_path / "k.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
          CustomKernel:
            args: []
            macrotile: [128, 128, 64]
            threads: [256, 1, 1]
            grid: [TilesX, TilesY, One]
        """)
    config = getCustomKernelConfig("k", {}, str(tmp_path))
    assert config["CustomKernel"]["macrotile"] == [128, 128, 64]
    assert config["CustomKernel"]["grid"] == ["TilesX", "TilesY", "One"]


def test_validate_metadata_tensile_missing_internal_support_params(tmp_path):
    write_kernel(tmp_path / "k.s", """\
          ProblemType: {}
        """)
    valid, msg = validateCustomKernelMetadata("k", str(tmp_path))
    assert not valid
    assert "InternalSupportParams" in msg


def test_validate_metadata_external_source_missing_origin(tmp_path):
    write_kernel(tmp_path / "k.s", """\
          Source:
            Repository: http://x
          Features: {}
          Version: 1.0.0
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
          CustomKernel:
            args: []
            macrotile: [16, 16, 16]
            threads: [64, 1, 1]
            grid: [TilesX, TilesY, Batch]
        """)
    valid, msg = validateCustomKernelMetadata("k", str(tmp_path))
    assert not valid
    assert "Source.Origin" in msg


# --------------------------------------------------------------------------- #
# _parse_tensile_yaml: skip malformed ForkParameter entries
# --------------------------------------------------------------------------- #


def test_build_from_metadata_no_universal_args_skips_header_reorder():
    full = {"amdhsa.kernels": [{".name": "k", ".max_flat_workgroup_size": 256,
                                ".args": [{".name": "D", ".size": 8, ".value_kind": "global_buffer"}]}]}
    ck = _buildCustomKernelFromMetadata("k", full, {
        "MatrixInstruction": [16, 16, 16, 1],
        "InternalSupportParams": {"UseUniversalArgs": False},
    })
    assert ck["args"][0]["semantic"] == "AddressD"


def test_get_custom_kernel_filepath_iterates_past_nonmatching(tmp_path):
    nested = tmp_path / "aiter"
    nested.mkdir()
    # 'aaa.s' sorts before 'k.s' and does not match, so the search loop must
    # skip it before matching 'k.s'.
    write_kernel(nested / "aaa.s", "InternalSupportParams:\n  KernArgsVersion: 0")
    write_kernel(nested / "k.s", "InternalSupportParams:\n  KernArgsVersion: 0")
    assert getCustomKernelFilepath("k", str(tmp_path)).endswith("/k.s")


def test_read_asm_file_comment_only_metadata_returns_no_detection(tmp_path):
    # yaml_lines non-empty but parses to None (comment only) -> the "no metadata"
    # early return.
    p = tmp_path / "k.s"
    p.write_text(".amdgpu_metadata\n---\n# only a comment\n...\ns_nop 0\n")
    info = _read_asm_file(str(p))
    assert info["detected"] == {}
    assert info["insert_idx"] is not None


def test_parse_tensile_yaml_skips_non_dict_and_nameless_entries(tmp_path):
    # A non-dict fork entry and a CustomKernel entry without a name are skipped;
    # the first named kernel still resolves.
    p = tmp_path / "t.yaml"
    p.write_text(dedent("""\
        BenchmarkProblems:
          -
            - OperationType: GEMM
            - ForkParameters:
              - "a bare string entry"
              - CustomKernel:
                - args: []
                - name: real_kernel
                  args: []
                  macrotile: [16, 16, 16]
                  threads: [64, 1, 1]
                  grid: [TilesX, TilesY, Batch]
        """))
    config = _parse_tensile_yaml(str(p), "real_kernel")
    assert "CustomKernel" in config


# The vLLM wvSplitK kernels, (type, n, tile) with tile = YTILE x UNRL.
_VLLM_WVSPLITK = [
    *[("bf16", n, tile) for n in (1, 3, 4) for tile in ("y1u4", "y1u2", "y3u2")],
    ("bf16", 2, "y1u4"),
    ("bf16", 2, "y1u2"),
    ("bf16", 5, "y1u2"),
    *[("f16", n, tile) for n in (1, 2, 3, 4, 5) for tile in ("y1u4", "y1u2", "y3u2")],
]
_VLLM_WVSPLITK_NAMES = [f"wvSplitK_vllm_{dt}_tn_n{n}_{tile}" for dt, n, tile in _VLLM_WVSPLITK]

# The ones that also add hipBLASLt's bias vector: the tiles the bias library
# logic picks. A null bias address adds nothing, so plain GEMMs run them too.
_VLLM_WVSPLITK_BIAS = [
    *[("bf16", n, tile) for n in (1, 2, 3) for tile in ("y1u4", "y1u2")],
    *[("bf16", 4, tile) for tile in ("y1u4", "y1u2", "y3u2")],
    ("bf16", 5, "y1u2"),
    *[("f16", n, tile) for n in (1, 2, 3) for tile in ("y1u4", "y1u2")],
    *[("f16", n, tile) for n in (4, 5) for tile in ("y1u4", "y1u2", "y3u2")],
]
_VLLM_WVSPLITK_BIAS_NAMES = [f"wvSplitK_vllm_{dt}_tn_n{n}_{tile}" for dt, n, tile in _VLLM_WVSPLITK_BIAS]

# The vLLM wvSplitKQ FP8 kernels, (type of C and D, n, tile).
_VLLM_WVSPLITKQ = [
    *[(dt, n, "y2u2") for dt in ("bf16", "f16") for n in (1, 2)],
    *[(dt, n, "y2u1") for dt in ("bf16", "f16") for n in (3, 4)],
]
_VLLM_WVSPLITKQ_NAMES = [f"wvSplitKQ_vllm_f8_{dt}_tn_n{n}_{tile}" for dt, n, tile in _VLLM_WVSPLITKQ]

# The vLLM wvSplitKrc kernels that ship, (type, n tile, K block). Which ones ship
# follows the measured Range rows, so the set is read from the tree, and
# test_skinny_tn_range_logic ties it to the rows.
_VLLM_WVSPLITKRC_NAME = re.compile(r"^wvSplitKrc_vllm_(bf16|f16)_tn_n(16|32|64|128)_k(256|512)$")
_VLLM_WVSPLITKRC = sorted(
    (m.group(1), int(m.group(2)), int(m.group(3)))
    for m in map(_VLLM_WVSPLITKRC_NAME.match, custom_kernel_names())
    if m
)
_VLLM_WVSPLITKRC_NAMES = [f"wvSplitKrc_vllm_{dt}_tn_n{n}_k{s}" for dt, n, s in _VLLM_WVSPLITKRC]

_SKINNY_TN_ARGS = [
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


_WVSPLTK_NAMES = ["wvSpltK_bf16_tn_m1", "wvSpltK_bf16_tn_m2", "wvSpltK_bf16_tn_m4"]


@pytest.mark.parametrize(
    "name", [*_WVSPLTK_NAMES, *_VLLM_WVSPLITK_NAMES, *_VLLM_WVSPLITKQ_NAMES, *_VLLM_WVSPLITKRC_NAMES]
)
def test_wvspltk_code_object_version_matches_library_build(name):
    """Library logic references these kernels, so TensileCreateLibrary links each
    into one code object with Tensile's kernels, which hipBLASLt assembles at its
    default code object v4. ld.lld rejects mixed ABI versions, and the directive
    in the .s overrides the assembler's -mcode-object-version."""
    text = custom_kernel_text(name)
    assert re.search(r"^\s*\.amdhsa_code_object_version\s+4\s*$", text, re.M)


_ARG_BYTES = {"int32": 4, "float32": 4, "address": 8}


@pytest.mark.parametrize(
    "name", [*_WVSPLTK_NAMES, *_VLLM_WVSPLITK_NAMES, *_VLLM_WVSPLITKQ_NAMES, *_VLLM_WVSPLITKRC_NAMES]
)
def test_skinny_tn_args_match_kernarg_layout(name):
    """hipBLASLt packs these kernels' arguments from custom.config alone, back to
    back, so the list must match the kernel's own argument metadata: an argument
    missing from custom.config would leave the kernel reading past the buffer."""
    ck_root = os.path.join(os.path.dirname(tensilelite.__file__), "CustomKernels")
    args = getCustomKernelConfig(name, {}, ck_root)["CustomKernel"]["args"]
    lines = custom_kernel_text(name).splitlines()
    start = lines.index("---") + 1
    kernel = yaml.safe_load("\n".join(lines[start : lines.index("...", start)]))["amdhsa.kernels"][0]
    assert len(args) == len(kernel[".args"])
    offset = 0
    for arg, meta in zip(args, kernel[".args"]):
        size = _ARG_BYTES[arg["type"]]
        assert (meta[".offset"], meta[".size"]) == (offset, size), (arg["semantic"], meta)
        assert (meta[".value_kind"] == "global_buffer") == (arg["type"] == "address"), (arg["semantic"], meta)
        offset += size
    assert kernel[".kernarg_segment_size"] == offset


_UNIT_STRIDE_KEYS = (
    "AssertStrideAEqual",
    "AssertStrideBEqual",
    "AssertStrideCEqual",
    "AssertStrideDEqual",
)


def _check_skinny_tn_config(name, dataType, sizeEqual, sizeLessThan=None, sizeGreaterThan=None, bias=False):
    ck_root = os.path.join(os.path.dirname(tensilelite.__file__), "CustomKernels")
    valid, msg = validateCustomKernelMetadata(name, ck_root)
    assert valid, msg

    config = getCustomKernelConfig(name, {}, ck_root)
    pt = config["ProblemType"]
    assert (pt["DataType"], pt["DestDataType"], pt["ComputeDataType"]) == (dataType, dataType, "s")
    assert (pt["TransposeA"], pt["TransposeB"]) == (True, False)
    assert not pt.get("Activation") and not pt.get("UseScaleAlphaVec")
    if bias:
        # hipBLASLt's bias epilogue: a bias of D's type on each row of D.
        assert (pt["UseBias"], pt["BiasSrc"], pt["BiasDataTypeList"]) == (1, "D", [dataType])
    else:
        assert not pt.get("UseBias")
    assert readCustomKernelConfig(name, ck_root)["Features"]["SupportsBias"] is bias
    assert config["AssertSizeEqual"] == sizeEqual
    if sizeLessThan is None:
        assert "AssertSizeLessThan" not in config
    else:
        assert config["AssertSizeLessThan"] == sizeLessThan
    # m > 8; the tail fixup underflows below one wave tile.
    assert config["AssertSizeGreaterThan"] == (sizeGreaterThan or {0: 8})
    assert config["AssertSummationElementMultiple"] == 8
    assert config["StaggerU"] == 0
    for key in _UNIT_STRIDE_KEYS:
        assert config[key] == {0: 1}, key
    ck = config["CustomKernel"]
    assert ck["grid"] == ["ComputeUnits", "One", "One"]
    assert ck["threads"] == [64, 16, 1]
    assert [a["semantic"] for a in ck["args"]] == _SKINNY_TN_ARGS + (["AddressBias"] if bias else [])
    # Each wave reduces whole rows, every row with the same lanes, loop and
    # reduction, so hipBLASLt can run these under uniform summation order.
    assert ck["uniformSummationOrder"] is True


@pytest.mark.parametrize(
    "name,sizeEqual,sizeLessThan,sizeGreaterThan",
    [
        ("wvSpltK_bf16_tn_m1", {1: 1, 2: 1}, None, None),
        ("wvSpltK_bf16_tn_m2", {1: 2, 2: 1}, None, None),
        ("wvSpltK_bf16_tn_m4", {2: 1}, {1: 5}, {0: 8, 1: 0}),
    ],
)
def test_wvspltk_bf16_tn_shipped_config(name, sizeEqual, sizeLessThan, sizeGreaterThan):
    """TN with a skinny n, the layout torch.mm(x, w.t()) reaches hipBLASLt with.
    m1 and m2 pin n; m4 reads it as a kernarg and serves every 0 < n <= 4 (the
    host does not quick-return n == 0). The leading dimensions are kernargs, and
    tokens past the LDS stage are read from global memory, so K has no bound."""
    _check_skinny_tn_config(name, "b", sizeEqual, sizeLessThan, sizeGreaterThan)


@pytest.mark.parametrize("dt,n,tile", _VLLM_WVSPLITK)
def test_vllm_wvsplitk_shipped_config(dt, n, tile):
    """Same layout and arguments as wvSpltK, with n fixed per kernel. Tokens that
    fit LDS are staged once, otherwise K is staged in chunks, so K has no bound.
    The kernels with a bias epilogue also add a bias of D's type to each row of
    D, its address appended to the args; they accept no activation or scale
    vector."""
    _check_skinny_tn_config(
        f"wvSplitK_vllm_{dt}_tn_n{n}_{tile}",
        {"bf16": "b", "f16": "h"}[dt],
        {1: n, 2: 1},
        bias=(dt, n, tile) in _VLLM_WVSPLITK_BIAS,
    )


@pytest.mark.parametrize("dt,n,tile", _VLLM_WVSPLITKQ)
def test_vllm_wvsplitkq_shipped_config(dt, n, tile):
    """FP8 A and B with scalar scales, C and D in BF16 or FP16, and a bias of
    D's type on each row of D: the wvSplitK layout and arguments, then the two
    scale addresses and the bias address. A null bias address adds nothing, so
    the kernels also serve GEMMs without a bias. Rows past m read the last row
    and are not written, so m has no bound, and each lane loads 16 bytes of K
    at a time."""
    name = f"wvSplitKQ_vllm_f8_{dt}_tn_n{n}_{tile}"
    ck_root = os.path.join(os.path.dirname(tensilelite.__file__), "CustomKernels")
    valid, msg = validateCustomKernelMetadata(name, ck_root)
    assert valid, msg

    config = getCustomKernelConfig(name, {}, ck_root)
    pt = config["ProblemType"]
    d = {"bf16": "b", "f16": "h"}[dt]
    assert (pt["DataType"], pt["DestDataType"], pt["ComputeDataType"]) == ("F8", d, "s")
    assert pt["UseScaleAB"] == "Scalar"
    assert (pt["TransposeA"], pt["TransposeB"]) == (True, False)
    assert not pt.get("Activation") and not pt.get("UseScaleAlphaVec")
    assert (pt["UseBias"], pt["BiasSrc"], pt["BiasDataTypeList"]) == (1, "D", [d])
    assert readCustomKernelConfig(name, ck_root)["Features"]["SupportsBias"] is True
    assert config["AssertSizeEqual"] == {1: n, 2: 1}
    assert "AssertSizeGreaterThan" not in config
    assert "AssertSizeLessThan" not in config
    assert config["AssertSummationElementMultiple"] == 16
    assert config["StaggerU"] == 0
    for key in _UNIT_STRIDE_KEYS:
        assert config[key] == {0: 1}, key
    ck = config["CustomKernel"]
    assert ck["grid"] == ["ComputeUnits", "One", "One"]
    assert ck["threads"] == [64, 16, 1]
    assert [a["semantic"] for a in ck["args"]] == [
        *_SKINNY_TN_ARGS, "AddressScaleA", "AddressScaleB", "AddressBias"]
    assert ck["uniformSummationOrder"] is True


@pytest.mark.parametrize("dt,n,shard", _VLLM_WVSPLITKRC)
def test_vllm_wvsplitkrc_shipped_config(dt, n, shard):
    """TN with up to n tokens, and a bias of D's type on each row of D or a null
    bias address. A workgroup reduces 64 / min(n / 16, 4) rows over one block of
    `shard` elements of K for every token; the grid is the row blocks by the K
    blocks, and the last block of a row block to arrive sums the FP32 partials
    in K-block order. The partials take one macrotile per workgroup of the
    caller's workspace, and the arrival counters, m * n / 4 ints, the 32,768-int
    flag block hipBLASLt keeps for each stream, hence the bound on m. Each wave
    reduces whole 16-row groups, and each lane loads 8 elements of K."""
    name = f"wvSplitKrc_vllm_{dt}_tn_n{n}_k{shard}"
    ck_root = os.path.join(os.path.dirname(tensilelite.__file__), "CustomKernels")
    valid, msg = validateCustomKernelMetadata(name, ck_root)
    assert valid, msg

    config = getCustomKernelConfig(name, {}, ck_root)
    pt = config["ProblemType"]
    d = {"bf16": "b", "f16": "h"}[dt]
    assert (pt["DataType"], pt["DestDataType"], pt["ComputeDataType"]) == (d, d, "s")
    assert (pt["TransposeA"], pt["TransposeB"]) == (True, False)
    assert not pt.get("Activation") and not pt.get("UseScaleAlphaVec")
    assert (pt["UseBias"], pt["BiasSrc"], pt["BiasDataTypeList"]) == (1, "D", [d])
    assert readCustomKernelConfig(name, ck_root)["Features"]["SupportsBias"] is True
    assert config["AssertSizeEqual"] == {2: 1}
    assert config["AssertSizeLessThan"] == {0: 32768 * 4 // n + 1, 1: n + 1}
    assert "AssertSizeGreaterThan" not in config
    assert config["AssertFree0ElementMultiple"] == 16
    assert config["AssertSummationElementMultiple"] == 8
    assert config["StaggerU"] == 0
    for key in _UNIT_STRIDE_KEYS:
        assert config[key] == {0: 1}, key
    assert config["WavefrontSize"] == 64
    ck = config["CustomKernel"]
    assert ck["grid"] == ["TilesX", "TilesK", "One"]
    assert ck["threads"] == [64, 4, 1]
    assert ck["macrotile"] == [64 // min(n // 16, 4), n, shard]
    assert (ck["workspaceType"], ck["workspaceSizePerElemC"]) == ("TilesKPartials", 4)
    assert [a["semantic"] for a in ck["args"]] == [
        "SizeSum", "SizeFree0", "AddressA", "AddressB", "AddressC", "AddressD", "AddressBias",
        "AddressWorkspace", "AddressSynchronizer", "SizeFree1", "StrideA0", "StrideB0",
        "StrideC0", "StrideD0", "Alpha", "Beta"]
    assert ck["uniformSummationOrder"] is True


@pytest.mark.parametrize("name", _VLLM_WVSPLITKRC_NAMES)
def test_vllm_wvsplitkrc_reads_no_dispatch_packet(name):
    """At code object v4, gridDim and blockDim come from the dispatch packet,
    loaded through the dispatch pointer. Reading gridDim made a call through
    hipBLASLt take 18.6 us instead of 7.1 us (BF16 256 x 32 x 7168, rocprofv3
    kernel time on MI355X), so the kernels take the row-block count from m."""
    text = custom_kernel_text(name)
    assert re.search(r"^\s*\.amdhsa_user_sgpr_dispatch_ptr\s+0\s*$", text, re.M)


_HALF = 4
_FLOAT8 = 15
_BFLOAT16 = 7
_GFX950_HEADER = {
    "ScheduleName": "gfx950",
    "ArchitectureName": "gfx950",
}


def _plain_tn_problem_type(dataType, destDataType=None, useScaleAB=None):
    """Plain TN GEMM, with every unlisted field at its TensileLite default."""
    problemType = {
        "OperationType": "GEMM",
        "DataType": dataType,
        "DestDataType": dataType if destDataType is None else destDataType,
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


def _with_bias(problemType):
    """The same problem type with a bias of D's type on each row of D."""
    return {**problemType, "UseBias": 1, "BiasSrc": "D", "BiasDataTypeList": [problemType["DestDataType"]]}


_PLAIN_RANGE = {
    7: "gfx950/gfx950/Range/gfx950_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml",
    _HALF: "gfx950/gfx950/Range/gfx950_Cijk_Alik_Bljk_HHS_BH_UserArgs.yaml",
}
_F8_RANGE = "gfx950/gfx950/Range/gfx950_Cijk_Alik_Bljk_{}_UserArgs.yaml"


@needs_logic_corpus
@pytest.mark.parametrize(
    "rel,problemType,kernels,plainRel",
    [
        (
            _PLAIN_RANGE[7],
            _plain_tn_problem_type(_BFLOAT16),
            set(_WVSPLTK_NAMES)
            | {name for name in _VLLM_WVSPLITK_NAMES + _VLLM_WVSPLITKRC_NAMES if "_bf16_" in name},
            None,
        ),
        (
            _PLAIN_RANGE[_HALF],
            _plain_tn_problem_type(_HALF),
            {name for name in _VLLM_WVSPLITK_NAMES + _VLLM_WVSPLITKRC_NAMES if "_f16_" in name},
            None,
        ),
        (
            "gfx950/gfx950/Range/gfx950_Cijk_Alik_Bljk_BBS_BH_Bias_B_UserArgs.yaml",
            _with_bias(_plain_tn_problem_type(_BFLOAT16)),
            {name for name in _VLLM_WVSPLITK_BIAS_NAMES + _VLLM_WVSPLITKRC_NAMES if "_bf16_" in name},
            _PLAIN_RANGE[7],
        ),
        (
            "gfx950/gfx950/Range/gfx950_Cijk_Alik_Bljk_HHS_BH_Bias_H_UserArgs.yaml",
            _with_bias(_plain_tn_problem_type(_HALF)),
            {name for name in _VLLM_WVSPLITK_BIAS_NAMES + _VLLM_WVSPLITKRC_NAMES if "_f16_" in name},
            _PLAIN_RANGE[_HALF],
        ),
        (
            _F8_RANGE.format("F8BS_BH_SAB"),
            _plain_tn_problem_type(_FLOAT8, _BFLOAT16, "Scalar"),
            {name for name in _VLLM_WVSPLITKQ_NAMES if "_bf16_" in name},
            None,
        ),
        (
            _F8_RANGE.format("F8HS_BH_SAB"),
            _plain_tn_problem_type(_FLOAT8, _HALF, "Scalar"),
            {name for name in _VLLM_WVSPLITKQ_NAMES if "_f16_" in name},
            None,
        ),
        (
            _F8_RANGE.format("F8BS_BH_Bias_B_SAB"),
            _with_bias(_plain_tn_problem_type(_FLOAT8, _BFLOAT16, "Scalar")),
            {name for name in _VLLM_WVSPLITKQ_NAMES if "_bf16_" in name},
            _F8_RANGE.format("F8BS_BH_SAB"),
        ),
        (
            _F8_RANGE.format("F8HS_BH_Bias_H_SAB"),
            _with_bias(_plain_tn_problem_type(_FLOAT8, _HALF, "Scalar")),
            {name for name in _VLLM_WVSPLITKQ_NAMES if "_f16_" in name},
            _F8_RANGE.format("F8HS_BH_SAB"),
        ),
    ],
)
def test_skinny_tn_range_logic(rel, problemType, kernels, plainRel):
    """hipBLASLt reaches the skinny TN kernels through these Range files. A custom
    kernel takes the logic file's problem type. The kernels support no
    activation or scale vector, so the plain files' type must be plain GEMM in
    the kernels' data types, with scalar A and B scales for the FP8 kernels, and
    the bias files' type adds only a bias of D's type. The kernels with a bias
    epilogue serve both: a plain GEMM passes a null bias address, which adds
    nothing. Types are compared after TensileLite fills in defaults, since a
    logic file may write a default out or leave it implicit. Keys are [m_min,
    m_max, n_min, n_max, batch_min, batch_max, K_min, K_max], -1 unbounded.
    hipBLASLt takes the first row containing the problem, so the rows must not
    overlap, and each must sit inside its kernel's predicates. Each solution
    lists its kernel's arguments, the bias address included, and refuses a user
    split-K or WGM override: the kernels take neither, and hipBLASLt would run a
    split-K by passing the workspace as C and D. A bias file names the same
    devices and CU count as its plain file, so that hipBLASLt searches both for
    the same devices.

    The BF16 file must also share the placeholder of the shipped plain-GEMM
    Equality file beside it. That is a fact about two corpus files, so
    ``TensileLogic --check-all`` checks it
    (``valid_corpus_consistency.find_range_sibling_violations``), not this test."""
    with open(require_logic_file(rel)) as f:
        doc = yaml.safe_load(f)
    assert doc["LibraryType"] == "Range"
    assert {k: doc[k] for k in _GFX950_HEADER} == _GFX950_HEADER
    actualType = ProblemType(deepcopy(doc["ProblemType"]), False).state
    expectedType = ProblemType(deepcopy(problemType), False).state
    assert actualType == expectedType

    names = {s["SolutionIndex"]: s["CustomKernel"]["name"] for s in doc["Solutions"]}
    rows = [(key, names[index]) for key, (index, _) in doc["ExactLogic"]]
    assert {name for _, name in rows} == set(names.values()) == kernels
    for i, (a, nameA) in enumerate(rows):
        for b, nameB in rows[i + 1 :]:
            assert not _boxes_overlap(a, b), (a, nameA, b, nameB)

    if plainRel:
        # A problem without a bias also matches the bias type. hipBLASLt searches
        # the plain-GEMM file first, so rows inside its rows keep those problems
        # on the plain-GEMM rows.
        with open(require_logic_file(plainRel)) as f:
            plain = yaml.safe_load(f)
        plainRows = [key for key, _ in plain["ExactLogic"]]
        for key, name in rows:
            assert _box_covered(key, plainRows), (key, name)
        assert (doc["CUCount"], doc["DeviceNames"]) == (plain["CUCount"], plain["DeviceNames"])

    ck_root = os.path.join(os.path.dirname(tensilelite.__file__), "CustomKernels")
    semantics = lambda ck: [a["semantic"] for a in ck["args"]]
    for s in doc["Solutions"]:
        config = getCustomKernelConfig(s["CustomKernel"]["name"], {}, ck_root)
        assert semantics(s["CustomKernel"]) == semantics(config["CustomKernel"]), s["CustomKernel"]["name"]
        params = s["InternalSupportParams"]
        assert (params["SupportUserGSU"], params["SupportCustomWGM"]) == (False, False), s["CustomKernel"]["name"]
    for key, name in rows:
        config = getCustomKernelConfig(name, {}, ck_root)
        for dim in range(4):
            lo, hi = key[2 * dim], key[2 * dim + 1]
            if dim in config.get("AssertSizeEqual", {}):
                assert lo == hi == config["AssertSizeEqual"][dim], (name, dim)
            if dim in config.get("AssertSizeGreaterThan", {}):
                assert lo > config["AssertSizeGreaterThan"][dim], (name, dim)
            if dim in config.get("AssertSizeLessThan", {}):
                assert -1 < hi < config["AssertSizeLessThan"][dim], (name, dim)
        assert key[6] >= config["AssertSummationElementMultiple"], name



# ---------------------------------------------------------------------------
# Embedded metadata parse cost
# ---------------------------------------------------------------------------

# rocRoller kernels embed their kernel graph in .amdgpu_metadata, about 13k YAML
# lines against about 175 for other custom kernels, so they are the case where
# the loader choice matters and where the two loaders have the most to disagree on.
_LARGE_METADATA_KERNEL = (
    "RR_GEMM_TN_FP8_BF8_Half_Half_Float_SA_BE8M0_32_SB_BE8M0_32_WGT_32x32x64_UR_2"
)


@pytest.mark.skipif(not hasattr(yaml, "CSafeLoader"), reason="PyYAML is built without libyaml")
def test_embedded_metadata_is_parsed_with_libyaml(monkeypatch):
    loaders = []
    realLoad = yaml.load

    def spy(stream, Loader):
        loaders.append(Loader)
        return realLoad(stream, Loader=Loader)

    # yaml.safe_load also routes through yaml.load, so a revert to it is caught.
    monkeypatch.setattr(ck_mod.yaml, "load", spy)
    readCustomKernelConfig(_LARGE_METADATA_KERNEL)

    assert loaders == [yaml.CSafeLoader]


def test_get_custom_kernel_config_parses_whole_metadata_block_once(tmp_path, monkeypatch):
    # No CustomKernel block, so the config is inferred from amdhsa.kernels and
    # the whole block is needed. It is parsed once, after the custom.config slice.
    write_kernel(tmp_path / "metadata_only.s", """\
          InternalSupportParams:
            KernArgsVersion: 0
          ProblemType: {}
          MatrixInstruction: [16, 16, 16, 1]
        """)
    wholeBlockParses = []
    realRead = ck_mod._readEmbeddedYaml

    def spy(name, directory=None, customConfigOnly=False):
        if not customConfigOnly:
            wholeBlockParses.append(name)
        return realRead(name, directory, customConfigOnly)

    monkeypatch.setattr(ck_mod, "_readEmbeddedYaml", spy)
    config = getCustomKernelConfig("metadata_only", {}, str(tmp_path))

    assert config["CustomKernel"]["args"][0]["semantic"] == "AddressD"
    assert wholeBlockParses == ["metadata_only"]


def test_metadata_loader_matches_pure_python_safe_loader():
    lines = custom_kernel_text(_LARGE_METADATA_KERNEL).splitlines()
    start = lines.index("---") + 1
    end = lines.index("...", start)
    expected = yaml.load("\n".join(lines[start:end]), Loader=yaml.SafeLoader)

    assert ck_mod._readEmbeddedYaml(_LARGE_METADATA_KERNEL) == expected


# ---------------------------------------------------------------------------
# AssertTensorBytesLessThan
# ---------------------------------------------------------------------------

def test_valid_parameters_tensor_bytes_limit():
    for value in (2147483648, -1):
        checkParametersAreValid(("AssertTensorBytesLessThan", [value]), validParameters)
    for value in (0, 1.5):
        with pytest.raises(Exception, match="positive int"):
            checkParametersAreValid(("AssertTensorBytesLessThan", [value]), validParameters)


def test_tensor_bytes_limit_emits_a_predicate_with_the_value():
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertTensorBytesLessThan", 4294967296))

    assert pred.tag == "TensorBytesLessThan"
    assert pred.value == 4294967296
    assert ProblemPredicate.FromOriginalKeyPair(("AssertTensorBytesLessThan", -1)) is None
    for bad in (0, -2, 1.5, "1"):
        with pytest.raises(RuntimeError, match="positive int or -1"):
            ProblemPredicate.FromOriginalKeyPair(("AssertTensorBytesLessThan", bad))


# ---------------------------------------------------------------------------
# AssertMXScalesPreSwizzled
# ---------------------------------------------------------------------------

def test_valid_parameters_mx_scales_pre_swizzled():
    for value in (True, -1):
        checkParametersAreValid(("AssertMXScalesPreSwizzled", [value]), validParameters)
    for value in (False, 0, 2, "True"):
        with pytest.raises(Exception, match="True or -1"):
            checkParametersAreValid(("AssertMXScalesPreSwizzled", [value]), validParameters)


def test_mx_scales_pre_swizzled_emits_a_valueless_predicate():
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertMXScalesPreSwizzled", True))

    assert pred.tag == "MXScalesPreSwizzled"
    assert ProblemPredicate.FromOriginalKeyPair(("AssertMXScalesPreSwizzled", -1)) is None
    for bad in (False, 0, 1, "True"):
        with pytest.raises(RuntimeError, match="True or -1"):
            ProblemPredicate.FromOriginalKeyPair(("AssertMXScalesPreSwizzled", bad))


# ---------------------------------------------------------------------------
# AssertAnySizeLessThan
# ---------------------------------------------------------------------------

def test_valid_parameters_any_size_less_than():
    for value in ({0: 5, 1: 5}, {1: 5}, {0: -1, 1: 5}):
        checkParametersAreValid(("AssertAnySizeLessThan", [value]), validParameters)
    for value in (5, {0: 0}, {0: -2}, {0: 5.0}, {"0": 5}, {-1: 5}):
        with pytest.raises(Exception):
            checkParametersAreValid(("AssertAnySizeLessThan", [value]), validParameters)


def test_any_size_less_than_emits_an_or_of_size_less_than():
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertAnySizeLessThan", {0: 5, 1: 5}))

    assert pred.tag == "Or"
    assert [(p.tag, p.index, p.value) for p in pred.value] == [
        ("SizeLessThan", 0, 5),
        ("SizeLessThan", 1, 5),
    ]


def test_any_size_less_than_skips_and_collapses():
    assert ProblemPredicate.FromOriginalKeyPair(("AssertAnySizeLessThan", -1)) is None
    assert ProblemPredicate.FromOriginalKeyPair(("AssertAnySizeLessThan", {0: -1})) is None
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertAnySizeLessThan", {0: -1, 1: 5}))
    assert (pred.tag, pred.index, pred.value) == ("SizeLessThan", 1, 5)
    pred = ProblemPredicate.FromOriginalKeyPair(("AssertAnySizeLessThan", {1: 5}))
    assert (pred.tag, pred.index, pred.value) == ("SizeLessThan", 1, 5)


@pytest.mark.parametrize("bad", [5, [0, 5], {0: 0}, {0: -2}, {0: 5.0}, {"0": 5}])
def test_any_size_less_than_rejects_bad_values_when_building_the_predicate(bad):
    with pytest.raises(RuntimeError):
        ProblemPredicate.FromOriginalKeyPair(("AssertAnySizeLessThan", bad))


@pytest.mark.parametrize(
    "key, value",
    [
        ("AssertStrideAMultiple", {1: 4}),
        ("AssertStrideBMultiple", {1: 4}),
        ("AssertTensorBytesLessThan", 2147483648),
        ("AssertMXScalesPreSwizzled", True),
    ],
)
def test_emitted_predicate_tags_are_registered_in_cpp(key, value):
    include = Path(tensilelite.__file__).resolve().parents[1] / "include" / "Tensile"
    serialization = include / "Serialization" / "ContractionPredicates.hpp"
    predicates = include / "ContractionProblemPredicates.hpp"
    if not (serialization.is_file() and predicates.is_file()):
        pytest.skip("C++ headers are not part of this installation")

    tag = ProblemPredicate.FromOriginalKeyPair((key, value)).tag

    assert f"Pair<Predicates::Contraction::{tag}>" in serialization.read_text()
    definition = re.search(rf'struct {tag}\b.*?return "([^"]*)";', predicates.read_text(), re.S)
    assert definition is not None, f"{tag} is not defined in ContractionProblemPredicates.hpp"
    assert definition.group(1) == tag


def _metadata_streamk_args():
    return [
        {".name": "numWG", ".size": 4, ".value_kind": "by_value"},
        {".name": "MagicNumberItersPerTile", ".size": 4, ".value_kind": "by_value"},
        {".name": "MagicShiftItersPerTile", ".size": 4, ".value_kind": "by_value"},
        {".name": "SKItersPerWG", ".size": 4, ".value_kind": "by_value"},
        {".name": "skGrid", ".size": 4, ".value_kind": "by_value"},
        {".name": "skTiles", ".size": 4, ".value_kind": "by_value"},
    ]


def _metadata_semantics():
    ck = _buildCustomKernelFromMetadata(
        "k", _kernel_yaml(_metadata_streamk_args()),
        {"MatrixInstruction": [16, 16, 16, 1], "TileProcessingStrategy": "StreamK"})
    return [a["semantic"] for a in ck["args"] if a["semantic"] != "NumWorkGroups"]


def test_metadata_inference_maps_the_static_streamk_names():
    assert _metadata_semantics() == [
        "MagicNumberItersPerTile", "MagicShiftItersPerTile", "SKItersPerWG", "SKGrid",
        "SKTilesAndSplit"]


def _streamk_family_config(work_assignment, semantics):
    return {
        "TileProcessingStrategy": "StreamK",
        "WorkAssignment": work_assignment,
        "CustomKernel": {
            "name": "k",
            "args": [{"semantic": s, "type": "uint32"} for s in semantics],
        },
    }


_STATIC_FAMILY = ["MagicNumberItersPerTile", "MagicShiftItersPerTile", "SKItersPerWG",
                  "SKGrid", "SKTilesAndSplit"]
_DYNAMIC_FAMILY = ["TotalItems", "SKTiles", "SKSplit", "SKItersPerWI", "SKGrid"]
_HYBRID_FAMILY = ["HybridMagicNumberItersPerTileOrTotalItems",
                  "HybridMagicShiftItersPerTileOrSKTiles", "HybridSKItersPerWGOrSKSplit",
                  "HybridSKGridOrSKItersPerWI", "HybridSKTilesAndSplitOrSKGrid"]


@pytest.mark.parametrize("work_assignment, semantics", [
    ("StaticGrid", _STATIC_FAMILY),
    ("DynamicWorkQueue", _DYNAMIC_FAMILY),
    ("Hybrid", _HYBRID_FAMILY),
])
def test_streamk_family_matching_the_work_assignment_is_accepted(work_assignment, semantics):
    ck_mod.validateCustomPersistentArgs(_streamk_family_config(work_assignment, semantics))


@pytest.mark.parametrize("work_assignment, semantics, offender", [
    ("Hybrid", _STATIC_FAMILY, "MagicNumberItersPerTile"),
    ("Hybrid", _DYNAMIC_FAMILY, "TotalItems"),
    ("DynamicWorkQueue", _STATIC_FAMILY, "MagicNumberItersPerTile"),
    ("DynamicWorkQueue", _HYBRID_FAMILY, "HybridMagicNumberItersPerTileOrTotalItems"),
    ("StaticGrid", _DYNAMIC_FAMILY, "TotalItems"),
    ("StaticGrid", _HYBRID_FAMILY, "HybridMagicNumberItersPerTileOrTotalItems"),
])
def test_streamk_family_of_another_work_assignment_is_rejected(work_assignment, semantics, offender):
    with pytest.raises(ValueError, match=f"'{offender}'.*WorkAssignment {work_assignment}"):
        ck_mod.validateCustomPersistentArgs(_streamk_family_config(work_assignment, semantics))


def test_streamk_family_check_waits_for_a_declared_work_assignment():
    # A minimal custom.config inherits its selectors from the logic file, so with no
    # WorkAssignment there is nothing to compare the semantics with yet.
    config = _streamk_family_config("Hybrid", _STATIC_FAMILY)
    del config["WorkAssignment"]
    ck_mod.validateCustomPersistentArgs(config)


def test_hybrid_kernel_inferred_from_metadata_with_static_names_is_rejected():
    config = {"MatrixInstruction": [16, 16, 16, 1], "TileProcessingStrategy": "StreamK",
              "WorkAssignment": "Hybrid"}
    config["CustomKernel"] = _buildCustomKernelFromMetadata(
        "k", _kernel_yaml(_metadata_streamk_args()), config)
    with pytest.raises(ValueError, match="StreamK argument.*WorkAssignment Hybrid"):
        ck_mod.validateCustomPersistentArgs(config)


_POST_KERNEL_CONFIG = """\
    InternalSupportParams:
      KernArgsVersion: 3
      PersistentLoopArgsVersion: 3
    TileProcessingStrategy: StreamK
    CustomKernel:
      args:
        - {type: address, semantic: AddressD}
        - {type: address, semantic: AddressWorkspace}
        - {type: uint32, semantic: SKSplitFactor}
      macrotile: [256, 256, 64]
      threads: [256, 1, 1]
      grid: [StreamKNoBatch, One, One]
      streamKReductions: [tree, parallel]
      postKernels:
        - kind: streamKReduce
          name: sk_main_streamKReduce
          args:
            - {type: address, semantic: AddressWorkspace}
            - {type: uint32, semantic: SKSplitFactor}
            - {type: uint32, semantic: NumTiles}
            - {type: uint32, semantic: WorkspaceOffsetPartials}
          threads: [256, 1, 1]
          grid: [TilesBands, One, One]
"""


def write_multi_kernel(path, config, symbols, descriptors=None, maxThreads=256):
    """A .s whose metadata lists `symbols` and whose descriptors appear in `descriptors` order."""
    path.write_text(
        "".join(f".amdhsa_kernel {s}\n.end_amdhsa_kernel\n" for s in (descriptors or symbols))
        + ".amdgpu_metadata\n---\ncustom.config:\n"
        + indent(dedent(config).strip(), "  ") + "\n"
        + "amdhsa.kernels:\n"
        + "".join(f"  - .name: {s}\n    .max_flat_workgroup_size: {maxThreads}\n" for s in symbols)
        + "...\n"
    )


def _post_kernel_config():
    config = yaml.safe_load(dedent(_POST_KERNEL_CONFIG))
    config["CustomKernel"]["name"] = "sk_main"
    return config


def test_post_kernels_parse(tmp_path):
    write_multi_kernel(tmp_path / "sk_main.s", _POST_KERNEL_CONFIG, ["sk_main", "sk_main_streamKReduce"])
    config = getCustomKernelConfig("sk_main", {}, str(tmp_path))
    descriptor = config["CustomKernel"]
    assert descriptor["streamKReductions"] == ["tree", "parallel"]
    (post,) = descriptor["postKernels"]
    assert post["kind"] == "streamKReduce"
    assert post["bands"] == 1
    assert post["version"] == 1
    assert [a["semantic"] for a in post["args"]][1:] == ["SKSplitFactor", "NumTiles", "WorkspaceOffsetPartials"]

    state = ContractionsCustomKernel.FromOriginalState(descriptor).state()
    assert state["streamKReductions"] == ["tree", "parallel"]
    assert state["postKernels"][0]["grid"] == ["TilesBands", "One", "One"]


def test_kernel_without_post_kernels_serializes_unchanged():
    descriptor = {"name": "k", "args": [], "macrotile": [16, 16, 16], "threads": [64, 1, 1],
                  "grid": ["TilesX", "TilesY", "Batch"]}
    state = ContractionsCustomKernel.FromOriginalState(descriptor).state()
    assert "streamKReductions" not in state and "postKernels" not in state
    ck_mod.validateCustomPostKernels({"CustomKernel": descriptor})


def _setPost(key, value):
    def mutate(config):
        config["CustomKernel"]["postKernels"][0][key] = value
    return mutate


def _addPostArg(semantic):
    def mutate(config):
        config["CustomKernel"]["postKernels"][0]["args"].append({"type": "uint32", "semantic": semantic})
    return mutate


def _setDescriptor(key, value):
    def mutate(config):
        config["CustomKernel"][key] = value
    return mutate


def _setVersion(value):
    def mutate(config):
        config["InternalSupportParams"]["PersistentLoopArgsVersion"] = value
    return mutate


def _duplicatePost(config):
    config["CustomKernel"]["postKernels"].append(deepcopy(config["CustomKernel"]["postKernels"][0]))


def _dropPostKernels(config):
    config["CustomKernel"].pop("postKernels")
    config["CustomKernel"]["streamKReductions"] = ["tree"]


@pytest.mark.parametrize("mutate,match", [
    (_setPost("kind", "splitKReduce"), "Unknown post kernel kind"),
    (_setPost("name", "other_streamKReduce"), "must be named 'sk_main_streamKReduce'"),
    (_setPost("bands", 0), "bands must be a positive integer"),
    (_setPost("version", 2), "version must be 1"),
    (_setPost("version", True), "version must be 1"),
    (_setPost("version", 1.0), "version must be 1"),
    (_setDescriptor("generated", True), "require a handwritten custom kernel"),
    (_setPost("threads", [256, 1]), "three-element threads"),
    (_setPost("threads", [0, 1, 1]), "threads must be positive"),
    (_setPost("grid", "TilesBands"), "three-element grid"),
    (_setPost("args", [{"type": "uint32"}]), "type/semantic"),
    (_setPost("workspace", 1), "keys from"),
    (_duplicatePost, "Duplicate post kernel kind"),
    (_setDescriptor("postKernels", {}), "must be a list"),
    (_setDescriptor("streamKReductions", []), "non-empty list"),
    (_setDescriptor("streamKReductions", ["tree", "tree", "parallel"]), "distinct"),
    (_setDescriptor("streamKReductions", ["tree", "kernelPartition"]), "distinct modes"),
    (_setDescriptor("streamKReductions", ["tree"]), "parallel if and only if"),
    (_setDescriptor("postKernels", []), "parallel if and only if"),
    (_setVersion(0), "postKernels requires PersistentLoopArgsVersion=3"),
    (_dropPostKernels, "PersistentLoopArgsVersion=3 requires CustomKernel.postKernels"),
    (_setDescriptor("grid", ["StreamKWithBatch", "One", "One"]), r"main grid \[StreamKNoBatch"),
    (_setDescriptor("grid", ["StreamKNoBatch", "One", "Batch"]), r"main grid \[StreamKNoBatch"),
    (lambda config: config.update(WorkAssignment="DynamicWorkQueue"), "WorkAssignment StaticGrid"),
    (lambda config: config.update(WorkAssignment="Hybrid"), "WorkAssignment StaticGrid"),
    (_setDescriptor("grid", ["StreamKNoBatch", "TilesBands", "One"]), "must not use TilesBands"),
    (lambda config: config.update(ProblemType={"GroupedGemm": True}), "do not support GroupedGemm"),
    (_setDescriptor("args", [{"type": "address", "semantic": "AddressWorkspace"}]),
     "requires main kernel args SKSplitFactor and AddressWorkspace"),
    (_setDescriptor("args", [{"type": "uint32", "semantic": "SKSplitFactor"}]),
     "requires main kernel args SKSplitFactor and AddressWorkspace"),
    (_setPost("args", [{"type": "address", "semantic": "AddressWorkspace"}]),
     "requires streamKReduce args SKSplitFactor and AddressWorkspace"),
    (_setPost("args", [{"type": "uint32", "semantic": "SKSplitFactor"}]),
     "requires streamKReduce args SKSplitFactor and AddressWorkspace"),
    (_addPostArg("SKTiles"), "'SKTiles' is not a WorkAssignment StaticGrid argument"),
    (_addPostArg("HybridSKGridOrSKItersPerWI"), "is not a WorkAssignment StaticGrid argument"),
    (_addPostArg("RR_SKNumWGs"), "must not use rocRoller Stream-K arguments or grid"),
    (_setPost("grid", ["RocRollerStreamK", "One", "One"]),
     "must not use rocRoller Stream-K arguments or grid"),
])
def test_post_kernel_validation_errors(mutate, match):
    config = _post_kernel_config()
    ck_mod.validateCustomPostKernels(deepcopy(config))
    mutate(config)
    with pytest.raises(ValueError, match=match):
        ck_mod.validateCustomPostKernels(config)


def test_main_grid_refuses_tiles_bands_without_post_kernels():
    descriptor = {"name": "k", "args": [], "grid": ["TilesBands", "One", "One"]}
    with pytest.raises(ValueError, match="must not use TilesBands"):
        ck_mod.validateCustomPostKernels({"CustomKernel": descriptor})


@pytest.mark.parametrize("strategy", ["None", "DataParallel"])
def test_post_kernels_require_stream_k(strategy):
    config = _post_kernel_config()
    config["TileProcessingStrategy"] = strategy
    with pytest.raises(ValueError, match="require TileProcessingStrategy=StreamK"):
        ck_mod.validateCustomPostKernels(config)


def test_post_kernels_accept_static_grid():
    config = _post_kernel_config()
    config["WorkAssignment"] = "StaticGrid"
    ck_mod.validateCustomPostKernels(config)


def test_post_kernel_validation_does_not_mutate():
    config = _post_kernel_config()
    del config["CustomKernel"]["postKernels"][0]["grid"]
    before = deepcopy(config)
    ck_mod.validateCustomPostKernels(config)
    assert config == before


def test_post_kernels_require_kern_args_version_3(tmp_path):
    write_multi_kernel(tmp_path / "sk_main.s", _POST_KERNEL_CONFIG.replace("KernArgsVersion: 3", "KernArgsVersion: 2"),
                       ["sk_main", "sk_main_streamKReduce"])
    with pytest.raises(ValueError, match="requires KernArgsVersion=3"):
        getCustomKernelConfig("sk_main", {}, str(tmp_path))


@pytest.mark.parametrize("symbols,descriptors,match", [
    (["sk_main"], None, "not in the amdhsa.kernels"),
    (["sk_main_streamKReduce", "sk_main"], None, "first .amdhsa_kernel"),
    (["sk_main_streamKReduce", "sk_main"], ["sk_main", "sk_main_streamKReduce"], "first amdhsa.kernels entry"),
])
def test_post_kernel_symbols_checked_against_metadata(tmp_path, symbols, descriptors, match):
    write_multi_kernel(tmp_path / "sk_main.s", _POST_KERNEL_CONFIG, symbols, descriptors)
    with pytest.raises(ValueError, match=match):
        getCustomKernelConfig("sk_main", {}, str(tmp_path))


def test_post_kernel_threads_checked_against_max_flat_workgroup_size(tmp_path):
    write_multi_kernel(tmp_path / "sk_main.s", _POST_KERNEL_CONFIG,
                       ["sk_main", "sk_main_streamKReduce"], maxThreads=128)
    with pytest.raises(ValueError, match="exceed its .max_flat_workgroup_size 128"):
        getCustomKernelConfig("sk_main", {}, str(tmp_path))


def test_validate_all_checks_post_kernels(tmp_path):
    write_multi_kernel(tmp_path / "sk_main.s", _POST_KERNEL_CONFIG, ["sk_main", "sk_main_streamKReduce"])
    assert validate_all(str(tmp_path), strict=True) == ([], [])


@pytest.mark.parametrize("symbols,match", [
    (["sk_main"], "not in the amdhsa.kernels"),
    (["sk_main", "sk_main_reduce"], "not in the amdhsa.kernels"),
])
def test_validate_all_reports_bad_post_kernel_symbols(tmp_path, symbols, match):
    write_multi_kernel(tmp_path / "sk_main.s", _POST_KERNEL_CONFIG, symbols)
    errors, warnings = validate_all(str(tmp_path), strict=True)
    assert warnings == [] and len(errors) == 1 and match in errors[0]


def test_validate_all_reports_bad_post_kernel_config(tmp_path):
    write_multi_kernel(tmp_path / "sk_main.s", _POST_KERNEL_CONFIG.replace("StreamK", "DataParallel"),
                       ["sk_main", "sk_main_streamKReduce"])
    errors, _ = validate_all(str(tmp_path), strict=True)
    assert len(errors) == 1 and "require TileProcessingStrategy=StreamK" in errors[0]
