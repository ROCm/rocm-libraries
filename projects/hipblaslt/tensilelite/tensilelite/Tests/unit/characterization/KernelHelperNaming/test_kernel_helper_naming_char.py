################################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
################################################################################

"""Characterization tests for the naming/orchestration surface of
``tensilelite.KernelHelperNaming``: ``KernelHelperEnum``, ``kernelObjectNameCallables``,
and the per-helper ``*Names`` functions (conversion / activation-enum-header /
activation-function / reduction / beta-only), driven over a real solution +
flag-toggled variants. The ``init*`` object-construction functions build
``KernelWriter*`` instances (out-of-scope codegen) — see target.md (D6)."""

import copy
import importlib

import pytest

from tensilelite.Common.DataType import DataType

K = importlib.import_module("tensilelite.KernelHelperNaming")

pytestmark = pytest.mark.unit


def test_kernel_helper_enum(snapshot):
    assert {m.name: int(m.value) for m in K.KernelHelperEnum} == snapshot


def test_kernel_object_name_callables(snapshot):
    callables = K.kernelObjectNameCallables()
    assert [(int(e), fn.__name__) for e, fn in callables] == snapshot


def test_conversion_kernel_names_real(solution, snapshot):
    # Real solution: UseBias + ActivationType all -> several conversion names.
    assert len(K.conversionKernelNames(solution)) == snapshot


def test_conversion_kernel_names_single_buffer(solution, snapshot):
    solution["GlobalSplitUAlgorithm"] = "SingleBuffer"
    assert len(K.conversionKernelNames(solution)) == snapshot


def test_conversion_kernel_names_multiple_buffer_single_kernel(solution):
    # MultipleBufferSingleKernel -> early `return` (None).
    solution["GlobalSplitUAlgorithm"] = "MultipleBufferSingleKernel"
    assert K.conversionKernelNames(solution) is None


def test_conversion_kernel_names_atomic_dest(solution):
    # AtomicDest -> early `return`: the slices already accumulated into D, so
    # there is nothing for a conversion kernel to read out of a workspace.
    solution["GlobalSplitUAlgorithm"] = "AtomicDest"
    assert K.conversionKernelNames(solution) == []


def test_init_conversion_kernel_objects_atomic_dest(solution):
    # Same early `return`. It lands before any KernelWriter is constructed, so
    # this one object-construction function stays in scope for the suite and
    # isaInfoMap is never read.
    solution["GlobalSplitUAlgorithm"] = "AtomicDest"
    assert K.initConversionKernelObjects(solution, None) == []


def test_activation_enum_header_names(solution, snapshot):
    assert len(K.activationEnumHeaderNames(solution)) == snapshot


def test_activation_function_names(solution, snapshot):
    assert len(K.activationFunctionNames(solution)) == snapshot


def test_activation_names_none_when_not_all(solution):
    solution["ProblemType"]["ActivationType"] = "none"
    assert K.activationEnumHeaderNames(solution) == []
    assert K.activationFunctionNames(solution) == []


def test_reduction_kernel_names_default(solution, snapshot):
    # Real solution is not Gradient -> no reduction kernels.
    assert len(K.reductionKernelNames(solution)) == snapshot


def test_beta_only_kernel_names_default(solution, snapshot):
    assert len(K.betaOnlyKernelNames(solution)) == snapshot


def test_beta_only_kernel_names_gsu(solution, snapshot):
    # GlobalSplitU > 1 -> beta-only kernels emitted (per bias dtype since UseBias).
    solution["GlobalSplitU"] = 2
    assert len(K.betaOnlyKernelNames(solution)) == snapshot


def test_comm_wait_kernel_names_gemm_a2a(solution):
    solution["ProblemType"]["FusedA2A"] = "GemmA2A"
    assert K.commWaitKernelNames(solution) == ["CommWait_GemmA2A"]


@pytest.mark.parametrize("mode", ["Disabled", "A2AGemm"])
def test_comm_wait_kernel_names_not_gemm_a2a(solution, mode):
    solution["ProblemType"]["FusedA2A"] = mode
    assert K.commWaitKernelNames(solution) == []


def test_init_comm_wait_kernel_objects(solution):
    assert K.initCommWaitKernelObjects(solution) == []
    solution["ProblemType"]["FusedA2A"] = "GemmA2A"
    objects = K.initCommWaitKernelObjects(solution)
    assert [o.getKernelName() for o in objects] == K.commWaitKernelNames(solution)


def test_init_helper_kernel_objects_registers_comm_wait(solution, cxx_compiler, isa_info_map):

    def names(mode, kind):
        solution["ProblemType"]["FusedA2A"] = mode
        return [o.getKernelName() for o in K.initHelperKernelObjects(solution, kind, cxx_compiler, isa_info_map)]

    for kind in (K.KernelHelperEnum.CommWait, K.KernelHelperEnum.All):
        assert "CommWait_GemmA2A" in names("GemmA2A", kind)
        assert "CommWait_GemmA2A" not in names("Disabled", kind)
    assert "CommWait_GemmA2A" not in names("GemmA2A", K.KernelHelperEnum.BetaOnly)


def test_comm_wait_deduplicated_across_solutions(solution, cxx_compiler, isa_info_map):
    first, second = copy.deepcopy(solution), copy.deepcopy(solution)
    first["ProblemType"]["FusedA2A"] = second["ProblemType"]["FusedA2A"] = "GemmA2A"
    second["ProblemType"]["DataType"] = DataType("b")
    objects = [
        o
        for s in (first, second)
        for o in K.initHelperKernelObjects(s, K.KernelHelperEnum.CommWait, cxx_compiler, isa_info_map)
    ]
    assert len(objects) == 2
    assert len(dict.fromkeys(objects)) == 1
