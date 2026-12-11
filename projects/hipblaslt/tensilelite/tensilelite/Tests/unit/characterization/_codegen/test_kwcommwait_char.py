# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""KernelWriterCommWait helper-kernel emit (CPU-only)."""

import re

import pytest

from tensilelite.Components.Signature import FUSED_A2A_MAX_RANKS, FUSED_A2A_OUTBOUND_OFFSET
from tensilelite.KernelWriterCommWait import KernelWriterCommWait

pytestmark = pytest.mark.unit


@pytest.fixture
def writer():
    return KernelWriterCommWait()


def test_kernel_name(writer):
    assert writer.getKernelName() == "CommWait_GemmA2A"
    assert str(writer) == "CommWait_GemmA2A"


def test_source_carries_signature_constants(writer):
    err, src = writer.getSourceFileString()
    assert err == 0
    assert 'extern "C" __global__ void __launch_bounds__(%d)' % FUSED_A2A_MAX_RANKS in src
    assert "flagBlock + %du" % (FUSED_A2A_OUTBOUND_OFFSET // 4) in src
    assert "CommWait_GemmA2A(unsigned int* flagBlock, unsigned int world, unsigned int skip)" in src


def test_source_uses_relaxed_system_scope_atomics(writer):
    _, src = writer.getSourceFileString()
    assert src.count("__hip_atomic_load(") == 2
    assert src.count("__hip_atomic_store(") == 2
    assert src.count("__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM") == 4
    assert "s_sleep" not in src


def test_header_is_prototype_of_source_signature(writer):
    _, src = writer.getSourceFileString()
    header = writer.getHeaderFileString()
    assert header.endswith(";\n")
    assert src.startswith("\n" + header[:-2])


def test_signature_parameter_order(writer):
    signature = writer.functionSignature()
    params = re.search(r"\((.*)\)$", signature).group(1)
    assert [tuple(p.rsplit(" ", 1)) for p in params.split(", ")] == [
        ("unsigned int*", "flagBlock"),
        ("unsigned int", "world"),
        ("unsigned int", "skip"),
    ]


def test_poll_conditions_and_order(writer):
    _, src = writer.getSourceFileString()
    load = r"__hip_atomic_load\(%s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM\) %s\)"
    inbound = re.search(r"while\(" + load % (r"flagBlock \+ lane", "!= 1u"), src)
    outbound = re.search(r"while\(" + load % ("outbound", "!= world"), src)
    assert inbound and outbound
    clear_inbound = src.index("__hip_atomic_store(flagBlock + lane, 0u,")
    clear_outbound = src.index("__hip_atomic_store(outbound, 0u,")
    assert inbound.start() < clear_inbound
    assert outbound.start() < clear_outbound
    assert clear_inbound < outbound.start()


def test_skip_returns_before_any_poll(writer):
    _, src = writer.getSourceFileString()
    skip = re.search(r"if\(skip != 0u\)\s*return;", src)
    assert skip
    assert skip.start() < src.index("__hip_atomic_load(")
