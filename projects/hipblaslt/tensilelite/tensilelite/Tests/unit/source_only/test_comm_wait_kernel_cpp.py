# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The CommWait_GemmA2A writer matches the C++ host constants and kernel argument order.

Reads the TensileLite sources from the source tree, which the installed test
artifact does not stage.
"""

import re
from pathlib import Path

import pytest

from tensilelite.Components.Signature import FUSED_A2A_MAX_RANKS
from tensilelite.KernelWriterCommWait import KernelWriterCommWait

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[4]


def _read(*parts):
    return _ROOT.joinpath(*parts).read_text(encoding="utf-8")


def test_name_and_threads_match_host_constants():
    hpp = _read("include", "Tensile", "FusedA2AKernArg.hpp")
    name = re.search(r'FUSED_A2A_COMM_WAIT_KERNEL\s*=\s*"([^"]+)"', hpp).group(1)
    threads = re.search(r"FUSED_A2A_COMM_WAIT_THREADS\s*=\s*(\w+)", hpp).group(1)
    assert name == KernelWriterCommWait().getKernelName()
    assert threads == "FUSED_A2A_MAX_RANKS"
    assert int(re.search(r"FUSED_A2A_MAX_RANKS\s*=\s*(\d+)", hpp).group(1)) == FUSED_A2A_MAX_RANKS


def test_kernarg_append_order_matches_signature():
    cpp = _read("src", "ContractionSolution.cpp")
    body = re.search(r"generateCommWaitCall\(.*?\n    \}\n", cpp, re.S).group(0)
    appended = re.findall(r'rv\.args\.append<(\w+\*?)>\("(\w+)"', body)
    params = re.search(r"\((.*)\)$", KernelWriterCommWait().functionSignature()).group(1)
    assert [n for _, n in appended] == [p.rsplit(" ", 1)[1] for p in params.split(", ")]
