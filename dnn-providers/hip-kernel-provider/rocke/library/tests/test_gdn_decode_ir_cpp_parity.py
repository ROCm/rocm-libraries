# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""C++/Python byte-identity gate for the GDN/KDA decode kernels.

GDN decode is a Python-only family: its spec and emitter have no C++ twin, and
``platform/tools/check_byte_identity.py`` runs no GDN case. The C++ engine
still lowers every GDN kernel a caller builds (any kernel goes through the
serialized-IR seam, ``rocke.core.native_engine.lower_serialized_ir``), so the
two engines' lowering of this family's IR must agree. The family golden
(``test_gdn_decode_golden.py``) pins the *Python* lowering only; this file is
the other half for the same case set and every golden LLVM flavor: the C++
engine must produce byte-identical LLVM IR.

Engine absence is a skip on an ordinary CPU run. Under ``ROCKE_BACKEND=cpp``
or ``both`` -- the differential lane, where the engine is expected -- it is a
failure instead, so that lane cannot go green without comparing anything.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from rocke.core import native_engine
from rocke.tests.engines import native_engine_or_skip

_TESTS = str(Path(__file__).resolve().parent)
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import test_gdn_decode_golden as golden  # noqa: E402

_ARCH = "gfx950"


def _engine():
    if os.environ.get("ROCKE_BACKEND") in ("cpp", "both"):
        try:
            native_engine.require_native_lowering()
        except native_engine.SharedEngineNotFound as e:
            pytest.fail(
                f"ROCKE_BACKEND={os.environ['ROCKE_BACKEND']} expects the C++ "
                f"engine, but it is not found: {e}"
            )
    return native_engine_or_skip()


def pytest_generate_tests(metafunc):
    # One test per chunk of the golden's cases, as the golden splits them, so
    # their building and lowering spreads over CI shards and workers.
    golden.pytest_generate_tests(metafunc)


@pytest.mark.rocke_shard_cost(9)
def test_gdn_decode_ir_cpp_python_byte_identity(chunk):
    engine = _engine()
    from rocke.core.ir_golden import GOLDEN_FLAVORS
    from rocke.core.ir_serialize import serialize
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    cases = golden._cases()
    # Stronger than ``assert cases``: every case the golden records must be
    # compared, so a case list that silently shrank cannot pass here; the
    # chunks together compare every case.
    recorded = set(json.loads(golden._GOLDEN.read_text())["flavors"]["llvm20"]["cases"])
    assert set(cases) == recorded, sorted(set(cases) ^ recorded)
    owned = {
        case_id: build
        for case_id, build in cases.items()
        if golden.case_in_chunk(case_id, chunk)
    }

    # Building is most of the cost, so each kernel is built and serialized once
    # and lowered at every flavor.
    mismatches, compared = [], 0
    for case_id, build in owned.items():
        kernel = build()
        serialized = serialize(kernel)
        for flavor in GOLDEN_FLAVORS:
            py = _lower_kernel_to_llvm_python(kernel, arch=_ARCH, llvm_flavor=flavor)
            cpp = engine.lower_serialized_ir(serialized, arch=_ARCH, flavor=flavor)
            compared += 1
            if cpp != py:
                mismatches.append(f"{flavor}/{case_id}")
    assert compared == len(owned) * len(GOLDEN_FLAVORS)
    assert not mismatches, "gdn_decode C++/Python IR byte-mismatch:\n  " + "\n  ".join(
        mismatches
    )
