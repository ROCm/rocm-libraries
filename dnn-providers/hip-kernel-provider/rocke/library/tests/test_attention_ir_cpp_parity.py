#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""C++/Python byte-identity gate for the library attention kernels.

The IR-sha256 golden for these kernels lives in the platform parity harness
(``platform/tests/instances/rocke_ir_parity_harness.py``, the families in
``_FAMILIES`` below) and is gated in CI by the
``rocke_golden_static`` CTest entry. That golden pins the *Python* lowering only.
This file adds the other half for the same case set: the C++ engine
(``rocke_engine``) must lower each of those kernels to byte-identical IR.
The harness also pins representative ``emit_lse`` cases in that golden (on gfx942 only
its bias rows; the other gfx942 LSE cases live in
``tests/golden/attention_dense_gfx942_ir_sha256.json``); the extra dense cases declared
below (LSE on, and the sliding-window cases with LSE off) widen only the cross-engine
check.

The original cases are read back from the harness rather than redeclared.
Importing the harness is the allowed ``library -> platform`` direction (the
reverse is forbidden); it is reached by path because the harness ships in the
platform *test* tree, not inside the ``rocke`` package.

The gfx942 MLA prefill kernels get the same check over their own golden's case
table (``test_mla_prefill_gfx942_golden._cases``), at every LLVM flavor that
golden records: MLA is not a harness family, but the C++ lowerer is
family-agnostic, so its IR must match the Python lowering byte for byte too.

The DSA top-k kernel gets the same check the same way, over its own golden's
case table (``test_dsa_topk_golden._cases``): it is a library-owned family, and
the platform harness may not grow a new import of a library kernel.
"""

from __future__ import annotations

import os
import sys

from rocke.assets import platform_instances_dir
from rocke.tests.engines import skip_without_cpp_engine

# Families whose cases this gate covers (the ones built from library kernels).
# lightning_indexer is a Python-authored, generically-lowered family (no
# hand-written C++ emitter), so this gate is what actually proves its Python and
# C++ lowerings agree -- the representative golden only pins the Python side.
_FAMILIES = (
    "attention_dense",
    "attention_d256",
    "attention_d128_swa",
    "lightning_indexer",
)


def _harness():
    harness_dir = str(platform_instances_dir())
    if harness_dir not in sys.path:
        sys.path.insert(0, harness_dir)
    import rocke_ir_parity_harness

    return rocke_ir_parity_harness


def test_attention_ir_cpp_python_byte_identity():
    """Both sides go through ``_lower_llvm_via_backend`` so they resolve the same
    llvm flavor; ``ROCKE_CPP_STRICT=1`` disables the silent python fallback so a
    missing/stale C++ engine cannot produce a false pass.

    A per-case failure is classified by exception type rather than lumped
    together, because the three outcomes need three different verdicts:

    * ``BackendCoverageGap`` -- an arch named in ``backend.CPP_UNPORTED_ARCHES``,
      the one sanctioned gap taxonomy. Reported as a skip.
    * ``BackendError`` -- the engine is not importable at all. Whole-run skip;
      an absent engine cannot become present mid-loop.
    * anything else -- the engine is present and this case would not lower.
      That is a defect, so it propagates and the gate goes red.

    The classification is what makes the loop safe to continue through. Bailing
    out on the first failure used to hide the ``attention_d256`` cases entirely:
    the ``attention_dense`` cases sort ahead of them, so an engine that could not
    lower dense skipped the test before d256 was ever built.
    """
    import pytest

    try:
        from rocke.core.backend import BackendCoverageGap, BackendError
        from rocke.helpers.compile import _lower_llvm_via_backend
    except Exception as e:  # pragma: no cover
        pytest.skip(f"backend lowering unavailable: {e}")

    cases = [c for c in _harness().cases() if c["family"] in _FAMILIES]
    # Stronger than ``assert cases``: a renamed or dropped family would still
    # leave a non-empty list and the gate would go green having never looked at
    # it. Harness drift must not be reported as an engine gap.
    empty = set(_FAMILIES) - {c["family"] for c in cases}
    assert not empty, f"harness declares no cases for families {sorted(empty)}"

    # Exercise both final-output stages, including the no-key/sink branches.
    # Sq256/Skv64/window64 includes both nonempty and empty query rows.
    for label, overrides in (
        ("ordinary", {}),
        ("persistent", {"persistent": True}),
        ("empty_window", {"seqlen_q": 256, "seqlen_kv": 64, "sliding_window": 64}),
        (
            "persistent_empty_window",
            {
                "persistent": True,
                "seqlen_q": 256,
                "seqlen_kv": 64,
                "sliding_window": 64,
            },
        ),
        (
            "empty_window_sinks",
            {
                "seqlen_q": 256,
                "seqlen_kv": 64,
                "sliding_window": 64,
                "use_sinks": True,
            },
        ),
        (
            "persistent_empty_window_sinks",
            {
                "persistent": True,
                "seqlen_q": 256,
                "seqlen_kv": 64,
                "sliding_window": 64,
                "use_sinks": True,
            },
        ),
    ):
        cases.append(
            {
                "family": "attention_dense",
                "case_id": f"attention_dense_gfx950_lse_{label}",
                "arch": "gfx950",
                "build": _harness().build_attention_dense(
                    "gfx950",
                    emit_lse=True,
                    **overrides,
                ),
            }
        )

    # gfx942 has one shared epilogue for both grids; cover each grid with and
    # without keyless rows, with LSE on (of the harness's gfx942 cases only the bias
    # rows set it), and the window cases with LSE off too: the same store mask zeroes
    # their rows.
    from kernels.gfx942.attention_dense import (
        Gfx942AttentionDenseSpec,
        build_attention_dense as build_gfx942_dense,
    )

    gfx942_base = dict(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=8,
        num_kv_heads=2,
        head_size=128,
        dtype="bf16",
        emit_lse=True,
    )
    for label, overrides in (
        ("ordinary", {}),
        ("persistent", {"persistent": True, "num_persistent": 304}),
        ("empty_window", {"seqlen_q": 256, "seqlen_kv": 64, "sliding_window": 64}),
        (
            "persistent_empty_window",
            {
                "persistent": True,
                "num_persistent": 304,
                "seqlen_q": 256,
                "seqlen_kv": 64,
                "sliding_window": 64,
            },
        ),
        (
            "empty_window",
            {
                "emit_lse": False,
                "seqlen_q": 256,
                "seqlen_kv": 64,
                "sliding_window": 64,
            },
        ),
        (
            "persistent_empty_window",
            {
                "emit_lse": False,
                "persistent": True,
                "num_persistent": 304,
                "seqlen_q": 256,
                "seqlen_kv": 64,
                "sliding_window": 64,
            },
        ),
    ):
        spec = Gfx942AttentionDenseSpec(**{**gfx942_base, **overrides})
        cases.append(
            {
                "family": "attention_dense",
                "case_id": (
                    f"attention_dense_gfx942_{'lse' if spec.emit_lse else 'nolse'}_{label}"
                ),
                "arch": "gfx942",
                "build": lambda spec=spec: build_gfx942_dense(spec, arch="gfx942"),
            }
        )

    # Opt-in K LDS double buffering / V register prefetch (bf16 D128 persistent
    # CFVST), the QK-lookahead body and the xcd_local decode: the gfx942 golden's
    # pipeline cases, which the harness and the LSE cases above build with every
    # lever off; and the golden's additive-bias cases, some of which (hkv_major
    # decode, the persistent D64 LSE bodies, the fp16 wave skip) the harness's bias
    # rows do not build.
    import test_attention_dense_gfx942_golden as gfx942_golden

    golden_cases = gfx942_golden._cases()
    pipeline = {
        cid: build
        for cid, build in golden_cases.items()
        if "_kdb" in cid or "_vpf" in cid or "_xcdlocal" in cid
    }
    assert pipeline, "gfx942 golden declares no KDB/VPF cases"
    assert any("_qkla" in cid for cid in pipeline), "no qk_lookahead case"
    bias = {cid: build for cid, build in golden_cases.items() if "/bias_" in cid}
    assert bias, "gfx942 golden declares no additive-bias cases"
    for cid, build in {**pipeline, **bias}.items():
        cases.append(
            {
                "family": "attention_dense",
                "case_id": cid,
                "arch": "gfx942",
                "build": build,
            }
        )

    prev = os.environ.get("ROCKE_CPP_STRICT")
    os.environ["ROCKE_CPP_STRICT"] = "1"
    mism = []
    gaps = []
    try:
        for case in cases:
            arch = case["arch"]
            kernel = case["build"]()
            py = _lower_llvm_via_backend(kernel, arch=arch, backend="python", spec=None)
            try:
                cpp = _lower_llvm_via_backend(
                    kernel, arch=arch, backend="cpp", spec=None
                )
            except BackendCoverageGap:  # declared gap; subclass, so catch first
                gaps.append(f"{case['case_id']} ({arch})")
                continue
            except BackendError as e:  # engine absent -- same for every case
                skip_without_cpp_engine(e, f"C++ engine not importable: {str(e)[:200]}")
            if py != cpp:
                mism.append(case["case_id"])
    finally:
        if prev is None:
            os.environ.pop("ROCKE_CPP_STRICT", None)
        else:
            os.environ["ROCKE_CPP_STRICT"] = prev
    assert not mism, "attention cpp/python IR byte-mismatch:\n  " + "\n  ".join(mism)
    # A declared gap skips the whole test below; the bias bodies are lowered by both
    # engines, so one landing there would hide the cases this gate exists to compare.
    bias_gaps = [g for g in gaps if "/bias_" in g]
    assert not bias_gaps, "additive-bias cases not gated:\n  " + "\n  ".join(bias_gaps)
    if gaps:
        pytest.skip("CPP_UNPORTED_ARCHES cases not gated:\n  " + "\n  ".join(gaps))


def test_mla_prefill_ir_cpp_python_byte_identity():
    """Every MLA golden case, at every golden flavor, lowers to identical IR
    through both engines. Same outcome classification as the test above. A
    case the flavor's admission refuses (agpr_acc at llvm20) is the golden's
    expected failure, so there is nothing to lower and it is not compared."""
    import pytest

    try:
        from rocke.core.backend import BackendCoverageGap, BackendError
        from rocke.core.ir_golden import GOLDEN_FLAVORS
        from rocke.helpers.compile import _lower_llvm_via_backend
    except ImportError as e:  # pragma: no cover
        pytest.skip(f"backend lowering unavailable: {e}")
    import test_mla_prefill_gfx942_golden as mla

    prev = os.environ.get("ROCKE_CPP_STRICT")
    os.environ["ROCKE_CPP_STRICT"] = "1"
    mism = []
    gaps = []
    compared = 0
    try:
        for flavor in GOLDEN_FLAVORS:
            # Both engines resolve the flavor from the environment, and the
            # build's admission reads it too.
            with mla._flavor_env(flavor):
                for cid, build in mla._cases().items():
                    try:
                        kernel = build()
                    except NotImplementedError:
                        continue
                    py = _lower_llvm_via_backend(
                        kernel, arch=mla._ARCH, backend="python", spec=None
                    )
                    try:
                        cpp = _lower_llvm_via_backend(
                            kernel, arch=mla._ARCH, backend="cpp", spec=None
                        )
                    except BackendCoverageGap:
                        gaps.append(f"{flavor}/{cid}")
                        continue
                    except BackendError as e:
                        skip_without_cpp_engine(
                            e, f"C++ engine not importable: {str(e)[:200]}"
                        )
                    compared += 1
                    if py != cpp:
                        mism.append(f"{flavor}/{cid}")
    finally:
        if prev is None:
            os.environ.pop("ROCKE_CPP_STRICT", None)
        else:
            os.environ["ROCKE_CPP_STRICT"] = prev
    assert not mism, "MLA cpp/python IR byte-mismatch:\n  " + "\n  ".join(mism)
    assert compared, "no MLA case was compared"
    if gaps:
        pytest.skip("CPP_UNPORTED_ARCHES cases not gated:\n  " + "\n  ".join(gaps))


def test_mla_decode_ir_cpp_python_byte_identity():
    """Every MLA decode golden case (merge and main kernels), at every golden
    flavor, lowers to identical IR through both engines. The decode family is
    Python-only; the family-agnostic C++ lowerer must lower its serialized IR
    byte-identically. Same outcome classification as the tests above."""
    import pytest

    try:
        from rocke.core.backend import BackendCoverageGap, BackendError
        from rocke.core.ir_golden import GOLDEN_FLAVORS
        from rocke.helpers.compile import _lower_llvm_via_backend
    except ImportError as e:  # pragma: no cover
        pytest.skip(f"backend lowering unavailable: {e}")
    import test_mla_decode_golden as decode

    prev = os.environ.get("ROCKE_CPP_STRICT")
    os.environ["ROCKE_CPP_STRICT"] = "1"
    mism = []
    gaps = []
    compared = 0
    try:
        for flavor in GOLDEN_FLAVORS:
            with decode._flavor_env(flavor):
                for cid, (arch, build) in decode._cases().items():
                    kernel = build()
                    py = _lower_llvm_via_backend(
                        kernel, arch=arch, backend="python", spec=None
                    )
                    try:
                        cpp = _lower_llvm_via_backend(
                            kernel, arch=arch, backend="cpp", spec=None
                        )
                    except BackendCoverageGap:
                        gaps.append(f"{flavor}/{cid}")
                        continue
                    except BackendError as e:
                        skip_without_cpp_engine(
                            e, f"C++ engine not importable: {str(e)[:200]}"
                        )
                    compared += 1
                    if py != cpp:
                        mism.append(f"{flavor}/{cid}")
    finally:
        if prev is None:
            os.environ.pop("ROCKE_CPP_STRICT", None)
        else:
            os.environ["ROCKE_CPP_STRICT"] = prev
    assert not mism, "MLA decode cpp/python IR byte-mismatch:\n  " + "\n  ".join(mism)
    assert compared, "no MLA decode case was compared"
    if gaps:
        pytest.skip("CPP_UNPORTED_ARCHES cases not gated:\n  " + "\n  ".join(gaps))


def test_dsa_topk_ir_cpp_python_byte_identity():
    """Every DSA top-k golden case, at every golden flavor, lowers to identical
    IR through both engines. Same outcome classification as the tests above."""
    import pytest

    try:
        from rocke.core.backend import BackendCoverageGap, BackendError
        from rocke.core.ir_golden import GOLDEN_FLAVORS
        from rocke.helpers.compile import _lower_llvm_via_backend
    except ImportError as e:  # pragma: no cover
        pytest.skip(f"backend lowering unavailable: {e}")
    import test_dsa_topk_golden as topk

    prev = os.environ.get("ROCKE_CPP_STRICT")
    os.environ["ROCKE_CPP_STRICT"] = "1"
    mism = []
    gaps = []
    compared = 0
    try:
        for flavor in GOLDEN_FLAVORS:
            # Both engines resolve the flavor from the environment.
            with topk._flavor_env(flavor):
                for cid, (arch, build) in topk._cases().items():
                    kernel = build()
                    py = _lower_llvm_via_backend(
                        kernel, arch=arch, backend="python", spec=None
                    )
                    try:
                        cpp = _lower_llvm_via_backend(
                            kernel, arch=arch, backend="cpp", spec=None
                        )
                    except BackendCoverageGap:
                        gaps.append(f"{flavor}/{cid}")
                        continue
                    except BackendError as e:
                        skip_without_cpp_engine(
                            e, f"C++ engine not importable: {str(e)[:200]}"
                        )
                    compared += 1
                    if py != cpp:
                        mism.append(f"{flavor}/{cid}")
    finally:
        if prev is None:
            os.environ.pop("ROCKE_CPP_STRICT", None)
        else:
            os.environ["ROCKE_CPP_STRICT"] = prev
    assert not mism, "DSA top-k cpp/python IR byte-mismatch:\n  " + "\n  ".join(mism)
    assert compared, "no DSA top-k case was compared"
    if gaps:
        pytest.skip("CPP_UNPORTED_ARCHES cases not gated:\n  " + "\n  ".join(gaps))


if __name__ == "__main__":
    test_attention_ir_cpp_python_byte_identity()
    test_mla_prefill_ir_cpp_python_byte_identity()
    test_dsa_topk_ir_cpp_python_byte_identity()
    print("PASS")
