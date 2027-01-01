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
The harness also pins representative ``emit_lse`` cases in that golden; the extra
gfx950 dense cases declared below (LSE on, and the sliding-window cases with LSE off)
widen only the cross-engine lowerer check. Independent C++ *builder* parity for dense
attention is split by purpose: the paired emitters of
``test_attention_dense_gfx950_builder.py`` and ``test_attention_dense_gfx942_builder.py``
(and ``run_diff.py``) sweep the lever space, while
``test_gfx942_dense_cpp_builder_matches_python`` below builds EVERY case of the gfx942
dense golden (``test_attention_dense_gfx942_golden._case_specs``, dispatch-derived
cases included) with ``rocke_library_engine`` from the same spec the Python builder
gets, and compares serialized IR and each LLVM flavor.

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

import pytest
import test_attention_dense_gfx942_golden as _dense_942_golden
from rocke.assets import platform_instances_dir
from rocke.tests.engines import skip_without_cpp_engine

# Every gfx942 dense golden case's exact spec, for the C++ builder parity test below.
_DENSE_942_SPECS = _dense_942_golden._case_specs()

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

    # Opt-in gfx942 qk_lookahead=True body: the C++ spec mirrors its validation,
    # LDS budget and tags, while the C++ builder body is a tracked follow-up
    # (known_gaps.md §7), so keep its Python-built IR gated through the shared
    # C++ lowerer here. Every non-qk_lookahead gfx942 golden (including xcd_local)
    # is built and gated end-to-end by the independent C++ builder below and in
    # test_attention_dense_gfx942_builder.py.
    import test_attention_dense_gfx942_golden as gfx942_golden

    qkla = {
        cid: build for cid, build in gfx942_golden._cases().items() if "_qkla" in cid
    }
    assert qkla, "gfx942 golden declares no qk_lookahead cases"
    for cid, build in qkla.items():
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


@pytest.mark.parametrize("cid", tuple(_DENSE_942_SPECS))
def test_gfx942_dense_cpp_builder_matches_python(cid, monkeypatch):
    """The C++ builder, given a golden case's exact spec, emits the same serialized
    IR as the Python builder, and lowers to the same LLVM at every flavor.

    Independent of the shared lowerer checks above: the kernel under test is built by
    ``rocke_library_engine`` from the spec fields, not lowered from a Python-built
    kernel. Opt-in ``qk_lookahead=True`` specs must be refused loudly with
    ``NOT_YET_IMPLEMENTED`` until their C++ builder follow-up lands (known_gaps.md §7).
    Skips (waiting for the build-variant lane) only where the build makes no
    ``rocke_library_engine``, as ``test_attention_dense_gfx942_binding.py`` does."""
    from dataclasses import asdict

    from rocke.core.ir_serialize import serialize
    from rocke.core.lower_llvm import LLVM_FLAVORS, lower_kernel_to_llvm
    from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

    native = import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
    arch = _dense_942_golden._ARCH
    spec = _DENSE_942_SPECS[cid]
    fields = asdict(spec)
    if getattr(spec, "qk_lookahead", False):
        with pytest.raises(RuntimeError, match="NOT_YET_IMPLEMENTED.*qk_lookahead"):
            native.gfx942_attention_dense_serialize_ir(fields, arch)
        return
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    kernel = _dense_942_golden._build_case(spec)
    assert native.gfx942_attention_dense_serialize_ir(fields, arch) == serialize(
        kernel
    ), f"{cid}: serialized IR"
    for flavor in LLVM_FLAVORS:
        monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavor)
        assert native.gfx942_attention_dense_lower_llvm(
            fields, arch
        ) == lower_kernel_to_llvm(
            kernel, arch=arch, llvm_flavor=flavor
        ), f"{cid}: LLVM {flavor}"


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
