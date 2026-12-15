# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Pure-Python tests of the shared ``ROCKE_BACKEND`` router (no engine, no GPU)."""

from __future__ import annotations

import pytest

import rocke.core.backend as backend_mod
import rocke.core.ir_serialize as ir_serialize_mod
import rocke.core.lower_llvm as lower_llvm_mod
from kernels.common._family_lowering import lower_spec_family


class _Spec:
    name = "stub_spec"


class _Engine:
    """Stands in for ``rocke_library_engine``: records what the router sends."""

    def __init__(self):
        self.calls = []

    def stub_family_lower_llvm(self, sd, arch):
        self.calls.append(("ll", sd, arch))
        return "ENGINE_LL"

    def stub_family_serialize_ir(self, sd, arch):
        self.calls.append(("ir", sd, arch))
        return "ENGINE_IR"


@pytest.fixture
def stubs(monkeypatch):
    built = []

    def builder(spec, arch):
        built.append((spec, arch))
        return "KERNEL"

    def fake_lower(kernel, arch, backend):
        assert kernel == "KERNEL"
        # The python leg lowers with the Python lowerer, whatever ROCKE_BACKEND says.
        assert backend == "python"
        return f"LL[{arch}]"

    monkeypatch.setattr(lower_llvm_mod, "lower_kernel_to_llvm", fake_lower)
    monkeypatch.setattr(ir_serialize_mod, "serialize", lambda k: "IR")
    return builder, built


def _lower(builder, **kw):
    return lower_spec_family(
        _Spec(),
        family="stub_family",
        builder=builder,
        spec_to_dict=lambda spec: {"name": spec.name},
        arch="gfx950",
        **kw,
    )


def test_python_leg_builds_and_lowers(stubs, monkeypatch):
    builder, built = stubs
    monkeypatch.setenv("ROCKE_BACKEND", "cpp")  # an explicit backend outranks it
    res = _lower(builder, backend="python")
    assert (res.backend, res.llvm_text, res.ir_text) == ("python", "LL[gfx950]", "")
    assert built and built[0][1] == "gfx950"


def test_python_leg_returns_the_ir_on_request(stubs):
    builder, _ = stubs
    res = _lower(builder, backend="python", want_ir=True)
    assert (res.llvm_text, res.ir_text) == ("LL[gfx950]", "IR")


def test_cpp_leg_sends_the_dict_to_the_family_entries(stubs, monkeypatch):
    builder, built = stubs
    engine = _Engine()
    monkeypatch.setattr(backend_mod, "import_engine", lambda module: engine)
    res = _lower(builder, backend="cpp", want_ir=True)
    assert (res.backend, res.llvm_text, res.ir_text) == (
        "cpp",
        "ENGINE_LL",
        "ENGINE_IR",
    )
    assert ("ll", {"name": "stub_spec"}, "gfx950") in engine.calls
    assert ("ir", {"name": "stub_spec"}, "gfx950") in engine.calls
    assert not built  # the cpp leg never builds a Python kernel


def test_a_builder_refusal_reaches_the_caller(stubs):
    def refusing(spec, arch):
        raise ValueError("invalid stub spec")

    with pytest.raises(ValueError, match="invalid stub spec"):
        _lower(refusing, backend="python")


def test_an_unknown_backend_is_refused(stubs):
    builder, _ = stubs
    with pytest.raises(backend_mod.BackendError, match="unknown backend"):
        _lower(builder, backend="gpu")
